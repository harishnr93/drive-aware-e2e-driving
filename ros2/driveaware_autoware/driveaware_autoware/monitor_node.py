"""ROS 2 node: drive-aware E2E policy + introspection monitor on Autoware interfaces.

Runs the lightweight simulator with the frozen policy (model B) in real time and publishes:

  /planning/scenario_planning/trajectory  autoware_planning_msgs/Trajectory  (map frame)
  /localization/kinematic_state           nav_msgs/Odometry                  (sim ground truth)
  /diagnostics                            diagnostic_msgs/DiagnosticArray    (failure monitor)
  /driveaware/failure_probability         std_msgs/Float32
  /driveaware/trajectory_path             nav_msgs/Path  (same points, for stock RViz)
  /driveaware/debug/image                 sensor_msgs/Image  camera | top-down | risk bar
  /driveaware/markers                     visualization_msgs/MarkerArray     actors, ego, risk text
  /driveaware/map_markers                 visualization_msgs/MarkerArray     lanes, route (latched)
  TF map -> base_link

and reads the gate's mode from /driveaware/safety_gate/mode (std_msgs/String, latched).

With ``vehicle:=autoware`` the ego is not simulated here. Autoware's own
simple_planning_simulator moves it, driven by Autoware's trajectory_follower (MPC + PID) that
tracks the safety gate's output. This node then reads /localization/kinematic_state, advances
only the world (traffic, pedestrians, signals, failure events) and publishes:

  /initialpose3d, /initialtwist           episode start pose for the simulator
  /control/command/gear_cmd               autoware_vehicle_msgs/GearCommand (DRIVE)
  /system/operation_mode/state            autoware_adapi_v1_msgs/OperationModeState (latched)

``vehicle:=mini`` works the same way with the Autoware-style mini stack (``mini_vehicle_node``,
``mini_controller_node``) in place of Autoware's nodes; the operation mode is then not sent.

base_link is the rear-axle centre (x forward, y left), the same convention as the policy's ego
frame. The policy itself still receives only Observations (image, speed, command); pose, map and
actors are read from the simulator only to play the role of localisation and for visualisation.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
from builtin_interfaces.msg import Duration
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import (
    Point,
    PoseStamped,
    PoseWithCovarianceStamped,
    TransformStamped,
    TwistStamped,
)
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as PathMsg
from rclpy._rclpy_pybind11 import RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from driveaware.agents.policy_agent import AgentConfig, WaypointPolicyAgent
from driveaware.core.run import REPO_ROOT
from driveaware.core.types import EventType
from driveaware.evaluation.closed_loop import scenario_set
from driveaware.interop.autoware import trajectory_arrays, yaw_to_quaternion
from driveaware.introspection.runtime import FailureMonitor, RiskLevel, monitor_features
from driveaware.sim.lightweight.agents import AgentKind
from driveaware.sim.lightweight.env import TERMINAL_EVENTS, LightweightDrivingSim, SimConfig
from driveaware.sim.lightweight.renderer import TopDownRenderer
from driveaware.sim.lightweight.scenario import BENCHMARKS, ScenarioSpec
from driveaware.sim.lightweight.vehicle import VehicleState
from driveaware.training.bc import load_policy
from driveaware.viz.replay import compose_frame

LEVEL_RGB = {  # OK green, WARN amber, ERROR red
    RiskLevel.OK: (60, 180, 90),
    RiskLevel.WARN: (240, 170, 40),
    RiskLevel.ERROR: (230, 50, 60),
}
ACTOR_RGB = {  # distinct from the ego's risk colours and the blue route
    AgentKind.VEHICLE: (225, 225, 235),
    AgentKind.PARKED: (140, 140, 155),
    AgentKind.PEDESTRIAN: (60, 200, 220),
}
STATUS_NAME = "driveaware: e2e_failure_monitor"
GATE_MODE_TOPIC = "/driveaware/safety_gate/mode"  # published by the C++ driveaware_safety_gate


def load_scenarios(eval_config: Path, set_name: str) -> list[ScenarioSpec]:
    """Same scenario list as scripts/run_introspection.py (and Phase 5) for ``set_name``."""
    cfg = yaml.safe_load(eval_config.read_text())
    sc = cfg["sets"][set_name]
    base = ScenarioSpec(
        0,
        0,
        0,
        route_length=cfg["route_length"],
        max_duration=cfg["max_duration"],
        map=BENCHMARKS[cfg.get("benchmark", "v1")],
    )
    maps = list(range(sc["map_seed_start"], sc["map_seed_start"] + sc["num_maps"]))
    return scenario_set(set_name, maps, sc["routes_per_map"], base, cfg["seed"])


def _duration(t: float) -> Duration:
    sec = int(t)
    return Duration(sec=sec, nanosec=int(round((t - sec) * 1e9)))


class MonitorNode(Node):
    def __init__(self) -> None:
        super().__init__("driveaware_autoware_monitor")
        p = self.declare_parameter
        head_path = p("head_checkpoint", "").value
        eval_cfg = p("eval_config", "configs/evaluation/closed_loop_v2.yaml").value
        set_name = p("scenario_set", "test_id").value
        self.episode = int(p("episode", 0).value)
        self.loop = bool(p("loop", True).value)
        rate = float(p("real_time_factor", 1.0).value)
        self.gif_path = p("gif_path", "").value
        self.gif_stride = int(p("gif_stride", 2).value)
        self.gif_scale = float(p("gif_scale", 0.75).value)
        # Close the loop through the C++ safety gate: cap the target speed by the gate's
        # restricted trajectory whenever the gate is not NOMINAL (off = evaluated model B/C).
        # With vehicle:=autoware the controller tracks the gated trajectory; run_autoware_demo.sh
        # sets this to false for --observe, which only changes the overlay label.
        self.follow_gate = bool(p("follow_gate", False).value)
        # internal: ego simulated here (deterministic, matches the offline evaluation)
        # autoware: ego moved by Autoware's simple_planning_simulator + trajectory_follower
        # mini: ego moved by the Autoware-style mini stack (mini_vehicle/mini_controller nodes)
        self.vehicle_source = str(p("vehicle", "internal").value)
        if self.vehicle_source not in ("internal", "autoware", "mini"):
            raise RuntimeError("parameter vehicle must be 'internal', 'autoware' or 'mini'")
        self.external = self.vehicle_source != "internal"
        self.gate_cap: float | None = None
        if not head_path:
            raise RuntimeError("parameter head_checkpoint is required")

        self.monitor = FailureMonitor.load(head_path)
        policy_ckpt = p("policy_checkpoint", self.monitor.policy_checkpoint or "").value
        model, cfg = load_policy(policy_ckpt, "cpu")
        self.agent = WaypointPolicyAgent(
            model,
            "cpu",
            AgentConfig(
                history=getattr(cfg, "history", 1), history_stride=getattr(cfg, "history_stride", 1)
            ),
        )
        cfg_path = Path(eval_cfg)
        self.scenarios = load_scenarios(
            cfg_path if cfg_path.is_absolute() else REPO_ROOT / cfg_path, set_name
        )
        self.sim = LightweightDrivingSim(SimConfig())
        self.vehicle = self.sim.cfg.vehicle

        self.pub_traj = self.create_publisher(
            Trajectory, "/planning/scenario_planning/trajectory", 1
        )
        self.pub_odom = self.create_publisher(Odometry, "/localization/kinematic_state", 1)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.pub_prob = self.create_publisher(Float32, "/driveaware/failure_probability", 10)
        self.pub_img = self.create_publisher(Image, "/driveaware/debug/image", 1)
        self.pub_path = self.create_publisher(PathMsg, "/driveaware/trajectory_path", 1)
        self.pub_mk = self.create_publisher(MarkerArray, "/driveaware/markers", 1)
        # Latched (transient local): late subscribers such as RViz still receive the map.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_map = self.create_publisher(MarkerArray, "/driveaware/map_markers", latched)
        self.tf = TransformBroadcaster(self)
        self.gate_mode = "-"  # shown in the debug outputs; "-" until the gate is heard from
        # Dedicated latched topic with depth 1, not /diagnostics: that topic also carries this
        # node's own statuses, and a backlog there made the displayed mode lag up to 1.5 s.
        mode_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, GATE_MODE_TOPIC, self._on_gate_mode, mode_qos)
        self.create_subscription(Trajectory, "/driveaware/safe_trajectory", self._on_safe, 1)
        if self.external:
            self._init_autoware_vehicle(latched)

        self.get_logger().info(
            f"policy {policy_ckpt}\nhead {head_path} (alarm threshold {self.monitor.threshold:.3f})"
        )
        self._start_episode()
        self.create_timer(0.1 / max(rate, 1e-3), self._tick)

    # ------------------------------------------------------------------ Autoware vehicle
    def _init_autoware_vehicle(self, latched: QoSProfile) -> None:
        # Imported here so the internal mode needs only autoware_planning_msgs.
        from autoware_vehicle_msgs.msg import GearCommand

        self._gear_cmd = GearCommand(command=GearCommand.DRIVE)
        self.pub_gear = self.create_publisher(GearCommand, "/control/command/gear_cmd", 1)
        self.pub_initpose = self.create_publisher(PoseWithCovarianceStamped, "/initialpose3d", 1)
        self.pub_inittwist = self.create_publisher(TwistStamped, "/initialtwist", 1)
        if self.vehicle_source == "autoware":
            # Autoware's controller only acts in AUTONOMOUS mode; the mini stack does not ask.
            from autoware_adapi_v1_msgs.msg import OperationModeState

            pub_mode = self.create_publisher(
                OperationModeState, "/system/operation_mode/state", latched
            )
            mode = OperationModeState(
                mode=OperationModeState.AUTONOMOUS,
                is_autoware_control_enabled=True,
                is_in_transition=False,
                is_stop_mode_available=True,
                is_autonomous_mode_available=True,
                is_local_mode_available=False,
                is_remote_mode_available=False,
            )
            mode.stamp = self.get_clock().now().to_msg()
            pub_mode.publish(mode)
        self.ext_odom: Odometry | None = None
        self.create_subscription(
            Odometry, "/localization/kinematic_state", self._on_kinematic_state, 1
        )

    def _on_kinematic_state(self, msg: Odometry) -> None:
        self.ext_odom = msg

    def _ext_state(self) -> VehicleState | None:
        """Ego state reported by Autoware's simulator, in the simulator's world frame."""
        od = self.ext_odom
        if od is None:
            return None
        q = od.pose.pose.orientation
        yaw = float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y**2 + q.z**2)))
        v = float(od.twist.twist.linear.x)
        wz = float(od.twist.twist.angular.z)
        steer = float(np.arctan(self.vehicle.wheelbase * wz / v)) if v > 0.5 else 0.0
        return VehicleState(
            float(od.pose.pose.position.x), float(od.pose.pose.position.y), yaw, max(v, 0.0), steer
        )

    def _publish_initial_state(self) -> None:
        ego = self.sim.state.ego
        stamp = self.get_clock().now().to_msg()
        pose = PoseWithCovarianceStamped()
        pose.header.stamp, pose.header.frame_id = stamp, "map"
        pose.pose.pose.position.x, pose.pose.pose.position.y = ego.x, ego.y
        o = pose.pose.pose.orientation
        o.x, o.y, o.z, o.w = yaw_to_quaternion(ego.yaw)
        self.pub_initpose.publish(pose)
        tw = TwistStamped()
        tw.header.stamp, tw.header.frame_id = stamp, "base_link"
        tw.twist.linear.x = float(ego.v)
        self.pub_inittwist.publish(tw)

    def _vehicle_at_start(self) -> bool:
        st, ego = self._ext_state(), self.sim.state.ego
        if st is None:
            return False
        dyaw = abs(np.arctan2(np.sin(st.yaw - ego.yaw), np.cos(st.yaw - ego.yaw)))
        return bool(np.hypot(st.x - ego.x, st.y - ego.y) < 0.3 and dyaw < 0.05)

    def _publish_stop(self, stamp) -> None:
        """A standstill trajectory ahead of the ego (5 m, zero speed), so Autoware's
        controller brakes and holds; spaced points keep its path resampling well defined."""
        ahead = np.column_stack([np.linspace(0.5, 5.0, 10), np.zeros(10)])
        self._publish_trajectory(self.res, ahead, stamp, speed=0.0)

    # ------------------------------------------------------------------ episode handling
    def _start_episode(self) -> None:
        spec = self.scenarios[self.episode % len(self.scenarios)]
        self.res = self.sim.reset(spec)
        self.agent.reset()
        self.monitor.reset()
        p = self.res.privileged
        self.road_map, self.route = p.extra["map"], p.extra["route"]
        self.topdown = TopDownRenderer(self.road_map)
        self.frames: list[np.ndarray] = []
        self.step_i, self.pause = 0, 0
        self.ext_ready, self.ext_wait = False, 0
        self.first_warn: float | None = None
        self._map_markers = self._build_map_markers()
        self._map_pending = True
        self.get_logger().info(
            f"episode {self.episode}: map {spec.map_seed} route {spec.route_seed} "
            f"({p.route_length:.0f} m)"
        )

    def _end_episode(self) -> None:
        outcome = next(
            (e.type.name for e in self.res.events if e.type in TERMINAL_EVENTS), "TIMEOUT"
        )
        t_end = self.res.observation.timestamp
        lead = (
            ""
            if self.first_warn is None
            else f", first WARN {t_end - self.first_warn:.1f} s before end"
        )
        self.get_logger().info(
            f"episode {self.episode} finished: {outcome} at t={t_end:.1f} s, "
            f"{self.res.observation.speed:.1f} m/s{lead}"
        )
        if self.gif_path and self.frames:
            from PIL import Image as PILImage

            h, w = self.frames[0].shape[:2]
            size = (int(w * self.gif_scale), int(h * self.gif_scale))
            frames = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in self.frames]
            imgs = [PILImage.fromarray(f) for f in frames]
            # One palette from frames across the episode, so warning colours survive.
            pick = frames[:: max(1, len(frames) // 8)]
            swatch = np.zeros((40, size[0], 3), np.uint8)  # keep the exact status colours
            for k, rgb in enumerate(LEVEL_RGB.values()):
                swatch[:, k * 40 : (k + 1) * 40] = rgb
            pal = PILImage.fromarray(np.vstack([*pick, *[swatch] * 12])).quantize(colors=160)
            imgs = [im.quantize(palette=pal, dither=PILImage.Dither.NONE) for im in imgs]
            imgs[0].save(
                self.gif_path,
                save_all=True,
                append_images=imgs[1:],
                duration=int(100 * self.gif_stride),
                loop=0,
                optimize=True,
            )
            self.get_logger().info(f"wrote {self.gif_path} ({len(imgs)} frames)")
            self.gif_path = ""  # one GIF per run
        self.pause = 20  # hold the last frame for 2 s

    def _on_safe(self, msg: Trajectory) -> None:
        # Speed the gate allows 0.4 s ahead (the same horizon as the policy's target speed).
        if len(msg.points) > 2:
            self.gate_cap = float(msg.points[2].longitudinal_velocity_mps)

    def _on_gate_mode(self, msg: String) -> None:
        self.gate_mode = msg.data

    # ------------------------------------------------------------------ main loop (10 Hz)
    def _tick(self) -> None:
        if self.external:
            self._tick_autoware()
            return
        if self.pause:
            self.pause -= 1
            if self.pause == 0:
                if not self.loop:
                    self.get_logger().info("done (loop:=false)")
                    raise SystemExit
                self.episode += 1
                self._start_episode()
            return
        res = self.res
        obs = res.observation
        pred = self.agent.predict(obs)  # the policy sees the Observation only
        target = pred.target_speed
        if (
            self.follow_gate
            and self.gate_mode not in ("NOMINAL", "-")
            and self.gate_cap is not None
        ):
            target = min(target, max(0.0, self.gate_cap))
        action = self.agent.controller(pred.waypoints, target, obs.speed)
        risk = self.monitor.update(
            monitor_features(self.agent.last_hidden, obs.speed, int(obs.command), pred.waypoints)
        )
        if risk.level >= RiskLevel.WARN and self.first_warn is None:
            self.first_warn = obs.timestamp
        stamp = self.get_clock().now().to_msg()
        self._publish_pose(res, stamp)
        self._publish_trajectory(res, pred.waypoints, stamp)
        self._publish_risk(risk, obs, stamp)
        self._publish_markers(res, risk, stamp)
        frame = self._publish_image(res, risk, stamp)
        if self.gif_path and self.step_i % self.gif_stride == 0:
            self.frames.append(frame)

        self.res = self.sim.step(action)
        self.step_i += 1
        for e in self.res.events:
            if e.type != EventType.LANE_DEPARTURE:
                self.get_logger().warn(f"event {e.type.name} at t={e.timestamp:.1f} s")
        if self.res.done:
            self._end_episode()

    def _tick_autoware(self) -> None:
        """One 10 Hz step with the ego moved by Autoware: sync the world, then plan."""
        stamp = self.get_clock().now().to_msg()
        self.pub_gear.publish(self._gear_cmd)
        if self.pause:
            self._publish_stop(stamp)
            self.pause -= 1
            if self.pause == 0:
                if not self.loop:
                    self.get_logger().info("done (loop:=false)")
                    raise SystemExit
                self.episode += 1
                self._start_episode()
            return
        if not self.ext_ready:
            if self.ext_wait % 5 == 0:
                self._publish_initial_state()
            self.ext_wait += 1
            if self.ext_wait % 100 == 0:
                self.get_logger().warn(
                    "waiting for /localization/kinematic_state at the start pose "
                    "(is the vehicle simulator running?)"
                )
            self.ext_ready = self._vehicle_at_start()
            if not self.ext_ready:
                return
            self.get_logger().info("Autoware simulator at the start pose; driving")
        if self.step_i > 0:
            ego = self._ext_state()
            assert ego is not None
            self.res = self.sim.step_external(ego)
            for e in self.res.events:
                if e.type != EventType.LANE_DEPARTURE:
                    self.get_logger().warn(f"event {e.type.name} at t={e.timestamp:.1f} s")
            if self.res.done:
                self._end_episode()
                self._publish_stop(stamp)
                return
        res = self.res
        obs = res.observation
        pred = self.agent.predict(obs)
        risk = self.monitor.update(
            monitor_features(self.agent.last_hidden, obs.speed, int(obs.command), pred.waypoints)
        )
        if risk.level >= RiskLevel.WARN and self.first_warn is None:
            self.first_warn = obs.timestamp
        self._publish_trajectory(res, pred.waypoints, stamp)
        self._publish_risk(risk, obs, stamp)
        self._publish_markers(res, risk, stamp)
        frame = self._publish_image(res, risk, stamp)
        if self.gif_path and self.step_i % self.gif_stride == 0:
            self.frames.append(frame)
        self.step_i += 1

    # ------------------------------------------------------------------ publishers
    def _publish_pose(self, res, stamp) -> None:
        pose = res.privileged.ego_pose
        q = yaw_to_quaternion(pose.yaw)
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, "map", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = float(pose.x), float(pose.y)
        r = tf.transform.rotation
        r.x, r.y, r.z, r.w = q
        self.tf.sendTransform(tf)
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = stamp, "map", "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = float(pose.x), float(pose.y)
        o = od.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        od.twist.twist.linear.x = float(res.privileged.ego_speed)
        self.pub_odom.publish(od)

    def _publish_trajectory(self, res, waypoints: np.ndarray, stamp, speed=None) -> None:
        tr = trajectory_arrays(waypoints, res.privileged.ego_pose, res.observation.speed)
        if speed is not None:  # constant speed along the whole path (e.g. 0 to stop)
            tr.v[:] = speed
        elif self.external and len(tr.v) > 1:
            # Autoware's PID tracks the speed of the nearest point, i.e. the first one: give it
            # the planned speed, not the current one, or the car never leaves standstill.
            tr.v[0] = tr.v[1]
        # Acceleration consistent with the speeds (Autoware's PID uses it as feedforward).
        acc = np.zeros(len(tr.v))
        if len(tr.v) > 1:
            acc[:-1] = np.diff(tr.v) / np.maximum(np.diff(tr.t), 1e-6)
            acc[-1] = acc[-2]
        msg = Trajectory()
        msg.header.stamp, msg.header.frame_id = stamp, "map"
        for k in range(len(tr.t)):
            pt = TrajectoryPoint()
            pt.time_from_start = _duration(float(tr.t[k]))
            pt.pose.position.x, pt.pose.position.y = float(tr.x[k]), float(tr.y[k])
            o = pt.pose.orientation
            o.x, o.y, o.z, o.w = yaw_to_quaternion(float(tr.yaw[k]))
            pt.longitudinal_velocity_mps = float(tr.v[k])
            pt.acceleration_mps2 = float(acc[k])
            msg.points.append(pt)
        self.pub_traj.publish(msg)
        path = PathMsg()
        path.header = msg.header
        for pt in msg.points:
            ps = PoseStamped()
            ps.header, ps.pose = msg.header, pt.pose
            path.poses.append(ps)
        self.pub_path.publish(path)

    def _publish_risk(self, risk, obs, stamp) -> None:
        st = DiagnosticStatus()
        st.level = bytes([int(risk.level)])
        st.name, st.hardware_id = STATUS_NAME, "driveaware_e2e_policy"
        st.message = {
            RiskLevel.OK: "no failure predicted",
            RiskLevel.WARN: "failure predicted within 2 s",
            RiskLevel.ERROR: "failure likely within 2 s",
        }[risk.level]
        st.values = [
            KeyValue(key="failure_probability", value=f"{risk.probability:.4f}"),
            KeyValue(key="alarm_threshold", value=f"{risk.threshold:.4f}"),
            KeyValue(key="horizon_s", value="2.0"),
            KeyValue(key="policy_latency_ms", value=f"{self.agent.last_latency_ms:.1f}"),
            KeyValue(key="command", value=obs.command.name),
        ]
        arr = DiagnosticArray()
        arr.header.stamp = stamp
        arr.status = [st]
        self.pub_diag.publish(arr)
        self.pub_prob.publish(Float32(data=float(risk.probability)))

    def _marker(self, ns, mid, mtype, stamp, rgb, alpha=1.0) -> Marker:
        m = Marker()
        m.header.stamp, m.header.frame_id = stamp, "map"
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.color.r, m.color.g, m.color.b = (c / 255.0 for c in rgb)
        m.color.a = alpha
        return m

    def _build_map_markers(self) -> list[Marker]:
        """Lanes and route of the current episode (map frame, zero stamp = latest TF).

        Point lists are built first and assigned once: appending to a message field re-validates
        the whole list on every append, which is quadratic (seconds per episode for ~7k segments).
        """
        stamp = Time().to_msg()
        lanes = self._marker("lanes", 0, Marker.LINE_LIST, stamp, (150, 150, 150), 0.6)
        lanes.scale.x = 0.3
        values = (
            self.road_map.lanes.values()
            if isinstance(self.road_map.lanes, dict)
            else self.road_map.lanes
        )
        pts: list[Point] = []
        for lane in values:
            xy = lane.path.points
            for a, b in zip(xy[:-1], xy[1:], strict=True):
                pts.append(Point(x=float(a[0]), y=float(a[1])))
                pts.append(Point(x=float(b[0]), y=float(b[1])))
        lanes.points = pts
        route = self._marker("route", 0, Marker.LINE_STRIP, stamp, (60, 110, 230), 0.9)
        route.scale.x = 1.4
        route.points = [Point(x=float(x), y=float(y)) for x, y in self.route.path.points]
        return [lanes, route]

    def _publish_markers(self, res, risk, stamp) -> None:
        p = res.privileged
        arr = MarkerArray()
        if self._map_pending:  # static map: once per episode on a latched topic
            clear = Marker()
            clear.action = Marker.DELETEALL
            map_arr = MarkerArray()
            map_arr.markers = [clear, *self._map_markers]
            self.pub_map.publish(map_arr)
            self._map_pending = False
        # Actors as oriented boxes of their real size (sim ground truth). DELETEALL first, so
        # actors that left the scene disappear; ego and text follow in the same array.
        clear_dyn = Marker()
        clear_dyn.action = Marker.DELETEALL
        actors = []
        for i, b in enumerate(p.agents):
            m = self._marker(
                "actors (sim ground truth)",
                i,
                Marker.CUBE,
                stamp,
                ACTOR_RGB.get(b.kind, (220, 70, 70)),
                0.9,
            )
            m.pose.position.x, m.pose.position.y = float(b.x), float(b.y)
            m.pose.position.z = float(b.height) / 2.0
            q = m.pose.orientation
            q.x, q.y, q.z, q.w = yaw_to_quaternion(float(b.yaw))
            m.scale.x, m.scale.y, m.scale.z = float(b.length), float(b.width), float(b.height)
            actors.append(m)
        ego = self._marker("ego", 0, Marker.CUBE, stamp, LEVEL_RGB[risk.level])
        c = np.mean(p.ego_footprint, axis=0)
        ego.pose.position.x, ego.pose.position.y, ego.pose.position.z = (
            float(c[0]),
            float(c[1]),
            0.8,
        )
        o = ego.pose.orientation
        o.x, o.y, o.z, o.w = yaw_to_quaternion(p.ego_pose.yaw)
        ego.scale.x, ego.scale.y, ego.scale.z = self.vehicle.length, self.vehicle.width, 1.5
        text = self._marker("risk", 0, Marker.TEXT_VIEW_FACING, stamp, LEVEL_RGB[risk.level])
        # 8 m north of the car: above it on screen in the north-up RViz view, not on top of it.
        text.pose.position.x, text.pose.position.y, text.pose.position.z = (
            float(c[0]),
            float(c[1]) + 8.0,
            5.0,
        )
        text.scale.z = 2.5
        text.text = (
            f"P(fail) {risk.probability:.2f} {risk.level.name} | gate {self.gate_mode} | "
            f"{p.ego_speed:.1f} m/s"
        )
        arr.markers += [clear_dyn, *actors, ego, text]
        self.pub_mk.publish(arr)

    def _publish_image(self, res, risk, stamp) -> np.ndarray:
        frame = compose_frame(res, self.topdown)
        h, w = frame.shape[:2]
        # Risk strip: text line on top, probability bar below with the alarm threshold marked.
        bar = np.full((62, w, 3), 30, np.uint8)
        x0, x1 = 8, w - 8
        bar[34:54, x0:x1] = 60
        fill = x0 + int((x1 - x0) * min(1.0, risk.probability))
        bar[34:54, x0:fill] = LEVEL_RGB[risk.level]
        thr_x = x0 + int((x1 - x0) * risk.threshold)
        bar[30:58, thr_x : thr_x + 2] = 255
        gate_rgb = {
            "NOMINAL": LEVEL_RGB[RiskLevel.OK],
            "CAUTION": LEVEL_RGB[RiskLevel.WARN],
            "STOP": LEVEL_RGB[RiskLevel.ERROR],
        }.get(self.gate_mode, (200, 200, 200))
        font, white = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
        cv2.putText(
            bar,
            f"P(failure in 2 s) {risk.probability:.2f}",
            (x0, 22),
            font,
            0.55,
            white,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            f"monitor {risk.level.name}",
            (int(w * 0.42), 22),
            font,
            0.55,
            LEVEL_RGB[risk.level],
            1,
            cv2.LINE_AA,
        )
        gate_txt = f"gate {self.gate_mode}"
        if self.external and not self.follow_gate:
            gate_txt += " (not applied)"  # --observe: Autoware tracks the ungated plan
        cv2.putText(bar, gate_txt, (int(w * 0.62), 22), font, 0.55, gate_rgb, 1, cv2.LINE_AA)
        frame = np.ascontiguousarray(np.vstack([frame, bar]))
        msg = Image()
        msg.header.stamp, msg.header.frame_id = stamp, "base_link"
        msg.height, msg.width, msg.encoding, msg.step = (
            frame.shape[0],
            frame.shape[1],
            "rgb8",
            3 * frame.shape[1],
        )
        msg.data = frame.tobytes()
        self.pub_img.publish(msg)
        return frame


def main() -> None:
    rclpy.init()
    node = MonitorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():  # a publish failing during shutdown (SIGTERM/SIGINT) is expected
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
