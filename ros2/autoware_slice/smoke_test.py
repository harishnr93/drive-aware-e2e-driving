#!/usr/bin/env python3
"""Headless smoke test of the Autoware slice built by scripts/setup_autoware_slice.sh.

With ``--mini`` the same contract is checked for the Autoware-style mini stack
(``mini_vehicle_node`` + ``mini_controller_node``, ``run_autoware_demo.sh --mini``), which needs
only the Autoware message packages, no Autoware build.

Starts Autoware's simple_planning_simulator and trajectory follower (MPC + PID) with the same
parameters and topic remaps as ``scripts/run_autoware_demo.sh --autoware``, drives them without
the learned policy, and checks the contract the demo relies on:

  1. drive: a straight 60 m reference at 5 m/s -> the controller publishes control commands
     and the simulated car moves forward (speed > 2 m/s, > 3 m travelled, lateral error < 0.5 m);
  2. stop:  a standstill reference 0.5-5 m ahead (as the safety gate's STOP) -> the car brakes
     to < 0.3 m/s.

Needs a sourced ROS 2 Humble and the Autoware workspace (``AUTOWARE_WS``, default
``~/autoware_lite_ws``); exits 0 on success, 1 with a reason otherwise.

    source /opt/ros/humble/setup.bash && source "$AUTOWARE_WS/install/setup.bash"
    python3 ros2/autoware_slice/smoke_test.py
    python3 ros2/autoware_slice/smoke_test.py --mini   # message workspace sourced instead
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from autoware_control_msgs.msg import Control
from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
from autoware_vehicle_msgs.msg import GearCommand
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "ros2" / "driveaware_autoware" / "config"
WS = Path(os.environ.get("AUTOWARE_WS", str(Path.home() / "autoware_lite_ws")))
SIM_BIN = (
    WS / "install/autoware_simple_planning_simulator/lib/autoware_simple_planning_simulator"
    "/autoware_simple_planning_simulator_node"
)
CTRL_PKG = WS / "install/autoware_trajectory_follower_node"
CTRL_BIN = CTRL_PKG / "lib/autoware_trajectory_follower_node/controller_node_exe"
CTRL_PARAM = CTRL_PKG / "share/autoware_trajectory_follower_node/param"
REF = "/smoke/reference_trajectory"
MINI = "--mini" in sys.argv[1:]


def mini_cmds() -> list[tuple[str, list[str]]]:
    py = [sys.executable, "-m"]
    vehicle = py + ["driveaware_autoware.mini_vehicle_node", "--ros-args"]
    vehicle += ["-r", "__node:=simple_planning_simulator"]
    vehicle += ["--params-file", str(CFG / "vehicle_info.param.yaml")]
    vehicle += ["--params-file", str(CFG / "simulator.param.yaml")]
    for k, v in {
        "input/initialpose": "/initialpose3d",
        "input/initialtwist": "/initialtwist",
        "input/ackermann_control_command": "/control/command/control_cmd",
        "output/odometry": "/localization/kinematic_state",
        "output/acceleration": "/localization/acceleration",
        "output/steering": "/vehicle/status/steering_status",
    }.items():
        vehicle += ["-r", f"{k}:={v}"]
    ctrl = py + [
        "driveaware_autoware.mini_controller_node",
        "--ros-args",
        "-r",
        "__node:=controller",
    ]
    for k, v in {
        "~/input/reference_trajectory": REF,
        "~/input/current_odometry": "/localization/kinematic_state",
        "~/output/control_cmd": "/control/command/control_cmd",
    }.items():
        ctrl += ["-r", f"{k}:={v}"]
    return [("simulator", vehicle), ("controller", ctrl)]


def mini_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = [str(ROOT / "src"), str(ROOT / "ros2" / "driveaware_autoware")]
    env["PYTHONPATH"] = os.pathsep.join(extra + [env.get("PYTHONPATH", "")])
    return env


def sim_cmd() -> list[str]:
    remaps = {
        "input/initialpose": "/initialpose3d",
        "input/initialtwist": "/initialtwist",
        "input/ackermann_control_command": "/control/command/control_cmd",
        "input/gear_command": "/control/command/gear_cmd",
        "output/odometry": "/localization/kinematic_state",
        "output/acceleration": "/localization/acceleration",
        "output/steering": "/vehicle/status/steering_status",
        "output/twist": "/vehicle/status/velocity_status",
        "output/pose": "/localization/pose_with_covariance",
        "output/control_mode_report": "/vehicle/status/control_mode",
        "output/gear_report": "/vehicle/status/gears",
    }
    cmd = [str(SIM_BIN), "--ros-args", "-r", "__node:=simple_planning_simulator"]
    cmd += ["--params-file", str(CFG / "vehicle_info.param.yaml")]
    cmd += ["--params-file", str(CFG / "simulator.param.yaml")]
    for k, v in remaps.items():
        cmd += ["-r", f"{k}:={v}"]
    return cmd


def ctrl_cmd() -> list[str]:
    params = [
        CTRL_PARAM / "trajectory_follower_node.param.yaml",
        CTRL_PARAM / "lateral/mpc.param.yaml",
        CTRL_PARAM / "lateral/pure_pursuit.param.yaml",
        CTRL_PARAM / "longitudinal/pid.param.yaml",
        CFG / "vehicle_info.param.yaml",
        CFG / "controller.param.yaml",
    ]
    remaps = {
        "~/input/reference_trajectory": REF,
        "~/input/current_odometry": "/localization/kinematic_state",
        "~/input/current_steering": "/vehicle/status/steering_status",
        "~/input/current_accel": "/localization/acceleration",
        "~/input/current_operation_mode": "/system/operation_mode/state",
        "~/output/control_cmd": "/control/command/control_cmd",
    }
    cmd = [str(CTRL_BIN), "--ros-args", "-r", "__node:=controller"]
    for p in params:
        cmd += ["--params-file", str(p)]
    for k, v in remaps.items():
        cmd += ["-r", f"{k}:={v}"]
    return cmd


def straight(x0: float, length: float, speed: float, step: float = 1.0) -> Trajectory:
    """Points along +x from x0; speed is constant, so the feedforward acceleration is 0."""
    msg = Trajectory()
    msg.header.frame_id = "map"
    n = int(length / step) + 1
    for k in range(n):
        pt = TrajectoryPoint()
        pt.pose.position.x = x0 + k * step
        pt.pose.orientation.w = 1.0
        pt.longitudinal_velocity_mps = speed
        t = k * step / speed if speed > 0 else 0.1 * k
        pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1.0) * 1e9))
        msg.points.append(pt)
    return msg


class Driver(Node):
    def __init__(self) -> None:
        super().__init__("autoware_slice_smoke_test")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_ref = self.create_publisher(Trajectory, REF, 1)
        self.pub_gear = self.create_publisher(GearCommand, "/control/command/gear_cmd", 1)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "/initialpose3d", 1)
        self.pub_twist = self.create_publisher(TwistStamped, "/initialtwist", 1)
        if not MINI:  # Autoware's controller acts only in AUTONOMOUS mode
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
            )
            mode.stamp = self.get_clock().now().to_msg()
            pub_mode.publish(mode)
        self.odom: Odometry | None = None
        self.n_cmd = 0
        self.create_subscription(Odometry, "/localization/kinematic_state", self._on_odom, 1)
        self.create_subscription(Control, "/control/command/control_cmd", self._on_cmd, 10)
        self.ref: Trajectory | None = None
        self.create_timer(0.1, self._tick)

    def _on_odom(self, msg: Odometry) -> None:
        self.odom = msg

    def _on_cmd(self, _msg: Control) -> None:
        self.n_cmd += 1

    def _tick(self) -> None:
        now = self.get_clock().now().to_msg()
        gear = GearCommand(command=GearCommand.DRIVE)
        gear.stamp = now
        self.pub_gear.publish(gear)
        if self.ref is not None:
            self.ref.header.stamp = now
            self.pub_ref.publish(self.ref)

    def init_pose(self) -> None:
        pose = PoseWithCovarianceStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.pose.orientation.w = 1.0
        self.pub_pose.publish(pose)
        tw = TwistStamped()
        tw.header.frame_id = "base_link"
        tw.header.stamp = pose.header.stamp
        self.pub_twist.publish(tw)

    def state(self) -> tuple[float, float, float]:
        assert self.odom is not None
        p = self.odom.pose.pose.position
        return p.x, p.y, self.odom.twist.twist.linear.x


def spin_until(node: Driver, cond, timeout: float, procs) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        for name, p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"{name} exited with code {p.returncode}")
        if cond():
            return True
    return False


def main() -> int:
    if MINI:
        procs = [
            (name, subprocess.Popen(cmd, start_new_session=True, env=mini_env()))
            for name, cmd in mini_cmds()
        ]
    else:
        for b in (SIM_BIN, CTRL_BIN):
            if not os.access(b, os.X_OK):
                print(f"FAIL: missing executable {b}", file=sys.stderr)
                return 1
        procs = [
            ("simulator", subprocess.Popen(sim_cmd(), start_new_session=True)),
            ("controller", subprocess.Popen(ctrl_cmd(), start_new_session=True)),
        ]
    rclpy.init()
    node = Driver()
    try:
        # The simulator publishes nothing until it has an initial pose: place the car at the
        # origin, at rest, and repeat until its odometry reports it there.
        last = [0.0]

        def at_origin() -> bool:
            if time.monotonic() - last[0] > 0.5:
                node.init_pose()
                last[0] = time.monotonic()
            if node.odom is None:
                return False
            x, y, _ = node.state()
            return math.hypot(x, y) < 0.1

        if not spin_until(node, at_origin, 30.0, procs):
            raise RuntimeError("no odometry at the initial pose from the simulator within 30 s")
        x_start = node.state()[0]

        # 1. drive
        node.ref = straight(-1.0, 60.0, 5.0)
        if not spin_until(node, lambda: node.n_cmd > 0, 15.0, procs):
            raise RuntimeError("controller published no control command within 15 s")

        def moving() -> bool:
            x, _, v = node.state()
            return v > 2.0 and x - x_start > 3.0

        if not spin_until(node, moving, 20.0, procs):
            x, y, v = node.state()
            raise RuntimeError(f"car did not drive off: x={x:.2f} y={y:.2f} v={v:.2f}")
        x, y, v = node.state()
        if abs(y) > 0.5:
            raise RuntimeError(f"lateral error {y:.2f} m on a straight reference")
        print(f"drive ok: x={x:.2f} m, y={y:.3f} m, v={v:.2f} m/s, {node.n_cmd} commands")

        # 2. stop (the safety gate's STOP trajectory: zero speed, 0.5-5 m ahead)
        node.ref = straight(node.state()[0] + 0.5, 4.5, 0.0, step=0.5)
        if not spin_until(node, lambda: node.state()[2] < 0.3, 15.0, procs):
            raise RuntimeError(f"car did not stop: v={node.state()[2]:.2f} m/s")
        print(f"stop ok: v={node.state()[2]:.2f} m/s at x={node.state()[0]:.2f} m")
        print(f"PASS: {'mini stack' if MINI else 'Autoware slice'} smoke test")
        return 0
    except RuntimeError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()
        for _, p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for _, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)


if __name__ == "__main__":
    sys.exit(main())
