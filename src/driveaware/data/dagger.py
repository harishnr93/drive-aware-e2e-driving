"""DAgger data collection (Phase 9: competent driver).

The current policy drives. Each ``label_every``-th frame is labelled with the trajectory the
expert would drive from exactly that state: the simulator state is snapshotted
(``get_state``), restored in a second, non-rendering simulator, and the expert drives the label
horizon (10 waypoints x 0.2 s) there. The label therefore has the same definition as the
behaviour-cloning labels (future rear-axle positions in the ego frame at t), only the start state
comes from the policy's own distribution. A label whose look-ahead ends the episode or contains
a failure event is discarded.

To keep episodes long enough to reach later, harder states, the expert takes over for
``takeover_s`` when the policy is about to fail (lateral offset beyond ``takeover_lateral`` or
the expert wants to brake hard), as in HG-DAgger. Frames driven by the expert are recorded too
(``takeover`` flag); their labels are expert labels like every other frame.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np

from driveaware.core.frames import world_to_ego
from driveaware.core.timing import TimingConfig
from driveaware.core.types import EventType
from driveaware.data.collection import SCHEMA_VERSION, EpisodeData, EpisodeRequest
from driveaware.expert.expert import RuleBasedExpert
from driveaware.sim.lightweight.env import LightweightDrivingSim, SimConfig

FAILURES = {
    EventType.COLLISION,
    EventType.OFF_ROAD,
    EventType.ROUTE_DEVIATION,
    EventType.STALL,
    EventType.RED_LIGHT,
}


@dataclass(frozen=True)
class DaggerConfig:
    label_every: int = 3  # control steps between labelled frames
    takeover_lateral: float = 1.0  # m: expert takes over beyond this route offset
    takeover_brake: float = 2.5  # m/s: ... or if its target speed is this far below ego speed
    takeover_s: float = 1.5  # s of expert control per takeover


def expert_label(
    label_sim: LightweightDrivingSim, blob: bytes, expert: RuleBasedExpert, timing: TimingConfig
) -> np.ndarray | None:
    """[N, 2] expert waypoints from the snapshotted state, or None if not a clean window."""
    res = label_sim.set_state(blob)
    anchor = res.privileged.ego_pose
    stride, num = timing.waypoint_stride, timing.num_waypoints
    poses = []
    for k in range(1, stride * num + 1):
        if res.done:
            return None
        res = label_sim.step(expert(res))
        if any(e.type in FAILURES for e in res.events):
            return None
        if k % stride == 0:
            p = res.privileged.ego_pose
            poses.append((p.x, p.y))
    return world_to_ego(np.asarray(poses), anchor).astype(np.float32)


def collect_dagger_episode(
    req: EpisodeRequest,
    policy,
    cfg: DaggerConfig = DaggerConfig(),
    sim: LightweightDrivingSim | None = None,
    label_sim: LightweightDrivingSim | None = None,
) -> EpisodeData:
    sim = sim or LightweightDrivingSim(SimConfig())
    label_sim = label_sim or LightweightDrivingSim(SimConfig(render=False))
    timing = sim.cfg.timing
    res = sim.reset(req.spec)
    label_sim.reset(req.spec)
    policy.reset()
    expert = RuleBasedExpert()
    expert.reset()
    nan_wp = np.full((timing.num_waypoints, 2), np.nan, np.float32)
    rec: dict[str, list] = {
        k: []
        for k in (
            "images",
            "timestamp",
            "speed",
            "command",
            "target_point",
            "ego_pose",
            "route_progress",
            "route_lateral",
            "label_waypoints",
            "expert_action",
            "applied_action",
            "takeover",
        )
    }
    events: list[tuple[int, int, float]] = []
    takeover_until = -1.0
    n_takeovers = 0
    step = 0
    while True:
        obs, p = res.observation, res.privileged
        rec["images"].append(obs.image)
        rec["timestamp"].append(obs.timestamp)
        rec["speed"].append(obs.speed)
        rec["command"].append(int(obs.command))
        rec["target_point"].append(obs.target_point)
        rec["ego_pose"].append((p.ego_pose.x, p.ego_pose.y, p.ego_pose.yaw))
        rec["route_progress"].append(p.route_progress)
        rec["route_lateral"].append(p.route_lateral)
        label = None
        if not res.done and step % cfg.label_every == 0:
            label = expert_label(label_sim, sim.get_state(), copy.deepcopy(expert), timing)
        rec["label_waypoints"].append(nan_wp if label is None else label)
        if res.done:
            break
        e_action = expert(res)  # keeps the expert's controller state current for takeovers
        p_action = policy(obs)
        v = obs.speed
        hazard = abs(p.route_lateral) > cfg.takeover_lateral or (
            expert.last_decision.target_speed < v - cfg.takeover_brake
        )
        if hazard and obs.timestamp >= takeover_until:
            takeover_until = obs.timestamp + cfg.takeover_s
            n_takeovers += 1
        expert_drives = obs.timestamp < takeover_until
        action = e_action if expert_drives else p_action
        rec["expert_action"].append((e_action.steer, e_action.throttle, e_action.brake))
        rec["applied_action"].append((action.steer, action.throttle, action.brake))
        rec["takeover"].append(expert_drives)
        res = sim.step(action)
        step += 1
        events += [(step, int(e.type), e.timestamp) for e in res.events]

    nan3 = (np.nan, np.nan, np.nan)
    n = len(rec["images"])
    arrays = {
        "images": np.stack(rec["images"]).astype(np.uint8),
        "timestamp": np.asarray(rec["timestamp"], np.float64),
        "speed": np.asarray(rec["speed"], np.float32),
        "command": np.asarray(rec["command"], np.int8),
        "target_point": np.asarray(rec["target_point"], np.float32),
        "ego_pose": np.asarray(rec["ego_pose"], np.float64),
        "route_progress": np.asarray(rec["route_progress"], np.float32),
        "route_lateral": np.asarray(rec["route_lateral"], np.float32),
        "label_waypoints": np.stack(rec["label_waypoints"]).astype(np.float32),
        "expert_action": np.asarray(rec["expert_action"] + [nan3], np.float32),
        "applied_action": np.asarray(rec["applied_action"] + [nan3], np.float32),
        "takeover": np.asarray(rec["takeover"] + [False], bool),
        "perturbed": np.zeros(n, bool),
        "event_frame": np.asarray([e[0] for e in events], np.int32),
        "event_type": np.asarray([e[1] for e in events], np.int8),
        "event_time": np.asarray([e[2] for e in events], np.float64),
    }
    types = {EventType(t).name for t in arrays["event_type"]}
    meta = {
        "schema_version": SCHEMA_VERSION,
        "kind": "dagger",
        "split": req.split,
        "episode_id": req.episode_id,
        "spec": asdict(req.spec),
        "num_frames": n,
        "num_labelled": int(np.isfinite(arrays["label_waypoints"]).all(axis=(1, 2)).sum()),
        "outcome": EventType(arrays["event_type"][-1]).name if len(events) else "NONE",
        "events": sorted(types),
        # Labels come from the expert in a cloned simulator, so the episode stays usable even
        # if the policy failed; the dataset's expert-failure filter must not drop it.
        "expert_failure": False,
        "policy_failure": bool(types & {t.name for t in FAILURES}),
        "takeovers": n_takeovers,
        "takeover_fraction": float(arrays["takeover"][:-1].mean()) if n > 1 else 0.0,
        "route_length": float(res.privileged.route_length),
        "final_progress": float(res.privileged.route_progress),
        "noise": False,
        "noise_seed": req.noise_seed,
        "perturbed_fraction": 0.0,
    }
    return EpisodeData(arrays, meta)
