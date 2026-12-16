# Autoware Integration: Failure Monitor and Safety Gate

Status: prototype. Integration with Autoware message types and topic names, and optionally
with a **slice of real Autoware 2.1.1**: its trajectory follower (MPC + PID) tracks the gated
trajectory and its `simple_planning_simulator` moves the car (`--autoware`, §4). No Autoware
perception or planning nodes are run. A first closed-loop comparison on one episode exists
(§4); the gate's effect over the benchmark is **not yet evaluated** (RQ5/H4, Phase 8).

## 1. Goal

Make the learned E2E policy and its introspection head usable as components of an Autoware-style
ROS 2 system, and add the missing reaction path:

- the policy publishes its plan as an `autoware_planning_msgs/Trajectory`;
- the introspection head becomes a **runtime monitor** that reports a calibrated failure
  probability on `/diagnostics`;
- a **safety gate** (C++) restricts the trajectory's velocity profile when the monitor warns,
  and fails safe when the monitor is silent.

## 2. Architecture

```text
               ┌──────────────── driveaware_autoware (Python, rclpy) ────────────────┐
 lightweight   │  Observation ─► policy (CNN+GRU) ─► waypoints ─► pure pursuit + PID │──► sim
 simulator  ──►│                    │ GRU state (detached)                           │
               │                    ▼                                                │
               │        introspection head + Platt ─► P(fail, 2 s) ─► OK/WARN/ERROR  │
               └───────┬─────────────────────────────────┬───────────────────────────┘
                       │ /planning/scenario_planning/     │ /diagnostics
                       │ trajectory (Trajectory)          │ "driveaware: e2e_failure_monitor"
                       ▼                                  ▼
               ┌──────────── driveaware_safety_gate (C++, rclcpp) ───────────┐
               │ NOMINAL / CAUTION / STOP mode machine (hysteresis, stale = STOP)
               └───────┬──────────────────────────────────┬──────────────────┘
                       │ /driveaware/safe_trajectory       │ /diagnostics
                       ▼                                   ▼ "driveaware: safety_gate"
             (Autoware control would consume this)   (diagnostic aggregation / MRM)
```

| Component | Language | Responsibility | Tested by |
|---|---|---|---|
| `driveaware.introspection.runtime` | Python | head + calibration + alarm rule, per step | `tests/introspection/test_runtime.py` (feature layout equals offline training) |
| `driveaware.interop.autoware` | Python | ego waypoints → map-frame trajectory fields | `tests/interop/test_autoware.py` |
| `ros2/driveaware_autoware` | Python | ROS adapter: sim, policy, publishers, RViz/debug image | manual run, rosbag |
| `ros2/driveaware_safety_gate` | C++17 | mode machine and velocity restriction | gtest `test/test_safety_gate.cpp` |

Design rules:
- **Logic is ROS-free; nodes are thin adapters.** Both the monitor and the gate can be unit-
  tested without a ROS graph and reused with another middleware.
- **The policy contract is unchanged.** The policy still sees only `Observation`s. Pose, map and
  actors are read from the simulator to stand in for localisation and for visualisation.
- **The monitor does not alter driving; the gate does.** This keeps B/C equivalence (D12) and puts
  every behavioural change in one small, testable component.

## 3. Safety concept of the gate

| Monitor input | Gate mode | Trajectory velocity |
|---|---|---|
| OK | NOMINAL | unchanged |
| WARN (p > threshold for 2 steps) | CAUTION | capped at `caution_speed` (3 m/s) |
| ERROR (p ≥ 0.5 for 2 steps) | STOP | `max(0, v0 − a·t)` with `a = stop_decel` (2.5 m/s²) |
| no status for > 0.5 s, or never received | STOP | as above (fail-safe) |

- Escalation is immediate. De-escalation requires the lower request to hold for 1 s without
  interruption, to suppress alarm flicker (≈ 19 alarm onsets/km at the evaluated operating point).
- The gate starts in STOP until the monitor has been heard from.
- Positions are never changed, only the velocity profile. The gate cannot steer the vehicle into
  a new path, which keeps its failure modes simple.

Open questions (research, not engineering): the cost of CAUTION in progress and false
interventions, and whether a matched constant slowdown does as well (D16). Counterfactual
replays from simulator snapshots (D15) can show whether an intervention was necessary.

### First observation (one episode, not a result)

Test episode 36 (benchmark v2, policy seed 0), run through both nodes:

| Run | Monitor and gate | Outcome |
|---|---|---|
| `follow_gate:=false` | WARN 2.5 s before impact; gate CAUTION, then STOP 1.4 s before | collision with a vehicle in a right turn at t = 14.0 s, identical to the offline rollout |
| `follow_gate:=true` | the same alarms; the gate caps the speed, then commands a stop around t ≈ 12 s | the first collision is avoided; after the gate releases, the car collides at t = 42.0 s |

The gate postponed the failure here but did not prevent it, which is why its value has to be
measured over the full 150 routes against matched controls (D16).
With the gate in the loop, the run is no longer bit-reproducible, because the gate's
cap arrives asynchronously over ROS.

## 4. Real Autoware control slice

`scripts/run_autoware_demo.sh --autoware` replaces the monitor's kinematic model and
pure-pursuit controller with two Autoware 2.1.1 nodes, built from source by
`scripts/setup_autoware_slice.sh` (pinned versions, no sudo, no PCL; see
[ros2/README.md](../ros2/README.md)):

| Autoware node | Role here | Inputs → outputs |
|---|---|---|
| `autoware_trajectory_follower_node` (`controller_node_exe`) | MPC lateral + PID longitudinal control | `/driveaware/safe_trajectory`, odometry, steering, acceleration, operation mode → `/control/command/control_cmd` |
| `autoware_simple_planning_simulator` | vehicle model `DELAY_STEER_ACC_GEARED` (0.1 s actuator delays) | control command, gear, initial pose → `/localization/kinematic_state`, steering, acceleration, `/tf` |

The lightweight simulator keeps the world (camera, actors, signals, event detection) and takes
the ego pose from Autoware each 0.1 s step (`DriveAwareEnv.step_external`, interpolated over
the substeps so collision checks keep their resolution). The safety gate is now on the real
control path: Autoware's controller consumes only the gated trajectory.

Three interface details mattered, all on the trajectory contract rather than in the gate's logic:
the gate fills `acceleration_mps2` to match its restricted profile (the PID uses it as
feedforward; without it, STOP was tracked at about −0.5 m/s² instead of −2.5 m/s²); the first
point carries the planned speed (the PID tracks the nearest point, which would otherwise hold
the car at standstill); and the stop trajectory used between episodes has spaced points.

### Closed-loop comparison on one episode (not a benchmark result)

Test episode 36 (benchmark v2, policy seed 0), 10 runs per mode, Autoware control. In
`--observe`, the controller tracks the policy's plan and the gate only reports.

| Mode | Outcome (10 runs) | Impact speed, median (range) | First WARN before the end |
|---|---|---|---|
| observe (gate not applied) | 9 collisions, 1 route completed | 5.3 m/s (5.1–5.4) | 2.6 s |
| act (gate applied) | 9 collisions, 1 stop without contact | 4.7 m/s (1.0–4.9) | 2.7 s |

Every gated impact was slower than every ungated one, so the gate reduces impact speed here.
It did not prevent the collision: CAUTION only caps the speed at 3 m/s, and STOP (monitor
ERROR, p ≥ 0.5) arrives about 0.5 s before contact. Outcomes vary between runs because the
Autoware nodes run in real time, asynchronously to the 10 Hz monitor. What has to follow is the
paired benchmark evaluation (Phase 8), and a check of whether an earlier or stronger reaction
to WARN pays off against its false-alarm cost.

<p align="center">
  <img src="assets/autoware_slice_observe.gif" alt="Episode 36 driven by Autoware's MPC/PID controller with the gate not applied: the monitor warns, the gate's STOP is ignored, and the car hits the vehicle in the junction at about 5.3 m/s" width="420">
  <img src="assets/autoware_slice_act.gif" alt="The same episode with the gate applied: Autoware's controller tracks the gated trajectory, slows down on CAUTION and brakes on STOP, and the car hits the vehicle at about 4.8 m/s" width="420">
  <br>
  <sub>Left: observe (gate not applied). Right: act (Autoware tracks the gated trajectory).
  Both are typical runs of the 10 above.</sub>
</p>

<p align="center">
  <img src="assets/autoware_rviz.gif" alt="RViz2 view of an Autoware-driven run with the gate applied: actor boxes, ego coloured by risk level, label with probability, gate mode and speed, and the camera/risk panel" width="560">
  <br>
  <sub>The same setup in RViz2 (<code>--autoware --rviz</code>), gate applied; this run hit the
  vehicle at 4.4 m/s, 2.8 s after the first WARN.</sub>
</p>

### Autoware-style mini stack (`--mini`)

For machines without the slice, `run_autoware_demo.sh --mini` replaces Autoware's two nodes by
the project's own `mini_controller_node` and `mini_vehicle_node` (same topics, remaps and
parameter files; pure pursuit + PID with 0.2 s delay compensation, a vehicle with Autoware's
dead time and lag). It is **not Autoware code** and is labelled so; it needs only the message
packages and runs in the fast CI job (`smoke_test.py --mini`). Two lessons from building it:
Autoware's default pure-pursuit lookahead (2.2 s × v) reaches past the end of the policy's 2 s
trajectories and cuts corners, so the project controller's lookahead is used; and without delay
compensation the tracker reacted visibly differently from both the project's controller and
Autoware's MPC. Its offline twin (`scripts/eval_mini_stack.py`) re-ran Phase 8 over all 450
paired test episodes: acting on the warning still lowers failures, by 8.7 points [4.2, 13.1]
instead of 17.3 (`docs/results.md`, "Robustness: Autoware-style actuation").

## 5. Data path

`scripts/run_autoware_demo.sh --record` writes an MCAP rosbag to `experiments/bags/` with
the trajectories, `/diagnostics`, odometry, TF, the failure probability and the debug image.
The same topic set on a vehicle gives the data needed to:
- recompute the monitor's metrics on real logs (labels from logged disengagements and events);
- retrain or recalibrate the head, which is mandatory whenever the policy changes (§6 of the
  research plan).

## 6. Transfer to other platforms

The monitor needs three things from a platform: access to the policy's internal state, a
failure definition with a horizon, and a calibration split. The gate needs a trajectory with
a velocity profile. Neither assumes road geometry.

| Platform | What changes | What stays |
|---|---|---|
| Road shuttle (Autoware) | vehicle model/controller, real sensors, failure labels from logs and safety driver takeovers | monitor, calibration, gate, diagnostics contract |
| Agricultural vehicle | failures = row/track deviation, implement collision, slope; slower speeds → smaller `caution_speed` | same |
| Unmanned surface vessel | no lanes; failures = CPA/TCPA violation, geofence breach; drift dominates → STOP becomes station-keeping | same structure; gate action is platform-specific |

## 7. Verification and CI

- `.github/workflows/ci.yml`:
  - **python** job: ruff, ruff format, mypy, pytest on CPU torch;
  - **ros2** job (`ros:humble` container): builds `autoware_planning_msgs` and the gate, then runs
    the gtest suite through `colcon test`;
  - **autoware-slice** job (`ros:humble` container), so the real-Autoware path cannot break
    silently: fetches and patches the pinned Autoware 2.1.1 sources
    (`SOURCES_ONLY=1 scripts/setup_autoware_slice.sh`), installs system packages with `rosdep`
    for exactly the packages the slice builds, builds the slice with the same script, builds
    `driveaware_safety_gate` and `driveaware_autoware` against it, and runs a headless
    closed-loop smoke test (`ros2/autoware_slice/smoke_test.py`): Autoware's simulator and
    controller with the repo's parameter files, a straight reference at 5 m/s (the car must drive
    off, > 2 m/s, lateral error < 0.5 m), then the gate's STOP profile (the car must stop,
    < 0.3 m/s). The workspace (sources, build, install, from-source libraries) is cached with a
    key on the hash of the setup script and the patches: the first run builds everything
    (about 1.5–2 h on a hosted runner), later runs rebuild incrementally. The workflow also runs
    weekly and on demand, to catch drift in the `ros:humble` image and the apt packages.
- The C++ gate is built with `-Wall -Wextra -Wpedantic -Werror`.

The CI steps run locally the same way (after building the slice once):

```bash
source ~/ros2_humble/install/setup.bash && source ~/autoware_lite_ws/install/setup.bash
export LD_LIBRARY_PATH=~/autoware_lite_ws/deps/install/lib:$LD_LIBRARY_PATH
python3 ros2/autoware_slice/smoke_test.py    # PASS: drive ok … stop ok …
```

## 8. Limitations

- The world is the lightweight simulator, not AWSIM. With `--autoware` the vehicle dynamics and
  control are Autoware's, but the pose is simulator ground truth (no localisation) and there is
  no Autoware perception or planning.
- The gate's closed-loop effect has been measured on one episode only (§4). Its effect on safety
  and progress over the benchmark needs the paired, matched-speed evaluation of Phase 8.
- The Autoware slice is not built in CI (30–40 min); CI covers the gate and the Python logic.
- The ERROR level (p ≥ 0.5) is a demo choice. Only the WARN operating point was evaluated
  (AUROC 0.97, about 19 false alarms/km, on benchmark v1/v2).
- Introspection is trained for one policy. A changed policy needs new rollouts and recalibration.
