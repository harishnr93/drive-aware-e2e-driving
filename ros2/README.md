# ROS 2 / Autoware packages

Two packages connect the drive-aware E2E policy to Autoware interfaces. The design, safety
concept and limitations are described in [docs/autoware_integration.md](../docs/autoware_integration.md).

| Package | Language | What it does |
|---|---|---|
| `driveaware_autoware` | Python (rclpy) | Runs the simulator with the policy and the introspection head. Publishes the plan as `autoware_planning_msgs/Trajectory` and the failure monitor on `/diagnostics`. Also holds the Autoware-style mini stack nodes (`--mini`). |
| `driveaware_safety_gate` | C++17 (rclcpp) | NOMINAL / CAUTION / STOP mode machine. Restricts the trajectory's velocity profile when the monitor warns; stops if the monitor goes silent. |

## Topics

| Topic | Type | Publisher |
|---|---|---|
| `/planning/scenario_planning/trajectory` | `autoware_planning_msgs/Trajectory` | monitor node (policy plan, map frame, 11 points 0.2 s apart) |
| `/driveaware/safe_trajectory` | `autoware_planning_msgs/Trajectory` | safety gate (same path, restricted velocities) |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | `driveaware: e2e_failure_monitor` (OK/WARN/ERROR + probability), `driveaware: safety_gate` (mode) |
| `/driveaware/safety_gate/mode` | `std_msgs/String` | safety gate mode, latched (read by the monitor for its debug outputs) |
| `/localization/kinematic_state` | `nav_msgs/Odometry` | monitor node (simulator ground truth); with `--autoware`: Autoware's simulator |
| `/driveaware/failure_probability` | `std_msgs/Float32` | monitor node |
| `/driveaware/trajectory_path` | `nav_msgs/Path` | monitor node (for stock RViz) |
| `/driveaware/debug/image` | `sensor_msgs/Image` | monitor node (camera, top-down view, risk bar) |
| `/driveaware/markers` | `visualization_msgs/MarkerArray` | monitor node (actors, ego, risk text) |
| `/driveaware/map_markers` | `visualization_msgs/MarkerArray` | monitor node (lanes and route, latched: sent once per episode) |
| `/tf` | `map → base_link` | monitor node; with `--autoware`: Autoware's simulator |
| `/control/command/control_cmd` | `autoware_control_msgs/Control` | `--autoware` only: Autoware's trajectory follower (MPC + PID) |

`base_link` is the rear-axle centre, x forward, y left: Autoware's convention and the
project's ego frame.

## Setup (once)

```bash
# Autoware message packages only (about 2 min; control/vehicle are needed by --mini only)
mkdir -p ~/autoware_msgs_ws/src && cd ~/autoware_msgs_ws/src
git clone --depth 1 https://github.com/autowarefoundation/autoware_msgs.git
cd .. && source ~/ros2_humble/install/setup.bash          # or /opt/ros/humble/setup.bash
colcon build --packages-up-to autoware_planning_msgs autoware_control_msgs autoware_vehicle_msgs

# Policy and introspection head: benchmark v2, seed 0 (resumable, about 1 h incl. .venv)
cd <repo> && bash scripts/prepare_autoware_demo.sh
```

## Run

```bash
bash scripts/run_autoware_demo.sh --rviz                    # monitor + gate + RViz2
bash scripts/run_autoware_demo.sh --record                  # + MCAP rosbag in experiments/bags/
bash scripts/run_autoware_demo.sh -p follow_gate:=true      # the gate's speed limit drives the car
bash scripts/run_autoware_demo.sh -p episode:=3 -p loop:=false -p gif_path:=docs/assets/autoware_monitor.gif
ros2 topic echo /diagnostics                                # in another shell
```

Monitor node parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `head_checkpoint` | set by the launcher | introspection head checkpoint |
| `policy_checkpoint` | taken from the head checkpoint | policy checkpoint |
| `eval_config` | `configs/evaluation/closed_loop_v2.yaml` | evaluation config with the scenario sets |
| `scenario_set` | `test_id` | which scenario set to drive |
| `episode` | `0` | first episode |
| `loop` | `true` | continue with the next episode |
| `real_time_factor` | `1.0` | simulation speed relative to real time |
| `follow_gate` | `false` | let the gate's speed limit drive the car (internal vehicle) |
| `vehicle` | `internal` | `autoware`: the ego is moved by Autoware's simulator and controller |
| `gif_path`, `gif_stride`, `gif_scale` | off, `2`, `0.75` | write a GIF of the first episode |

Gate parameters:

| Parameter | Default |
|---|---|
| `caution_speed` | 3.0 m/s |
| `stop_decel` | 2.5 m/s² |
| `release_hold_s` | 1.0 s |
| `stale_timeout_s` | 0.5 s |
| `monitor_status_name` | `driveaware: e2e_failure_monitor` |

The launcher overrides these paths with `ROS_SETUP`, `AUTOWARE_MSGS_WS`, `ROS_WS` (where the
gate is built), `AUTOWARE_WS` (the Autoware slice) and `HEAD`. The monitor's `vehicle`
parameter (`internal` | `autoware`) is set by `--autoware`.

The monitor node runs under the project's `.venv` Python with the ROS paths added. Both use
Python 3.10, and ROS must be built against the same NumPy major version as the venv.

## Real Autoware control (`--autoware`)

With `--autoware`, the car is driven by two nodes of **Autoware 2.1.1** instead of the monitor's
built-in kinematic model and pure-pursuit controller:

```text
policy ─► /planning/scenario_planning/trajectory ─► safety gate ─► /driveaware/safe_trajectory
                                                                          │
      autoware_trajectory_follower_node (MPC lateral + PID longitudinal) ◄┘
                 │ /control/command/control_cmd
                 ▼
      autoware_simple_planning_simulator (DELAY_STEER_ACC_GEARED) ─► /localization/kinematic_state, /tf
                 │
monitor node ◄───┘  ego pose → lightweight world (actors, signals, events) → next observation
```

The lightweight simulator still provides the world (camera image, other actors, traffic lights)
and detects collisions; it takes the ego pose from Autoware (`DriveAwareEnv.step_external`). The
monitor also publishes what Autoware's controller needs from the rest of the stack: a latched
`/system/operation_mode/state` (AUTONOMOUS), the DRIVE gear and the initial pose per episode.

```bash
# once (about 30-40 min, no sudo, ~6 GB RAM): clone Autoware 2.1.1 (pinned) and build the slice
bash scripts/setup_autoware_slice.sh                   # into ~/autoware_lite_ws (AUTOWARE_WS)

bash scripts/run_autoware_demo.sh --autoware --rviz -p episode:=36 -p loop:=false   # gate applied
bash scripts/run_autoware_demo.sh --autoware --observe -p episode:=36 -p loop:=false   # baseline
```

<p align="center">
  <img src="../docs/assets/autoware_rviz.gif" alt="RViz2 during an Autoware-driven run with the gate applied: lanes, route, actor boxes, ego coloured by risk, camera and risk panel" width="560">
</p>

RViz (`--rviz`) shows the lanes and route, actors as boxes of their real size, the ego coloured
by risk level (green OK, amber WARN, red ERROR), the predicted path, a label with probability,
gate mode and speed, and the camera / top-down / risk image. In `--autoware` mode the ego pose
and `/tf` come from Autoware's simulator.

`--observe` lets the controller track the policy's own plan; the gate still runs and reports
(the debug image shows `gate … (not applied)`). The slice needs packages that a bare ROS 2
Humble lacks; `setup_autoware_slice.sh` builds them from source (GeographicLib, pugixml, glog,
range-v3, Lanelet2, diagnostic_updater, osqp_vendor, tl_expected) and applies two small
patches in `ros2/autoware_slice/` (no PCL in `autoware_utils`; Lanelet2 without the Boost
filesystem/program_options libraries). Parameters for the vehicle, the simulator and the
controller are in `driveaware_autoware/config/`.

The trajectory carries `acceleration_mps2` consistent with its speeds (the monitor fills it for
the plan, the gate for the restricted profile), because Autoware's PID uses it as feedforward;
without it the STOP profile was tracked at about −0.5 m/s² instead of −2.5 m/s². The first
point carries the planned speed, not the current one, or the PID would hold the car at standstill.

## Autoware-style mini stack (`--mini`)

A light alternative to the real slice: two small Python nodes of this project take the place of
Autoware's controller and simulator, with the same topics, remaps and parameter files. It needs
only the Autoware message packages (`autoware_control_msgs`, `autoware_vehicle_msgs`), no
Autoware build. **It is not Autoware code**; the real slice above stays the reference.

| Node | Stands in for | What it does |
|---|---|---|
| `mini_controller_node` | `autoware_trajectory_follower_node` | pure pursuit on the pose predicted 0.2 s ahead (actuator delay compensation, as Autoware's MPC), PID on the nearest point's speed with its acceleration as feedforward; 30 Hz |
| `mini_vehicle_node` | `simple_planning_simulator` (`DELAY_STEER_ACC_GEARED`) | 0.1 s dead time and 0.1 s first-order lag on steering and acceleration, steering rate limit, forward gear only, kinematic bicycle; 40 Hz; parameters from `simulator.param.yaml` |

```bash
bash scripts/run_autoware_demo.sh --mini --rviz -p episode:=36 -p loop:=false   # gate applied
bash scripts/run_autoware_demo.sh --mini --observe -p episode:=36 -p loop:=false
python3 ros2/autoware_slice/smoke_test.py --mini    # headless drive/stop check (CI: ros2 job)
```

The logic lives in `src/driveaware/interop/mini_stack.py` (no ROS, unit-tested). The same code
also drives the offline evaluator `scripts/eval_mini_stack.py`, which re-runs the Phase 8 arms
over all test routes with the car moved by the mini stack: deterministic, paired, and free of
real-time effects (results in `docs/results.md`, "Robustness: Autoware-style actuation").

Real-time runs depend on the machine: on a loaded CPU the monitor can miss its 0.5 s deadline
and the gate then fails safe to STOP (`monitor silent` in the log). Limit PyTorch's threads
(`OMP_NUM_THREADS=2`) when other jobs run. For measurements, use the offline evaluator.

## Tests

```bash
cd ~/driveaware_ros_ws && colcon build --base-paths <repo>/ros2 --packages-select driveaware_safety_gate
colcon test --base-paths <repo>/ros2 --packages-select driveaware_safety_gate && colcon test-result --verbose
```

Python logic used by the monitor node is tested in `tests/introspection/test_runtime.py` and
`tests/interop/test_autoware.py`. CI runs both suites (`.github/workflows/ci.yml`).
The `autoware-slice` CI job builds the Autoware slice with `scripts/setup_autoware_slice.sh`
and runs the headless closed-loop smoke test `ros2/autoware_slice/smoke_test.py` (simulator +
controller: drive off, then stop); see `docs/autoware_integration.md`, section 7.
