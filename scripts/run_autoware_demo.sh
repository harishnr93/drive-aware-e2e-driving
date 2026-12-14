#!/usr/bin/env bash
# Run the drive-aware failure monitor (Python) and the safety gate (C++) on Autoware interfaces.
#   bash scripts/run_autoware_demo.sh                          # monitor + gate
#   bash scripts/run_autoware_demo.sh --rviz --record          # + RViz2, + MCAP rosbag
#   bash scripts/run_autoware_demo.sh -p episode:=4 -p loop:=false -p gif_path:=demo.gif
#   bash scripts/run_autoware_demo.sh --autoware               # real Autoware simulator + controller
#   bash scripts/run_autoware_demo.sh --autoware --observe     # controller ignores the gate (baseline)
#   bash scripts/run_autoware_demo.sh --mini [--observe]       # Autoware-style mini stack instead
#   bash scripts/run_autoware_demo.sh --stop                   # stop leftovers of earlier runs
# Unknown arguments are passed to the monitor node as ROS arguments.
# Needs: ROS 2 Humble (ROS_SETUP), autoware_msgs built in AUTOWARE_MSGS_WS, .venv, and the
# introspection head from scripts/prepare_autoware_demo.sh (or HEAD=/path/to/head.pt).
# The C++ gate is built on first use into ROS_WS (outside the repository).
# --autoware: the ego car is driven by real Autoware nodes instead of the built-in kinematic
# model: autoware_trajectory_follower_node (MPC lateral + PID longitudinal) tracks the gated
# trajectory and autoware_simple_planning_simulator moves the car. They come from an Autoware
# workspace (AUTOWARE_WS, see ros2/README.md); the monitor runs with vehicle:=autoware.
# --mini: same topics, but the car is driven by the project's own Autoware-style mini stack
# (mini_vehicle_node + mini_controller_node, Python; pure pursuit + PID, delayed vehicle model)
# instead of Autoware's nodes. Needs only autoware_control_msgs and autoware_vehicle_msgs in
# AUTOWARE_MSGS_WS, no Autoware build. It is not Autoware code.
# Ctrl+C stops every process this script started. With --rviz and loop:=false, RViz stays
# open after the episode until its window is closed.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROS_SETUP="${ROS_SETUP:-$HOME/ros2_humble/install/setup.bash}"
AUTOWARE_MSGS_WS="${AUTOWARE_MSGS_WS:-$HOME/autoware_msgs_ws}"
ROS_WS="${ROS_WS:-$HOME/driveaware_ros_ws}"
AUTOWARE_WS="${AUTOWARE_WS:-$HOME/autoware_lite_ws}"
GATE_BIN="$ROS_WS/install/driveaware_safety_gate/lib/driveaware_safety_gate/safety_gate_node"
TRAJ=/planning/scenario_planning/trajectory
SAFE_TRAJ=/driveaware/safe_trajectory
# Processes of this demo, matched on the program and its first arguments only, so a shell,
# editor or grep whose command line merely mentions these names is never matched.
demo_pids() {
  ps -eo pid=,args= | awk '
    $2 ~ /\/safety_gate_node$/ ||
    $2 ~ /\/autoware_simple_planning_simulator_node$/ ||
    $2 ~ /\/autoware_trajectory_follower_node\/controller_node_exe$/ ||
    ($2 ~ /python[0-9.]*$/ && $3 == "-m" && $4 ~ /^driveaware_autoware\.(monitor|mini_controller|mini_vehicle)_node$/) ||
    ($2 ~ /(^|\/)rviz2$/ && $4 ~ /driveaware_autoware\/rviz\/demo\.rviz$/) { print $1 }'
}

RVIZ=0; RECORD=0; STOP=0; AUTOWARE=0; MINI=0; OBSERVE=0; ARGS=()
for a in "$@"; do
  case "$a" in
    --rviz) RVIZ=1 ;;
    --record) RECORD=1 ;;
    --stop) STOP=1 ;;
    --autoware) AUTOWARE=1 ;;
    --mini) MINI=1 ;;
    --observe) OBSERVE=1 ;;
    *) ARGS+=("$a") ;;
  esac
done

if [ "$STOP" = 1 ] || [ -n "$(demo_pids)" ]; then
  if [ "$STOP" = 0 ]; then
    echo "Another demo is still running (two monitors or gates would share /diagnostics):" >&2
    ps -o pid=,cmd= -p "$(demo_pids | paste -sd,)" | cut -c1-110 >&2
    echo "Stop it with Ctrl+C in its terminal, or: bash scripts/run_autoware_demo.sh --stop" >&2
    exit 1
  fi
  P="$(demo_pids)"
  if [ -n "$P" ]; then
    # shellcheck disable=SC2086
    kill -TERM $P 2>/dev/null || true
    for _ in $(seq 20); do [ -z "$(demo_pids)" ] && break; sleep 0.25; done
    P="$(demo_pids)"
    # shellcheck disable=SC2086
    [ -n "$P" ] && kill -KILL $P 2>/dev/null || true
  fi
  echo "demo processes stopped"
  exit 0
fi

# shellcheck disable=SC1090
source "$ROS_SETUP"
# shellcheck disable=SC1091
source "$AUTOWARE_MSGS_WS/install/setup.bash"
HEAD="${HEAD:-$(ls "$ROOT"/experiments/*_introspection_v2/introspection_head_seed0.pt 2>/dev/null | sort | tail -1)}"
[ -n "$HEAD" ] || { echo "no introspection head; run scripts/prepare_autoware_demo.sh first" >&2; exit 1; }

if [ ! -x "$GATE_BIN" ]; then
  mkdir -p "$ROS_WS"
  ( cd "$ROS_WS" && colcon build --base-paths "$ROOT/ros2" --packages-select driveaware_safety_gate )
fi
# shellcheck disable=SC1091
source "$ROS_WS/install/setup.bash"
if [ "$AUTOWARE" = 1 ]; then
  [ -f "$AUTOWARE_WS/install/setup.bash" ] || {
    echo "no Autoware workspace at $AUTOWARE_WS (see ros2/README.md)" >&2; exit 1; }
  # shellcheck disable=SC1091
  source "$AUTOWARE_WS/install/setup.bash"
  # libraries built from source next to the workspace (GeographicLib, pugixml), if any
  [ -d "$AUTOWARE_WS/deps/install/lib" ] && export LD_LIBRARY_PATH="$AUTOWARE_WS/deps/install/lib:$LD_LIBRARY_PATH"
  CFG="$ROOT/ros2/driveaware_autoware/config"
  SIM_BIN="$AUTOWARE_WS/install/autoware_simple_planning_simulator/lib/autoware_simple_planning_simulator/autoware_simple_planning_simulator_node"
  CTRL_PKG="$AUTOWARE_WS/install/autoware_trajectory_follower_node"
  CTRL_BIN="$CTRL_PKG/lib/autoware_trajectory_follower_node/controller_node_exe"
  CTRL_PARAM="$CTRL_PKG/share/autoware_trajectory_follower_node/param"
  for b in "$SIM_BIN" "$CTRL_BIN"; do
    [ -x "$b" ] || { echo "missing $b: build the Autoware workspace first" >&2; exit 1; }
  done
  ARGS=(-p vehicle:=autoware "${ARGS[@]}")
  # --observe: the controller tracks the policy's plan; the gate still runs and reports.
  CTRL_REF="$SAFE_TRAJ"; FOLLOW=true
  [ "$OBSERVE" = 1 ] && { CTRL_REF="$TRAJ"; FOLLOW=false; }
  ARGS=(-p follow_gate:=$FOLLOW "${ARGS[@]}")
fi

if [ "$MINI" = 1 ]; then
  [ "$AUTOWARE" = 1 ] && { echo "--mini and --autoware are alternatives" >&2; exit 1; }
  CFG="$ROOT/ros2/driveaware_autoware/config"
  ARGS=(-p vehicle:=mini "${ARGS[@]}")
  CTRL_REF="$SAFE_TRAJ"; FOLLOW=true
  [ "$OBSERVE" = 1 ] && { CTRL_REF="$TRAJ"; FOLLOW=false; }
  ARGS=(-p follow_gate:=$FOLLOW "${ARGS[@]}")
fi

PIDS=()
BAG_PID=""
cleanup() {
  trap - EXIT INT TERM
  [ -n "$BAG_PID" ] && kill -INT "$BAG_PID" 2>/dev/null && wait "$BAG_PID" 2>/dev/null  # finalise bag
  for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done
  for _ in $(seq 20); do
    alive=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    sleep 0.25
  done
  for p in "${PIDS[@]}"; do kill -KILL "$p" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# The gate binary is started directly (not via `ros2 run`, whose wrapper would leave the real
# node orphaned when killed), so the PID below is the node itself.
"$GATE_BIN" --ros-args -r "~/input/trajectory:=$TRAJ" -r "~/output/trajectory:=$SAFE_TRAJ" \
  -r "~/output/mode:=/driveaware/safety_gate/mode" &
PIDS+=($!)
if [ "$AUTOWARE" = 1 ]; then
  "$SIM_BIN" --ros-args -r __node:=simple_planning_simulator \
    --params-file "$CFG/vehicle_info.param.yaml" --params-file "$CFG/simulator.param.yaml" \
    -r input/initialpose:=/initialpose3d -r input/initialtwist:=/initialtwist \
    -r input/ackermann_control_command:=/control/command/control_cmd \
    -r input/gear_command:=/control/command/gear_cmd \
    -r output/odometry:=/localization/kinematic_state \
    -r output/acceleration:=/localization/acceleration \
    -r output/steering:=/vehicle/status/steering_status \
    -r output/twist:=/vehicle/status/velocity_status \
    -r output/pose:=/localization/pose_with_covariance \
    -r output/control_mode_report:=/vehicle/status/control_mode \
    -r output/gear_report:=/vehicle/status/gears &
  PIDS+=($!)
  "$CTRL_BIN" --ros-args -r __node:=controller \
    --params-file "$CTRL_PARAM/trajectory_follower_node.param.yaml" \
    --params-file "$CTRL_PARAM/lateral/mpc.param.yaml" \
    --params-file "$CTRL_PARAM/lateral/pure_pursuit.param.yaml" \
    --params-file "$CTRL_PARAM/longitudinal/pid.param.yaml" \
    --params-file "$CFG/vehicle_info.param.yaml" --params-file "$CFG/controller.param.yaml" \
    -r "~/input/reference_trajectory:=$CTRL_REF" \
    -r "~/input/current_odometry:=/localization/kinematic_state" \
    -r "~/input/current_steering:=/vehicle/status/steering_status" \
    -r "~/input/current_accel:=/localization/acceleration" \
    -r "~/input/current_operation_mode:=/system/operation_mode/state" \
    -r "~/output/control_cmd:=/control/command/control_cmd" &
  PIDS+=($!)
fi
export PYTHONPATH="$ROOT/ros2/driveaware_autoware:$PYTHONPATH"
if [ "$MINI" = 1 ]; then
  "$ROOT/.venv/bin/python" -m driveaware_autoware.mini_vehicle_node --ros-args \
    -r __node:=simple_planning_simulator \
    --params-file "$CFG/vehicle_info.param.yaml" --params-file "$CFG/simulator.param.yaml" \
    -r input/initialpose:=/initialpose3d -r input/initialtwist:=/initialtwist \
    -r input/ackermann_control_command:=/control/command/control_cmd \
    -r output/odometry:=/localization/kinematic_state \
    -r output/acceleration:=/localization/acceleration \
    -r output/steering:=/vehicle/status/steering_status &
  PIDS+=($!)
  "$ROOT/.venv/bin/python" -m driveaware_autoware.mini_controller_node --ros-args \
    -r __node:=controller \
    -r "~/input/reference_trajectory:=$CTRL_REF" \
    -r "~/input/current_odometry:=/localization/kinematic_state" \
    -r "~/output/control_cmd:=/control/command/control_cmd" &
  PIDS+=($!)
fi
if [ "$RVIZ" = 1 ]; then
  # WSL2: prefer WSLg's X server (:0) with direct rendering; an exported remote DISPLAY
  # (e.g. VcXsrv at the host IP) and LIBGL_ALWAYS_INDIRECT make RViz abort. RVIZ_DISPLAY overrides.
  RVIZ_DISPLAY="${RVIZ_DISPLAY:-$([ -S /tmp/.X11-unix/X0 ] && echo :0 || echo "${DISPLAY:-}")}"
  DISPLAY="$RVIZ_DISPLAY" env -u LIBGL_ALWAYS_INDIRECT \
    rviz2 -d "$ROOT/ros2/driveaware_autoware/rviz/demo.rviz" &
  RVIZ_PID=$!
  PIDS+=("$RVIZ_PID")
fi
if [ "$RECORD" = 1 ]; then
  mkdir -p "$ROOT/experiments/bags"
  ros2 bag record -s mcap -o "$ROOT/experiments/bags/$(date +%Y%m%d_%H%M%S)_autoware_monitor" \
    "$TRAJ" "$SAFE_TRAJ" /diagnostics /localization/kinematic_state /tf \
    /control/command/control_cmd \
    /driveaware/failure_probability /driveaware/debug/image &
  BAG_PID=$!
fi

cd "$ROOT"
# Background + wait: the INT/TERM traps fire immediately instead of after the node exits.
"$ROOT/.venv/bin/python" -m driveaware_autoware.monitor_node --ros-args \
  -p head_checkpoint:="$HEAD" "${ARGS[@]}" &
MONITOR_PID=$!
PIDS+=("$MONITOR_PID")
wait "$MONITOR_PID" || true
if [ "$RVIZ" = 1 ] && kill -0 "$RVIZ_PID" 2>/dev/null; then
  echo "Monitor finished. RViz stays open with the last state: close its window (or Ctrl+C) to exit."
  wait "$RVIZ_PID" || true
fi
