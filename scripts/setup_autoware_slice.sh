#!/usr/bin/env bash
# Build a small slice of real Autoware (release 2.1.1) for `run_autoware_demo.sh --autoware`:
#   autoware_simple_planning_simulator  - Autoware's vehicle model (delayed steer/accel, gears)
#   autoware_trajectory_follower_node   - Autoware's controller (MPC lateral + PID longitudinal)
# and the packages they need, into AUTOWARE_WS (default ~/autoware_lite_ws, outside the repo).
#
#   bash scripts/setup_autoware_slice.sh            # clone (pinned) + build
#   JOBS=4 bash scripts/setup_autoware_slice.sh     # more parallel compile jobs (needs RAM)
#   SOURCES_ONLY=1 bash scripts/setup_autoware_slice.sh   # clone + patch only, no build
# Environment: AUTOWARE_WS, ROS_SETUP (default ~/ros2_humble/install/setup.bash), JOBS.
#
# Works without sudo on a plain ROS 2 Humble install (source build or apt):
#   * GeographicLib, pugixml, glog and range-v3 are built from source into $AUTOWARE_WS/deps/install;
#   * PCL is not needed: the PCL helpers are patched out of the autoware_utils meta package
#     (ros2/autoware_slice/autoware_utils_no_pcl.patch), and autoware_utils_pcl is skipped;
#   * Lanelet2 is built against the Boost libraries a minimal Humble has (serialization,
#     date_time, regex): std::filesystem replaces boost::filesystem, and a small argument
#     parser replaces boost::program_options in lanelet2_validation
#     (ros2/autoware_slice/lanelet2_no_boost_libs.patch).
# Needs about 6 GB RAM with the default JOBS=2 and ~30-40 min on 16 cores.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROS_SETUP="${ROS_SETUP:-$HOME/ros2_humble/install/setup.bash}"
AUTOWARE_WS="${AUTOWARE_WS:-$HOME/autoware_lite_ws}"
JOBS="${JOBS:-2}"
SRC="$AUTOWARE_WS/src"
DEPS="$AUTOWARE_WS/deps"
mkdir -p "$SRC/ext" "$DEPS/src"

clone() {  # clone URL DIR REF  (tag or branch; a full commit hash is checked out after cloning)
  local url=$1 dir=$2 ref=$3
  [ -d "$dir/.git" ] && return 0
  if [[ "$ref" =~ ^[0-9a-f]{40}$ ]]; then
    git clone -q --filter=blob:none "$url" "$dir" && git -C "$dir" checkout -q "$ref"
  else
    git clone -q --depth 1 --branch "$ref" "$url" "$dir"
  fi
  echo "cloned $(basename "$dir") @ $ref"
}

# ---------------------------------------------------------------- Autoware 2.1.1 repositories
AWF=https://github.com/autowarefoundation
clone "$AWF/autoware_cmake.git"                      "$SRC/autoware_cmake"                      1.4.0
clone "$AWF/autoware_msgs.git"                       "$SRC/autoware_msgs"                       1.13.0
clone "$AWF/autoware_adapi_msgs.git"                 "$SRC/autoware_adapi_msgs"                 1.9.2
clone "$AWF/autoware_internal_msgs.git"              "$SRC/autoware_internal_msgs"              1.16.0
clone "$AWF/autoware_utils.git"                      "$SRC/autoware_utils"                      1.11.0
clone "$AWF/autoware_lanelet2_extension.git"         "$SRC/autoware_lanelet2_extension"         1.3.0
clone "$AWF/autoware_core.git"                       "$SRC/autoware_core"                       1.10.1
clone "$AWF/autoware_universe.git"                   "$SRC/autoware_universe"                   0.53.2
clone "$AWF/autoware_simple_planning_simulator.git"  "$SRC/autoware_simple_planning_simulator"  1.2.0
clone https://github.com/tier4/tier4_autoware_msgs.git "$SRC/tier4_autoware_msgs"               1.0.0-alpha

# ---------------------------------------------------------------- ROS packages not in a bare Humble
clone https://github.com/ros/diagnostics.git                         "$SRC/ext/diagnostics"        a14e99f3e98249470943fe5b0cc6892df80dc950
clone https://github.com/PickNikRobotics/cpp_polyfills.git           "$SRC/ext/cpp_polyfills"      ec186fd32c397c473ed8c93e60bf6837175f8b3c
clone https://github.com/tier4/osqp_vendor.git                       "$SRC/ext/osqp_vendor"        3759ffce266ab7043fc809ff2a548e45d413d144
clone https://github.com/ros-geographic-info/geographic_info.git     "$SRC/ext/geographic_info"    f70b81a438172cd7a066dc1b18314d70e0eb6389
clone https://github.com/fzi-forschungszentrum-informatik/Lanelet2.git "$SRC/ext/Lanelet2"         de0b1789fa2c8966815dd6f99eeb1d09825f0111
clone https://github.com/KIT-MRT/mrt_cmake_modules.git               "$SRC/ext/mrt_cmake_modules"  46c80964ae675bcd8db1754381376b7e35f03527

# Packages of those repositories the slice does not need (and whose deps are missing).
for d in autoware_utils/autoware_utils_pcl \
  ext/diagnostics/{diagnostics,diagnostic_aggregator,diagnostic_common_diagnostics,diagnostic_remote_logging,self_test} \
  ext/geographic_info/{geodesy,geographic_info} \
  ext/Lanelet2/{lanelet2,lanelet2_examples,lanelet2_matching,lanelet2_python}; do
  [ -d "$SRC/$d" ] && touch "$SRC/$d/COLCON_IGNORE"
done

# ---------------------------------------------------------------- patches (idempotent)
if grep -q "autoware_utils_pcl" "$SRC/autoware_utils/autoware_utils/package.xml"; then
  git -C "$SRC/autoware_utils" apply "$ROOT/ros2/autoware_slice/autoware_utils_no_pcl.patch"
  echo "patched autoware_utils (no PCL)"
fi
MRT_YAML="$SRC/ext/mrt_cmake_modules/yaml/cmake.yaml"
python3 - "$MRT_YAML" <<'EOF'
import re, sys
p = sys.argv[1]; s = open(p).read()
s2 = re.sub(r"boost:\n  components: \[[^\]]*\]", "boost:\n  components: [serialization date_time regex]", s, count=1)
if s2 != s:
    open(p, "w").write(s2); print("patched mrt_cmake_modules (Boost components)")
EOF
if grep -q "boost/program_options" "$SRC/ext/Lanelet2/lanelet2_validation/src/Cli.cpp"; then
  git -C "$SRC/ext/Lanelet2" apply "$ROOT/ros2/autoware_slice/lanelet2_no_boost_libs.patch"
  echo "patched Lanelet2 (std::filesystem, no boost::program_options)"
fi
# SOURCES_ONLY=1: stop here (sources cloned and patched), e.g. to install system packages with
# rosdep before building (CI does this); a later run without it skips the clones and patches.
if [ "${SOURCES_ONLY:-0}" = 1 ]; then
  echo "sources ready in $SRC"
  exit 0
fi

# ---------------------------------------------------------------- C++ libraries (no sudo)
build_dep() {  # build_dep NAME URL TAG [cmake args...]
  local name=$1 url=$2 tag=$3; shift 3
  [ -f "$DEPS/.$name.done" ] && return 0
  clone "$url" "$DEPS/src/$name" "$tag"
  cmake -S "$DEPS/src/$name" -B "$DEPS/b/$name" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$DEPS/install" "$@" > /dev/null
  cmake --build "$DEPS/b/$name" -j "$JOBS" --target install > /dev/null
  touch "$DEPS/.$name.done"
  echo "built $name"
}
build_dep geographiclib https://github.com/geographiclib/geographiclib.git v2.3 -DBUILD_DOCUMENTATION=OFF
build_dep pugixml https://github.com/zeux/pugixml.git v1.14 -DBUILD_SHARED_LIBS=ON
build_dep glog https://github.com/google/glog.git v0.6.0 \
  -DWITH_GFLAGS=OFF -DWITH_GTEST=OFF -DWITH_UNWIND=OFF -DBUILD_TESTING=OFF
build_dep range-v3 https://github.com/ericniebler/range-v3.git 0.12.0 \
  -DRANGE_V3_TESTS=OFF -DRANGE_V3_EXAMPLES=OFF -DRANGE_V3_PERF=OFF -DRANGE_V3_DOCS=OFF

# ---------------------------------------------------------------- colcon build of the slice
# shellcheck disable=SC1090
source "$ROS_SETUP"
export CMAKE_PREFIX_PATH="$DEPS/install:$CMAKE_PREFIX_PATH"
export LD_LIBRARY_PATH="$DEPS/install/lib:$LD_LIBRARY_PATH"
export MAKEFLAGS="-j$JOBS"
cd "$AUTOWARE_WS"
colcon build --base-paths src \
  --packages-up-to autoware_simple_planning_simulator autoware_trajectory_follower_node \
  --parallel-workers "$JOBS" --event-handlers console_direct- \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
echo "Autoware slice ready in $AUTOWARE_WS: bash scripts/run_autoware_demo.sh --autoware"
