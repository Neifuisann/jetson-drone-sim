#!/usr/bin/env bash
# Run OpenVINS (stereo VIO) on the simulated D430 IR pair + camera-bracket IMU.
# Start after scripts/sim.sh x500_full ... and scripts/bridge.sh.
#   scripts/vio.sh [config_dir] [extra ROS args]     default config: sim/openvins
#   e.g. scripts/vio.sh sim/openvins -r /camera/imu:=/camera/imu_degraded
# Publishes (namespace /ov_msckf):
#   odomimu   nav_msgs/Odometry    IMU pose + velocity in the VIO world frame (z up, x = initial heading)
#   poseimu   geometry_msgs/PoseWithCovarianceStamped
#   pathimu   nav_msgs/Path
#   trackhist sensor_msgs/Image    tracked features drawn on the left image
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
CONFIG_DIR="$ROOT/sim/openvins"
if [[ $# -gt 0 && "$1" != -* ]]; then CONFIG_DIR="$1"; shift; fi
CONFIG_DIR="$(cd "$CONFIG_DIR" && pwd)"

ros2 pkg prefix ov_msckf >/dev/null 2>&1 || {
	echo "ov_msckf not built: cd ros2_ws && colcon build --packages-up-to ov_msckf (see docs/sim.md)" >&2
	exit 1
}
exec ros2 run ov_msckf run_subscribe_msckf --ros-args \
	-r __ns:=/ov_msckf \
	-p use_sim_time:=true \
	-p config_path:="$CONFIG_DIR/estimator_config.yaml" \
	-p verbosity:=INFO \
	-p use_stereo:=true \
	-p max_cameras:=2 \
	"$@"
