# Source this in any shell that runs ROS 2 nodes for the drone:  source scripts/env.sh
# Do NOT source it in the shell that builds or runs PX4 itself (scripts/sim.sh handles that):
# PX4 must build against the system Gazebo, not the copy bundled inside ROS.
#
# Optional environment overrides (100% backward compatible when unset):
#   ROS2_WS_DIR       ROS 2 workspace containing ov_msckf / px4_msgs (default: $DRONE_ROOT/ros2_ws)
#   PX4_MSGS_OVERLAY  setup/local_setup.bash (or workspace/install dir) sourced LAST so a newer
#                     px4_msgs (e.g. /dev/shm/px4_msgs_v118/install/local_setup.bash) shadows
#                     the base workspace's px4_msgs without dropping ov_msckf
_DRONE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_ROS2_WS="${ROS2_WS_DIR:-$_DRONE_ROOT/ros2_ws}"
source /opt/ros/jazzy/setup.bash
if [ -f "$_ROS2_WS/install/setup.bash" ]; then
	source "$_ROS2_WS/install/setup.bash"
fi
if [ -n "${PX4_MSGS_OVERLAY:-}" ]; then
	if [ -f "$PX4_MSGS_OVERLAY" ]; then
		source "$PX4_MSGS_OVERLAY"
	elif [ -f "$PX4_MSGS_OVERLAY/install/local_setup.bash" ]; then
		source "$PX4_MSGS_OVERLAY/install/local_setup.bash"
	elif [ -f "$PX4_MSGS_OVERLAY/local_setup.bash" ]; then
		source "$PX4_MSGS_OVERLAY/local_setup.bash"
	elif [ -f "$PX4_MSGS_OVERLAY/setup.bash" ]; then
		source "$PX4_MSGS_OVERLAY/setup.bash"
	fi
fi
export DRONE_ROOT="$_DRONE_ROOT"
unset _DRONE_ROOT _ROS2_WS
