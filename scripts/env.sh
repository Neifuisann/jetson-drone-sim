# Source this in any shell that runs ROS 2 nodes for the drone:  source scripts/env.sh
# Do NOT source it in the shell that builds or runs PX4 itself (scripts/sim.sh handles that):
# PX4 must build against the system Gazebo, not the copy bundled inside ROS.
_DRONE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
if [ -f "$_DRONE_ROOT/ros2_ws/install/setup.bash" ]; then
	source "$_DRONE_ROOT/ros2_ws/install/setup.bash"
fi
export DRONE_ROOT="$_DRONE_ROOT"
unset _DRONE_ROOT
