#!/usr/bin/env bash
# Run one command with ROS 2 Jazzy, our workspace (ov_msckf, px4_msgs), pyulog and rosbag2 available:
#   scripts/ros.sh python3 real/laptop/flight_catalog.py
#   scripts/ros.sh ros2 topic list
# Instead of `source /opt/ros/jazzy/setup.bash; source ros2_ws/install/setup.bash; ...` in every call. Paths in the command are
# relative to where you call it from. Never for building or running PX4: scripts/sim.sh and scripts/vio_px4_test.sh set that up.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ $# -gt 0 ] || { echo "usage: scripts/ros.sh <command> [args]"; exit 2; }
exec "$@"
