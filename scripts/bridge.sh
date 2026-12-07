#!/usr/bin/env bash
# Publish the simulated camera and lidar on ROS 2 (run after scripts/sim.sh x500_full ...).
#   /scan                              sensor_msgs/LaserScan   360-degree lidar, 10 Hz
#   /camera/depth/image_rect_raw       sensor_msgs/Image       depth in metres (32FC1), 15 Hz
#   /camera/infra1|infra2/image_rect_raw                       left / right IR (mono8), 15 Hz
#   /camera/*/camera_info, /clock
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-11}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export GZ_PARTITION="${GZ_PARTITION:-px4_sitl_11}"
source "$ROOT/scripts/env.sh"
export GZ_IP="${GZ_IP:-127.0.0.1}" # PX4 starts Gazebo bound to localhost; the bridge must match

WORLD="${1:-}"
if [[ -z "$WORLD" ]]; then
	WORLD="$(gz topic -l 2>/dev/null | sed -n 's#^/world/\([^/]*\)/clock$#\1#p' | head -1)"
fi
[[ -n "$WORLD" ]] || { echo "No running Gazebo world found. Start scripts/sim.sh first." >&2; exit 1; }

CONFIG="$ROOT/logs/ros_gz_bridge.yaml"
mkdir -p "$ROOT/logs"
sed "s/@WORLD@/$WORLD/g" "$ROOT/sim/ros_gz_bridge.yaml.in" > "$CONFIG"
echo "[bridge] world '$WORLD' -> ROS 2"
exec ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$CONFIG"
