#!/usr/bin/env bash
# Publish the simulated camera and lidar on ROS 2 (run after scripts/sim.sh x500_full ...).
#   scripts/bridge.sh [WORLD] [--model MODEL]
#   /scan                              sensor_msgs/LaserScan   360-degree lidar, 10 Hz
#   /camera/depth/image_rect_raw       sensor_msgs/Image       depth in metres (32FC1), 15 Hz
#   /camera/infra1|infra2/image_rect_raw                       left / right IR (mono8), 15 Hz
#   /camera/*/camera_info, /clock
# Environment overrides: PX4_MODEL (default auto-detected or x500_full), PX4_INSTANCE (default 0).
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-11}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export GZ_PARTITION="${GZ_PARTITION:-px4_sitl_11}"
export PX4_INSTANCE="${PX4_INSTANCE:-0}"
source "$ROOT/scripts/env.sh"
export GZ_IP="${GZ_IP:-127.0.0.1}" # PX4 starts Gazebo bound to localhost; the bridge must match

WORLD=""
MODEL="${PX4_MODEL:-}"
while [[ $# -gt 0 ]]; do
	case "$1" in
		--model) MODEL="$2"; shift 2 ;;
		--world) WORLD="$2"; shift 2 ;;
		-*) echo "usage: $0 [WORLD] [--model MODEL]" >&2; exit 1 ;;
		*)
			if [[ -z "$WORLD" ]]; then
				WORLD="$1"
			elif [[ -z "$MODEL" ]]; then
				MODEL="$1"
			fi
			shift ;;
	esac
done

if [[ -z "$WORLD" ]]; then
	WORLD="$(gz topic -l 2>/dev/null | sed -n 's#^/world/\([^/]*\)/clock$#\1#p' | head -1)"
fi
[[ -n "$WORLD" ]] || { echo "No running Gazebo world found. Start scripts/sim.sh first." >&2; exit 1; }

if [[ -z "$MODEL" ]]; then
	MODEL="$(gz topic -l 2>/dev/null | sed -n "s#^/world/$WORLD/model/\([^/]*\)_${PX4_INSTANCE}/link/link/sensor/lidar_2d_v2/scan\$#\1#p" | head -1)"
fi
MODEL="${MODEL:-x500_full}"
MODEL="${MODEL#gz_}"

LOG_DIR="${LOG_DIR:-$ROOT/logs}"
mkdir -p "$LOG_DIR"
if [[ "$GZ_PARTITION" == "px4_sitl_11" ]]; then
	CONFIG="$LOG_DIR/ros_gz_bridge.yaml"
else
	CONFIG="$LOG_DIR/ros_gz_bridge_${GZ_PARTITION}.yaml"
fi
sed -e "s/@WORLD@/$WORLD/g" -e "s/@MODEL@/$MODEL/g" -e "s/@INSTANCE@/$PX4_INSTANCE/g" \
	"$ROOT/sim/ros_gz_bridge.yaml.in" > "$CONFIG"
# SCAN_TOPIC_RAW=1: the scan goes out as /scan_raw and scripts/sim_people.py publishes /scan from it
if [[ "${SCAN_TOPIC_RAW:-0}" == 1 ]]; then sed -i 's#^- ros_topic_name: /scan$#- ros_topic_name: /scan_raw#' "$CONFIG"; fi
echo "[bridge] world '$WORLD', model '${MODEL}_${PX4_INSTANCE}' -> ROS 2"
exec ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$CONFIG"
