#!/usr/bin/env bash
# Isolated Gazebo SITL reproduction of the unpatched log67 Motor-1 failure.
#
# Launches 4052_gz_kakute_quad / gz_t810_loaded_full in indoor.sdf under
# strict partition/domain isolation:
#   ROS_DOMAIN_ID=44 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=px4_3mot UXRCE_PORT=8894
#
# Usage:
#   scripts/sysid/reproduce_log67_gz.sh [--world indoor|indoor_1k] [--yaw-rate 0.0] [--fail-tau 0.175] [--tag gz_log67_baseline]
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORLD="indoor"
YAW_RATE="0.0"
FAIL_MOT="1"
FAIL_LVL="0.0"
FAIL_TAU="0.175"
TAG="gz_log67_baseline"

while [[ $# -gt 0 ]]; do
	case "$1" in
		--world) WORLD="$2"; shift 2 ;;
		--yaw-rate) YAW_RATE="$2"; shift 2 ;;
		--fail-mot) FAIL_MOT="$2"; shift 2 ;;
		--fail-lvl) FAIL_LVL="$2"; shift 2 ;;
		--fail-tau) FAIL_TAU="$2"; shift 2 ;;
		--tag) TAG="$2"; shift 2 ;;
		*) echo "usage: $0 [--world indoor|indoor_1k] [--yaw-rate RAD_S] [--fail-mot 1..4] [--fail-lvl 0.0] [--fail-tau 0.175] [--tag NAME]" >&2; exit 1 ;;
	esac
done

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-44}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export GZ_PARTITION="${GZ_PARTITION:-px4_3mot}"
export GZ_IP="${GZ_IP:-127.0.0.1}"
export UXRCE_PORT="${UXRCE_PORT:-8894}"
export PX4_UXRCE_DDS_PORT="${PX4_UXRCE_DDS_PORT:-$UXRCE_PORT}"

B="$ROOT/PX4-Autopilot/build/px4_sitl_default"
PX4_BIN="$B/bin"
OUT_DIR="$ROOT/logs/3motor_land/m2"
mkdir -p "$OUT_DIR"
P="$OUT_DIR/$TAG"

strip_ros() { printf '%s' "${1:-}" | tr ':' '\n' | { grep -v -e '^/opt/ros/' -e "^$ROOT/ros2_ws/" || true; } | paste -sd: -; }

PIDS=()
AGENT_PID=""

kill_gz_partition() {
	local pid
	for pid in $(pgrep -f "[g]z sim" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill "$pid" 2>/dev/null || true
		fi
	done
	sleep 0.5
	for pid in $(pgrep -f "[g]z sim" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill -9 "$pid" 2>/dev/null || true
		fi
	done
}

kill_px4_partition() {
	local pid
	for pid in $(pgrep -f "$PX4_BIN/[p]x4" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill -9 "$pid" 2>/dev/null || true
		fi
	done
}

cleanup() {
	set +e
	local p
	for p in "${PIDS[@]}"; do
		kill -INT -- "-$p" 2>/dev/null || kill -INT "$p" 2>/dev/null || true
	done
	timeout 4 "$PX4_BIN/px4-shutdown" --instance 0 >/dev/null 2>&1 || true
	sleep 1.5
	for p in "${PIDS[@]}"; do
		kill -9 -- "-$p" 2>/dev/null || kill -9 "$p" 2>/dev/null || true
	done
	kill_gz_partition
	kill_px4_partition
	if [[ -n "$AGENT_PID" ]]; then
		kill "$AGENT_PID" 2>/dev/null || true
		sleep 0.3
		kill -9 "$AGENT_PID" 2>/dev/null || true
	fi
	for p in $(pgrep -f "[M]icroXRCEAgent udp4 -p ${UXRCE_PORT}( |$)" || true); do
		kill -9 "$p" 2>/dev/null || true
	done
}
trap cleanup EXIT INT TERM HUP

# Pre-clean any leftover processes in this partition
timeout 3 "$PX4_BIN/px4-shutdown" --instance 0 >/dev/null 2>&1 || true
kill_gz_partition
kill_px4_partition
for p in $(pgrep -f "[M]icroXRCEAgent udp4 -p ${UXRCE_PORT}( |$)" || true); do
	kill -9 "$p" 2>/dev/null || true
done

# Fresh isolated instance-0 rootfs with full-rate logger_topics.txt
PX4_WD="$B/rootfs/0"
rm -rf "$PX4_WD"
mkdir -p "$PX4_WD/log" "$PX4_WD/eeprom" "$PX4_WD/etc/logging"
ln -sfn "$B/etc/extras" "$PX4_WD/etc/extras"
ln -sfn "$B/etc/init.d" "$PX4_WD/etc/init.d"
ln -sfn "$B/etc/init.d-posix" "$PX4_WD/etc/init.d-posix"
cat > "$PX4_WD/etc/logging/logger_topics.txt" <<'EOF'
sensor_combined 0
vehicle_angular_velocity 0
vehicle_acceleration 0
vehicle_attitude 0
vehicle_torque_setpoint 0
vehicle_thrust_setpoint 0
actuator_motors 0
actuator_outputs 0
actuator_armed 0
vehicle_land_detected 0
vehicle_local_position 10
vehicle_local_position_groundtruth 10
vehicle_attitude_groundtruth 10
distance_sensor 10
hover_thrust_estimate 10
failure_detector_status 0
vehicle_status 10
esc_status 0
battery_status 50
EOF

# Start MicroXRCEAgent
(
	PATH="$(strip_ros "$PATH")"
	LD_LIBRARY_PATH="$ROOT/install/agent/lib:$(strip_ros "${LD_LIBRARY_PATH:-}")"
	export PATH LD_LIBRARY_PATH
	exec "$ROOT/install/agent/bin/MicroXRCEAgent" udp4 -p "$UXRCE_PORT"
) > "${P}_agent.log" 2>&1 &
AGENT_PID=$!
sleep 1
kill -0 "$AGENT_PID" 2>/dev/null || { echo "[reproduce_log67] MicroXRCEAgent failed" >&2; exit 1; }

echo "[reproduce_log67] starting PX4 SITL (world=$WORLD, GZ_PARTITION=$GZ_PARTITION, ROS_DOMAIN_ID=$ROS_DOMAIN_ID, UXRCE_PORT=$UXRCE_PORT)..."
PX4_CMD="
	set +u
	PATH=\"\$(printf '%s' \"\$PATH\" | tr ':' '\\n' | { grep -v -e '^/opt/ros/' -e '^$ROOT/ros2_ws/' || true; } | paste -sd: -)\"
	LD_LIBRARY_PATH=\"\$(printf '%s' \"\${LD_LIBRARY_PATH:-}\" | tr ':' '\\n' | { grep -v -e '^/opt/ros/' -e '^$ROOT/ros2_ws/' || true; } | paste -sd: -)\"
	export PATH LD_LIBRARY_PATH
	unset ROS_DISTRO AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH GZ_CONFIG_PATH
	source '$B/rootfs/gz_env.sh'
	export GZ_PARTITION='$GZ_PARTITION' GZ_IP=127.0.0.1 HEADLESS=1
	export ROS_DOMAIN_ID='$ROS_DOMAIN_ID' ROS_LOCALHOST_ONLY='$ROS_LOCALHOST_ONLY'
	export PX4_UXRCE_DDS_PORT='$PX4_UXRCE_DDS_PORT' PX4_UXRCE_DDS_NS=''
	export PX4_SYS_AUTOSTART=4052 PX4_SIM_MODEL=gz_t810_loaded_full PX4_GZ_WORLD='$WORLD'
	export PX4_GZ_MODEL_POSE='8.1,3.5,0.15,0,0,0'
	export PX4_PARAM_UXRCE_DDS_SYNCT=0
	cd '$B/rootfs'
	exec '$PX4_BIN/px4' -i 0 -s '$B/etc/init.d-posix/rcS' -w '$PX4_WD' -t '$ROOT/PX4-Autopilot/test_data' '$B/etc'
"
setsid bash -c "$PX4_CMD" > "${P}_sim.log" 2>&1 &
PX4_PID=$!
PIDS+=($PX4_PID)

for _ in $(seq 60); do
	grep -q "Startup script returned successfully" "${P}_sim.log" 2>/dev/null \
		&& "$PX4_BIN/px4-param" --instance 0 show -q SIM_GZ_FAIL_MOT >/dev/null 2>&1 && break
	kill -0 "$PX4_PID" 2>/dev/null || { echo "[reproduce_log67] PX4 exited early; see ${P}_sim.log" >&2; exit 1; }
	sleep 1
done
"$PX4_BIN/px4-param" --instance 0 show -q SIM_GZ_FAIL_MOT >/dev/null 2>&1 \
	|| { echo "[reproduce_log67] PX4 did not come up in time; see ${P}_sim.log" >&2; exit 1; }
sleep 2

set_param() {
	"$PX4_BIN/px4-param" --instance 0 set "$1" "$2" >/dev/null
}

VIB_ACC=0
VIB_GYR=0
if [[ "$WORLD" == "indoor_1k" ]]; then
	VIB_ACC=8.7
	VIB_GYR=0.13
fi

PARAMS=(
	"UXRCE_DDS_SYNCT 0"
	"NAV_DLL_ACT 0"
	"COM_RC_IN_MODE 1"
	"COM_RCL_EXCEPT 4"
	"COM_OF_LOSS_T 10.0"
	"MPC_THR_HOVER 0.44"
	"EKF2_OF_POS_X -0.20"
	"EKF2_RNG_POS_X -0.20"
	"EKF2_BARO_CTRL 1"
	"EKF2_RNG_CTRL 2"
	"EKF2_HGT_REF 0"
	"SIM_VIB_ACC $VIB_ACC"
	"SIM_VIB_GYR $VIB_GYR"
	"MC_ROLLRATE_P 0.18"
	"MC_ROLLRATE_I 0.24"
	"MC_ROLLRATE_D 0.0036"
	"MC_PITCHRATE_P 0.18"
	"MC_PITCHRATE_I 0.24"
	"MC_PITCHRATE_D 0.0036"
	"MC_YAWRATE_P 0.30"
	"MC_YAWRATE_I 0.15"
	"MPC_Z_P 1.5"
	"MPC_Z_VEL_P_ACC 4.0"
	"MPC_Z_VEL_I_ACC 3.0"
	"SIM_GZ_FAIL_MOT 0"
	"SIM_GZ_FAIL_LVL $FAIL_LVL"
	"SIM_GZ_FAIL_TAU $FAIL_TAU"
	"SIM_GZ_FAIL_TEL 0"
)
for kv in "${PARAMS[@]}"; do
	set -- $kv
	set_param "$1" "$2"
done

"$PX4_BIN/px4-ekf2" --instance 0 stop >/dev/null 2>&1 || true
sleep 1
"$PX4_BIN/px4-ekf2" --instance 0 start >/dev/null 2>&1 || true
sleep 4

BRIDGE_CFG="${P}_bridge.yaml"
cat > "$BRIDGE_CFG" <<EOF
- ros_topic_name: /clock
  gz_topic_name: /world/${WORLD}/clock
  ros_type_name: rosgraph_msgs/msg/Clock
  gz_type_name: gz.msgs.Clock
  direction: GZ_TO_ROS

- ros_topic_name: /sim/ground_truth/odom
  gz_topic_name: /sim/ground_truth/odom
  ros_type_name: nav_msgs/msg/Odometry
  gz_type_name: gz.msgs.Odometry
  direction: GZ_TO_ROS
EOF

setsid bash -c "source '$ROOT/scripts/env.sh' && export ROS_DOMAIN_ID='$ROS_DOMAIN_ID' ROS_LOCALHOST_ONLY='$ROS_LOCALHOST_ONLY' GZ_IP=127.0.0.1 GZ_PARTITION='$GZ_PARTITION' && exec ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:='$BRIDGE_CFG'" > "${P}_gzbridge.log" 2>&1 &
PIDS+=($!)
sleep 3

echo "[reproduce_log67] running flight + Motor-$FAIL_MOT failure script..."
RC=0
setsid bash -c "source '$ROOT/scripts/env.sh' && export ROS_DOMAIN_ID='$ROS_DOMAIN_ID' ROS_LOCALHOST_ONLY='$ROS_LOCALHOST_ONLY' && exec python3 -u '$ROOT/scripts/sysid/reproduce_log67_gz.py' --px4-param '$PX4_BIN/px4-param' --fail-mot '$FAIL_MOT' --fail-lvl '$FAIL_LVL' --fail-tau '$FAIL_TAU' --yaw-rate '$YAW_RATE' --out-prefix '$P'" > "${P}_flight.log" 2>&1 || RC=$?

cat "${P}_flight.log"
sleep 1

NEW_ULOG="$(find "$PX4_WD/log" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
if [[ -n "$NEW_ULOG" ]]; then
	cp "$NEW_ULOG" "${P}.ulg"
	echo "[reproduce_log67] saved ULog: ${P}.ulg"
else
	echo "[reproduce_log67] ERROR: no ULog produced" >&2
	exit 1
fi
exit "$RC"
