#!/usr/bin/env bash
# One-shot closed-loop PX4 v1.17 SITL + Gazebo + OpenVINS + obstacle_px4 + vio_px4 run modeling
# real flight log67_flight.ulg (2026-12-02) in Position mode (MANUAL_CONTROL).
#
#   scripts/log67_sim_test.sh [--scenario log67|table_low|pillar_slalom|vio_outage] --mode baseline|fix_v1|opt_v2 [--seed 1] [--tag NAME]
#
# Both baseline and fixed/opt_v2 feed identical Gazebo worlds and seeded log67_degrade.py sensor faults
# into obstacle_px4 & vio_px4. Note: "fixed" is accepted as an alias for "fix_v1".
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENARIO="log67"
MODE=""
SEED=1
TAG=""
while [[ $# -gt 0 ]]; do
	case "$1" in
		--scenario) SCENARIO="$2"; shift 2 ;;
		--mode) MODE="$2"; shift 2 ;;
		--seed) SEED="$2"; shift 2 ;;
		--tag) TAG="$2"; shift 2 ;;
		*) echo "usage: $0 [--scenario log67|table_low|pillar_slalom|vio_outage] --mode baseline|fix_v1|opt_v2 [--seed N] [--tag NAME]" >&2; exit 1 ;;
	esac
done
case "$MODE" in
	baseline|fix_v1|opt_v2) ;;
	fixed) MODE="fix_v1" ;;
	*) echo "--mode must be baseline, fix_v1 (fixed), or opt_v2" >&2; exit 1 ;;
esac
case "$SCENARIO" in
	log67)
		SPAWN_POSE="8.1,3.5,0.15,0,0,-0.15"
		DEGRADE_ARGS="--seed $SEED"
		;;
	table_low)
		SPAWN_POSE="1.5,2.5,0.15,0,0,1.5708"
		DEGRADE_ARGS="--seed $SEED"
		;;
	pillar_slalom)
		SPAWN_POSE="1.2,-0.5,0.15,0,0,0.0"
		DEGRADE_ARGS="--seed $SEED"
		;;
	vio_outage)
		SPAWN_POSE="8.1,3.5,0.15,0,0,-0.15"
		DEGRADE_ARGS="--seed $SEED --speckle-p 0.30 --lag-ms 150 --outage 25-35"
		;;
	*) echo "--scenario must be log67, table_low, pillar_slalom, or vio_outage" >&2; exit 1 ;;
esac
TAG="${TAG:-${SCENARIO}_${MODE}}"

B="$ROOT/PX4-Autopilot/build/px4_sitl_default"
PX4_BIN="$B/bin"
L="$ROOT/logs"
P="$L/log67_sim_${TAG}"
mkdir -p "$L"

# Clean ROS paths out of the PX4/DDS subshell environment (PX4 uses /usr Gazebo, not ROS's).
strip_ros() { printf '%s' "${1:-}" | tr ':' '\n' | { grep -v -e '^/opt/ros/' -e "^$ROOT/ros2_ws/" || true; } | paste -sd: -; }

PIDS=()
AGENT_OWNED=0
kill_gz_partition() {
	local pid
	for pid in $(pgrep -f "[g]z sim" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=log67_sim"; then
			kill "$pid" 2>/dev/null || true
			sleep 0.5
			kill -9 "$pid" 2>/dev/null || true
		fi
	done
}
cleanup() {
	local p
	for p in "${PIDS[@]}"; do
		kill -INT -- "-$p" 2>/dev/null || true
	done
	"$PX4_BIN/px4-shutdown" --instance 0 >/dev/null 2>&1 || true
	sleep 2
	for p in "${PIDS[@]}"; do
		kill -9 -- "-$p" 2>/dev/null || true
	done
	kill_gz_partition
	for p in $(pgrep -f "$PX4_BIN/[p]x4" || true); do
		kill -9 "$p" 2>/dev/null || true
	done
	if [[ "$AGENT_OWNED" == 1 && -n "${AGENT_PID:-}" ]]; then
		kill "$AGENT_PID" 2>/dev/null || true
	fi
}
trap cleanup EXIT

# Pre-clean any stray instance-0 processes in this partition
"$PX4_BIN/px4-shutdown" --instance 0 >/dev/null 2>&1 || true
kill_gz_partition
for p in $(pgrep -f "$PX4_BIN/[p]x4" || true); do
	kill -9 "$p" 2>/dev/null || true
done

# Wipe stale saved PX4 instance-0 state while preserving rootfs/gz_env.sh
rm -rf "$B/rootfs/0"
mkdir -p "$B/rootfs/0"
PREV_ULOG=""

if ! pgrep -x MicroXRCEAgent >/dev/null; then
	(
		PATH="$(strip_ros "$PATH")"
		LD_LIBRARY_PATH="$ROOT/install/agent/lib:$(strip_ros "${LD_LIBRARY_PATH:-}")"
		export PATH LD_LIBRARY_PATH
		exec "$ROOT/install/agent/bin/MicroXRCEAgent" udp4 -p 8888
	) > "${P}_agent.log" 2>&1 &
	AGENT_PID=$!
	AGENT_OWNED=1
	sleep 1
	kill -0 "$AGENT_PID" 2>/dev/null || { echo "[log67_sim:$TAG] MicroXRCEAgent failed to start; see ${P}_agent.log" >&2; exit 1; }
fi

echo "[log67_sim:$TAG] starting PX4 SITL (scenario=$SCENARIO, mode=$MODE, seed=$SEED)..."
PX4_CMD="
	set +u
	PATH=\"\$(printf '%s' \"\$PATH\" | tr ':' '\\n' | { grep -v -e '^/opt/ros/' -e '^$ROOT/ros2_ws/' || true; } | paste -sd: -)\"
	LD_LIBRARY_PATH=\"\$(printf '%s' \"\${LD_LIBRARY_PATH:-}\" | tr ':' '\\n' | { grep -v -e '^/opt/ros/' -e '^$ROOT/ros2_ws/' || true; } | paste -sd: -)\"
	export PATH LD_LIBRARY_PATH
	unset ROS_DISTRO AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH GZ_CONFIG_PATH
	source '$B/rootfs/gz_env.sh'
	export GZ_PARTITION=log67_sim GZ_IP=127.0.0.1 HEADLESS=1
	export PX4_SYS_AUTOSTART=4052 PX4_SIM_MODEL=gz_t810_loaded_full PX4_GZ_WORLD=indoor
	export PX4_GZ_MODEL_POSE='$SPAWN_POSE' PX4_PARAM_UXRCE_DDS_SYNCT=0
	cd '$B/rootfs'
	exec '$PX4_BIN/px4' -i 0 -d
"
setsid bash -c "$PX4_CMD" > "${P}_sim.log" 2>&1 &
PX4_PID=$!
PIDS+=($PX4_PID)

for _ in $(seq 60); do
	grep -q "Startup script returned successfully" "${P}_sim.log" 2>/dev/null && "$PX4_BIN/px4-param" --instance 0 show -q SIM_VIB_H2 >/dev/null 2>&1 && break
	kill -0 "$PX4_PID" 2>/dev/null || { echo "[log67_sim:$TAG] PX4 exited early; see ${P}_sim.log" >&2; exit 1; }
	sleep 1
done
"$PX4_BIN/px4-param" --instance 0 show -q SIM_VIB_H2 >/dev/null 2>&1 || { echo "[log67_sim:$TAG] PX4 did not come up; see ${P}_sim.log" >&2; exit 1; }
sleep 2

set_param() {
	"$PX4_BIN/px4-param" --instance 0 set "$1" "$2" >/dev/null
}

# Common log67 parameters on Kakute H7 (PB04 -0.20 m, zeroed vib in 250 Hz indoor world)
COMMON_PARAMS=(
	"UXRCE_DDS_SYNCT 0"
	"NAV_DLL_ACT 0"
	"COM_RC_IN_MODE 1"
	"SIM_VIB_ACC 0"
	"SIM_VIB_GYR 0"
	"MC_ROLLRATE_P 0.18"
	"MC_ROLLRATE_I 0.24"
	"MC_ROLLRATE_D 0.0036"
	"MC_PITCHRATE_P 0.18"
	"MC_PITCHRATE_I 0.24"
	"MC_PITCHRATE_D 0.0036"
	"MC_YAWRATE_P 0.30"
	"MC_YAWRATE_I 0.15"
	"MPC_XY_P 0.8"
	"MPC_Z_P 1.5"
	"MPC_Z_VEL_P_ACC 4.0"
	"MPC_Z_VEL_I_ACC 3.0"
	"MPC_THR_HOVER 0.44"
	"EKF2_TERR_NOISE 0.5"
	"EKF2_OF_GYR_SRC 0"
	"EKF2_OF_POS_X -0.20"
	"EKF2_RNG_POS_X -0.20"
	"EKF2_MAG_TYPE 5"
	"EKF2_EV_QMIN 50"
	"EKF2_EV_DELAY 0"
	"EKF2_EV_NOISE_MD 0"
	"EKF2_DELAY_MAX 200"
	"EKF2_BARO_CTRL 1"
	"EKF2_RNG_CTRL 2"
	"EKF2_HGT_REF 0"
)
if [[ "$MODE" == baseline ]]; then
	MODE_PARAMS=(
		"EKF2_EV_CTRL 13"
		"CP_DIST 0.8"
		"CP_DELAY 0.4"
		"CP_GUIDE_ANG 30.0"
		"MPC_MAN_Y_MAX 90.0"
		"MPC_JERK_MAX 8.0"
		"MPC_XY_VEL_P_ACC 2.4"
		"MPC_MAN_Y_TAU 0.08"
	)
	OBS_ARGS="--sim --depth-rmin 0.2 --depth-kth 4 --depth-min-pts 6 --depth-persist 1 --lidar-kth 2 --obs-hold 0 --obs-alpha 1.0 --rate 10"
	VIO_ARGS="--sim --pose-topic /log67/poseimu --points-prefix /log67/points_ --vel-std 0.1 --q-hold 0 --vel-deriv3 --no-defer-align"
elif [[ "$MODE" == fix_v1 ]]; then
	MODE_PARAMS=(
		"EKF2_EV_CTRL 9"
		"CP_DIST 0.7"
		"CP_DELAY 0.25"
		"CP_GUIDE_ANG 0.0"
		"MPC_MAN_Y_MAX 50.0"
		"MPC_JERK_MAX 8.0"
		"MPC_XY_VEL_P_ACC 2.4"
		"MPC_MAN_Y_TAU 0.08"
	)
	OBS_ARGS="--sim --depth-rmin 0.35 --depth-kth 10 --depth-min-pts 12 --depth-persist 2 --lidar-kth 2 --obs-hold 0 --obs-alpha 1.0 --rate 10"
	VIO_ARGS="--sim --pose-topic /log67/poseimu --points-prefix /log67/points_ --no-defer-align"
else
	MODE_PARAMS=(
		"EKF2_EV_CTRL 9"
		"CP_DIST 0.7"
		"CP_DELAY 0.20"
		"CP_GUIDE_ANG 0.0"
		"MPC_MAN_Y_MAX 50.0"
		"MPC_JERK_MAX 3.5"
		"MPC_XY_VEL_P_ACC 1.8"
		"MPC_MAN_Y_TAU 0.20"
	)
	OBS_ARGS="--sim --depth-rmin 0.35"
	VIO_ARGS="--sim --pose-topic /log67/poseimu --points-prefix /log67/points_"
fi

for kv in "${COMMON_PARAMS[@]}" "${MODE_PARAMS[@]}"; do
	set -- $kv
	set_param "$1" "$2"
done
echo "[log67_sim:$TAG] params: UXRCE_DDS_SYNCT=$("$PX4_BIN/px4-param" --instance 0 show -q UXRCE_DDS_SYNCT) EKF2_EV_CTRL=$("$PX4_BIN/px4-param" --instance 0 show -q EKF2_EV_CTRL) CP_DIST=$("$PX4_BIN/px4-param" --instance 0 show -q CP_DIST) CP_DELAY=$("$PX4_BIN/px4-param" --instance 0 show -q CP_DELAY) JERK=$("$PX4_BIN/px4-param" --instance 0 show -q MPC_JERK_MAX)"

"$PX4_BIN/px4-ekf2" --instance 0 stop >/dev/null 2>&1 || true
sleep 1
"$PX4_BIN/px4-ekf2" --instance 0 start >/dev/null 2>&1 || true
sleep 6

# Per-run Gazebo -> ROS 2 bridge config (/camera/depth/image -> /camera/depth/image_clean for log67_degrade)
BRIDGE_CFG="${P}_bridge.yaml"
cat > "$BRIDGE_CFG" <<'EOF'
- ros_topic_name: /clock
  gz_topic_name: /world/indoor/clock
  ros_type_name: rosgraph_msgs/msg/Clock
  gz_type_name: gz.msgs.Clock
  direction: GZ_TO_ROS

- ros_topic_name: /sim/ground_truth/odom
  gz_topic_name: /sim/ground_truth/odom
  ros_type_name: nav_msgs/msg/Odometry
  gz_type_name: gz.msgs.Odometry
  direction: GZ_TO_ROS

- ros_topic_name: /scan
  gz_topic_name: /world/indoor/model/t810_loaded_full_0/link/lidar_2d_link/sensor/lidar_2d_ros/scan
  ros_type_name: sensor_msgs/msg/LaserScan
  gz_type_name: gz.msgs.LaserScan
  direction: GZ_TO_ROS

- ros_topic_name: /camera/depth/image_clean
  gz_topic_name: /camera/depth/image
  ros_type_name: sensor_msgs/msg/Image
  gz_type_name: gz.msgs.Image
  direction: GZ_TO_ROS

- ros_topic_name: /camera/depth/camera_info
  gz_topic_name: /camera/depth/camera_info
  ros_type_name: sensor_msgs/msg/CameraInfo
  gz_type_name: gz.msgs.CameraInfo
  direction: GZ_TO_ROS

- ros_topic_name: /camera/infra1/image_rect_raw
  gz_topic_name: /camera/infra1/image
  ros_type_name: sensor_msgs/msg/Image
  gz_type_name: gz.msgs.Image
  direction: GZ_TO_ROS

- ros_topic_name: /camera/infra1/camera_info
  gz_topic_name: /camera/infra1/camera_info
  ros_type_name: sensor_msgs/msg/CameraInfo
  gz_type_name: gz.msgs.CameraInfo
  direction: GZ_TO_ROS

- ros_topic_name: /camera/infra2/image_rect_raw
  gz_topic_name: /camera/infra2/image
  ros_type_name: sensor_msgs/msg/Image
  gz_type_name: gz.msgs.Image
  direction: GZ_TO_ROS

- ros_topic_name: /camera/infra2/camera_info
  gz_topic_name: /camera/infra2/camera_info
  ros_type_name: sensor_msgs/msg/CameraInfo
  gz_type_name: gz.msgs.CameraInfo
  direction: GZ_TO_ROS

- ros_topic_name: /camera/imu
  gz_topic_name: /camera/imu
  ros_type_name: sensor_msgs/msg/Imu
  gz_type_name: gz.msgs.IMU
  direction: GZ_TO_ROS
EOF

setsid bash -c "source '$ROOT/scripts/env.sh' && export GZ_IP=127.0.0.1 GZ_PARTITION=log67_sim && exec ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:='$BRIDGE_CFG'" > "${P}_gzbridge.log" 2>&1 &
PIDS+=($!)
sleep 3

setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 '$ROOT/scripts/px4_imu_to_ros.py' --source filtered --offset-from-clock --ros-args -p use_sim_time:=true" > "${P}_imu.log" 2>&1 &
PIDS+=($!)

setsid "$ROOT/scripts/vio.sh" "$ROOT/sim/openvins_fc" > "${P}_vio.log" 2>&1 &
PIDS+=($!)

echo "[log67_sim:$TAG] waiting for OpenVINS to initialise..."
for _ in $(seq 60); do
	grep -q "successful initialization" "${P}_vio.log" 2>/dev/null && break
	sleep 2
done
grep -q "successful initialization" "${P}_vio.log" || { echo "[log67_sim:$TAG] OpenVINS failed to init; see ${P}_vio.log" >&2; exit 1; }

setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/scripts/log67_degrade.py' $DEGRADE_ARGS" > "${P}_degrade.log" 2>&1 &
PIDS+=($!)

setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/obstacle_px4.py' $OBS_ARGS" > "${P}_obs.log" 2>&1 &
PIDS+=($!)

setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/vio_px4.py' $VIO_ARGS --log '$L/log67_vio_csv'" > "${P}_ev.log" 2>&1 &
PIDS+=($!)

sleep 5
echo "[log67_sim:$TAG] flying $SCENARIO profile ($MODE, seed=$SEED)..."
FLIGHT_RC=0
timeout 300 python3 "$ROOT/scripts/log67_sim_flight.py" --scenario "$SCENARIO" udpin:0.0.0.0:14540 > "${P}_flight.log" 2>&1 || FLIGHT_RC=$?
sleep 2

NEW_ULOG="$(find "$B/rootfs/0/log" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
if [[ -n "$NEW_ULOG" && "$NEW_ULOG" != "$PREV_ULOG" ]]; then
	cp "$NEW_ULOG" "${P}.ulg"
	echo "[log67_sim:$TAG] saved ${P}.ulg (flight rc=$FLIGHT_RC)"
	python3 "$ROOT/scripts/log67_sim_score.py" "${P}.ulg"
else
	echo "[log67_sim:$TAG] WARNING: no new ULog produced (flight rc=$FLIGHT_RC)" >&2
	exit 1
fi
exit "$FLIGHT_RC"
