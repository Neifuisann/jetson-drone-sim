#!/usr/bin/env bash
# One-shot closed-loop PX4 v1.17 SITL + Gazebo + OpenVINS + obstacle_px4 + vio_px4 run modeling
# real flight log67_flight.ulg (2026-12-02) in Position mode (MANUAL_CONTROL).
#
#   scripts/log67_sim_test.sh [--scenario log67|table_low|table_approach|pillar_slalom|vio_outage] --mode baseline|fix_v1|opt_v2 [--profile log148|clearance|faster|margin|early] [--ir-hz 15|30] [--pace-ev] [--bench-tracker] [--supervisor [--saved-map FILE]] [--seed 1] [--tag NAME]
#
# Both baseline and fixed/opt_v2 feed identical Gazebo worlds and seeded log67_degrade.py sensor faults
# into obstacle_px4 & vio_px4. Note: "fixed" is accepted as an alias for "fix_v1".
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENARIO="log67"
MODE=""
# Optional SITL-only comparison. Keep all three horizontal limits consistent.
PROFILE=""
IR_HZ=15
PACE_EV=0
BENCH_TRACKER=0
SUPERVISOR=0
SAVED_MAP=""
SEED=1
TAG=""
while [[ $# -gt 0 ]]; do
	case "$1" in
		--scenario) SCENARIO="$2"; shift 2 ;;
		--saved-map) SAVED_MAP="$2"; shift 2 ;;
		--supervisor) SUPERVISOR=1; shift ;;
		--bench-tracker) BENCH_TRACKER=1; shift ;;
		--pace-ev) PACE_EV=1; shift ;;
		--ir-hz) IR_HZ="$2"; shift 2 ;;
		--profile) PROFILE="$2"; shift 2 ;;
		--mode) MODE="$2"; shift 2 ;;
		--seed) SEED="$2"; shift 2 ;;
		--tag) TAG="$2"; shift 2 ;;
		*) echo "usage: $0 [--scenario log67|table_low|table_approach|pillar_slalom|vio_outage] --mode baseline|fix_v1|opt_v2 [--profile log148|clearance|faster|margin|early] [--ir-hz 15|30] [--pace-ev] [--bench-tracker] [--supervisor [--saved-map FILE]] [--seed N] [--tag NAME]" >&2; exit 1 ;;
	esac
done
case "$IR_HZ" in
	15|30) ;;
	*) echo "expected --ir-hz 15|30" >&2; exit 1 ;;
esac
DELAY=0.25
case "$PROFILE" in
	"") ;;
	log148) SPEED=1.0; CLEARANCE=0.7 ;;
	clearance) SPEED=1.0; CLEARANCE=1.2 ;;
	faster) SPEED=1.5; CLEARANCE=1.2 ;;
	margin) SPEED=1.5; CLEARANCE=1.5 ;;
	early) SPEED=1.5; CLEARANCE=1.5; DELAY=0.45 ;;
	*) echo "expected --profile log148|clearance|faster|margin|early" >&2; exit 1 ;;
esac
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
	table_approach)
		# 7.75 m to the near edge, instead of starting inside the braking zone.
		SPAWN_POSE="1.5,-3.5,0.15,0,0,1.5708"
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
	*) echo "--scenario must be log67, table_low, table_approach, pillar_slalom, or vio_outage" >&2; exit 1 ;;
esac
DEFAULT_TAG="${SCENARIO}_${MODE}${PROFILE:+_$PROFILE}"
if [[ "$IR_HZ" == 30 ]]; then DEFAULT_TAG+=_ir30; fi
if [[ "$PACE_EV" == 1 ]]; then
	DEFAULT_TAG+=_paced
	DEGRADE_ARGS+=" --pace-ev"
fi
if [[ "$BENCH_TRACKER" == 1 ]]; then DEFAULT_TAG+=_bench; fi
FLIGHT_ARGS=()
MAP_ARGS=()
if [[ -n "$SAVED_MAP" && ( "$SUPERVISOR" != 1 || ! -f "$SAVED_MAP" ) ]]; then
	echo "--saved-map needs --supervisor and an existing map for this spawn" >&2
	exit 1
fi
if [[ "$SUPERVISOR" == 1 ]]; then
	# Allow a detached PR worktree to supply the position node and its imports.
	SUP_SCRIPT="${SUPERVISOR_ROOT:-$ROOT}/real/jetson/pos_supervisor.py"
	[[ -f "$SUP_SCRIPT" ]] || { echo "missing $SUP_SCRIPT" >&2; exit 1; }
	DEFAULT_TAG+=_supervisor
	if [[ -n "$SAVED_MAP" ]]; then
		MAP_ARGS+=(--lidar-map "$(realpath "$SAVED_MAP")")
		DEFAULT_TAG+=_saved
	else
		FLIGHT_ARGS+=(--map-hover)
	fi
fi
TAG="${TAG:-$DEFAULT_TAG}"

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
	if [[ -n "${PX4_PID:-}" ]] && kill -0 "$PX4_PID" 2>/dev/null; then
		"$PX4_BIN/px4-shutdown" --instance 0 >/dev/null 2>&1 || true
	fi
	sleep 2
	for p in "${PIDS[@]}"; do
		kill -9 -- "-$p" 2>/dev/null || true
	done
	if [[ -n "${PX4_PID:-}" ]]; then kill_gz_partition; fi
	if [[ "$AGENT_OWNED" == 1 && -n "${AGENT_PID:-}" ]]; then
		kill "$AGENT_PID" 2>/dev/null || true
	fi
	if [[ "${SAVED_ULOG:-0}" == 1 ]]; then
		rm -rf -- "$RUN_ROOT"
	else
		echo "Retained simulation files in $RUN_ROOT" >&2
	fi
}
# Do not stop a pre-existing instance or reset its parameter and log storage.
exec 9>"$L/.log67_sim.lock"
flock -n 9 || { echo "log67 SITL already running" >&2; exit 1; }
if pgrep -x px4 >/dev/null; then
	echo "An existing PX4 instance is running" >&2
	exit 1
fi
RUN_ROOT=$(mktemp -d "$L/log67_root.XXXXXXXX")
cp "$B/rootfs/gz_env.sh" "$RUN_ROOT/"
mkdir "$RUN_ROOT/0"
trap cleanup EXIT

VIO_CONFIG="$ROOT/sim/openvins_fc"
if [[ "$IR_HZ" == 30 ]]; then
	# Private instance files only. Leave physical depth and lidar cadence unchanged.
	instance="$RUN_ROOT/0"
	cp -r "$ROOT/sim/models/t810_loaded_full" "$instance/"
	model="$instance/t810_loaded_full/model.sdf"
	sed -i '/<sensor name="infra[12]"/,/<\/sensor>/s|<update_rate>15<|<update_rate>30<|' "$model"
	[[ $(grep -c '<update_rate>30</update_rate>' "$model") == 2 ]] || exit 1
	printf '. ../gz_env.sh\nexport PX4_GZ_MODELS="%s"\n' "$instance" > "$instance/gz_env.sh"
fi
if [[ "$IR_HZ" == 30 || "$BENCH_TRACKER" == 1 ]]; then
	cp -rL "$VIO_CONFIG" "$RUN_ROOT/0/ov_trial"
	VIO_CONFIG="$RUN_ROOT/0/ov_trial"
	# Retain the simulated optics, camera-IMU transform and noise model.
	python3 - "$VIO_CONFIG/estimator_config.yaml" "$ROOT/real/openvins_bench/estimator_config.yaml" "$IR_HZ" "$BENCH_TRACKER" <<'PYCFG'
from pathlib import Path
import re
import sys

target, bench = map(Path, sys.argv[1:3])
config = target.read_text()
settings = {}
if sys.argv[4] == "1":
    source = bench.read_text()
    for key in ("num_pts", "fast_threshold", "grid_x", "grid_y", "min_px_dist", "histogram_method", "track_frequency"):
        settings[key], = re.findall("^" + key + r": *([^#\n]+)", source, re.M)
if sys.argv[3] == "30":
    settings["track_frequency"] = "32.0"
for key, value in settings.items():
    config, count = re.subn("^" + key + ":.*", key + ": " + value.strip(), config, flags=re.M)
    if count != 1:
        raise ValueError("Expected one setting for " + key)
target.write_text(config)
PYCFG
fi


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
	cd '$RUN_ROOT'
	exec '$PX4_BIN/px4' -i 0 -d -w '$RUN_ROOT/0' '$B/etc'
"
setsid bash -c "$PX4_CMD" > "${P}_sim.log" 2>&1 &
PX4_PID=$!
PIDS+=("$PX4_PID")

for _ in $(seq 60); do
	grep -q "Startup script returned successfully" "${P}_sim.log" 2>/dev/null && "$PX4_BIN/px4-param" --instance 0 show -q SIM_VIB_H2 >/dev/null 2>&1 && break
	kill -0 "$PX4_PID" 2>/dev/null || { echo "[log67_sim:$TAG] PX4 exited early; see ${P}_sim.log" >&2; exit 1; }
	sleep 1
done
"$PX4_BIN/px4-param" --instance 0 show -q SIM_VIB_H2 >/dev/null 2>&1 || { echo "[log67_sim:$TAG] PX4 did not come up; see ${P}_sim.log" >&2; exit 1; }
if [[ ! "/proc/$PX4_PID/cwd" -ef "$RUN_ROOT/0" ]]; then
	echo "PX4 did not select the private simulation directory" >&2
	exit 1
fi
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

if [[ -n "$PROFILE" ]]; then
	MODE_PARAMS+=("CP_DIST $CLEARANCE" "CP_DELAY $DELAY" "CP_GO_NO_DATA 0"
		"MPC_XY_VEL_MAX $SPEED" "MPC_VEL_MANUAL $SPEED" "MPC_XY_CRUISE $SPEED"
		"MPC_ACC_HOR 1.5" "MPC_ACC_HOR_MAX 2.5" "MPC_MAN_Y_MAX 20.0")
fi
if [[ "$SUPERVISOR" == 1 ]]; then
	MODE_PARAMS+=("EKF2_EV_CTRL 13")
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

setsid "$ROOT/scripts/vio.sh" "$VIO_CONFIG" > "${P}_vio.log" 2>&1 &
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

if [[ "$SUPERVISOR" == 1 ]]; then
	setsid bash -c 'source "$1/scripts/env.sh" && exec python3 -u "$2" --sim --pose-topic /log67/poseimu --points-prefix /log67/points_ --log "$3" "${@:4}"' _ "$ROOT" "$SUP_SCRIPT" "${P}_csv" "${MAP_ARGS[@]}" > "${P}_ev.log" 2>&1 &
else
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/vio_px4.py' $VIO_ARGS --log '$L/log67_vio_csv'" > "${P}_ev.log" 2>&1 &
fi
EV_PID=$!
PIDS+=($!)

sleep 5
kill -0 "$EV_PID" 2>/dev/null || { echo "Vision process exited; see ${P}_ev.log" >&2; exit 1; }
echo "[log67_sim:$TAG] flying $SCENARIO profile ($MODE, seed=$SEED)..."
FLIGHT_RC=0
timeout 300 python3 "$ROOT/scripts/log67_sim_flight.py" --scenario "$SCENARIO" "${FLIGHT_ARGS[@]}" udpin:127.0.0.1:14540 > "${P}_flight.log" 2>&1 || FLIGHT_RC=$?
sleep 2

NEW_ULOG="$(find "$RUN_ROOT/0/log" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
if [[ -n "$NEW_ULOG" ]]; then
	cp "$NEW_ULOG" "${P}.ulg"
	SAVED_ULOG=1
	echo "[log67_sim:$TAG] saved ${P}.ulg (flight rc=$FLIGHT_RC)"
	python3 "$ROOT/scripts/log67_sim_score.py" "${P}.ulg"
else
	echo "[log67_sim:$TAG] WARNING: no new ULog produced (flight rc=$FLIGHT_RC)" >&2
	exit 1
fi
exit "$FLIGHT_RC"
