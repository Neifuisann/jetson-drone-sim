#!/usr/bin/env bash
# Start the simulated drone: DDS agent (PX4 <-> ROS 2 bridge) + PX4 SITL + Gazebo.
#
#   scripts/sim.sh                    stock quad, Gazebo window
#   scripts/sim.sh x500_flow          quad with optical flow + rangefinder (like the MTF-01P)
#   scripts/sim.sh x500_depth         quad with a forward depth camera (like the RealSense)
#   scripts/sim.sh x500_lidar_2d      quad with a 360-degree 2D lidar (like the YDLidar)
#   scripts/sim.sh x500_full --world indoor
#                                     all of the above on one quad, in the indoor test room
#   scripts/sim.sh x500_full_pitch11 --world indoor_white_floor --no-gcs --headless
#                                     D430 pitched down 11 deg variant (Mode 5 realism)
#   scripts/sim.sh x500 --headless    no window (faster; use for automated tests)
#   scripts/sim.sh x500 --no-gcs      allow arming without QGroundControl connected
#   scripts/sim.sh x500_full --vibration real
#                                     prop vibration as strong as the real drone's today (needs
#                                     sim/patches/px4-gz_bridge-vibration.patch, see docs/sim.md)
#   scripts/sim.sh x500_full --world indoor_1k --vibration sess014
#                                     vibration fitted to the real drone's raw gyro (log sess014):
#                                     tones at ~109 Hz and ~218 Hz; needs the 1 kHz world to show
#   scripts/sim.sh gz_kakute_quad --world indoor_1k --no-gcs --vibration kakute
#                                     the Kakute H7 drone as flown since 2026-11-25 (airframe 4052,
#                                     MTF-01P timing model; docs/sim.md "Kakute H7 stage")
#   scripts/sim.sh x500_full --baro real
#                                     barometer drifts while flying like the real drone's
#                                     (-5 hPa fast, -10.5 hPa slow; same patch)
#
# Ctrl-C stops everything. ROS 2 nodes go in another shell after:  source scripts/env.sh
#
# Domain / partition isolation defaults (override via env or flags so parallel tracks never collide):
#   ROS_DOMAIN_ID=11          isolated ROS 2 / PX4 uXRCE-DDS domain (rcS sets UXRCE_DDS_DOM_ID)
#   ROS_LOCALHOST_ONLY=1      keep DDS traffic on loopback
#   GZ_PARTITION=px4_sitl_11  isolated Gazebo Harmonic transport partition
#   UXRCE_PORT=8899           MicroXRCEAgent UDP port (8888 + 11, matched via PX4_UXRCE_DDS_PORT)
#   PX4_INSTANCE=0            PX4 instance id (0 keeps Gazebo model name *_0 for Pusher)
#
# External build / zero-write staging overrides (100% backward compatible when unset):
#   PX4_BUILD_DIR             PX4 SITL build dir (default: $ROOT/PX4-Autopilot/build/px4_sitl_default).
#                             When set to an external dir (e.g. /dev/shm/px4_v118_build), sim.sh stages
#                             stock + worktree models/worlds/airframes in /dev/shm/px4_sitl_stage_${GZ_PARTITION}
#                             and cleans it up on EXIT (zero writes outside worktree and /dev/shm).
#   PX4_SRC_DIR               PX4 source tree for test_data & Tools/simulation/gz (auto-detected if unset)
#   INSTALL_DIR               MicroXRCEAgent install root (default: $ROOT/install)
#   PX4_STAGE=1               force /dev/shm staging even when using the default PX4_BUILD_DIR
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-11}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export GZ_PARTITION="${GZ_PARTITION:-px4_sitl_11}"
export GZ_IP="${GZ_IP:-127.0.0.1}"
UXRCE_PORT="${UXRCE_PORT:-8899}"
export PX4_UXRCE_DDS_PORT="${PX4_UXRCE_DDS_PORT:-$UXRCE_PORT}"
PX4_INSTANCE="${PX4_INSTANCE:-0}"
export PX4_UXRCE_DDS_NS="${PX4_UXRCE_DDS_NS-}"
MODEL="gz_x500"
# PX4 refuses to arm without a ground station (QGroundControl) connected: NAV_DLL_ACT=2.
# --no-gcs turns that check off for ROS-only runs.
NAV_DLL_ACT=2
# Simulated propeller vibration (SIM_VIB_ACC m/s2, SIM_VIB_GYR rad/s per motor), off by default.
# "real": gyro tone at the real drone's level (Nov 2026 logs); accel lower than real, because the
# sim's 250 Hz IMU folds an 88 Hz tone into a slow wobble that a real kHz IMU averages away.
VIB_ACC=0 VIB_GYR=0 VIB_FSCL=1 VIB_H2=0
# Simulated barometer drift while the motors run (SIM_BARO_DRF_F / _S, hPa), off by default.
# "real": fitted to the real drone's log sess014 (Nov 15 2026): -5 hPa within ~3 s of take-off,
# another -10.5 hPa with a 40 s time constant (about 130 m of false climb in total).
BARO_F=0 BARO_S=0
while [[ $# -gt 0 ]]; do
	arg="$1"; shift
	case "$arg" in
		--headless) export HEADLESS=1 ;;
		--world) export PX4_GZ_WORLD="${1:?--world needs a name, e.g. indoor}"; shift ;;
		--no-gcs) NAV_DLL_ACT=0 ;;
		--vibration)
			case "${1:-}" in
				real) VIB_ACC=8 VIB_GYR=0.7 VIB_FSCL=1 VIB_H2=0 ;;
				# sess014 (Nov 15): raw 8.4 kHz gyro peaks at 100-130 Hz (rotation) and 190-245 Hz
				# (twice rotation, ~1.5x the power), 0.19 rad/s roll/pitch. Sim hover is 87 Hz, so
				# x1.25 puts the tones at ~109 and ~218 Hz. Use with --world indoor_1k.
				sess014) VIB_ACC=4.4 VIB_GYR=0.14 VIB_FSCL=1.25 VIB_H2=1.2 ;;
				# sess014 tones x1.7: matches the z accel of the high-rate log (log_bay/2, Nov 16:
				# sensor_combined z std 4.1 m/s2 in hover vs 2.4 with sess014; x/y end up above real).
				strong) VIB_ACC=7.5 VIB_GYR=0.24 VIB_FSCL=1.25 VIB_H2=1.2 ;;
				# Kakute H7 drone (sess113/114, 2026-11-25), same values as airframe 4052; that
				# airframe also sets the axis weights (SIM_VIB_AXW/AYW/AZW/GZW). Use with indoor_1k.
				kakute) VIB_ACC=8.7 VIB_GYR=0.13 VIB_FSCL=1.17 VIB_H2=1.0 ;;
				none) VIB_ACC=0 VIB_GYR=0 VIB_FSCL=1 VIB_H2=0 ;;
				*) echo "--vibration needs real, sess014, strong, kakute or none" >&2; exit 1 ;;
			esac
			shift ;;
		--baro)
			case "${1:-}" in
				real) BARO_F=-5 BARO_S=-10.5 ;;
				none) BARO_F=0 BARO_S=0 ;;
				*) echo "--baro needs real or none" >&2; exit 1 ;;
			esac
			shift ;;
		gz_*) MODEL="$arg" ;;
		x500*) MODEL="gz_$arg" ;;
		*) echo "usage: $0 [x500|x500_flow|x500_depth|x500_lidar_2d|x500_full|x500_full_pitch11|gz_<model>] [--world <name>] [--headless] [--no-gcs] [--vibration real|sess014|strong|none] [--baro real|none]" >&2; exit 1 ;;
	esac
done

# PX4 and its Gazebo plugins are built against the system Gazebo in /usr. If this shell has ROS
# sourced, drop the ROS paths so the copy of Gazebo bundled with ROS is not picked up instead.
_ROS2_WS_CLEAN="${ROS2_WS_DIR:-$ROOT/ros2_ws}"
_PX4_OVL_CLEAN="${PX4_MSGS_OVERLAY:-}"
[[ -n "$_PX4_OVL_CLEAN" && -f "$_PX4_OVL_CLEAN" ]] && _PX4_OVL_CLEAN="$(dirname "$_PX4_OVL_CLEAN")"
strip_ros() {
	local grep_args=(-v -e '^/opt/ros/' -e "^$ROOT/ros2_ws/")
	[[ -n "$_ROS2_WS_CLEAN" ]] && grep_args+=(-e "^$_ROS2_WS_CLEAN/")
	[[ -n "$_PX4_OVL_CLEAN" ]] && grep_args+=(-e "^$_PX4_OVL_CLEAN")
	printf '%s' "${1:-}" | tr ':' '\n' | { grep "${grep_args[@]}" || true; } | paste -sd: -
}
PATH="$(strip_ros "$PATH")"
LD_LIBRARY_PATH="$(strip_ros "${LD_LIBRARY_PATH:-}")"
export PATH LD_LIBRARY_PATH
unset ROS_DISTRO AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH GZ_CONFIG_PATH

INSTALL_DIR="${INSTALL_DIR:-$ROOT/install}"
AGENT="$INSTALL_DIR/agent/bin/MicroXRCEAgent"
[[ -x "$AGENT" ]] || { echo "DDS agent not built at $AGENT (set INSTALL_DIR to override)" >&2; exit 1; }
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
mkdir -p "$LOG_DIR"

DEFAULT_PX4_BUILD="$ROOT/PX4-Autopilot/build/px4_sitl_default"
PX4_BUILD="${PX4_BUILD_DIR:-$DEFAULT_PX4_BUILD}"
PX4_BIN="$PX4_BUILD/bin"
[[ -x "$PX4_BIN/px4" ]] || { echo "PX4 SITL binary not found at $PX4_BIN/px4 (set PX4_BUILD_DIR to override)" >&2; exit 1; }

# Resolve PX4 source dir (for test_data and stock Tools/simulation/gz models/worlds)
if [[ -z "${PX4_SRC_DIR:-}" ]]; then
	if [[ -d "$ROOT/PX4-Autopilot/test_data" ]]; then
		PX4_SRC_DIR="$ROOT/PX4-Autopilot"
	elif [[ -f "$PX4_BUILD/rootfs/gz_env.sh" ]]; then
		_gz_m="$(sed -n 's/^export PX4_GZ_MODELS=//p' "$PX4_BUILD/rootfs/gz_env.sh" | head -1)"
		if [[ -n "$_gz_m" && "$_gz_m" == */Tools/simulation/gz/models ]]; then
			PX4_SRC_DIR="${_gz_m%/Tools/simulation/gz/models}"
		fi
	fi
fi
if [[ -z "${PX4_SRC_DIR:-}" ]]; then
	if [[ -d "$HOME/src/px4_v118_test/test_data" ]]; then
		PX4_SRC_DIR="$HOME/src/px4_v118_test"
	else
		PX4_SRC_DIR="$ROOT/PX4-Autopilot"
	fi
fi

AGENT_PID=""
PARAM_PID=""
PX4_PID=""
STAGE_DIR=""
kill_gz_partition() {
	local pid
	for pid in $(pgrep -f "[g]z sim" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill "$pid" 2>/dev/null || true
		fi
	done
	for _ in 1 2 3 4 5 6; do
		local found=0
		for pid in $(pgrep -f "[g]z sim" || true); do
			if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
				found=1; break
			fi
		done
		[[ "$found" == 0 ]] && return 0
		sleep 0.5
	done
	for pid in $(pgrep -f "[g]z sim" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill -9 "$pid" 2>/dev/null || true
		fi
	done
}
cleanup() {
	[[ -n "$AGENT_PID" ]] && kill "$AGENT_PID" 2>/dev/null || true
	[[ -n "$PARAM_PID" ]] && kill "$PARAM_PID" 2>/dev/null || true
	timeout 5 "$PX4_BIN/px4-shutdown" --instance "$PX4_INSTANCE" >/dev/null 2>&1 || true
	if [[ -n "$PX4_PID" ]] && kill -0 "$PX4_PID" 2>/dev/null; then
		kill "$PX4_PID" 2>/dev/null || true
		sleep 1
		kill -9 "$PX4_PID" 2>/dev/null || true
	fi
	# Only kill px4/gz processes belonging to this exact GZ_PARTITION so other tracks are untouched.
	local pid
	for pid in $(pgrep -f "$PX4_BIN/[p]x4" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill -9 "$pid" 2>/dev/null || true
		fi
	done
	kill_gz_partition
	if [[ -n "$STAGE_DIR" && "$STAGE_DIR" == /dev/shm/px4_sitl_stage_* ]]; then
		rm -rf "$STAGE_DIR"
	fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

# Stage external /dev/shm PX4 builds cleanly with worktree models, worlds, and airframes
USE_STAGE="${PX4_STAGE:-0}"
if [[ "$PX4_BUILD" != "$DEFAULT_PX4_BUILD" ]]; then
	USE_STAGE=1
fi
if [[ "$USE_STAGE" == 1 ]]; then
	STAGE_DIR="/dev/shm/px4_sitl_stage_${GZ_PARTITION}"
	rm -rf "$STAGE_DIR"
	mkdir -p "$STAGE_DIR/models" "$STAGE_DIR/worlds" "$STAGE_DIR/etc/init.d-posix/airframes" "$STAGE_DIR/rootfs"
	if [[ -d "$PX4_SRC_DIR/Tools/simulation/gz/models" ]]; then
		for item in "$PX4_SRC_DIR/Tools/simulation/gz/models"/*; do
			if [[ -e "$item" ]]; then ln -sfn "$item" "$STAGE_DIR/models/$(basename "$item")"; fi
		done
	fi
	if [[ -d "$ROOT/sim/models" ]]; then
		for item in "$ROOT/sim/models"/*; do
			if [[ -e "$item" ]]; then ln -sfn "$item" "$STAGE_DIR/models/$(basename "$item")"; fi
		done
	fi
	if [[ -d "$PX4_SRC_DIR/Tools/simulation/gz/worlds" ]]; then
		for item in "$PX4_SRC_DIR/Tools/simulation/gz/worlds"/*; do
			if [[ -e "$item" ]]; then ln -sfn "$item" "$STAGE_DIR/worlds/$(basename "$item")"; fi
		done
	fi
	if [[ -d "$ROOT/sim/worlds" ]]; then
		for item in "$ROOT/sim/worlds"/*.sdf; do
			if [[ -e "$item" ]]; then ln -sfn "$item" "$STAGE_DIR/worlds/$(basename "$item")"; fi
		done
	fi
	for item in "$PX4_BUILD/etc"/*; do
		if [[ -e "$item" && "$(basename "$item")" != "init.d-posix" ]]; then
			ln -sfn "$item" "$STAGE_DIR/etc/$(basename "$item")"
		fi
	done
	for item in "$PX4_BUILD/etc/init.d-posix"/*; do
		if [[ -e "$item" && "$(basename "$item")" != "airframes" ]]; then
			ln -sfn "$item" "$STAGE_DIR/etc/init.d-posix/$(basename "$item")"
		fi
	done
	for item in "$PX4_BUILD/etc/init.d-posix/airframes"/*; do
		if [[ -e "$item" ]]; then ln -sfn "$item" "$STAGE_DIR/etc/init.d-posix/airframes/$(basename "$item")"; fi
	done
	if [[ -d "$ROOT/sim/airframes" ]]; then
		for item in "$ROOT/sim/airframes"/*; do
			if [[ -f "$item" ]]; then ln -sfn "$item" "$STAGE_DIR/etc/init.d-posix/airframes/$(basename "$item")"; fi
		done
	fi
	GZ_SRV_CFG="${PX4_GZ_SERVER_CONFIG:-}"
	if [[ -z "$GZ_SRV_CFG" ]]; then
		if [[ -f "/dev/shm/px4_v118_server_nogst.config" ]]; then
			GZ_SRV_CFG="/dev/shm/px4_v118_server_nogst.config"
		else
			_RAW_SRV_CFG=""
			if [[ -f "$PX4_SRC_DIR/src/modules/simulation/gz_bridge/server.config" ]]; then
				_RAW_SRV_CFG="$PX4_SRC_DIR/src/modules/simulation/gz_bridge/server.config"
			elif [[ -f "$PX4_SRC_DIR/Tools/simulation/gz/server.config" ]]; then
				_RAW_SRV_CFG="$PX4_SRC_DIR/Tools/simulation/gz/server.config"
			fi
			if [[ -n "$_RAW_SRV_CFG" ]]; then
				GZ_SRV_CFG="$STAGE_DIR/rootfs/server_nogst.config"
				python3 - "$_RAW_SRV_CFG" "$GZ_SRV_CFG" <<'PY'
import sys, xml.etree.ElementTree as ET
src_p, dst_p = sys.argv[1], sys.argv[2]
tree = ET.parse(src_p)
plugins = tree.getroot().find('plugins')
if plugins is not None:
    for p in list(plugins):
        if 'GstCamera' in (p.attrib.get('filename', '') + p.attrib.get('name', '')):
            plugins.remove(p)
tree.write(dst_p)
PY
			fi
		fi
	fi
	cat > "$STAGE_DIR/rootfs/gz_env.sh" <<EOF
#!/usr/bin/env bash
export PX4_GZ_MODELS="$STAGE_DIR/models"
export PX4_GZ_WORLDS="$STAGE_DIR/worlds"
export PX4_GZ_PLUGINS="$PX4_BUILD/src/modules/simulation/gz_plugins"
export PX4_GZ_SERVER_CONFIG="$GZ_SRV_CFG"
export GZ_SIM_RESOURCE_PATH="\${GZ_SIM_RESOURCE_PATH:+\$GZ_SIM_RESOURCE_PATH:}\$PX4_GZ_MODELS:\$PX4_GZ_WORLDS"
export GZ_SIM_SYSTEM_PLUGIN_PATH="\${GZ_SIM_SYSTEM_PLUGIN_PATH:+\$GZ_SIM_SYSTEM_PLUGIN_PATH:}\$PX4_GZ_PLUGINS"
if [ -n "\$PX4_GZ_SERVER_CONFIG" ]; then
	export GZ_SIM_SERVER_CONFIG_PATH="\$PX4_GZ_SERVER_CONFIG"
fi
EOF
	PX4_ETC="$STAGE_DIR/etc"
	PX4_ROOTFS="$STAGE_DIR/rootfs"
else
	PX4_ETC="$PX4_BUILD/etc"
	PX4_ROOTFS="$PX4_BUILD/rootfs"
fi

# Apply the ground-station and vibration settings once PX4 is up. They are set on every start (both ways) because
# PX4 saves parameter changes between runs. An environment override (PX4_PARAM_...) does not
# work for this one: the model's own defaults are loaded after it and win.
(
	for _ in $(seq 1 120); do
		if timeout 5 "$PX4_BIN/px4-param" --instance "$PX4_INSTANCE" show -q NAV_DLL_ACT >/dev/null 2>&1; then
			# Re-check for a while: a value set before the model defaults load gets overwritten.
			for _ in $(seq 1 15); do
				for kv in "NAV_DLL_ACT $NAV_DLL_ACT" "SIM_VIB_ACC $VIB_ACC" "SIM_VIB_GYR $VIB_GYR" "SIM_VIB_FSCL $VIB_FSCL" "SIM_VIB_H2 $VIB_H2" "SIM_BARO_DRF_F $BARO_F" "SIM_BARO_DRF_S $BARO_S"; do
					set -- $kv
					timeout 5 "$PX4_BIN/px4-param" --instance "$PX4_INSTANCE" show -q "$1" >/dev/null 2>&1 || continue  # sim patch not applied
					timeout 5 "$PX4_BIN/px4-param" --instance "$PX4_INSTANCE" compare -s "$1" "$2" >/dev/null 2>&1 \
						|| timeout 5 "$PX4_BIN/px4-param" --instance "$PX4_INSTANCE" set "$1" "$2" >/dev/null 2>&1 || true
				done
				sleep 2
			done
			echo "[sim] NAV_DLL_ACT=$NAV_DLL_ACT (ground station $([[ $NAV_DLL_ACT == 0 ]] && echo 'not required' || echo 'required') to arm)"
			echo "[sim] vibration: accel $VIB_ACC m/s2, gyro $VIB_GYR rad/s per motor, freq x$VIB_FSCL, 2nd harmonic $VIB_H2"
			echo "[sim] baro drift: fast $BARO_F hPa, slow $BARO_S hPa"
			exit 0
		fi
		sleep 1
	done
	echo "[sim] warning: could not set NAV_DLL_ACT (PX4 did not come up in time)" >&2
) &
PARAM_PID=$!
if pgrep -f "[M]icroXRCEAgent udp4 -p ${UXRCE_PORT}( |$)" >/dev/null; then
	echo "[sim] DDS agent already running on UDP port $UXRCE_PORT, reusing it"
else
	LD_LIBRARY_PATH="$INSTALL_DIR/agent/lib:${LD_LIBRARY_PATH:-}" "$AGENT" udp4 -p "$UXRCE_PORT" > "$LOG_DIR/agent.log" 2>&1 &
	AGENT_PID=$!
	echo "[sim] DDS agent started on UDP port $UXRCE_PORT (log: $LOG_DIR/agent.log)"
fi

if [[ "$PX4_INSTANCE" == 0 ]]; then
	PX4_WD="$PX4_ROOTFS"
else
	PX4_WD="$PX4_ROOTFS/$PX4_INSTANCE"
fi
mkdir -p "$PX4_WD/log" "$PX4_WD/eeprom"
echo "[sim] starting PX4 SITL (instance=$PX4_INSTANCE, model=$MODEL, world=${PX4_GZ_WORLD:-default}, build=$PX4_BUILD, stage=${STAGE_DIR:-none}, GZ_PARTITION=$GZ_PARTITION, ROS_DOMAIN_ID=$ROS_DOMAIN_ID, UXRCE_PORT=$UXRCE_PORT)"
PATH="$PX4_BIN:$PATH" PX4_SIM_MODEL="$MODEL" "$PX4_BIN/px4" -i "$PX4_INSTANCE" -s "etc/init.d-posix/rcS" -w "$PX4_WD" -t "$PX4_SRC_DIR/test_data" "$PX4_ETC" <&0 &
PX4_PID=$!
wait "$PX4_PID"
