#!/usr/bin/env bash
# Start the simulated drone: DDS agent (PX4 <-> ROS 2 bridge) + PX4 SITL + Gazebo.
#
#   scripts/sim.sh                    stock quad, Gazebo window
#   scripts/sim.sh x500_flow          quad with optical flow + rangefinder (like the MTF-01P)
#   scripts/sim.sh x500_depth         quad with a forward depth camera (like the RealSense)
#   scripts/sim.sh x500_lidar_2d      quad with a 360-degree 2D lidar (like the YDLidar)
#   scripts/sim.sh x500_full --world indoor
#                                     all of the above on one quad, in the indoor test room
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
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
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
		*) echo "usage: $0 [x500|x500_flow|x500_depth|x500_lidar_2d|gz_<model>] [--world <name>] [--headless] [--no-gcs] [--vibration real|sess014|strong|none] [--baro real|none]" >&2; exit 1 ;;
	esac
done

# PX4 and its Gazebo plugins are built against the system Gazebo in /usr. If this shell has ROS
# sourced, drop the ROS paths so the copy of Gazebo bundled with ROS is not picked up instead.
strip_ros() { printf '%s' "${1:-}" | tr ':' '\n' | { grep -v -e '^/opt/ros/' -e "^$ROOT/ros2_ws/" || true; } | paste -sd: -; }
PATH="$(strip_ros "$PATH")"
LD_LIBRARY_PATH="$(strip_ros "${LD_LIBRARY_PATH:-}")"
export PATH LD_LIBRARY_PATH
unset ROS_DISTRO AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH GZ_CONFIG_PATH

AGENT="$ROOT/install/agent/bin/MicroXRCEAgent"
[[ -x "$AGENT" ]] || { echo "DDS agent not built at $AGENT" >&2; exit 1; }
mkdir -p "$ROOT/logs"

AGENT_PID=""
PARAM_PID=""
cleanup() {
	[[ -n "$AGENT_PID" ]] && kill "$AGENT_PID" 2>/dev/null || true
	[[ -n "$PARAM_PID" ]] && kill "$PARAM_PID" 2>/dev/null || true
	# PX4 can leave its Gazebo server (and occasionally itself) running after Ctrl-C, and a
	# Gazebo server that is rendering cameras ignores a plain TERM: ask, wait, then force.
	local gz_pattern="gz sim .*$ROOT/PX4-Autopilot"
	pkill -f "$gz_pattern" 2>/dev/null || true
	pkill -9 -f "$ROOT/PX4-Autopilot/build/px4_sitl_default/bin/px4\$" 2>/dev/null || true
	for _ in 1 2 3 4 5 6; do
		pgrep -f "$gz_pattern" >/dev/null || return 0
		sleep 0.5
	done
	pkill -9 -f "$gz_pattern" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

# Apply the ground-station and vibration settings once PX4 is up. They are set on every start (both ways) because
# PX4 saves parameter changes between runs. An environment override (PX4_PARAM_...) does not
# work for this one: the model's own defaults are loaded after it and win.
PX4_BIN="$ROOT/PX4-Autopilot/build/px4_sitl_default/bin"
(
	for _ in $(seq 1 120); do
		if "$PX4_BIN/px4-param" show -q NAV_DLL_ACT >/dev/null 2>&1; then
			# Re-check for a while: a value set before the model defaults load gets overwritten.
			for _ in $(seq 1 15); do
				for kv in "NAV_DLL_ACT $NAV_DLL_ACT" "SIM_VIB_ACC $VIB_ACC" "SIM_VIB_GYR $VIB_GYR" "SIM_VIB_FSCL $VIB_FSCL" "SIM_VIB_H2 $VIB_H2" "SIM_BARO_DRF_F $BARO_F" "SIM_BARO_DRF_S $BARO_S"; do
					set -- $kv
					"$PX4_BIN/px4-param" show -q "$1" >/dev/null 2>&1 || continue  # sim patch not applied
					"$PX4_BIN/px4-param" compare -s "$1" "$2" >/dev/null 2>&1 \
						|| "$PX4_BIN/px4-param" set "$1" "$2" >/dev/null 2>&1 || true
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
if pgrep -x MicroXRCEAgent >/dev/null; then
	echo "[sim] DDS agent already running, reusing it"
else
	LD_LIBRARY_PATH="$ROOT/install/agent/lib:$LD_LIBRARY_PATH" "$AGENT" udp4 -p 8888 > "$ROOT/logs/agent.log" 2>&1 &
	AGENT_PID=$!
	echo "[sim] DDS agent started (log: logs/agent.log)"
fi

cd "$ROOT/PX4-Autopilot"
echo "[sim] starting PX4 SITL with model $MODEL in world ${PX4_GZ_WORLD:-default}"
make px4_sitl "$MODEL"
