#!/usr/bin/env bash
# One-shot VIO test in the simulator: start the sim headless, the ROS bridge and OpenVINS, fly
# the square pattern, score OpenVINS against ground truth, then stop everything it started.
#
#   scripts/vio_test.sh [options]
#     --side m --alt m --speed m/s     flight pattern (defaults 3.0, 1.5, 0.7)
#     --wall brick|painted|dark        what the forward cameras see (restored afterwards)
#     --floor concrete|dark|plain
#     --vib-acc m/s2 --vib-gyr rad/s   prop vibration on the camera IMU (scripts/imu_degrade.py)
#     --vib-freq Hz --imu-noise K --imu-delay s
#     --light k                        dim IR images: k = fraction of the room light, with
#                                      sensor noise and capped auto-gain (scripts/ir_degrade.py)
#     --vibration p --baro p           PX4 presets (flight IMU / baro only, see docs/sim.md)
#     --world indoor|indoor_1k         indoor_1k: 1 kHz flight IMU (needed for --vibration sess014),
#                                      about 4x slower than real time
#     --imu bracket|fc                 bracket: IMU on the camera bracket (sim/openvins)
#                                      fc: flight controller IMU via PX4 (sim/openvins_fc;
#                                      the --vibration presets reach this one)
#     --fc-source filtered|combined    with --imu fc: PX4's filtered gyro/accel (default) or the
#                                      raw-averaged sensor_combined (scripts/px4_imu_to_ros.py)
#     --config dir                     OpenVINS config (default: from --imu)
#     --tag name                       label for the RESULT line and log names
#
# Logs: logs/vio_test[_tag]_{sim,bridge,vio,imu,flight,eval}.log; tracks: logs/vio_eval[_tag].csv
# Last line: RESULT <tag> flight=<PASS|FAIL> rmse=.. max=.. final=.. drift=..% cpu=..%
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIDE=3.0 ALT=1.5 SPEED=0.7 CONFIG="" IMU=bracket FC_SOURCE=filtered SIM_EXTRA=() TAG="" WORLD=indoor
WALL=brick FLOOR=concrete DEG=() LIGHT=""
while [[ $# -gt 0 ]]; do
	case "$1" in
		--side) SIDE="$2"; shift 2 ;;
		--alt) ALT="$2"; shift 2 ;;
		--speed) SPEED="$2"; shift 2 ;;
		--config) CONFIG="$2"; shift 2 ;;
		--imu) IMU="$2"; shift 2 ;;
		--fc-source) FC_SOURCE="$2"; shift 2 ;;
		--world) WORLD="$2"; shift 2 ;;
		--tag) TAG="$2"; shift 2 ;;
		--wall) WALL="$2"; shift 2 ;;
		--floor) FLOOR="$2"; shift 2 ;;
		--vib-acc|--vib-gyr|--vib-freq) DEG+=("$1" "$2"); shift 2 ;;
		--imu-noise) DEG+=(--noise "$2"); shift 2 ;;
		--imu-delay) DEG+=(--delay "$2"); shift 2 ;;
		--light) LIGHT="$2"; shift 2 ;;
		--vibration|--baro) SIM_EXTRA+=("$1" "$2"); shift 2 ;;
		*) sed -n '2,17p' "$0" >&2; exit 1 ;;
	esac
done
case "$IMU" in
	bracket) CONFIG="${CONFIG:-$ROOT/sim/openvins}" ;;
	fc)
		CONFIG="${CONFIG:-$ROOT/sim/openvins_fc}"
		[[ ${#DEG[@]} -eq 0 ]] || { echo "--vib-*/--imu-* act on the bracket IMU; with --imu fc use --vibration" >&2; exit 1; }
		;;
	*) echo "--imu needs bracket or fc" >&2; exit 1 ;;
esac
L="$ROOT/logs"
P="$L/vio_test${TAG:+_$TAG}"
mkdir -p "$L"

PIDS=()
cleanup() {
	# SIGINT first so PX4 and the ROS nodes shut down cleanly, then make sure.
	for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null || true; done
	sleep 4
	for p in "${PIDS[@]}"; do kill -- "-$p" 2>/dev/null || true; done
	if [[ "$WALL" != brick || "$FLOOR" != concrete ]]; then
		python3 "$ROOT/sim/tools/make_textures.py" > /dev/null # back to the committed textures
	fi
}
trap cleanup EXIT

if [[ "$WALL" != brick || "$FLOOR" != concrete ]]; then
	python3 "$ROOT/sim/tools/make_textures.py" --wall "$WALL" --floor "$FLOOR" > /dev/null
fi

# Each part runs in its own process group (setsid) so cleanup can stop its whole tree.
# PX4's shell reads stdin; `sleep infinity |` keeps it open so it does not spin on EOF.
setsid bash -c "sleep infinity | '$ROOT/scripts/sim.sh' x500_full --world '$WORLD' --no-gcs --headless ${SIM_EXTRA[*]}" > "${P}_sim.log" 2>&1 &
PIDS+=($!)
echo "[vio_test${TAG:+ $TAG}] waiting for PX4..."
for _ in $(seq 120); do grep -q "Ready for takeoff" "${P}_sim.log" 2>/dev/null && break; sleep 3; done
grep -q "Ready for takeoff" "${P}_sim.log" || { echo "[vio_test] sim did not come up, see ${P}_sim.log" >&2; exit 1; }

setsid "$ROOT/scripts/bridge.sh" > "${P}_bridge.log" 2>&1 &
PIDS+=($!)
sleep 4
VIO_ARGS=()
if [[ ${#DEG[@]} -gt 0 ]]; then
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 '$ROOT/scripts/imu_degrade.py' ${DEG[*]}" > "${P}_imu.log" 2>&1 &
	PIDS+=($!)
	VIO_ARGS=(-r /camera/imu:=/camera/imu_degraded)
fi
if [[ -n "$LIGHT" ]]; then
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 '$ROOT/scripts/ir_degrade.py' --light $LIGHT" > "${P}_ir.log" 2>&1 &
	PIDS+=($!)
	VIO_ARGS+=(-r /camera/infra1/image_rect_raw:=/camera/infra1/image_dim -r /camera/infra2/image_rect_raw:=/camera/infra2/image_dim)
fi
if [[ "$IMU" == fc ]]; then
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 '$ROOT/scripts/px4_imu_to_ros.py' --source '$FC_SOURCE' --offset-from-clock --ros-args -p use_sim_time:=true" > "${P}_imu.log" 2>&1 &
	PIDS+=($!)
fi
setsid "$ROOT/scripts/vio.sh" "$CONFIG" "${VIO_ARGS[@]}" > "${P}_vio.log" 2>&1 &
PIDS+=($!)
# Arm only once OpenVINS has initialised: it needs ~1.5 s of stillness, and arming starts the
# prop vibration that makes it refuse ("platform moving too much"). Same rule on the real drone.
echo "[vio_test${TAG:+ $TAG}] waiting for OpenVINS to initialise..."
for _ in $(seq 60); do grep -q "successful initialization" "${P}_vio.log" 2>/dev/null && break; sleep 2; done
grep -q "successful initialization" "${P}_vio.log" || echo "[vio_test] OpenVINS did not initialise in 120 s; flying anyway" >&2

source "$ROOT/scripts/env.sh"
EVAL_ARGS=()
[[ "$IMU" == fc ]] && EVAL_ARGS=(--imu-at 0 0 0)
python3 "$ROOT/scripts/vio_eval.py" "${EVAL_ARGS[@]}" --csv "$L/vio_eval${TAG:+_$TAG}.csv" > "${P}_eval.log" 2>&1 &
EVAL=$!
echo "[vio_test${TAG:+ $TAG}] flying a ${SIDE} m square at ${ALT} m, ${SPEED} m/s..."
FLIGHT=0
python3 "$ROOT/scripts/offboard_pattern_test.py" --alt "$ALT" --side "$SIDE" --speed "$SPEED" --sim-time --timeout 240 > "${P}_flight.log" 2>&1 || FLIGHT=$?
kill -INT "$EVAL"; wait "$EVAL" || true

CPU="?"
OV=$(pgrep -n -f lib/ov_msckf/run_subscribe_msckf || true)
if [[ -n "$OV" ]]; then
	read -r CPU_S RUN_S < <(ps -o times=,etimes= -p "$OV")
	CPU=$((100 * CPU_S / RUN_S))
fi
echo "[vio_test] flight: $(tail -1 "${P}_flight.log")"
echo "[vio_test] OpenVINS CPU: ${CPU}% of one laptop core (a Nano A57 core is roughly 4-6x slower)"
cat "${P}_eval.log"
E="${P}_eval.log"
num() { sed -n "s/.*$1 *\([0-9.]*\).*/\1/p" "$E" | head -1; }
echo "RESULT ${TAG:-default} flight=$([[ $FLIGHT -eq 0 ]] && echo PASS || echo FAIL) rmse=$(num RMSE) max=$(num max) final=$(num final) drift=$(num drift)% cpu=${CPU}%"
exit "$FLIGHT"
