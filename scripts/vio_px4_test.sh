#!/usr/bin/env bash
# One-shot PX4 SITL test of VIO fed into EKF2 as external vision (real/jetson/vio_px4.py), the path the
# Kakute H7 drone will use (docs/vio-px4.md). Starts the sim headless (x500_full, indoor room: flow +
# rangefinder + lidar + D430 IR pair), the ROS bridge, the FC IMU for OpenVINS, OpenVINS, the EV bridge,
# flies a pattern in offboard, scores EKF2's position against ground truth, stops everything.
#
#   scripts/vio_px4_test.sh [options]
#     --ev vio|supervisor|truth|none  what EKF2 gets as external vision (default vio). supervisor =
#                           real/jetson/pos_supervisor.py (slow absolute correction, lidar > VIO > none);
#                           truth = simulator pose through vio_px4.py; none = flow + rangefinder only
#                           (EKF2_EV_CTRL 0)
#     --profile name        flight script: square (default, offboard_pattern_test.py), faults (110 s
#                           hover + pushes + 360 yaw + faults, supervisor_flight.py), hover3m (180 s hover)
#     --fault-args "..."    run scripts/ev_fault_inject.py with these args (/fault/poseimu, /fault/points_, /fault/scan)
#     --evp-gate F          EKF2_EVP_GATE (default 5.0; supervisor uses 3.0)
#     --evp-noise F         EKF2_EVP_NOISE (default 0.10; supervisor uses 0.15)
#     --eva-noise F         EKF2_EVA_NOISE (default 0.10; supervisor uses 0.05)
#     --obstacles           also run real/jetson/obstacle_px4.py --sim (verifies /fmu/in/obstacle_distance)
#     --route name|"x,y;.." offboard_pattern_test.py --route (room = 68 m loop around the indoor room)
#     --side m --alt m --speed m/s   square pattern (defaults 3.0, 1.5, 0.7) when no --route
#     --record DIR          ros2 bag of /scan, truth, OpenVINS poses, EKF2 position + attitude, FC IMU (for
#                           real/loopclose/scan_loc.py and replays)
#     --vio-off A-B         stop sending VIO between A and B s after take-off (EV outage; flow carries)
#     --ev-ctrl N           EKF2_EV_CTRL with --ev vio|truth (default 5 = horizontal position + velocity)
#     --bridge-args "..."   extra vio_px4.py options
#     --timeout s           flight time limit (default 400)
#     --tag name            label for logs (logs/vio_px4[_tag]_*.log) and the RESULT line
#     --mag-type N          EKF2_MAG_TYPE (default 0 auto; 1 heading only; 6 init only = with --ev-ctrl 13
#                           the heading then comes from VIO). Needs an ekf2 restart, done before arming.
#                           Auto switched heading -> 3D mag 17 s into a flight and reset the yaw; the EV
#                           frame alignment lagged and EKF2 rejected EV for ~4 s (2026-12-01)
#     --drift "S Y RW"      sim OpenVINS drifts ~0.2 %; make it drift like the real one (scripts/vio_drift.py:
#                           scale error, yaw deg/min, random walk m/sqrt(s); e.g. "0.03 2.0 0.06")
#     --lidar-map FILE      correct the (drifted) VIO with the lidar against this scan_loc.py map
#                           (real/jetson/lidar_loc.py) before the bridge
#     --vio-restart T       kill OpenVINS T s after the flight script starts and start a fresh one in the air
#     --init-from-fc        the fresh OpenVINS starts from the FC's state (sim/patches/openvins-init-state.patch,
#                           vio_px4.py --init-topic) instead of waiting for stillness
#     --baro-ctrl 0|1       EKF2_BARO_CTRL (default 1, as on the Kakute). With 0 the height comes from
#                           the rangefinder alone, which PX4 v1.17 fuses through fuseHaglRng without
#                           refreshing _time_last_hgt_fuse: isHeightResetRequired() is then always true and
#                           EV velocity fusion resets vz on every EV sample (5583 resets in one flight,
#                           2026-12-01), and the land detector never sees "landed" (setpoint keeps resetting)
#
# PX4 keeps parameters between SITL runs, so every EKF2 parameter this touches is set on every run.
# Last line: RESULT <tag> flight=PASS|FAIL <ekf_eval summary> | <vio_eval summary>
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EV=vio ROUTE="" SIDE=3.0 ALT=1.5 SPEED=0.7 REC="" TAG="" TIMEOUT=400 EV_CTRL=5 BRIDGE_ARGS="" VIO_OFF="" BARO=1 MAGT=0 DRIFT="" LMAP="" VRESTART="" INITFC=0 PROFILE="" FAULT_ARGS="" EVP_GATE=5.0 EVP_NOISE=0.10 EVA_NOISE=0.10 OBSTACLES=0
while [[ $# -gt 0 ]]; do
	case "$1" in
		--ev) EV="$2"; shift 2 ;;
		--profile) PROFILE="$2"; shift 2 ;;
		--fault-args) FAULT_ARGS="$2"; shift 2 ;;
		--evp-gate) EVP_GATE="$2"; shift 2 ;;
		--evp-noise) EVP_NOISE="$2"; shift 2 ;;
		--eva-noise) EVA_NOISE="$2"; shift 2 ;;
		--obstacles) OBSTACLES=1; shift ;;
		--route) ROUTE="$2"; shift 2 ;;
		--side) SIDE="$2"; shift 2 ;;
		--alt) ALT="$2"; shift 2 ;;
		--speed) SPEED="$2"; shift 2 ;;
		--record) REC="$2"; shift 2 ;;
		--tag) TAG="$2"; shift 2 ;;
		--timeout) TIMEOUT="$2"; shift 2 ;;
		--ev-ctrl) EV_CTRL="$2"; shift 2 ;;
		--bridge-args) BRIDGE_ARGS="$2"; shift 2 ;;
		--vio-off) VIO_OFF="$2"; shift 2 ;;
		--baro-ctrl) BARO="$2"; shift 2 ;;
		--mag-type) MAGT="$2"; shift 2 ;;
		--drift) DRIFT="$2"; shift 2 ;;
		--lidar-map) LMAP="$2"; shift 2 ;;
		--vio-restart) VRESTART="$2"; shift 2 ;;
		--init-from-fc) INITFC=1; shift ;;
		*) sed -n '2,45p' "$0" >&2; exit 1 ;;
	esac
done
case "$EV" in vio|supervisor|truth|none) ;; *) echo "--ev vio|supervisor|truth|none" >&2; exit 1 ;; esac
L="$ROOT/logs"
P="$L/vio_px4${TAG:+_$TAG}"
mkdir -p "$L"
PARAM="$ROOT/PX4-Autopilot/build/px4_sitl_default/bin/px4-param"

PIDS=()
cleanup() {
	[[ -f "${P}_vio2.pid" ]] && PIDS+=("$(cat "${P}_vio2.pid")") && rm -f "${P}_vio2.pid"
	for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null || true; done
	sleep 4
	for p in "${PIDS[@]}"; do kill -- "-$p" 2>/dev/null || true; done
}
trap cleanup EXIT

setsid bash -c "sleep infinity | '$ROOT/scripts/sim.sh' x500_full --world indoor --no-gcs --headless" > "${P}_sim.log" 2>&1 &
PIDS+=($!)
echo "[vio_px4_test${TAG:+ $TAG}] waiting for PX4..."
for _ in $(seq 120); do grep -q "Ready for takeoff" "${P}_sim.log" 2>/dev/null && break; sleep 3; done
grep -q "Ready for takeoff" "${P}_sim.log" || { echo "[vio_px4_test] sim did not come up, see ${P}_sim.log" >&2; exit 1; }

ULOG_DIR="$ROOT/PX4-Autopilot/build/px4_sitl_default/rootfs/log"
PREV_ULOG="$(find "$ULOG_DIR" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
if [[ "$EV" == none ]]; then CTRL=0; else CTRL=$EV_CTRL; fi
for kv in "EKF2_EV_CTRL $CTRL" "EKF2_EV_QMIN 50" "EKF2_EV_DELAY 0" "EKF2_EV_NOISE_MD 0" "EKF2_EVP_GATE $EVP_GATE" "EKF2_EVP_NOISE $EVP_NOISE" "EKF2_EVA_NOISE $EVA_NOISE" "EKF2_BARO_CTRL $BARO" "EKF2_MAG_TYPE $MAGT" "SDLOG_PROFILE 139"; do
	set -- $kv
	"$PARAM" set "$1" "$2" > /dev/null
done
# EKF2_MAG_TYPE is read at start: restart ekf2 so this run uses it, then let it align again.
# Also restart logger so SDLOG_PROFILE 139 (full-rate actuator_motors) takes effect in a fresh ULog.
"$ROOT/PX4-Autopilot/build/px4_sitl_default/bin/px4-logger" stop > /dev/null 2>&1 || true
"$ROOT/PX4-Autopilot/build/px4_sitl_default/bin/px4-ekf2" stop > /dev/null 2>&1 || true
sleep 1
"$ROOT/PX4-Autopilot/build/px4_sitl_default/bin/px4-ekf2" start > /dev/null 2>&1 || true
"$ROOT/PX4-Autopilot/build/px4_sitl_default/bin/px4-logger" start -b 1000 -t -e > /dev/null 2>&1 || true
sleep 8
echo "[vio_px4_test] EV $EV, EKF2_EV_CTRL $CTRL, GATE $EVP_GATE, NOISE $EVP_NOISE, BARO $BARO, MAG_TYPE $MAGT"

setsid "$ROOT/scripts/bridge.sh" > "${P}_bridge.log" 2>&1 &
PIDS+=($!)
sleep 4
setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 '$ROOT/scripts/px4_imu_to_ros.py' --source filtered --offset-from-clock --ros-args -p use_sim_time:=true" > "${P}_imu.log" 2>&1 &
PIDS+=($!)
VIO_EXTRA=()
[[ "$INITFC" == 1 ]] && VIO_EXTRA=(-p topic_init_state:=/ov_msckf/init_state)
setsid "$ROOT/scripts/vio.sh" "$ROOT/sim/openvins_fc" "${VIO_EXTRA[@]}" > "${P}_vio.log" 2>&1 &
PIDS+=($!)
VIOPID=$!
echo "[vio_px4_test${TAG:+ $TAG}] waiting for OpenVINS to initialise..."
for _ in $(seq 60); do grep -q "successful initialization" "${P}_vio.log" 2>/dev/null && break; sleep 2; done
grep -q "successful initialization" "${P}_vio.log" || echo "[vio_px4_test] OpenVINS did not initialise in 120 s" >&2

POSE_TOPIC=/ov_msckf/poseimu
POINTS_PREFIX=/ov_msckf/points_
SCAN_TOPIC=/scan
if [[ -n "$FAULT_ARGS" ]]; then
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/scripts/ev_fault_inject.py' $FAULT_ARGS" > "${P}_fault.log" 2>&1 &
	PIDS+=($!)
	POSE_TOPIC=/fault/poseimu
	POINTS_PREFIX=/fault/points_
	SCAN_TOPIC=/fault/scan
elif [[ -n "$DRIFT" ]]; then
	set -- $DRIFT
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/scripts/vio_drift.py' --scale $1 --yaw $2 --rw $3" > "${P}_drift.log" 2>&1 &
	PIDS+=($!)
	POSE_TOPIC=/vio_drift/poseimu
fi
if [[ "$OBSTACLES" == 1 ]]; then
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/obstacle_px4.py' --sim" > "${P}_obs.log" 2>&1 &
	PIDS+=($!)
fi
if [[ "$EV" == supervisor ]]; then
	SARGS="--sim --pose-topic $POSE_TOPIC --points-prefix $POINTS_PREFIX --scan-topic $SCAN_TOPIC $BRIDGE_ARGS"
	[[ -n "$LMAP" ]] && SARGS="$SARGS --lidar-map $LMAP"
	[[ "$INITFC" == 1 ]] && SARGS="$SARGS --init-topic /ov_msckf/init_state"
	echo "[vio_px4_test] EV supervisor (pose=$POSE_TOPIC, scan=$SCAN_TOPIC, map=${LMAP:-none})"
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/pos_supervisor.py' $SARGS --log '$L/pos_sup_csv'" > "${P}_ev.log" 2>&1 &
	PIDS+=($!)
	EVPID=$!
else
	if [[ -n "$LMAP" ]]; then
		setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/lidar_loc.py' --map '$LMAP' --vio-topic $POSE_TOPIC --sim --log '${P}_lidar.csv'" > "${P}_lidar.log" 2>&1 &
		PIDS+=($!)
		POSE_TOPIC=/lidar_loc/poseimu
	fi
	if [[ "$EV" != none ]]; then
		BARGS="--sim --pose-topic $POSE_TOPIC --points-prefix $POINTS_PREFIX $BRIDGE_ARGS"
		[[ "$INITFC" == 1 ]] && BARGS="$BARGS --init-topic /ov_msckf/init_state"
		[[ "$EV" == truth ]] && BARGS="--truth $BRIDGE_ARGS"
		echo "[vio_px4_test] EV from $([[ "$EV" == truth ]] && echo truth || echo "$POSE_TOPIC")"
		setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/vio_px4.py' $BARGS --log '$L/vio_px4_csv'" > "${P}_ev.log" 2>&1 &
		PIDS+=($!)
		EVPID=$!
	fi
fi
if [[ -n "$REC" ]]; then
	rm -rf "$REC"
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec ros2 bag record -o '$REC' --use-sim-time /scan /sim/ground_truth/odom /ov_msckf/poseimu /fmu/out/vehicle_local_position /fmu/out/vehicle_local_position_v1 /fmu/out/vehicle_attitude /fmu_imu /clock" > "${P}_rec.log" 2>&1 &
	PIDS+=($!)
fi
sleep 3

source "$ROOT/scripts/env.sh"
python3 "$ROOT/scripts/ekf_eval.py" --csv "$L/ekf_eval${TAG:+_$TAG}.csv" > "${P}_ekf.log" 2>&1 &
EKF=$!
python3 "$ROOT/scripts/vio_eval.py" --imu-at 0 0 0 --csv "$L/vio_eval_px4${TAG:+_$TAG}.csv" > "${P}_vioeval.log" 2>&1 &
VEV=$!
if [[ -n "$VIO_OFF" && "$EV" != none ]]; then
	# pause the EV bridge (SIGSTOP/SIGCONT) A..B s after the flight starts: no EV reaches EKF2 meanwhile
	A=${VIO_OFF%-*} B=${VIO_OFF#*-}
	( sleep "$A"; kill -STOP -- "-$EVPID" 2>/dev/null; echo "[vio_px4_test] EV paused at $A s"; sleep $((B - A)); kill -CONT -- "-$EVPID" 2>/dev/null; echo "[vio_px4_test] EV resumed at $B s" ) &
fi
if [[ -n "$VRESTART" ]]; then
	# kill the running OpenVINS mid-flight and start a fresh one (same options) in the air
	# (|| true: with set -e a kill of an already-dead group ended this subshell before the restart)
	( sleep "$VRESTART"; kill -INT -- "-$VIOPID" 2>/dev/null || true; sleep 2; kill -- "-$VIOPID" 2>/dev/null || true
	  echo "[vio_px4_test] OpenVINS killed at $VRESTART s, restarting"
	  setsid "$ROOT/scripts/vio.sh" "$ROOT/sim/openvins_fc" "${VIO_EXTRA[@]}" > "${P}_vio2.log" 2>&1 &
	  echo $! > "${P}_vio2.pid" ) &
fi
FLIGHT=0
if [[ "$PROFILE" == faults || "$PROFILE" == hover3m ]]; then
	echo "[vio_px4_test${TAG:+ $TAG}] flying profile $PROFILE at ${ALT} m..."
	python3 "$ROOT/scripts/supervisor_flight.py" --profile "$PROFILE" --alt "$ALT" --sim-time --timeout "$TIMEOUT" > "${P}_flight.log" 2>&1 || FLIGHT=$?
else
	echo "[vio_px4_test${TAG:+ $TAG}] flying ($([[ -n "$ROUTE" ]] && echo "route $ROUTE" || echo "${SIDE} m square") at ${ALT} m, ${SPEED} m/s)..."
	PAT=(--alt "$ALT" --speed "$SPEED" --sim-time --timeout "$TIMEOUT")
	if [[ -n "$ROUTE" ]]; then PAT+=(--route "$ROUTE"); else PAT+=(--side "$SIDE"); fi
	python3 "$ROOT/scripts/offboard_pattern_test.py" "${PAT[@]}" > "${P}_flight.log" 2>&1 || FLIGHT=$?
fi
kill -INT "$EKF" "$VEV"; wait "$EKF" || true; wait "$VEV" || true
"$ROOT/PX4-Autopilot/build/px4_sitl_default/bin/px4-logger" stop > /dev/null 2>&1 || true
sleep 2
NEW_ULOG="$(find "$ULOG_DIR" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
SCORE_LINE=""
if [[ -n "$NEW_ULOG" && "$NEW_ULOG" != "$PREV_ULOG" ]]; then
	cp "$NEW_ULOG" "${P}.ulg"
	SCORE_LINE="$(python3 "$ROOT/scripts/supervisor_score.py" "${P}.ulg" 2>&1 || true)"
	echo "$SCORE_LINE"
fi
echo "[vio_px4_test] flight: $(tail -1 "${P}_flight.log")"
tail -3 "${P}_ev.log" 2>/dev/null || true
cat "${P}_ekf.log" | tail -1
tail -4 "${P}_vioeval.log"
if [[ -f "${P}_vio2.pid" ]]; then
	kill -INT -- "-$(cat "${P}_vio2.pid")" 2>/dev/null || true
	echo "[vio_px4_test] restarted OpenVINS: $(grep -m1 -E "successful initialization|started from the external state" "${P}_vio2.log" || echo "never initialised")"
	rm -f "${P}_vio2.pid"
fi
echo "RESULT ${TAG:-default} ev=$EV flight=$([[ $FLIGHT -eq 0 ]] && echo PASS || echo FAIL) $(tail -1 "${P}_ekf.log")"
exit "$FLIGHT"
