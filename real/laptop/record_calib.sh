#!/bin/bash
# Laptop side: record a Kalibr calibration sequence (AprilGrid target, docs/calibration.md) on the Jetson
# with spoken cues, then copy it to data_bench/ over the USB cable.
#   real/laptop/record_calib.sh [--seconds 90] [--still 4] [--vio "--px4"] [--rs "--exposure 0 --alternate"]
# The target stays fixed (taped flat to a wall or board); the camera AND the IMU move together, so on the
# drone (2026-12-02: Kakute over uXRCE-DDS, --vio "--px4") the whole drone is moved, props off. Cues:
# "Hold still" (--still s: Kalibr and OpenVINS want a still start), "Move now" (tilt and turn on all axes up
# to ~45 deg, shift in all directions, near and far, corners of the view too, target always in view),
# a reminder every 30 s, "Hold still" for the last 5 s, "Done".
# Control goes over the USB cable if it is in, else the wfb radio (10.5.0.2, wfb_gs.sh start on the
# laptop), else the Wi-Fi IP cached by record_loop.sh. The copy waits for the cable (up to 10 min, asks for
# it): ~9 MB/s of images, the wfb radio is far too slow.
set -e
SECS=90; STILL=4; VIO=""; RS="--exposure 0 --alternate"
while [ $# -gt 0 ]; do
	case "$1" in
	--seconds) SECS=$2; shift 2 ;; --still) STILL=$2; shift 2 ;; --vio) VIO=$2; shift 2 ;; --rs) RS=$2; shift 2 ;;
	*) echo "unknown option $1"; exit 1 ;;
	esac
done
REPO=$(cd "$(dirname "$0")/../.." && pwd)
say() { echo "[$(date +%T)] $*"; spd-say -w -r -10 "$*" 2>/dev/null || true; }
until_t() { local d=$(( $1 - $(date +%s) )); [ $d -gt 0 ] && sleep $d; return 0; }
J=(ssh -o ConnectTimeout=4 -o BatchMode=yes jetson)
if ! "${J[@]}" true 2>/dev/null; then
	J=(ssh -o ConnectTimeout=6 -o BatchMode=yes -o HostName=10.5.0.2 jetson)
	if ! "${J[@]}" true 2>/dev/null; then
		J=(ssh -o ConnectTimeout=6 -o BatchMode=yes -o HostName="$(cat ~/.cache/bench-vio/wifi_ip 2>/dev/null)" -o HostKeyAlias=neifui-desktop.local jetson)
		"${J[@]}" true 2>/dev/null || { say "Cannot reach the Jetson"; exit 1; }
	fi
fi
echo "control: ${J[*]}"
"${J[@]}" 'docker ps -q -f name=drone-ros-vio' | grep -q . && { say "The Jetson camera is busy. Stop the running VIO first."; exit 1; }
say "Starting the camera. Point it at the board."
REC=$("${J[@]}" "cd ~/drone_ws && n=\$(ls -d data/rec_* 2>/dev/null | wc -l); \
	(setsid sh -c './vio_bench.sh --record $SECS --rs \"$RS\" $VIO > /tmp/record_calib.log 2>&1' </dev/null >/dev/null 2>&1 &); \
	for i in \$(seq 1 60); do sleep 0.5; m=\$(ls -d data/rec_* 2>/dev/null | wc -l); [ \$m -gt \$n ] && { ls -d data/rec_* | tail -1; exit 0; }; done; exit 1") \
	|| { say "The recording did not start"; "${J[@]}" 'tail -5 /tmp/record_calib.log'; exit 1; }
T0=$(date +%s); END=$((T0 + SECS))
echo "recording $REC, ends $(date -d @$END +%T)"
say "Recording. Hold still."
until_t $((T0 + STILL))
say "Move now. Tilt, turn and shift it. Keep the board in view."
for k in 30 60 90 120 150; do
	[ $((T0 + k)) -lt $((END - 8)) ] || break
	until_t $((T0 + k))
	say "Keep going. Closer, farther, corners."
done
until_t $((END - 5))
say "Hold still."
"${J[@]}" 'for i in $(seq 1 60); do grep -q "RECORDING DONE" /tmp/record_calib.log && exit 0; sleep 1; done; exit 1' || echo "no RECORDING DONE yet"
say "Done."
mkdir -p "$REPO/data_bench"
if ! ssh -o ConnectTimeout=3 -o BatchMode=yes jetson true 2>/dev/null; then
	say "Plug in the Jetson cable to copy."
	for i in $(seq 1 120); do ssh -o ConnectTimeout=3 -o BatchMode=yes jetson true 2>/dev/null && break; sleep 5; done
fi
scp -q -r "jetson:drone_ws/$REC" "$REPO/data_bench/"
echo "copied: data_bench/$(basename "$REC")"
