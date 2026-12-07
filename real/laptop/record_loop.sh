#!/bin/bash
# Laptop side: record a hand-carried VIO test loop on the bench with spoken cues and a big countdown page,
# so the person carrying the bench never has to read instructions or watch a clock.
#   real/laptop/record_loop.sh [--seconds 180] [--still 6] [--back 45] [--rs "--exposure 0 --alternate"] [--timeshift S]
#                              [--vio "--px4 --lidar"] [--wait 30]
# --wait N: first say "Unplug the cable, put it on the mark" and wait N s, so pulling the cable does not
# shake the still start (the link then goes over Wi-Fi or the wfb radio).
# --vio: more vio_bench.sh options, e.g. "--px4 --lidar" for the Kakute drone (FC over uXRCE-DDS on TEL1,
# its attitude/EKF topics and /scan go into the bag too; 2026-12-02). --rs/--timeshift go to vio_bench.sh; defaults: its exposure controller, and
# vio_bench.sh's time shift (14.8 ms on the bench, 9.8 ms with --px4: drone Kalibr 2026-12-02).
# Control after the cable is pulled: the Jetson's Wi-Fi IP (wifi_mode.sh wifi), else the wfb-ng tunnel
# 10.5.0.2 (wifi_mode.sh wfb + sudo real/laptop/wfb_gs.sh start on the laptop).
# Before running: put the bench on its mark (tape at two corners / along the back edge), facing the way
# it will face at the end. The script:
#   1. starts ./vio_bench.sh --record on the Jetson (USB cable if present, else Wi-Fi) and waits until
#      the bag is really being written,
#   2. says "Recording. Hold still." -> after --still s "Go" -> at --back s before the end "Head back to
#      the mark" -> 25 s before the end "Put it on the mark now" -> 15 s before "Hold still" -> "Done",
#   3. shows the same as one big word + seconds left on http://localhost:8092 (state.json polled),
#   4. copies the recording to data_bench/ and prints its name.
# The still periods at both ends matter: OpenVINS initialises only from stillness, and the end on the mark
# is the ground truth (start pose == end pose) that replays are scored against.
set -e
SECS=180; STILL=6; BACK=45; RS="--exposure 0 --alternate"; TS=""; VIO=""; WAIT=0
while [ $# -gt 0 ]; do
	case "$1" in
	--seconds) SECS=$2; shift 2 ;; --still) STILL=$2; shift 2 ;; --back) BACK=$2; shift 2 ;;
	--rs) RS=$2; shift 2 ;; --timeshift) TS=$2; shift 2 ;; --vio) VIO=$2; shift 2 ;; --wait) WAIT=$2; shift 2 ;;
	*) echo "unknown option $1"; exit 1 ;;
	esac
done
REPO=$(cd "$(dirname "$0")/../.." && pwd)
UI=$(mktemp -d)
say() { echo "[$(date +%T)] $*"; spd-say -w -r -10 "$*" 2>/dev/null || true; }
until_t() { local d=$(( $1 - $(date +%s) )); [ $d -gt 0 ] && sleep $d; return 0; }
phase() { printf '{"phase": "%s", "end": %s, "note": "%s"}\n' "$1" "$2" "$3" > "$UI/state.json.tmp"; mv "$UI/state.json.tmp" "$UI/state.json"; }

cat > "$UI/index.html" <<'EOF'
<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Loop recording</title>
<style>body{margin:0;height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;font-family:sans-serif;background:#111;color:#fff}
#p{font-size:22vw;font-weight:800;line-height:1}#s{font-size:12vw;font-variant-numeric:tabular-nums}#n{font-size:4vw;opacity:.8;text-align:center;padding:0 16px}</style>
<div id="p">-</div><div id="s"></div><div id="n"></div>
<script>const C={WAIT:'#555',STILL:'#c62828',GO:'#2e7d32',BACK:'#ef6c00',MARK:'#ef6c00',HOLD:'#c62828',DONE:'#1565c0'};
async function f(){try{const s=await (await fetch('state.json',{cache:'no-store'})).json();document.getElementById('p').textContent=s.phase;
document.body.style.background=C[s.phase]||'#111';document.getElementById('n').textContent=s.note;
document.getElementById('s').textContent=s.end>0?Math.max(0,Math.ceil(s.end-Date.now()/1000))+' s':''}catch(e){}}setInterval(f,250);f()</script>
EOF
phase WAIT 0 "starting the camera on the Jetson - keep the bench on the mark"
(cd "$UI" && exec python3 -m http.server 8092 --bind 127.0.0.1 >/dev/null 2>&1) &
HTTP=$!
trap 'kill $HTTP 2>/dev/null; rm -rf "$UI"' EXIT
echo "Countdown page: http://localhost:8092"
xdg-open http://localhost:8092 >/dev/null 2>&1 || true

# route: cable first (fast copy), else the Wi-Fi IP cached by bench-vio-laptop.sh, else the wfb tunnel
WJ=(ssh -o ConnectTimeout=4 -o BatchMode=yes -o HostName="$(cat ~/.cache/bench-vio/wifi_ip 2>/dev/null)" -o HostKeyAlias=neifui-desktop.local jetson-wifi)
"${WJ[@]}" true 2>/dev/null || WJ=(ssh -o ConnectTimeout=8 -o BatchMode=yes -o HostName=10.5.0.2 jetson)
"${WJ[@]}" true 2>/dev/null || { say "No Wi-Fi or radio link to the Jetson"; exit 1; }   # needed once the cable is pulled
echo "link without the cable: ${WJ[*]}"
J=(ssh -o ConnectTimeout=4 -o BatchMode=yes jetson)
"${J[@]}" true 2>/dev/null || J=("${WJ[@]}")
"${J[@]}" 'docker ps -q -f name=drone-ros-vio' | grep -q . && { say "The Jetson camera is busy. Stop the running VIO first."; exit 1; }
if [ "$WAIT" -gt 0 ]; then
	W0=$(date +%s); phase WAIT $((W0 + WAIT)) "unplug the cable, put it on the mark"
	say "Unplug the cable and put it on the mark. Starting in $WAIT seconds."
	until_t $((W0 + WAIT - 5)); say "Starting. Do not touch."
	until_t $((W0 + WAIT)); J=("${WJ[@]}")
fi
say "Keep the bench on the mark. Starting the camera."
REC=$("${J[@]}" "cd ~/drone_ws && n=\$(ls -d data/rec_* 2>/dev/null | wc -l); \
	(setsid sh -c './vio_bench.sh --record $SECS ${TS:+--timeshift $TS} --rs \"$RS\" $VIO > /tmp/record_loop.log 2>&1' </dev/null >/dev/null 2>&1 &); \
	for i in \$(seq 1 60); do sleep 0.5; m=\$(ls -d data/rec_* 2>/dev/null | wc -l); [ \$m -gt \$n ] && { ls -d data/rec_* | tail -1; exit 0; }; done; exit 1") \
	|| { say "The recording did not start"; "${J[@]}" 'tail -5 /tmp/record_loop.log'; exit 1; }
T0=$(date +%s); END=$((T0 + SECS))
echo "recording $REC, ends $(date -d @$END +%T)"
phase STILL $((T0 + STILL)) "on the mark, do not touch"
say "Recording. Hold still."
until_t $((T0 + STILL))
phase GO $((END - BACK)) "walk the loop"
say "Go. Walk the loop."
until_t $((END - BACK))
phase BACK $((END - 25)) "head back to the mark"
say "Head back to the mark."
until_t $((END - 25))
phase MARK $((END - 15)) "put it on the mark, same direction"
say "Put it on the mark now."
until_t $((END - 15))
phase HOLD $END "on the mark, do not touch"
say "Hold still."
"${WJ[@]}" 'for i in $(seq 1 60); do grep -q "RECORDING DONE" /tmp/record_loop.log && exit 0; sleep 1; done; exit 1' || echo "no RECORDING DONE yet"
phase DONE 0 "recording finished - copying"
say "Done. You can pick it up."
mkdir -p "$REPO/data_bench"
# route chosen again now: the cable is usually unplugged for the walk and plugged back for the copy
# (~36 MB/s over USB vs ~7 MB/s over the capped Wi-Fi; the wfb radio is far too slow: wait for the cable)
cable() { ssh -o ConnectTimeout=3 -o BatchMode=yes jetson true 2>/dev/null; }
if ! cable && [ "${WJ[*]}" != "${WJ[*]/10.5.0.2/}" ]; then
	say "Plug in the Jetson cable to copy."
	for i in $(seq 1 120); do cable && break; sleep 5; done
fi
if cable; then echo "copying over the USB cable"; scp -q -r "jetson:drone_ws/$REC" "$REPO/data_bench/"
else echo "copying over Wi-Fi (plug the cable in for a faster copy next time)"
	scp -q -r -o HostName="$(cat ~/.cache/bench-vio/wifi_ip)" -o HostKeyAlias=neifui-desktop.local "jetson-wifi:drone_ws/$REC" "$REPO/data_bench/"; fi
echo "copied: data_bench/$(basename "$REC")"
