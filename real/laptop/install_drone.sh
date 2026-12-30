#!/bin/bash
# Put the current code and the hall map on the Jetson in one step, with a backup first:
#   real/laptop/install_drone.sh             best link (cable, radio or Wi-Fi: jetson_link.py)
#   real/laptop/install_drone.sh --dry-run   only show what differs, change nothing
# Drone on the ground, disarmed. It stops if the FC is armed, or if VIO runs and does not know whether it is.
# Steps: 1 armed? 2 backup of scripts/ and the hall map to ~/drone_ws/backup_<time> (the Jetson's clock), 3 sync.sh, 4 the hall map
# with the take-off spot in it, 5 restart bench-ctl and belly-cam (they keep the old code in memory otherwise; killed, systemd starts
# them again, no sudo), 6 VIO with the settings it had before (data/.vio_args.json). Then run the pre-flight checks.
# Back to the old state: the script prints the command.
set -euo pipefail
cd "$(dirname "$0")/../.."
DRY=0
case "${1:-}" in "") ;; --dry-run) DRY=1 ;; *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;; esac
MAP=hall_merged_20261220.npz
SRC=data_bench/map_home_spot_20261225/$MAP
[ -f "$SRC" ] || { echo "FAIL  $SRC is missing" >&2; exit 1; }
real/jetson/sync.sh --check

read -r -a A <<< "$(python3 real/laptop/jetson_link.py --ssh)"
[ "${#A[@]}" -gt 0 ] || { echo "FAIL  no link to the Jetson" >&2; exit 1; }
HOST=${A[-1]}; OPTS=("${A[@]:0:${#A[@]}-1}")
J() { ssh -o ConnectTimeout=6 "${OPTS[@]}" "$HOST" "$@"; }

echo "== 1 is it armed?"
J 'python3 -' <<'PY'
import json, sys, time
try:
    with open("/dev/shm/drone_vio/.vio_px4.json") as f:
        v = json.load(f)
    fresh = time.time() - float(v.get("t", 0)) < 5.0
except Exception:
    v, fresh = {}, False
s = (v.get("fc") or {}).get("status") or {}
if not fresh:
    print("  ok  VIO is not running")
elif float(s.get("age", 99)) < 3.0 and s.get("arming_state") == 1:
    print("  ok  disarmed")
else:
    print("  FAIL  VIO runs and the FC is armed or silent: disarm, or stop VIO first")
    sys.exit(1)
PY

want=$(md5sum < "$SRC" | cut -d' ' -f1)
have=$(J "md5sum < ~/drone_ws/data/$MAP 2>/dev/null | cut -d' ' -f1" || true)
[ "$want" = "$have" ] && echo "  hall map: already the new copy" || echo "  hall map: will be replaced"
if [ "$DRY" = 1 ]; then
	python3 - <<'PY'
import sys
sys.path.insert(0, "real/laptop")
import preflight as p
d = p.sync_diff()
print("  no answer over ssh" if d is None else "  %d files differ: %s" % (len(d), ", ".join(d)))
PY
	exit 0
fi

echo "== 2 backup"
B=$(J "set -e; cd ~/drone_ws; b=backup_\$(date +%Y%m%d_%H%M%S); mkdir \$b; cp -a scripts \$b/; if [ -f data/$MAP ]; then cp -a data/$MAP \$b/; fi; echo \$b")
[ -n "$B" ] || { echo "FAIL  no backup made, nothing changed" >&2; exit 1; }
echo "  ~/drone_ws/$B"

echo "== 3 code"
JETSON_HOST="$HOST" JETSON_SSH_OPTS="${OPTS[*]}" real/jetson/sync.sh

echo "== 4 hall map"
# written next to it and moved, so a cut link never leaves half a map; new date: Auto-Map tries the newest 5
J "set -e; cd ~/drone_ws/data; cat > .$MAP.part; [ \"\$(md5sum < .$MAP.part | cut -d' ' -f1)\" = $want ]; mv .$MAP.part $MAP" < "$SRC"
echo "  ok"

echo "== 5 restart bench-ctl and belly-cam"
J 'for p in $(pgrep -f "^/usr/bin/python3 -u .*[b]ench_ctl.py"); do kill "$p"; done
   m=$(systemctl show -p MainPID belly-cam 2>/dev/null | cut -d= -f2); if [ "${m:-0}" -gt 1 ]; then kill "$m"; fi'
# python3, not curl: the Jetson has no curl (2026-12-26)
J 'python3 - 30' <<'PY' || { echo "FAIL  bench-ctl does not answer after 30 s (journalctl -u bench-ctl -n 20)" >&2; exit 1; }
import sys, time, urllib.request
end = time.time() + float(sys.argv[1])
while time.time() < end:
    try:
        urllib.request.urlopen("http://127.0.0.1:8093/status", timeout=2).read()
        sys.exit(0)
    except Exception:
        time.sleep(1)
sys.exit(1)
PY
echo "  ok"

echo "== 6 VIO, same settings as before"
if J 'python3 -' <<'PY'
import json, os, sys, urllib.request
try:
    with open(os.path.expanduser("~/drone_ws/data/.vio_args.json"), "rb") as f:
        body = f.read()
    r = urllib.request.Request("http://127.0.0.1:8093/apply", body, {"Content-Type": "application/json"})
    a = json.loads(urllib.request.urlopen(r, timeout=60).read().decode())
except Exception as e:
    a = {"error": str(e)}
if a.get("ok") is not True:
    print("  %s" % a)
    sys.exit(1)
PY
then echo "  ok, keep the drone still for 30 s, then run the pre-flight checks"
else echo "  VIO not started: press Start VIO in the console"; fi
echo "Undo: ssh ${A[*]} 'cd ~/drone_ws && cp -a $B/scripts/. scripts/ && if [ -f $B/$MAP ]; then cp -a $B/$MAP data/; fi'"
