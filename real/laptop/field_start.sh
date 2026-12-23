#!/usr/bin/env bash
# One click to get ready for a field walk (desktop icon ~/Desktop/bench-field.desktop runs this in a
# terminal). Jetson on the micro-USB cable or not: on the drone in the field there is no cable. Does, in order:
#   1. laptop end of the link: sudo real/laptop/wfb_gs.sh start, unless its supervisor already runs
#      (the supervisor then fixes a replugged radio by itself). First, so the radio can carry step 2.
#      Skipped when the radio is not plugged in (no sudo prompt for nothing); with the auto-start
#      (install_wfb_gs_autostart.sh) plugging it in later starts the link anyway.
#   2. waits for the Jetson on the cable, over the radio or over Wi-Fi (the Jetson's wlan0 as a client of
#      the laptop's network, the fallback without the wfb radio; jetson_link.py), up to 90 s: it may
#      still be booting. Cable first, then radio, then Wi-Fi.
#   3. Jetson clock: the Nano has no working RTC or internet and boots up to a day behind
#      (19 h on 2026-11-21, 16.6 h on 2026-12-03); recording and log names use it. If it is > 2 s off,
#      sets it from the laptop: without a password once real/jetson/install_clock.sh has run there (2026-12-23), else it asks
#      for the Jetson sudo password. A clock jump resets OpenVINS, so while VIO runs (it starts
#      at boot, vio-autostart.service) it is stopped and started again with the same settings around the
#      clock change, only when the FC reports disarmed (both vio_px4.age < 3 s and fc.status.age < 3 s);
#      otherwise the clock is left alone with a warning.
#      Over the radio the offset error is half the ssh round trip (~tens of ms), well under the 2 s limit.
#   4. Jetson services wfb-link / belly-cam / bench-ctl (enabled at boot, install_wfb.sh): starts any
#      that are down (same sudo prompt as the clock, asked once). With wfb-link down only the cable works.
#   5. waits until bench_ctl answers over the radio (10.5.0.2), then opens bench_gui.py
# The cable can come out any time: everything runs over wfb-ng. docs/wfb-field.md.
#   --flight   open real/laptop/flight_console.py (pre-flight checks, VIO in flight mode, logging; desktop
#              icon "Drone Flight Console") instead of bench_gui.py
#   --no-gui   steps 1-4 only (the console's "Jetson clock" fix uses this)
#   --clock    steps 2-3 only and never asks for anything: the console runs it by itself when it sees the Jetson's clock off.
#              Exit 0 = clock right, 3 = install_clock.sh has not run on the Jetson, 1 = not set (armed, recording, no link)
APP=bench_gui.py
if [ $# -gt 1 ]; then
  echo "usage: $0 [--flight|--no-gui|--clock]" >&2
  exit 1
fi
CLOCK=0
case "${1:-}" in
  "") ;;
  --flight) APP=flight_console.py ;;
  --no-gui) APP= ;;
  --clock) APP=; CLOCK=1 ;;
  -h|--help) echo "usage: $0 [--flight|--no-gui|--clock]"; exit 0 ;;
  *) echo "usage: $0 [--flight|--no-gui|--clock] (unknown option: $1)" >&2; exit 1 ;;
esac

REPO=$(cd "$(dirname "$0")/../.." && pwd)
LOG=~/.cache/bench-field; mkdir -p "$LOG"
AP_IF=${AP_IF:-wlp1s0}
ok() { printf '  \e[32mOK\e[0m  %s\n' "$*"; }
bad() { printf '  \e[31m!!\e[0m  %s\n' "$*"; }
fail() { bad "$*"; echo; if [ "$CLOCK" = 0 ] && [ -t 0 ]; then read -r -p "Press Enter to close" _ || true; fi; exit 1; }
stty sane icrnl 2>/dev/null || true   # Enter must end the password prompts (docs/gotchas.md)
cd "$REPO" || exit 1
echo "== Bench field test: getting ready"

# 1. laptop end of the link: its supervisor restarts the radio side by itself (USB radio replugged...).
# Not "is wfb_tun running": after a replug wfb_tun survived while wfb_rx/tx were dead (2026-11-21).
if [ "$CLOCK" = 0 ]; then
SUP=$(cat /run/wfb-gs/supervisor.pid 2>/dev/null || true)
case "$SUP" in ''|*[!0-9]*) SUP="" ;; esac
fi
RADIO_CARD=$(
  for i in /sys/class/net/*; do
    [ -e "$i/device/driver" ] || continue
    case "$(basename "$(readlink "$i/device/driver" 2>/dev/null || true)")" in
      rtl88x2eu|8812eu|rtl88xxau) basename "$i"; break ;;
    esac
  done
)
if [ "$CLOCK" = 1 ]; then
  :
elif [ -n "$SUP" ] && ps -p "$SUP" >/dev/null 2>&1; then
  ok "laptop wfb link supervisor running (pid $SUP)"
elif [ -z "$RADIO_CARD" ]; then
  # Join the Jetson's own 5 GHz AP DroneJetson5G only (never auto-start legacy laptop hotspot DroneLink5G)
  if ip -4 -o addr 2>/dev/null | grep -Eq "(${AP_IF}|wl[^ ]*).* 10\.43\.0\."; then   # wlp1s0 or the 2nd client wlp1s0d
    ok "no wfb radio plugged in: on the Jetson's 5 GHz AP DroneJetson5G (Jetson 10.43.0.1)"
  elif msg=$("$REPO/real/laptop/wifi_ap.sh" auto 2>&1); then
    ok "no wfb radio plugged in: $(echo "$msg" | tail -n 1)"
  else
    bad "Jetson 5 GHz AP DroneJetson5G not in view: falling back to cable or client Wi-Fi"
  fi
else
  echo "  ..  laptop radio: sudo password for this laptop:"
  sudo "$REPO/real/laptop/wfb_gs.sh" start || fail "wfb_gs.sh start failed (USB RTL8812 plugged in?)"
fi

# The laptop's RTL8812 can drop off USB by itself (17:26 on 2026-11-21, gone from lsusb): then the
# radio wait below only times out, silently, for ~60 s. Say so first.
if tail -n 1 /run/wfb-gs/supervisor.log 2>/dev/null | grep -q 'no RTL8812 card'; then
  # 0bda:a81a (RTL8812EU) on USB without a driver: it dropped off USB as the radio started and its chip no longer
  # initialised, also after a driver reload (2026-12-23)
  if grep -qix a81a /sys/bus/usb/devices/*/idProduct 2>/dev/null; then
    bad "laptop RTL8812 radio is on USB but its driver could not start it: unplug it for 10 s, then use another USB port of the laptop (no hub)"
  else
    bad "laptop RTL8812 radio is not on USB (supervisor: 'no RTL8812 card'): replug it; the link comes back by itself"
  fi
fi

# 2. the Jetson on the cable (ssh alias "jetson" = 192.168.55.1), over the radio or over Wi-Fi
JA=
for i in $(seq 45); do
  JA=$(python3 "$REPO/real/laptop/jetson_link.py" --ssh) && [ -n "$JA" ] && break
  [ "$i" = 1 ] && echo "  ..  waiting for the Jetson on the cable, radio or Wi-Fi (up to 90 s)"
  sleep 1
done
[ -n "$JA" ] || fail "no Jetson on the cable, radio or Wi-Fi ($(python3 "$REPO/real/laptop/jetson_link.py" | tr '\n' ' ')). Booted? Unknown Wi-Fi address: plug the cable once"
read -r -a JARGS <<< "$JA"
case "$JA" in jetson) LINK=cable ;; *@10.5.0.2) LINK=radio ;; *) LINK=wifi ;; esac
ok "Jetson over the $LINK ($JA)"
SSH=(ssh -o ConnectTimeout=6 -o BatchMode=yes "${JARGS[@]}")
# on Wi-Fi (or whenever no wfb radio is plugged into this laptop) the Jetson's wfb card is the Wi-Fi client:
# starting wfb-link over the USB cable would put wlan0 into monitor mode and kill the 5 GHz Wi-Fi link!
UNITS="wfb-link belly-cam bench-ctl"
if [ "$LINK" = wifi ] || [ -z "$RADIO_CARD" ]; then
  UNITS="belly-cam bench-ctl"
fi

# 3 + 4. one sudo session on the Jetson for the clock and any stopped service
t0=$(date +%s.%N)
jt=$("${SSH[@]}" date +%s.%N) || fail "SSH to Jetson failed while reading clock ($JA)"
t1=$(date +%s.%N)
case "$jt" in
  ''|*[!0-9.]*) fail "non-numeric Jetson clock reply over SSH: '$jt'" ;;
esac
if ! printf '%s\n' "$jt" | grep -Eq '^[0-9]+(\.[0-9]+)?$'; then
  fail "malformed Jetson clock reply over SSH: '$jt'"
fi
OFF=$(awk -v a="$t0" -v b="$t1" -v j="$jt" 'BEGIN { printf "%.3f", (a + b) / 2 - j }')  # laptop - Jetson, s
VIO=$("${SSH[@]}" 'docker inspect -f "{{.State.Running}}" drone-ros-vio 2>/dev/null' || true)
DOWN=$("${SSH[@]}" "for u in $UNITS; do systemctl is-active -q \$u || printf '%s ' \$u; done") || fail "lost SSH to Jetson while checking services ($JA)"
DOWN=$(printf '%s' "$DOWN" | xargs)
[ "$CLOCK" = 1 ] && DOWN=
# the program install_clock.sh put on the Jetson, allowed without a password
HELPER=/usr/local/sbin/drone-set-clock
NOPW=0
"${SSH[@]}" "sudo -n -l $HELPER" >/dev/null 2>&1 && NOPW=1
FIXCLOCK=0
REVIO=0
if awk -v o="$OFF" 'BEGIN { exit !(o > 2 || o < -2) }'; then
  if [ "$VIO" = true ]; then
    # VIO starts at boot by itself (vio-autostart.service, harden_boot.sh), so it usually runs before the
    # clock is set. Stop it, set the clock, start it again with the same settings, but only when the FC
    # reports disarmed (BOTH outer vio_px4.age < 3 s AND fc.status.age < 3 s): a clock jump resets
    # OpenVINS, a restart re-initialises it.
    ARM=$("${SSH[@]}" "python3 -c \"import json,urllib.request as u
try:
    with u.urlopen('http://127.0.0.1:8093/flight',timeout=5) as r:
        f=json.loads(r.read().decode())
    v=f.get('vio_px4') if isinstance(f,dict) else None
    v_age=v.get('age',99) if isinstance(v,dict) else 99
    fc=v.get('fc') if isinstance(v,dict) else None
    s=fc.get('status') if isinstance(fc,dict) else None
    s_age=s.get('age',99) if isinstance(s,dict) else 99
    print(s.get('arming_state') if isinstance(s,dict) and isinstance(v_age,(int,float)) and isinstance(s_age,(int,float)) and 0<=v_age<3 and 0<=s_age<3 else 'unknown')
except Exception: print('unknown')\"" 2>/dev/null)
    if [ "$ARM" = 1 ]; then FIXCLOCK=1; REVIO=1
    else bad "Jetson clock is ${OFF} s off, not set: VIO is running and the FC is not reported disarmed (arming_state ${ARM:-?}). Power the FC and run this again, or Stop VIO first"; fi
  else FIXCLOCK=1; fi
  # stopping VIO ends a recording; the console waits for its end, this is the second check
  if [ "$FIXCLOCK" = 1 ] && "${SSH[@]}" "python3 -c \"import json,sys,urllib.request as u
with u.urlopen('http://127.0.0.1:8093/status',timeout=5) as r: d=json.loads(r.read().decode())
sys.exit(0 if (d.get('rec') or {}).get('active') else 1)\"" >/dev/null 2>&1; then
    bad "a recording is running on the Jetson: clock (${OFF} s off) left alone"; FIXCLOCK=0; REVIO=0
  fi
  if [ "$CLOCK" = 1 ] && [ "$NOPW" = 0 ]; then
    bad "Jetson clock is ${OFF} s off. One time only: ssh -t $JA 'sudo bash ~/drone_ws/scripts/install_clock.sh'"; exit 3
  fi
  [ "$CLOCK" = 1 ] && [ "$FIXCLOCK" = 0 ] && exit 1
else
  ok "Jetson clock within ${OFF} s of the laptop"
fi
if [ "$FIXCLOCK" = 1 ] || [ -n "$DOWN" ]; then
  [ "$FIXCLOCK" = 1 ] && echo "  ..  Jetson clock is ${OFF} s off the laptop: setting it"
  [ -n "$DOWN" ] && echo "  ..  starting on the Jetson: $DOWN"
  if [ "$REVIO" = 1 ]; then
    echo "  ..  FC disarmed: stopping VIO for the clock change, it starts again right after"
    if ! "${SSH[@]}" "python3 -c \"import urllib.request as u
with u.urlopen(u.Request('http://127.0.0.1:8093/vio_stop', b'{}'), timeout=40) as r:
    r.read()\"" >/dev/null 2>&1; then
      bad "could not stop VIO: skipping clock change so running VIO is not reset"
      FIXCLOCK=0
      REVIO=0
    fi
  fi
  if [ "$FIXCLOCK" = 1 ] || [ -n "$DOWN" ]; then
    if [ "$FIXCLOCK" = 1 ] && [ "$NOPW" = 1 ]; then
      if "${SSH[@]}" "sudo -n $HELPER $OFF"; then FIXCLOCK=0; else bad "drone-set-clock failed on the Jetson"; fi
    fi
  fi
  if [ "$CLOCK" = 0 ] && { [ "$FIXCLOCK" = 1 ] || [ -n "$DOWN" ]; }; then
    echo "  ..  Jetson sudo password:"
    # the offset is applied to the Jetson's own clock after the password, so typing time does not count
    ssh -t "${JARGS[@]}" "set -e; sudo -v
      if [ \"$FIXCLOCK\" = 1 ]; then
        target=\$(awk -v t=\$(date +%s.%N) -v o=\"$OFF\" 'BEGIN { v = t + o; if (v < 1700000000) exit 1; printf \"%.3f\", v }')
        sudo date -u -s \"@\$target\" >/dev/null && echo 'clock set'
      fi
      if [ -n \"$DOWN\" ]; then sudo systemctl start $DOWN; fi" || fail "Jetson sudo step failed"
  fi
  if [ "$REVIO" = 1 ]; then
    # same settings as before (bench_ctl.py's data/.vio_args.json); /apply also clears the stop flag
    if "${SSH[@]}" "python3 -c \"import json,os,sys,urllib.request as u
with open(os.path.expanduser('~/drone_ws/data/.vio_args.json'),'rb') as f:
    d=f.read()
with u.urlopen(u.Request('http://127.0.0.1:8093/apply', d, {'Content-Type': 'application/json'}), timeout=60) as r:
    body=r.read().decode()
print(body)
if not json.loads(body).get('ok'):
    sys.exit(1)\""; then
      ok "VIO started again with the same settings: keep the drone still"
    else bad "VIO did not start again: Start VIO in the window"; fi
  fi
  DOWN=$("${SSH[@]}" "for u in $UNITS; do systemctl is-active -q \$u || printf '%s ' \$u; done") || fail "lost SSH to Jetson after sudo step ($JA)"
  DOWN=$(printf '%s' "$DOWN" | xargs)
fi
[ "$CLOCK" = 1 ] && exit "$FIXCLOCK"
if [ -z "$DOWN" ]; then
  ok "Jetson: $UNITS running"
else
  fail "Jetson services still down: $DOWN (ssh $JA journalctl -u wfb-link -n 20)"
fi

# 5. control over the radio, then the window (no radio here: the window uses the cable or Wi-Fi)
if [ -n "$RADIO_CARD" ]; then
  echo "  ..  waiting for the Jetson over the radio (up to ~60 s, then the window opens on the cable)"
  for i in $(seq 20); do curl -s -m 2 -o /dev/null http://10.5.0.2:8093/status && break; sleep 1; done
  if curl -s -m 3 -o /dev/null http://10.5.0.2:8093/status; then
    ok "Jetson answers over the radio (10.5.0.2)"
  else
    bad "no answer over the radio yet: the window will use the cable until the link is up"
  fi
  sleep 2
  "$REPO/real/laptop/wfb_gs.sh" status | tail -n 2 | sed 's/^/      /'
else
  python3 "$REPO/real/laptop/jetson_link.py" | sed 's/^/      /'
fi
if [ -z "$APP" ]; then
  echo; echo "Link ready."; sleep 4; exit 0
fi
if pgrep -f "python3 .*[${APP:0:1}]${APP:1}" >/dev/null; then
  ok "$APP already open"
else
  # its own systemd scope: GNOME kills everything left in the terminal's scope when this window
  # closes, and the GUI went with it (2026-11-21)
  (setsid systemd-run --user --scope --quiet --unit="bench-gui-$(date +%s)" \
    python3 "$REPO/real/laptop/$APP" > "$LOG/gui.log" 2>&1 < /dev/null &)
  ok "opening $APP (log $LOG/gui.log)"
fi
echo
if [ "$APP" = bench_gui.py ]; then echo "Ready: press 1 Apply in the window. The cable can come out any time."
else echo "Ready: Run checks in the console, then Start VIO. The cable can come out any time."; fi
sleep 8
