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
#      sets it from the laptop (Jetson sudo password). A clock jump resets OpenVINS, so while VIO runs (it starts
#      at boot, vio-autostart.service) it is stopped and started again with the same settings around the
#      clock change, only when the FC reports disarmed; otherwise the clock is left alone with a warning.
#      Over the radio the offset error is half the ssh round trip (~tens of ms), well under the 2 s limit.
#   4. Jetson services wfb-link / belly-cam / bench-ctl (enabled at boot, install_wfb.sh): starts any
#      that are down (same sudo prompt as the clock, asked once). With wfb-link down only the cable works.
#   5. waits until bench_ctl answers over the radio (10.5.0.2), then opens bench_gui.py
# The cable can come out any time: everything runs over wfb-ng. docs/wfb-field.md.
#   --flight   open real/laptop/flight_console.py (pre-flight checks, VIO in flight mode, logging; desktop
#              icon "Drone Flight Console") instead of bench_gui.py
#   --no-gui   steps 1-4 only (the console's "Jetson clock" fix uses this)
APP=bench_gui.py
case "$1" in --flight) APP=flight_console.py ;; --no-gui) APP= ;; esac
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LOG=~/.cache/bench-field; mkdir -p "$LOG"
ok() { printf '  \e[32mOK\e[0m  %s\n' "$*"; }
bad() { printf '  \e[31m!!\e[0m  %s\n' "$*"; }
fail() { bad "$*"; echo; read -r -p "Press Enter to close" _; exit 1; }
stty sane icrnl 2>/dev/null   # Enter must end the password prompts (docs/gotchas.md)
cd "$REPO" || exit 1
echo "== Bench field test: getting ready"

# 1. laptop end of the link: its supervisor restarts the radio side by itself (USB radio replugged...).
# Not "is wfb_tun running": after a replug wfb_tun survived while wfb_rx/tx were dead (2026-11-21).
SUP=$(cat /run/wfb-gs/supervisor.pid 2>/dev/null)
RADIO_CARD=$(for i in /sys/class/net/*; do case "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" in rtl88x2eu|8812eu|rtl88xxau) basename "$i" ;; esac; done)
if [ -n "$SUP" ] && ps -p "$SUP" >/dev/null 2>&1; then
  ok "laptop wfb link supervisor running (pid $SUP)"
elif [ -z "$RADIO_CARD" ]; then
  # Jetson's own AP DroneJetson5G first (wifi_mode.sh ap, since 2026-12-09), the laptop AP DroneLink5G if not in view
  if ip -4 -o addr 2>/dev/null | grep -q "wlp1s0.* 10\.43\.0\."; then   # wlp1s0 or the 2nd client wlp1s0d
    ok "no wfb radio plugged in: on the Jetson's 5 GHz AP DroneJetson5G (Jetson 10.43.0.1)"
  elif iw dev wlp1s0 info 2>/dev/null | grep -q "type AP" && ip -4 -o addr show wlp1s0 2>/dev/null | grep -qw "10.42.0.1"; then
    ok "no wfb radio plugged in: 5 GHz Laptop AP DroneLink5G running (10.42.0.1/24)"
  elif msg=$("$REPO/real/laptop/wifi_ap.sh" auto 2>&1) || msg=$(sudo "$REPO/real/laptop/wifi_ap.sh" start 2>&1); then
    ok "no wfb radio plugged in: $(echo "$msg" | tail -1)"
  else
    bad "no 5 GHz link (Jetson AP not in view, laptop AP failed): falling back to cable or client Wi-Fi"
  fi
else
  echo "  ..  laptop radio: sudo password for this laptop:"
  sudo "$REPO/real/laptop/wfb_gs.sh" start || fail "wfb_gs.sh start failed (USB RTL8812 plugged in?)"
fi

# The laptop's RTL8812 can drop off USB by itself (17:26 on 2026-11-21, gone from lsusb): then the
# radio wait below only times out, silently, for ~60 s. Say so first.
if [ "$(tail -1 /run/wfb-gs/supervisor.log 2>/dev/null | grep -c 'no RTL8812 card')" = 1 ]; then
  bad "laptop RTL8812 radio is not on USB (supervisor: 'no RTL8812 card'): replug it; the link comes back by itself"
fi

# 2. the Jetson on the cable (ssh alias "jetson" = 192.168.55.1), over the radio or over Wi-Fi
JA=
for i in $(seq 45); do
  JA=$(python3 "$REPO/real/laptop/jetson_link.py" --ssh) && break
  [ "$i" = 1 ] && echo "  ..  waiting for the Jetson on the cable, radio or Wi-Fi (up to 90 s)"
  sleep 1
done
[ -n "$JA" ] || fail "no Jetson on the cable, radio or Wi-Fi ($(python3 "$REPO/real/laptop/jetson_link.py" | tr '\n' ' ')). Booted? Unknown Wi-Fi address: plug the cable once"
read -r -a JARGS <<< "$JA"
case "$JA" in jetson) LINK=cable ;; *10.5.0.2) LINK=radio ;; *) LINK=wifi ;; esac
ok "Jetson over the $LINK ($JA)"
SSH=(ssh -o ConnectTimeout=6 -o BatchMode=yes "${JARGS[@]}")
# on Wi-Fi (or whenever no wfb radio is plugged into this laptop) the Jetson's wfb card is the Wi-Fi client:
# starting wfb-link over the USB cable would put wlan0 into monitor mode and kill the 5 GHz Wi-Fi link!
UNITS="wfb-link belly-cam bench-ctl"
if [ "$LINK" = wifi ] || [ -z "$RADIO_CARD" ]; then
  UNITS="belly-cam bench-ctl"
fi

# 3 + 4. one sudo session on the Jetson for the clock and any stopped service
t0=$(date +%s.%N); jt=$("${SSH[@]}" date +%s.%N); t1=$(date +%s.%N)
OFF=$(awk -v a="$t0" -v b="$t1" -v j="$jt" 'BEGIN { printf "%.3f", (a + b) / 2 - j }')  # laptop - Jetson, s
VIO=$("${SSH[@]}" 'docker inspect -f "{{.State.Running}}" drone-ros-vio 2>/dev/null')
DOWN=$("${SSH[@]}" "for u in $UNITS; do systemctl is-active -q \$u || printf '%s ' \$u; done")
FIXCLOCK=0
REVIO=0
if awk -v o="$OFF" 'BEGIN { exit !(o > 2 || o < -2) }'; then
  if [ "$VIO" = true ]; then
    # VIO starts at boot by itself (vio-autostart.service, harden_boot.sh), so it usually runs before the
    # clock is set. Stop it, set the clock, start it again with the same settings, but only when the FC
    # reports disarmed (vehicle_status < 3 s old): a clock jump resets OpenVINS, a restart re-initialises it.
    ARM=$("${SSH[@]}" "python3 -c \"import json,urllib.request as u
try:
    f=json.loads(u.urlopen('http://127.0.0.1:8093/flight',timeout=5).read().decode())
    s=((f.get('vio_px4') or {}).get('fc') or {}).get('status') or {}
    print(s.get('arming_state') if s and s.get('age',99)<3 else 'unknown')
except Exception: print('unknown')\"" 2>/dev/null)
    if [ "$ARM" = 1 ]; then FIXCLOCK=1; REVIO=1
    else bad "Jetson clock is ${OFF} s off, not set: VIO is running and the FC is not reported disarmed (arming_state ${ARM:-?}). Power the FC and run this again, or Stop VIO first"; fi
  else FIXCLOCK=1; fi
else
  ok "Jetson clock within ${OFF} s of the laptop"
fi
if [ "$FIXCLOCK" = 1 ] || [ -n "$DOWN" ]; then
  [ "$FIXCLOCK" = 1 ] && echo "  ..  Jetson clock is ${OFF} s off the laptop: setting it"
  [ -n "$DOWN" ] && echo "  ..  starting on the Jetson: $DOWN"
  if [ "$REVIO" = 1 ]; then
    echo "  ..  FC disarmed: stopping VIO for the clock change, it starts again right after"
    "${SSH[@]}" "python3 -c \"import urllib.request as u; u.urlopen(u.Request('http://127.0.0.1:8093/vio_stop', b'{}'), timeout=40).read()\"" >/dev/null 2>&1 || bad "could not stop VIO"
  fi
  echo "  ..  Jetson sudo password:"
  # the offset is applied to the Jetson's own clock after the password, so typing time does not count
  ssh -t "${JARGS[@]}" "sudo -v || exit 1
    if [ $FIXCLOCK = 1 ]; then sudo date -u -s @\$(awk -v t=\$(date +%s.%N) -v o=$OFF 'BEGIN { printf \"%.3f\", t + o }') >/dev/null && echo 'clock set'; fi
    [ -n '$DOWN' ] && sudo systemctl start $DOWN; true" || fail "Jetson sudo step failed"
  if [ "$REVIO" = 1 ]; then
    # same settings as before (bench_ctl.py's data/.vio_args.json); /apply also clears the stop flag
    if "${SSH[@]}" "python3 -c \"import os,urllib.request as u
d=open(os.path.expanduser('~/drone_ws/data/.vio_args.json'),'rb').read()
print(u.urlopen(u.Request('http://127.0.0.1:8093/apply', d, {'Content-Type': 'application/json'}), timeout=60).read().decode())\""; then
      ok "VIO started again with the same settings: keep the drone still"
    else bad "VIO did not start again: Start VIO in the window"; fi
  fi
  DOWN=$("${SSH[@]}" "for u in $UNITS; do systemctl is-active -q \$u || printf '%s ' \$u; done")
fi
[ -z "$DOWN" ] && ok "Jetson: $UNITS running" || fail "Jetson services still down: $DOWN (ssh $JA journalctl -u wfb-link -n 20)"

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
  real/laptop/wfb_gs.sh status | tail -2 | sed 's/^/      /'
else
  python3 real/laptop/jetson_link.py | sed 's/^/      /'
fi
if [ -z "$APP" ]; then
  echo; echo "Link ready."; sleep 4; exit 0
fi
if pgrep -f "[${APP:0:1}]${APP:1}" >/dev/null; then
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
