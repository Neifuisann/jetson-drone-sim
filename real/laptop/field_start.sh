#!/usr/bin/env bash
# One click to get ready for a field walk (desktop icon ~/Desktop/bench-field.desktop runs this in a
# terminal). Jetson on the micro-USB cable. Does, in order:
#   1. waits for the Jetson on the cable (up to 90 s: it may still be booting)
#   2. Jetson clock: the Nano has no working RTC or internet and boots up to a day behind
#      (19 h on 2026-11-21); recording names use it. If it is > 2 s off, sets it from the laptop
#      (Jetson sudo password). Skipped while VIO runs: a clock jump resets OpenVINS.
#   3. Jetson services wfb-link / belly-cam / bench-ctl (enabled at boot, install_wfb.sh): starts any
#      that are down (same sudo prompt as the clock, asked once)
#   4. laptop end of the link: sudo real/laptop/wfb_gs.sh start, unless its supervisor already runs
#      (the supervisor then fixes a replugged radio by itself)
#   5. waits until bench_ctl answers over the radio (10.5.0.2), then opens bench_gui.py
# Then pull the cable whenever you like: everything runs over wfb-ng. docs/wfb-field.md.
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LOG=~/.cache/bench-field; mkdir -p "$LOG"
SSH=(ssh -o ConnectTimeout=4 -o BatchMode=yes jetson)
ok() { printf '  \e[32mOK\e[0m  %s\n' "$*"; }
bad() { printf '  \e[31m!!\e[0m  %s\n' "$*"; }
fail() { bad "$*"; echo; read -r -p "Press Enter to close" _; exit 1; }
stty sane icrnl 2>/dev/null   # Enter must end the password prompts (docs/gotchas.md)
cd "$REPO" || exit 1
echo "== Bench field test: getting ready"

# 1. Jetson on the cable
for i in $(seq 45); do "${SSH[@]}" true 2>/dev/null && break; [ "$i" = 1 ] && echo "  ..  waiting for the Jetson on the USB cable"; sleep 2; done
"${SSH[@]}" true 2>/dev/null || fail "no Jetson on the USB cable (ssh jetson = 192.168.55.1). Plugged in and booted?"
ok "Jetson on the USB cable"

# 2 + 3. one sudo session on the Jetson for the clock and any stopped service
t0=$(date +%s.%N); jt=$("${SSH[@]}" date +%s.%N); t1=$(date +%s.%N)
OFF=$(awk -v a="$t0" -v b="$t1" -v j="$jt" 'BEGIN { printf "%.3f", (a + b) / 2 - j }')  # laptop - Jetson, s
VIO=$("${SSH[@]}" 'docker inspect -f "{{.State.Running}}" drone-ros-vio 2>/dev/null')
DOWN=$("${SSH[@]}" 'for u in wfb-link belly-cam bench-ctl; do systemctl is-active -q $u || printf "%s " $u; done')
FIXCLOCK=0
if awk -v o="$OFF" 'BEGIN { exit !(o > 2 || o < -2) }'; then
  if [ "$VIO" = true ]; then bad "Jetson clock is ${OFF} s off, not set: VIO is running (a clock jump resets it)"
  else FIXCLOCK=1; fi
else
  ok "Jetson clock within ${OFF} s of the laptop"
fi
if [ "$FIXCLOCK" = 1 ] || [ -n "$DOWN" ]; then
  [ "$FIXCLOCK" = 1 ] && echo "  ..  Jetson clock is ${OFF} s off the laptop: setting it"
  [ -n "$DOWN" ] && echo "  ..  starting on the Jetson: $DOWN"
  echo "  ..  Jetson sudo password:"
  # the offset is applied to the Jetson's own clock after the password, so typing time does not count
  ssh -t jetson "sudo -v || exit 1
    if [ $FIXCLOCK = 1 ]; then sudo date -u -s @\$(awk -v t=\$(date +%s.%N) -v o=$OFF 'BEGIN { printf \"%.3f\", t + o }') >/dev/null && echo 'clock set'; fi
    [ -n '$DOWN' ] && sudo systemctl start $DOWN; true" || fail "Jetson sudo step failed"
  DOWN=$("${SSH[@]}" 'for u in wfb-link belly-cam bench-ctl; do systemctl is-active -q $u || printf "%s " $u; done')
fi
[ -z "$DOWN" ] && ok "Jetson: wfb-link, belly-cam, bench-ctl running" || fail "Jetson services still down: $DOWN (ssh jetson journalctl -u wfb-link -n 20)"

# 4. laptop end of the link: its supervisor restarts the radio side by itself (USB radio replugged...).
# Not "is wfb_tun running": after a replug wfb_tun survived while wfb_rx/tx were dead (2026-11-21).
SUP=$(cat /run/wfb-gs/supervisor.pid 2>/dev/null)
if [ -n "$SUP" ] && ps -p "$SUP" >/dev/null 2>&1; then
  ok "laptop wfb link supervisor running (pid $SUP)"
else
  echo "  ..  laptop radio: sudo password for this laptop:"
  sudo "$REPO/real/laptop/wfb_gs.sh" start || fail "wfb_gs.sh start failed (USB RTL8812 plugged in?)"
fi

# The laptop's RTL8812 can drop off USB by itself (17:26 on 2026-11-21, gone from lsusb): then the
# radio wait below only times out, silently, for ~60 s. Say so first.
if [ "$(tail -1 /run/wfb-gs/supervisor.log 2>/dev/null | grep -c 'no RTL8812 card')" = 1 ]; then
  bad "laptop RTL8812 radio is not on USB (supervisor: 'no RTL8812 card'): replug it; the link comes back by itself"
fi

# 5. control over the radio, then the window
echo "  ..  waiting for the Jetson over the radio (up to ~60 s, then the window opens on the cable)"
for i in $(seq 20); do curl -s -m 2 -o /dev/null http://10.5.0.2:8093/status && break; sleep 1; done
if curl -s -m 3 -o /dev/null http://10.5.0.2:8093/status; then
  ok "Jetson answers over the radio (10.5.0.2)"
else
  bad "no answer over the radio yet: the window will use the cable until the link is up"
fi
sleep 2
real/laptop/wfb_gs.sh status | tail -2 | sed 's/^/      /'
if pgrep -f "[b]ench_gui.py" >/dev/null; then
  ok "bench_gui.py already open"
else
  # its own systemd scope: GNOME kills everything left in the terminal's scope when this window
  # closes, and the GUI went with it (2026-11-21)
  (setsid systemd-run --user --scope --quiet --unit="bench-gui-$(date +%s)" \
    python3 "$REPO/real/laptop/bench_gui.py" > "$LOG/gui.log" 2>&1 < /dev/null &)
  ok "opening bench_gui.py (log $LOG/gui.log)"
fi
echo
echo "Ready: press 1 Apply in the window. The cable can come out any time."
sleep 8
