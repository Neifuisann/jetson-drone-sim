#!/bin/bash
# Start the laptop end of the wfb-ng link by itself whenever the USB RTL8812EU radio is plugged in
# (and at boot if it is already in). One-time install, needs sudo:
#   sudo real/laptop/install_wfb_gs_autostart.sh            install / update
#   sudo real/laptop/install_wfb_gs_autostart.sh --remove   uninstall (back to manual wfb_gs.sh start)
# What it writes:
#   /etc/systemd/system/wfb-gs.service    runs `wfb_gs.sh run` (the supervisor) in the foreground, so
#                                         `systemctl status wfb-gs` is the real state
#   /etc/udev/rules.d/90-wfb-gs.rules     the radio's network interface appearing (driver rtl88x2eu,
#                                         8812eu or rtl88xxau: the ones wfb_gs.sh's nic() accepts) pulls
#                                         the service in. The USB id is not used: the card is known by driver.
# Why a supervisor and not a start per plug: the supervisor already re-sets monitor mode and restarts
# wfb_rx/tx after a replug (2026-11-21), so the service only has to be running. On 2026-12-03 the radio
# re-enumerated every ~3 s for 20 s and then dropped off USB: a per-plug start would have restarted the
# link 7 times. Unplugging leaves the supervisor waiting ("no RTL8812 card: waiting"), which costs nothing.
# The service reads the key of the user who ran this installer (~/.config/wfb/gs.key, made by
# real/laptop/wfb_build_jetson.sh) and uses wfb_gs.sh's defaults (channel 165, MCS 3, link id 7669) or /etc/default/wfb-gs.
# The udev rule also tells NetworkManager to leave the card alone. Without it the card fell out of monitor mode 2-5 s
# after the supervisor had set it up on 4 of 7 plug-ins on 2026-12-23 (NetworkManager is the likely cause), and the
# link started twice.
# "wfb_gs.sh stop" still hands the card to NetworkManager.
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
U=${SUDO_USER:?run with sudo from your own account}
H=$(getent passwd "$U" | cut -d: -f6)
GS=$(cd "$(dirname "$0")" && pwd)/wfb_gs.sh
REPO=$(cd "$(dirname "$0")/../.." && pwd)
UNIT=/etc/systemd/system/wfb-gs.service
RULE=/etc/udev/rules.d/90-wfb-gs.rules

if [ "$1" = --remove ]; then
  systemctl stop wfb-gs.service 2>/dev/null || true
  rm -f "$UNIT" "$RULE"
  systemctl daemon-reload; udevadm control --reload
  echo "removed: start the link by hand again (sudo $GS start)"
  exit 0
fi
[ -x "$GS" ] || { echo "no $GS"; exit 1; }
[ -f "$H/.config/wfb/gs.key" ] || { echo "no $H/.config/wfb/gs.key (real/laptop/wfb_build_jetson.sh makes it)"; exit 1; }

cat > "$UNIT" <<EOF
[Unit]
Description=wfb-ng ground end (laptop RTL8812EU): belly video + IP tunnel 10.5.0.1 <-> Jetson 10.5.0.2
Documentation=file://$REPO/docs/wfb-field.md
ConditionPathExists=$H/.config/wfb/gs.key

[Service]
Type=simple
# wfb_gs.sh finds the key and wfb-ng binaries from SUDO_USER's home
Environment=SUDO_USER=$U
# /run/wfb-gs: logs bench_gui.py and preflight.py read; kept after a stop so the last stats stay readable
RuntimeDirectory=wfb-gs
RuntimeDirectoryMode=0755
RuntimeDirectoryPreserve=yes
# same log file as "wfb_gs.sh start" (preflight.py and field_start.sh look for 'no RTL8812 card' in it)
ExecStart=/bin/sh -c 'exec "$GS" run >> /run/wfb-gs/supervisor.log 2>&1'
# card back to NetworkManager, stray wfb processes gone
ExecStopPost=-$GS stop
Restart=on-failure
RestartSec=3
EOF

cat > "$RULE" <<EOF
# wfb-ng radio on the laptop: start the ground end when its interface appears (install_wfb_gs_autostart.sh)
ACTION=="add", SUBSYSTEM=="net", DRIVERS=="rtl88x2eu|8812eu|rtl88xxau", TAG+="systemd", ENV{SYSTEMD_WANTS}+="wfb-gs.service", ENV{NM_UNMANAGED}="1"
EOF

systemctl daemon-reload
udevadm control --reload
echo "installed $UNIT and $RULE"
# a supervisor started by hand (wfb_gs.sh start) would fight the service's one for the card
if [ -f /run/wfb-gs/supervisor.pid ] && ps -p "$(cat /run/wfb-gs/supervisor.pid)" >/dev/null 2>&1 \
   && ! systemctl -q is-active wfb-gs.service; then
  echo "stopping the hand-started supervisor $(cat /run/wfb-gs/supervisor.pid)"
  kill "$(cat /run/wfb-gs/supervisor.pid)" || true; sleep 1
fi
# Already running: "start" would leave the old wfb_gs.sh in memory (2026-12-24: installed at 18:22, the supervisor was still the one of the day before)
if systemctl -q is-active wfb-gs.service; then
  systemctl restart wfb-gs.service; echo "restarted wfb-gs.service with the current script"
fi
for i in /sys/class/net/*; do
  case "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" in
  rtl88x2eu|8812eu|rtl88xxau) systemctl start wfb-gs.service; echo "radio $(basename "$i") is in: started now" ;;
  esac
done
systemctl -q is-active wfb-gs.service || echo "radio not plugged in: the link starts when it is"
