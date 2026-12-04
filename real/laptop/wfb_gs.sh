#!/bin/bash
# wfb-ng link, laptop (ground) side, on the USB RTL8812EU (wlxfc23cd178638, driver 8812eu):
#   radio port 0x00  drone -> laptop  belly-camera video -> UDP 127.0.0.1:5600 (bench_gui.py)
#   radio port 0x20  drone -> laptop  IP tunnel down  } wfb_tun: laptop 10.5.0.1 <-> Jetson 10.5.0.2
#   radio port 0xa0  laptop -> drone  IP tunnel up    }
# Jetson side: real/jetson/wfb_drone.sh (wfb-link.service). Usage:
#   sudo real/laptop/wfb_gs.sh start [--channel 165]   start the supervisor (detached) and the link
#   sudo real/laptop/wfb_gs.sh stop                    stop it all, card back to NetworkManager
#   real/laptop/wfb_gs.sh status                       link stats (no sudo)
# Auto-start (2026-12-03): sudo real/laptop/install_wfb_gs_autostart.sh once, then plugging the radio in
# starts wfb-gs.service (this script's "run"); start/stop above then go through that service.
# Defaults must match the Jetson's /etc/default/wfb-link: channel 165 (5825 MHz, 20 MHz, non-DFS;
# the only clear one at the lab on 2026-11-21), MCS 1, link id 7669. Uses ~/.config/wfb/gs.key.
# Logs (one stats line per second): /run/wfb-gs/*.log, read by bench_gui.py.
#
# Supervisor ("run", started by "start"): every 2 s it checks that the card is there, in monitor
# mode on the channel, and that the 4 processes live; it fixes whatever is not. Replugging the USB
# radio on 2026-11-21 killed wfb_rx/wfb_tx ("socket error") and put the card back in managed mode;
# without this the link stayed dead until a manual restart.
set -e
CMD=${1:-status}; shift || true
CH=165; MCS=1; LINK=7669
while [ $# -gt 0 ]; do
  case "$1" in
  --channel) CH=$2; shift 2 ;;
  --mcs) MCS=$2; shift 2 ;;
  *) echo "unknown option $1"; exit 1 ;;
  esac
done
U=${SUDO_USER:-$USER}
H=$(getent passwd "$U" | cut -d: -f6)
KEY=${WFB_KEY:-$H/.config/wfb/gs.key}
LOG=/run/wfb-gs
PIDF=$LOG/supervisor.pid
UNIT=/etc/systemd/system/wfb-gs.service   # install_wfb_gs_autostart.sh
bin() { for d in /usr/local/bin "$H/src/wfb-ng"; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; echo "missing $1" >&2; exit 1; }
nic() {
  for i in /sys/class/net/*; do
    case "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" in rtl88x2eu|8812eu|rtl88xxau) basename "$i"; return 0 ;; esac
  done
}
sup_alive() { [ -f $PIDF ] && ps -p "$(cat $PIDF)" >/dev/null 2>&1; }  # ps: kill -0 fails for a user on a root pid
log() { echo "$(date +%T) $*"; }

case "$CMD" in
start)
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  [ -f "$KEY" ] || { echo "no $KEY (real/laptop/wfb_build_jetson.sh makes it)"; exit 1; }
  "$0" stop >/dev/null 2>&1 || true
  mkdir -p $LOG; chmod 755 $LOG
  if [ -f "$UNIT" ] && [ "$CH$MCS" = 1651 ]; then
    systemctl start wfb-gs.service   # installed auto-start: the service owns the supervisor
  else
    (setsid "$0" run --channel "$CH" --mcs "$MCS" >> $LOG/supervisor.log 2>&1 < /dev/null &)
  fi
  for _ in $(seq 10); do ip -br a show wfb-gs 2>/dev/null | grep -q 10.5.0.1 && break; sleep 1; done
  echo "wfb link: channel $CH, MCS $MCS, supervisor $(cat $PIDF 2>/dev/null); tunnel $(ip -br a show wfb-gs 2>/dev/null | awk '{print $3}')"
  [ -n "$(nic)" ] || echo "no RTL8812 USB card plugged in yet: the supervisor waits for it"
  echo "Jetson over the radio: ssh -o HostName=10.5.0.2 jetson   |   bench_gui: python3 real/laptop/bench_gui.py"
  ;;
run)
  [ "$(id -u)" = 0 ] || { echo "run as root"; exit 1; }
  set +e   # a supervisor must not die on one failed command
  echo $$ > $PIDF
  # wfb-ng parses -p/-i with atoi: decimal only (0x20 silently became port 0); rx needs -i too
  RADIO="-B 20 -G long -S 1 -L 1 -M $MCS -i $LINK"
  declare -A PID
  trap 'kill ${PID[@]} 2>/dev/null; rm -f $PIDF; exit 0' INT TERM
  launch() {  # name, command...: restart it if it is not alive
    local name=$1; shift
    if [ -z "${PID[$name]}" ] || ! kill -0 "${PID[$name]}" 2>/dev/null; then
      [ -n "${PID[$name]}" ] && log "$name died, restarting"
      "$@" >> $LOG/$name.log 2>&1 < /dev/null &
      PID[$name]=$!
    fi
  }
  for f in video_rx tun_rx tun_tx tun; do : > $LOG/$f.log; done
  log "supervisor up: channel $CH, MCS $MCS"
  LASTIF=
  while true; do
    IF=$(nic)
    if [ -z "$IF" ]; then
      [ "$LASTIF" != none ] && log "no RTL8812 card: waiting"
      LASTIF=none
      for n in video_rx tun_rx tun_tx; do [ -n "${PID[$n]}" ] && kill "${PID[$n]}" 2>/dev/null; PID[$n]=; done
      sleep 2; continue
    fi
    info=$(iw dev "$IF" info 2>/dev/null)
    if ! echo "$info" | grep -q "type monitor" || ! echo "$info" | grep -q "channel $CH "; then
      log "$IF: setting monitor mode, channel $CH"
      for n in video_rx tun_rx tun_tx; do [ -n "${PID[$n]}" ] && kill "${PID[$n]}" 2>/dev/null; PID[$n]=; done
      nmcli dev set "$IF" managed no 2>/dev/null || true
      ip link set "$IF" down || true
      iw dev "$IF" set monitor otherbss || true
      ip link set "$IF" up || true
      iw dev "$IF" set channel "$CH" HT20 || { log "set channel failed"; sleep 2; continue; }
      echo "$IF" > $LOG/iface
    fi
    LASTIF=$IF
    launch video_rx $(bin wfb_rx) -K "$KEY" -p 0 -i $LINK -c 127.0.0.1 -u 5600 -l 1000 "$IF"
    launch tun_rx   $(bin wfb_rx) -K "$KEY" -p 32 -i $LINK -c 127.0.0.1 -u 5800 -l 1000 "$IF"
    launch tun_tx   $(bin wfb_tx) -K "$KEY" -p 160 -u 5801 -k 1 -n 2 $RADIO -l 1000 "$IF"
    launch tun      $(bin wfb_tun) -t wfb-gs -a 10.5.0.1/24 -c 127.0.0.1 -u 5801 -l 5800
    # keep the logs short (a line per second each)
    for f in $LOG/video_rx.log $LOG/tun_rx.log $LOG/tun_tx.log; do
      [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -gt 2000000 ] && { tail -n 500 "$f" > "$f.tmp"; cat "$f.tmp" > "$f"; rm -f "$f.tmp"; }
    done
    sleep 2
  done
  ;;
stop)
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  # by hand: stop the auto-start service too (it starts again at the next plug-in or boot).
  # INVOCATION_ID is set when systemd itself runs this as the service's ExecStopPost: no recursion.
  [ -f "$UNIT" ] && [ -z "$INVOCATION_ID" ] && systemctl stop wfb-gs.service 2>/dev/null
  sup_alive && kill "$(cat $PIDF)" && sleep 1
  pgrep -f "[w]fb_rx -K $KEY|[w]fb_tx -K $KEY|[w]fb_tun -t wfb-gs" | xargs -r kill
  rm -f $PIDF
  IF=$(nic)
  if [ -n "$IF" ]; then
    ip link set "$IF" down; iw dev "$IF" set type managed; ip link set "$IF" up
    nmcli dev set "$IF" managed yes 2>/dev/null || true
  fi
  echo "stopped"
  ;;
status)
  sup_alive && echo "supervisor $(cat $PIDF) running" || echo "supervisor NOT running (sudo $0 start)"
  [ -f "$UNIT" ] && echo "auto-start installed: wfb-gs.service $(systemctl is-active wfb-gs.service)"
  pgrep -af "[w]fb_(rx|tx|tun) " || echo "no wfb processes"
  for f in $LOG/video_rx.log $LOG/tun_rx.log; do
    [ -f "$f" ] && echo "$(basename "$f"): $(grep -P '\tPKT\t' "$f" | tail -1)  $(grep -P '\tRX_ANT\t' "$f" | tail -2 | awk -F'\t' '{split($5,a,":"); printf "ant %s rssi %s  ", $4, a[3]}')"
  done
  tail -n 3 $LOG/supervisor.log 2>/dev/null
  ;;
*) echo "usage: sudo $0 start|stop  |  $0 status"; exit 1 ;;
esac
