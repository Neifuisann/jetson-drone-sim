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
# Defaults must match the Jetson's /etc/default/wfb-link (or ~/drone_ws/wfb.env):
# channel 165 (5825 MHz, 20 MHz, non-DFS), MCS 3, GI short (indoor < 200 m, cool/low-latency), link id 7669.
# Uses ~/.config/wfb/gs.key. Logs (one stats line per second): /run/wfb-gs/*.log, read by bench_gui.py.
#
# Supervisor ("run", started by "start"): every 2 s it checks that the card is there, in monitor
# mode on the channel, and that the 4 processes live; it fixes whatever is not. Replugging the USB
# radio on 2026-11-21 killed wfb_rx/wfb_tx ("socket error") and put the card back in managed mode;
# without this the link stayed dead until a manual restart.
set -eu
CMD=${1:-status}; shift || true
CH=165; MCS=3; GI=${WFB_GI:-short}; LINK=${WFB_LINK_ID:-7669}
while [ $# -gt 0 ]; do
  case "$1" in
  --channel)
    [ $# -ge 2 ] || { echo "missing value for --channel" >&2; exit 1; }
    CH=$2; shift 2 ;;
  --mcs)
    [ $# -ge 2 ] || { echo "missing value for --mcs" >&2; exit 1; }
    MCS=$2; shift 2 ;;
  *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done

# wfb-ng parses -p/-i with atoi: decimal only (0x20 silently became port 0, docs/gotchas.md)
require_decimal() {
  local name=$1 val=$2
  case "$val" in
    ''|*[!0-9]*) echo "wfb_gs.sh: $name must be a decimal integer, got '$val' (wfb-ng atoi rejects hex)" >&2; exit 1 ;;
  esac
}
require_decimal channel "$CH"
require_decimal mcs "$MCS"
require_decimal WFB_LINK_ID "$LINK"

U=${SUDO_USER:-${USER:-$(id -un)}}
H=$(getent passwd "$U" | cut -d: -f6)
KEY=${WFB_KEY:-$H/.config/wfb/gs.key}
LOG=${WFB_GS_LOG:-/run/wfb-gs}
PIDF=$LOG/supervisor.pid
UNIT=/etc/systemd/system/wfb-gs.service   # install_wfb_gs_autostart.sh

bin() {
  local d
  for d in /usr/local/bin "$H/src/wfb-ng"; do
    [ -x "$d/$1" ] && { echo "$d/$1"; return 0; }
  done
  echo "missing $1" >&2
  return 1
}
nic() {
  local i drv
  for i in /sys/class/net/*; do
    [ -e "$i/device/driver" ] || continue
    drv=$(basename "$(readlink "$i/device/driver" 2>/dev/null || true)")
    case "$drv" in
      rtl88x2eu|8812eu|rtl88xxau) basename "$i"; return 0 ;;
    esac
  done
  return 0
}
sup_pid() {
  local pid
  pid=$(cat "$PIDF" 2>/dev/null || true)
  case "$pid" in
    ''|*[!0-9]*) return 1 ;;
  esac
  echo "$pid"
}
sup_alive() {
  local pid
  pid=$(sup_pid) || return 1
  ps -p "$pid" >/dev/null 2>&1  # ps: kill -0 fails for a user on a root pid
}
log() { echo "$(date +%T) $*"; }

case "$CMD" in
start)
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  [ -f "$KEY" ] || { echo "no $KEY (real/laptop/wfb_build_jetson.sh makes it)"; exit 1; }
  "$0" stop >/dev/null 2>&1 || true
  mkdir -p "$LOG"; chmod 755 "$LOG"
  if [ -f "$UNIT" ] && [ "$CH" = 165 ] && [ "$MCS" = 3 ] && [ "$LINK" = 7669 ]; then
    systemctl start wfb-gs.service   # installed auto-start: the service owns the supervisor
  else
    (setsid "$0" run --channel "$CH" --mcs "$MCS" >> "$LOG/supervisor.log" 2>&1 < /dev/null &)
  fi
  for _ in $(seq 10); do ip -br a show wfb-gs 2>/dev/null | grep -q 10.5.0.1 && break; sleep 1; done
  echo "wfb link: channel $CH, MCS $MCS, supervisor $(cat "$PIDF" 2>/dev/null || true); tunnel $(ip -br a show wfb-gs 2>/dev/null | awk '{print $3}')"
  [ -n "$(nic)" ] || echo "no RTL8812 USB card plugged in yet: the supervisor waits for it"
  echo "Jetson over the radio: ssh -o HostName=10.5.0.2 jetson   |   bench_gui: python3 real/laptop/bench_gui.py"
  ;;
run)
  [ "$(id -u)" = 0 ] || { echo "run as root"; exit 1; }
  [ -f "$KEY" ] || { echo "no $KEY"; exit 1; }
  WFB_RX=$(bin wfb_rx)
  WFB_TX=$(bin wfb_tx)
  WFB_TUN=$(bin wfb_tun)
  mkdir -p "$LOG"; chmod 755 "$LOG"
  set +e   # a supervisor must not die on one failed command
  echo $$ > "$PIDF"
  # wfb-ng parses -p/-i with atoi: decimal only (0x20 silently became port 0); rx needs -i too
  RADIO=(-B 20 -G "$GI" -S 1 -L 1 -M "$MCS" -i "$LINK")
  declare -A PID
  stop_children() {
    local n p
    for n in "$@"; do
      p=${PID[$n]:-}
      if [ -n "$p" ]; then
        kill "$p" 2>/dev/null || true
        wait "$p" 2>/dev/null || true
      fi
      PID[$n]=""
    done
  }
  trap 'stop_children video_rx tun_rx tun_tx tun; rm -f "$PIDF"; exit 0' INT TERM
  launch() {  # name, command...: restart it if it is not alive
    local name=$1; shift
    local cur=${PID[$name]:-}
    if [ -z "$cur" ] || ! kill -0 "$cur" 2>/dev/null; then
      if [ -n "$cur" ]; then
        wait "$cur" 2>/dev/null || true
        log "$name died, restarting"
      fi
      "$@" >> "$LOG/$name.log" 2>&1 < /dev/null &
      PID[$name]=$!
    fi
  }
  for f in video_rx tun_rx tun_tx tun; do : > "$LOG/$f.log"; done
  log "supervisor up: channel $CH, MCS $MCS, link $LINK"
  LASTIF=""
  while true; do
    IF=$(nic)
    if [ -z "$IF" ]; then
      [ "$LASTIF" != none ] && log "no RTL8812 card: waiting"
      LASTIF=none
      stop_children video_rx tun_rx tun_tx
      sleep 2; continue
    fi
    info=$(iw dev "$IF" info 2>/dev/null)
    if ! echo "$info" | grep -q "type monitor" || ! echo "$info" | grep -q "channel $CH "; then
      log "$IF: setting monitor mode, channel $CH"
      stop_children video_rx tun_rx tun_tx
      nmcli dev set "$IF" managed no 2>/dev/null || true
      ip link set "$IF" down || true
      iw dev "$IF" set monitor otherbss || true
      ip link set "$IF" up || true
      iw dev "$IF" set channel "$CH" HT20 || { log "set channel failed"; sleep 2; continue; }
      echo "$IF" > "$LOG/iface"
    fi
    LASTIF=$IF
    launch video_rx "$WFB_RX" -K "$KEY" -p 0 -i "$LINK" -c 127.0.0.1 -u 5600 -l 1000 "$IF"
    launch tun_rx   "$WFB_RX" -K "$KEY" -p 32 -i "$LINK" -c 127.0.0.1 -u 5800 -l 1000 "$IF"
    launch tun_tx   "$WFB_TX" -K "$KEY" -p 160 -u 5801 -k 1 -n 2 "${RADIO[@]}" -l 1000 "$IF"
    launch tun      "$WFB_TUN" -t wfb-gs -a 10.5.0.1/24 -c 127.0.0.1 -u 5801 -l 5800
    # keep the logs short (a line per second each)
    for f in "$LOG/video_rx.log" "$LOG/tun_rx.log" "$LOG/tun_tx.log"; do
      if [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -gt 2000000 ]; then
        if tail -n 500 "$f" > "$f.tmp" && cat "$f.tmp" > "$f"; then
          rm -f "$f.tmp"
        else
          rm -f "$f.tmp"
        fi
      fi
    done
    sleep 2
  done
  ;;
stop)
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  # by hand: stop the auto-start service too (it starts again at the next plug-in or boot).
  # INVOCATION_ID is set when systemd itself runs this as the service's ExecStopPost: no recursion.
  if [ -f "$UNIT" ] && [ -z "${INVOCATION_ID:-}" ]; then
    systemctl stop wfb-gs.service 2>/dev/null || true
  fi
  if spid=$(sup_pid) && ps -p "$spid" >/dev/null 2>&1; then
    kill "$spid" 2>/dev/null || true
    sleep 1
  fi
  pgrep -f "[w]fb_rx -K $KEY|[w]fb_tx -K $KEY|[w]fb_tun -t wfb-gs" | xargs -r kill 2>/dev/null || true
  rm -f "$PIDF"
  IF=$(nic)
  if [ -n "$IF" ]; then
    ip link set "$IF" down 2>/dev/null || true
    iw dev "$IF" set type managed 2>/dev/null || true
    ip link set "$IF" up 2>/dev/null || true
    nmcli dev set "$IF" managed yes 2>/dev/null || true
  fi
  echo "stopped"
  ;;
status)
  if spid=$(sup_pid) && ps -p "$spid" >/dev/null 2>&1; then
    echo "supervisor $spid running"
  else
    echo "supervisor NOT running (sudo $0 start)"
  fi
  if [ -f "$UNIT" ]; then
    echo "auto-start installed: wfb-gs.service $(systemctl is-active wfb-gs.service 2>/dev/null || true)"
  fi
  pgrep -af "[w]fb_(rx|tx|tun) " || echo "no wfb processes"
  for f in "$LOG/video_rx.log" "$LOG/tun_rx.log"; do
    if [ -f "$f" ]; then
      pkt=$(grep -P '\tPKT\t' "$f" 2>/dev/null | tail -n 1 || true)
      ant=$(grep -P '\tRX_ANT\t' "$f" 2>/dev/null | tail -n 2 | awk -F'\t' '{split($5,a,":"); printf "ant %s rssi %s  ", $4, a[3]}' || true)
      echo "$(basename "$f"): $pkt  $ant"
    fi
  done
  if [ -f "$LOG/supervisor.log" ]; then
    tail -n 3 "$LOG/supervisor.log" 2>/dev/null || true
  fi
  ;;
*) echo "usage: sudo $0 start|stop  |  $0 status" >&2; exit 1 ;;
esac
