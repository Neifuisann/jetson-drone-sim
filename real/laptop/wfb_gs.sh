#!/bin/bash
# wfb-ng link, laptop (ground) side, on the USB RTL8812EU (wlxfc23cd178638, driver 8812eu):
#   radio port 0x00  drone -> laptop  belly-camera video -> UDP 127.0.0.1:5600 (bench_gui.py)
#   radio port 0x20  drone -> laptop  IP tunnel down  } wfb_tun: laptop 10.5.0.1 <-> Jetson 10.5.0.2
#   radio port 0xa0  laptop -> drone  IP tunnel up    }
# Jetson side: real/jetson/wfb_drone.sh (wfb-link.service). Usage:
#   sudo real/laptop/wfb_gs.sh start [--channel 165]   start the supervisor (detached) and the link
#   sudo real/laptop/wfb_gs.sh stop                    stop it all, card back to NetworkManager
#   real/laptop/wfb_gs.sh status                       link stats and a verdict (no sudo; real/laptop/wfb_stats.py)
# Auto-start (2026-12-03): sudo real/laptop/install_wfb_gs_autostart.sh once, then plugging the radio in
# starts wfb-gs.service (this script's "run"); start/stop above then go through that service.
# Defaults: channel 165 (5825 MHz, 20 MHz, non-DFS), MCS 3, GI short (indoor < 200 m, cool/low-latency), link id 7669.
# To change them for good: /etc/default/wfb-gs with WFB_CHANNEL= WFB_MCS= WFB_GI= WFB_LINK_ID= (read however this is
# started, also by the service; the command line and the environment win). Channel, link id and keys must be the same as in the Jetson's
# /etc/default/wfb-link, else nothing arrives at all. MCS and GI here are only for the laptop's own packets (the uplink),
# the receivers read them from every packet; "status" warns when the Jetson sends something else than its script says.
# Uses ~/.config/wfb/gs.key. Logs (one stats line per second): /run/wfb-gs/*.log, read by bench_gui.py.
#
# Supervisor ("run", started by "start"): every 2 s it checks that the card is there, in monitor
# mode on the channel, that it really sends, and that the 4 processes live; it fixes whatever is not. A card that
# refuses every packet is set up again (after 6 s), the second time in a row by switching its USB port off and on: on
# 2026-12-23 it sat in monitor mode on the right channel for 140 s with a dead link. Replugging the USB
# radio on 2026-11-21 killed wfb_rx/wfb_tx ("socket error") and put the card back in managed mode;
# without this the link stayed dead until a manual restart.
set -eu
CMD=${1:-status}; shift || true
HERE=$(cd "$(dirname "$0")" && pwd)
OWN=${WFB_CHANNEL:-}${WFB_MCS:-}${WFB_GI:-}${WFB_LINK_ID:-}   # settings from the environment: they win over the file
# shellcheck source=/dev/null
if [ -z "$OWN" ] && [ -f /etc/default/wfb-gs ]; then . /etc/default/wfb-gs; fi
CH=${WFB_CHANNEL:-165}; MCS=${WFB_MCS:-3}; GI=${WFB_GI:-short}; LINK=${WFB_LINK_ID:-7669}
DEF="$CH/$MCS"   # what the service uses; other values on the command line need a supervisor of their own
NICE=${WFB_NICE:--10}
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
require_decimal "WFB_NICE without its minus sign" "${NICE#-}"
case "$GI" in
  short|long) ;;
  *) echo "wfb_gs.sh: WFB_GI must be 'short' or 'long', got '$GI'" >&2; exit 1 ;;
esac

U=${SUDO_USER:-${USER:-$(id -un)}}
H=$(getent passwd "$U" | cut -d: -f6)
KEY=${WFB_KEY:-$H/.config/wfb/gs.key}
LOG=${WFB_GS_LOG:-/run/wfb-gs}
PIDF=$LOG/supervisor.pid
SYSNET=${WFB_SYSNET:-/sys/class/net}      # only the tests change it
UNIT=/etc/systemd/system/wfb-gs.service   # install_wfb_gs_autostart.sh

bin() {
  local d dirs=(/usr/local/bin "$H/src/wfb-ng")
  [ -z "${WFB_BIN:-}" ] || dirs=("$WFB_BIN")   # nothing else then: the tests must never start the real programs
  for d in "${dirs[@]}"; do
    [ -x "$d/$1" ] && { echo "$d/$1"; return 0; }
  done
  echo "missing $1" >&2
  return 1
}
nic() {
  local i drv
  for i in "$SYSNET"/*; do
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
# what is wrong with a card that "iw" calls healthy, or nothing
card_problem() {
  [ "$(cat "$SYSNET/$1/carrier" 2>/dev/null)" = 1 ] || { echo "up but not running"; return 0; }
  # three stats lines in a row since wfb_tx started with 0 packets sent and some refused
  tail -n 12 "$LOG/tun_tx.log" 2>/dev/null | awk -F'\t' '
    /^Listen/ { n = 0 }
    $2 == "PKT" { split($3, a, ":"); n = (a[4] == 0 && a[6] > 0) ? n + 1 : 0 }
    END { if (n >= 3) print "refuses every packet" }'
}
usb_replug() {  # like pulling the plug: gives the driver a fresh start
  local d
  d=$(readlink -f "$SYSNET/$1/device/..") || return 0
  [ -w "$d/authorized" ] || return 0
  echo 0 > "$d/authorized" 2>/dev/null
  sleep 1
  echo 1 > "$d/authorized" 2>/dev/null
}
# NetworkManager lets go a moment after it is told to and puts the card back in managed mode while doing so
nm_let_go() {
  local _
  nmcli dev set "$1" managed no 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8; do
    case "$(nmcli -g GENERAL.STATE dev show "$1" 2>/dev/null || true)" in ''|10*) return 0 ;; esac
    sleep 0.25
  done
}

case "$CMD" in
start)
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  [ -f "$KEY" ] || { echo "no $KEY (real/laptop/wfb_build_jetson.sh makes it)"; exit 1; }
  "$0" stop >/dev/null 2>&1 || true
  mkdir -p "$LOG"; chmod 755 "$LOG"
  if [ -f "$UNIT" ] && [ -z "$OWN" ] && [ "$CH/$MCS" = "$DEF" ]; then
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
  # One at a time: plugging the radio in starts the service, also when a supervisor with other settings was
  # started by hand; the two would pull the card between their channels.
  if other=$(sup_pid) && [ "$other" != $$ ] && grep -qa wfb_gs "/proc/$other/cmdline" 2>/dev/null; then
    log "supervisor $other is already running: waiting for it to end"
    while grep -qa wfb_gs "/proc/$other/cmdline" 2>/dev/null; do sleep 2; done
  fi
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
      nice -n "$NICE" "$@" >> "$LOG/$name.log" 2>&1 < /dev/null &
      PID[$name]=$!
    fi
  }
  for f in video_rx tun_rx tun_tx tun; do : > "$LOG/$f.log"; done
  log "supervisor up: channel $CH, MCS $MCS, link $LINK"
  LASTIF=""
  bad=0; resets=0; good=0
  while true; do
    IF=$(nic)
    if [ -z "$IF" ]; then
      [ "$LASTIF" != none ] && log "no RTL8812 card: waiting"
      LASTIF=none
      stop_children video_rx tun_rx tun_tx
      bad=0
      sleep 1; continue
    fi
    info=$(iw dev "$IF" info 2>/dev/null)
    if ! echo "$info" | grep -q "type monitor" || ! echo "$info" | grep -q "channel $CH "; then
      log "$IF: setting monitor mode, channel $CH"
      stop_children video_rx tun_rx tun_tx
      nm_let_go "$IF"
      ip link set "$IF" down || true
      iw dev "$IF" set monitor otherbss || true
      ip link set "$IF" up || true
      # "Device or resource busy" right after the card comes up is normal (3 times on 2026-12-23): try again
      for _ in 1 2 3 4 5 6; do
        iw dev "$IF" set channel "$CH" HT20 && break
        sleep 0.5
      done
      if ! iw dev "$IF" info 2>/dev/null | grep -q "channel $CH "; then log "set channel failed"; sleep 2; continue; fi
      echo "$IF" > "$LOG/iface"
      bad=0
    fi
    why=$(card_problem "$IF")
    if [ -z "$why" ]; then
      bad=0; good=$((good + 1))
      [ "$good" -lt 15 ] || resets=0
    else
      bad=$((bad + 1)); good=0
      # 6 s to be sure; after four tries only once a minute, so the log stays readable
      if [ "$bad" -ge 3 ] && { [ "$resets" -lt 4 ] || [ $((bad % 30)) = 0 ]; }; then
        resets=$((resets + 1))
        stop_children video_rx tun_rx tun_tx
        if [ "$resets" = 1 ]; then
          log "$IF $why: setting it up again"
          ip link set "$IF" down
          iw dev "$IF" set type managed   # the next round puts it back in monitor mode
        else
          log "$IF $why: switching its USB port off and on (if this repeats, replug the radio)"
          usb_replug "$IF"
        fi
        bad=0
        sleep 1; continue
      fi
    fi
    LASTIF=$IF
    launch video_rx "$WFB_RX" -K "$KEY" -p 0 -i "$LINK" -c 127.0.0.1 -u 5600 -l 1000 "$IF"
    launch tun_rx   "$WFB_RX" -K "$KEY" -p 32 -i "$LINK" -c 127.0.0.1 -u 5800 -l 1000 "$IF"
    launch tun_tx   "$WFB_TX" -K "$KEY" -p 160 -u 5801 -k 1 -n 2 "${RADIO[@]}" -l 1000 "$IF"
    launch tun      "$WFB_TUN" -t wfb-gs -a 10.5.0.1/24 -c 127.0.0.1 -u 5801 -l 5800
    # keep the logs short (a line per second each); the FEC in use is only logged when a session starts: keep that line
    for f in "$LOG/video_rx.log" "$LOG/tun_rx.log" "$LOG/tun_tx.log"; do
      if [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -gt 2000000 ]; then
        { grep -a -P '\tSESSION\t' "$f" | tail -n 1; tail -n 500 "$f"; } > "$f.tmp" && cat "$f.tmp" > "$f"
        rm -f "$f.tmp"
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
  if [ -f "$LOG/supervisor.log" ]; then
    tail -n 3 "$LOG/supervisor.log" 2>/dev/null || true
  fi
  python3 "$HERE/wfb_stats.py" --log-dir "$LOG" 2>/dev/null || echo "no link stats"
  ;;
*) echo "usage: sudo $0 start|stop  |  $0 status" >&2; exit 1 ;;
esac
