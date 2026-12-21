#!/bin/bash
# wfb-ng link, drone (Jetson) side: the RTL8812EU in monitor mode carries
#   radio port 0x00  drone -> laptop  belly-camera video (RTP H.264 from belly_cam.sh, UDP 5602)
#   radio port 0x20  drone -> laptop  IP tunnel down   } wfb_tun: Jetson 10.5.0.2 <-> laptop 10.5.0.1
#   radio port 0xa0  laptop -> drone  IP tunnel up     } (ssh, bench_ctl.py on :8093, VIO state)
# Laptop side: real/laptop/wfb_gs.sh. Started as root by wfb-link.service (install_wfb.sh), or by
# hand: sudo bash wfb_drone.sh. Stops with the service (all children are in its cgroup).
#
# Defaults (override in /etc/default/wfb-link or ~/drone_ws/wfb.env):
#   WFB_CHANNEL=165  5825 MHz, 20 MHz wide, non-DFS. On 2026-11-21 at the lab, 149-161 and 36-48
#                    had 5-6 networks each, 165 none. Both ends must match (wfb_gs.sh --channel).
#   WFB_MCS=3        16-QAM 1/2, ~28.9 Mbit/s PHY with short GI (indoor < 200 m). Cuts TX airtime
#                    duty cycle ~55% vs MCS 1 so the 8812EU runs cooler (< 50 C) with lower latency.
#   WFB_GI=short     short guard interval (short|long). Must match wfb_gs.sh.
#   WFB_VIDEO_K/N    4/6 (same 50% FEC redundancy as 8/12, half the block latency).
#   STBC 1, LDPC 1   the 8812EU has 2 antennas on both ends.
#   Tunnel FEC 1/2   every packet sent twice: small, latency-free protection for ssh/HTTP.
#   WFB_TXPOWER=1000 mBm per path (10 dBm, ~13 dBm with both antennas). The driver's default was 16
#                    dBm per path (MCS1) and its thermal_state read 82 C on the bench on 2026-11-21, with
#                    no airflow. 10 dBm still covers indoor < 200 m; raise it (max ~2000) for long range.
# The card's driver is loaded with wfb-ng's power options (rtw_tx_pwr_by_rate=0
# rtw_tx_pwr_lmt_enable=0); this script reloads it when it is still in Wi-Fi mode, so the Jetson
# has no Wi-Fi client while the link runs. Back to Wi-Fi: sudo bash wifi_mode.sh wifi (stops this).
set -euo pipefail
# shellcheck source=/dev/null
if [ -f /etc/default/wfb-link ]; then . /etc/default/wfb-link; fi
# shellcheck source=/dev/null
if [ -f /home/neifui/drone_ws/wfb.env ]; then . /home/neifui/drone_ws/wfb.env; fi
CH=${WFB_CHANNEL:-165}
MCS=${WFB_MCS:-3}
GI=${WFB_GI:-short}
VID_K=${WFB_VIDEO_K:-4}
VID_N=${WFB_VIDEO_N:-6}
KEY=${WFB_KEY:-/home/neifui/wfb/drone.key}
LINK=${WFB_LINK_ID:-7669}   # any decimal number, the same on both ends (keeps other wfb-ng links apart)
TXP=${WFB_TXPOWER:-1000}
BIN=${WFB_BIN:-/usr/local/bin}

# wfb-ng parses -p/-i with atoi: decimal only (0x20 silently became port 0, docs/gotchas.md)
require_decimal() {
  local name=$1 val=$2
  case "$val" in
    ''|*[!0-9]*) echo "wfb_drone.sh: $name must be a decimal integer, got '$val' (wfb-ng atoi rejects hex)" >&2; exit 1 ;;
  esac
}
require_decimal WFB_CHANNEL "$CH"
require_decimal WFB_MCS "$MCS"
require_decimal WFB_LINK_ID "$LINK"
require_decimal WFB_TXPOWER "$TXP"
require_decimal WFB_VIDEO_K "$VID_K"
require_decimal WFB_VIDEO_N "$VID_N"
case "$GI" in
  short|long) ;;
  *) echo "wfb_drone.sh: WFB_GI must be 'short' or 'long', got '$GI'" >&2; exit 1 ;;
esac

[ "$(id -u)" = 0 ] || { echo "run as root"; exit 1; }
LOG=/run/wfb; mkdir -p "$LOG"; chmod 755 "$LOG"
WFB_OPTS=(rtw_tx_pwr_by_rate=0 rtw_tx_pwr_lmt_enable=0)
[ -f "$KEY" ] || { echo "no key $KEY (laptop: wfb_keygen; copy drone.key here)"; exit 1; }
for b in wfb_tx wfb_rx wfb_tun; do
  [ -x "$BIN/$b" ] || { echo "missing executable $BIN/$b"; exit 1; }
done

nic() {
  local i drv
  for i in /sys/class/net/*; do
    [ -e "$i/device/driver" ] || continue
    drv=$(basename "$(readlink "$i/device/driver" 2>/dev/null || true)")
    case "$drv" in
      rtl88x2eu|8812eu) basename "$i"; return 0 ;;
    esac
  done
  return 0
}
wait_nic() {
  local _
  for _ in $(seq 30); do
    IF=$(nic)
    [ -n "$IF" ] && return 0
    sleep 1
  done
  echo "no RTL8812EU interface"
  exit 1
}

wait_nic
if [ "$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null || true)" != 0 ]; then
  echo "reloading 8812eu with the wfb-ng power options"
  nmcli dev set "$IF" managed no 2>/dev/null || true
  systemctl stop wifi-watchdog 2>/dev/null || true   # it would reload the card in our gap
  modprobe -r 8812eu 2>/dev/null || true
  sleep 1
  if ! modprobe 8812eu "${WFB_OPTS[@]}"; then
    systemctl start wifi-watchdog 2>/dev/null || true
    echo "modprobe 8812eu failed" >&2
    exit 1
  fi
  systemctl start wifi-watchdog 2>/dev/null || true  # leaves a card in wfb mode alone
  wait_nic; sleep 2
fi
nmcli dev set "$IF" managed no 2>/dev/null || true
ip link set "$IF" down
iw dev "$IF" set monitor otherbss
ip link set "$IF" up
iw dev "$IF" set channel "$CH" HT20
iw dev "$IF" set txpower fixed "$TXP" || echo "could not set txpower $TXP mBm"
echo "wfb link on $IF, channel $CH, MCS $MCS, txpower $TXP mBm"

# wfb-ng parses -p/-i with atoi: decimal only (0x20 silently became port 0)
RADIO=(-B 20 -G "$GI" -S 1 -L 1 -M "$MCS" -i "$LINK")
pids=()
pid_names=()
# append mode, so trimming the file below does not leave the writer's offset past its end
run() {
  local name=$1
  shift
  : > "$LOG/$name.log"
  "$@" >> "$LOG/$name.log" 2>&1 &
  pids+=("$!")
  pid_names+=("$name")
}
# drone -> laptop video; belly_cam.sh sends RTP to UDP 5602
run video_tx  "$BIN/wfb_tx" -K "$KEY" -p 0 -u 5602 -k "$VID_K" -n "$VID_N" "${RADIO[@]}" -l 1000 "$IF"
# tunnel: wfb_tun reads/writes the tun device; to wfb_tx on 5801, from wfb_rx on 5800
run tun_tx    "$BIN/wfb_tx" -K "$KEY" -p 32 -u 5801 -k 1 -n 2 "${RADIO[@]}" -l 1000 "$IF"
run tun_rx    "$BIN/wfb_rx" -K "$KEY" -p 160 -i "$LINK" -c 127.0.0.1 -u 5800 -l 1000 "$IF"
run tun       "$BIN/wfb_tun" -t wfb-tun -a 10.5.0.2/24 -c 127.0.0.1 -u 5801 -l 5800
# keep the tx logs short: they print a stats line every second (bench_ctl.py reads the tail)
(
  trap 'kill 0 2>/dev/null || true; exit 0' INT TERM
  while true; do
    sleep 600 &
    wait $! || break
    for f in "$LOG"/*.log; do
      [ -f "$f" ] || continue
      if tail -n 200 "$f" > "$f.tmp" && cat "$f.tmp" > "$f"; then
        rm -f "$f.tmp"
      else
        rm -f "$f.tmp"
      fi
    done
  done
) &
pids+=("$!")
pid_names+=("log_trim")

cleanup() {
  if [ ${#pids[@]} -gt 0 ]; then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap 'cleanup; exit 0' INT TERM

# any child dying ends the service; systemd restarts it.
# Guard wait -n with || so set -e does not abort before killing and reaping sibling processes.
rc=0
wait -n || rc=$?
dead=()
for idx in "${!pids[@]}"; do
  if ! kill -0 "${pids[$idx]}" 2>/dev/null; then
    dead+=("${pid_names[$idx]}(${pids[$idx]})")
  fi
done
echo "a wfb process exited (rc $rc): ${dead[*]:-unknown}"
cleanup
exit 1
