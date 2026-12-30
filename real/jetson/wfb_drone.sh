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
#   WFB_VIDEO_K/N=8/12  any 4 of 12 packets can be lost. 4/6 (2026-12-07 to 12-24) has the same 50 % overhead
#                    but only survives 2 in a row: in 38 min of good link on 2026-12-23 (-53 dBm) it still lost
#                    9.8 packets/min after FEC. Simulated: 16-50 % fewer freezes, more the shorter the bursts (real/laptop/wfb_fec_sim.py).
#   WFB_VIDEO_T=1    ms. wfb_tx -T: when no packet came for this long, fill the open FEC block with empty packets,
#                    one per ms. Without it a packet lost at the end of a frame waits 33 ms for the next frame,
#                    and with k=8 that happens more often than with k=4. Costs ~2 % airtime. 0 turns it off.
#                    Back to the old video FEC: WFB_VIDEO_K=4 WFB_VIDEO_N=6 WFB_VIDEO_T=0
#   WFB_NICE=-10     CPU priority of the wfb processes: the Nano runs near 100 % CPU in flight.
#   STBC 1, LDPC 1   the 8812EU has 2 antennas on both ends.
#   Tunnel FEC 1/2   every packet sent twice: small, latency-free protection for ssh/HTTP.
#   WFB_TXPOWER=1000 mBm per path (10 dBm, ~13 dBm with both antennas). The driver's default was 16
#                    dBm per path (MCS1) and its thermal_state read 82 C on the bench on 2026-11-21, with
#                    no airflow. 10 dBm still covers indoor < 200 m; raise it (max ~2000) for long range.
#   WFB_TEMP_HOT=85 WFB_TEMP_OK=78 WFB_TXPOWER_MIN=500  heat guard: at HOT or above the power goes down 3 dB every
#                    10 s, at OK or below it comes back 1 dB at a time, never above WFB_TXPOWER. The driver's
#                    estimate, uncalibrated; 74 C was normal at 10 dBm on the bench. Log: /run/wfb/radio.log.
# The receiver learns k, n and MCS from the radio, so those (and the power) may differ between the two ends.
# Channel, 20 MHz, link id and keys must be the same or nothing arrives. The laptop shows what it receives:
# real/laptop/wfb_gs.sh status.
# Watch (every 2 s): a wfb process that died is started again alone. A card that is gone, has left monitor mode,
# is on another channel or refuses every packet ends the script; systemd starts it again and it sets the card up from
# scratch, from the second time in a row with a driver reload. (2026-12-23, laptop: 140 s of dead link with the card
# in monitor mode on the right channel, every packet refused, and nothing noticed.)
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
VID_K=${WFB_VIDEO_K:-8}
VID_N=${WFB_VIDEO_N:-12}
VID_T=${WFB_VIDEO_T:-1}
NICE=${WFB_NICE:--10}
KEY=${WFB_KEY:-/home/neifui/wfb/drone.key}
LINK=${WFB_LINK_ID:-7669}   # any decimal number, the same on both ends (keeps other wfb-ng links apart)
TXP=${WFB_TXPOWER:-1000}
TXP_MIN=${WFB_TXPOWER_MIN:-500}
HOT=${WFB_TEMP_HOT:-85}
COOL=${WFB_TEMP_OK:-78}
BIN=${WFB_BIN:-/usr/local/bin}
SYSNET=${WFB_SYSNET:-/sys/class/net}               # these two and WFB_LOG: only the tests change them
PROCNET=${WFB_PROCNET:-/proc/net/rtl88x2eu}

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
require_decimal WFB_VIDEO_T "$VID_T"
require_decimal WFB_TXPOWER_MIN "$TXP_MIN"
require_decimal WFB_TEMP_HOT "$HOT"
require_decimal WFB_TEMP_OK "$COOL"
require_decimal "WFB_NICE without its minus sign" "${NICE#-}"
if [ "$VID_K" -lt 1 ] || [ "$VID_N" -lt "$VID_K" ] || [ "$VID_N" -gt 255 ]; then
  echo "wfb_drone.sh: bad video FEC $VID_K/$VID_N (need 1 <= K <= N <= 255)" >&2; exit 1
fi
case "$GI" in
  short|long) ;;
  *) echo "wfb_drone.sh: WFB_GI must be 'short' or 'long', got '$GI'" >&2; exit 1 ;;
esac

[ "$(id -u)" = 0 ] || { echo "run as root"; exit 1; }
LOG=${WFB_LOG:-/run/wfb}; mkdir -p "$LOG"; chmod 755 "$LOG"
WFB_OPTS=(rtw_tx_pwr_by_rate=0 rtw_tx_pwr_lmt_enable=0)
[ -f "$KEY" ] || { echo "no key $KEY (laptop: wfb_keygen; copy drone.key here)"; exit 1; }
for b in wfb_tx wfb_rx wfb_tun; do
  [ -x "$BIN/$b" ] || { echo "missing executable $BIN/$b"; exit 1; }
done

nic() {
  local i drv
  for i in "$SYSNET"/*; do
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

driver_chan() { sed -n 's/^cur_ch=\([0-9]*\).*/\1/p' "$PROCNET/$IF/rf_info" 2>/dev/null || true; }
# What is wrong with the card, or nothing. Plain file reads: runs every 2 s on a busy Nano.
card_problem() {
  local cur
  [ -e "$SYSNET/$IF" ] || { echo "$IF is gone from USB"; return 0; }
  [ "$(cat "$SYSNET/$IF/type" 2>/dev/null || true)" = 803 ] || { echo "$IF left monitor mode"; return 0; }
  [ "$(cat "$SYSNET/$IF/carrier" 2>/dev/null || true)" = 1 ] || { echo "$IF is up but not running"; return 0; }
  cur=$(driver_chan)
  # packets still go out on a wrong channel, so do not reset for ever over a number the driver may report wrongly
  if [ -n "$cur" ] && [ "$cur" != "$CH" ] && [ "$RESETS" -lt 2 ]; then echo "$IF is on channel $cur, not $CH"; return 0; fi
  # three stats lines in a row since wfb_tx started with 0 packets sent and some refused
  tail -n 12 "$LOG/tun_tx.log" 2>/dev/null | awk -F'\t' '
    /^Listen/ { n = 0 }
    $2 == "PKT" { split($3, a, ":"); n = (a[4] == 0 && a[6] > 0) ? n + 1 : 0 }
    END { if (n >= 3) print "the card refuses every packet" }'
}

wait_nic
RESETS=$(cat "$LOG/resets" 2>/dev/null || echo 0)
case "$RESETS" in ''|*[!0-9]*) RESETS=0 ;; esac
[ "$RESETS" -lt 2 ] || echo "the card failed $RESETS times in a row: reloading its driver"
if [ "$RESETS" -ge 2 ] || [ "$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null || true)" != 0 ]; then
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
# NetworkManager lets go a moment later and puts the card back in managed mode while doing so
for _ in 1 2 3 4 5 6 7 8; do
  case "$(nmcli -g GENERAL.STATE dev show "$IF" 2>/dev/null || true)" in ''|10*) break ;; esac
  sleep 0.25
done
ip link set "$IF" down
iw dev "$IF" set monitor otherbss
ip link set "$IF" up
# "Device or resource busy" right after the card comes up is normal (3 times on 2026-12-23): try again
for try in 1 2 3 4 5 6; do
  iw dev "$IF" set channel "$CH" HT20 && break
  [ "$try" -lt 6 ] || { echo "could not set channel $CH"; echo $((RESETS + 1)) > "$LOG/resets"; exit 1; }
  sleep 0.5
done
iw dev "$IF" set txpower fixed "$TXP" || echo "could not set txpower $TXP mBm"
echo "wfb link on $IF, channel $CH, MCS $MCS $GI GI, video FEC $VID_K/$VID_N timeout $VID_T ms, txpower $TXP mBm"

# wfb-ng parses -p/-i with atoi: decimal only (0x20 silently became port 0)
RADIO=(-B 20 -G "$GI" -S 1 -L 1 -M "$MCS" -i "$LINK")
pids=()
pid_names=()
deaths=0
# append mode, so trimming the file below does not leave the writer's offset past its end
start() {
  local name=$1 i
  case "$name" in
  # drone -> laptop video; belly_cam.sh sends RTP to UDP 5602
  video_tx) set -- "$BIN/wfb_tx" -K "$KEY" -p 0 -u 5602 -k "$VID_K" -n "$VID_N" -T "$VID_T" "${RADIO[@]}" -l 1000 "$IF" ;;
  # tunnel: wfb_tun reads/writes the tun device; to wfb_tx on 5801, from wfb_rx on 5800
  tun_tx) set -- "$BIN/wfb_tx" -K "$KEY" -p 32 -u 5801 -k 1 -n 2 "${RADIO[@]}" -l 1000 "$IF" ;;
  tun_rx) set -- "$BIN/wfb_rx" -K "$KEY" -p 160 -i "$LINK" -c 127.0.0.1 -u 5800 -l 1000 "$IF" ;;
  tun)    set -- "$BIN/wfb_tun" -t wfb-tun -a 10.5.0.2/24 -c 127.0.0.1 -u 5801 -l 5800 ;;
  esac
  : > "$LOG/$name.log"
  nice -n "$NICE" "$@" >> "$LOG/$name.log" 2>&1 &
  for i in "${!pid_names[@]}"; do
    if [ "${pid_names[$i]}" = "$name" ]; then pids[$i]=$!; return 0; fi
  done
  pids+=("$!")
  pid_names+=("$name")
}
for p in video_tx tun_tx tun_rx tun; do start "$p"; done

cleanup() {
  if [ ${#pids[@]} -gt 0 ]; then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap 'cleanup; exit 0' INT TERM

# keep the logs short: a stats line every second (bench_ctl.py reads the tail). All of it is in RAM (/run).
trim_logs() {
  local f
  for f in "$LOG"/*.log; do
    [ -f "$f" ] || continue
    # the FEC in use is only logged when a session starts: keep that line
    if { grep -a -P '\tSESSION\t' "$f" | tail -n 1; tail -n 200 "$f"; } > "$f.tmp"; then cat "$f.tmp" > "$f" || true; fi
    rm -f "$f.tmp"
  done
}

# hottest RF path, C (driver's estimate; a raw value of 0 is no measurement), or nothing
card_temp() {
  awk 'match($0, /thermal_value: [0-9]+/) && substr($0, RSTART + 15) + 0 > 0 {
         split($0, a, "temperature: "); t = a[2] + 0; if (m == "" || t > m) m = t }
       END { if (m != "") print m }' "$PROCNET/$IF/thermal_state" 2>/dev/null || true
}
POWER=$TXP
heat_guard() {
  local t want=$POWER
  t=$(card_temp)
  if [ -n "$t" ]; then
    if [ "$t" -ge "$HOT" ] && [ "$POWER" -gt "$TXP_MIN" ]; then
      want=$((POWER - 300)); [ "$want" -ge "$TXP_MIN" ] || want=$TXP_MIN
    elif [ "$t" -le "$COOL" ] && [ "$POWER" -lt "$TXP" ]; then
      want=$((POWER + 100)); [ "$want" -le "$TXP" ] || want=$TXP
    fi
  fi
  if [ "$want" != "$POWER" ] && iw dev "$IF" set txpower fixed "$want"; then
    echo "card at $t C: txpower $POWER -> $want mBm"
    POWER=$want
  fi
  # driver drops: packets thrown away without an error because its 64-frame queue stayed full
  echo "$(cut -d' ' -f1 /proc/uptime) temp ${t:-?} C txpower $POWER mBm driver_drops $(cat "$SYSNET/$IF/statistics/tx_dropped" 2>/dev/null || echo '?')" \
    >> "$LOG/radio.log"
}

# Every 2 s, or at once when a process dies. "sleep" is one of the children, so wait -n always comes back.
n=0
bad=0
while true; do
  sleep 2 &
  tick=$!
  rc=0
  wait -n || rc=$?
  kill "$tick" 2>/dev/null || true
  wait "$tick" 2>/dev/null || true
  n=$((n + 1))
  why=$(card_problem)
  if [ -n "$why" ]; then bad=$((bad + 1)); else bad=0; fi
  dead=()
  for idx in "${!pids[@]}"; do
    kill -0 "${pids[$idx]}" 2>/dev/null || dead+=("${pid_names[$idx]}")
  done
  # a dead process and a bad card: do not wait for a second look
  if [ "$bad" -ge 3 ] || { [ "$bad" -ge 1 ] && [ ${#dead[@]} -gt 0 ]; }; then
    echo "radio trouble: $why${dead[*]:+ (died: ${dead[*]})}: setting the card up again"
    echo $((RESETS + 1)) > "$LOG/resets"
    break
  fi
  if [ ${#dead[@]} -gt 0 ]; then
    deaths=$((deaths + ${#dead[@]}))
    echo "a wfb process exited (rc $rc): ${dead[*]}"
    for p in "${dead[@]}"; do tail -n 2 "$LOG/$p.log" | sed 's/^/  /' || true; done
    if [ "$deaths" -gt 8 ]; then echo "too many: starting over"; echo $((RESETS + 1)) > "$LOG/resets"; break; fi
    sleep 0.3
    for p in "${dead[@]}"; do start "$p"; done
  fi
  if [ $((n % 5)) = 0 ]; then heat_guard; fi
  if [ $((n % 30)) = 0 ] && [ "$bad" = 0 ]; then deaths=0; RESETS=0; echo 0 > "$LOG/resets"; fi   # a good minute
  if [ $((n % 300)) = 0 ]; then trim_logs; fi
done
cleanup
exit 1
