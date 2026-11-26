#!/bin/bash
# wfb-ng link, drone (Jetson) side: the RTL8812EU in monitor mode carries
#   radio port 0x00  drone -> laptop  belly-camera video (RTP H.264 from belly_cam.sh, UDP 5602)
#   radio port 0x20  drone -> laptop  IP tunnel down   } wfb_tun: Jetson 10.5.0.2 <-> laptop 10.5.0.1
#   radio port 0xa0  laptop -> drone  IP tunnel up     } (ssh, bench_ctl.py on :8093, VIO state)
# Laptop side: real/laptop/wfb_gs.sh. Started as root by wfb-link.service (install_wfb.sh), or by
# hand: sudo bash wfb_drone.sh. Stops with the service (all children are in its cgroup).
#
# Defaults (override in /etc/default/wfb-link):
#   WFB_CHANNEL=165  5825 MHz, 20 MHz wide, non-DFS. On 2026-11-21 at the lab, 149-161 and 36-48
#                    had 5-6 networks each, 165 none. Both ends must match (wfb_gs.sh --channel).
#   WFB_MCS=1        QPSK 1/2, ~13 Mbit/s on air at 20 MHz; with video FEC 8/12 the video
#                    (3 Mbit/s, belly_cam.sh) + tunnel use ~40 % of it. Low MCS = long range.
#   STBC 1, LDPC 1   the 8812EU has 2 antennas on both ends.
#   Tunnel FEC 1/2   every packet sent twice: small, latency-free protection for ssh/HTTP.
#   WFB_TXPOWER=1000 mBm per path (10 dBm, ~13 dBm with both antennas). The driver's default was 16
#                    dBm per path (MCS1) and its thermal_state read 82 C on the bench on 2026-11-21, with
#                    no airflow. 10 dBm still covers a bench walk; raise it (max ~2000) for range tests.
# The card's driver is loaded with wfb-ng's power options (rtw_tx_pwr_by_rate=0
# rtw_tx_pwr_lmt_enable=0); this script reloads it when it is still in Wi-Fi mode, so the Jetson
# has no Wi-Fi client while the link runs. Back to Wi-Fi: sudo bash wifi_mode.sh wifi (stops this).
set -e
[ "$(id -u)" = 0 ] || { echo "run as root"; exit 1; }
[ -f /etc/default/wfb-link ] && . /etc/default/wfb-link
CH=${WFB_CHANNEL:-165}
MCS=${WFB_MCS:-1}
KEY=${WFB_KEY:-/home/neifui/wfb/drone.key}
LINK=${WFB_LINK_ID:-7669}   # any number, the same on both ends (keeps other wfb-ng links apart)
BIN=${WFB_BIN:-/usr/local/bin}
LOG=/run/wfb; mkdir -p $LOG; chmod 755 $LOG
WFB_OPTS="rtw_tx_pwr_by_rate=0 rtw_tx_pwr_lmt_enable=0"
[ -f "$KEY" ] || { echo "no key $KEY (laptop: wfb_keygen; copy drone.key here)"; exit 1; }

nic() {
  for i in /sys/class/net/*; do
    [ "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" = rtl88x2eu ] && { basename "$i"; return 0; }
  done
  return 0
}
wait_nic() { for _ in $(seq 30); do IF=$(nic); [ -n "$IF" ] && return 0; sleep 1; done; echo "no RTL8812EU interface"; exit 1; }

wait_nic
if [ "$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null)" != 0 ]; then
  echo "reloading 8812eu with the wfb-ng power options"
  nmcli dev set "$IF" managed no 2>/dev/null || true
  systemctl stop wifi-watchdog 2>/dev/null || true   # it would reload the card in our gap
  modprobe -r 8812eu || true; sleep 1; modprobe 8812eu $WFB_OPTS
  systemctl start wifi-watchdog 2>/dev/null || true  # leaves a card in wfb mode alone
  wait_nic; sleep 2
fi
nmcli dev set "$IF" managed no 2>/dev/null || true
ip link set "$IF" down
iw dev "$IF" set monitor otherbss
ip link set "$IF" up
iw dev "$IF" set channel "$CH" HT20
TXP=${WFB_TXPOWER:-1000}
iw dev "$IF" set txpower fixed "$TXP" || echo "could not set txpower $TXP mBm"
echo "wfb link on $IF, channel $CH, MCS $MCS, txpower $TXP mBm"

# wfb-ng parses -p/-i with atoi: decimal only (0x20 silently became port 0)
RADIO="-B 20 -G long -S 1 -L 1 -M $MCS -i $LINK"
pids=""
# append mode, so trimming the file below does not leave the writer's offset past its end
run() { name=$1; shift; : > "$LOG/$name.log"; "$@" >> "$LOG/$name.log" 2>&1 & pids="$pids $!"; }
# drone -> laptop video; belly_cam.sh sends RTP to UDP 5602
run video_tx  $BIN/wfb_tx -K "$KEY" -p 0 -u 5602 -k 8 -n 12 $RADIO -l 1000 "$IF"
# tunnel: wfb_tun reads/writes the tun device; to wfb_tx on 5801, from wfb_rx on 5800
run tun_tx    $BIN/wfb_tx -K "$KEY" -p 32 -u 5801 -k 1 -n 2 $RADIO -l 1000 "$IF"
run tun_rx    $BIN/wfb_rx -K "$KEY" -p 160 -i $LINK -c 127.0.0.1 -u 5800 -l 1000 "$IF"
run tun       $BIN/wfb_tun -t wfb-tun -a 10.5.0.2/24 -c 127.0.0.1 -u 5801 -l 5800
# keep the tx logs short: they print a stats line every second (bench_ctl.py reads the tail)
( while sleep 600; do for f in $LOG/*.log; do tail -n 200 "$f" > "$f.tmp" && cat "$f.tmp" > "$f" && rm -f "$f.tmp"; done; done ) &
pids="$pids $!"
trap 'kill $pids 2>/dev/null; exit 0' INT TERM
# any child dying ends the service; systemd restarts it
wait -n
echo "a wfb process exited: $(for p in $pids; do kill -0 $p 2>/dev/null || echo $p; done)"
kill $pids 2>/dev/null || true
exit 1
