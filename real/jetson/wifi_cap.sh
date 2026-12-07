#!/bin/bash
# Cap the Wi-Fi card's traffic ONLY when the RealSense D430 shares the USB 2 (480 Mbit/s) hub.
#
# Why:
#   - On USB 2 (`lsusb -t` 480M), the D430, RTL8812EU Wi-Fi card and FC share one 480 Mbit/s hub.
#     Oversubscribing ~37-43 MB/s starves the camera (2026-11-19: 30 fps camera + 19 MB/s upload =
#     17 s without frames). Capping Wi-Fi at out 64 / in 40 Mbit/s (~13 MB/s) keeps total USB 2 load
#     around ~31 MB/s with small packets (< 512 B: SSH, MAVLink, TCP ACKs) prioritized in class 1:10.
#   - On USB 3 (`lsusb -t` 5000M, default since 2026-12-03), the D430 runs on the Nano's separate
#     SuperSpeed xHCI bus and does NOT share the 480M USB 2 bus with the Wi-Fi card, so `ensure`
#     auto-skips (and removes any leftover) throttling.
#   - Only normal Wi-Fi mode: wfb-ng's rate is set by its own config (docs/jetson.md).
#
#   sudo wifi_cap.sh on|off|status [IF]   (manual on/off lasts until reboot; `on` forces cap even on USB 3)
#   wifi_cap.sh ensure [IF]               (wifi-watchdog runs this every 20 s: applies on 480M USB 2,
#                                          skips/removes on 5000M USB 3 unless forced)
# Rates can be overridden in /etc/default/wifi-cap (UP_MBIT=..., DOWN_MBIT=...).
UP_MBIT=64     # 8 MB/s
DOWN_MBIT=40   # 5 MB/s   -> Wi-Fi <= 13 MB/s, camera 18.4: ~31 of the ~37 MB/s seen clean on USB 2
[ -f /etc/default/wifi-cap ] && . /etc/default/wifi-cap
OFF_FLAG=/run/wifi-cap.off
FORCE_FLAG=/run/wifi-cap.force
CHAIN=WIFI_CAP

nic() {
  for i in /sys/class/net/*; do
    [ "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" = rtl88x2eu ] && { basename "$i"; return 0; }
  done
  return 0
}

d430_speed() {
  # Detect RealSense D430/D435 (8086:0ad* / 8086:0b0*) negotiated USB speed in Mbit/s (5000 vs 480)
  # via `lsusb` + `lsusb -t`, with sysfs `/sys/bus/usb/devices/*/speed` fallback.
  local line bus dev spd d v p
  line=$(lsusb 2>/dev/null | grep -iE '8086:(0ad|0b0)' | head -1 || true)
  if [ -n "$line" ]; then
    bus=$(echo "$line" | awk '{printf "%d", $2}')
    dev=$(echo "$line" | awk '{sub(/:/, "", $4); printf "%d", $4}')
    spd=$(lsusb -t 2>/dev/null | awk -v b="$bus" -v d="$dev" '
      /^\/:  Bus / { sub(/^\/:  Bus /, ""); cur_b = int($1); next }
      cur_b == b && /Dev / {
        for (i = 1; i <= NF; i++) if ($i == "Dev") { cur_d = int($(i+1)); break }
        if (cur_d == d) { sub(/M$/, "", $NF); print $NF; exit }
      }')
    [ -n "$spd" ] && { echo "$spd"; return 0; }
  fi
  for d in ${SYSFS_USB:-/sys/bus/usb/devices}/*; do
    [ -f "$d/idVendor" ] || continue
    v=$(cat "$d/idVendor" 2>/dev/null); p=$(cat "$d/idProduct" 2>/dev/null)
    case "$v:$p" in
      8086:0ad*|8086:0b0*|8086:0AD*|8086:0B0*) cat "$d/speed" 2>/dev/null; return 0 ;;
    esac
  done
  return 1
}

applied() {
  tc qdisc show dev "$IF" 2>/dev/null | grep -q "^qdisc htb 1: root" &&
    iptables -C INPUT -i "$IF" -j $CHAIN 2>/dev/null &&
    iptables -S $CHAIN 2>/dev/null | grep -q hashlimit
}

apply() {
  # out: HTB root, class 1:10 small packets (prio 0), 1:20 the rest (default)
  tc qdisc replace dev "$IF" root handle 1: htb default 20
  tc class replace dev "$IF" parent 1: classid 1:1 htb rate ${UP_MBIT}mbit ceil ${UP_MBIT}mbit quantum 15140
  tc class replace dev "$IF" parent 1:1 classid 1:10 htb rate 8mbit ceil ${UP_MBIT}mbit prio 0 quantum 1514
  tc class replace dev "$IF" parent 1:1 classid 1:20 htb rate $((UP_MBIT - 8))mbit ceil ${UP_MBIT}mbit prio 1 quantum 15140
  # short queues: a big copy must not put seconds of backlog in front of SSH/MAVLink
  tc qdisc replace dev "$IF" parent 1:10 handle 10: pfifo limit 64
  tc qdisc replace dev "$IF" parent 1:20 handle 20: pfifo limit 64
  # IPv4 total length < 512 (bytes 2-3 of the IP header, top 7 bits zero)
  tc filter del dev "$IF" parent 1: 2>/dev/null   # (4.9 refuses to `replace` an existing u32 filter)
  tc filter add dev "$IF" parent 1: protocol ip prio 1 u32 match u16 0x0000 0xfe00 at 2 flowid 1:10
  # in
  iptables -N $CHAIN 2>/dev/null || iptables -F $CHAIN
  iptables -A $CHAIN -p tcp -m length --length 1000:65535 \
    -m hashlimit --hashlimit-name wifi_cap_in --hashlimit-above $((DOWN_MBIT / 8))mb/s \
    --hashlimit-burst $((DOWN_MBIT / 8 + 1))mb -j DROP   # byte mode: burst >= 1 s of the rate
  iptables -C INPUT -i "$IF" -j $CHAIN 2>/dev/null || iptables -I INPUT 1 -i "$IF" -j $CHAIN
  if applied; then echo "wifi cap on $IF: out ${UP_MBIT} Mbit/s, in ${DOWN_MBIT} Mbit/s"
  else echo "wifi cap on $IF: FAILED to apply (see errors above)"; return 1; fi
}

remove() {
  tc qdisc del dev "$IF" root 2>/dev/null || true   # back to the driver's default (mq)
  while iptables -D INPUT -i "$IF" -j $CHAIN 2>/dev/null; do :; done
  iptables -F $CHAIN 2>/dev/null; iptables -X $CHAIN 2>/dev/null || true
  echo "wifi cap off on $IF"
}

CMD=${1:-status}
IF=${2:-$(nic)}
if [ "$CMD" = d430-speed ]; then
  d430_speed || echo "none"
  exit 0
fi
[ -n "$IF" ] || { echo "no RTL8812EU interface"; exit 1; }
[ "$CMD" = status ] || [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
case "$CMD" in
on) rm -f "$OFF_FLAG"; touch "$FORCE_FLAG"; apply ;;
off) rm -f "$FORCE_FLAG"; touch "$OFF_FLAG"; remove ;;
ensure)
  [ -f "$OFF_FLAG" ] && exit 0
  [ "$(iw dev "$IF" info 2>/dev/null | awk '/type/{print $2}')" = monitor ] && exit 0   # wfb
  if [ -f "$FORCE_FLAG" ]; then
    applied || apply
    exit 0
  fi
  spd=$(d430_speed || true)
  if [ -n "$spd" ] && [ "$spd" -ge 5000 ]; then
    if applied; then
      remove
      echo "D430 on USB 3 (${spd}M): USB 2 Wi-Fi cap removed"
    fi
    exit 0
  fi
  if [ -n "$spd" ] && [ "$spd" -le 480 ]; then
    applied || apply
  fi
  ;;
status)
  spd=$(d430_speed || true)
  echo "D430 USB speed: ${spd:-not detected}${spd:+M ($([ "$spd" -ge 5000 ] && echo 'USB 3 -> cap auto-skipped' || echo 'USB 2 -> cap active'))}"
  if [ -f "$OFF_FLAG" ]; then echo "switched off (until reboot or: sudo $0 on)"; fi
  if [ -f "$FORCE_FLAG" ]; then echo "forced on (sudo $0 off to clear)"; fi
  tc qdisc show dev "$IF" | head -1
  tc -s class show dev "$IF" | grep -E "^class|Sent"
  [ "$(id -u)" = 0 ] && iptables -L $CHAIN -v -n -x 2>/dev/null | tail -n +3   # in: packets dropped
  true
  ;;
*) echo "usage: sudo $0 on|off|status|ensure [IF]"; exit 1 ;;
esac
