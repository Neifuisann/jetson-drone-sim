#!/bin/bash
# Cap the Wi-Fi card's traffic so the RealSense keeps its USB bandwidth.
#
# On the Nano the D430, this Wi-Fi card (RTL8812EU) and the FC all sit behind one USB 2 hub
# (480 Mbit/s). When the bus is oversubscribed the camera loses and Wi-Fi does not (2026-11-19:
# 30 fps camera + 19 MB/s Wi-Fi upload = 17 s without frames). The camera needs 18.4 MB/s
# (640x480 @ 15, IR pair + depth); camera + 19 MB/s of Wi-Fi was tested clean, ~43 MB/s in total failed. This keeps Wi-Fi
# well below that, whatever is copied over it:
#   out  (Jetson -> network)  $UP_MBIT  Mbit/s, HTB; small packets (< 512 B: SSH keystrokes,
#                              MAVLink, pings, TCP ACKs) in their own class first, so the link
#                              stays responsive while a big copy fills the rest
#   in   (network -> Jetson)  $DOWN_MBIT Mbit/s, iptables byte-rate limit on big TCP segments
#                              (>= 1000 B; this kernel has no ingress qdisc/policer): the packets
#                              above the rate are dropped and the sender's TCP slows down to it
# Only normal Wi-Fi mode: wfb-ng's rate is set by its own config (docs/jetson.md).
#
#   sudo wifi_cap.sh on|off|status [IF]   (off lasts until reboot or `on`: flag in /run)
#   wifi_cap.sh ensure [IF]               (wifi-watchdog runs this every 20 s: puts it back after a
#                                          driver reload/reconnect unless switched off)
# Rates can be overridden in /etc/default/wifi-cap (UP_MBIT=..., DOWN_MBIT=...).
UP_MBIT=64     # 8 MB/s
DOWN_MBIT=40   # 5 MB/s   -> Wi-Fi <= 13 MB/s, camera 18.4: ~31 of the ~37 MB/s seen clean
[ -f /etc/default/wifi-cap ] && . /etc/default/wifi-cap
OFF_FLAG=/run/wifi-cap.off
CHAIN=WIFI_CAP

nic() {
  for i in /sys/class/net/*; do
    [ "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" = rtl88x2eu ] && { basename "$i"; return 0; }
  done
  return 0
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
[ -n "$IF" ] || { echo "no RTL8812EU interface"; exit 1; }
[ "$CMD" = status ] || [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
case "$CMD" in
on) rm -f $OFF_FLAG; apply ;;
off) touch $OFF_FLAG; remove ;;
ensure)
  [ -f $OFF_FLAG ] && exit 0
  [ "$(iw dev "$IF" info 2>/dev/null | awk '/type/{print $2}')" = monitor ] && exit 0   # wfb
  applied || apply
  ;;
status)
  if [ -f $OFF_FLAG ]; then echo "switched off (until reboot or: sudo $0 on)"; fi
  tc qdisc show dev "$IF" | head -1
  tc -s class show dev "$IF" | grep -E "^class|Sent"
  [ "$(id -u)" = 0 ] && iptables -L $CHAIN -v -n -x 2>/dev/null | tail -n +3   # in: packets dropped
  true
  ;;
*) echo "usage: sudo $0 on|off|status|ensure [IF]"; exit 1 ;;
esac
