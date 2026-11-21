#!/bin/bash
# Switch the RTL8812EU card (driver rtl88x2eu, see install_8812eu.sh) between
#   wifi  - normal Wi-Fi: managed mode, NetworkManager joins the saved networks (B4-520 5G, Mikudayo, ...)
#   wfb   - wfb-ng radio: NetworkManager lets go, wfb-ng power options, monitor mode, wfb-link.service
#           started if installed (install_wfb.sh; it does all of this itself at boot)
#   status
# Run on the Jetson:  sudo bash wifi_mode.sh wifi|wfb|status   [--force]
# The module is reloaded on each switch: the wfb-ng power options (flat power per rate, no limit
# table) are load-time parameters and are wrong for normal Wi-Fi.
set -e
MODE=${1:-status}
FORCE=$2
WFB_OPTS="rtw_tx_pwr_by_rate=0 rtw_tx_pwr_lmt_enable=0"
WFB_UNIT=${WFB_UNIT:-wfb-link}   # our wfb-ng link (install_wfb.sh, docs/wfb-field.md)

nic() {
  for i in /sys/class/net/*; do
    [ "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" = rtl88x2eu ] && { basename "$i"; return 0; }
  done
  return 0
}
wait_nic() { for _ in $(seq 20); do IF=$(nic); [ -n "$IF" ] && return; sleep 0.5; done; echo "no RTL8812EU interface"; exit 1; }
reload() { modprobe -r 8812eu 2>/dev/null || true; sleep 1; modprobe 8812eu "$@"; wait_nic; sleep 2; }
wfb_units() { systemctl list-units --all --plain --no-legend 'wifibroadcast*' 'wfb-link*' 2>/dev/null | awk '{print $1}'; }

if [ "$MODE" = status ]; then
  IF=$(nic)
  [ -n "$IF" ] || { echo "RTL8812EU: no interface (lsusb | grep a81a; lsmod | grep 8812eu)"; exit 1; }
  lim=$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null)
  echo "interface $IF, type $(iw dev "$IF" info | awk '/type/{print $2}'), power options: $([ "$lim" = 0 ] && echo wfb || echo normal)"
  nmcli -f GENERAL.STATE,GENERAL.CONNECTION dev show "$IF" 2>/dev/null || true
  ip -br a show "$IF"; iw dev "$IF" link 2>/dev/null | head -3
  for u in $(wfb_units); do echo "$u: $(systemctl is-active "$u")"; done
  exit 0
fi

[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
modinfo 8812eu >/dev/null 2>&1 || { echo "driver not installed: sudo bash $(dirname "$0")/install_8812eu.sh"; exit 1; }
IF=$(nic)

# the watchdog (install_8812eu.sh) would reload the driver in the gap of our own reload; pause it,
# it comes back on exit and leaves wfb mode alone
systemctl stop wifi-watchdog 2>/dev/null || true
trap 'systemctl start wifi-watchdog 2>/dev/null || true' EXIT

case "$MODE" in
wifi)
  for u in $(wfb_units); do systemctl stop "$u" || true; done
  reload
  ip link set "$IF" down
  iw dev "$IF" set type managed
  ip link set "$IF" up
  iw reg set VN || true
  nmcli dev set "$IF" managed yes
  sleep 3
  for _ in 1 2 3; do nmcli dev wifi rescan ifname "$IF" 2>/dev/null && break; sleep 3; done
  sleep 5
  nmcli dev connect "$IF" || echo "no saved network in range (the watchdog keeps trying): nmcli dev wifi list; nmcli dev wifi connect <SSID> --ask"
  [ -x /usr/local/sbin/wifi_cap.sh ] && /usr/local/sbin/wifi_cap.sh ensure "$IF"
  sleep 3
  ip -br a show "$IF"; iw dev "$IF" link | head -4
  ;;
wfb)
  # do not cut the branch we sit on: refuse if this ssh session comes in over this card
  if [ -n "$IF" ] && [ -z "$FORCE" ] && [ -n "$SSH_CONNECTION" ]; then
    myip=$(echo "$SSH_CONNECTION" | awk '{print $3}')
    if ip -4 -o addr show "$IF" | grep -qw "$myip"; then
      echo "this ssh session runs over $IF ($myip): switching drops it. Use the USB cable, or add --force"; exit 1
    fi
  fi
  [ -n "$IF" ] && nmcli dev set "$IF" managed no 2>/dev/null || true
  reload $WFB_OPTS
  nmcli dev set "$IF" managed no 2>/dev/null || true
  ip link set "$IF" down
  iw dev "$IF" set monitor otherbss
  ip link set "$IF" up
  if systemctl cat "$WFB_UNIT" >/dev/null 2>&1; then systemctl start "$WFB_UNIT"
  else echo "monitor mode ready on $IF ($WFB_UNIT not installed: start wfb-ng yourself, WFB_NICS=$IF)"; fi
  iw dev "$IF" info | grep -E "Interface|type"
  ;;
*) echo "usage: sudo bash $0 wifi|wfb|status [--force]"; exit 1 ;;
esac
