#!/bin/bash
# Keep the RTL8812EU (driver rtl88x2eu) on Wi-Fi, headless. Runs as root from wifi-watchdog.service
# (installed by install_8812eu.sh). Every $PERIOD s:
#   - wfb mode (card unmanaged by NetworkManager, or loaded with the wfb-ng power options): do nothing
#   - card on USB but no interface: load the driver; still none after a reload: re-authorize the USB device
#   - interface disconnected: `nmcli dev connect` it. This is the part NetworkManager will not do by
#     itself: an association timeout (weak signal, hotspot off) is taken for a wrong password
#     ("no-secrets") and that profile stays blocked until someone activates it by hand (seen
#     2026-11-18 with Mikudayo at 9 %). A manual `nmcli dev disconnect` is undone too: stop the
#     service to keep the card down (sudo systemctl stop wifi-watchdog).
#   - Wi-Fi mode: keep the rate cap (wifi_cap.sh) on the interface, so the camera keeps its USB share
#   - disconnected and the scan list empty for $STUCK checks in a row: the chip hangs (USB Realtek
#     cards do that), reload the driver.
# Logs to the journal: journalctl -u wifi-watchdog
PERIOD=${PERIOD:-20}
STUCK=${STUCK:-6}            # 6 x 20 s = 2 min of empty scans
USBID=0bda:a81a
log() { echo "$*"; }

nic() {
  for i in /sys/class/net/*; do
    [ "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" = rtl88x2eu ] && { basename "$i"; return 0; }
  done
  return 0
}
usb_dev() {   # sysfs dir of the card, e.g. /sys/bus/usb/devices/1-2.1
  for d in /sys/bus/usb/devices/*; do
    [ -f "$d/idVendor" ] && [ "$(cat "$d/idVendor"):$(cat "$d/idProduct")" = "$USBID" ] && { echo "$d"; return 0; }
  done
  return 0
}
reload() { log "reloading 8812eu ($1)"; modprobe -r 8812eu; sleep 2; modprobe 8812eu; sleep 8; }

empty=0; missing=0; down=0
while true; do
  sleep "$PERIOD"
  IF=$(nic)
  if [ -z "$IF" ]; then
    dev=$(usb_dev)
    [ -z "$dev" ] && { missing=0; continue; }          # card not plugged in
    missing=$((missing + 1))
    if ! lsmod | grep -q '^8812eu '; then log "card on USB, driver not loaded"; modprobe 8812eu; sleep 8
    elif [ $missing -eq 2 ]; then reload "card on USB, no interface"
    elif [ $missing -ge 4 ]; then
      log "still no interface: re-authorizing USB $(basename "$dev")"
      echo 0 > "$dev/authorized"; sleep 2; echo 1 > "$dev/authorized"; sleep 8; missing=0
    fi
    continue
  fi
  missing=0
  [ "$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null)" = 0 ] && continue   # wfb mode
  # Wi-Fi rate cap (wifi_cap.sh): back on after a driver reload, unless switched off
  [ -x /usr/local/sbin/wifi_cap.sh ] && /usr/local/sbin/wifi_cap.sh ensure "$IF" | sed 's/^/cap: /'
  # NetworkManager device state: 10 unmanaged, 20 unavailable, 30 disconnected, 40-90 activating,
  # 100 connected, 110 deactivating, 120 failed
  code=$(nmcli -g GENERAL.STATE dev show "$IF" 2>/dev/null | cut -d' ' -f1)
  case "$code" in
    100) empty=0; down=0; continue ;;
    40|50|60|70|80|90|110) continue ;;
    10) [ "$(iw dev "$IF" info | awk '/type/{print $2}')" = monitor ] && continue   # wfb by hand
        log "$IF unmanaged outside wfb mode: handing it to NetworkManager"; nmcli dev set "$IF" managed yes; continue ;;
    20) log "$IF unavailable: Wi-Fi radio on"; nmcli radio wifi on ;;
  esac
  down=$((down + 1))
  aps=$(nmcli -t -f SSID dev wifi list ifname "$IF" --rescan yes 2>/dev/null | wc -l)
  if [ "$aps" -eq 0 ]; then
    empty=$((empty + 1))
    [ $empty -ge $STUCK ] && { reload "no access points seen for $((empty * PERIOD)) s"; empty=0; }
    continue
  fi
  empty=0
  # say it once a minute, not every check
  [ $((down % 3)) -eq 1 ] && log "$IF state $code ($aps APs in view): connecting"
  nmcli -w 40 dev connect "$IF" >/dev/null 2>&1 && log "$IF connected: $(nmcli -g GENERAL.CONNECTION dev show "$IF")"
done
