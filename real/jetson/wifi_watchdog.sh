#!/bin/bash
# Keep the RTL8812EU (driver rtl88x2eu) connected to DroneLink5G (or fallback Wi-Fi), headless.
# Runs as root from wifi-watchdog.service (installed by install_8812eu.sh / wifi_mode.sh).
#
# Adaptive cadence (updated 2026-12-05 for zero-touch flight readiness):
#   - FAST_PERIOD (5 s) while disconnected or while parked on a lower-priority fallback network so
#     booting before the laptop or any mid-flight drop recovers in ~5 s.
#   - PERIOD (20 s) while connected to DroneLink5G.
#   - wfb mode (/etc/drone-wifi.mode = wfb, card in monitor mode, or loaded with wfb-ng power options):
#     do nothing (never reload 8812eu without wfb power options during a wfb link drop/re-enum).
#   - Wi-Fi mode: enforce `iw dev wlan0 set power_save off` and run `wifi_cap.sh ensure` (caps only on
#     480M USB 2; auto-skipped/removed on 5000M USB 3).
#   - Disconnected: when DroneLink5G is saved & visible, run `nmcli -w 15 con up DroneLink5G ifname $IF`
#     FIRST (clears NM 1.10's "no-secrets" block after an association timeout) before falling back to
#     `nmcli -w 25 dev connect $IF`.
#   - Connected to a fallback network (e.g. Mikudayo / lab Wi-Fi) while `drone-ros-vio` is NOT running:
#     if DroneLink5G appears in scan, automatically switch onto DroneLink5G!
#   - Disconnected with 0 APs in scan for STUCK checks (~2 min): reload 8812eu / re-authorize USB.
#   - AP mode (/etc/drone-wifi.mode = ap, wifi_mode.sh ap, since 2026-12-09): the Jetson hosts DroneJetson5G.
#     No scans, no roaming: every 20 s check the AP is up and bring it back if not (5 s while down);
#     after 6 failed tries in a row (~1 min) reload the driver.
# Logs to the journal: journalctl -u wifi-watchdog
DIR=$(cd "$(dirname "$0")" && pwd)
FAST_PERIOD=${FAST_PERIOD:-5}
PERIOD=${PERIOD:-20}
STUCK=${STUCK:-24}           # 24 x 5 s = 2 min of empty scans before reloading driver
PREF_SSID=${PREF_SSID:-DroneLink5G}
USBID=0bda:a81a
AP_CON=${AP_CON:-DroneJetson5G}
MODE_FILE=/etc/drone-wifi.mode
log() { echo "$*"; }

sleep_pid=""
trap '[ -n "$sleep_pid" ] && kill "$sleep_pid" 2>/dev/null || true; exit 0' INT TERM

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
usb_dev() {   # sysfs dir of the card, e.g. /sys/bus/usb/devices/1-2.1
  local d vid pid
  for d in /sys/bus/usb/devices/*; do
    if [ ! -f "$d/idVendor" ] || [ ! -f "$d/idProduct" ]; then
      continue
    fi
    vid=$(cat "$d/idVendor" 2>/dev/null || true)
    pid=$(cat "$d/idProduct" 2>/dev/null || true)
    [ "$vid:$pid" = "$USBID" ] && { echo "$d"; return 0; }
  done
  return 0
}
reload() {
  log "reloading 8812eu ($1)"
  modprobe -r 8812eu 2>/dev/null || true
  sleep 2
  modprobe 8812eu || log "modprobe 8812eu failed"
  sleep 6
}
vio_running() { [ "$(docker inspect -f '{{.State.Running}}' drone-ros-vio 2>/dev/null)" = true ]; }
have_pref_profile() { nmcli -t -f NAME con show 2>/dev/null | grep -Fxq "$PREF_SSID"; }

empty=0; missing=0; down=0; ap_fail=0
next_sleep=3
while true; do
  sleep "$next_sleep" & sleep_pid=$!; wait $!
  sleep_pid=""
  next_sleep=$FAST_PERIOD
  # Check persisted wfb mode BEFORE driver reload so a transient USB reset in wfb mode never loads Wi-Fi options
  if [ "$(cat "$MODE_FILE" 2>/dev/null)" = wfb ]; then
    missing=0
    next_sleep=$PERIOD
    continue
  fi
  IF=$(nic)
  if [ -z "$IF" ]; then
    dev=$(usb_dev)
    [ -z "$dev" ] && { missing=0; next_sleep=$PERIOD; continue; }   # card not plugged in
    missing=$((missing + 1))
    if ! lsmod | grep -q '^8812eu '; then
      log "card on USB, driver not loaded"
      modprobe 8812eu || log "modprobe 8812eu failed"
      sleep 6
    elif [ "$missing" -eq 2 ]; then
      reload "card on USB, no interface"
    elif [ "$missing" -ge 4 ]; then
      if [ -w "$dev/authorized" ]; then
        log "still no interface: re-authorizing USB $(basename "$dev")"
        echo 0 > "$dev/authorized" 2>/dev/null || true
        sleep 2
        echo 1 > "$dev/authorized" 2>/dev/null || true
        sleep 6
      fi
      missing=0
    fi
    continue
  fi
  missing=0
  if [ "$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null)" = 0 ] ||
     [ "$(iw dev "$IF" info 2>/dev/null | awk '/type/{print $2}')" = monitor ]; then
    next_sleep=$PERIOD
    continue   # wfb mode
  fi
  # Keep 802.11 power save OFF in Wi-Fi mode (NM reconnects can re-enable it)
  if iw dev "$IF" get power_save 2>/dev/null | grep -qi "on$"; then
    log "$IF power_save was on: disabling"
    iw dev "$IF" set power_save off 2>/dev/null || true
  fi
  # Wi-Fi rate cap (wifi_cap.sh): applies only on 480M USB 2, auto-skipped/removed on 5000M USB 3
  CAP_BIN="/usr/local/sbin/wifi_cap.sh"; [ -x "$DIR/wifi_cap.sh" ] && CAP_BIN="$DIR/wifi_cap.sh"
  [ -x "$CAP_BIN" ] && "$CAP_BIN" ensure "$IF" | sed 's/^/cap: /'
  if [ "$(cat "$MODE_FILE" 2>/dev/null)" = ap ]; then
    code=$(nmcli -g GENERAL.STATE dev show "$IF" 2>/dev/null | cut -d' ' -f1)
    if [ "$code" = 10 ]; then
      log "$IF unmanaged in AP mode: handing it to NetworkManager"
      nmcli dev set "$IF" managed yes 2>/dev/null || true
      continue
    fi
    if [ "$code" = 100 ] && [ "$(nmcli -g GENERAL.CONNECTION dev show "$IF" 2>/dev/null)" = "$AP_CON" ] &&
       iw dev "$IF" info 2>/dev/null | grep -q "type AP"; then
      ap_fail=0; next_sleep=$PERIOD; continue
    fi
    case "$code" in 40|50|60|70|80|90|110) continue ;; esac
    ap_fail=$((ap_fail + 1))
    log "$IF AP $AP_CON not up (state $code, try $ap_fail): starting it"
    nmcli radio wifi on 2>/dev/null || true
    if nmcli -w 20 con up "$AP_CON" ifname "$IF" >/dev/null 2>&1; then
      iw dev "$IF" set power_save off 2>/dev/null || true
      log "$IF AP $AP_CON up ($(ip -4 -br a show "$IF" 2>/dev/null | awk '{print $3}'))"; ap_fail=0
    elif [ "$ap_fail" -ge 6 ]; then
      reload "AP $AP_CON would not start"; ap_fail=0
    fi
    continue
  fi
  # NetworkManager device state: 10 unmanaged, 20 unavailable, 30 disconnected, 40-90 activating,
  # 100 connected, 110 deactivating, 120 failed
  code=$(nmcli -g GENERAL.STATE dev show "$IF" 2>/dev/null | cut -d' ' -f1)
  case "$code" in
    100)
      empty=0; down=0
      cur_con=$(nmcli -g GENERAL.CONNECTION dev show "$IF" 2>/dev/null || true)
      if [ "$cur_con" = "$PREF_SSID" ]; then
        next_sleep=$PERIOD
        continue
      fi
      # Connected to a lower-priority network (e.g. Mikudayo / lab Wi-Fi): roam onto DroneLink5G if visible & VIO idle
      if have_pref_profile && ! vio_running; then
        if nmcli -t -f SSID dev wifi list ifname "$IF" --rescan yes 2>/dev/null | grep -Fxq "$PREF_SSID"; then
          log "$IF on '$cur_con', $PREF_SSID visible (VIO idle): switching to $PREF_SSID"
          if nmcli -w 15 con up "$PREF_SSID" ifname "$IF" >/dev/null 2>&1; then
            iw dev "$IF" set power_save off 2>/dev/null || true
            log "$IF switched to $PREF_SSID ($(ip -4 -br a show "$IF" 2>/dev/null | awk '{print $3}'))"
            next_sleep=$PERIOD
          fi
        fi
      else
        next_sleep=$PERIOD
      fi
      continue
      ;;
    40|50|60|70|80|90|110) continue ;;
    10) log "$IF unmanaged outside wfb mode: handing it to NetworkManager"; nmcli dev set "$IF" managed yes 2>/dev/null || true; continue ;;
    20) log "$IF unavailable: Wi-Fi radio on"; nmcli radio wifi on 2>/dev/null || true ;;
  esac
  down=$((down + 1))
  scan_ssids=$(nmcli -t -f SSID dev wifi list ifname "$IF" --rescan yes 2>/dev/null || true)
  aps=$(printf '%s\n' "$scan_ssids" | sed '/^$/d' | wc -l)
  if [ "$aps" -eq 0 ]; then
    empty=$((empty + 1))
    [ "$empty" -ge "$STUCK" ] && { reload "no access points seen for $((empty * FAST_PERIOD)) s"; empty=0; }
    continue
  fi
  empty=0
  [ $((down % 6)) -eq 1 ] && log "$IF state $code ($aps APs in view): connecting"
  connected=0
  if have_pref_profile && printf '%s\n' "$scan_ssids" | grep -Fxq "$PREF_SSID"; then
    if nmcli -w 15 con up "$PREF_SSID" ifname "$IF" >/dev/null 2>&1; then
      connected=1
    fi
  fi
  if [ "$connected" = 0 ] && nmcli -w 25 dev connect "$IF" >/dev/null 2>&1; then
    connected=1
  fi
  if [ "$connected" = 1 ]; then
    iw dev "$IF" set power_save off 2>/dev/null || true
    log "$IF connected: $(nmcli -g GENERAL.CONNECTION dev show "$IF" 2>/dev/null) ($(iw dev "$IF" get power_save 2>/dev/null))"
  fi
done
