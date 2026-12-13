#!/bin/bash
# Switch the RTL8812EU card (driver rtl88x2eu, see install_8812eu.sh) between
#   wifi                - persistent default Wi-Fi client mode: disables wfb-link at boot, writes clean
#                         managed-mode /etc/modprobe.d/8812eu.conf, sets 802.11 power save OFF, prioritizes
#                         DroneLink5G (priority 100, infinite retries), runs USB-3-aware wifi_cap.sh, and
#                         enables/restarts wifi-watchdog.service.
#   join [SSID] [PSK]   - same as wifi + creates/updates high-priority (100) WPA2-CCMP profile (default
#                         SSID DroneLink5G; PSK from the argument, else $JOIN_PSK, else DRONELINK_PSK in a
#                         git-ignored wifi.env next to this script or in real/ - see real/wifi.env.example) with infinite autoconnect/auth retries & powersave=2,
#                         waits for NM readiness, connects wlan0, and enables wifi-watchdog.service.
#   ap [PSK] [--channel N] [--try SEC] [--force]
#                       - the Jetson IS the access point (since 2026-12-09, docs/wfb-field.md): 5 GHz AP
#                         DroneJetson5G on 10.43.0.1/24 (NetworkManager shared mode = DHCP for the laptop/phone),
#                         channel 149, autoconnect priority 200 so it comes back at every boot with no laptop
#                         around. Needs the driver built with CONFIG_AP_MODE=y (install_8812eu.sh; the
#                         svpcom build ships with AP mode off). --try SEC: if no station has joined after SEC
#                         seconds, go back to client mode (wifi) by itself, for a first switch over Wi-Fi.
#   wfb   [--force]     - wfb-ng radio: NetworkManager lets go, wfb-ng power options, monitor mode,
#                         wfb-link.service enabled & started if installed (install_wfb.sh).
#   status
# The chosen mode is kept in /etc/drone-wifi.mode (ap | client | wfb) for wifi_watchdog.sh.
# Run on the Jetson:  sudo bash wifi_mode.sh wifi | join [SSID] [PSK] | ap [PSK] [opts] | wfb [--force] | status
#
# Why the Jetson is the AP (2026-12-09): the network then lives on the drone and comes up at boot without
# the laptop; any laptop or phone can join. Why these defaults:
#   10.43.0.1/24  fixed Jetson address; not 10.42.0.x, which the laptop's own NM shared links (laptop AP,
#                 Pi Ethernet) use, so the two never collide on the laptop.
#   channel 149   non-DFS in VN (5735-5835 MHz, 30 dBm limit), so the AP starts at once (no 60 s radar
#                 wait) and never has to leave the channel. 165 is 20 MHz only. AP_CHANNEL overrides.
#   power_save off, pmf off   same as the laptop AP that measured 1-4 ms RTT on 2026-12-05.
set -e
DIR=$(cd "$(dirname "$0")" && pwd)
MODE=${1:-status}
FORCE=$2
WFB_OPTS="rtw_tx_pwr_by_rate=0 rtw_tx_pwr_lmt_enable=0"
MODPROBE_CONF=/etc/modprobe.d/8812eu.conf
MODPROBE_LINE="options 8812eu rtw_regd_src=1 rtw_power_mgnt=0 rtw_ips_mode=0 rtw_enusbss=0 rtw_tx_pwr_by_rate=1 rtw_tx_pwr_lmt_enable=1"
WFB_UNIT=${WFB_UNIT:-wfb-link}   # our wfb-ng link (install_wfb.sh, docs/wfb-field.md)
AP_CON=${AP_CON:-DroneJetson5G}  # NM profile name = SSID of the Jetson's own AP
AP_CIDR=${AP_CIDR:-10.43.0.1/24}
AP_CHANNEL=${AP_CHANNEL:-149}
MODE_FILE=/etc/drone-wifi.mode
set_mode() { echo "$1" > "$MODE_FILE"; }
# client modes must not fall back into AP mode at the next boot
ap_profile_off() {
  nmcli -t -f NAME con show 2>/dev/null | grep -Fxq "$AP_CON" || return 0
  nmcli con modify "$AP_CON" connection.autoconnect no 2>/dev/null || true
  nmcli con down "$AP_CON" >/dev/null 2>&1 || true
}
ap_capable() { iw list 2>/dev/null | sed -n '/Supported interface modes/,/Band/p' | grep -q '\* AP$'; }

nic() {
  for i in /sys/class/net/*; do
    [ "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" = rtl88x2eu ] && { basename "$i"; return 0; }
  done
  return 0
}
wait_nic() { for _ in $(seq 20); do IF=$(nic); [ -n "$IF" ] && return; sleep 0.5; done; echo "no RTL8812EU interface"; exit 1; }
reload() { modprobe -r 8812eu 2>/dev/null || true; sleep 1; modprobe 8812eu "$@"; wait_nic; sleep 2; }
wfb_units() { systemctl list-units --all --plain --no-legend 'wifibroadcast*' 'wfb-link*' 2>/dev/null | awk '{print $1}'; }

ensure_modprobe_conf() {
  if [ "$(cat "$MODPROBE_CONF" 2>/dev/null)" != "$MODPROBE_LINE" ]; then
    echo "$MODPROBE_LINE" > "$MODPROBE_CONF"
  fi
}

ensure_watchdog_unit() {
  if [ ! -f /etc/systemd/system/wifi-watchdog.service ] && [ -x /usr/local/sbin/wifi_watchdog.sh ]; then
    cat > /etc/systemd/system/wifi-watchdog.service <<'EOF'
[Unit]
Description=Keep the RTL8812EU on Wi-Fi (reconnect, recover a hung card)
After=NetworkManager.service
Wants=NetworkManager.service

[Service]
ExecStart=/usr/local/sbin/wifi_watchdog.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
  fi
}

tune_saved_wifi_profiles() {
  local target_con=${1:-DroneLink5G}
  nmcli -t -f NAME,TYPE con show 2>/dev/null | awk -F: '$2=="802-11-wireless"{print $1}' | while read -r c; do
    nmcli con modify "$c" connection.autoconnect yes connection.autoconnect-retries 0 2>/dev/null || true
    nmcli con modify "$c" connection.auth-retries 0 2>/dev/null || true
    nmcli con modify "$c" 802-11-wireless.powersave 2 2>/dev/null || true
    if [ "$c" = "$target_con" ]; then
      nmcli con modify "$c" connection.autoconnect-priority 100 2>/dev/null || true
    fi
  done
}

wait_nm_ready() {
  # Wait for NM 1.10 on L4T 18.04 to move $IF out of unmanaged (10) / unavailable (20) -> >= 30
  local st_code
  for _ in $(seq 15); do
    st_code=$(nmcli -g GENERAL.STATE dev show "$IF" 2>/dev/null | cut -d' ' -f1)
    [ "${st_code:-0}" -ge 30 ] 2>/dev/null && return 0
    [ "$st_code" = 20 ] && nmcli radio wifi on 2>/dev/null || true
    sleep 1
  done
  return 0
}

apply_cap_and_belly() {
  local CAP_BIN="/usr/local/sbin/wifi_cap.sh"
  [ -x "$DIR/wifi_cap.sh" ] && CAP_BIN="$DIR/wifi_cap.sh"
  [ -x "$CAP_BIN" ] && "$CAP_BIN" ensure "$IF"
  systemctl is-active -q belly-cam 2>/dev/null && systemctl restart belly-cam || true
}

if [ "$MODE" = status ]; then
  IF=$(nic)
  [ -n "$IF" ] || { echo "RTL8812EU: no interface (lsusb | grep a81a; lsmod | grep 8812eu)"; exit 1; }
  lim=$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null)
  echo "interface $IF, type $(iw dev "$IF" info | awk '/type/{print $2}'), $(iw dev "$IF" get power_save 2>/dev/null || echo 'power_save ?'), power options: $([ "$lim" = 0 ] && echo wfb || echo normal)"
  nmcli -f GENERAL.STATE,GENERAL.CONNECTION dev show "$IF" 2>/dev/null || true
  ip -br a show "$IF"; iw dev "$IF" link 2>/dev/null | head -3
  echo "mode file: $(cat "$MODE_FILE" 2>/dev/null || echo 'none (client)'), AP mode in driver: $(ap_capable && echo yes || echo no)"
  [ "$(iw dev "$IF" info 2>/dev/null | awk '/type/{print $2}')" = AP ] && iw dev "$IF" station dump 2>/dev/null | grep -E "^Station|signal:|tx bitrate:"
  echo "wifi-watchdog: $(systemctl is-active wifi-watchdog 2>/dev/null || echo inactive)"
  for u in $(wfb_units); do echo "$u: $(systemctl is-active "$u") ($(systemctl is-enabled "$u" 2>/dev/null || echo disabled))"; done
  exit 0
fi

[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
modinfo 8812eu >/dev/null 2>&1 || { echo "driver not installed: sudo bash $DIR/install_8812eu.sh"; exit 1; }
# Keep /usr/local/sbin copies in sync when wifi_mode.sh runs from ~/drone_ws/scripts after sync.sh
for s in wifi_cap.sh wifi_watchdog.sh; do
  if [ -f "$DIR/$s" ] && [ "$DIR/$s" != "/usr/local/sbin/$s" ]; then
    install -m 755 "$DIR/$s" "/usr/local/sbin/$s"
    chmod +x "/usr/local/sbin/$s"
  fi
done
ensure_watchdog_unit
IF=$(nic)

# Pause watchdog during reload/profile setup; EXIT trap re-starts it cleanly
systemctl stop wifi-watchdog 2>/dev/null || true
trap 'systemctl start wifi-watchdog 2>/dev/null || true' EXIT

case "$MODE" in
wifi)
  ensure_modprobe_conf
  set_mode client
  ap_profile_off
  systemctl disable --now "$WFB_UNIT" 2>/dev/null || true
  for u in $(wfb_units); do systemctl stop "$u" || true; done
  reload
  ip link set "$IF" down
  iw dev "$IF" set type managed
  ip link set "$IF" up
  iw reg set VN || true
  iw dev "$IF" set power_save off 2>/dev/null || true
  nmcli radio wifi on 2>/dev/null || true
  nmcli dev set "$IF" managed yes
  tune_saved_wifi_profiles "DroneLink5G"
  wait_nm_ready
  for _ in 1 2 3; do nmcli dev wifi rescan ifname "$IF" 2>/dev/null && break; sleep 2; done
  sleep 3
  if nmcli -t -f NAME con show 2>/dev/null | grep -Fxq "DroneLink5G" &&
     nmcli -t -f SSID dev wifi list ifname "$IF" 2>/dev/null | grep -Fxq "DroneLink5G"; then
    nmcli -w 20 con up "DroneLink5G" ifname "$IF" 2>/dev/null || nmcli -w 20 dev connect "$IF" || true
  else
    nmcli -w 20 dev connect "$IF" || echo "no saved network in range yet (wifi-watchdog will keep retrying every 5 s)"
  fi
  iw dev "$IF" set power_save off 2>/dev/null || true
  apply_cap_and_belly
  trap - EXIT
  systemctl enable --now wifi-watchdog 2>/dev/null || true
  systemctl restart wifi-watchdog 2>/dev/null || true
  sleep 1
  ip -br a show "$IF"; iw dev "$IF" get power_save 2>/dev/null || true; iw dev "$IF" link | head -4
  ;;

join)
  JOIN_SSID=${2:-DroneLink5G}
  # The password is never in git: argument 3 (wifi_ap.sh jetson-join passes it), else $JOIN_PSK,
  # else DRONELINK_PSK from wifi.env (~/drone_ws/scripts/wifi.env on the Jetson, real/wifi.env in the repo).
  for f in "$DIR/wifi.env" "$DIR/../wifi.env"; do [ -f "$f" ] && { . "$f"; break; }; done
  JOIN_PSK=${3:-${JOIN_PSK:-${DRONELINK_PSK:-}}}
  [ -n "$JOIN_PSK" ] || { echo "no Wi-Fi password: pass it as argument 3 or put DRONELINK_PSK in $DIR/wifi.env (see real/wifi.env.example)"; exit 1; }
  ensure_modprobe_conf
  set_mode client
  ap_profile_off
  systemctl disable --now "$WFB_UNIT" 2>/dev/null || true
  for u in $(wfb_units); do systemctl stop "$u" || true; done
  if [ -z "$IF" ] || [ "$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null)" = 0 ] || \
     [ "$(iw dev "$IF" info 2>/dev/null | awk '/type/{print $2}')" = monitor ]; then
    reload
    ip link set "$IF" down
    iw dev "$IF" set type managed
    ip link set "$IF" up
  else
    ip link set "$IF" up
  fi
  iw reg set VN || true
  iw dev "$IF" set power_save off 2>/dev/null || true
  nmcli radio wifi on 2>/dev/null || true
  nmcli dev set "$IF" managed yes
  wait_nm_ready
  for _ in 1 2 3 4; do
    nmcli dev wifi rescan ifname "$IF" 2>/dev/null || true
    sleep 2
    nmcli -t -f SSID dev wifi list ifname "$IF" 2>/dev/null | grep -Fxq "$JOIN_SSID" && break
  done
  nmcli con delete "$JOIN_SSID" 2>/dev/null || true
  nmcli con add type wifi ifname "*" con-name "$JOIN_SSID" ssid "$JOIN_SSID" >/dev/null
  nmcli con modify "$JOIN_SSID" \
    connection.interface-name "" \
    802-11-wireless.mac-address "" \
    802-11-wireless.band "" \
    connection.autoconnect yes \
    connection.autoconnect-priority 100 \
    connection.autoconnect-retries 0 \
    802-11-wireless-security.key-mgmt wpa-psk \
    802-11-wireless-security.proto rsn \
    802-11-wireless-security.pairwise ccmp \
    802-11-wireless-security.group ccmp \
    802-11-wireless-security.psk "$JOIN_PSK"
  nmcli con modify "$JOIN_SSID" connection.auth-retries 0 2>/dev/null || true
  nmcli con modify "$JOIN_SSID" 802-11-wireless.powersave 2 2>/dev/null || true
  tune_saved_wifi_profiles "$JOIN_SSID"
  if ! nmcli -w 25 con up "$JOIN_SSID" ifname "$IF" 2>/dev/null; then
    # autoconnect=yes (priority 100) may already be bringing it up as NM finishes probing $IF
    sleep 4
    iw dev "$IF" link 2>/dev/null | grep -q "Connected to" || nmcli -w 20 con up "$JOIN_SSID" ifname "$IF" 2>/dev/null || \
      nmcli -w 20 dev connect "$IF" 2>/dev/null || true
  fi
  for _ in $(seq 12); do
    ip -4 -o addr show "$IF" 2>/dev/null | grep -q 'inet ' && break
    sleep 1
  done
  iw dev "$IF" set power_save off 2>/dev/null || true
  apply_cap_and_belly
  trap - EXIT
  systemctl enable --now wifi-watchdog 2>/dev/null || true
  systemctl restart wifi-watchdog 2>/dev/null || true
  ip -4 -br a show "$IF"
  iw dev "$IF" get power_save 2>/dev/null || true
  iw dev "$IF" link | head -5
  if ! ip -4 -o addr show "$IF" 2>/dev/null | grep -q 'inet '; then
    echo "ERROR: $IF did not obtain an IPv4 lease on $JOIN_SSID (wifi-watchdog will keep retrying every 5 s)"
    exit 1
  fi
  ;;

ap)
  shift
  AP_PSK_ARG=""; TRY=0; FORCE=""
  while [ $# -gt 0 ]; do
    case "$1" in
    --channel) AP_CHANNEL=$2; shift 2 ;;
    --try) TRY=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    *) AP_PSK_ARG=$1; shift ;;
    esac
  done
  for f in "$DIR/wifi.env" "$DIR/../wifi.env"; do [ -f "$f" ] && { . "$f"; break; }; done
  AP_PSK=${AP_PSK_ARG:-${AP_PSK:-${DRONELINK_PSK:-}}}
  [ -n "$AP_PSK" ] || { echo "no Wi-Fi password: pass it as an argument or put DRONELINK_PSK in $DIR/wifi.env (see real/wifi.env.example)"; exit 1; }
  [ ${#AP_PSK} -ge 8 ] || { echo "WPA2 password must be at least 8 characters"; exit 1; }
  # do not cut the branch we sit on (unless --try, which reverts by itself)
  if [ -n "$IF" ] && [ -z "$FORCE" ] && [ "$TRY" = 0 ] && [ -n "$SSH_CONNECTION" ]; then
    myip=$(echo "$SSH_CONNECTION" | awk '{print $3}')
    if ip -4 -o addr show "$IF" | grep -qw "$myip"; then
      echo "this ssh session runs over $IF ($myip): switching drops it. Use the USB cable, --try 300, or --force"; exit 1
    fi
  fi
  ensure_modprobe_conf
  systemctl disable --now "$WFB_UNIT" 2>/dev/null || true
  for u in $(wfb_units); do systemctl stop "$u" || true; done
  if [ -z "$IF" ] || [ "$(cat /sys/module/8812eu/parameters/rtw_tx_pwr_lmt_enable 2>/dev/null)" = 0 ] || \
     [ "$(iw dev "$IF" info 2>/dev/null | awk '/type/{print $2}')" = monitor ]; then
    reload
  fi
  ap_capable || { echo "the 8812eu driver has no AP mode: rebuild it with CONFIG_AP_MODE = y (install_8812eu.sh)"; exit 1; }
  nmcli dev set "$IF" managed yes 2>/dev/null || true
  nmcli radio wifi on 2>/dev/null || true
  iw reg set VN || true
  wait_nm_ready
  set_mode ap
  nmcli -t -f NAME con show 2>/dev/null | grep -Fxq "$AP_CON" || \
    nmcli con add type wifi ifname "*" con-name "$AP_CON" ssid "$AP_CON" >/dev/null
  nmcli con modify "$AP_CON" \
    connection.interface-name "" \
    802-11-wireless.mac-address "" \
    connection.autoconnect yes \
    connection.autoconnect-priority 200 \
    connection.autoconnect-retries 0 \
    802-11-wireless.ssid "$AP_CON" \
    802-11-wireless.mode ap \
    802-11-wireless.band a \
    802-11-wireless.channel "$AP_CHANNEL" \
    802-11-wireless-security.key-mgmt wpa-psk \
    802-11-wireless-security.proto rsn \
    802-11-wireless-security.pairwise ccmp \
    802-11-wireless-security.group ccmp \
    802-11-wireless-security.psk "$AP_PSK" \
    ipv4.method shared \
    ipv4.addresses "$AP_CIDR" \
    ipv6.method ignore
  nmcli con modify "$AP_CON" 802-11-wireless.powersave 2 2>/dev/null || true
  nmcli con modify "$AP_CON" 802-11-wireless-security.pmf 1 2>/dev/null || true
  # client profiles stay saved (wifi / join bring them back) but must not win over the AP
  nmcli -t -f NAME,TYPE con show 2>/dev/null | awk -F: '$2=="802-11-wireless"{print $1}' | while read -r c; do
    [ "$c" = "$AP_CON" ] || nmcli con modify "$c" connection.autoconnect-priority 0 2>/dev/null || true
  done
  nmcli -w 25 con up "$AP_CON" ifname "$IF" || { sleep 3; nmcli -w 25 con up "$AP_CON" ifname "$IF"; }
  iw dev "$IF" set power_save off 2>/dev/null || true
  apply_cap_and_belly
  trap - EXIT
  systemctl enable --now wifi-watchdog 2>/dev/null || true
  systemctl restart wifi-watchdog 2>/dev/null || true
  iw dev "$IF" info | grep -E "ssid|type|channel|txpower"
  ip -4 -br a show "$IF"
  if [ "$TRY" -gt 0 ] 2>/dev/null; then
    # detached: survives this ssh session going away with the old Wi-Fi link
    (setsid sh -c "sleep $TRY; iw dev $IF station dump 2>/dev/null | grep -q '^Station' || \
      ip -4 neigh show dev $IF 2>/dev/null | grep -qv FAILED || bash '$DIR/wifi_mode.sh' wifi" \
      </dev/null >/var/log/drone-wifi-ap-try.log 2>&1 &)
    echo "trial: back to client Wi-Fi in $TRY s unless a laptop or phone joins $AP_CON"
  fi
  ;;

wfb)
  # do not cut the branch we sit on: refuse if this ssh session comes in over this card
  if [ -n "$IF" ] && [ -z "$FORCE" ] && [ -n "$SSH_CONNECTION" ]; then
    myip=$(echo "$SSH_CONNECTION" | awk '{print $3}')
    if ip -4 -o addr show "$IF" | grep -qw "$myip"; then
      echo "this ssh session runs over $IF ($myip): switching drops it. Use the USB cable, or add --force"; exit 1
    fi
  fi
  set_mode wfb
  ap_profile_off
  [ -n "$IF" ] && nmcli dev set "$IF" managed no 2>/dev/null || true
  reload $WFB_OPTS
  nmcli dev set "$IF" managed no 2>/dev/null || true
  ip link set "$IF" down
  iw dev "$IF" set monitor otherbss
  ip link set "$IF" up
  if systemctl cat "$WFB_UNIT" >/dev/null 2>&1; then systemctl enable --now "$WFB_UNIT"
  else echo "monitor mode ready on $IF ($WFB_UNIT not installed: start wfb-ng yourself, WFB_NICS=$IF)"; fi
  systemctl is-active -q belly-cam 2>/dev/null && systemctl restart belly-cam || true
  iw dev "$IF" info | grep -E "Interface|type"
  ;;
*) echo "usage: sudo bash $0 wifi | join [SSID] [PSK] | ap [PSK] [--channel N] [--try SEC] [--force] | wfb [--force] | status"; exit 1 ;;
esac
