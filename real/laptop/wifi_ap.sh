#!/bin/bash
# Direct 1-hop 5 GHz Wi-Fi between this laptop (wlp1s0, MediaTek MT7922) and the Jetson, for flying and
# bench testing when the USB RTL8812EU wfb-ng ground radio is unavailable.
#
# Default since 2026-12-09: the JETSON is the access point (DroneJetson5G, Jetson 10.43.0.1, the laptop
# gets 10.43.0.x by DHCP). The network lives on the drone and comes up at its boot, with or without the
# laptop; the RTL8812EU has 2 antennas on the drone. The laptop AP below (DroneLink5G) stays as the fallback
# for a Jetson still in client mode.
#
#   real/laptop/wifi_ap.sh auto                             join DroneJetson5G if it is in view, else start the laptop AP
#   real/laptop/wifi_ap.sh join                             laptop joins the Jetson's AP (autoconnect on, no default route)
#   real/laptop/wifi_ap.sh leave                            stop joining it, reconnect the previous Wi-Fi (internet)
#   real/laptop/wifi_ap.sh jetson-ap [--try SEC] [--print]  sync scripts and make the Jetson the AP (one Jetson sudo)
#   sudo real/laptop/wifi_ap.sh dual                        add a 2nd Wi-Fi client wlp1s0d (now + at every boot), so the
#                                                           laptop stays on its internet Wi-Fi AND on DroneJetson5G
#
#   join: uses wlp1s0d when it exists, else wlp1s0 (which then leaves its internet Wi-Fi). never-default +
#   ignore-auto-dns, so the internet route is kept; the Jetson has none to give. autoconnect-priority 100 makes
#   the laptop go back to the drone after any drop.
#   dual: the MT7922 allows 2 managed interfaces on up to 2 channels (iw list, 2026-12-09). Same channel as the
#   internet Wi-Fi is best (ch 149 = phone hotspot Mikudayo); on another channel the radio time-shares.
#
#   real/laptop/wifi_ap.sh start [--channel 149|165]        start 5 GHz AP DroneLink5G on 10.42.0.1/24 (autoconnect on)
#   real/laptop/wifi_ap.sh stop                             stop AP (stays off until start), reconnect saved Wi-Fi
#   real/laptop/wifi_ap.sh status                           AP state, autostart service, power_save, stations & leases
#   real/laptop/wifi_ap.sh jetson-join [--print]            sync wifi_mode.sh & join Jetson wlan0 to DroneLink5G
#   sudo real/laptop/wifi_ap.sh install-autostart           enable drone-wifi-ap.service at boot + 10 s drop watchdog
#   sudo real/laptop/wifi_ap.sh uninstall-autostart         remove drone-wifi-ap.service
#
# Why each default (measured live on MT7922 + Jetson RTL8812EU, 2026-12-05):
#   Laptop = AP    The Jetson's RTL8812EU (svpcom/rtl8812eu) supports managed + monitor only (no AP mode,
#                  no hostapd), whereas the laptop's MT7922 supports hardware 5 GHz AP mode. Routing 2 hops
#                  through a phone hotspot (Mikudayo, ch 149) with 802.11 power save ON on both radios caused
#                  100-500 ms DTIM/hairpin jitter; direct 1-hop DroneLink5G measured 0.82/1.74/4.14 ms RTT
#                  (min/avg/max, 0 % loss) at 156/117 Mbit/s VHT MIMO.
#   Always-on      `start` sets connection.autoconnect=yes, autoconnect-priority=100, autoconnect-retries=0 so
#                  NetworkManager brings DroneLink5G up by default; `install-autostart` adds drone-wifi-ap.service
#                  which sets `iw reg set VN` at boot (so 5 GHz AP works even in an empty outdoor field with zero
#                  nearby Wi-Fi beacons!) and checks every 10 s to recover from any radio reset. `stop` sets
#                  autoconnect=no and writes a stopped sentinel so manual stop stays off until `start`.
#   Channel auto   Desktop Polkit allows `nmcli` without sudo, and `802-11-wireless.powersave=2` causes root NM
#                  to turn `Power save: off`. Without `sudo iw reg set VN`, cfg80211 uses world regdomain `00`
#                  and lifts `no-IR` on 5 GHz channels via `BEACON_HINT` (ch 149 activated in 5 s non-root; ch 165
#                  needs root `iw reg set VN` when no AP beacons on 165).
set -e

SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CMD=${1:-status}; shift || true
IF=${AP_IF:-wlp1s0}
SSID=${AP_SSID:-DroneLink5G}
CON=${AP_CON:-DroneLink5G}
CH=${AP_CHANNEL:-}
CIDR=${AP_CIDR:-10.42.0.1/24}
JAP=${JETSON_AP_SSID:-DroneJetson5G}   # the Jetson's AP (wifi_mode.sh ap); NM profile of the same name here
JAP_GW=10.43.0.1
DUAL_IF=${DUAL_IF:-wlp1s0d}
DUAL_UNIT=/etc/systemd/system/drone-wifi-dual.service
JIF=$IF; [ -d "/sys/class/net/$DUAL_IF" ] && JIF=$DUAL_IF   # interface that joins the Jetson's AP
TRY=""
# The AP password is never in git: $AP_PSK, else DRONELINK_PSK from real/wifi.env (git-ignored, chmod 600;
# copy real/wifi.env.example). Only start/daemon/jetson-join need it.
[ -f "$REPO/real/wifi.env" ] && . "$REPO/real/wifi.env"
PSK=${AP_PSK:-${DRONELINK_PSK:-}}
need_psk() {
  [ -n "$PSK" ] || { echo "no Wi-Fi password: set AP_PSK or create $REPO/real/wifi.env from real/wifi.env.example"; exit 1; }
}
UNIT=/etc/systemd/system/drone-wifi-ap.service
STOP_RUN=/run/drone-wifi-ap.stopped
STOP_TMP=/tmp/drone-wifi-ap.stopped
PRINT_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
  --channel) CH=$2; shift 2 ;;
  --iface) IF=$2; shift 2 ;;
  --ssid) SSID=$2; CON=$2; shift 2 ;;
  --ip) CIDR=$2; shift 2 ;;
  --print) PRINT_ONLY=1; shift ;;
  --try) TRY=$2; shift 2 ;;
  *) echo "unknown option: $1 (usage: $0 auto|join|leave|jetson-ap|start|stop|status|jetson-join|install-autostart|uninstall-autostart)"; exit 1 ;;
  esac
done

if [ "$(id -u)" = 0 ]; then
  PREV_FILE=/run/drone-wifi-ap.prev
else
  PREV_FILE=${XDG_RUNTIME_DIR:-/tmp}/drone-wifi-ap.prev
fi
LEASE_GLOB="/var/lib/NetworkManager/dnsmasq-*.leases"

clear_stop_sentinel() {
  rm -f "$STOP_RUN" "$STOP_TMP" 2>/dev/null || true
}

set_stop_sentinel() {
  if [ "$(id -u)" = 0 ]; then
    touch "$STOP_RUN" 2>/dev/null || true
  fi
  (umask 000; : > "$STOP_TMP") 2>/dev/null || true
}

is_manually_stopped() {
  [ -f "$STOP_RUN" ] || [ -f "$STOP_TMP" ]
}

phy_of_if() {
  local p
  p=$(iw dev "$IF" info 2>/dev/null | awk '/wiphy/{print "phy"$2}')
  echo "${p:-phy0}"
}

chan_ap_ok() {
  # True when 5 GHz channel $1 is enabled on $IF's wiphy without (no IR) or DFS radar requirements.
  local ch=$1 phy
  phy=$(phy_of_if)
  iw phy "$phy" info 2>/dev/null | grep -E "5[0-9]{3}\.0 MHz \[$ch\]" | grep -viE "disabled|no[ -]?ir|radar" | grep -q "MHz"
}

pick_channel() {
  local cur_con=$1
  if [ "$(id -u)" = 0 ]; then
    iw reg set VN 2>/dev/null || true
    if chan_ap_ok 165; then echo 165; else echo 149; fi
  else
    # If connected to a client AP, disconnect first so 802.11d client country IE drops back to the
    # real non-root regdomain before checking no-IR, then rescan so BEACON_HINT lifts active channels.
    if [ -n "$cur_con" ] && [ "$cur_con" != "--" ] && [ "$cur_con" != "$CON" ]; then
      nmcli dev disconnect "$IF" >/dev/null 2>&1 || true
      sleep 1
    fi
    nmcli dev wifi rescan ifname "$IF" >/dev/null 2>&1 || true
    sleep 1
    if chan_ap_ok 165; then
      echo 165
    else
      echo 149
    fi
  fi
}

discover_jetson_ap_ip() {
  local gw=${CIDR%/*} ip host mac _exp _id
  if [ -f "/var/lib/NetworkManager/dnsmasq-$IF.leases" ]; then
    while read -r _exp mac ip host _id; do
      [ -n "$ip" ] && [ "$ip" != "$gw" ] || continue
      case "$host" in *neifui*|*jetson*) echo "$ip"; return 0 ;; esac
    done < "/var/lib/NetworkManager/dnsmasq-$IF.leases"
    awk -v gw="$gw" '$3 ~ /^10\.42\.0\./ && $3 != gw { print $3; exit }' "/var/lib/NetworkManager/dnsmasq-$IF.leases" && return 0
  fi
  ip -4 neigh show dev "$IF" 2>/dev/null | awk -v gw="$gw" '$1 ~ /^10\.42\.0\./ && $1 != gw && $NF != "FAILED" { print $1; exit }'
}

remember_ip() {
  local ip=$1 u=${SUDO_USER:-$USER}
  [ -n "$ip" ] || return 0
  if [ "$(id -u)" = 0 ] && [ -n "$u" ] && [ "$u" != root ]; then
    sudo -u "$u" python3 "$REPO/real/laptop/jetson_link.py" --remember "$ip" 2>/dev/null || true
  else
    python3 "$REPO/real/laptop/jetson_link.py" --remember "$ip" 2>/dev/null || true
  fi
}

configure_ap_profile() {
  local ch=$1
  need_psk
  if ! nmcli -t -f NAME con show | grep -Fxq "$CON"; then
    nmcli con add type wifi ifname "$IF" con-name "$CON" autoconnect yes ssid "$SSID" >/dev/null || {
      echo "nmcli permission denied — run: sudo $0 start --channel $ch"
      exit 1
    }
  fi
  nmcli con modify "$CON" \
    connection.interface-name "$IF" \
    connection.autoconnect yes \
    connection.autoconnect-priority 100 \
    connection.autoconnect-retries 0 \
    802-11-wireless.ssid "$SSID" \
    802-11-wireless.mode ap \
    802-11-wireless.band a \
    802-11-wireless.channel "$ch" \
    802-11-wireless.powersave 2 \
    802-11-wireless-security.key-mgmt wpa-psk \
    802-11-wireless-security.proto rsn \
    802-11-wireless-security.pairwise ccmp \
    802-11-wireless-security.group ccmp \
    802-11-wireless-security.pmf 1 \
    802-11-wireless-security.psk "$PSK" \
    ipv4.method shared \
    ipv4.addresses "$CIDR" \
    ipv6.method ignore
}

jap_connected() {
  [ "$(nmcli -g GENERAL.CONNECTION dev show "$JIF" 2>/dev/null)" = "$JAP" ] &&
    ip -4 -o addr show "$JIF" 2>/dev/null | grep -q " 10\.43\.0\."
}

jap_visible() {
  nmcli dev wifi rescan ifname "$JIF" >/dev/null 2>&1 || true
  sleep 2
  nmcli -t -f SSID dev wifi list ifname "$JIF" 2>/dev/null | grep -Fxq "$JAP"
}

jap_join() {
  need_psk
  cur=$(nmcli -g GENERAL.CONNECTION dev show "$JIF" 2>/dev/null || true)
  if [ -n "$cur" ] && [ "$cur" != "--" ] && [ "$cur" != "$JAP" ] && [ "$cur" != "$CON" ]; then
    echo "$cur" > "$PREV_FILE" 2>/dev/null || true
  fi
  # our own AP profile must not grab wlp1s0 back
  set_stop_sentinel
  nmcli con modify "$CON" connection.autoconnect no 2>/dev/null || true
  nmcli -t -f NAME con show | grep -Fxq "$JAP" ||
    nmcli con add type wifi ifname "$JIF" con-name "$JAP" ssid "$JAP" >/dev/null
  nmcli con modify "$JAP" \
    connection.interface-name "$JIF" \
    connection.autoconnect yes \
    connection.autoconnect-priority 100 \
    connection.autoconnect-retries 0 \
    802-11-wireless.ssid "$JAP" \
    802-11-wireless.mode infrastructure \
    802-11-wireless.powersave 2 \
    802-11-wireless-security.key-mgmt wpa-psk \
    802-11-wireless-security.psk "$PSK" \
    ipv4.method auto \
    ipv4.never-default yes \
    ipv4.ignore-auto-dns yes \
    ipv6.method ignore
  nmcli -w 25 con up "$JAP" ifname "$JIF"
  [ "$(id -u)" = 0 ] && iw dev "$JIF" set power_save off 2>/dev/null || true
  remember_ip "$JAP_GW"
  echo "joined $JAP: laptop $(ip -4 -br a show "$JIF" | awk '{print $3}'), Jetson $JAP_GW, $(iw dev "$JIF" link | awk '/freq|signal|tx bitrate/' | tr -s '\t\n' '  ')"
}

ap_healthy() {
  local gw=${CIDR%/*}
  iw dev "$IF" info 2>/dev/null | grep -q "type AP" &&
    ip -4 -o addr show "$IF" 2>/dev/null | grep -qw "$gw"
}

case "$CMD" in
auto)
  if jap_connected; then
    echo "on $JAP already ($(ip -4 -br a show "$JIF" | awk '{print $3}'))"
  elif jap_visible; then
    jap_join
  elif ap_healthy; then
    echo "laptop AP $CON already up (Jetson AP $JAP not in view)"
  else
    echo "Jetson AP $JAP not in view: starting the laptop AP $CON instead"
    exec "$SELF" start ${CH:+--channel "$CH"}
  fi
  ;;

join)
  [ -d "/sys/class/net/$JIF" ] || { echo "Wi-Fi interface $JIF not found"; exit 1; }
  nmcli radio wifi on 2>/dev/null || true
  jap_visible || echo "note: $JAP not in this scan yet, trying anyway"
  jap_join
  ;;

leave)
  nmcli con modify "$JAP" connection.autoconnect no 2>/dev/null || true
  nmcli con down "$JAP" >/dev/null 2>&1 || true
  prev=$(cat "$PREV_FILE" 2>/dev/null || true); rm -f "$PREV_FILE" 2>/dev/null || true
  if [ "$JIF" = "$IF" ]; then   # wlp1s0 left its internet Wi-Fi for the drone: go back
    if [ -n "$prev" ]; then nmcli -w 15 con up "$prev" ifname "$IF" 2>/dev/null || nmcli -w 15 dev connect "$IF" || true
    else nmcli -w 15 dev connect "$IF" 2>/dev/null || true; fi
  fi
  ip -br a show "$IF" 2>/dev/null || true
  ;;

dual|dual-up)
  [ "$(id -u)" = 0 ] || { echo "run with sudo: sudo $0 dual"; exit 1; }
  if [ ! -d "/sys/class/net/$DUAL_IF" ]; then
    mac=$(cat "/sys/class/net/$IF/address")
    # same MAC with the locally administered bit set: unique, and stable across boots
    dmac=$(printf '%02x' $(( 0x${mac%%:*} | 0x02 ))):${mac#*:}
    iw dev "$IF" interface add "$DUAL_IF" type managed addr "$dmac"
    sleep 1
  fi
  nmcli dev set "$DUAL_IF" managed yes 2>/dev/null || true
  iw dev "$DUAL_IF" set power_save off 2>/dev/null || true
  # mt7921/MT7922 runtime PM makes the firmware put the station in 802.11 power save even with
  # power_save off: the Jetson's AP then buffers frames for it (sta state 0x4005, sleepq_len 1 in
  # /proc/net/rtl88x2eu/wlan0/all_sta_info) and ping goes 1 -> 33-48 ms avg, 165-225 ms max (2026-12-09).
  phy=$(cat "/sys/class/net/$IF/phy80211/name" 2>/dev/null)
  for f in runtime-pm deep-sleep; do
    p=/sys/kernel/debug/ieee80211/$phy/mt76/$f
    [ -w "$p" ] && echo 0 > "$p" && echo "$f off ($p)"
  done
  if [ "$CMD" = dual ] && [ ! -f "$DUAL_UNIT" ]; then
    cat > "$DUAL_UNIT" <<EOF
[Unit]
Description=Second Wi-Fi client $DUAL_IF on $IF for the Jetson's AP DroneJetson5G
BindsTo=sys-subsystem-net-devices-$IF.device
After=sys-subsystem-net-devices-$IF.device NetworkManager.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=$SELF dual-up

[Install]
WantedBy=sys-subsystem-net-devices-$IF.device
EOF
    systemctl daemon-reload
    systemctl enable drone-wifi-dual.service
    echo "installed $DUAL_UNIT (undo: sudo systemctl disable drone-wifi-dual, then delete that file)"
  fi
  ip -br link show "$DUAL_IF"
  ;;

jetson-ap)
  # Sync the Wi-Fi scripts and run `wifi_mode.sh ap` on the Jetson (one sudo prompt). Over the USB cable this is
  # safe; over Wi-Fi pass --try 300 so the Jetson goes back to client mode if nobody joins its AP in 5 min.
  need_psk
  if [ "$PRINT_ONLY" = 1 ]; then
    echo "rsync -a real/jetson/wifi_mode.sh real/jetson/wifi_cap.sh real/jetson/wifi_watchdog.sh jetson:~/drone_ws/scripts/ && ssh -t jetson \"sudo bash ~/drone_ws/scripts/wifi_mode.sh ap '<psk>'${TRY:+ --try $TRY}\""
    exit 0
  fi
  JARGS=$(python3 "$REPO/real/laptop/jetson_link.py" --ssh 2>/dev/null || echo "jetson")
  read -r -a JA <<< "$JARGS"
  JH=${JA[${#JA[@]}-1]}
  JOPTS=("${JA[@]:0:${#JA[@]}-1}")
  rsync -e "ssh ${JOPTS[*]}" -a "$REPO/real/jetson/wifi_mode.sh" "$REPO/real/jetson/wifi_cap.sh" \
    "$REPO/real/jetson/wifi_watchdog.sh" "$JH:~/drone_ws/scripts/"
  stty sane icrnl 2>/dev/null || true
  echo "Making the Jetson ($JARGS) the $JAP access point — Jetson sudo password required:"
  T=""; [ "$TRY" -gt 0 ] 2>/dev/null && T="--try $TRY"
  ssh -t "${JA[@]}" "sudo bash ~/drone_ws/scripts/wifi_mode.sh ap '$PSK' $T"
  echo "now on the laptop: $0 join"
  ;;

start)
  [ -d "/sys/class/net/$IF" ] || { echo "Wi-Fi interface $IF not found"; exit 1; }
  clear_stop_sentinel
  cur=$(nmcli -g GENERAL.CONNECTION dev show "$IF" 2>/dev/null || true)
  if [ -n "$cur" ] && [ "$cur" != "--" ] && [ "$cur" != "$CON" ]; then
    echo "$cur" > "$PREV_FILE" 2>/dev/null || true
  fi
  nmcli radio wifi on 2>/dev/null || true
  nmcli dev set "$IF" managed yes 2>/dev/null || true
  AUTO_CH=0
  if [ -z "$CH" ]; then
    AUTO_CH=1
    CH=$(pick_channel "$cur")
  elif [ "$(id -u)" = 0 ]; then
    iw reg set VN 2>/dev/null || true
  fi
  configure_ap_profile "$CH"
  if ! nmcli -w 18 con up "$CON" ifname "$IF"; then
    if [ "$AUTO_CH" = 1 ] && [ "$CH" != 149 ]; then
      echo "channel $CH blocked by regdomain no-IR; falling back to channel 149 (BEACON_HINT) ..."
      CH=149
      configure_ap_profile "$CH"
      nmcli -w 20 con up "$CON" ifname "$IF"
    else
      echo "failed to start AP on channel $CH (try: sudo $0 start --channel $CH, or $0 start --channel 149)"
      exit 1
    fi
  fi
  if [ "$(id -u)" = 0 ]; then
    iw dev "$IF" set power_save off 2>/dev/null || true
  elif iw dev "$IF" get power_save 2>/dev/null | grep -qi "on$"; then
    echo "note: power_save still on (run: sudo iw dev $IF set power_save off)"
  fi
  sleep 1
  jip=$(discover_jetson_ap_ip || true)
  [ -n "$jip" ] && remember_ip "$jip"
  echo "5 GHz AP up on $IF: SSID $SSID, channel $CH, addr $(ip -4 -br a show "$IF" | awk '{print $3}'), $(iw dev "$IF" get power_save 2>/dev/null)"
  if [ -n "$jip" ]; then
    echo "Jetson client seen at $jip"
  else
    echo "First time / Jetson not on $SSID yet (with USB cable plugged in): $0 jetson-join"
  fi
  ;;

stop)
  set_stop_sentinel
  nmcli con modify "$CON" connection.autoconnect no 2>/dev/null || true
  nmcli con down "$CON" 2>/dev/null || {
    [ "$(id -u)" = 0 ] || { echo "nmcli permission denied — run: sudo $0 stop"; exit 1; }
  }
  for pf in "$PREV_FILE" /run/drone-wifi-ap.prev "${XDG_RUNTIME_DIR:-/tmp}/drone-wifi-ap.prev"; do
    [ -f "$pf" ] || continue
    prev=$(cat "$pf" 2>/dev/null || true)
    rm -f "$pf" 2>/dev/null || true
    if [ -n "$prev" ]; then
      echo "reconnecting $IF to $prev ..."
      nmcli -w 15 con up "$prev" ifname "$IF" 2>/dev/null || nmcli -w 15 dev connect "$IF" 2>/dev/null || true
      prev_done=1
      break
    fi
  done
  [ "${prev_done:-0}" = 1 ] || nmcli -w 15 dev connect "$IF" 2>/dev/null || true
  ip -br a show "$IF" 2>/dev/null || true
  ;;

daemon)
  [ "$(id -u)" = 0 ] || { echo "daemon must run as root"; exit 1; }
  set +e
  iw reg set VN 2>/dev/null || true
  echo "drone-wifi-ap watchdog up for $IF ($SSID)"
  last_cached=""
  while true; do
    if is_manually_stopped; then
      sleep 10
      continue
    fi
    if [ ! -d "/sys/class/net/$IF" ]; then
      sleep 5
      continue
    fi
    iw reg set VN 2>/dev/null || true
    if ! ap_healthy; then
      echo "$IF AP not active: bringing up $CON"
      "$SELF" start --iface "$IF" --ssid "$SSID" --ip "$CIDR" ${CH:+--channel "$CH"} || true
    fi
    if iw dev "$IF" get power_save 2>/dev/null | grep -qi "on$"; then
      iw dev "$IF" set power_save off 2>/dev/null || true
    fi
    jip=$(discover_jetson_ap_ip || true)
    if [ -n "$jip" ] && [ "$jip" != "$last_cached" ]; then
      remember_ip "$jip"
      last_cached=$jip
      echo "Jetson client active on $SSID: $jip"
    fi
    sleep 10
  done
  ;;

install-autostart)
  [ "$(id -u)" = 0 ] || { echo "run with sudo: sudo $0 install-autostart"; exit 1; }
  U=${SUDO_USER:-neifui}
  clear_stop_sentinel
  cat > "$UNIT" <<EOF
[Unit]
Description=5 GHz DroneLink5G Laptop Wi-Fi AP & 10 s Watchdog ($IF, 10.42.0.1/24)
Documentation=file://$REPO/docs/wfb-field.md
After=NetworkManager.service
Wants=NetworkManager.service

[Service]
Type=simple
Environment=SUDO_USER=$U
ExecStart=$SELF daemon
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable --now drone-wifi-ap.service
  systemctl restart drone-wifi-ap.service
  for _ in $(seq 12); do
    ap_healthy && break
    sleep 1
  done
  echo "installed & enabled $UNIT: $(systemctl is-active drone-wifi-ap.service)"
  "$SELF" status --iface "$IF" || true
  ;;

uninstall-autostart)
  [ "$(id -u)" = 0 ] || { echo "run with sudo: sudo $0 uninstall-autostart"; exit 1; }
  systemctl disable --now drone-wifi-ap.service 2>/dev/null || true
  rm -f "$UNIT"
  systemctl daemon-reload
  nmcli con modify "$CON" connection.autoconnect no 2>/dev/null || true
  echo "removed $UNIT (start AP manually with: $0 start)"
  ;;

status)
  if [ ! -d "/sys/class/net/$IF" ]; then
    echo "interface $IF not present"
    exit 1
  fi
  iw dev "$IF" info 2>/dev/null | grep -E "Interface|ssid|type|channel|txpower" | sed 's/^\t/  /'
  echo "  $(iw dev "$IF" get power_save 2>/dev/null || echo 'power_save: unknown')"
  echo "  nmcli: $(nmcli -g GENERAL.STATE,GENERAL.CONNECTION dev show "$IF" 2>/dev/null | tr '\n' ' ')"
  echo "  ipv4:  $(ip -4 -br a show "$IF" 2>/dev/null | awk '{$1=""; $2=""; sub(/^  */, ""); print}')"
  if [ -f "$UNIT" ]; then
    echo "  autostart: drone-wifi-ap.service $(systemctl is-active drone-wifi-ap.service 2>/dev/null || true)$(is_manually_stopped && echo ' (paused by stop)' || true)"
  else
    echo "  autostart: not installed (sudo $0 install-autostart)"
  fi
  jap_connected && echo "  $JIF on the Jetson's AP $JAP: Jetson $JAP_GW, $(iw dev "$JIF" link | awk '/freq|signal|tx bitrate/' | tr -s '\t\n' '  ')"
  st=$(iw dev "$IF" station dump 2>/dev/null || true)
  if [ -n "$st" ]; then
    echo "  stations:"
    echo "$st" | grep -E "^Station|signal:|tx bitrate:|rx bitrate:|inactive time:" | sed 's/^/    /'
  else
    echo "  stations: none associated"
  fi
  leases=$(grep -h " 10\.42\.0\." $LEASE_GLOB 2>/dev/null || true)
  [ -n "$leases" ] && { echo "  leases:"; echo "$leases" | sed 's/^/    /'; }
  neigh=$(ip -4 neigh show dev "$IF" 2>/dev/null | grep "^10\.42\.0\." || true)
  [ -n "$neigh" ] && { echo "  arp:"; echo "$neigh" | sed 's/^/    /'; }
  exit 0
  ;;

jetson-join)
  # Sync updated Wi-Fi scripts to ~/drone_ws/scripts/ and invoke `wifi_mode.sh join` (one sudo prompt on ssh -t).
  # The password goes over ssh as an argument, so the Jetson needs no wifi.env for this path.
  need_psk
  if [ "$PRINT_ONLY" = 1 ]; then
    echo "rsync -a real/jetson/wifi_mode.sh real/jetson/wifi_cap.sh real/jetson/wifi_watchdog.sh jetson:~/drone_ws/scripts/ && ssh -t jetson \"sudo bash ~/drone_ws/scripts/wifi_mode.sh join '$SSID' '$PSK'\""
    exit 0
  fi
  JARGS=$(python3 "$REPO/real/laptop/jetson_link.py" --ssh 2>/dev/null || echo "jetson")
  read -r -a JA <<< "$JARGS"
  JH=${JA[${#JA[@]}-1]}
  JOPTS=("${JA[@]:0:${#JA[@]}-1}")
  rsync -e "ssh ${JOPTS[*]}" -a \
    "$REPO/real/jetson/wifi_mode.sh" \
    "$REPO/real/jetson/wifi_cap.sh" \
    "$REPO/real/jetson/wifi_watchdog.sh" \
    "$JH:~/drone_ws/scripts/"
  stty sane icrnl 2>/dev/null || true
  echo "Joining Jetson ($JARGS) to $SSID — Jetson sudo password required:"
  ssh -t "${JA[@]}" "sudo bash ~/drone_ws/scripts/wifi_mode.sh join '$SSID' '$PSK'"
  sleep 1
  jip=$(discover_jetson_ap_ip || true)
  if [ -n "$jip" ]; then
    remember_ip "$jip"
    echo "Cached Jetson 5 GHz AP address: $jip"
  fi
  ;;

*)
  echo "usage: $0 auto | join | leave | sudo $0 dual | jetson-ap [--try SEC] [--print] | start|stop [--channel 149|165] | status | jetson-join [--print] | sudo $0 install-autostart|uninstall-autostart"
  exit 1
  ;;
esac
