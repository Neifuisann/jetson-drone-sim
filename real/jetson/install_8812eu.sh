#!/bin/bash
# Install the RTL8812EU driver (USB 0bda:a81a, the wfb-ng radio) on the Jetson so the same card
# works as a normal Wi-Fi adapter (NetworkManager, managed mode) and, when needed, for wfb-ng
# (monitor mode). Switch between the two with wifi_mode.sh. Run on the Jetson:
#   sudo bash install_8812eu.sh
#
# Source: svpcom/rtl8812eu (the wfb-ng driver; it is a full Realtek driver, managed mode included).
# No internet on the Jetson: from the laptop clone
#   cd ~/rtl8812eu && git archive --prefix=8812eu/ HEAD | ssh jetson 'cd ~/drv && tar x'
# then turn AP mode on (svpcom ships CONFIG_AP_MODE = n; wifi_mode.sh ap needs it, since 2026-12-09)
# and build as a normal user (~10 min on the Nano; ~25 min niced at -j3 with VIO running):
#   cd ~/drv/8812eu && sed -i 's/^CONFIG_AP_MODE = n/CONFIG_AP_MODE = y/' Makefile
#   make -j4 ARCH=arm64 KSRC=/lib/modules/$(uname -r)/build
# SRC=<dir> picks another build tree (the AP build of 2026-12-09 is in ~/drv/8812eu-ap).
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
SRC=${SRC:-/home/neifui/drv/8812eu}
KVER=$(uname -r)
[ -f "$SRC/8812eu.ko" ] || { echo "build first: cd $SRC && make -j4 ARCH=arm64 KSRC=/lib/modules/$KVER/build"; exit 1; }

install -D -m 644 "$SRC/8812eu.ko" /lib/modules/$KVER/updates/8812eu.ko
depmod -a "$KVER"
# Managed-mode defaults: no driver power saving (same reason as the 8821cu: radio re-inits between
# join attempts), OS regulatory domain, and per-rate power + limit table ON. svpcom's Makefile
# builds with both OFF (wfb-ng style, seen 2026-11-18: loaded with 0/0 and no options), which is
# wrong for normal Wi-Fi: flat power per rate hurts high MCS rates and the limit table is the
# legal limit. wifi_mode.sh wfb reloads with them off (command-line options override this file).
echo "options 8812eu rtw_regd_src=1 rtw_power_mgnt=0 rtw_ips_mode=0 rtw_enusbss=0 rtw_tx_pwr_by_rate=1 rtw_tx_pwr_lmt_enable=1" \
  > /etc/modprobe.d/8812eu.conf
if [ -f /etc/default/crda ]; then sed -i 's/^REGDOMAIN=.*/REGDOMAIN=VN/' /etc/default/crda; fi

# The saved Wi-Fi profiles were made with the RTL8821CU and are tied to its MAC or to wlan0:
# untie them so they come up on whichever adapter is plugged in. Also: no band lock (Mikudayo was
# saved as "bg" when the hotspot ran on 2.4 GHz; this card hears almost nothing on 2.4 GHz, 1 AP
# at 9 % vs 37 on 5 GHz, so the hotspot runs on 5 GHz now), autoconnect on, retry without limit
# (NM's default gives up after 4 tries).
nmcli -t -f NAME,TYPE con show | awk -F: '$2=="802-11-wireless"{print $1}' | while read -r c; do
  nmcli con modify "$c" 802-11-wireless.mac-address "" connection.interface-name "" \
    802-11-wireless.band "" connection.autoconnect yes connection.autoconnect-retries 0 || true
done

# Watchdog: reconnects when NetworkManager has given up (it blocks a profile after an association
# timeout), loads/reloads/re-plugs a hung card, stays off wfb mode. Starts at boot.
install -m 755 "$(dirname "$0")/wifi_watchdog.sh" /usr/local/sbin/wifi_watchdog.sh
# Rate cap (camera shares the USB 2 hub with this card; see wifi_cap.sh), re-applied by the watchdog
install -m 755 "$(dirname "$0")/wifi_cap.sh" /usr/local/sbin/wifi_cap.sh
cat > /etc/systemd/system/wifi-watchdog.service <<'EOF'
[Unit]
Description=Keep the RTL8812EU on Wi-Fi (reconnect, recover a hung card)
After=NetworkManager.service
Wants=NetworkManager.service

[Service]
ExecStart=/usr/local/sbin/wifi_watchdog.sh
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable wifi-watchdog.service

modprobe -r 8812eu 2>/dev/null || true
sleep 1
modprobe 8812eu
sleep 5
iw reg set VN || true
for i in /sys/class/net/*; do
  [ "$(basename "$(readlink "$i/device/driver" 2>/dev/null)")" = rtl88x2eu ] && echo "8812EU: $(basename "$i")"
done
systemctl restart wifi-watchdog.service
echo "watchdog: $(systemctl is-active wifi-watchdog) (journalctl -u wifi-watchdog -f)"
echo "now: sudo bash wifi_mode.sh wifi"
