#!/bin/bash
# Replace L4T's built-in Realtek driver for the bench Wi-Fi dongle (RTL8821CU, 0bda:c820) with
# morrownr's 8821cu (v5.12.0.4), then connect. Run on the Jetson:  sudo bash install_8821cu.sh
#
# Why (2026-11-16): NVIDIA's rtl8821cu v5.8.1.5 (2020) could not associate with the lab router
# (B4-520, Wi-Fi 6) on either band: wpa_supplicant got ASSOC-REJECT status 1 / an immediate
# disconnect with NetworkManager, plain nl80211 and wext alike, so not a password or NM problem.
#
# Source: git clone --depth 1 https://github.com/morrownr/8821cu-20210916 ~/drv/8821cu
# (no internet on the Jetson: clone on the laptop and rsync it over). Builds against the
# installed L4T headers as a normal user:  cd ~/drv/8821cu && make -j3 KVER=$(uname -r)
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
SRC=${SRC:-/home/neifui/drv/8821cu}
KVER=$(uname -r)
[ -f "$SRC/8821cu.ko" ] || { echo "build first: cd $SRC && make -j3 KVER=$KVER"; exit 1; }

install -D -m 644 "$SRC/8821cu.ko" /lib/modules/$KVER/updates/8821cu.ko
depmod -a "$KVER"
# old driver out; both claim 0bda:c820
echo "blacklist rtl8821cu" > /etc/modprobe.d/blacklist-rtl8821cu.conf
rm -f /etc/modprobe.d/rtl8821cu.conf
# no driver power saving (the old driver re-initialised the radio between join attempts);
# rtw_bw_mode=0x11 = 40 MHz on 5 GHz (and 2.4): at the default 80 MHz any sustained upload stalled
# after 20-40 MB and the link only came back a minute later, no log (2026-11-17 test, 150 MB:
# 80 MHz stalled with and without AMPDU, 40 MHz 10.8 MB/s, 20 MHz 6.0 MB/s)
echo "options 8821cu rtw_power_mgnt=0 rtw_ips_mode=0 rtw_enusbss=0 rtw_led_ctrl=1 rtw_bw_mode=0x11" > /etc/modprobe.d/8821cu.conf
# Wi-Fi country: Vietnam (unset = world domain, 5 GHz "no-initiate")
if [ -f /etc/default/crda ]; then sed -i 's/^REGDOMAIN=.*/REGDOMAIN=VN/' /etc/default/crda; fi

# unload whichever is loaded (a plain "modprobe 8821cu" is a no-op if it is, so new options would not apply)
modprobe -r 8821cu 2>/dev/null || true
modprobe -r rtl8821cu 2>/dev/null || true
sleep 1
modprobe 8821cu
sleep 6
iw reg set VN || true
echo "driver: $(basename "$(readlink /sys/class/net/wlan0/device/driver)")"

for i in 1 2 3; do nmcli dev wifi rescan 2>/dev/null && break; sleep 3; done
sleep 6
nmcli -f SSID,SIGNAL,CHAN dev wifi list | grep -E "SSID|B4-520" || true
nmcli con up "B4-520 5G" || nmcli con up "B4-520" || true
sleep 4
ip -br a show wlan0
iw dev wlan0 link | head -4
journalctl -u wpa_supplicant --since "-90 s" --no-pager | grep -E "associat|REJECT|CONNECTED|WRONG" | tail -6
