#!/bin/sh
# Make the bench Wi-Fi dongle (Realtek RTL8821CU, Wi-Fi + BT) come up by itself at every boot.
# Run once on the Jetson:  sudo sh setup_wifi_dongle.sh      (then reboot to test)
#
# The dongle first shows up as a "driver CD-ROM" (0bda:1a2b, usb-storage). Ejecting it makes it
# re-enumerate as 0bda:c820, which L4T's built-in rtl8821cu driver turns into wlan0. Found on
# 2026-11-16: if usb-storage gets to the CD-ROM first it keeps resetting it, the device stops
# answering the eject (usb_modeswitch error -7) and only a physical replug recovers it. So:
#   1. usb-storage.quirks=0bda:1a2b:i on the kernel command line (usb-storage is built in, so
#      modprobe.d can't set it): usb-storage never touches the CD-ROM.
#   2. a udev rule that ejects it as soon as it appears (Ubuntu 18.04's usb-modeswitch-data
#      predates this ID).
# The Wi-Fi network itself is a NetworkManager profile (nmcli dev wifi connect ...), which
# reconnects at boot on its own.
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }

cat > /etc/udev/rules.d/40-rtl8821cu-modeswitch.rules <<'EOF'
# Realtek RTL8821CU Wi-Fi dongle: eject the driver CD-ROM (0bda:1a2b) -> Wi-Fi mode (0bda:c820)
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="0bda", ATTR{idProduct}=="1a2b", RUN+="/usr/sbin/usb_modeswitch -v 0bda -p 1a2b -K"
EOF
udevadm control --reload-rules
echo "udev rule installed"

CONF=/boot/extlinux/extlinux.conf
if grep -q "usb-storage.quirks=0bda:1a2b:i" "$CONF"; then
	echo "kernel quirk already in $CONF"
else
	cp "$CONF" "$CONF.bak-wifi-dongle"
	# every APPEND line (primary and the JetsonIO entry that boots by default)
	sed -i '/^[[:space:]]*APPEND /s/[[:space:]]*$/ usb-storage.quirks=0bda:1a2b:i/' "$CONF"
	echo "kernel quirk added to $CONF (backup $CONF.bak-wifi-dongle):"
	grep -n "APPEND" "$CONF"
fi
# for this boot too
echo 0bda:1a2b:i > /sys/module/usb_storage/parameters/quirks
nmcli -t -f NAME,TYPE,AUTOCONNECT con show | grep wireless || echo "no Wi-Fi profile yet: nmcli --ask dev wifi connect <SSID>"
