#!/bin/bash
# One-time Jetson Nano setup for the YDLIDAR S2 Pro on the 40-pin header. Run on the Jetson:
#   sudo bash ~/drone_ws/setup_lidar_pins.sh && sudo reboot
#
#  pin 10 (UART1 RX, /dev/ttyTHS1) <- lidar TX: already a UART by default, but L4T's nvgetty
#         service puts a login console on ttyTHS1, which would answer the lidar's bytes and
#         eat them. Disabled here.
#  pin 33 (GPIO13 / PE6) -> lidar M-C: unused by default (tristated). jetson-io sets it
#         to PWM2 (/sys/class/pwm/pwmchip0/pwm2) in a new device tree it adds to extlinux.conf;
#         (pin 32 = pwm0 instead: pass "pwm0"; the new device tree replaces the old one, so
#         only the functions named in the last run stay set)
#         takes effect after the reboot.
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }

systemctl disable --now nvgetty
echo "nvgetty off (no console on ttyTHS1)"

# Group dialout (like ttyTHS2), so the lidar can also be read outside the container.
cat > /etc/udev/rules.d/99-ttyTHS1-lidar.rules <<'EOF'
KERNEL=="ttyTHS1", GROUP="dialout", MODE="0660"
EOF

# jetson-io only looks in /boot/dtb for a DTB whose "compatible" equals the running board's.
# L4T 32.7.1 ships only the B00 carrier's DTB there; this Nano is an A02 carrier
# (p3449-0000-a02), so jetson-io stops with "No DTB found". Copy the matching one from /boot.
running="$(tr '\0' ' ' < /proc/device-tree/compatible | sed 's/ $//')"
have=""
for f in /boot/dtb/*.dtb; do
	[ "$(fdtget "$f" / compatible 2>/dev/null)" = "$running" ] && have="$f"
done
if [ -z "$have" ]; then
	for f in /boot/tegra210-*.dtb; do
		if [ "$(fdtget "$f" / compatible 2>/dev/null)" = "$running" ]; then
			cp -v "$f" "/boot/dtb/kernel_$(basename "$f")"
			have="$f"
			break
		fi
	done
fi
[ -n "$have" ] || { echo "no DTB in /boot matches '$running'" >&2; exit 1; }

FUNC="${1:-pwm2}"
/opt/nvidia/jetson-io/config-by-function.py -o dtb "$FUNC"
grep -n FDT /boot/extlinux/extlinux.conf || true
echo "$FUNC set; takes effect after reboot (pwm2 = pin 33, pwm0 = pin 32)"
