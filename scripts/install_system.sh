#!/usr/bin/env bash
# One-time system install for the drone simulation stack on Ubuntu 24.04:
#   1. ROS 2 Jazzy (desktop + dev tools + Gazebo bridge)
#   2. PX4 build dependencies and Gazebo Harmonic (PX4's own setup script, no ARM toolchain)
# Run as your normal user; it calls sudo itself and will ask for your password.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_SETUP="$ROOT/PX4-Autopilot/Tools/setup/ubuntu.sh"

if [[ $EUID -eq 0 ]]; then
	echo "Run this as your normal user, not with sudo." >&2
	exit 1
fi
[[ -f "$PX4_SETUP" ]] || { echo "PX4 checkout not found at $ROOT/PX4-Autopilot" >&2; exit 1; }

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

sudo -v

step "1/3 Base tools"
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
	curl gnupg lsb-release software-properties-common mesa-utils
sudo add-apt-repository -y universe

step "2/3 ROS 2 Jazzy"
if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
	TMP="$(mktemp -d)"
	VER="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
		| grep -F '"tag_name"' | awk -F'"' '{print $4}')"
	[[ -n "$VER" ]] || { echo "Could not look up the ros-apt-source release." >&2; exit 1; }
	CODENAME="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")"
	curl -fL -o "$TMP/ros2-apt-source.deb" \
		"https://github.com/ros-infrastructure/ros-apt-source/releases/download/${VER}/ros2-apt-source_${VER}.${CODENAME}_all.deb"
	sudo dpkg -i "$TMP/ros2-apt-source.deb"
	rm -rf "$TMP"
fi
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
	ros-jazzy-desktop ros-dev-tools ros-jazzy-ros-gz \
	libceres-dev # OpenVINS (ros2_ws/src/open_vins)

step "3/3 PX4 dependencies + Gazebo Harmonic"
# Installed after ROS so pip keeps Ubuntu's numpy/empy instead of pulling newer ones.
bash "$PX4_SETUP" --no-nuttx

step "Done"
echo "INSTALL_SYSTEM_OK"
