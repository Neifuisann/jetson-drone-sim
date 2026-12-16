#!/bin/bash
# Copy the build context from this repo to the Jetson (ssh host "jetson")
# and build the image there:  real/jetson/sync.sh [--build]
# JETSON_HOST=neifui@10.5.0.2 real/jetson/sync.sh   same over the wfb-ng radio or Wi-Fi (field, cable out; the
#   flight console's Sync fix does this by itself). Scripts only: --build over the radio takes far too long.
set -e
J=${JETSON_HOST:-jetson}
SO=${JETSON_SSH_OPTS:-}   # e.g. "-o HostKeyAlias=192.168.55.1" over Wi-Fi (real/laptop/jetson_link.py)
cd "$(dirname "$0")/../.."
ssh $SO "$J" 'mkdir -p ~/drone_ws/src'
if [ -d ros2_ws/src/px4_msgs ]; then rsync -e "ssh $SO" -a --delete --exclude build --exclude .git ros2_ws/src/px4_msgs "$J":~/drone_ws/src/; fi
if [ -d Micro-XRCE-DDS-Agent ]; then rsync -e "ssh $SO" -a --delete --exclude build --exclude .git Micro-XRCE-DDS-Agent "$J":~/drone_ws/; fi
rsync -e "ssh $SO" -a real/jetson/Dockerfile real/jetson/run.sh real/jetson/setup_lidar_pins.sh "$J":~/drone_ws/
ssh $SO "$J" 'mkdir -p ~/drone_ws/scripts'
rsync -e "ssh $SO" -a scripts/px4_imu_to_ros.py real/jetson/ydlidar_s2.py real/jetson/scan_view.py "$J":~/drone_ws/scripts/
rsync -e "ssh $SO" -a real/jetson/fc_mavlink_imu.py real/jetson/rs_ir_pub.py real/jetson/rs_usb_check.py real/jetson/rs_alt_ae_probe.py real/jetson/setup_wifi_dongle.sh real/jetson/install_8821cu.sh real/jetson/install_8812eu.sh real/jetson/wifi_mode.sh real/jetson/wifi_watchdog.sh real/jetson/wifi_cap.sh real/jetson/vio_view.py real/jetson/vio_mavlink.py real/jetson/depth_obstacle.py "$J":~/drone_ws/scripts/
# PX4 (Kakute) side, docs/vio-px4.md + docs/lidar-loc.md; scan_loc.py is the lidar map library (numpy only on the Jetson)
rsync -e "ssh $SO" -a real/jetson/belly_flow.py real/jetson/belly_vel.py real/jetson/belly_calib.json "$J":~/drone_ws/scripts/
rsync -e "ssh $SO" -a real/jetson/px4_cdr.py real/jetson/vio_px4.py real/jetson/pos_supervisor.py real/jetson/obstacle_px4.py real/jetson/lidar_loc.py real/loopclose/scan_loc.py real/jetson/imu_health.py "$J":~/drone_ws/scripts/
rsync -e "ssh $SO" -a real/jetson/rth.py real/jetson/pad.py real/jetson/offboard_exec.py real/jetson/mission_nav.py real/jetson/offboard_node.py "$J":~/drone_ws/scripts/
# Kakute on the Jetson's USB: fc_tcp_relay.py gives laptop tools (real/laptop/px4_params.py) its MAVLink;
# flashing from the Jetson needs pyserial (pure Python, from this laptop) and PX4's px_uploader.py
rsync -e "ssh $SO" -a real/jetson/fc_tcp_relay.py real/jetson/lidar_check.py real/jetson/cam_tilt_check.py "$J":~/drone_ws/scripts/
ssh $SO "$J" 'mkdir -p ~/drone_ws/pylib ~/drone_ws/firmware'
rsync -e "ssh $SO" -a /usr/lib/python3/dist-packages/serial "$J":~/drone_ws/pylib/
if [ -f PX4-Autopilot/Tools/px_uploader.py ]; then rsync -e "ssh $SO" -a PX4-Autopilot/Tools/px_uploader.py "$J":~/drone_ws/firmware/; fi
rsync -e "ssh $SO" -a real/jetson/wfb_drone.sh real/jetson/belly_cam.sh real/jetson/bench_ctl.py real/jetson/ir_tap.py real/jetson/install_wfb.sh "$J":~/drone_ws/scripts/
# boot without the UPS (docs/jetson.md "Boot and power loss"): harden_boot.sh installs the unit
rsync -e "ssh $SO" -a real/jetson/vio_autostart.py real/jetson/vio_start_timing.py real/jetson/vio-autostart.service real/jetson/harden_boot.sh "$J":~/drone_ws/scripts/
rsync -e "ssh $SO" -a real/jetson/vio_bench.sh real/jetson/replay_jetson.sh "$J":~/drone_ws/
# RL policy in shadow mode (docs/rl-policy.md): the numpy forward pass, the shadow node and the
# exported weights (copy the chosen run's policy.npz to real/jetson/rl_policy.npz first; git-ignored)
rsync -e "ssh $SO" -a real/jetson/rl_policy_np.py real/jetson/rl_shadow.py "$J":~/drone_ws/scripts/
if [ -f real/jetson/rl_policy.npz ]; then rsync -e "ssh $SO" -a real/jetson/rl_policy.npz "$J":~/drone_ws/scripts/; fi
rsync -e "ssh $SO" -a --exclude kalibr_imucam_chain.yaml real/openvins_bench "$J":~/drone_ws/
if [ "$1" = "--build" ]; then
	ssh $SO "$J" 'cd ~/drone_ws && docker build -t drone-ros:humble .'
fi
# --vio: OpenVINS image (drone-ros:vio) on top of drone-ros:humble, see Dockerfile.vio.
# It carries release/1.17 px4_msgs: run real/jetson/px4_msgs_update.sh <PX4 tree> afterwards for the FC's own.
# OpenVINS source = the repo's pinned checkout minus the Jazzy header patch (Humble has no
# cv_bridge.hpp); ov_data/ov_eval/docs left out. Ceres 2.0.0 from GitHub, cached in ~/drone_ws.
if [ "$1" = "--vio" ]; then
	tmp=$(mktemp -d)
	rsync -a --exclude .git --exclude build --exclude ov_data --exclude ov_eval --exclude docs \
		--exclude 'Dockerfile_*' ros2_ws/src/open_vins "$tmp/"
	(cd "$tmp/open_vins" && patch -R -p1 -s < "$OLDPWD/sim/patches/open_vins-jazzy-headers.patch")
	ssh $SO "$J" 'mkdir -p ~/drone_ws/ov_src'
	rsync -e "ssh $SO" -a --delete "$tmp/open_vins" "$J":~/drone_ws/ov_src/
	rm -rf "$tmp"
	ssh $SO "$J" 'test -f ~/drone_ws/ceres-solver-2.0.0.tar.gz' || {
		curl -sL -o /tmp/ceres-solver-2.0.0.tar.gz https://github.com/ceres-solver/ceres-solver/archive/refs/tags/2.0.0.tar.gz
		rsync -e "ssh $SO" -a /tmp/ceres-solver-2.0.0.tar.gz "$J":~/drone_ws/
	}
	ssh $SO "$J" 'mkdir -p ~/drone_ws/px4_imu_cpp'
	rsync -e "ssh $SO" -a real/jetson/px4_imu_to_ros.cpp "$J":~/drone_ws/px4_imu_cpp/
	ssh $SO "$J" 'cat > ~/drone_ws/px4_imu_cpp/CMakeLists.txt << "EOF"
cmake_minimum_required(VERSION 3.8)
project(px4_imu_cpp)
set(CMAKE_CXX_STANDARD 17)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(px4_msgs REQUIRED)
add_executable(px4_imu_to_ros px4_imu_to_ros.cpp)
ament_target_dependencies(px4_imu_to_ros rclcpp sensor_msgs px4_msgs)
EOF'
	rsync -e "ssh $SO" -a real/jetson/Dockerfile.vio "$J":~/drone_ws/
	ssh $SO "$J" 'cd ~/drone_ws && docker build -f Dockerfile.vio -t drone-ros:vio .'
fi
