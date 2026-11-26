#!/bin/bash
# Copy the build context from this repo to the Jetson (ssh host "jetson")
# and build the image there:  real/jetson/sync.sh [--build]
set -e
cd "$(dirname "$0")/../.."
ssh jetson 'mkdir -p ~/drone_ws/src'
rsync -a --delete --exclude build --exclude .git ros2_ws/src/px4_msgs jetson:~/drone_ws/src/
rsync -a --delete --exclude build --exclude .git Micro-XRCE-DDS-Agent jetson:~/drone_ws/
rsync -a real/jetson/Dockerfile real/jetson/run.sh real/jetson/setup_lidar_pins.sh jetson:~/drone_ws/
ssh jetson 'mkdir -p ~/drone_ws/scripts'
rsync -a scripts/px4_imu_to_ros.py real/jetson/ydlidar_s2.py real/jetson/scan_view.py jetson:~/drone_ws/scripts/
rsync -a real/jetson/fc_mavlink_imu.py real/jetson/rs_ir_pub.py real/jetson/rs_usb_check.py real/jetson/setup_wifi_dongle.sh real/jetson/install_8821cu.sh real/jetson/install_8812eu.sh real/jetson/wifi_mode.sh real/jetson/wifi_watchdog.sh real/jetson/wifi_cap.sh real/jetson/vio_view.py real/jetson/vio_mavlink.py real/jetson/depth_obstacle.py jetson:~/drone_ws/scripts/
rsync -a real/jetson/wfb_drone.sh real/jetson/belly_cam.sh real/jetson/bench_ctl.py real/jetson/ir_tap.py real/jetson/install_wfb.sh jetson:~/drone_ws/scripts/
rsync -a real/jetson/vio_bench.sh real/jetson/replay_jetson.sh jetson:~/drone_ws/
# RL policy in shadow mode (docs/rl-policy.md): the numpy forward pass, the shadow node and the
# exported weights (copy the chosen run's policy.npz to real/jetson/rl_policy.npz first; git-ignored)
rsync -a real/jetson/rl_policy_np.py real/jetson/rl_shadow.py jetson:~/drone_ws/scripts/
if [ -f real/jetson/rl_policy.npz ]; then rsync -a real/jetson/rl_policy.npz jetson:~/drone_ws/scripts/; fi
rsync -a --exclude kalibr_imucam_chain.yaml real/openvins_bench jetson:~/drone_ws/
if [ "$1" = "--build" ]; then
	ssh jetson 'cd ~/drone_ws && docker build -t drone-ros:humble .'
fi
# --vio: OpenVINS image (drone-ros:vio) on top of drone-ros:humble, see Dockerfile.vio.
# OpenVINS source = the repo's pinned checkout minus the Jazzy header patch (Humble has no
# cv_bridge.hpp); ov_data/ov_eval/docs left out. Ceres 2.0.0 from GitHub, cached in ~/drone_ws.
if [ "$1" = "--vio" ]; then
	tmp=$(mktemp -d)
	rsync -a --exclude .git --exclude build --exclude ov_data --exclude ov_eval --exclude docs \
		--exclude 'Dockerfile_*' ros2_ws/src/open_vins "$tmp/"
	(cd "$tmp/open_vins" && patch -R -p1 -s < "$OLDPWD/sim/patches/open_vins-jazzy-headers.patch")
	ssh jetson 'mkdir -p ~/drone_ws/ov_src'
	rsync -a --delete "$tmp/open_vins" jetson:~/drone_ws/ov_src/
	rm -rf "$tmp"
	ssh jetson 'test -f ~/drone_ws/ceres-solver-2.0.0.tar.gz' || {
		curl -sL -o /tmp/ceres-solver-2.0.0.tar.gz https://github.com/ceres-solver/ceres-solver/archive/refs/tags/2.0.0.tar.gz
		rsync -a /tmp/ceres-solver-2.0.0.tar.gz jetson:~/drone_ws/
	}
	rsync -a real/jetson/Dockerfile.vio jetson:~/drone_ws/
	ssh jetson 'cd ~/drone_ws && docker build -f Dockerfile.vio -t drone-ros:vio .'
fi
