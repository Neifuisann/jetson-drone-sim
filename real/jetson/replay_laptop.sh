#!/bin/bash
# replay_laptop.sh <rec dir> <cfg dir> <log> <domain id>: laptop OpenVINS (Jazzy ros2_ws) on a bench bag, real time.
REC=$1; CFG=$2; LOG=$3; export ROS_DOMAIN_ID=$4 ROS_LOCALHOST_ONLY=1
source /opt/ros/jazzy/setup.bash; source /home/neifui/Desktop/jetson/ros2_ws/install/setup.bash
ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf -p config_path:=$CFG/estimator_config.yaml \
  -p verbosity:=INFO -p use_stereo:=true -p max_cameras:=2 > $LOG 2>&1 &
P=$!
sleep 5
ros2 bag play $REC < /dev/null > /dev/null 2>&1
sleep 2; kill -INT $P; sleep 2; kill -9 $P 2>/dev/null; true
