#!/bin/bash
# replay_jetson.sh <rec dir under ~/drone_ws/data> <config dir under ~/drone_ws> <log name>
# OpenVINS on the Jetson on a bench recording (no camera/FC), real time, in drone-ros:vio.
# Also writes /data/<log name>.est.txt (save_total_state), for real/laptop/ov_loop_score.py after a copy.
REC=$1; CFG=$2; LOG=$3
cd ~/drone_ws  # sync.sh puts this script there
docker run --rm --init --name drone-ros-replay --network host --ipc host -e ROS_LOCALHOST_ONLY=1 -e ROS_DOMAIN_ID=77 \
  -v "$PWD/data:/data" -v "$PWD/$CFG:/cfg" drone-ros:vio bash -c "
ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf -p config_path:=/cfg/estimator_config.yaml \
  -p verbosity:=INFO -p use_stereo:=true -p max_cameras:=2 \
  -p save_total_state:=true -p filepath_est:=/data/$LOG.est.txt -p filepath_std:=/data/$LOG.std.txt -p filepath_gt:=/data/$LOG.gt.txt > /data/$LOG 2>&1 &
sleep 5
ros2 bag play /data/$REC > /dev/null 2>&1
sleep 2; pkill -INT -f '^[^ ]*/run_subscribe_msckf'; sleep 2; pkill -9 -f '^[^ ]*/run_subscribe_msckf'; true"
