#!/bin/bash
# Replay a bench recording through the laptop's OpenVINS (Jazzy, ros2_ws) in real time.
#   real/laptop/replay_laptop.sh <rec dir> <cfg dir> <out dir> [ROS domain id]
# <cfg dir> holds estimator_config.yaml, kalibr_imu_chain.yaml, kalibr_imucam_chain.yaml (make sets with
# real/kalibr/ov_calib_configs.py, or copy real/openvins_bench/ + a camera file). Writes <out dir>/log.txt
# (OpenVINS output) and <out dir>/est.txt (timestamped states: save_total_state; OpenVINS reads that and
# filepath_est only as ROS parameters, the yaml keys are ignored). Score with
# real/laptop/ov_loop_score.py <out dir> (closed loop) or real/kalibr/ov_vs_target.py (AprilGrid).
# Several replays can run at once on different domain ids (4 in parallel was fine on this laptop);
# results vary run to run (OpenVINS is threaded), so compare configs on 2+ runs each.
REC=$1; CFG=$2; OUT=$3; export ROS_DOMAIN_ID=${4:-0} ROS_LOCALHOST_ONLY=1
[ -d "$REC" ] && [ -f "$CFG/estimator_config.yaml" ] && [ -n "$OUT" ] || { sed -n 2,10p "$0"; exit 1; }
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); rm -f "$OUT/est.txt"
source /opt/ros/jazzy/setup.bash; source "$(dirname "$0")/../../ros2_ws/install/setup.bash"
ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf -p config_path:="$CFG/estimator_config.yaml" \
  -p verbosity:=INFO -p use_stereo:=true -p max_cameras:=2 -p save_total_state:=true \
  -p filepath_est:="$OUT/est.txt" -p filepath_std:="$OUT/std.txt" -p filepath_gt:="$OUT/gt.txt" > "$OUT/log.txt" 2>&1 &
P=$!
sleep 5
ros2 bag play "$REC" --topics /fmu_imu /camera/infra1/image_rect_raw /camera/infra2/image_rect_raw < /dev/null > /dev/null 2>&1
# Stop the node itself, not only `ros2 run`: killing the wrapper left run_subscribe_msckf running (47 of
# them found on 2026-11-21, some days old). Each kept processing every later replay on its ROS domain,
# loading the CPU of every laptop replay since. The est.txt path is unique to this run.
sleep 2; pkill -INT -f "filepath_est:=$OUT/est.txt" ; kill -INT $P 2>/dev/null; sleep 3
pkill -9 -f "filepath_est:=$OUT/est.txt" ; kill -9 $P 2>/dev/null; true
