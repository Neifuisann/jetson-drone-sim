#!/bin/bash
# Inside the vins image (called by vins.sh): /rec = ROS 2 bag dir, /cfg = config dir, /out = output dir.
# Converts the bag to ROS 1 once (cached as /rec_cache/<name>.bag), plays it in real time into
# vins_node (+ loop_fusion_node if LOOP=1), then writes /out/est.txt in OpenVINS's est.txt column order
# (t, q xyzw body->world, p) so real/laptop/ov_loop_score.py scores it unchanged.
set -e
source /catkin_ws/devel/setup.bash
BAG=/rec_cache/$REC_NAME.bag   # REC_NAME from vins.sh (the mount point is always /rec_src)
if [ ! -f $BAG ]; then
  rosbags-convert /rec_src --dst $BAG.tmp.bag --include-topic /fmu_imu --include-topic /camera/infra1/image_rect_raw --include-topic /camera/infra2/image_rect_raw
  mv $BAG.tmp.bag $BAG
fi
mkdir -p /out/pose_graph
roscore > /out/roscore.log 2>&1 &
sleep 3
rosrun vins vins_node /cfg/vins.yaml > /out/vins.log 2>&1 &
if [ "$LOOP" = 1 ]; then stdbuf -oL rosrun loop_fusion loop_fusion_node /cfg/vins.yaml > /out/loop.log 2>&1 & fi
sleep 3
rosbag play -q $BAG > /dev/null 2>&1
sleep 5
pkill -INT -f loop_fusion_node || true; pkill -INT -f vins_node || true; sleep 2
python3 - <<'PY'
import os
def conv(src, dst):
    rows = []
    for line in open(src):
        v = [float(x) for x in line.strip().strip(",").split(",") if x.strip()]
        if len(v) >= 8:
            t, px, py, pz, qw, qx, qy, qz = v[:8]
            rows.append("%.9f %.9f %.9f %.9f %.9f %.6f %.6f %.6f" % (t * 1e-9, qx, qy, qz, qw, px, py, pz))
    open(dst, "w").write("# from %s: t q_xyzw(body->world) p\n" % src + "\n".join(rows) + "\n")
    print(dst, len(rows))
# est.txt = the loop-corrected keyframe path when loop_fusion ran, else the odometry; est_vio.txt = odometry
if os.path.exists("/out/vio.csv"): conv("/out/vio.csv", "/out/est_vio.txt")
src = "/out/vio_loop.csv" if os.path.exists("/out/vio_loop.csv") and os.path.getsize("/out/vio_loop.csv") else "/out/vio.csv"
conv(src, "/out/est.txt")
PY
