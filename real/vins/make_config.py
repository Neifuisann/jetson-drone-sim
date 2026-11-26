#!/usr/bin/env python3
"""Write a VINS-Fusion stereo+IMU config from the OpenVINS Kalibr files used on the bench.

  python3 real/vins/make_config.py <out dir> [--td 0.0148] [--imu ov|euroc] [--loop 0|1]

Camera intrinsics, distortion and T_cam_imu come from real/openvins_bench/imucam_kalibr_20261120.yaml;
VINS wants body_T_cam = inv(T_cam_imu). td is VINS's t_imu = t_cam + td, the same sign as Kalibr's
timeshift_cam_imu: 14.8 ms for recordings with mid-exposure stamps (since 2026-11-21), 14.8 ms - E/2
for older ones (10.8 ms at 8000 us). estimate_td is on, so td is only the starting value.
--imu euroc (default) uses VINS's EuRoC values (acc_n 0.1, gyr_n 0.01); --imu ov, OpenVINS's tripled
densities, made the scale run away 3 s into the walk (rec_20261121_120344: 68 m end-to-start, 2 of 2).
--threads 0 (default): with multiple_thread 1 VINS keeps only every 2nd frame (7.5 Hz from 15 Hz).
Tracking matches OpenVINS: 150 points per camera, 15 Hz input.
"""
import argparse, os
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--td", type=float, default=0.0148)
p.add_argument("--imu", default="euroc"); p.add_argument("--threads", type=int, default=0); p.add_argument("--max-cnt", type=int, default=150); p.add_argument("--kalibr",
    default=os.path.join(HERE, "../openvins_bench/imucam_kalibr_20261120.yaml"))
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
txt = open(a.kalibr).read().replace("%YAML:1.0", "")
k = yaml.safe_load(txt)
noise = {"ov": (0.008, 0.0011, 0.0012, 0.00006), "euroc": (0.1, 0.01, 0.001, 0.0001)}[a.imu]


def mat(name, M):
    return "%s: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: d\n   data: [%s]\n" % (
        name, ", ".join("%.9f" % v for v in M.ravel()))


body = []
for i in (0, 1):
    c = k["cam%d" % i]
    fx, fy, cx, cy = c["intrinsics"]; k1, k2, p1, p2 = c["distortion_coeffs"]
    open(os.path.join(a.out, "cam%d.yaml" % i), "w").write(
        "%%YAML:1.0\n---\nmodel_type: PINHOLE\ncamera_name: ir%d\nimage_width: 640\nimage_height: 480\n"
        "distortion_parameters:\n   k1: %.9f\n   k2: %.9f\n   p1: %.9f\n   p2: %.9f\n"
        "projection_parameters:\n   fx: %.9f\n   fy: %.9f\n   cx: %.9f\n   cy: %.9f\n"
        % (i, k1, k2, p1, p2, fx, fy, cx, cy))
    body.append(mat("body_T_cam%d" % i, np.linalg.inv(np.array(c["T_cam_imu"]))))

open(os.path.join(a.out, "vins.yaml"), "w").write("""%%YAML:1.0
imu: 1
num_of_cam: 2
imu_topic: "/fmu_imu"
image0_topic: "/camera/infra1/image_rect_raw"
image1_topic: "/camera/infra2/image_rect_raw"
output_path: "/out/"
cam0_calib: "cam0.yaml"
cam1_calib: "cam1.yaml"
image_width: 640
image_height: 480
estimate_extrinsic: 0
%s%s
multiple_thread: %d
max_cnt: %d
min_dist: 25
freq: 15
F_threshold: 1.0
show_track: 0
flow_back: 1
max_solver_time: 0.04
max_num_iterations: 8
keyframe_parallax: 10.0
acc_n: %g
gyr_n: %g
acc_w: %g
gyr_w: %g
g_norm: 9.805
estimate_td: 1
td: %g
load_previous_pose_graph: 0
pose_graph_save_path: "/out/pose_graph/"
save_image: 0
""" % (body[0], body[1], a.threads, a.max_cnt, noise[0], noise[1], noise[2], noise[3], a.td))
print("wrote", a.out)
