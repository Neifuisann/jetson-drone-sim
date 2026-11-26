#!/usr/bin/env python3
"""ORB-SLAM3 (v1.0 settings format) from the bench Kalibr file.

  python3 real/orbslam3/make_settings.py <out.yaml> [--save NAME] [--load NAME] [--features 1200]

Unrectified PinHole stereo (ORB-SLAM3 rectifies internally from Stereo.T_c1_c2); IMU.T_b_c1 =
inv(T_cam0_imu); T_c1_c2 = T_cam0_imu * inv(T_cam1_imu). IMU noise = OpenVINS's tripled densities
(kalibr_imu_chain.yaml). --save / --load name an Atlas file (.osa is appended, relative to the cwd,
which orb.sh sets to the output / map dir). No time offset here: export_euroc.py shifts the stamps.
"""
import argparse, os
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--save", default=""); p.add_argument("--load", default="")
p.add_argument("--features", type=int, default=1200); p.add_argument("--fast", default="20,7")
p.add_argument("--kalibr", default=os.path.join(HERE, "../openvins_bench/imucam_kalibr_20261120.yaml"))
a = p.parse_args()
k = yaml.safe_load(open(a.kalibr).read().replace("%YAML:1.0", ""))
T0, T1 = np.array(k["cam0"]["T_cam_imu"]), np.array(k["cam1"]["T_cam_imu"])


def mat(M):
    return "!!opencv-matrix\n  rows: 4\n  cols: 4\n  dt: f\n  data: [%s]" % ", ".join("%.9f" % v for v in M.ravel())


cams = ""
for i in (0, 1):
    c = k["cam%d" % i]; fx, fy, cx, cy = c["intrinsics"]; k1, k2, p1, p2 = c["distortion_coeffs"]
    n = i + 1
    cams += ("Camera%d.fx: %.6f\nCamera%d.fy: %.6f\nCamera%d.cx: %.6f\nCamera%d.cy: %.6f\n"
             "Camera%d.k1: %.9f\nCamera%d.k2: %.9f\nCamera%d.p1: %.9f\nCamera%d.p2: %.9f\n"
             % (n, fx, n, fy, n, cx, n, cy, n, k1, n, k2, n, p1, n, p2))
atlas = ""
if a.load: atlas += 'System.LoadAtlasFromFile: "%s"\n' % a.load
if a.save: atlas += 'System.SaveAtlasToFile: "%s"\n' % a.save
open(a.out, "w").write("""%%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
%sCamera.width: 640
Camera.height: 480
Camera.fps: 15
Camera.RGB: 0
Stereo.ThDepth: 60.0
Stereo.T_c1_c2: %s
IMU.T_b_c1: %s
IMU.InsertKFsWhenLost: 0
IMU.NoiseGyro: 0.0011
IMU.NoiseAcc: 0.008
IMU.GyroWalk: 0.00006
IMU.AccWalk: 0.0012
IMU.Frequency: 200.0
ORBextractor.nFeatures: %d
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: %s
ORBextractor.minThFAST: %s
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
%s""" % (cams, mat(T0 @ np.linalg.inv(T1)), mat(np.linalg.inv(T0)), a.features, a.fast.split(',')[0], a.fast.split(',')[1], atlas))
print("wrote", a.out)
