#!/usr/bin/env python3
"""Write a Basalt calibration + VIO config from the Kalibr files used by OpenVINS on the bench.

  python3 real/basalt/make_calib.py <out dir> [--imu ov|basalt] [--set key=value ...]

- Cameras: plain pinhole with the Kalibr K (bag_to_euroc.py undistorts the images onto that K).
- T_imu_cam = inv(Kalibr T_cam_imu) for each IR camera.
- cam_time_offset_ns 0: bag_to_euroc.py already moved image stamps into IMU time (--td).
- IMU noise: Basalt reads continuous-time densities (it multiplies by sqrt(rate) itself), the same
  units as Kalibr. --imu ov (default) = OpenVINS's bench values (kalibr_imu_chain.yaml, 3x the sim's
  BMI088-like values); --imu basalt = Basalt's EuRoC values (accel 0.016, gyro 0.000282).
- Biases start at 0 (the Omnibus accel was calibrated 2026-11-21; gyro bias 2-6 mrad/s is estimated).
- config.json = Basalt's upstream EuRoC config (data/euroc_config.json at the pinned commit) with
  optional overrides, e.g. --set config.vio_max_states=5.
"""
import argparse, json, os

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--imu", default="ov")
p.add_argument("--set", action="append", default=[])
p.add_argument("--kalibr", default=os.path.join(HERE, "../openvins_bench/imucam_kalibr_20261120.yaml"))
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
k = yaml.safe_load(open(a.kalibr).read().replace("%YAML:1.0", ""))
an, gn, ab, gb = {"ov": (0.008, 0.0011, 0.0012, 0.00006), "basalt": (0.016, 0.000282, 0.001, 0.0001)}[a.imu]

T_imu_cam, intr = [], []
for i in (0, 1):
    c = k["cam%d" % i]
    T = np.linalg.inv(np.array(c["T_cam_imu"]))
    qx, qy, qz, qw = R.from_matrix(T[:3, :3]).as_quat()
    T_imu_cam.append(dict(px=T[0, 3], py=T[1, 3], pz=T[2, 3], qx=qx, qy=qy, qz=qz, qw=qw))
    fx, fy, cx, cy = c["intrinsics"]
    intr.append({"camera_type": "pinhole", "intrinsics": dict(fx=fx, fy=fy, cx=cx, cy=cy)})

ident = dict(px=0.0, py=0.0, pz=0.0, qx=0.0, qy=0.0, qz=0.0, qw=1.0)
flat = {"value0": 0, "value1": 50000000000, "value2": [[1.0]] * 15}   # no vignetting (unused by VIO)
calib = {"value0": {
    "T_imu_cam": T_imu_cam, "intrinsics": intr, "resolution": [[640, 480], [640, 480]],
    "vignette": [flat, flat],
    "calib_accel_bias": [0.0] * 9, "calib_gyro_bias": [0.0] * 12, "imu_update_rate": 200.0,
    "accel_noise_std": [an] * 3, "gyro_noise_std": [gn] * 3,
    "accel_bias_std": [ab] * 3, "gyro_bias_std": [gb] * 3,
    "T_mocap_world": ident, "T_imu_marker": ident,
    "mocap_time_offset_ns": 0, "mocap_to_imu_offset_ns": 0, "cam_time_offset_ns": 0}}
json.dump(calib, open(os.path.join(a.out, "calib.json"), "w"), indent=2)

cfg = json.load(open(os.path.join(HERE, "euroc_config.json")))
for kv in a.set:
    key, val = kv.split("=", 1)
    old = cfg["value0"][key]   # KeyError on a typo, on purpose
    cfg["value0"][key] = type(old)(val) if not isinstance(old, bool) else val.lower() in ("1", "true")
json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=4)
print("%s: imu %s, overrides %s" % (a.out, a.imu, a.set or "none"))
