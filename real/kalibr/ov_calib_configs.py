"""Write OpenVINS config dirs FAC / INTR / KAL (factory, Kalibr intrinsics only, full Kalibr 2026-11-20) per
timeshift into <out>/<name>_<shift ms>/, for replay_laptop.sh.  python3 real/kalibr/ov_calib_configs.py <out> 0.0135 ..."""
import os, shutil, sys
import numpy as np
J = "/home/neifui/Desktop/jetson"
BASE = J + "/data_bench/rec_20261119_174217"          # current estimator + IMU noise settings
out = sys.argv[1]
R_bench = np.array([[0.9978, -0.0470, -0.0458], [-0.0476, -0.0368, -0.9982], [0.0452, 0.9982, -0.0390]])
T_fac0 = np.eye(4); T_fac0[:3, :3] = R_bench
T_c1c0_fac = np.eye(4); T_c1c0_fac[0, 3] = -0.04994
fac_K = [384.9584, 384.9584, 316.3720, 237.9373]; zero = [0.0] * 4
# Kalibr 2026-11-20 (real/kalibr/results_20261120/k1-camchain-imucam.yaml)
K0 = [393.90665573540673, 393.3649992667825, 315.76210456019334, 236.0624715278149]
D0 = [0.05306052647908383, -0.03237423306695181, -0.0028931369903553244, -0.0002944736612907098]
K1 = [394.5585868740045, 394.1004678100515, 308.71508644121576, 232.34754659009727]
D1 = [0.04116027385309463, 0.02002295408919048, -0.004388231412970274, -0.004489110294434745]
T_kal0 = np.array([[0.999495193310725, 0.02355560453346514, -0.021318819006224624, 0.08699510024036798],
                   [-0.020113428801917334, -0.050275321064701284, -0.9985328447645936, 0.060211971421944246],
                   [-0.024592855275208898, 0.9984575732533179, -0.049776157771652396, 0.006277951485808388], [0, 0, 0, 1]])
T_kal1 = np.array([[0.9988417516335365, 0.042200181492254976, -0.023114927550607296, 0.037028819674604786],
                   [-0.021349626077402276, -0.04181358396043178, -0.9988973008586716, 0.060126477852287544],
                   [-0.043120165352236166, 0.9982338247516988, -0.040864195349855525, 0.00473470494254973], [0, 0, 0, 1]])
T_c1c0_kal = T_kal1 @ np.linalg.inv(T_kal0)
cfgs = {
    "FAC": (T_fac0, T_c1c0_fac @ T_fac0, fac_K, zero, fac_K, zero),
    "INTR": (T_fac0, T_c1c0_kal @ T_fac0, K0, D0, K1, D1),
    "KAL": (T_kal0, T_kal1, K0, D0, K1, D1),
}
def cam(name, T, K, D, topic, shift, other):
    m = "\n".join("    - [%s]" % ", ".join("%.9f" % v for v in row) for row in T)
    return ("%s:\n  T_cam_imu:\n%s\n  cam_overlaps: [%d]\n  camera_model: pinhole\n  distortion_coeffs: [%s]\n"
            "  distortion_model: radtan\n  intrinsics: [%s]\n  resolution: [640, 480]\n  rostopic: %s\n"
            "  timeshift_cam_imu: %.4f\n") % (name, m, other, ", ".join(map(repr, D)), ", ".join(map(repr, K)), topic, shift)
for shift in map(float, sys.argv[2:]):
    for n, (T0, T1, k0, d0, k1, d1) in cfgs.items():
        d = os.path.join(out, "%s_%.1f" % (n, shift * 1000)); os.makedirs(d, exist_ok=True)
        for f in ("estimator_config.yaml", "kalibr_imu_chain.yaml"): shutil.copy(os.path.join(BASE, f), d)
        open(os.path.join(d, "kalibr_imucam_chain.yaml"), "w").write("%YAML:1.0\n" +
            cam("cam0", T0, k0, d0, "/camera/infra1/image_rect_raw", shift, 1) +
            cam("cam1", T1, k1, d1, "/camera/infra2/image_rect_raw", shift, 0))
        print(d)
