#!/usr/bin/env python3
"""Do the native kernels (libdrone_gpu_cpu.so) give the NumPy answers on THIS machine, and how much faster are they?

  python3 selftest.py            prints one line per kernel; exit 0 = all agree, 1 = one differs, 2 = no library

sync.sh runs it on the Jetson after building the library, and switches the library off (renames it) unless it ends with 0: the parity
tests (test_gpu_accel.py) run on the laptop, on AVX2, while the Nano compiles the NEON branches with g++ 7. Python 3.6, numpy, cv2.
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "..", "loopclose")):      # scripts/ on the Jetson; the repo
    if _d not in sys.path:
        sys.path.insert(0, _d)
os.environ["DRONE_GPU_LIB_DIR"] = HERE
from gpu import accel as acc  # noqa: E402


def timed(f, n):
    f()
    t = time.time()
    for _ in range(n):
        r = f()
    return r, (time.time() - t) / n * 1e3


def inputs():
    rng = np.random.RandomState(7)
    depth = np.full((120, 160), 3200, np.uint16)
    depth[:, :50] = 1800
    depth[95:] = 900
    depth[20:60, 90:100] = 1200
    depth = (depth.astype(np.int32) + rng.randint(-15, 16, depth.shape)).astype(np.uint16)
    depth[:10] = 0
    depth[rng.randint(0, 120, 300), rng.randint(0, 160, 300)] = 500
    img = rng.randint(30, 160, (360, 640)).astype(np.uint8)
    img[120:160, 220:280] = 245
    return rng, depth, img


def room():
    """A room with walls inside it, and a 240-point scan taken at a known pose."""
    s, q = np.linspace(-5.0, 5.0, 400), np.linspace(-2.5, 1.8, 180)
    one = np.ones(1)
    pts = np.vstack([np.column_stack([s, -4.0 * one.repeat(400)]), np.column_stack([s, 4.0 * one.repeat(400)]),
                     np.column_stack([-5.0 * one.repeat(400), s * 0.8]), np.column_stack([5.0 * one.repeat(400), s * 0.8]),
                     np.column_stack([2.2 * one.repeat(180), q]), np.column_stack([q - 1.0, 1.8 * one.repeat(180)])])
    pose = np.array([0.45, -0.35, 0.32])
    c, n = math.cos(pose[2]), math.sin(pose[2])
    rel = (pts - pose[:2]).dot(np.array([[c, -n], [n, c]]))
    a, r = np.arctan2(rel[:, 1], rel[:, 0]), np.hypot(rel[:, 0], rel[:, 1])
    b = ((a + math.pi) / (2 * math.pi) * 240).astype(int) % 240
    scan = np.array([rel[k][np.argmin(r[k])] for k in (np.nonzero(b == i)[0] for i in range(240)) if k.size])
    return pts, scan, pose


def main():
    if acc.get_backend("cpp") != "cpp_cpu":
        print("selftest: no libdrone_gpu_cpu.so for this machine")
        return 2
    rng, depth, img = inputs()
    img2 = np.roll(img, 3, axis=1)
    p = np.column_stack([rng.uniform(10, 630, 160), rng.uniform(10, 350, 160)]).astype(np.float32)
    p2 = p + np.float32([3.0, 0.0])
    mask = np.full(img.shape, 255, np.uint8)
    ir = rng.randint(20, 120, (480, 640)).astype(np.uint8)
    ir[100:140, 300:380] = 255
    full = np.full((480, 640), 2500, np.uint16)
    cam = dict(roll=0.08, pitch=-0.06, hagl=1.3, step=1)
    cases = [
        ("depth_obstacles", 30, 0, lambda b: acc.depth_obstacles(depth, backend=b, **cam)[0]),
        ("depth_virtual_lidar", 30, 2e-5, lambda b: acc.depth_virtual_lidar(depth, backend=b, **cam)[1]),
        ("mask_saturated_depth", 30, 0, lambda b: acc.mask_saturated_depth(full, ir, backend=b)[0]),
        ("belly_local_min_eig", 30, 1e-6, lambda b: acc.belly_local_min_eig(img, p, backend=b)),
        ("belly_patch_ncc", 30, 1e-5, lambda b: acc.belly_patch_ncc(img, img2, p, p2, backend=b)),
        ("belly_specular_mask", 30, 0.0, lambda b: acc.belly_specular_mask(img, mask, backend=b)[0]),
    ]
    try:
        import scan_loc as sl
        pts, scan, pose = room()
        gm = sl.GridMap.build(np.vstack([pts, pts]), res=0.05, min_hits=2, pad=2.0)
        prior = pose + np.array([0.14, -0.11, 0.08])

        def icp(b):
            old = os.environ.get("DRONE_GPU_BACKEND")
            os.environ["DRONE_GPU_BACKEND"] = "numpy"       # sl.icp itself: NumPy
            try:
                return (acc.csm_icp_2d(gm, scan, prior, l_char=1.4, zhang_remap=True, backend="cpp") if b == "cpp"
                        else sl.icp(gm, scan, prior, kernel="cauchy", l_char=1.4, zhang_remap=True))["pose"]
            finally:
                os.environ.pop("DRONE_GPU_BACKEND")
                if old is not None:
                    os.environ["DRONE_GPU_BACKEND"] = old
        cases.append(("scan matching (ICP)", 20, 1e-4, icp))
    except ImportError as e:
        print("selftest: no scan_loc.py here, ICP not checked (%s)" % e)
    bad = 0
    for name, n, tol, f in cases:
        try:
            (a, ta), (b, tb) = timed(lambda: np.asarray(f("numpy"), float), n), timed(lambda: np.asarray(f("cpp"), float), n)
            ok = a.shape == b.shape and a.size > 0 and bool(np.isfinite(b).all())
            if ok and "mask" in name:
                d = float(np.mean(a != b))          # share of pixels: the edge of a glare spot may fall a pixel apart
                ok = d < 0.01
            else:
                d = float(np.abs(a - b).max()) if ok else float("nan")
                ok = ok and d <= tol
        except Exception as e:  # noqa: BLE001
            ok, d, ta, tb = False, float("nan"), 0.0, 0.0
            print("selftest: %s: %r" % (name, e))
        bad += not ok
        print("selftest: %-22s %s  NumPy %7.2f ms  native %6.2f ms  difference %.2g" % (name, "ok " if ok else "BAD", ta, tb, d))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
