#!/usr/bin/env python3
"""The cheaper data path of 2026-12-30: no rclpy executor, small pictures on DDS, half-size belly tracking, native kernels on the Nano.

  python3 -m pytest real/laptop/test_lean_pipeline.py

What each test protects: the cheap way must hand the algorithms the same numbers as before, or (belly tracker) fall back to the old way
where it does not. docs/journal/2026-12-30_cpu-budget.md has the measurements.
"""
import os
import subprocess
import sys
import types
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for d in ("real/jetson", "real/loopclose"):
    sys.path.insert(0, os.path.join(ROOT, d))

import belly_flow  # noqa: E402
import bench_ctl  # noqa: E402
import obstacle_px4  # noqa: E402
import px4_cdr  # noqa: E402
import rs_ir_pub  # noqa: E402
from depth_obstacle import Obstacles  # noqa: E402

CAP = os.path.join(ROOT, "data_bench/depth_cap/depth_cap_desk.npz")


def loop_with(ok=lambda: True):
    return px4_cdr.LeanLoop(types.SimpleNamespace(context=types.SimpleNamespace(ok=ok)))


class TestLeanLoop(unittest.TestCase):
    def run_steps(self, loop, times):
        return [loop.step(t) for t in times]

    def test_first_call_after_one_period_then_on_the_grid(self):
        loop, got = loop_with(), []
        loop.create_timer(0.1, lambda: got.append(now[0]))
        now = [0.0]
        for k in range(100):
            now[0] = 10.0 + 0.01 * k
            loop.step(now[0])
        self.assertAlmostEqual(got[0], 10.1, delta=0.011)
        self.assertEqual(len(got), 9)

    def test_a_late_timer_runs_once_and_keeps_its_grid(self):
        loop, n = loop_with(), []
        loop.create_timer(0.1, lambda: n.append(1))
        loop.step(0.0)
        self.assertAlmostEqual(loop.step(0.57), 0.6)        # five periods missed: one call, next one on the old grid
        self.assertEqual(len(n), 1)

    def test_a_slow_callback_does_not_starve_the_others(self):
        t = [0.0]
        loop, a, b = loop_with(), [], []

        def slow():
            t[0] += 0.3
            a.append(1)
        loop.create_timer(0.05, slow)
        loop.create_timer(0.2, lambda: b.append(1))
        with mock.patch("time.monotonic", lambda: t[0]), mock.patch("time.sleep", lambda s: t.__setitem__(0, t[0] + s)):
            loop._node.context.ok = lambda: t[0] < 6.0
            loop.spin()
        self.assertGreaterEqual(len(b), 15)

    def test_an_error_in_a_timer_ends_the_loop_like_rclpy_spin(self):
        loop = loop_with()
        loop.create_timer(0.001, lambda: 1 / 0)
        self.assertRaises(ZeroDivisionError, loop.spin)

    def test_shutdown_ends_it(self):
        n = [0]

        def ok():
            n[0] += 1
            return n[0] < 4
        loop = loop_with(ok)
        loop.create_timer(0.002, lambda: None)
        loop.spin()
        self.assertEqual(n[0], 4)


class TestSmallPictures(unittest.TestCase):
    def depth(self):
        """Real pictures of a desk if they are here, and always a made-up room: wall 3 m away, a post, the floor."""
        real = [np.array(d) for d in np.load(CAP)["depth"][:6]] if os.path.exists(CAP) else []
        rng = np.random.RandomState(1)
        d = np.full((480, 640), 3000, np.uint16)
        d[:, 100:220], d[380:] = 1300, 900
        return real + [(d + rng.randint(0, 40, d.shape)).astype(np.uint16) for _ in range(3)]

    def test_obstacles_from_every_fourth_pixel_are_the_same(self):
        """obstacle_px4.py on /camera/depth/small = on the 640x480 topic, bin for bin."""
        kw = dict(rmin=0.35, above=0.5, mount_pitch_deg=8.6, cam_dz=0.06, cam_dx=0.1, fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=2)
        big = Obstacles(fx=385.0, fy=385.0, cx=320.0, cy=240.0, w=640, h=480, step=4, **kw)
        small = Obstacles(fx=96.25, fy=96.25, cx=80.0, cy=60.0, w=160, h=120, step=1, **kw)
        for d in self.depth():
            for roll, pitch, h in ((0.0, 0.0, 1.0), (0.1, -0.08, 1.4)):
                np.testing.assert_array_equal(big.distances(d, roll, pitch, h), small.distances(d[::4, ::4].copy(), roll, pitch, h))

    def test_depth_slice_for_the_map_lock_is_the_same(self):
        """pos_supervisor.py --depth-vlidar on the small topic: same points, NumPy and native."""
        from gpu import accel
        for backend in ("numpy", "cpp") if os.path.exists(os.path.join(ROOT, "real/jetson/gpu/libdrone_gpu_cpu.so")) else ("numpy",):
            n = 0
            for d in self.depth():
                for roll, pitch, h in ((0.0, 0.0, 1.0), (0.05, -0.1, 1.3)):
                    a, b = (accel.depth_virtual_lidar(q, roll=roll, pitch=pitch, hagl=h, step=max(1, q.shape[1] // 160), backend=backend)[0]
                            for q in (d, d[::4, ::4]))
                    self.assertEqual(a.shape, b.shape)
                    np.testing.assert_allclose(a, b, atol=2e-3)
                    n += len(a)
            self.assertGreater(n, 50)

    def test_frozen_and_empty_picture_checks_look_at_the_same_pixels(self):
        for d in self.depth():
            s = d[::4, ::4]
            a, b = {}, {}
            for pic_a, pic_b in ((d, s), (d, s)):
                self.assertEqual(obstacle_px4.same_picture(a, pic_a), obstacle_px4.same_picture(b, pic_b))
            np.testing.assert_array_equal(a["depth_sample"], b["depth_sample"])
            for frac in (0.02, 0.5, 0.9):
                self.assertEqual(obstacle_px4.too_few(d, frac), obstacle_px4.too_few(s, frac))

    def test_publisher_takes_every_fourth_pixel(self):
        class Img:
            def __init__(self):
                self.header = types.SimpleNamespace(stamp=types.SimpleNamespace(sec=0, nanosec=0), frame_id="")
                self.data = None
        d = self.depth()[0]
        b = rs_ir_pub._ImageBuf(Img, 160, 120, "f", "16UC1", 2)
        m = b.sub_from(d, 12.5, 640, 480, 4)
        np.testing.assert_array_equal(np.frombuffer(m.data, np.uint16).reshape(m.height, m.width), d[::4, ::4])
        self.assertEqual((m.step, m.header.stamp.sec, m.header.stamp.nanosec), (320, 12, 500000000))

    def test_full_pictures_only_for_a_listener(self):
        self.assertFalse(rs_ir_pub._listened(types.SimpleNamespace(get_subscription_count=lambda: 0)))
        self.assertTrue(rs_ir_pub._listened(types.SimpleNamespace(get_subscription_count=lambda: 1)))
        self.assertTrue(rs_ir_pub._listened(object()))          # cannot tell: send

    def test_camera_file_for_half_size_pictures(self):
        """OpenVINS divides the same numbers by 2 itself with downsample_cameras: true (VioManagerOptions.h)."""
        s = open(os.path.join(ROOT, "real/openvins_bench/imucam_kalibr_drone_20261202.yaml")).read()
        h = rs_ir_pub.halve_calib(s)
        for a, b in zip(s.split("\n"), h.split("\n")):
            if "intrinsics:" in a or "resolution:" in a:
                x, y = (np.array([float(v) for v in ln.split("[")[1].split("]")[0].split(",")]) for ln in (a, b))
                np.testing.assert_array_equal(x / 2.0, y)
            elif "rostopic:" in a:
                self.assertEqual(b.strip(), a.strip().replace("/image_rect_raw", "/half"))
            else:
                self.assertEqual(a, b)
        self.assertRaises(ValueError, rs_ir_pub.halve_calib, h)     # already halved
        self.assertRaises(ValueError, rs_ir_pub.halve_calib, "cam0:\n  resolution: [640, 480]\n")

    def test_launch_script_switches_every_reader_together(self):
        s = open(os.path.join(ROOT, "real/jetson/vio_bench.sh")).read()
        for part in ("--cam-topic /camera/infra1/half", "--depth-topic /camera/depth/small", "--topic /camera/infra1/half --src-width 320 --src-height 240",
                     "kalibr_imucam_half.yaml", "downsample_cameras: false", '-e SMALL_PICS="$SMALL_PICS"', "RS_ARR+=(--full-pics)"):
            self.assertIn(part, s)


def floor(rng, n_marks, size=2400):
    g = np.full((size, size), 110, np.uint8)
    for _ in range(n_marks):
        x, y = rng.randint(0, size, 2)
        cv2.circle(g, (int(x), int(y)), int(rng.randint(3, 9)), int(rng.randint(30, 220)), -1)
    return cv2.GaussianBlur(g, (5, 5), 1.0)


class TestAutoTracker(unittest.TestCase):
    def fly(self, tr, tex, n=60, v=6.0):
        rng, out = np.random.RandomState(3), []
        for k in range(n):
            x, y = int(300 + v * k), 500
            g = tex[y:y + 360, x:x + 640]
            g = np.clip(g + rng.normal(0, 1.5, g.shape), 0, 255).astype(np.uint8)
            out.append(tr.step(g, k / 15.0))
        return np.array(out, float)

    def test_half_size_reads_the_same_motion_on_a_marked_floor(self):
        tex = floor(np.random.RandomState(0), 9000)
        a, b = self.fly(belly_flow.Tracker(640, 360), tex), self.fly(belly_flow.AutoTracker(640, 360), tex)
        self.assertTrue(np.isfinite(b[2:, 0]).all())
        s = np.hypot(b[2:, 0], b[2:, 1]).mean() / np.hypot(a[2:, 0], a[2:, 1]).mean()
        self.assertAlmostEqual(s, 1.0, delta=0.02)

    def test_bare_floor_brings_the_full_size_in_without_a_lost_frame(self):
        tr = belly_flow.AutoTracker(640, 360)
        real, calls = tr.half.step, []

        def poor(g, t, d=0.0):
            r = real(g, t, d)
            calls.append(t)
            return r[:3] + (13,)            # few inliers
        tr.half.step = poor
        r = self.fly(tr, floor(np.random.RandomState(0), 9000), n=30)
        self.assertIs(tr.cur, tr.full)
        self.assertLess(len(calls), 6)
        self.assertTrue(np.isfinite(r[1:, 0]).all())

    def test_goes_back_to_half_size_and_waits_longer_after_a_failed_try(self):
        tr = belly_flow.AutoTracker(640, 360)
        g = np.zeros((360, 640), np.uint8)
        nin = {"half": 40, "full": 60}
        for name in nin:
            t = getattr(tr, name)
            t.last_mode = "klt"
            t.step = lambda g, t_, d=0.0, n=name: (0.0, 0.0, 0.0, nin[n])
        used = []

        def run(t0, t1):
            for k in range(int(t0 * 15), int(t1 * 15)):
                tr.step(g, k / 15.0)
                used.append((k / 15.0, tr.scale))
        run(0, 1)
        nin["half"] = 12
        run(1, 60)
        starts = [b[0] for a, b in zip(used, used[1:]) if a[1] == 1 and b[1] == 2]
        gaps = np.diff(starts)
        self.assertGreaterEqual(len(starts), 3)
        self.assertTrue((gaps[1:] > 1.4 * gaps[:-1]).all() or gaps[-1] > 20, gaps)
        nin["half"] = 40
        run(60, 100)
        self.assertEqual(tr.scale, 2)


class TestRecorderAndKernels(unittest.TestCase):
    def test_flight_bag_has_the_imu_only_with_pictures(self):
        with mock.patch.object(bench_ctl.os.path, "exists", lambda p: False):
            self.assertNotIn("/fmu_imu", bench_ctl.flight_topics(False))
            self.assertIn("/fmu_imu", bench_ctl.flight_topics(True))
            self.assertIn("/camera/infra2/image_rect_raw", bench_ctl.flight_topics(True))
        with mock.patch.object(bench_ctl.os.path, "exists", lambda p: p.endswith(".ir_ram")):
            self.assertIn("/fmu_imu", bench_ctl.flight_topics(False))

    @unittest.skipUnless(os.path.exists(os.path.join(ROOT, "real/jetson/gpu/libdrone_gpu_cpu.so")), "make -C real/jetson/gpu cpu")
    def test_native_kernels_pass_their_self_test(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "real/jetson/gpu/selftest.py")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(r.returncode, 0, r.stdout.decode())


if __name__ == "__main__":
    unittest.main()


def test_sim_hit_check_sees_a_crate_and_not_a_commanded_turn():
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "sim_hit_check.py")
    spec = importlib.util.spec_from_file_location("sim_hit_check", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    t = np.arange(0.0, 30.0, 0.02)
    want = np.where((t > 5) & (t < 9), 90.0, 0.0)           # a fast turn that was asked for
    up = np.where(t < 2.0, 0.0, 1.2)
    rate = want + 5.0 * np.sin(t)
    assert m.find_hits(t, rate, want, up) == []
    hit = rate.copy()
    hit[(t > 20.0) & (t < 20.2)] += 300.0
    hit[(t > 20.5) & (t < 20.6)] -= 200.0                    # bounces: one hit, not two
    hit[t < 1.0] += 500.0                                    # on the ground: put down hard, not a hit
    h = m.find_hits(t, hit, want, up)
    assert len(h) == 1 and abs(h[0][0] - 20.0) < 0.05 and h[0][1] > 290.0
