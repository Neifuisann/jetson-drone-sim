#!/usr/bin/env python3
"""Adversarial audit, seeded fuzzers, concurrency tests, and minimal bug reproducers
for real/jetson/imu_health.py (Dual-IMU health, vibration, impact, gyro watchdog).

Run:
  python3 -m unittest -v real/laptop/test_adversarial_imu_health.py

Covers:
  - Python 3.6.9 AST/stdlib compatibility + zero pymavlink audit
  - Seeded randomized finite fuzzer & CPU budget check (< 0.5 ms p99)
  - CDR1 VehicleImuStatus parser round-trip + header/truncation validation
  - NaN/Inf poisoning of rolling bias sums, pre-arm calibration, baselines, and JSON output (IH-1)
  - Backward clock jump / FC reboot freezing timers, latching recently_airborne, stale dual_ok, and _note_rx_ts (IH-2)
  - _maybe_auto_route() slot swap clip-delta false impact & inverted calibration buffers (IH-3)
  - VehicleImuStatusCdrParser unpack header/min_len validation + write_state_atomic OSError / tmp leak / ROS node resilience (IH-4)
  - Multi-sample clip delta overwrite between 10 Hz step() ticks losing crash clips (IH-5)
  - Relative critical vibration hysteresis recovery & extrapolate_px4_time non-finite guards (IH-6)
  - Concurrent update_imu() + step() thread safety (IH-7)
"""
import ast
import contextlib
import json
import math
import os
import re
import shutil
import stat
import struct
import sys
import tempfile
import threading
import time
import types
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
if JETSON_DIR not in sys.path:
    sys.path.insert(0, JETSON_DIR)

import imu_health as ih  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mk_icm(t_s, vib=1.4, mean_a=(0.0, 0.0, -9.80665), mean_g=(0.0, 0.0, 0.0),
            var_a=(30.0, 30.0, 40.0), var_g=(0.002, 0.002, 0.001),
            clips=(0, 0, 0), g_err=0, raw_rate=7915.0, temp_g=45.0):
    return ih.ImuStatusSample(
        timestamp_s=t_s,
        accel_vibration_metric=vib,
        mean_accel=mean_a,
        mean_gyro=mean_g,
        var_accel=var_a,
        var_gyro=var_g,
        accel_clipping=clips,
        gyro_error_count=g_err,
        accel_raw_rate_hz=raw_rate,
        gyro_raw_rate_hz=raw_rate,
        temperature_gyro=temp_g,
    )


def _mk_bmi(t_s, vib=0.35, mean_a=(0.0, 0.0, -9.80665), mean_g=(0.0, 0.0, 0.0),
            var_a=(0.2, 0.2, 0.3), var_g=(0.0005, 0.0005, 0.0002),
            clips=(0, 0, 0), g_err=0, raw_rate=401.0, temp_g=42.0):
    return ih.ImuStatusSample(
        timestamp_s=t_s,
        accel_vibration_metric=vib,
        mean_accel=mean_a,
        mean_gyro=mean_g,
        var_accel=var_a,
        var_gyro=var_g,
        accel_clipping=clips,
        gyro_error_count=g_err,
        accel_raw_rate_hz=raw_rate,
        gyro_raw_rate_hz=raw_rate,
        temperature_gyro=temp_g,
    )


class _MockVehicleImuStatus(object):
    """Exact CDR1-serializable mock px4_msgs/VehicleImuStatus."""

    def __init__(self):
        self.timestamp = 0
        self.accel_device_id = 0
        self.gyro_device_id = 0
        self.accel_clipping = [0, 0, 0]
        self.gyro_clipping = [0, 0, 0]
        self.accel_error_count = 0
        self.gyro_error_count = 0
        self.accel_rate_hz = 0.0
        self.gyro_rate_hz = 0.0
        self.accel_raw_rate_hz = 0.0
        self.gyro_raw_rate_hz = 0.0
        self.accel_vibration_metric = 0.0
        self.gyro_vibration_metric = 0.0
        self.delta_angle_coning_metric = 0.0
        self.mean_accel = [0.0, 0.0, 0.0]
        self.mean_gyro = [0.0, 0.0, 0.0]
        self.var_accel = [0.0, 0.0, 0.0]
        self.var_gyro = [0.0, 0.0, 0.0]
        self.temperature_accel = 0.0
        self.temperature_gyro = 0.0

    def to_cdr(self, endian="<", hdr=None):
        if hdr is None:
            hdr = b"\x00\x01\x00\x00" if endian == "<" else b"\x00\x00\x00\x00"
        return hdr + struct.pack(
            endian + "Q2I3I3I2I7f3f3f3f3f2f",
            int(self.timestamp),
            int(self.accel_device_id),
            int(self.gyro_device_id),
            int(self.accel_clipping[0]), int(self.accel_clipping[1]), int(self.accel_clipping[2]),
            int(self.gyro_clipping[0]), int(self.gyro_clipping[1]), int(self.gyro_clipping[2]),
            int(self.accel_error_count),
            int(self.gyro_error_count),
            float(self.accel_rate_hz),
            float(self.gyro_rate_hz),
            float(self.accel_raw_rate_hz),
            float(self.gyro_raw_rate_hz),
            float(self.accel_vibration_metric),
            float(self.gyro_vibration_metric),
            float(self.delta_angle_coning_metric),
            float(self.mean_accel[0]), float(self.mean_accel[1]), float(self.mean_accel[2]),
            float(self.mean_gyro[0]), float(self.mean_gyro[1]), float(self.mean_gyro[2]),
            float(self.var_accel[0]), float(self.var_accel[1]), float(self.var_accel[2]),
            float(self.var_gyro[0]), float(self.var_gyro[1]), float(self.var_gyro[2]),
            float(self.temperature_accel),
            float(self.temperature_gyro),
        )


@contextlib.contextmanager
def _fake_ser():
    ser_mod = types.ModuleType("rclpy.serialization")
    ser_mod.serialize_message = lambda m: m.to_cdr()
    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.serialization = ser_mod
    saved = {k: sys.modules.get(k) for k in ("rclpy", "rclpy.serialization")}
    sys.modules["rclpy"] = rclpy_mod
    sys.modules["rclpy.serialization"] = ser_mod
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _run_imu_health_node_harness(cli_args, driver_fn):
    """Run real imu_health.run_ros_node() against a lightweight fake rclpy harness."""
    subs = {}
    timers = []
    destroyed = [False]
    shutdown_cnt = [0]

    class FakeLogger(object):
        def __init__(self):
            self.msgs = []

        def info(self, s):
            self.msgs.append(("info", s))

        def warn(self, s):
            self.msgs.append(("warn", s))

        def error(self, s):
            self.msgs.append(("error", s))

    class FakeNode(object):
        def __init__(self, name):
            self._name = name
            self._logger = FakeLogger()

        def get_name(self):
            return self._name

        def get_logger(self):
            return self._logger

        def create_subscription(self, msg_type, topic, cb, qos, raw=False):
            subs[topic] = (cb, raw)
            return types.SimpleNamespace(topic=topic, cb=cb, raw=raw)

        def create_timer(self, period, cb, clock=None):
            timers.append((period, cb))
            return types.SimpleNamespace(period=period, cb=cb)

        def destroy_node(self):
            destroyed[0] = True

    class VehicleStatus(object):
        MESSAGE_VERSION = 4
        ARMING_STATE_ARMED = 2

    class VehicleLandDetected(object):
        MESSAGE_VERSION = 0

    class VehicleAcceleration(object):
        MESSAGE_VERSION = 0

        def __init__(self):
            self.timestamp = 0
            self.timestamp_sample = 0
            self.xyz = [0.0, 0.0, 0.0]

        def to_cdr(self):
            return b"\x00\x01\x00\x00" + struct.pack(
                "<QQ3f", int(self.timestamp), int(self.timestamp_sample),
                float(self.xyz[0]), float(self.xyz[1]), float(self.xyz[2]),
            )

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.init = lambda *a, **kw: None
    rclpy_mod.ok = lambda: True

    def _shutdown():
        shutdown_cnt[0] += 1

    rclpy_mod.shutdown = _shutdown
    rclpy_mod.spin = lambda node: driver_fn(
        types.SimpleNamespace(node=node, subs=subs, timers=timers, destroyed=destroyed, shutdown_cnt=shutdown_cnt)
    )

    node_mod = types.ModuleType("rclpy.node")
    node_mod.Node = FakeNode

    qos_mod = types.ModuleType("rclpy.qos")
    qos_mod.DurabilityPolicy = types.SimpleNamespace(TRANSIENT_LOCAL=1, VOLATILE=2)
    qos_mod.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
    qos_mod.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1, RELIABLE=2)
    qos_mod.QoSProfile = lambda **kw: types.SimpleNamespace(**kw)

    exec_mod = types.ModuleType("rclpy.executors")
    exec_mod.ExternalShutdownException = type("ExternalShutdownException", (Exception,), {})

    ser_mod = types.ModuleType("rclpy.serialization")
    ser_mod.serialize_message = lambda m: m.to_cdr()

    px4_mod = types.ModuleType("px4_msgs")
    px4_msg_mod = types.ModuleType("px4_msgs.msg")
    px4_msg_mod.VehicleImuStatus = _MockVehicleImuStatus
    px4_msg_mod.VehicleStatus = VehicleStatus
    px4_msg_mod.VehicleLandDetected = VehicleLandDetected
    px4_msg_mod.VehicleAcceleration = VehicleAcceleration

    fake_mods = {
        "rclpy": rclpy_mod,
        "rclpy.node": node_mod,
        "rclpy.qos": qos_mod,
        "rclpy.executors": exec_mod,
        "rclpy.serialization": ser_mod,
        "px4_msgs": px4_mod,
        "px4_msgs.msg": px4_msg_mod,
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        args = types.SimpleNamespace(
            state_file=cli_args.get("state_file", "/tmp/imu_health_test_%d.json" % os.getpid()),
            topic0="/fmu/out/vehicle_imu_status0",
            topic1="/fmu/out/vehicle_imu_status1",
            rate=cli_args.get("rate", 10.0),
            hf_accel=cli_args.get("hf_accel", False),
            no_raw_cdr=cli_args.get("no_raw_cdr", False),
        )
        ih.run_ros_node(args)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ===========================================================================
# PART 1: PASSING INVARIANTS, FUZZER & PYTHON 3.6.9 COMPAT
# ===========================================================================

class TestImuHealthInvariantsAndFuzz(unittest.TestCase):
    def test_python36_ast_and_no_pymavlink(self):
        path = os.path.join(JETSON_DIR, "imu_health.py")
        with open(path, encoding="utf-8") as fp:
            src = fp.read()
        tree = ast.parse(src, filename=path)
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.NamedExpr, "walrus operator in imu_health.py")
            if isinstance(node, ast.arguments):
                self.assertEqual(len(getattr(node, "posonlyargs", [])), 0, "posonlyargs in imu_health.py")
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertFalse(a.name.startswith("pymavlink"))
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("pymavlink"))
                if node.module == "__future__":
                    self.assertNotIn("annotations", [a.name for a in node.names])
        for rx in (
            r"\btime\.(monotonic_ns|time_ns|perf_counter_ns)\b",
            r"\bmath\.(isqrt|prod|dist|comb|perm|ulp)\b",
            r"f[\"'][^\"']*\{[^}]*=[^=][^}]*\}",
        ):
            self.assertIsNone(re.search(rx, src), "Python 3.7+ syntax/API matched %s" % rx)

    def test_nominal_flight_cpu_budget_and_seeded_fuzzer(self):
        """Seeded 500-step finite fuzzer + CPU p99 < 0.5 ms check."""
        p99 = ih.run_benchmark(n_steps=600)
        self.assertLess(p99, 0.5, "CPU step p99 %.4f ms exceeded 0.5 ms budget" % p99)

        mon = ih.DualImuHealthMonitor()
        rng = np.random.default_rng(20261216)
        t = 10.0
        mon.set_flight_state(False, True, t)
        for k in range(500):
            t += float(rng.uniform(0.05, 0.15))
            if k == 25:
                mon.set_flight_state(True, False, t)
            elif k == 460:
                mon.set_flight_state(False, True, t)
            g = rng.normal(0.0, 0.3, 3)
            mon.update_imu(0, _mk_icm(t, vib=float(rng.uniform(0.6, 2.2)),
                                      mean_g=(float(g[0] + 0.01), float(g[1] - 0.01), float(g[2]))))
            mon.update_imu(1, _mk_bmi(t - 0.01, vib=float(rng.uniform(0.15, 0.6)),
                                      mean_g=(float(g[0]), float(g[1]), float(g[2]))))
            st = mon.step(t)
            # Must always serialize cleanly with strict RFC-8259 JSON (allow_nan=False)
            payload = json.dumps(st, allow_nan=False)
            self.assertIn("recommend_action", payload)

    def test_cdr_parser_roundtrip_healthy(self):
        with _fake_ser():
            p = ih.VehicleImuStatusCdrParser(_MockVehicleImuStatus)
        m = _MockVehicleImuStatus()
        m.timestamp = 123456789
        m.accel_clipping = [1, 2, 3]
        m.accel_vibration_metric = 2.75
        m.mean_gyro = [0.25, -0.5, 0.75]
        m.var_accel = [10.0, 20.0, 30.0]
        s = p.unpack(m.to_cdr())
        self.assertAlmostEqual(s.timestamp_s, 123.456789, places=5)
        self.assertEqual(s.accel_clipping, (1, 2, 3))
        self.assertAlmostEqual(s.accel_vibration_metric, 2.75, places=5)
        self.assertAlmostEqual(s.mean_gyro[1], -0.5, places=5)


# ===========================================================================
# PART 2: CONFIRMED BUG REPRODUCERS (FAILING-FIRST -> GREEN AFTER FIX)
# ===========================================================================

class TestImuHealthHardening(unittest.TestCase):
    def test_bug_ih01a_nan_gyro_permanently_poisons_bias_sum_and_json(self):
        """[CRITICAL] imu_health.py:505-525,535-543,993:
        One NaN mean_gyro poisons _gyro_bias_sum forever (NaN - NaN == NaN when evicted!)
        and emits invalid NaN into JSON."""
        mon = ih.DualImuHealthMonitor()
        t = 10.0
        mon.set_flight_state(True, False, t)
        for k in range(5):
            t += 0.1
            mon.update_imu(0, _mk_icm(t))
            mon.update_imu(1, _mk_bmi(t))
            mon.step(t)
        # Inject ONE NaN gyro sample
        t += 0.1
        mon.update_imu(0, _mk_icm(t, mean_g=(float("nan"), 0.0, 0.0)))
        mon.update_imu(1, _mk_bmi(t))
        mon.step(t)
        # Run 80 clean samples (> 5.0 s gyro_bias_window_s)
        st = None
        for _ in range(80):
            t += 0.1
            mon.update_imu(0, _mk_icm(t, mean_g=(0.01, 0.0, 0.0)))
            mon.update_imu(1, _mk_bmi(t, mean_g=(0.01, 0.0, 0.0)))
            st = mon.step(t)
        self.assertTrue(math.isfinite(st["gyro_bias_delta_rads"]),
                        "BUG-IH-1a: _gyro_bias_sum stayed NaN forever after 8 s of clean samples! %r" % st["gyro_bias_delta_rads"])
        self.assertTrue(math.isfinite(st["gyro_diff_rads"]))
        json.dumps(st, allow_nan=False)

    def test_bug_ih01b_nan_prearm_accel_disables_impact_detection_for_entire_flight(self):
        """[CRITICAL] imu_health.py:478-496,616-620,730:
        Pre-arm mean_accel=NaN while disarmed & still enters _cal_accel_buf -> locks _accel_bias_cal=NaN
        at arming -> accel_diff_shock stays NaN all flight, disabling accel_diff impact detection!"""
        mon = ih.DualImuHealthMonitor()
        t = 10.0
        mon.set_flight_state(False, True, t)
        for k in range(5):
            t += 0.1
            ma = (float("nan"), 0.0, -9.81) if k == 2 else (0.0, 0.0, -9.81)
            mon.update_imu(0, _mk_icm(t, mean_a=ma))
            mon.update_imu(1, _mk_bmi(t))
            mon.step(t)
        # Arm and take off
        t += 0.1
        mon.set_flight_state(True, False, t)
        mon.update_imu(0, _mk_icm(t))
        mon.update_imu(1, _mk_bmi(t))
        mon.step(t)
        # Real collision: large accel_diff_shock = 25 m/s^2 (ICM - BMI), moderate vib/std/clips
        t += 0.1
        mon.update_imu(0, _mk_icm(t, vib=2.0, var_a=(10.0, 10.0, 10.0), mean_a=(25.0, 0.0, -9.81)))
        mon.update_imu(1, _mk_bmi(t, mean_a=(0.0, 0.0, -9.81)))
        st = mon.step(t)
        self.assertTrue(st["impact_detected"],
                        "BUG-IH-1b: pre-arm NaN mean_accel poisoned _accel_bias_cal and disabled impact detector! shock=%r" % (
                            st["accel_diff_shock_m_s2"],))

    def test_bug_ih01c_nan_inf_metrics_and_hf_accel_never_emit_invalid_json_or_poison_baseline(self):
        """[HIGH] imu_health.py:165,395-398,680-764,944-996:
        NaN/Inf in vib/var_accel/hf_accel/timestamp must never emit NaN/Infinity JSON or poison vib_baseline."""
        mon = ih.DualImuHealthMonitor()
        t = 10.0
        mon.set_flight_state(True, False, t)
        # Normal takeoff baseline build + inject NaN/Inf samples mid-window
        for k in range(200):
            t += 0.1
            if k == 50:
                mon.update_highrate_accel(t, float("inf"), 0.0, 0.0)
                mon.update_imu(0, _mk_icm(t, vib=float("nan"), var_a=(float("inf"), 0.0, 0.0)))
                mon.update_imu(1, _mk_bmi(t, vib=float("nan")))
            elif k == 51:
                mon.update_imu(0, _mk_icm(float("nan"), vib=1.5))
            else:
                mon.update_imu(0, _mk_icm(t, vib=1.2))
                mon.update_imu(1, _mk_bmi(t, vib=0.3))
            st = mon.step(t)
            try:
                json.dumps(st, allow_nan=False)
            except ValueError as exc:
                self.fail("BUG-IH-1c: step() produced non-finite JSON at k=%d: %s" % (k, exc))
        self.assertIsNotNone(st["vib_baseline_m_s2"])
        self.assertAlmostEqual(st["vib_baseline_m_s2"], 1.2, delta=0.1)

    def test_bug_ih02a_backward_clock_jump_freezes_active_sustain_and_freeze_timers(self):
        """[CRITICAL] imu_health.py:575-604,630-635:
        When clock jumps backward (e.g. FC reboot 500 s -> 5 s) while a sustain timer is active,
        (now_s - since) becomes -495 s, disabling vib_crit and gyro_fault for 8+ minutes!"""
        mon = ih.DualImuHealthMonitor()
        t = 500.0
        mon.set_flight_state(True, False, t)
        # Start a severe vibration condition (6.0 m/s^2 >= 5.5 crit) at t=500.0
        mon.update_imu(0, _mk_icm(t, vib=6.0))
        mon.update_imu(1, _mk_bmi(t, vib=0.8))
        mon.step(t)
        # Backward clock jump (500 s -> 5 s)! Continue severe vibration for 3.0 s (> 2.0 s vib_crit_hold_s)
        t = 5.0
        st = None
        for _ in range(30):
            t += 0.1
            mon.update_imu(0, _mk_icm(t, vib=6.0))
            mon.update_imu(1, _mk_bmi(t, vib=0.8))
            st = mon.step(t)
        self.assertEqual(st["vib_status"], "critical",
                         "BUG-IH-2a: backward clock jump froze vib_crit timer -> status=%s after 3 s of 6.0 m/s^2!" % (
                             st["vib_status"],))
        self.assertEqual(st["recommend_action"], "rth_now")

    def test_bug_ih02b_backward_clock_jump_latches_recently_airborne_and_stale_dual_ok(self):
        """[CRITICAL] imu_health.py:516-525,622-627,655-662:
        After backward clock jump (500 s -> 5 s):
        (1) _is_recently_airborne stays True while disarmed -> bench knock triggers false abort_mission;
        (2) bmi_age = 5 - 500 = -495 <= 1.0 falsely reports dual_imu_ok=True with 495 s out-of-sync BMI."""
        mon = ih.DualImuHealthMonitor()
        t = 500.0
        mon.set_flight_state(True, False, t)
        mon.update_imu(0, _mk_icm(t))
        mon.update_imu(1, _mk_bmi(t))
        mon.step(t)
        # Disarm on ground, then clock jumps backward to t=5.0 s (e.g. FC rebooted on bench)
        mon.set_flight_state(False, True, 5.0)
        # Only ICM has sent post-reboot timestamp 5.0; BMI is STILL pre-reboot 500.0!
        mon.update_imu(0, _mk_icm(5.0, vib=8.0, clips=(10, 0, 0)))
        st = mon.step(5.0)
        self.assertFalse(st["dual_imu_ok"],
                         "BUG-IH-2b: 495 s out-of-sync BMI (age=%.1f s) falsely reported dual_imu_ok=True!" % (
                             st["bmi_age_s"],))
        self.assertFalse(st["impact_detected"],
                         "BUG-IH-2b: disarmed bench knock after backward clock jump falsely latched recently_airborne -> impact!")

    def test_bug_ih02c_small_backward_clock_step_in_node_triggers_false_stale_alarm(self):
        """[HIGH] imu_health.py:1195-1205:
        _note_rx_ts ignores backward steps <= 5.0 s (e.g. -3.0 s NTP sync), so extrapolate_px4_time
        runs +3.0 s ahead of incoming samples -> false dual_imu_stale -> warn_inspect while armed!"""
        td = tempfile.mkdtemp(prefix="ih_node_")
        sf = os.path.join(td, ".imu_health.json")
        actions = []
        try:
            def driver(h):
                st_msg = types.SimpleNamespace(timestamp=int(100.0 * 1e6), arming_state=2)
                ld_msg = types.SimpleNamespace(timestamp=int(100.0 * 1e6), landed=False)
                h.subs["/fmu/out/vehicle_status_v4"][0](st_msg)
                h.subs["/fmu/out/vehicle_land_detected"][0](ld_msg)
                m0 = _MockVehicleImuStatus()
                m1 = _MockVehicleImuStatus()
                m0.accel_raw_rate_hz = 7915.0
                m1.accel_raw_rate_hz = 401.0
                # Feed healthy 100.0 s samples
                m0.timestamp = m1.timestamp = int(100.0 * 1e6)
                h.subs["/fmu/out/vehicle_imu_status0"][0](m0.to_cdr())
                h.subs["/fmu/out/vehicle_imu_status1"][0](m1.to_cdr())
                h.timers[0][1]()
                # NTP clock sync steps timestamps backward by -3.0 s (97.0 s)
                m0.timestamp = m1.timestamp = int(97.0 * 1e6)
                h.subs["/fmu/out/vehicle_imu_status0"][0](m0.to_cdr())
                h.subs["/fmu/out/vehicle_imu_status1"][0](m1.to_cdr())
                h.timers[0][1]()
                with open(sf) as fp:
                    actions.append(json.load(fp))

            _run_imu_health_node_harness({"state_file": sf}, driver)
            self.assertEqual(actions[-1]["recommend_action"], "ok",
                             "BUG-IH-2c: -3 s backward step caused false alarm: %r" % (actions[-1]["reason"],))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_bug_ih03_auto_route_swap_triggers_false_clip_impact(self):
        """[HIGH] imu_health.py:400-434:
        When slots are swapped (slot0=BMI clips=0, slot1=ICM clips=10), update_imu initializes
        _prev_icm_clip_total=0 from BMI before _maybe_auto_route swaps them; the next ICM sample
        (still clips=10, 0 new clips!) computes delta=10 >= 4 -> false impact -> abort_mission!"""
        mon = ih.DualImuHealthMonitor()
        t = 10.0
        mon.set_flight_state(True, False, t)
        # Slot 0 carries BMI (401 Hz, 0 clips); Slot 1 carries ICM (7915 Hz, 10 pre-existing clips)
        mon.update_imu(0, _mk_bmi(t, clips=(0, 0, 0), raw_rate=401.0))
        mon.update_imu(1, _mk_icm(t, clips=(10, 0, 0), raw_rate=7915.0))
        mon.step(t)
        # Next clean sample: ICM still at 10 clips (ZERO new clips!)
        t += 0.1
        mon.update_imu(0, _mk_bmi(t, clips=(0, 0, 0), raw_rate=401.0))
        mon.update_imu(1, _mk_icm(t, clips=(10, 0, 0), raw_rate=7915.0))
        st = mon.step(t)
        self.assertFalse(st["impact_detected"],
                         "BUG-IH-3: auto-route slot swap triggered false impact! reason=%r clips=%d" % (
                             st["impact_reason"], st["icm_clips"]))

    def test_bug_ih04a_cdr_parser_accepts_big_endian_and_truncated_buffers(self):
        """[HIGH] imu_health.py:1072-1095:
        VehicleImuStatusCdrParser.unpack() never checks raw[:4] == _HDR_LE or len(raw) >= self.min_len."""
        with _fake_ser():
            p = ih.VehicleImuStatusCdrParser(_MockVehicleImuStatus)
        raw_be = _MockVehicleImuStatus().to_cdr(endian=">", hdr=b"\x00\x00\x00\x00")
        with self.assertRaises(ValueError, msg="BUG-IH-4a: unpack() silently accepted CDR_BE header!"):
            p.unpack(raw_be)
        raw_trunc = _MockVehicleImuStatus().to_cdr()[:p.min_len - 2]
        with self.assertRaises((ValueError, struct.error),
                               msg="BUG-IH-4a: unpack() did not reject truncated buffer!"):
            p.unpack(raw_trunc)

    def test_bug_ih04b_write_state_atomic_oserror_crashes_node_timer(self):
        """[HIGH] imu_health.py:987-996,1240-1249:
        Read-only/full /dev/shm dir causes write_state_atomic() inside _on_timer() to raise unhandled OSError,
        crashing the imu_health ROS node."""
        if os.geteuid() == 0:
            self.skipTest("root bypasses chmod 0500")
        td = tempfile.mkdtemp(prefix="ih_ro_")
        sf = os.path.join(td, ".imu_health.json")
        try:
            os.chmod(td, stat.S_IRUSR | stat.S_IXUSR)

            def driver(h):
                try:
                    h.timers[0][1]()
                except OSError as exc:
                    self.fail("BUG-IH-4b: _on_timer crashed with unhandled OSError on unwritable state dir: %s" % exc)

            _run_imu_health_node_harness({"state_file": sf}, driver)
        finally:
            os.chmod(td, stat.S_IRWXU)
            shutil.rmtree(td, ignore_errors=True)

    def test_bug_ih05_multi_sample_clip_delta_overwritten_between_steps(self):
        """[HIGH] imu_health.py:428,687-690:
        If two ICM status msgs arrive between two 10 Hz step() ticks (clips 0->20, then 20->20),
        update_imu overwrites _last_icm_clip_delta to 0, completely losing the 20 crash clips!"""
        mon = ih.DualImuHealthMonitor()
        t = 10.0
        mon.set_flight_state(True, False, t)
        mon.update_imu(0, _mk_icm(t, clips=(0, 0, 0)))
        mon.update_imu(1, _mk_bmi(t))
        mon.step(t)
        # Two ICM messages arrive before next 10 Hz timer tick: msg1 has 20 crash clips, msg2 still at 20
        mon.update_imu(0, _mk_icm(t + 0.04, clips=(20, 0, 0)))
        mon.update_imu(0, _mk_icm(t + 0.09, clips=(20, 0, 0)))
        mon.update_imu(1, _mk_bmi(t + 0.09))
        st = mon.step(t + 0.10)
        self.assertEqual(st["icm_clips"], 20,
                         "BUG-IH-5: 20 crash clips lost when 2 ICM msgs arrived between step() ticks! got %d" % st["icm_clips"])
        self.assertTrue(st["impact_detected"],
                        "BUG-IH-5: impact_clip_delta missed 20 crash clips between step() ticks!")

    def test_bug_ih06_rel_crit_recovery_hysteresis_and_nonfinite_extrapolate(self):
        """[MEDIUM-HIGH] imu_health.py:822-833,1124-1128:
        (1) below_crit recovery ignores vib_rel_crit floor (4.5 m/s^2), recovering at 4.4 m/s^2 (> 0.85*4.5=3.825);
        (2) extrapolate_px4_time returns NaN/Inf on non-finite wall/rx inputs."""
        self.assertIsNone(ih.extrapolate_px4_time(float("nan"), 1.0, 2.0),
                          "BUG-IH-6: extrapolate_px4_time returned NaN instead of None!")
        self.assertIsNone(ih.extrapolate_px4_time(10.0, 1.0, float("inf")),
                          "BUG-IH-6: extrapolate_px4_time returned Inf instead of None!")

        mon = ih.DualImuHealthMonitor()
        t = 0.0
        mon.set_flight_state(True, False, t)
        # Lock quiet baseline = 0.6 m/s^2 over 0..20 s
        for _ in range(200):
            t += 0.1
            mon.update_imu(0, _mk_icm(t, vib=0.6))
            mon.update_imu(1, _mk_bmi(t, vib=0.2))
            mon.step(t)
        # Trigger relative critical at vib=4.6 m/s^2 (>= max(4.5, 3.5*0.6)=4.5) for 3.0 s (> 2.5 s)
        for _ in range(30):
            t += 0.1
            mon.update_imu(0, _mk_icm(t, vib=4.6))
            mon.update_imu(1, _mk_bmi(t, vib=1.0))
            st = mon.step(t)
        self.assertEqual(st["vib_status"], "critical")
        # Drop barely to 4.4 m/s^2 (> 0.85 * 4.5 = 3.825 m/s^2): MUST STAY critical (hysteresis)!
        for _ in range(35):
            t += 0.1
            mon.update_imu(0, _mk_icm(t, vib=4.4))
            mon.update_imu(1, _mk_bmi(t, vib=1.0))
            st = mon.step(t)
        self.assertEqual(st["vib_status"], "critical",
                         "BUG-IH-6: critical vib recovered at 4.4 m/s^2 (> 0.85*4.5=3.825 hysteresis band)!")

    def test_bug_ih07_concurrent_update_and_step_thread_safety(self):
        """[MEDIUM-HIGH] imu_health.py:257-984:
        Concurrent update_imu() and step() across threads can race on deques / state."""
        mon = ih.DualImuHealthMonitor()
        mon.set_flight_state(True, False, 0.0)
        stop = threading.Event()
        errs = []

        def writer():
            t = 1.0
            try:
                for _ in range(1500):
                    if stop.is_set():
                        break
                    t += 0.02
                    mon.update_imu(0, _mk_icm(t, mean_g=(0.01, 0.0, 0.0)))
                    mon.update_imu(1, _mk_bmi(t, mean_g=(0.0, 0.0, 0.0)))
            except Exception as exc:
                errs.append(exc)

        def reader():
            t = 1.0
            try:
                for _ in range(1500):
                    if stop.is_set():
                        break
                    t += 0.02
                    mon.step(t)
            except Exception as exc:
                errs.append(exc)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        stop.set()
        self.assertEqual(errs, [], "BUG-IH-7: concurrent update_imu + step raised: %r" % errs)
        self.assertTrue(hasattr(mon, "_lock"), "BUG-IH-7: DualImuHealthMonitor has no thread lock!")


class TestWave5BldcAndGoertzelMonitors(unittest.TestCase):
    """Wave-5 SOTA BldcPropSlipMonitor & GoertzelResonanceMonitor unit, adversarial,
    concurrency, mathematical parity, latency, and real Kakute H7 ULog regression tests."""

    def test_bldc_physics_inversion_trim_and_json(self):
        mon = ih.BldcPropSlipMonitor()
        # 1. Exact quadratic identity: R + beta*R^2 == alpha * V * (u + u0)
        for v_bat in (14.8, 22.2, 25.2):
            for u_f in (0.15, 0.35, 0.55, 0.85):
                r = mon.predict_rpm(u_f, v_bat)
                self.assertTrue(math.isfinite(r) and r > 0.0)
                lhs = r + mon.beta * r * r
                rhs = mon.alpha * v_bat * (u_f + mon.u0)
                self.assertAlmostEqual(lhs, rhs, places=7)
        # Non-finite / negative / huge inputs return finite >= 0
        for bad_u, bad_v in ((float("nan"), 22.0), (0.5, float("inf")), (-5.0, 22.0), (1e308, 1e308)):
            r = mon.predict_rpm(bad_u, bad_v)
            self.assertTrue(math.isfinite(r) and r >= 0.0)

        # 2. Slow online per-motor trim converges on +180 RPM motor-1 bias with 0 FP
        mon.reset()
        dt = 0.02
        u = [0.42, 0.42, 0.42, 0.42]
        v = 23.0
        r_nom = mon.predict_rpm(0.42, v)
        for i in range(2000):  # 40 s @ 50 Hz
            t = i * dt
            rpm = [r_nom + 180.0, r_nom - 90.0, r_nom, r_nom + 45.0]
            evs = mon.update(t, u, v, rpm, err_count=[0, 0, 0, 0], online_flags=0x0F)
            self.assertEqual(evs, [])
        sm = mon.summary()
        json.dumps(sm, allow_nan=False)
        self.assertEqual(sm["status"], "ok")
        self.assertEqual(sm["events"], [])
        self.assertAlmostEqual(sm["trim_rpm"][0], 180.0, delta=15.0)
        self.assertAlmostEqual(sm["trim_rpm"][1], -90.0, delta=12.0)

    def test_bldc_synthetic_incipient_faults_and_multi_motor_cascade(self):
        dt = 0.02
        v = 22.8
        u_nom = [0.44, 0.44, 0.44, 0.44]

        def _run_case(mode):
            mon = ih.BldcPropSlipMonitor()
            r_nom = mon.predict_rpm(0.44, v)
            err = [0.0, 0.0, 0.0, 0.0]
            first_ev = None
            for i in range(700):  # 14 s
                t = i * dt
                rpm = [r_nom, r_nom, r_nom, r_nom]
                onl = 0x0F
                if t >= 5.0:
                    dt_f = t - 5.0
                    if mode == "prop_slip_20":
                        rpm[2] = r_nom * 1.20
                    elif mode == "blade_shed_45":
                        rpm[0] = r_nom * 1.45
                    elif mode == "nut_ramp":
                        rpm[1] = r_nom * (1.0 + 0.28 * min(1.0, dt_f / 4.0))
                    elif mode == "desync_30":
                        rpm[3] = r_nom * 0.70
                    elif mode == "link_burst_frozen":
                        err[1] += 5.0  # 250 err/s while online_flags stays 0x0F!
                        rpm[1] = r_nom  # bit-exact frozen RPM
                evs = mon.update(t, u_nom, v, rpm, err_count=err, online_flags=onl)
                if evs and first_ev is None:
                    first_ev = evs[0]
            return first_ev, mon.summary()

        ev_slip, sm_slip = _run_case("prop_slip_20")
        self.assertIsNotNone(ev_slip)
        self.assertEqual(ev_slip["kind"], "prop_slip")
        self.assertEqual(ev_slip["motor"], 3)
        self.assertLess(ev_slip["t_s"] - 5.0, 0.15)
        self.assertEqual(sm_slip["prop_slip_motors"], [3])

        ev_shed, _ = _run_case("blade_shed_45")
        self.assertIsNotNone(ev_shed)
        self.assertEqual(ev_shed["kind"], "prop_slip")
        self.assertEqual(ev_shed["motor"], 1)
        self.assertLess(ev_shed["t_s"] - 5.0, 0.08)

        ev_ramp, _ = _run_case("nut_ramp")
        self.assertIsNotNone(ev_ramp)
        self.assertEqual(ev_ramp["kind"], "prop_slip")
        self.assertEqual(ev_ramp["motor"], 2)
        self.assertLess(ev_ramp["t_s"] - 5.0, 3.8)

        ev_des, sm_des = _run_case("desync_30")
        self.assertIsNotNone(ev_des)
        self.assertEqual(ev_des["kind"], "desync_stall")
        self.assertEqual(ev_des["motor"], 4)
        self.assertLess(ev_des["t_s"] - 5.0, 0.15)
        self.assertEqual(sm_des["desync_motors"], [4])

        ev_lnk, sm_lnk = _run_case("link_burst_frozen")
        self.assertIsNotNone(ev_lnk)
        self.assertEqual(ev_lnk["kind"], "esc_link_loss")
        self.assertEqual(ev_lnk["motor"], 2)
        self.assertLess(ev_lnk["t_s"] - 5.0, 0.08)
        self.assertEqual(sm_lnk["link_loss_motors"], [2])

        # Multi-motor cascade (log134 pattern): M2 link loss THEN M3 prop slip BOTH caught!
        mon = ih.BldcPropSlipMonitor()
        r_nom = mon.predict_rpm(0.44, v)
        err = [0.0, 0.0, 0.0, 0.0]
        for i in range(600):
            t = i * dt
            rpm = [r_nom, r_nom, r_nom, r_nom]
            if t >= 4.0:
                err[1] += 6.0  # M2 BDShot error burst
            if t >= 4.8:
                rpm[2] = r_nom * 1.24  # M3 CW prop slip while M2 already faulted!
            mon.update(t, u_nom, v, rpm, err_count=err, online_flags=0x0F)
        sm_cas = mon.summary()
        self.assertEqual(sm_cas["status"], "fault")
        self.assertEqual(sm_cas["link_loss_motors"], [2])
        self.assertEqual(sm_cas["prop_slip_motors"], [3])
        self.assertEqual(len(sm_cas["events"]), 2)

    def test_bldc_adversarial_nan_inf_clock_jump_wrap_shapes_and_threads(self):
        mon = ih.BldcPropSlipMonitor()
        r_nom = mon.predict_rpm(0.42, 22.5)
        # Garbage / scalar / wrong-len / non-finite update() calls must never raise or warn
        bad_calls = [
            (float("nan"), [0.4] * 4, 22.5, [r_nom] * 4),
            (float("inf"), [0.4] * 4, 22.5, [r_nom] * 4),
            ("bad", [0.4] * 4, 22.5, [r_nom] * 4),
            (1.0, None, 22.5, [r_nom] * 4),
            (1.0, 0.4, 22.5, 4000.0),
            (1.0, [0.4, 0.4], 22.5, [r_nom] * 4),
            (1.1, [float("nan"), float("inf"), -1e308, 1e308], float("nan"), [float("nan"), float("inf"), -500.0, 1e308]),
            (1.12, [0.42] * 4, 0.0, [r_nom] * 4),
            (1.14, [0.42] * 4, 1e308, [r_nom] * 4),
        ]
        for args in bad_calls:
            evs = mon.update(*args)
            self.assertIsInstance(evs, list)
        # bool online_flags=True must NOT mark motors 2..4 offline
        mon.reset()
        for i in range(50):
            evs = mon.update(i * 0.02, [0.42] * 4, 22.5, [r_nom] * 4, online_flags=True)
            self.assertEqual(evs, [])
        self.assertEqual(mon.summary()["status"], "ok")

        # Duplicate timestamps, small backward jitter, FC reboot jump (500 s -> 2 s), and > 5 s gap
        mon.reset()
        for t in [500.0, 500.02, 500.02, 499.95, 500.04, 500.06, 2.0, 2.02, 2.04, 15.0, 15.02, 15.04]:
            evs = mon.update(t, [0.42] * 4, 22.5, [r_nom] * 4, err_count=[10, 10, 10, 10], online_flags=0x0F)
            self.assertEqual(evs, [])
        self.assertEqual(mon.summary()["status"], "ok")

        # uint32 err_count wrap during active error burst still triggers esc_link_loss
        mon.reset()
        e = 4294967285.0  # 11 below 2^32
        for i in range(15):
            e_cur = (e + i * 6.0) % 4294967296.0
            mon.update(i * 0.02, [0.42] * 4, 22.5, [r_nom] * 4, err_count=[0.0, e_cur, 0.0, 0.0], online_flags=0x0F)
        self.assertEqual(mon.summary()["link_loss_motors"], [2])

        # Bad shapes / None / non-finite arrays in analyze_arrays
        for bad_args in (
            (None, None, None, None),
            ([], [], [], []),
            ([0.0], [[0.4]] * 4, [22.0], [[r_nom]] * 4),
            ([0.0, 0.02], [0.4, 0.4], [22.0, 22.0], [r_nom, r_nom]),
            ([0.0, 0.02], np.full((2, 4), np.nan), [np.nan, np.inf], np.full((2, 4), 1e308)),
        ):
            sm = mon.analyze_arrays(*bad_args)
            json.dumps(sm, allow_nan=False)

        # Concurrency + latency check (< 0.15 ms/tick on laptop)
        mon.reset()
        errs = []
        stop = threading.Event()

        def _writer():
            try:
                for i in range(1500):
                    if stop.is_set():
                        break
                    mon.update(i * 0.02, [0.42] * 4, 22.5, [r_nom] * 4, err_count=[0, 0, 0, 0], online_flags=0x0F)
            except Exception as exc:
                errs.append(exc)

        def _reader():
            try:
                for _ in range(500):
                    if stop.is_set():
                        break
                    json.dumps(mon.summary(), allow_nan=False)
            except Exception as exc:
                errs.append(exc)

        t1 = threading.Thread(target=_writer)
        t2 = threading.Thread(target=_reader)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        stop.set()
        self.assertEqual(errs, [])

        mon.reset()
        t0 = time.perf_counter()
        for i in range(1000):
            mon.update(i * 0.02, [0.42] * 4, 22.5, [r_nom] * 4, err_count=[0, 0, 0, 0], online_flags=0x0F)
        us_per_tick = (time.perf_counter() - t0) * 1e6 / 1000.0
        self.assertLess(us_per_tick, 150.0, "BldcPropSlipMonitor too slow: %.1f us/tick" % us_per_tick)

    def test_goertzel_parity_antoni_sk_streaming_vs_batch_and_high_fs(self):
        rng = np.random.RandomState(2026)
        fs = 98.9
        mon = ih.GoertzelResonanceMonitor(fs_hz=fs, block_n=128, hop=32)

        # 1. Bit-exact parity: vectorized block_power == scalar Goertzel == numpy rfft (< 1e-11)
        x = 0.09 * np.sin(2.0 * math.pi * 41.0 * np.arange(128) / fs) + 0.015 * rng.randn(128)
        p_vec = mon.block_power(x)
        p_scl = mon.block_power_scalar_goertzel(x)
        xw = (x - np.mean(x)) * mon.win
        spec = np.abs(np.fft.rfft(xw)) ** 2 * mon.scale
        bins = np.rint(mon.freqs / (fs / 128.0)).astype(int)
        p_fft = spec[bins]
        self.assertLess(float(np.max(np.abs(p_vec - p_scl))), 1e-11)
        self.assertLess(float(np.max(np.abs(p_vec - p_fft))), 1e-11)

        # 2. Mode 1: sustained 41.0 Hz pitch resonance -> resonance=True, SK_res < -0.8, shock=False
        n_s = int(12.0 * fs)
        t = np.arange(n_s, dtype=np.float64) / fs
        wx_res = 0.005 * rng.randn(n_s)
        wy_res = 0.14 * np.sin(2.0 * math.pi * 41.0 * t) + 0.005 * rng.randn(n_s)
        sm_batch = mon.analyze_arrays(t, wx_res, wy_res, fs_hz=fs)
        json.dumps(sm_batch, allow_nan=False)
        self.assertEqual(sm_batch["status"], "resonance")
        self.assertTrue(sm_batch["resonance_detected"])
        self.assertFalse(sm_batch["shock_detected"])
        self.assertLess(abs(sm_batch["resonance_peak_hz"] - 41.0), 2.0)
        self.assertLess(sm_batch["min_sk_resonant"], -0.8)

        # Streaming update() exact parity with batch analyze_arrays()
        mon_s = ih.GoertzelResonanceMonitor(fs_hz=fs, block_n=128, hop=32)
        for i in range(n_s):
            mon_s.update(float(t[i]), float(wx_res[i]), float(wy_res[i]))
        sm_stream = mon_s.summary()
        self.assertEqual(sm_stream["status"], sm_batch["status"])
        self.assertEqual(sm_stream["n_blocks"], sm_batch["n_blocks"])
        self.assertAlmostEqual(sm_stream["max_rms_rads"], sm_batch["max_rms_rads"], places=5)
        self.assertAlmostEqual(sm_stream["max_sk"], sm_batch["max_sk"], places=2)
        self.assertEqual(sm_stream["resonance_t_s"], sm_batch["resonance_t_s"])

        # 3. Mode 2: sharp transient mechanical knock -> shock=True, resonance=False, max_sk > 15
        wx_shk = 0.004 * rng.randn(n_s)
        wy_shk = 0.004 * rng.randn(n_s)
        idx_imp = int(8.0 * fs)
        wy_shk[idx_imp:idx_imp + 2] += np.array([0.42, -0.35])
        sm_shk = mon.analyze_arrays(t, wx_shk, wy_shk, fs_hz=fs)
        self.assertEqual(sm_shk["status"], "shock")
        self.assertTrue(sm_shk["shock_detected"])
        self.assertFalse(sm_shk["resonance_detected"])
        self.assertGreater(sm_shk["max_sk"], 15.0)

        # 4. Calm Gaussian noise -> status == "ok"
        sm_ok = mon.analyze_arrays(t, 0.006 * rng.randn(n_s), 0.006 * rng.randn(n_s), fs_hz=fs)
        self.assertEqual(sm_ok["status"], "ok")
        self.assertFalse(sm_ok["resonance_detected"])
        self.assertFalse(sm_ok["shock_detected"])

        # 5. High-rate fs_hz=400 Hz automatically adds [58..72 Hz] un-aliased roll mode
        fs_hi = 400.0
        mon_hi = ih.GoertzelResonanceMonitor(fs_hz=fs_hi, block_n=256, hop=64)
        self.assertTrue(np.any(mon_hi.freqs >= 58.0))
        t_hi = np.arange(int(8.0 * fs_hi), dtype=np.float64) / fs_hi
        wx_64 = 0.14 * np.sin(2.0 * math.pi * 64.0 * t_hi) + 0.005 * rng.randn(len(t_hi))
        wy_64 = 0.005 * rng.randn(len(t_hi))
        sm_hi = mon_hi.analyze_arrays(t_hi, wx_64, wy_64, fs_hz=fs_hi)
        self.assertTrue(sm_hi["resonance_detected"])
        self.assertLess(abs(sm_hi["resonance_peak_hz"] - 64.0), 4.0)

    def test_goertzel_adversarial_nan_inf_gaps_reboots_shapes_and_threads(self):
        mon = ih.GoertzelResonanceMonitor(fs_hz=98.9, block_n=128, hop=32)
        # Direct block_power adversarial inputs: wrong len, empty, NaN, Inf, 1e308
        for bad in ([], [0.0] * 10, np.full(128, np.nan), np.full(128, np.inf), np.full(128, 1e308), "bad"):
            p1 = mon.block_power(bad)
            p2 = mon.block_power_scalar_goertzel(bad)
            self.assertEqual(len(p1), len(mon.freqs))
            self.assertEqual(len(p2), len(mon.freqs))
            self.assertTrue(np.all(np.isfinite(p1)) and np.all(p1 == 0.0))
            self.assertTrue(np.all(np.isfinite(p2)) and np.all(p2 == 0.0))

        # Garbage update() inputs
        for args in (
            (float("nan"), 0.0, 0.0),
            (1.0, float("nan"), 0.0),
            (1.0, 0.0, float("inf")),
            (1.0, 1e308, -1e308),
            ("x", "y", "z"),
        ):
            self.assertIsNone(mon.update(*args))

        # Constant timestamps, > 2 s dropout gap with huge step change, and FC reboot (500 s -> 1 s)
        # must flush ring buffers cleanly with ZERO false resonance!
        t_seg1 = 500.0 + np.arange(300, dtype=np.float64) / 98.9
        t_seg2 = 510.0 + np.arange(300, dtype=np.float64) / 98.9  # 7 s gap + DC step
        t_seg3 = 1.0 + np.arange(300, dtype=np.float64) / 98.9    # FC reboot backward jump!
        t_all = np.concatenate([t_seg1, np.full(10, t_seg1[-1]), t_seg2, t_seg3])
        wx_all = np.concatenate([np.zeros(310), np.full(300, 3.0), np.full(300, -3.0)])
        wy_all = np.zeros_like(wx_all)
        sm_gap = mon.analyze_arrays(t_all, wx_all, wy_all, fs_hz=98.9)
        json.dumps(sm_gap, allow_nan=False)
        self.assertFalse(sm_gap["resonance_detected"])
        self.assertEqual(sm_gap["status"], "ok")

        # Streaming same gap+reboot sequence -> also 0 false resonance
        mon.reset()
        for i in range(len(t_all)):
            mon.update(float(t_all[i]), float(wx_all[i]), float(wy_all[i]))
        self.assertFalse(mon.summary()["resonance_detected"])
        self.assertEqual(mon.summary()["status"], "ok")

        # analyze_arrays edge inputs: None, empty, short, all-NaN, constant t
        for bad_args in (
            (None, None, None),
            ([], [], []),
            (np.arange(50) * 0.01, np.zeros(50), np.zeros(50)),
            (np.arange(200) * 0.01, np.full(200, np.nan), np.zeros(200)),
            (np.full(200, 5.0), np.ones(200), np.ones(200)),
        ):
            sm = mon.analyze_arrays(*bad_args)
            json.dumps(sm, allow_nan=False)
            self.assertEqual(sm["n_blocks"], 0)

        # Concurrency + block latency check (< 250 us/block on laptop)
        mon.reset()
        errs = []
        stop = threading.Event()

        def _w():
            try:
                for i in range(1500):
                    if stop.is_set():
                        break
                    mon.update(i / 98.9, 0.01 * math.sin(i * 0.3), 0.01 * math.cos(i * 0.3))
            except Exception as exc:
                errs.append(exc)

        def _r():
            try:
                for _ in range(400):
                    if stop.is_set():
                        break
                    json.dumps(mon.summary(), allow_nan=False)
            except Exception as exc:
                errs.append(exc)

        t1 = threading.Thread(target=_w)
        t2 = threading.Thread(target=_r)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        stop.set()
        self.assertEqual(errs, [])

        x_blk = np.zeros(128, dtype=np.float64)
        t0 = time.perf_counter()
        for _ in range(1000):
            mon.block_power(x_blk)
        us_blk = (time.perf_counter() - t0) * 1e6 / 1000.0
        self.assertLess(us_blk, 250.0, "GoertzelResonanceMonitor too slow: %.1f us/block" % us_blk)

    def test_real_kakuteh7_ulogs_bldc_and_goertzel_regression(self):
        try:
            from pyulog import ULog
        except ImportError:
            self.skipTest("pyulog not installed")

        logs = {
            "log134": os.path.join(REPO, "data_bench/fclog/log134_20000101_070402.ulg"),
            "log17": os.path.join(REPO, "data_bench/fclog/fc_20261216/log17_20000101_070604.ulg"),
            "log19": os.path.join(REPO, "data_bench/fclog/fc_20261216_2/log19_20000101_070430.ulg"),
            "log20": os.path.join(REPO, "data_bench/fclog/fc_20261216_3/log20_20000101_070404.ulg"),
            "log77": os.path.join(REPO, "data_bench/fclog/log77_20000101_071044.ulg"),
        }
        if not all(os.path.exists(p) for p in logs.values()):
            self.skipTest("real Kakute H7 ULogs not present in data_bench/fclog")

        def _load_bdshot(path):
            u = ULog(path, ["esc_status", "actuator_motors", "battery_status", "failure_detector_status"])
            es = u.get_dataset("esc_status").data
            am = u.get_dataset("actuator_motors").data
            bs = u.get_dataset("battery_status").data
            t_es = es["timestamp"] * 1e-6
            t_am = am["timestamp"] * 1e-6
            t_bs = bs["timestamp"] * 1e-6
            u_raw = np.zeros((4, len(t_es)), dtype=np.float64)
            for k in range(4):
                uk = np.nan_to_num(am["control[%d]" % k], nan=0.0)
                u_raw[k] = np.interp(t_es, t_am, uk)
            v_es = np.interp(t_es, t_bs, bs["voltage_v"])
            rpm = np.zeros((4, len(t_es)), dtype=np.float64)
            err = np.zeros((4, len(t_es)), dtype=np.float64)
            onl_raw = es["esc_online_flags"].astype(np.int64)
            onl_m = np.zeros(len(t_es), dtype=np.int64)
            fns = [int(es["esc[%d].actuator_function" % j][len(t_es) // 2]) for j in range(4)]
            for j in range(4):
                k = fns[j] - 101
                if 0 <= k < 4:
                    rpm[k] = es["esc[%d].esc_rpm" % j].astype(np.float64)
                    err[k] = es["esc[%d].esc_errorcount" % j].astype(np.float64)
                    onl_m |= (((onl_raw >> j) & 1) << k)
            fd_t0 = None
            if any(d.name == "failure_detector_status" for d in u.data_list):
                fd = u.get_dataset("failure_detector_status").data
                nz = np.where(fd["motor_failure_mask"] != 0)[0]
                if len(nz) > 0:
                    fd_t0 = float(fd["timestamp"][nz[0]] * 1e-6)
            return t_es, u_raw, v_es, rpm, err, onl_m, fd_t0

        def _load_airborne_gyro(path):
            u = ULog(path, ["vehicle_angular_velocity", "actuator_motors"])
            va = u.get_dataset("vehicle_angular_velocity").data
            am = u.get_dataset("actuator_motors").data
            t_g = va["timestamp"] * 1e-6
            t_am = am["timestamp"] * 1e-6
            um = 0.25 * sum(np.nan_to_num(am["control[%d]" % k], nan=0.0) for k in range(4))
            air = np.interp(t_g, t_am, um) > 0.25
            idx = np.where(air)[0]
            s0 = idx[0]
            s1 = idx[-1] + 1
            return t_g[s0:s1], va["xyz[0]"][s0:s1].astype(np.float64), va["xyz[1]"][s0:s1].astype(np.float64)

        # 1. log134: catches M2 BDShot link-loss pre-fault (~-242 ms) AND M3 CW prop slip (~+577 ms)
        t_es, u_raw, v_es, rpm, err, onl_m, fd_t0 = _load_bdshot(logs["log134"])
        self.assertIsNotNone(fd_t0)
        bmon = ih.BldcPropSlipMonitor()
        sm134 = bmon.analyze_arrays(t_es, u_raw, v_es, rpm, err_count=err, online_flags=onl_m)
        json.dumps(sm134, allow_nan=False)
        self.assertEqual(sm134["status"], "fault")
        self.assertIn(2, sm134["link_loss_motors"])
        self.assertIn(3, sm134["prop_slip_motors"])
        ev_m2 = [e for e in sm134["events"] if e["kind"] == "esc_link_loss" and e["motor"] == 2][0]
        ev_m3 = [e for e in sm134["events"] if e["kind"] == "prop_slip" and e["motor"] == 3][0]
        self.assertLess(ev_m2["t_s"] - fd_t0, -0.15, "M2 link-loss not early enough: %.3f s" % (ev_m2["t_s"] - fd_t0))
        self.assertGreater(ev_m2["t_s"] - fd_t0, -0.60, "M2 link-loss spurious early FP: %.3f s" % (ev_m2["t_s"] - fd_t0))
        self.assertGreater(ev_m3["t_s"] - fd_t0, 0.45)
        self.assertLess(ev_m3["t_s"] - fd_t0, 0.70)

        # 2. log17 (healthy): 0 motor FP & 0 resonance FP
        t_es, u_raw, v_es, rpm, err, onl_m, _ = _load_bdshot(logs["log17"])
        sm17_b = ih.BldcPropSlipMonitor().analyze_arrays(t_es, u_raw, v_es, rpm, err_count=err, online_flags=onl_m)
        self.assertEqual(sm17_b["status"], "ok")
        self.assertEqual(sm17_b["events"], [])
        self.assertLess(sm17_b["rmse_rpm"], 90.0)
        t_g, wx, wy = _load_airborne_gyro(logs["log17"])
        sm17_g = ih.GoertzelResonanceMonitor().analyze_arrays(t_g, wx, wy)
        self.assertEqual(sm17_g["status"], "ok")
        self.assertFalse(sm17_g["resonance_detected"])
        self.assertFalse(sm17_g["shock_detected"])

        # 3. log19 & log20 (real structural resonance): 2/2 Goertzel TP & 0 BLDC motor FP!
        for tag in ("log19", "log20"):
            t_es, u_raw, v_es, rpm, err, onl_m, _ = _load_bdshot(logs[tag])
            smb = ih.BldcPropSlipMonitor().analyze_arrays(t_es, u_raw, v_es, rpm, err_count=err, online_flags=onl_m)
            self.assertEqual(smb["events"], [], "%s had motor FP: %r" % (tag, smb["events"]))
            t_g, wx, wy = _load_airborne_gyro(logs[tag])
            smg = ih.GoertzelResonanceMonitor().analyze_arrays(t_g, wx, wy)
            json.dumps(smg, allow_nan=False)
            self.assertTrue(smg["resonance_detected"], "%s missed resonance: %r" % (tag, smg))
            self.assertLessEqual(smg["resonance_latency_s"], 4.5)
            self.assertLess(smg["min_sk_resonant"], -0.8)

        # 4. log77 (1.66 g transient shock): Goertzel shock=True, resonance=False
        t_g, wx, wy = _load_airborne_gyro(logs["log77"])
        sm77 = ih.GoertzelResonanceMonitor().analyze_arrays(t_g, wx, wy)
        json.dumps(sm77, allow_nan=False)
        self.assertFalse(sm77["resonance_detected"])
        self.assertTrue(sm77["shock_detected"])
        self.assertGreater(sm77["max_sk"], 15.0)


if __name__ == "__main__":
    unittest.main()
