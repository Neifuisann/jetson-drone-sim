#!/usr/bin/env python3
"""Adversarial & fuzz regression tests for Jetson hardware drivers, watchdogs, and launch script.

Covers exclusive Track 3 files:
  - real/jetson/rs_ir_pub.py
  - real/jetson/ydlidar_s2.py
  - real/jetson/vio_autostart.py
  - real/jetson/vio_view.py
  - real/jetson/vio_px4.py
  - real/jetson/vio_bench.sh

All tests run 100% offline with clean mocks for pyrealsense2, serial/termios, subprocess, and rclpy.
Run:
  python3 -W default -m unittest -v real/laptop/test_adversarial_drivers.py
"""
import ast
import errno
import http.client
import importlib
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
if JETSON_DIR not in sys.path:
    sys.path.insert(0, JETSON_DIR)

OWNED_PY_FILES = [
    os.path.join(JETSON_DIR, "rs_ir_pub.py"),
    os.path.join(JETSON_DIR, "ydlidar_s2.py"),
    os.path.join(JETSON_DIR, "vio_autostart.py"),
    os.path.join(JETSON_DIR, "vio_view.py"),
    os.path.join(JETSON_DIR, "vio_px4.py"),
]
VIO_BENCH_SH = os.path.join(JETSON_DIR, "vio_bench.sh")


# ---------------------------------------------------------------------------
# Clean offline ROS 2 stub context manager (does not pollute global imports)
# ---------------------------------------------------------------------------
class _FakeRosEnv(object):
    """Minimal rclpy / geometry_msgs / sensor_msgs / tf2_ros / px4_msgs stubs."""

    def __init__(self, clock_fn=None):
        self.ok = True
        self.clock_fn = clock_fn or time.time
        self.nodes = []
        self._saved = {}

    def _make_modules(self):
        env = self

        class FakeStamp(object):
            def __init__(self, sec=0, nanosec=0):
                self._sec = 0
                self._nanosec = 0
                self.sec = sec
                self.nanosec = nanosec

            @property
            def sec(self):
                return self._sec

            @sec.setter
            def sec(self, v):
                if not isinstance(v, int) or isinstance(v, bool) or not (-2147483648 <= v <= 2147483647):
                    raise AssertionError("invalid int32 sec: %r" % (v,))
                self._sec = v

            @property
            def nanosec(self):
                return self._nanosec

            @nanosec.setter
            def nanosec(self, v):
                if not isinstance(v, int) or isinstance(v, bool) or not (0 <= v <= 999999999):
                    raise AssertionError("invalid uint32 nanosec [0,999999999]: %r" % (v,))
                self._nanosec = v

        class FakeTimeObj(object):
            def __init__(self, t_s):
                self._t = float(t_s)
                self.nanoseconds = int(self._t * 1e9)

            def to_msg(self):
                s = max(0, int(math.floor(self._t)))
                ns = max(0, min(999999999, int((self._t - s) * 1e9)))
                return FakeStamp(s, ns)

        class FakeClock(object):
            def __init__(self, clock_type=None):
                self.clock_type = clock_type

            def now(self):
                return FakeTimeObj(env.clock_fn())

        class FakeLogger(object):
            def __init__(self):
                self.records = []

            def info(self, msg, **kw):
                self.records.append(("info", msg))

            def warn(self, msg, **kw):
                self.records.append(("warn", msg))

            def error(self, msg, **kw):
                self.records.append(("error", msg))

        class FakeParam(object):
            def __init__(self, name, value=None):
                self.name = name
                self.value = value

        class FakePublisher(object):
            def __init__(self, msg_type, topic, qos):
                self.msg_type = msg_type
                self.topic = topic
                self.qos = qos
                self.msgs = []

            def publish(self, msg):
                self.msgs.append(msg)

        class FakeSub(object):
            def __init__(self, msg_type, topic, cb, qos, raw=False):
                self.msg_type = msg_type
                self.topic = topic
                self.cb = cb
                self.qos = qos
                self.raw = raw
                self.destroyed = False

        class FakeTimer(object):
            def __init__(self, period, cb, clock=None):
                self.period = period
                self.cb = cb
                self.clock = clock

        class FakeNode(object):
            def __init__(self, name, parameter_overrides=None):
                self.name = name
                self.params = {}
                for p in (parameter_overrides or ()):
                    self.params[p.name] = p.value
                self.pubs = {}
                self.subs = []
                self.timers = []
                self._logger = FakeLogger()
                self._clock = FakeClock()
                self.destroyed = False
                env.nodes.append(self)

            def declare_parameter(self, name, default, desc=None):
                val = self.params.get(name, default)
                self.params[name] = val
                return FakeParam(name, val)

            def create_publisher(self, msg_type, topic, qos):
                p = FakePublisher(msg_type, topic, qos)
                self.pubs[topic] = p
                return p

            def create_subscription(self, msg_type, topic, cb, qos, raw=False):
                s = FakeSub(msg_type, topic, cb, qos, raw=raw)
                self.subs.append(s)
                return s

            def destroy_subscription(self, sub):
                sub.destroyed = True

            def create_timer(self, period, cb, clock=None):
                t = FakeTimer(period, cb, clock=clock)
                self.timers.append(t)
                return t

            def get_logger(self):
                return self._logger

            def get_clock(self):
                return self._clock

            def destroy_node(self):
                self.destroyed = True

        class Header(object):
            def __init__(self):
                self.stamp = FakeStamp()
                self.frame_id = ""

        class Vec3(object):
            def __init__(self):
                self.x = self.y = self.z = 0.0

        class Quat(object):
            def __init__(self):
                self.x = self.y = self.z = 0.0
                self.w = 1.0

        class Pose(object):
            def __init__(self):
                self.position = Vec3()
                self.orientation = Quat()

        class PoseWithCovariance(object):
            def __init__(self):
                self.pose = Pose()
                self.covariance = [0.0] * 36

        class PoseWithCovarianceStamped(object):
            def __init__(self):
                self.header = Header()
                self.pose = PoseWithCovariance()

        class Twist(object):
            def __init__(self):
                self.linear = Vec3()
                self.angular = Vec3()

        class TwistWithCovariance(object):
            def __init__(self):
                self.twist = Twist()
                self.covariance = [0.0] * 36

        class Odometry(object):
            def __init__(self):
                self.header = Header()
                self.child_frame_id = ""
                self.pose = PoseWithCovariance()
                self.twist = TwistWithCovariance()

        class Transform(object):
            def __init__(self):
                self.translation = Vec3()
                self.rotation = Quat()

        class TransformStamped(object):
            def __init__(self):
                self.header = Header()
                self.child_frame_id = ""
                self.transform = Transform()

        class Vector3Stamped(object):
            def __init__(self):
                self.header = Header()
                self.vector = Vec3()

        class Image(object):
            def __init__(self):
                self.header = Header()
                self.height = self.width = self.step = 0
                self.encoding = ""
                self.data = b""

        class LaserScan(object):
            def __init__(self):
                self.header = Header()
                self.angle_min = self.angle_max = self.angle_increment = 0.0
                self.time_increment = self.scan_time = 0.0
                self.range_min = self.range_max = 0.0
                self.ranges = []
                self.intensities = []

        class PointCloud2(object):
            pass

        class VehicleOdometry(object):
            POSE_FRAME_NED = 1
            POSE_FRAME_FRD = 2
            VELOCITY_FRAME_BODY_FRD = 3

            def __init__(self):
                self._timestamp = 0
                self._timestamp_sample = 0
                self.pose_frame = 0
                self.position = [0.0, 0.0, 0.0]
                self.q = [1.0, 0.0, 0.0, 0.0]
                self.velocity_frame = 0
                self.velocity = [0.0, 0.0, 0.0]
                self.angular_velocity = [0.0, 0.0, 0.0]
                self.position_variance = [0.0, 0.0, 0.0]
                self.orientation_variance = [0.0, 0.0, 0.0]
                self.velocity_variance = [0.0, 0.0, 0.0]
                self.reset_counter = 0
                self.quality = 0

            @property
            def timestamp(self):
                return self._timestamp

            @timestamp.setter
            def timestamp(self, v):
                if not isinstance(v, int) or v < 0:
                    raise AssertionError("uint64 timestamp must be >= 0 (got %r)" % (v,))
                self._timestamp = v

            @property
            def timestamp_sample(self):
                return self._timestamp_sample

            @timestamp_sample.setter
            def timestamp_sample(self, v):
                if not isinstance(v, int) or v < 0:
                    raise AssertionError("uint64 timestamp_sample must be >= 0 (got %r)" % (v,))
                self._timestamp_sample = v

        class ExternalShutdownException(Exception):
            pass

        rclpy = types.ModuleType("rclpy")
        rclpy.init = lambda *a, **k: None
        rclpy.shutdown = lambda *a, **k: None
        rclpy.ok = lambda: env.ok
        rclpy.create_node = lambda name, parameter_overrides=None: FakeNode(name, parameter_overrides)
        rclpy.spin = lambda node: None

        rclpy_exec = types.ModuleType("rclpy.executors")
        rclpy_exec.ExternalShutdownException = ExternalShutdownException

        rclpy_node = types.ModuleType("rclpy.node")
        rclpy_node.Node = FakeNode

        rclpy_qos = types.ModuleType("rclpy.qos")
        rclpy_qos.qos_profile_sensor_data = "sensor_data"
        rclpy_qos.DurabilityPolicy = types.SimpleNamespace(TRANSIENT_LOCAL=1)
        rclpy_qos.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
        rclpy_qos.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1)
        rclpy_qos.QoSProfile = lambda **kw: kw

        rclpy_ser = types.ModuleType("rclpy.serialization")
        rclpy_ser.deserialize_message = lambda raw, cls: raw

        rclpy_param = types.ModuleType("rclpy.parameter")
        rclpy_param.Parameter = FakeParam

        rclpy_clock = types.ModuleType("rclpy.clock")
        rclpy_clock.Clock = FakeClock
        rclpy_clock.ClockType = types.SimpleNamespace(STEADY_TIME=1)

        rcl_if = types.ModuleType("rcl_interfaces")
        rcl_if_msg = types.ModuleType("rcl_interfaces.msg")
        rcl_if_msg.ParameterDescriptor = lambda **kw: kw

        g_msgs = types.ModuleType("geometry_msgs")
        g_msgs_msg = types.ModuleType("geometry_msgs.msg")
        g_msgs_msg.TransformStamped = TransformStamped
        g_msgs_msg.PoseWithCovarianceStamped = PoseWithCovarianceStamped
        g_msgs_msg.Vector3Stamped = Vector3Stamped

        n_msgs = types.ModuleType("nav_msgs")
        n_msgs_msg = types.ModuleType("nav_msgs.msg")
        n_msgs_msg.Odometry = Odometry

        s_msgs = types.ModuleType("sensor_msgs")
        s_msgs_msg = types.ModuleType("sensor_msgs.msg")
        s_msgs_msg.LaserScan = LaserScan
        s_msgs_msg.Image = Image
        s_msgs_msg.PointCloud2 = PointCloud2

        tf2 = types.ModuleType("tf2_ros")
        tf2_sb = types.ModuleType("tf2_ros.static_transform_broadcaster")

        class StaticTransformBroadcaster(object):
            def __init__(self, node):
                self.node = node
                self.sent = []

            def sendTransform(self, t):
                self.sent.append(t)

        tf2_sb.StaticTransformBroadcaster = StaticTransformBroadcaster

        px4_msgs = types.ModuleType("px4_msgs")
        px4_msgs_msg = types.ModuleType("px4_msgs.msg")
        px4_msgs_msg.VehicleOdometry = VehicleOdometry
        px4_msgs_msg.VehicleAttitude = type("VehicleAttitude", (), {})
        px4_msgs_msg.VehicleLocalPosition = type("VehicleLocalPosition", (), {})
        px4_msgs_msg.ManualControlSetpoint = type("ManualControlSetpoint", (), {})

        return {
            "rclpy": rclpy,
            "rclpy.executors": rclpy_exec,
            "rclpy.node": rclpy_node,
            "rclpy.qos": rclpy_qos,
            "rclpy.serialization": rclpy_ser,
            "rclpy.parameter": rclpy_param,
            "rclpy.clock": rclpy_clock,
            "rcl_interfaces": rcl_if,
            "rcl_interfaces.msg": rcl_if_msg,
            "geometry_msgs": g_msgs,
            "geometry_msgs.msg": g_msgs_msg,
            "nav_msgs": n_msgs,
            "nav_msgs.msg": n_msgs_msg,
            "sensor_msgs": s_msgs,
            "sensor_msgs.msg": s_msgs_msg,
            "tf2_ros": tf2,
            "tf2_ros.static_transform_broadcaster": tf2_sb,
            "px4_msgs": px4_msgs,
            "px4_msgs.msg": px4_msgs_msg,
        }

    def __enter__(self):
        mods = self._make_modules()
        for k, v in mods.items():
            self._saved[k] = sys.modules.get(k)
            sys.modules[k] = v
        return self

    def __exit__(self, *exc):
        for k, old in self._saved.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
        # Evict stub-imported driver modules so other tests start clean
        for mod_name in ("ydlidar_s2", "vio_view"):
            sys.modules.pop(mod_name, None)


def _pack_ydlidar_packet(ct, a0_deg, a1_deg, samples, per=3, bad_cs=False,
                         raw_fsa=None, raw_lsa=None):
    """Build a valid (or intentionally corrupted) YDLIDAR S2 Pro binary packet."""
    lsn = len(samples)
    fsa = raw_fsa if raw_fsa is not None else ((int(round(a0_deg * 64.0)) << 1) | 1)
    lsa = raw_lsa if raw_lsa is not None else ((int(round(a1_deg * 64.0)) << 1) | 1)
    hdr = bytearray(struct.pack("<HBBHHH", 0x55AA, ct, lsn, fsa & 0xFFFF, lsa & 0xFFFF, 0))
    body = bytearray()
    cs = 0x55AA ^ (ct | (lsn << 8)) ^ (fsa & 0xFFFF) ^ (lsa & 0xFFFF)
    for item in samples:
        if per == 3:
            inten, dist_mm = item
            w = (int(dist_mm) << 2) & 0xFFFF
            body.append(int(inten) & 0xFF)
            body += struct.pack("<H", w)
            cs ^= (int(inten) & 0xFF) ^ w
        else:
            dist_mm = item if not isinstance(item, tuple) else item[1]
            w = (int(dist_mm) << 2) & 0xFFFF
            body += struct.pack("<H", w)
            cs ^= w
    if bad_cs:
        cs ^= 0x1234
    hdr[8] = cs & 0xFF
    hdr[9] = (cs >> 8) & 0xFF
    return bytes(hdr + body)


def _pack_cdr_image(h, w, enc, pixel_bytes, stamp_sec=100, stamp_nsec=0,
                    frame_id="cam", step=None, bigendian=0, le=True):
    """Encode a sensor_msgs/Image in CDR format compatible with depth_obstacle.parse_image."""
    e = "<" if le else ">"
    out = bytearray(b"\x00\x01\x00\x00" if le else b"\x00\x00\x00\x00")
    out += struct.pack(e + "iI", stamp_sec, stamp_nsec)
    fb = frame_id.encode("utf-8") + b"\x00"
    out += struct.pack(e + "I", len(fb)) + fb
    while (len(out) - 4) % 4:
        out.append(0)
    out += struct.pack(e + "II", h, w)
    eb = enc.encode("utf-8") + b"\x00"
    out += struct.pack(e + "I", len(eb)) + eb
    out.append(bigendian)
    while (len(out) - 4) % 4:
        out.append(0)
    bpp = {"mono8": 1, "8UC1": 1, "bgr8": 3, "rgb8": 3, "16UC1": 2}.get(enc, 1)
    st = (w * bpp) if step is None else step
    out += struct.pack(e + "II", st, len(pixel_bytes)) + pixel_bytes
    return bytes(out)


def _pack_cdr_pointcloud2(h, w, frame_id="global", encap_byte1=1):
    """Encode a minimal CDR sensor_msgs/PointCloud2 header."""
    e = "<" if (encap_byte1 & 1) else ">"
    out = bytearray([0, encap_byte1, 0, 0])
    out += struct.pack(e + "iI", 10, 0)
    fb = frame_id.encode("utf-8") + b"\x00"
    out += struct.pack(e + "I", len(fb)) + fb
    while (len(out) - 4) % 4:
        out.append(0)
    out += struct.pack(e + "II", h, w)
    return bytes(out)


# ===========================================================================
# 0. Static Python 3.6.9 AST & bash -n checks
# ===========================================================================
class TestStaticCompat(unittest.TestCase):
    def test_python36_ast_all_owned_files(self):
        fstring_eq_re = re.compile(r'f(["\']).*\{[^}]*=[^=][^}]*\}.*\1')
        for path in OWNED_PY_FILES:
            with open(path, encoding="utf-8") as fp:
                src = fp.read()
            tree = ast.parse(src, filename=path, feature_version=(3, 6))
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.NamedExpr, "walrus in %s" % path)
                if isinstance(node, ast.arguments):
                    self.assertEqual(len(getattr(node, "posonlyargs", [])), 0, "posonlyargs in %s" % path)
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertFalse(a.name.startswith("pymavlink"), "pymavlink in %s" % path)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("pymavlink"), "pymavlink in %s" % path)
                    if node.module == "__future__":
                        self.assertNotIn("annotations", [a.name for a in node.names])
            self.assertIsNone(fstring_eq_re.search(src), "f-string '=' in %s" % path)

    def test_vio_bench_bash_syntax(self):
        p = subprocess.run(["bash", "-n", VIO_BENCH_SH], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, "bash -n failed: %s" % p.stderr)


# ===========================================================================
# 1. rs_ir_pub.py adversarial tests
# ===========================================================================
class TestRsIrPubAdversarial(unittest.TestCase):
    def _ae_args(self, **kw):
        d = dict(
            ae_exp_min=50.0, ae_exp_knee=12000.0, ae_exp_max=16000.0,
            ae_gain_base=16.0, ae_gain_max=248.0, ae_target=80.0,
            ae_sat_max=0.08, alt_ae_gap=1.5, alternate=True,
        )
        d.update(kw)
        return types.SimpleNamespace(**d)

    def test_tonemapper_extreme_exp_gain_overflow_and_empty_image(self):
        import rs_ir_pub as rip
        tm = rip.ToneMapper(c=8.0, headroom=16.0, clahe_clip=1.2, glare_thr=230.0)
        # Huge finite exp * gain overflows float to +inf -> previously math.log(0.0) ValueError
        for exp_us, gain, p50 in [
            (1e300, 1e300, 80.0),
            (1e300, 1e20, 80.0),
            (float("nan"), 16.0, float("nan")),
            (0.0, 0.0, 0.0),
            (-500.0, -16.0, -10.0),
            (12000.0, 64.0, 1e308),
            (1e-300, 1e-300, 18.0),
        ]:
            lut = tm.lut(p50, exp_us, gain, have_md=True)
            self.assertEqual(lut.shape, (256,))
            self.assertEqual(lut.dtype, np.uint8)
        # Empty image must not crash ToneMapper.process (with or without cv2)
        empty = np.empty((0, 0), dtype=np.uint8)
        lut = tm.lut(80.0, 10000.0, 32.0)
        out = tm.process(empty, lut)
        self.assertEqual(out.shape, (0, 0))
        with mock.patch.object(rip, "cv2", None):
            out2 = tm.process(empty, lut)
            self.assertEqual(out2.shape, (0, 0))

    def test_image_buf_stamp_negative_nonfinite_and_carry(self):
        import rs_ir_pub as rip

        with _FakeRosEnv() as ros:
            Image = sys.modules["sensor_msgs.msg"].Image
            ib = rip._ImageBuf(Image, 8, 6, "cam", "mono8", 1)
            # Negative timestamp (e.g. get_timestamp()==0 minus half-exposure 7 ms) must NOT set nanosec < 0
            msg_neg = ib.stamp(-0.007)
            self.assertGreaterEqual(msg_neg.header.stamp.sec, 0)
            self.assertTrue(0 <= msg_neg.header.stamp.nanosec < 1000000000)
            # NaN / Inf / huge > INT32_MAX must not crash
            for bad_t in (float("nan"), float("inf"), float("-inf"), 1e15):
                msg_b = ib.stamp(bad_t)
                self.assertTrue(0 <= msg_b.header.stamp.nanosec < 1000000000)
            # Rounding carry near .9999999999 must never set nanosec == 1000000000
            msg_c = ib.stamp(1.9999999999999998)
            self.assertTrue(0 <= msg_c.header.stamp.nanosec < 1000000000)
            self.assertEqual(msg_c.header.stamp.sec, 2)

    def test_autoexposure_nan_zero_and_backward_clock_jump(self):
        import rs_ir_pub as rip
        a = self._ae_args(alternate=False)
        lock = threading.Lock()
        ae = rip.AutoExposure(a, lambda: None, lock)
        try:
            orig_cmd = ae.cmd
            # NaN p50_roi (what roi_stats returns on empty ROI!) previously crashed split(NaN) with ValueError
            ae.update(float("nan"), 0.0, orig_cmd[0], orig_cmd[1])
            self.assertEqual(ae.cmd, orig_cmd)
            ae.update(80.0, float("nan"), orig_cmd[0], orig_cmd[1])
            self.assertEqual(ae.cmd, orig_cmd)
            # Zero / negative / NaN exp_act or gain_act must NOT slam cmd down to ae_exp_min (50 us)
            ae.update(20.0, 0.0, 0.0, 64.0)
            self.assertEqual(ae.cmd, orig_cmd)
            ae.update(20.0, 0.0, float("nan"), 64.0)
            self.assertEqual(ae.cmd, orig_cmd)
            ae.update(20.0, 0.0, 12000.0, 0.0)
            self.assertEqual(ae.cmd, orig_cmd)

            # Backward wall-clock jump (-442,595 s) must NOT freeze AutoExposure.update()
            wall = [1797334600.0]
            mono = [100.0]
            with mock.patch.object(rip.time, "time", side_effect=lambda: wall[0]), \
                 mock.patch.object(rip.time, "monotonic", side_effect=lambda: mono[0]):
                ae.update(25.0, 0.0, orig_cmd[0], orig_cmd[1])
                cmd1 = ae.cmd
                self.assertNotEqual(cmd1, orig_cmd, "Expected initial AE step")
                # Now jump wall clock backward by 5 days while monotonic advances 2.0 s
                wall[0] -= 442595.0
                mono[0] += 2.0
                ae.update(25.0, 0.0, cmd1[0], cmd1[1])
                self.assertNotEqual(ae.cmd, cmd1, "AE froze after backward wall-clock jump!")
        finally:
            if hasattr(ae, "stop"):
                ae.stop()

    def test_autoexposure_writer_runtime_error_does_not_deadlock(self):
        import rs_ir_pub as rip

        class FakeOpt(object):
            emitter_on_off = "emitter_on_off"
            emitter_enabled = "emitter_enabled"
            exposure = "exposure"
            gain = "gain"

        fake_rs = types.SimpleNamespace(option=FakeOpt)

        class FlakySensor(object):
            def __init__(self):
                self.calls = []
                self.fail_next = True

            def set_option(self, opt, val):
                self.calls.append((opt, val))
                if self.fail_next and opt == FakeOpt.exposure:
                    self.fail_next = False
                    raise RuntimeError("USB transfer error")

        sensor = FlakySensor()
        a = self._ae_args(alternate=True)
        lock = threading.Lock()
        with mock.patch.object(rip, "rs", fake_rs):
            ae = rip.AutoExposure(a, lambda: sensor, lock)
            try:
                # Trigger a write that fails mid-way with RuntimeError
                ae.cmd = (6000, 16)
                ae.ev.set()
                # Wait for writer thread to finish handling the RuntimeError
                deadline = time.monotonic() + 2.0
                while len(sensor.calls) < 3 and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)
                # Previously t_busy > t_done stayed True FOREVER -> in_write deadlocked permanently!
                self.assertFalse(
                    ae.t_busy > ae.t_done,
                    "AE writer left t_busy (%s) > t_done (%s) after RuntimeError -> permanent deadlock!"
                    % (ae.t_busy, ae.t_done),
                )
                if hasattr(ae, "is_writing"):
                    self.assertFalse(ae.is_writing(now=time.monotonic() + 1.0))
                # Subsequent write MUST succeed
                ae.cmd = (8000, 16)
                ae.ev.set()
                deadline = time.monotonic() + 2.0
                while ae.writes < 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(ae.writes, 1, "AE writer did not recover after RuntimeError")
            finally:
                if hasattr(ae, "stop"):
                    ae.stop()

    def test_camera_set_alternate_none_sensor_and_ensure_settings_lock(self):
        import rs_ir_pub as rip
        a = types.SimpleNamespace(
            alternate=True, fps=30, width=640, height=480, ae_roi="0.1,0.25,0.9,0.875",
            exposure=0, alt_ae="own",
        )
        cam = rip.Camera(a)
        # depth_sensor() returns None (USB disconnect right before set_alternate) -> must raise RuntimeError (caught by open), NOT AttributeError!
        with self.assertRaises(RuntimeError):
            cam.set_alternate()
        # ensure_settings() when pipe is None must return False cleanly, never AttributeError
        self.assertFalse(cam.ensure_settings())

    def test_rs_ir_pub_kalibr_yaml_cv2_and_ae_invalid_params(self):
        import rs_ir_pub as rip
        # AutoExposure must reject <=0 or non-finite config params (no ZeroDivisionError in split)
        with self.assertRaises(ValueError):
            rip.AutoExposure(self._ae_args(ae_gain_base=0.0), lambda: None, threading.Lock())
        with self.assertRaises(ValueError):
            rip.AutoExposure(self._ae_args(ae_exp_knee=float("nan")), lambda: None, threading.Lock())

        # kalibr_yaml() output must parse cleanly in cv2.FileStorage (docs/gotchas.md YAML rule)
        intr = types.SimpleNamespace(fx=385.1, fy=385.2, ppx=320.5, ppy=240.2, width=640, height=480)
        R = rip.frd_to_flu(rip.ROTATIONS["fwd_down12"])
        yml = rip.kalibr_yaml(intr, 0.050, "/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw", R, 0.0098)
        td = tempfile.mkdtemp(prefix="rip_yml_")
        try:
            p = os.path.join(td, "kalibr_imucam_chain.yaml")
            rip._atomic_write_text(p, yml)
            fs = cv2.FileStorage(p, cv2.FILE_STORAGE_READ)
            try:
                self.assertTrue(fs.isOpened())
                c0 = fs.getNode("cam0")
                self.assertAlmostEqual(c0.getNode("timeshift_cam_imu").real(), 0.0098, places=4)
            finally:
                fs.release()
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_rs_ir_pub_main_loop_clock_jump_bad_md_and_worker_survival(self):
        """Full mocked rs_ir_pub.main() loop: verifies zero/NaN metadata fallback, backward wall-clock jump
        during t_skip + in_write, atomic --ready-file, and ir_worker surviving a per-frame publish error."""
        import rs_ir_pub as rip

        class FakeOpt(object):
            emitter_on_off = 1
            emitter_enabled = 2
            enable_auto_exposure = 3
            exposure = 4
            gain = 5
            global_time_enabled = 6
            laser_power = 7

        class FakeMD(object):
            actual_exposure = 10
            gain_level = 11
            frame_emitter_mode = 12
            frame_laser_power = 13

        class FakeFrame(object):
            def __init__(self, fn, ts_ms, img, exp_md=10000.0, gain_md=32.0, em=0):
                self._fn = fn
                self._ts = ts_ms
                self._img = img
                self._exp = exp_md
                self._gain = gain_md
                self._em = em

            def get_frame_number(self):
                return self._fn

            def get_frame_timestamp_domain(self):
                return "global_time"

            def get_timestamp(self):
                return self._ts

            def get_data(self):
                return self._img

            def supports_frame_metadata(self, k):
                return k in (FakeMD.actual_exposure, FakeMD.gain_level, FakeMD.frame_emitter_mode)

            def get_frame_metadata(self, k):
                if k == FakeMD.actual_exposure:
                    return self._exp
                if k == FakeMD.gain_level:
                    return self._gain
                return self._em

        class FakeFrameset(object):
            def __init__(self, f1, f2, fd=None):
                self._f1, self._f2, self._fd = f1, f2, fd

            def get_infrared_frame(self, idx):
                return self._f1 if idx == 1 else self._f2

            def get_depth_frame(self):
                return self._fd

        img_ok = np.full((16, 16), 90, dtype=np.uint8)
        dep_ok = np.full((16, 16), 1500, dtype=np.uint16)
        frames = [
            FakeFrameset(FakeFrame(1, 0.0, img_ok, exp_md=0.0, gain_md=0.0, em=0),
                         FakeFrame(1, 0.0, img_ok, exp_md=0.0, gain_md=0.0, em=0),
                         FakeFrame(1, 0.0, dep_ok, em=0)),
            FakeFrameset(FakeFrame(2, 1700000000000.0, img_ok, exp_md=10000.0, gain_md=32.0, em=0),
                         FakeFrame(2, 1700000000000.0, img_ok, exp_md=10000.0, gain_md=32.0, em=0),
                         FakeFrame(2, 1700000000000.0, dep_ok, em=0)),
            FakeFrameset(FakeFrame(3, 1700000000067.0, img_ok, exp_md=10000.0, gain_md=32.0, em=0),
                         FakeFrame(3, 1700000000067.0, img_ok, exp_md=10000.0, gain_md=32.0, em=0),
                         FakeFrame(3, 1700000000067.0, dep_ok, em=0)),
        ]
        idx = [0]
        wall = [1797334600.0]
        mono = [100.0]

        class FakePipe(object):
            def wait_for_frames(self, ms):
                i = idx[0]
                if i >= len(frames):
                    time.sleep(0.05)  # allow ir_worker to drain last frame before shutdown
                    ros.ok = False
                    raise RuntimeError("done")
                if i > 0:
                    time.sleep(0.03)
                idx[0] += 1
                mono[0] += 0.067
                if i == 1:
                    wall[0] -= 442595.0  # backward wall-clock jump mid-stream!
                return frames[i]

            def stop(self):
                pass

            def get_active_profile(self):
                return types.SimpleNamespace(get_device=lambda: None)

        fake_rs = types.SimpleNamespace(
            option=FakeOpt,
            frame_metadata_value=FakeMD,
            timestamp_domain=types.SimpleNamespace(global_time="global_time"),
            context=lambda: types.SimpleNamespace(devices=[object()]),
        )
        td = tempfile.mkdtemp(prefix="rip_main_")
        ready_p = os.path.join(td, ".camera_ready")
        try:
            with _FakeRosEnv() as ros, \
                 mock.patch.object(rip, "rs", fake_rs), \
                 mock.patch.object(rip, "MD", FakeMD), \
                 mock.patch.object(rip.time, "time", side_effect=lambda: wall[0]), \
                 mock.patch.object(rip.time, "monotonic", side_effect=lambda: mono[0]), \
                 mock.patch.object(sys, "argv", ["rs_ir_pub.py", "--width", "16", "--height", "16",
                                                 "--no-alternate", "--no-reset", "--ready-file", ready_p]):
                def fake_open(self_cam, reset):
                    self_cam.pipe = FakePipe()
                    self_cam.intr = types.SimpleNamespace(width=16, height=16, fx=385.0, fy=385.0, ppx=8.0, ppy=8.0)
                    self_cam.baseline = 0.05
                    return True

                with mock.patch.object(rip.Camera, "open", fake_open), \
                     mock.patch.object(rip.Camera, "ensure_settings", return_value=False):
                    # Inject a one-shot exception in infra1 publisher on frame 1 to prove ir_worker survives!
                    orig_create = sys.modules["rclpy"].create_node
                    fail_once = [True]

                    def wrapped_create(name, **kw):
                        n = orig_create(name, **kw)
                        orig_cp = n.create_publisher

                        def wrapped_cp(mt, topic, q):
                            p = orig_cp(mt, topic, q)
                            if topic == "/camera/infra1/image_rect_raw":
                                orig_pub = p.publish

                                def flaky_pub(msg):
                                    if fail_once[0]:
                                        fail_once[0] = False
                                        raise RuntimeError("transient dds glitch")
                                    orig_pub(msg)
                                p.publish = flaky_pub
                            return p
                        n.create_publisher = wrapped_cp
                        return n

                    with mock.patch.object(sys.modules["rclpy"], "create_node", side_effect=wrapped_create):
                        rc = rip.main()
                self.assertEqual(rc, 0)
                self.assertTrue(os.path.isfile(ready_p))
                node = ros.nodes[0]
                # Even though frame 1 hit a transient publish exception in ir_worker + had exp_md=0,
                # ir_worker survived and published subsequent frames despite -5d wall-clock jump!
                self.assertGreaterEqual(len(node.pubs["/camera/infra1/image_rect_raw"].msgs), 1)
        finally:
            shutil.rmtree(td, ignore_errors=True)


# ===========================================================================
# 2. ydlidar_s2.py adversarial tests
# ===========================================================================
class TestYdlidarS2Adversarial(unittest.TestCase):
    def _make_node_no_hw(self, ydl, fake_fd=99, bins=360, rmin=0.10, rmax=8.0,
                         target_hz=0.0, pwm_chan=-1):
        with mock.patch.object(ydl, "open_serial", return_value=fake_fd), \
             mock.patch.object(ydl.threading, "Thread") as th_cls:
            th_cls.return_value = mock.MagicMock()
            node = ydl.YdlidarS2()
            node.nbins = bins
            node.rmin = rmin
            node.rmax = rmax
            node.target_hz = target_hz
            node._new_rev()
            return node

    def test_open_serial_closes_fd_on_termios_error(self):
        with _FakeRosEnv():
            import ydlidar_s2 as ydl
            closed = []
            with mock.patch.object(ydl.os, "open", return_value=42), \
                 mock.patch.object(ydl.termios, "tcgetattr", side_effect=OSError(errno.ENOTTY, "not a tty")), \
                 mock.patch.object(ydl.os, "close", side_effect=lambda fd: closed.append(fd)):
                with self.assertRaises(OSError):
                    ydl.open_serial("/dev/null", 115200)
            self.assertEqual(closed, [42], "open_serial leaked FD when termios.tcgetattr failed!")

    def test_corrupt_truncated_checksum_and_angle_wrap_discontinuity(self):
        with _FakeRosEnv():
            import ydlidar_s2 as ydl
            node = self._make_node_no_hw(ydl)
            # 1) Direct _checksum_ok on truncated / lsn=0 buffer must return False, not ValueError
            self.assertFalse(node._checksum_ok(bytearray(b"\xaa\x55\x00\x05\x01\x00\x01\x00\x00\x00"), 5, 3))
            self.assertFalse(node._checksum_ok(bytearray(b"\xaa\x55\x00\x00\x01\x00\x01\x00\x00\x00"), 0, 3))

            # 2) Valid 0/360 wrap packet (350 deg -> 10 deg, 5 samples) MUST interpolate cleanly across 0 deg
            node.fmt = 3
            p_start = _pack_ydlidar_packet(1, 0.0, 0.0, [(100, 2000)], per=3)
            p_wrap = _pack_ydlidar_packet(0, 350.0, 10.0, [(100, 2000)] * 5, per=3)
            p_end = _pack_ydlidar_packet(1, 0.0, 0.0, [(100, 2000)], per=3)
            node.buf = bytearray(p_start + p_wrap)
            node._parse(10.0)
            node.buf += bytearray(p_end)
            node._parse(10.16)
            self.assertEqual(len(node.pub.msgs), 1)
            scan = node.pub.msgs[0]
            finite_bins = [i for i, r in enumerate(scan.ranges) if math.isfinite(r)]
            # All 5 samples + start sample lie within [-15, +15] deg of 0 deg (bin 180)
            for idx in finite_bins:
                self.assertTrue(160 <= idx <= 200, "Wrap sample landed at wrong bin %d!" % idx)

            # 3) Corrupt header with FSA >= 360 deg (e.g. a0=400, a1=10 -> negative span -30 deg!) MUST be rejected
            node._new_rev()
            bad_fsa = ((int(round(400.0 * 64.0)) << 1) | 1)
            p_oob = _pack_ydlidar_packet(0, 0.0, 10.0, [(100, 1500)] * 10, per=3, raw_fsa=bad_fsa)
            node.buf = bytearray(p_oob)
            node._parse(11.0)
            self.assertEqual(node.pts_rev, 0, "Corrupt FSA>=360 deg packet was accepted into scan!")

            # 4) Backward jitter packet (a0=100.05, a1=100.00 -> span wraps to 359.95 deg, spraying 360 deg!)
            # MUST be rejected instead of smearing phantom walls all around the drone!
            node._new_rev()
            p_jitter = _pack_ydlidar_packet(0, 100.05, 100.00, [(100, 1200)] * 10, per=3)
            node.buf = bytearray(p_jitter)
            node._parse(11.1)
            self.assertEqual(node.pts_rev, 0, "Backward-jitter 359.95-deg spray packet polluted scan!")

            # 5) Fuzz 500 random corrupt byte chunks: never crash, buffer remains bounded
            rng = np.random.default_rng(7)
            for k in range(500):
                chunk = rng.integers(0, 256, size=int(rng.integers(1, 200)), dtype=np.uint8).tobytes()
                node.buf += chunk
                node._parse(20.0 + k * 0.01)
                self.assertLessEqual(len(node.buf), 65536)

    def test_reader_eof_no_tight_cpu_spin_and_recovers(self):
        with _FakeRosEnv() as ros:
            import ydlidar_s2 as ydl
            node = self._make_node_no_hw(ydl, fake_fd=77)
            # Simulate a disconnected serial port: select returns readable immediately, os.read returns b"" (EOF)
            select_calls = [0]
            sleep_calls = []

            def fake_select(rlist, wlist, xlist, timeout):
                select_calls[0] += 1
                if select_calls[0] > 40:
                    node.running = False
                return (rlist, [], [])

            def fake_sleep(s):
                sleep_calls.append(s)
                if len(sleep_calls) >= 3:
                    node.running = False

            with mock.patch.object(ydl.select, "select", side_effect=fake_select), \
                 mock.patch.object(ydl.os, "read", return_value=b""), \
                 mock.patch.object(ydl.os, "close", return_value=None), \
                 mock.patch.object(ydl, "open_serial", side_effect=OSError(errno.ENOENT, "gone")), \
                 mock.patch.object(ydl.time, "sleep", side_effect=fake_sleep):
                node._reader()

            self.assertGreaterEqual(
                len(sleep_calls), 1,
                "ydlidar_s2._reader spun %d iterations with 0 sleeps on serial EOF (100%% CPU spin)!" % select_calls[0],
            )
            self.assertLess(select_calls[0], 10, "Reader spun tightly instead of backing off on EOF!")

    def test_reader_oserror_and_pwm_oserror_do_not_kill_reader(self):
        with _FakeRosEnv():
            import ydlidar_s2 as ydl
            node = self._make_node_no_hw(ydl, fake_fd=88, target_hz=10.0)
            # 1) PWM sysfs OSError during _motor must NOT raise out of _packet/_parse
            bad_pwm = mock.MagicMock()
            bad_pwm.duty = 50.0
            bad_pwm.set.side_effect = OSError(errno.EIO, "sysfs error")
            node.pwm = bad_pwm
            node.probe = 2
            node.mc_works = True
            node.rev_hz = 6.0
            node._motor(0.16, 100.0)  # must not raise

            # 2) Pwm.set(NaN) must not crash with ValueError
            pwm = object.__new__(ydl.Pwm)
            pwm.dir = "/nonexistent"
            pwm.period = 10000000
            pwm.duty = 50.0
            pwm._w = mock.MagicMock()
            pwm.set(float("nan"))
            self.assertEqual(pwm.duty, 50.0)
            pwm._w.assert_not_called()

            # 3) os.read raising EIO must NOT crash _reader()
            node.running = True
            calls = [0]

            def fake_read(fd, n):
                calls[0] += 1
                if calls[0] >= 2:
                    node.running = False
                raise OSError(errno.EIO, "input/output error")

            with mock.patch.object(ydl.select, "select", return_value=([88], [], [])), \
                 mock.patch.object(ydl.os, "read", side_effect=fake_read), \
                 mock.patch.object(ydl.os, "close", return_value=None), \
                 mock.patch.object(ydl, "open_serial", return_value=88), \
                 mock.patch.object(ydl.time, "sleep", return_value=None):
                node._reader()  # must return cleanly without uncaught OSError

            # 4) Calling close() twice must not raise EBADF
            node.fd = 88
            node.pwm = None
            close_calls = [0]

            def fake_close(fd):
                close_calls[0] += 1
                if close_calls[0] > 1:
                    raise OSError(errno.EBADF, "bad fd")

            with mock.patch.object(ydl.os, "close", side_effect=fake_close):
                node.close()
                node.close()

    def test_autodetect_2byte_3byte_and_pwm_invalid_hz(self):
        with _FakeRosEnv():
            import ydlidar_s2 as ydl
            with self.assertRaises(ValueError):
                ydl.Pwm(0, 2, 0.0)
            with self.assertRaises(ValueError):
                ydl.Pwm(0, 2, float("nan"))

            # Auto-detect 3-byte format from fmt=0 across 25 packets, then recover after 60 bad packets
            node = self._make_node_no_hw(ydl)
            self.assertEqual(node.fmt, 0)
            stream = bytearray()
            for i in range(25):
                ct = 1 if (i % 10 == 0) else 0
                a0 = (i * 15.0) % 360.0
                a1 = (a0 + 10.0) % 360.0
                stream += _pack_ydlidar_packet(ct, a0, a1, [(120, 1800)] * 4, per=3)
            node.buf = stream
            node._parse(50.0)
            self.assertEqual(node.fmt, 3)
            # 60 consecutive bad checksums must drop back to fmt=0 for re-detection
            bad = _pack_ydlidar_packet(0, 10.0, 20.0, [(120, 1800)] * 4, per=3, bad_cs=True)
            node.buf = bytearray(bad * 60)
            node._parse(51.0)
            self.assertEqual(node.fmt, 0)


# ===========================================================================
# 3. vio_autostart.py adversarial tests
# ===========================================================================
class TestVioAutostartAdversarial(unittest.TestCase):
    def test_corrupt_json_files_never_crash_settings_or_recent_apply(self):
        import vio_autostart as va
        td = tempfile.mkdtemp(prefix="va_test_")
        try:
            data_d = os.path.join(td, "data")
            os.makedirs(data_d)
            cfg_p = os.path.join(td, "vio_autostart.json")
            args_p = os.path.join(data_d, ".vio_args.json")
            pick_p = os.path.join(data_d, ".lidar_map_pick")
            mark_p = os.path.join(td, "vio_apply_t")

            with mock.patch.object(va, "WS", td), \
                 mock.patch.object(va, "CONFIG", cfg_p), \
                 mock.patch.object(va, "ARGS_FILE", args_p), \
                 mock.patch.object(va, "PICK_FILE", pick_p), \
                 mock.patch.object(va, "APPLY_MARK", mark_p):
                # Non-dict valid JSON in every file: list, int, string, bad "t", non-str lidar_map
                for bad_json in ("[1, 2, 3]", "42", '"hello"', '{"t": "not-a-float", "lidar_map": 123}'):
                    for p in (cfg_p, args_p, pick_p):
                        with open(p, "w") as fp:
                            fp.write(bad_json)
                    self.assertIsInstance(va.recent_apply(), bool)
                    body0, _ = va.settings(True)
                    self.assertIsInstance(body0, dict)
                    body1, _ = va.settings(False)
                    self.assertIsInstance(body1, dict)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_depth_supervisor_pid_zero_negative_and_root_eperm(self):
        import vio_autostart as va
        td = tempfile.mkdtemp(prefix="va_pid_")
        try:
            lock_p = os.path.join(td, "startup.lock")
            cron_out = b"@reboot /home/jetson/ps4cam-drone-depth/realsense_start.py\n"
            with mock.patch.object(va, "DEPTH_LOCK", lock_p), \
                 mock.patch.object(va, "uptime", return_value=5.0), \
                 mock.patch.object(va.subprocess, "check_output", return_value=cron_out):
                # PID 0 or -1 in stale/corrupt lock file must NEVER invoke os.kill(0/-1, 0) or return True!
                for bad_pid in ("0", "-1", "-42"):
                    with open(lock_p, "w") as fp:
                        fp.write(bad_pid + "\n")
                    with mock.patch.object(va.os, "kill") as mk:
                        self.assertFalse(va.depth_supervisor_settled(), "Bad PID %s reported settled!" % bad_pid)
                        mk.assert_not_called()

                # Root-owned supervisor PID -> os.kill raises EPERM -> process EXISTS -> must return True!
                with open(lock_p, "w") as fp:
                    fp.write("1234\n")
                with mock.patch.object(va.os, "kill", side_effect=PermissionError(errno.EPERM, "Operation not permitted")):
                    self.assertTrue(
                        va.depth_supervisor_settled(),
                        "EPERM from os.kill(root_pid, 0) must mean process exists (docs/gotchas.md)!",
                    )
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_backward_clock_jump_and_failed_first_apply(self):
        import vio_autostart as va
        td = tempfile.mkdtemp(prefix="va_clk_")
        try:
            data_d = os.path.join(td, "data")
            os.makedirs(data_d)
            # Stale bench args from earlier session on disk
            args_p = os.path.join(data_d, ".vio_args.json")
            with open(args_p, "w") as fp:
                json.dump({"mode": "bench", "lidar": False, "t": 100.0}, fp)

            wall = [1797334600.0]
            mono = [100.0]
            apply_calls = []

            def fake_apply(body):
                apply_calls.append(dict(body))
                if len(apply_calls) == 1:
                    return {"ok": False, "msg": "recording: stop it first"}
                return {"ok": True, "msg": "started"}

            # Run 3 ticks of the watchdog loop:
            # Tick 1 (mono=100): first apply fails (ok=False) -> backoff 60 s, MUST keep first=True!
            # Clock jumps BACKWARD by -442,595 s!
            # Tick 2 (mono=131): still within 60 s backoff -> must NOT apply yet (proves ok=False bumped fails!)
            # Tick 3 (mono=165): monotonic backoff elapsed despite wall clock being -5 days -> MUST retry with mode='flight'!
            tick_i = [0]

            def fake_sleep(_s):
                tick_i[0] += 1
                if tick_i[0] == 1:
                    wall[0] -= 442595.0
                    mono[0] += 31.0
                elif tick_i[0] == 2:
                    mono[0] += 35.0
                else:
                    raise SystemExit(0)

            with mock.patch.object(va, "WS", td), \
                 mock.patch.object(va, "NO_AUTOSTART", os.path.join(td, "NO_AUTOSTART")), \
                 mock.patch.object(va, "USER_STOP", os.path.join(td, "USER_STOP")), \
                 mock.patch.object(va, "CONFIG", os.path.join(td, "vio_autostart.json")), \
                 mock.patch.object(va, "ARGS_FILE", args_p), \
                 mock.patch.object(va, "PICK_FILE", os.path.join(data_d, ".lidar_map_pick")), \
                 mock.patch.object(va, "APPLY_MARK", os.path.join(td, "vio_apply_t")), \
                 mock.patch.object(va, "container_running", return_value=False), \
                 mock.patch.object(va, "d430_present", return_value=True), \
                 mock.patch.object(va, "ctl_up", return_value=True), \
                 mock.patch.object(va, "depth_supervisor_settled", return_value=True), \
                 mock.patch.object(va, "apply", side_effect=fake_apply), \
                 mock.patch.object(va.time, "time", side_effect=lambda: wall[0]), \
                 mock.patch.object(va.time, "monotonic", side_effect=lambda: mono[0]), \
                 mock.patch.object(va.time, "sleep", side_effect=fake_sleep), \
                 mock.patch.object(sys, "argv", ["vio_autostart.py"]):
                with self.assertRaises(SystemExit):
                    va.main()

            self.assertEqual(len(apply_calls), 2,
                             "Expected retry after monotonic backoff despite -5d wall jump (calls=%r)" % (apply_calls,))
            self.assertEqual(apply_calls[0]["mode"], "flight")
            self.assertEqual(
                apply_calls[1]["mode"], "flight",
                "Failed first boot apply flipped first=False and downgraded retry to stale bench mode!",
            )
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_lidar_map_pick_auto_none_and_d430_no_fd_leak(self):
        import vio_autostart as va
        td = tempfile.mkdtemp(prefix="va_pick_")
        try:
            data_d = os.path.join(td, "data")
            os.makedirs(data_d)
            pick_p = os.path.join(data_d, ".lidar_map_pick")
            with mock.patch.object(va, "WS", td), \
                 mock.patch.object(va, "CONFIG", os.path.join(td, "missing.json")), \
                 mock.patch.object(va, "ARGS_FILE", os.path.join(data_d, ".vio_args.json")), \
                 mock.patch.object(va, "PICK_FILE", pick_p):
                for tok in ("auto", "none"):
                    with open(pick_p, "w") as fp:
                        json.dump({"lidar_map": tok, "t": time.time()}, fp)
                    body, src = va.settings(True)
                    self.assertEqual(body["lidar_map"], tok)
                    self.assertIn(tok, src)

            # Verify d430_present() closes files cleanly (zero ResourceWarning under -W error::ResourceWarning)
            usb_d = os.path.join(td, "usb_dev")
            os.makedirs(usb_d)
            with open(os.path.join(usb_d, "idVendor"), "w") as fp:
                fp.write("8086\n")
            with open(os.path.join(usb_d, "product"), "w") as fp:
                fp.write("Intel(R) RealSense(TM) Depth Camera 430\n")
            with mock.patch.object(va.glob, "glob", return_value=[os.path.join(usb_d, "idVendor")]):
                self.assertTrue(va.d430_present())
        finally:
            shutil.rmtree(td, ignore_errors=True)


# ===========================================================================
# 4. vio_view.py adversarial tests
# ===========================================================================
class _DirectSubs(object):
    """px4_cdr.PolledSubs stand-in: subscriptions land in node.subs, drains are counted."""
    made = []

    def __init__(self, node, depth=10):
        self.node, self.drains = node, 0
        _DirectSubs.made.append(self)

    def subscribe(self, msg_type, topic, cb, qos, raw=False, keep_all=True):
        return self.node.create_subscription(msg_type, topic, cb, qos, raw=raw)

    def drain(self):
        self.drains += 1


class TestVioViewAdversarial(unittest.TestCase):
    def _pose_msg(self, t, pos, q_xyzw=(0.0, 0.0, 0.0, 1.0)):
        Pose = sys.modules["geometry_msgs.msg"].PoseWithCovarianceStamped
        m = Pose()
        m.header.stamp.sec = int(t)
        m.header.stamp.nanosec = int((t - int(t)) * 1e9)
        m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = pos
        m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z, m.pose.pose.orientation.w = q_xyzw
        return m

    def test_images_are_fetched_once_a_second_unless_somebody_watches(self):
        """In flight nobody watches: taking all 15 images/s cost most of this node's 14.8 % of a core (2026-12-23)."""
        with _FakeRosEnv() as ros:
            import vio_view as vv
            vv.PolledSubs = _DirectSubs
            _DirectSubs.made = []
            st, mono = vv.State(), [100.0]
            with mock.patch.object(vv.time, "monotonic", side_effect=lambda: mono[0]):
                node = vv.make_node(st, fps=5.0, reset_speed=2.5, reset_dist=0.0)
                small, images = _DirectSubs.made
                poll = [cb for cb in [t[1] if isinstance(t, tuple) else getattr(t, "cb", t) for t in node.timers] if cb.__name__ == "poll"][0]

                def run(sec):
                    small.drains = images.drains = 0
                    for _ in range(int(sec * 10)):
                        mono[0] += 0.1
                        poll()
                    return small.drains, images.drains
                n_small, n_img = run(10.0)
                self.assertEqual(n_small, 100)
                self.assertLessEqual(n_img, 11)
                st.viewers = 1
                self.assertGreaterEqual(run(10.0)[1], 48)
            exp = [s for s in node.subs if s.topic == "/camera/infra1/exposure"][0]
            exp.cb(None)
            self.assertEqual(st.counts["cam"], 1)

    def test_nan_pose_triggers_watchdog_and_never_poisons_state_json(self):
        with _FakeRosEnv() as ros:
            import vio_view as vv
            vv.PolledSubs = _DirectSubs
            st = vv.State()
            node = vv.make_node(st, fps=7.0, reset_speed=2.5, reset_dist=0.0)
            pose_sub = [s for s in node.subs if s.topic == "/ov_msckf/poseimu"][0]

            with mock.patch.object(vv, "reset_openvins", wraps=vv.reset_openvins) as m_rst, \
                 mock.patch.object(vv.threading, "Thread") as m_th:
                m_th.return_value = mock.MagicMock()
                # Feed two clean poses, then a NaN-diverged pose (with reset_dist=0 as in flight mode!)
                pose_sub.cb(self._pose_msg(10.0, (0.0, 0.0, 1.0)))
                pose_sub.cb(self._pose_msg(10.1, (0.1, 0.0, 1.0)))
                pose_sub.cb(self._pose_msg(10.2, (float("nan"), 0.0, 1.0)))
                self.assertGreaterEqual(
                    m_rst.call_count, 1,
                    "NaN pose bypassed divergence watchdog (reset_openvins never called)!",
                )
            # st.dist and st.path must remain strictly finite and JSON-serializable (allow_nan=False)
            self.assertTrue(math.isfinite(st.dist), "st.dist poisoned to %r" % (st.dist,))
            for pt in st.path:
                self.assertTrue(all(math.isfinite(v) for v in pt), "st.path poisoned with non-finite %r" % (pt,))

    def test_backward_clock_jump_does_not_blind_watchdog(self):
        with _FakeRosEnv():
            import vio_view as vv
            vv.PolledSubs = _DirectSubs
            wall = [1797334600.0]
            mono = [100.0]
            with mock.patch.object(vv.time, "time", side_effect=lambda: wall[0]), \
                 mock.patch.object(vv.time, "monotonic", side_effect=lambda: mono[0]), \
                 mock.patch.object(vv.threading, "Thread") as m_th:
                m_th.return_value = mock.MagicMock()
                st = vv.State()
                node = vv.make_node(st, fps=7.0, reset_speed=2.5, reset_dist=30.0)
                pose_sub = [s for s in node.subs if s.topic == "/ov_msckf/poseimu"][0]

                # Trigger an initial reset at mono=100, wall=T0
                with st.lock:
                    vv.reset_openvins(st, "test")
                self.assertEqual(st.resets, 1)

                # Advance monotonic 10 s (> 4 s cooldown), but jump wall clock BACKWARD by -5 days!
                wall[0] -= 442595.0
                mono[0] += 10.0
                # Feed 10 diverging poses at 10 m/s -> watchdog MUST trigger a 2nd reset!
                for k in range(12):
                    pose_sub.cb(self._pose_msg(20.0 + k * 0.1, (k * 1.0, 0.0, 1.0)))
                self.assertEqual(
                    st.resets, 2,
                    "Backward wall-clock jump blinded vio_view divergence watchdog!",
                )

    def test_reset_openvins_kills_only_original_pid_not_restarted_node(self):
        with _FakeRosEnv():
            import vio_view as vv
            vv.PolledSubs = _DirectSubs
            st = vv.State()
            # Simulate pgrep returning original PID 1001, which exits immediately on SIGINT.
            # When the thread checks survivors, PID 1001 is dead -> MUST NOT call pkill -KILL (which would kill newly restarted PID 2002)!
            kill_log = []

            def fake_kill(pid, sig):
                kill_log.append((pid, sig))
                if sig == 0:
                    raise ProcessLookupError(errno.ESRCH, "No such process")

            pkill_calls = []
            threads = []
            orig_thread = threading.Thread

            def capture_thread(*a, **kw):
                t = orig_thread(*a, **kw)
                threads.append(t)
                return t

            with mock.patch.object(vv.subprocess, "check_output", return_value=b"1001\n"), \
                 mock.patch.object(vv.subprocess, "call", side_effect=lambda cmd, **k: pkill_calls.append(cmd) or 0), \
                 mock.patch.object(vv.os, "kill", side_effect=fake_kill, create=True), \
                 mock.patch.object(vv.time, "sleep", return_value=None), \
                 mock.patch.object(vv.threading, "Thread", side_effect=capture_thread):
                with st.lock:
                    vv.reset_openvins(st, "speed 10 m/s")
                for t in threads:
                    t.join(timeout=2.0)

            self.assertEqual(
                pkill_calls, [],
                "reset_openvins still uses blind pkill -KILL which kills newly restarted OpenVINS: %r" % (pkill_calls,),
            )
            self.assertTrue(any(pid == 1001 for pid, _ in kill_log), "Expected exact-PID signal to 1001")

    def test_corrupt_camera_image_and_state_json_http(self):
        with _FakeRosEnv():
            import vio_view as vv
            vv.PolledSubs = _DirectSubs
            st = vv.State()
            node = vv.make_node(st, fps=7.0, reset_speed=2.5, reset_dist=30.0)
            cam_sub = [s for s in node.subs if s.topic == "/camera/infra1/image_rect_raw"][0]
            # Truncated / corrupt CDR image must NOT crash on_cam
            cam_sub.cb(b"\x00\x01\x00\x00short")
            # Zero-dimension image must NOT poison st.ir with NaN
            cam_sub.cb(_pack_cdr_image(0, 0, "mono8", b""))
            if st.ir is not None:
                self.assertTrue(all(math.isfinite(v) for v in st.ir.values()))
            # Corrupt parked frame in jpeg_for_client must NOT crash HTTP handler
            with st.lock:
                st.raw = (b"\x00\x01bad", "raw", time.monotonic())
                st.raw_seq = 1
            jpg, _ = vv.jpeg_for_client(st, 7.0)
            self.assertIsNone(jpg)
            # Handler must have a finite socket timeout so dead /stream.mjpg clients don't leak trackhist sub
            H = vv.make_handler(st, 7.0)
            self.assertIsNotNone(getattr(H, "timeout", None), "vio_view HTTP handler missing socket timeout!")
            self.assertGreater(H.timeout, 0)

            # Live HTTP GET /state.json must return strict RFC JSON even after corrupt IR / NaN pose
            srv = vv.Server(("127.0.0.1", 0), H)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    conn.request("GET", "/state.json")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    raw_body = resp.read().decode("utf-8")
                    # Strict JSON parse: reject NaN/Infinity tokens!
                    def _no_nan(tok):
                        raise AssertionError("Non-RFC JSON token %r in /state.json" % (tok,))
                    parsed = json.loads(raw_body, parse_constant=_no_nan)
                    self.assertIn("resets", parsed)
                    self.assertIn("odom_age", parsed)
                finally:
                    conn.close()
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_reset_openvins_sigkills_hung_original_pid_only(self):
        with _FakeRosEnv():
            import vio_view as vv
            st = vv.State()
            sigs = []

            def fake_kill(pid, sig):
                sigs.append((pid, sig))
                # PID 2001 ignores SIGINT (stays alive on sig==0 until SIGKILL)

            threads = []
            orig_thread = threading.Thread

            def capture_thread(*a, **kw):
                t = orig_thread(*a, **kw)
                threads.append(t)
                return t

            with mock.patch.object(vv.subprocess, "check_output", return_value=b"2001\n"), \
                 mock.patch.object(vv.os, "kill", side_effect=fake_kill), \
                 mock.patch.object(vv.time, "sleep", return_value=None), \
                 mock.patch.object(vv.threading, "Thread", side_effect=capture_thread):
                with st.lock:
                    vv.reset_openvins(st, "hung")
                for t in threads:
                    t.join(timeout=2.0)
            self.assertIn((2001, vv.signal.SIGINT), sigs)
            self.assertIn((2001, vv.signal.SIGKILL), sigs)
            self.assertFalse(st._reset_inflight)


# ===========================================================================
# 5. vio_px4.py adversarial tests
# ===========================================================================
class TestVioPx4Adversarial(unittest.TestCase):
    def _warm_bridge(self, br, t0=100.0):
        br.on_fc("ATTITUDE", 1, 1, {"yaw": 0.0}, t0)
        br.on_fc("LOCAL_POSITION_NED", 1, 1, {"x": 0.0, "y": 0.0, "z": -1.0, "vx": 0.0, "vy": 0.0, "vz": 0.0}, t0)
        br.on_features("slam", 20, t0)
        cov = [0.0] * 36
        for i in range(6):
            cov[i * 7] = 1e-4
        for k in range(30):
            tk = t0 + k * 0.067
            br.on_features("slam", 20, tk)
            br.on_pose(tk, (0.01 * k, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cov, tk + 0.05)
        br.odo = []
        return t0 + 30 * 0.067, cov

    def test_nan_inf_zero_quat_never_sent_to_ekf2(self):
        import vio_px4 as vp
        br = vp.Px4Bridge(speed_max=2.5, q_recover=65, q_hold=0.5)
        t, cov = self._warm_bridge(br)

        # Feed NaN pose, Inf pose, zero quaternion, NaN quaternion, NaN covariance
        bad_cases = [
            ((float("nan"), 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cov),
            ((float("inf"), 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cov),
            ((0.3, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0), cov),
            ((0.3, 0.0, 1.0), (float("nan"), 0.0, 0.0, 1.0), cov),
        ]
        for idx, (pos, quat, c) in enumerate(bad_cases):
            br.odo = []
            br.on_pose(t + (idx + 1) * 0.067, pos, quat, c, t + (idx + 1) * 0.067 + 0.05)
            for o in br.odo:
                all_vals = o["pos"] + list(o["q"]) + o["vel_body"] + o["pos_var"] + o["ori_var"] + o["vel_var"]
                self.assertTrue(
                    all(math.isfinite(v) for v in all_vals),
                    "Non-finite VehicleOdometry leaked to EKF2: %r" % (o,),
                )
                self.assertLess(o["quality"], 50, "Corrupt pose got fusable quality %d!" % o["quality"])

        # NaN orientation variance in cov must be sanitized to finite >= 1e-6
        cov_nan = list(cov)
        cov_nan[21] = float("nan")
        br.odo = []
        br.on_pose(t + 1.0, (0.31, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cov_nan, t + 1.05)
        for o in br.odo:
            self.assertTrue(all(math.isfinite(v) and v >= 1e-6 for v in o["ori_var"]),
                            "NaN ori_var leaked: %r" % (o["ori_var"],))

        # Degenerate rotation matrix in quat_wxyz must not crash with math domain error / ZeroDivisionError
        for bad_R in (
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[-2.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -2.0]],
        ):
            q = vp.quat_wxyz(bad_R)
            self.assertTrue(all(math.isfinite(v) for v in q))
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in q)), 1.0, places=5)

    def test_cloud_count_truncated_and_pl_cdr_le(self):
        import vio_px4 as vp
        # Truncated CDR must return 0 cleanly instead of struct.error
        for bad in (b"", b"\x00\x01\x00\x00", b"\x00\x01" + b"\x00" * 14):
            self.assertEqual(vp.cloud_count(bad), 0)
        # Valid CDR_LE (encap byte 1 == 1) and PL_CDR_LE (encap byte 1 == 3)
        self.assertEqual(vp.cloud_count(_pack_cdr_pointcloud2(1, 27, encap_byte1=1)), 27)
        self.assertEqual(vp.cloud_count(_pack_cdr_pointcloud2(1, 27, encap_byte1=3)), 27)

    def test_realign_storm_and_backward_clock_hysteresis(self):
        import vio_px4 as vp
        # 1) Sustained divergence with realign_after > 0 must NOT cause a 5 Hz session-realign storm!
        br = vp.Px4Bridge(speed_max=2.5, realign_after=1.0, q_recover=65, q_hold=0.5)
        t, cov = self._warm_bridge(br)
        sess0 = br.sessions
        # Run 3 seconds of 10 m/s diverging poses at 15 Hz (45 frames)
        for k in range(1, 46):
            tk = t + k * 0.067
            br.on_features("slam", 20, tk)
            br.on_pose(tk, (0.3 + k * 0.67, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cov, tk + 0.05)
        realigns = br.sessions - sess0
        self.assertLessEqual(realigns, 4, "Session-realign storm: %d resets in 3 s!" % realigns)

        # 2) Backward clock jump in align(): stale features from future time must NOT count as fresh!
        br2 = vp.Px4Bridge(feat_min=3, defer_align=True)
        br2.on_fc("ATTITUDE", 1, 1, {"yaw": 0.0}, 1000.0)
        br2.on_features("slam", 25, 1000.0)  # recorded before backward clock jump
        # Clock jumped backward by 100 s -> now = 900.0; features at t=1000.0 are NOT fresh!
        aligned = br2.align([0.0, 0.0, 0.0], [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 900.0, 900.0)
        self.assertFalse(aligned, "Stale future features treated as fresh after backward clock jump!")

        # 3) Backward stamp jump inside quality() hysteresis must recover after q_hold s, not freeze!
        br3 = vp.Px4Bridge(q_recover=65, q_hold=0.5)
        br3.sessions = 1
        br3._hyst_sess = 1
        br3.t_session = 0.0
        br3.on_features("slam", 2, 10.0)
        q1, _ = br3.quality([0.0, 0.0, 0.0], cov, 10.0, 10.0)
        self.assertLess(q1, 50)
        br3.on_features("slam", 20, 10.2)
        br3.quality([0.0, 0.0, 0.0], cov, 10.2, 10.2)  # starts _t_q_ok = 10.2
        # Stamp jumps backward to 5.0
        br3.on_features("slam", 20, 5.0)
        br3.quality([0.0, 0.0, 0.0], cov, 5.0, 5.0)
        br3.on_features("slam", 20, 5.6)
        q_rec, _ = br3.quality([0.0, 0.0, 0.0], cov, 5.6, 5.6)
        self.assertGreaterEqual(q_rec, 65, "Hysteresis froze after backward stamp jump (q=%d)!" % q_rec)

    def test_vio_px4_main_callbacks_clock_jump_nan_and_uint64_guards(self):
        """Full mocked vio_px4.main(): tests on_att, on_lpos (NaN y/vx + negative init_state stamp +
        backward wall-clock jump), flush uint64 guard, on_truth backward jump, and strict RFC write_state."""
        import vio_px4 as vp

        td = tempfile.mkdtemp(prefix="vp_main_")
        state_p = os.path.join(td, ".vio_px4.json")
        log_d = os.path.join(td, "logs")
        wall = [1797334600.0]
        mono = [100.0]

        class FakeParser(object):
            def __init__(self, _cls):
                pass

            def unpack(self, raw):
                return raw

        fake_cdr = types.ModuleType("px4_cdr")
        fake_cdr.AttitudeParser = FakeParser
        fake_cdr.LocalPositionParser = FakeParser
        fake_cdr.ManualControlParser = FakeParser

        try:
            with _FakeRosEnv(clock_fn=lambda: wall[0]) as ros, \
                 mock.patch.dict(sys.modules, {"px4_cdr": fake_cdr}), \
                 mock.patch.object(vp.time, "time", side_effect=lambda: wall[0]), \
                 mock.patch.object(vp.time, "monotonic", side_effect=lambda: mono[0]), \
                 mock.patch.object(sys, "argv", [
                     "vio_px4.py", "--init-topic", "/ov_msckf/init_state",
                     "--state-file", state_p, "--log", log_d,
                 ]):
                vp.main()
                node = ros.nodes[0]
                subs = {s.topic: s.cb for s in node.subs}
                on_att = subs["/fmu/out/vehicle_attitude"]
                on_lpos = subs["/fmu/out/vehicle_local_position"]
                on_pose = subs["/ov_msckf/poseimu"]
                write_state = [t.cb for t in node.timers if abs(t.period - 0.2) < 1e-6][0]

                # 1) NaN / zero quaternion attitude must be rejected without poisoning st["att"]
                on_att((1000, 1000, float("nan"), 0.0, 0.0, 0.0))
                on_att((1000, 1000, 0.0, 0.0, 0.0, 0.0))
                mono[0] += 0.1
                on_att((1000, 1000, 1.0, 0.0, 0.0, 0.0))

                # 2) on_lpos with finite x but NaN y/vx must NOT publish init_state with NaN
                on_lpos((1000, -5000, True, True, True, True,
                         1.0, float("nan"), -1.0, 0, float("nan"), 0.0, 0.0, 0, 0, True, float("nan")))
                self.assertEqual(len(node.pubs["/ov_msckf/init_state"].msgs), 0)

                # 3) Valid lpos with negative timestamp (-5000 us) must clamp header stamp >= 0 (no uint32 crash)
                on_lpos((1000, -5000, True, True, True, True,
                         1.0, 2.0, -1.0, 0, 0.1, 0.0, 0.0, 0, 0, True, 1.0))
                self.assertEqual(len(node.pubs["/ov_msckf/init_state"].msgs), 1)
                init_msg = node.pubs["/ov_msckf/init_state"].msgs[0]
                self.assertEqual(init_msg.header.stamp.sec, 0)
                self.assertEqual(init_msg.header.stamp.nanosec, 0)

                # 4) Backward wall-clock jump after a pose must NOT freeze /ov_msckf/init_state!
                Pose = sys.modules["geometry_msgs.msg"].PoseWithCovarianceStamped
                pm = Pose()
                pm.header.stamp.sec = 10
                pm.pose.pose.orientation.w = 1.0
                on_pose(pm)
                wall[0] -= 442595.0
                mono[0] += 0.5  # > 0.3 s pose silence on monotonic clock
                on_lpos((2000, 2000, True, True, True, True,
                         1.0, 2.0, -1.0, 0, 0.1, 0.0, 0.0, 0, 0, True, 1.0))
                self.assertEqual(len(node.pubs["/ov_msckf/init_state"].msgs), 2,
                                 "/ov_msckf/init_state froze after backward wall-clock jump!")

                # 5) write_state() must write strict RFC JSON atomically (no NaN/Inf)
                write_state()
                self.assertTrue(os.path.isfile(state_p))
                with open(state_p, encoding="utf-8") as fp:
                    raw_s = fp.read()

                def _no_nan(tok):
                    raise AssertionError("Non-RFC JSON token %r in .vio_px4.json" % (tok,))

                parsed = json.loads(raw_s, parse_constant=_no_nan)
                self.assertIn("rate_hz", parsed)
                self.assertGreaterEqual(parsed["fc"]["rng"]["age"], 0.0)
        finally:
            shutil.rmtree(td, ignore_errors=True)


# ===========================================================================
# 6. vio_bench.sh adversarial shell tests
# ===========================================================================
class TestVioBenchShellAdversarial(unittest.TestCase):
    def _extract_container_script(self):
        with open(VIO_BENCH_SH, encoding="utf-8") as fp:
            src = fp.read()
        m = re.search(r"drone-ros:vio[^\n]*-c '\n(.*)\n'\s*$", src, re.DOTALL)
        self.assertIsNotNone(m, "Could not extract inline container script from vio_bench.sh")
        return m.group(1)

    def test_no_unbracketed_pkill_f_and_safe_startup_lock(self):
        with open(VIO_BENCH_SH, encoding="utf-8") as fp:
            src = fp.read()
        # No unbracketed `pkill -f` on non-comment lines (docs/gotchas.md)
        for lineno, line in enumerate(src.splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r"\bpkill\b[^\n]*-f", code):
                self.assertRegex(
                    code, r"\[[^\]]\]",
                    "Unbracketed pkill -f at vio_bench.sh:%d: %s" % (lineno, line.strip()),
                )

        # Verify corrupt startup.lock (0 or -1) NEVER invokes `kill 0` or `kill -1`!
        td = tempfile.mkdtemp(prefix="vb_lock_")
        try:
            bin_d = os.path.join(td, "bin")
            os.makedirs(bin_d)
            os.makedirs(os.path.join(td, "home", ".cache", "ps4cam"))
            os.makedirs(os.path.join(td, "ws", "openvins_bench"))
            os.makedirs(os.path.join(td, "ws", "data"))
            shutil.copy(VIO_BENCH_SH, os.path.join(td, "ws", "vio_bench.sh"))
            with open(os.path.join(td, "ws", "openvins_bench", "imucam_kalibr_20261120.yaml"), "w") as fp:
                fp.write("%YAML:1.0\n")
            with open(os.path.join(td, "home", ".cache", "ps4cam", "startup.lock"), "w") as fp:
                fp.write("-1\n")
            kill_log = os.path.join(td, "kill.log")
            # Stub docker so script exits cleanly right at `exec docker run`
            with open(os.path.join(bin_d, "docker"), "w") as fp:
                fp.write("#!/bin/bash\nexit 0\n")
            os.chmod(os.path.join(bin_d, "docker"), 0o755)
            # Wrap bash builtin kill via BASH_ENV? Easier: verify script checks numeric >0 before kill AND test with fake kill!
            # Test directly by running the lock-handling snippet or intercepting via function in BASH_ENV
            env_sh = os.path.join(td, "env.sh")
            with open(env_sh, "w") as fp:
                fp.write('kill() { echo "KILL:$*" >> "%s"; }\n' % kill_log)
            env = dict(os.environ, HOME=os.path.join(td, "home"), PATH=bin_d + ":" + os.environ["PATH"], BASH_ENV=env_sh)
            p = subprocess.run(["bash", os.path.join(td, "ws", "vio_bench.sh")], env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(p.returncode, 0, "vio_bench.sh failed: %s %s" % (p.stdout, p.stderr))
            if os.path.exists(kill_log):
                with open(kill_log, encoding="utf-8") as fp:
                    logged = fp.read()
            else:
                logged = ""
            self.assertNotIn("KILL:-1", logged, "vio_bench.sh ran `kill -1` from corrupt startup.lock!")
            self.assertNotIn("KILL:0", logged, "vio_bench.sh ran `kill 0` from corrupt startup.lock!")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_cli_validation_missing_arg_bad_record_and_path_traversal(self):
        td = tempfile.mkdtemp(prefix="vb_cli_")
        try:
            shutil.copy(VIO_BENCH_SH, os.path.join(td, "vio_bench.sh"))
            # Missing value for --record
            p1 = subprocess.run(["bash", os.path.join(td, "vio_bench.sh"), "--record"], capture_output=True, text=True)
            self.assertNotEqual(p1.returncode, 0)
            self.assertIn("missing", (p1.stdout + p1.stderr).lower())
            # Non-numeric --record
            p2 = subprocess.run(["bash", os.path.join(td, "vio_bench.sh"), "--record", "abc"], capture_output=True, text=True)
            self.assertNotEqual(p2.returncode, 0)
            # Path traversal in --lidar-map
            p3 = subprocess.run(
                ["bash", os.path.join(td, "vio_bench.sh"), "--px4", "--px4-dev", "/dev/null",
                 "--lidar", "--lidar-map", "../../etc/passwd"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p3.returncode, 0)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_clahe_double_contrast_guard_and_cv2_yaml_validity(self):
        inner = self._extract_container_script()
        # Extract the OVCFG sed + atomic mv block and run it on variants of estimator_config.yaml
        m = re.search(r'(OVCFG=.*?mv "\$OVCFG\.tmp" "\$OVCFG")', inner, re.DOTALL)
        self.assertIsNotNone(m, "Could not locate atomic OVCFG block in vio_bench.sh")
        ov_block = m.group(1)

        orig_cfg = os.path.join(REPO, "real", "openvins_bench", "estimator_config.yaml")
        td = tempfile.mkdtemp(prefix="vb_ovcfg_")
        try:
            for variant_name, replace_from, replace_to, rs_args, expect_method in [
                ("double_quoted_clahe", 'histogram_method: "CLAHE"', 'histogram_method: "CLAHE"', "--exposure 0 --alternate", "NONE"),
                ("single_quoted_clahe", 'histogram_method: "CLAHE"', "histogram_method: 'CLAHE'", "--exposure 0 --alternate", "NONE"),
                ("bare_clahe", 'histogram_method: "CLAHE"', "histogram_method: CLAHE", "--exposure 0 --alternate", "NONE"),
                ("histogram_method", 'histogram_method: "CLAHE"', 'histogram_method: "HISTOGRAM"', "--exposure 0 --alternate", "NONE"),
                ("opt_out_no_tone_map", 'histogram_method: "CLAHE"', 'histogram_method: "CLAHE"', "--exposure 0 --no-tone-map", "CLAHE"),
            ]:
                cfg_dir = os.path.join(td, variant_name)
                os.makedirs(cfg_dir)
                with open(orig_cfg, encoding="utf-8") as fp:
                    txt = fp.read().replace(replace_from, replace_to, 1)
                with open(os.path.join(cfg_dir, "estimator_config.yaml"), "w", encoding="utf-8") as fp:
                    fp.write(txt)
                test_block = ov_block.replace("/config", cfg_dir)
                env = dict(os.environ, RS_ARGS=rs_args, PX4="1", TOFC="0")
                p = subprocess.run(["bash", "-eu", "-c", test_block], env=env, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, "OVCFG block failed (%s): %s" % (variant_name, p.stderr))
                out_yaml = os.path.join(cfg_dir, "estimator_config_run.yaml")
                # Verify OpenCV FileStorage parses it cleanly with 0 map/seq bugs (docs/gotchas.md line 96)
                fs = cv2.FileStorage(out_yaml, cv2.FILE_STORAGE_READ)
                try:
                    self.assertTrue(fs.isOpened(), "cv2.FileStorage failed to open %s" % variant_name)
                    hm = fs.getNode("histogram_method")
                    self.assertNotIn(hm.type(), (5, 6), "OpenCV YAML map/seq corruption on histogram_method")
                    got = hm.string()
                    self.assertEqual(got, expect_method, "Variant %s got histogram_method=%r" % (variant_name, got))
                    zn = fs.getNode("zupt_only_at_beginning")
                    self.assertNotIn(zn.type(), (5, 6), "OpenCV YAML map/seq corruption on zupt_only_at_beginning")
                    self.assertEqual(zn.string(), "true")
                finally:
                    fs.release()
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_sigterm_stops_openvins_loop_without_restarting_and_record_exits_0(self):
        inner = self._extract_container_script()
        # Verify the trap + OpenVINS loop behavior under real SIGTERM!
        # 1) Check the trap definition doesn't leave a bare `trap "kill 0" EXIT` without TERM/INT handling
        self.assertNotIn('trap "kill 0" EXIT', inner, "Bare `trap \"kill 0\" EXIT` kills self on exit 0 and races SIGTERM!")
        self.assertIn("TERM", inner, "Container script must trap SIGTERM for clean docker stop!")

        # 2) Execute the container script's actual trap + background child + OpenVINS loop in an isolated session
        td = tempfile.mkdtemp(prefix="vb_sig_")
        try:
            ov_starts = os.path.join(td, "ov_starts.log")
            child_sig = os.path.join(td, "child_sig.log")
            # Extract trap block and loop block from vio_bench.sh to test real bash signal semantics
            m_trap = re.search(r"(# --- cleanup.*?\ntrap [^\n]+TERM[^\n]*)", inner, re.DOTALL)
            self.assertIsNotNone(m_trap, "Expected structured cleanup trap block in vio_bench.sh")
            trap_code = m_trap.group(1)

            # Case A: normal exit 0 (like --record finishing) MUST exit with status 0 and SIGTERM child!
            rec_script = (
                "set -e\n"
                "bash -c 'trap \"echo GOT_TERM > " + child_sig + "; exit 0\" TERM; sleep 30' &\n"
                "sleep 0.1\n"
                + trap_code + "\n"
                "exit 0\n"
            )
            p_rec = subprocess.run(["bash", "-c", rec_script], start_new_session=True, timeout=5)
            self.assertEqual(p_rec.returncode, 0, "Normal exit 0 turned into rc=%d!" % p_rec.returncode)
            time.sleep(0.15)
            self.assertTrue(os.path.exists(child_sig), "Background child did not receive SIGTERM on exit 0!")

            # Case B: SIGTERM during wait/run loop MUST exit immediately (<= 1.5 s) with ONLY 1 OpenVINS start!
            os.remove(child_sig)
            loop_script = (
                "set -e\n"
                "bash -c 'trap \"echo GOT_TERM > " + child_sig + "; exit 0\" TERM; sleep 30' &\n"
                "RS_PID=$!\n"
                + trap_code + "\n"
                "while true; do\n"
                "  echo START >> " + ov_starts + "\n"
                "  sleep 30 &\n"
                "  OV_PID=$!\n"
                "  wait \"$OV_PID\" || true\n"
                "  kill -0 \"$RS_PID\" 2>/dev/null || exit 1\n"
                "  sleep 1\n"
                "done\n"
            )
            proc = subprocess.Popen(["bash", "-c", loop_script], start_new_session=True)
            deadline = time.monotonic() + 2.0
            while not os.path.exists(ov_starts) and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.15)
            t0 = time.monotonic()
            proc.terminate()
            rc = proc.wait(timeout=3.0)
            dt = time.monotonic() - t0
            self.assertLess(dt, 1.5, "SIGTERM took %.2f s to exit!" % dt)
            self.assertNotEqual(rc, 0)
            with open(ov_starts, encoding="utf-8") as fp:
                starts = fp.read().strip().splitlines()
            self.assertEqual(len(starts), 1, "OpenVINS restarted during SIGTERM shutdown: %r" % (starts,))
            time.sleep(0.15)
            self.assertTrue(os.path.exists(child_sig), "Background child did not receive SIGTERM on shutdown!")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_xrce_agent_watchdog_fast_retry_and_sigkill_escalation(self):
        inner = self._extract_container_script()
        # Verify the MicroXRCEAgent watchdog checks process liveness (`kill -0 "$apid"`) and escalates to SIGKILL
        self.assertIn('kill -0 "$apid"', inner, "MicroXRCEAgent watchdog waits 15 s on instant crash!")
        self.assertIn('kill -KILL "$apid"', inner, "MicroXRCEAgent watchdog lacks SIGKILL escalation on hung agent!")
        # Verify OpenVINS loop has rapid-crash backoff (OV_RAPID / OV_SLEEP)
        self.assertIn("OV_RAPID", inner)
        self.assertIn("OV_SLEEP", inner)

    def test_tonemapper_ring_feathered_glare_and_optin_gradient_ae(self):
        """[Wave-4 Phase B P1] Ring-feathered glare inpainting eliminates hard binary mask FAST corners,
        and opt-in --gradient-ae boosts dark-wall HDR exposure while respecting highlight guard."""
        import cv2
        import rs_ir_pub as rip

        rng = np.random.default_rng(123)
        h, w = 240, 424
        base = cv2.GaussianBlur(rng.normal(52.0, 5.0, (h, w)).astype(np.float32), (3, 3), 0.7)
        fixture = np.zeros((h, w), dtype=np.float32)
        cv2.rectangle(fixture, (185, 118), (238, 162), 235.0, -1)
        fixture = cv2.GaussianBlur(fixture, (5, 5), 1.2)
        ir_glare = np.clip(base + fixture, 0, 255).astype(np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        glare_zone = (xx >= 165) & (xx <= 258) & (yy >= 98) & (yy <= 182)

        tm = rip.ToneMapper(clahe_clip=1.2, glare_thr=230.0)
        lut = tm.lut(52.0, 12000.0, 64.0, have_md=True)
        dst = np.empty_like(ir_glare)
        out = tm.process(ir_glare, lut, dst=dst)
        self.assertIs(out, dst)
        fast = cv2.FastFeatureDetector_create(threshold=10, nonmaxSuppression=True)
        n_glare_kp = sum(1 for k in fast.detect(out, None) if glare_zone[int(k.pt[1]), int(k.pt[0])])
        self.assertLessEqual(n_glare_kp, 25,
                             "Ring-feathered glare still spawned %d FAST(10) corners (old hard-paste bug was 61)!" % n_glare_kp)

        # roi_gradient_score: ignores saturated >=250 edges, returns NaN on empty
        self.assertTrue(math.isnan(rip.roi_gradient_score(np.empty((0, 0), dtype=np.uint8), (0, 0, 0, 0))))
        blank_sat = np.full((120, 160), 255, dtype=np.uint8)
        self.assertEqual(rip.roi_gradient_score(blank_sat, (0, 0, 160, 120)), 0.0)
        tex_img = np.clip(rng.normal(90.0, 25.0, (240, 424)), 0, 220).astype(np.uint8)
        self.assertGreater(rip.roi_gradient_score(tex_img, (40, 60, 380, 200)), 15.0)

        # Opt-in gradient_ae in AutoExposure: boosts dark low-gradient scene, still clamps on sat_roi > sat_lim
        a_grad = types.SimpleNamespace(
            ae_target=80.0, ae_exp_min=50.0, ae_exp_knee=12000.0, ae_exp_max=16000.0,
            ae_gain_base=16.0, ae_gain_max=248.0, ae_sat_max=0.08, alt_ae_gap=1.5,
            alternate=False, gradient_ae=True,
        )
        ae = rip.AutoExposure(a_grad, lambda: None, threading.Lock())
        try:
            e0, g0 = ae.cmd
            # At p50=80 (median AE would do nothing), low grad_score=10 boosts exposure upward!
            ae.update(80.0, 0.01, e0, g0, grad_score=10.0)
            self.assertGreater(ae.cmd[0] * ae.cmd[1], e0 * g0,
                               "Opt-in gradient_ae failed to boost exposure on low-gradient HDR scene!")
            # High saturation still pulls exposure down
            e1, g1 = ae.cmd
            ae.update(80.0, 0.30, e1, g1, grad_score=10.0)
            self.assertLess(ae.cmd[0] * ae.cmd[1], e1 * g1,
                            "Highlight guard failed under gradient_ae=True!")
        finally:
            ae.stop()


if __name__ == "__main__":
    unittest.main()
