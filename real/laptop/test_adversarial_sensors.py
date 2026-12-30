#!/usr/bin/env python3
"""Adversarial audit, seeded fuzzers, fault-injection tests, and minimal bug reproducers
for the Jetson sensor & perception stack:
  - real/jetson/belly_vel.py
  - real/jetson/belly_flow.py
  - real/jetson/obstacle_px4.py (+ depth_obstacle.py:parse_image/Obstacles)
  - real/jetson/px4_cdr.py

Run:
  python3 -m unittest -v real/laptop/test_adversarial_sensors.py

Organization:
  Part 1 (Test*Invariants / Test*Fuzz):
    Contract checks and seeded randomized fuzzers verifying healthy invariants.
    These PASS on the current codebase.
  Part 2 (TestConfirmedBugReproducers*):
    Minimal, deterministic reproducers for EVERY confirmed production bug found
    during the adversarial audit. Each test asserts the required safe contract:
    it FAILS on the current unpatched code (proving the bug) and will PASS once
    the production bug is fixed.
"""
import ast
import collections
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

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
if JETSON_DIR not in sys.path:
    sys.path.insert(0, JETSON_DIR)

import belly_flow as bf  # noqa: E402
import belly_vel as bv_mod  # noqa: E402
import depth_obstacle as do_mod  # noqa: E402
import obstacle_px4 as op  # noqa: E402
import pad as pad_mod  # noqa: E402
import px4_cdr  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: calibration, synthetic equidistant camera, CDR1 mock serializers,
#          and lightweight fake rclpy harness for obstacle_px4.main()
# ---------------------------------------------------------------------------

def _load_real_belly_calib():
    p = os.path.join(JETSON_DIR, "belly_calib.json")
    with open(p) as fp:
        return p, json.load(fp)


def _quat_from_rpy(roll, pitch, yaw):
    """Hamilton (w, x, y, z) body-FRD -> NED quaternion matching PX4."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _render_equidistant_floor(tex, w, h, cam_x, cam_y, cam_yaw, px_per_unit=260.0):
    """Render a planar textured floor at unit height (z=1) through a 150-deg equidistant lens.

    Floor coords per unit height in camera frame: (rx, ry).
    World floor point: [wx, wy] = R(cam_yaw) @ [rx, ry] + [cam_x, cam_y].
    """
    f = (w / 2.0) / math.radians(75.0)
    cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    r = np.hypot(dx, dy)
    th = np.minimum(r / f, math.radians(72.0))
    t = np.tan(th)
    scale = np.where(r > 1e-6, t / np.where(r > 1e-6, r, 1.0), 0.0)
    rx = dx * scale
    ry = dy * scale
    c, s = math.cos(cam_yaw), math.sin(cam_yaw)
    wx = c * rx - s * ry + cam_x
    wy = s * rx + c * ry + cam_y
    th_img, tw_img = tex.shape[:2]
    map_x = (wx * px_per_unit + tw_img * 0.5).astype(np.float32)
    map_y = (wy * px_per_unit + th_img * 0.5).astype(np.float32)
    return cv2.remap(tex, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _cdr1_align(buf, n, pad_byte=0):
    """Align CDR1 payload (relative to byte 4 after encapsulation header)."""
    rem = (len(buf) - 4) % n
    if rem:
        buf.extend(bytes([pad_byte]) * (n - rem))


def _build_cdr1_image(h, w, enc, data_bytes, frame_id="camera_depth", sec=100, nsec=0,
                      step=None, is_bigendian=0, endian="<"):
    hdr = b"\x00\x01\x00\x00" if endian == "<" else b"\x00\x00\x00\x00"
    buf = bytearray(hdr)
    buf.extend(struct.pack(endian + "iI", sec, nsec))
    fid = frame_id.encode("utf-8") + b"\x00"
    buf.extend(struct.pack(endian + "I", len(fid)))
    buf.extend(fid)
    _cdr1_align(buf, 4)
    buf.extend(struct.pack(endian + "II", h, w))
    enc_b = enc.encode("utf-8") + b"\x00" if isinstance(enc, str) else enc
    buf.extend(struct.pack(endian + "I", len(enc_b)))
    buf.extend(enc_b)
    buf.append(is_bigendian & 0xFF)
    _cdr1_align(buf, 4)
    if step is None:
        bpp = 4 if enc == "32FC1" else (2 if enc == "16UC1" else 1)
        step = w * bpp
    buf.extend(struct.pack(endian + "I", step))
    buf.extend(struct.pack(endian + "I", len(data_bytes)))
    buf.extend(data_bytes)
    return bytes(buf)


def _build_cdr1_pointcloud2(h, w, frame_id="lidar", enc_hdr=b"\x00\x01\x00\x00", endian="<"):
    buf = bytearray(enc_hdr)
    buf.extend(struct.pack(endian + "iI", 123, 456))
    fid = frame_id.encode("utf-8") + b"\x00"
    buf.extend(struct.pack(endian + "I", len(fid)))
    buf.extend(fid)
    _cdr1_align(buf, 4)
    buf.extend(struct.pack(endian + "II", h, w))
    return bytes(buf)


# ---- Mock PX4 message classes matching exact PX4 v1.17 & v1.18 CDR1 layouts ----

class _CdrMsgBase(object):
    """Base for exact CDR1-serializable mock px4_msgs structs."""
    _FIELDS = ()  # list of (name, type_code, default)

    def __init__(self):
        for name, _tc, default in self._FIELDS:
            if isinstance(default, list):
                setattr(self, name, list(default))
            else:
                setattr(self, name, default)

    def to_cdr(self, endian="<", hdr=None, pad_rng=None):
        if hdr is None:
            hdr = b"\x00\x01\x00\x00" if endian == "<" else b"\x00\x00\x00\x00"
        buf = bytearray(hdr)
        for name, tc, _default in self._FIELDS:
            val = getattr(self, name)
            pad_b = int(pad_rng.integers(0, 256)) if pad_rng is not None else 0
            if tc == "Q":
                _cdr1_align(buf, 8, pad_b)
                buf.extend(struct.pack(endian + "Q", int(val)))
            elif tc == "d":
                _cdr1_align(buf, 8, pad_b)
                buf.extend(struct.pack(endian + "d", float(val)))
            elif tc == "f":
                _cdr1_align(buf, 4, pad_b)
                buf.extend(struct.pack(endian + "f", float(val)))
            elif tc == "I":
                _cdr1_align(buf, 4, pad_b)
                buf.extend(struct.pack(endian + "I", int(val)))
            elif tc == "i":
                _cdr1_align(buf, 4, pad_b)
                buf.extend(struct.pack(endian + "i", int(val)))
            elif tc == "H":
                _cdr1_align(buf, 2, pad_b)
                buf.extend(struct.pack(endian + "H", int(val)))
            elif tc == "B":
                buf.append(int(val) & 0xFF)
            elif tc == "b":
                buf.extend(struct.pack("b", int(val)))
            elif tc == "?":
                buf.append(1 if val else 0)
            elif tc.endswith("f"):
                cnt = int(tc[:-1])
                _cdr1_align(buf, 4, pad_b)
                buf.extend(struct.pack(endian + tc, *[float(x) for x in val[:cnt]]))
            else:
                raise ValueError("Unsupported type code: %s" % tc)
        return bytes(buf)


class _MockVehicleAngularVelocity(_CdrMsgBase):
    _FIELDS = (
        ("timestamp", "Q", 0),
        ("timestamp_sample", "Q", 0),
        ("xyz", "3f", [0.0, 0.0, 0.0]),
        ("xyz_derivative", "3f", [0.0, 0.0, 0.0]),
    )


class _MockVehicleAcceleration(_CdrMsgBase):
    _FIELDS = (
        ("timestamp", "Q", 0),
        ("timestamp_sample", "Q", 0),
        ("xyz", "3f", [0.0, 0.0, 0.0]),
    )


class _MockSensorCombined(_CdrMsgBase):
    _FIELDS = (
        ("timestamp", "Q", 0),
        ("gyro_rad", "3f", [0.0, 0.0, 0.0]),
        ("gyro_integral_dt", "I", 0),
        ("accelerometer_timestamp_relative", "i", 0),
        ("accelerometer_m_s2", "3f", [0.0, 0.0, 0.0]),
        ("accelerometer_integral_dt", "I", 0),
        ("accelerometer_clipping", "B", 0),
        ("gyro_clipping", "B", 0),
        ("accel_calibration_count", "B", 0),
        ("gyro_calibration_count", "B", 0),
    )


class _MockVehicleAttitude(_CdrMsgBase):
    _FIELDS = (
        ("timestamp", "Q", 0),
        ("timestamp_sample", "Q", 0),
        ("q", "4f", [1.0, 0.0, 0.0, 0.0]),
        ("delta_q_reset", "4f", [0.0, 0.0, 0.0, 0.0]),
        ("quat_reset_counter", "B", 0),
    )


class _MockVehicleOdometry(_CdrMsgBase):
    _FIELDS = (
        ("timestamp", "Q", 0),
        ("timestamp_sample", "Q", 0),
        ("pose_frame", "B", 1),
        ("position", "3f", [0.0, 0.0, 0.0]),
        ("q", "4f", [1.0, 0.0, 0.0, 0.0]),
        ("velocity_frame", "B", 3),
        ("velocity", "3f", [0.0, 0.0, 0.0]),
        ("angular_velocity", "3f", [0.0, 0.0, 0.0]),
        ("position_variance", "3f", [0.0, 0.0, 0.0]),
        ("orientation_variance", "3f", [0.0, 0.0, 0.0]),
        ("velocity_variance", "3f", [0.0, 0.0, 0.0]),
        ("reset_counter", "B", 0),
        ("quality", "b", 0),
    )


class _MockVehicleLocalPosition(_CdrMsgBase):
    """Exact PX4 v1.17/v1.18 VehicleLocalPosition (MESSAGE_VERSION=1) CDR1 layout."""
    _FIELDS = (
        ("timestamp", "Q", 0),
        ("timestamp_sample", "Q", 0),
        ("xy_valid", "?", False),
        ("z_valid", "?", False),
        ("v_xy_valid", "?", False),
        ("v_z_valid", "?", False),
        ("x", "f", 0.0),
        ("y", "f", 0.0),
        ("z", "f", 0.0),
        ("delta_xy", "2f", [0.0, 0.0]),
        ("xy_reset_counter", "B", 0),
        ("delta_z", "f", 0.0),
        ("z_reset_counter", "B", 0),
        ("vx", "f", 0.0),
        ("vy", "f", 0.0),
        ("vz", "f", 0.0),
        ("z_deriv", "f", 0.0),
        ("delta_vxy", "2f", [0.0, 0.0]),
        ("vxy_reset_counter", "B", 0),
        ("delta_vz", "f", 0.0),
        ("vz_reset_counter", "B", 0),
        ("ax", "f", 0.0),
        ("ay", "f", 0.0),
        ("az", "f", 0.0),
        ("heading", "f", 0.0),
        ("heading_var", "f", 0.0),
        ("unaided_heading", "f", 0.0),
        ("delta_heading", "f", 0.0),
        ("heading_reset_counter", "B", 0),
        ("heading_good_for_control", "?", False),
        ("tilt_var", "f", 0.0),
        ("xy_global", "?", False),
        ("z_global", "?", False),
        ("ref_timestamp", "Q", 0),
        ("ref_lat", "d", 0.0),
        ("ref_lon", "d", 0.0),
        ("ref_alt", "f", 0.0),
        ("dist_bottom_valid", "?", False),
        ("dist_bottom", "f", 0.0),
        ("dist_bottom_var", "f", 0.0),
        ("delta_dist_bottom", "f", 0.0),
        ("dist_bottom_reset_counter", "B", 0),
        ("dist_bottom_sensor_bitfield", "B", 0),
        ("eph", "f", 0.0),
        ("epv", "f", 0.0),
        ("evh", "f", 0.0),
        ("evv", "f", 0.0),
        ("dead_reckoning", "?", False),
        ("vxy_max", "f", 0.0),
        ("vz_max", "f", 0.0),
        ("hagl_min", "f", 0.0),
        ("hagl_max_z", "f", 0.0),
        ("hagl_max_xy", "f", 0.0),
    )


class _MockManualControlV117(_CdrMsgBase):
    """PX4 v1.17 ManualControlSetpoint (no sticks_moving field)."""
    _FIELDS = (
        ("timestamp", "Q", 0),
        ("timestamp_sample", "Q", 0),
        ("valid", "?", False),
        ("data_source", "B", 0),
        ("roll", "f", 0.0),
        ("pitch", "f", 0.0),
        ("yaw", "f", 0.0),
        ("throttle", "f", 0.0),
        ("flaps", "f", 0.0),
        ("aux1", "f", 0.0),
        ("aux2", "f", 0.0),
        ("aux3", "f", 0.0),
        ("aux4", "f", 0.0),
        ("aux5", "f", 0.0),
        ("aux6", "f", 0.0),
        ("buttons", "H", 0),
    )


class _MockManualControlV118(_CdrMsgBase):
    """PX4 v1.18 ManualControlSetpoint (adds sticks_moving bool before buttons)."""
    _FIELDS = (
        ("timestamp", "Q", 0),
        ("timestamp_sample", "Q", 0),
        ("valid", "?", False),
        ("data_source", "B", 0),
        ("roll", "f", 0.0),
        ("pitch", "f", 0.0),
        ("yaw", "f", 0.0),
        ("throttle", "f", 0.0),
        ("flaps", "f", 0.0),
        ("aux1", "f", 0.0),
        ("aux2", "f", 0.0),
        ("aux3", "f", 0.0),
        ("aux4", "f", 0.0),
        ("aux5", "f", 0.0),
        ("aux6", "f", 0.0),
        ("sticks_moving", "?", False),
        ("buttons", "H", 0),
    )


@contextlib.contextmanager
def _fake_rclpy_serialization(pad_seed=None):
    """Temporarily inject a lightweight rclpy.serialization module using _CdrMsgBase.to_cdr()."""
    rng = np.random.default_rng(pad_seed) if pad_seed is not None else None
    ser_mod = types.ModuleType("rclpy.serialization")

    def serialize_message(m):
        return m.to_cdr(pad_rng=rng)

    ser_mod.serialize_message = serialize_message
    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.serialization = ser_mod
    saved = {}
    for k in ("rclpy", "rclpy.serialization"):
        saved[k] = sys.modules.get(k)
    sys.modules["rclpy"] = rclpy_mod
    sys.modules["rclpy.serialization"] = ser_mod
    try:
        yield ser_mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _FakeSubHandle(object):
    """Fake rclpy subscription handle supporting `with sub.handle:` and `take_message`."""

    def __init__(self, queue_items):
        self._items = collections.deque(queue_items)
        self.destroyed = False

    def __enter__(self):
        if self.destroyed:
            raise RuntimeError("InvalidHandle: subscription already destroyed")
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def take_message(self, msg_type, raw):
        if self.destroyed:
            raise RuntimeError("InvalidHandle: subscription already destroyed")
        if not self._items:
            return None
        return self._items.popleft()


@contextlib.contextmanager
def _fake_polled_subs_env():
    """Inject fake rclpy + rclpy.qos to exercise px4_cdr.PolledSubs directly."""
    rclpy_mod = types.ModuleType("rclpy")
    qos_mod = types.ModuleType("rclpy.qos")

    class HistoryPolicy:
        KEEP_LAST = 1
        KEEP_ALL = 2

    class ReliabilityPolicy:
        BEST_EFFORT = 1
        RELIABLE = 2

    class DurabilityPolicy:
        VOLATILE = 1
        TRANSIENT_LOCAL = 2

    class QoSProfile(object):
        def __init__(self, depth=10, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE):
            self.depth = depth
            self.history = history
            self.reliability = reliability
            self.durability = durability

    qos_mod.HistoryPolicy = HistoryPolicy
    qos_mod.ReliabilityPolicy = ReliabilityPolicy
    qos_mod.DurabilityPolicy = DurabilityPolicy
    qos_mod.QoSProfile = QoSProfile

    created_nodes = []

    class FakeRxNode(object):
        def __init__(self, name):
            self._name = name
            self.subs = []
            self.destroyed = False

        def get_name(self):
            return self._name

        def create_subscription(self, msg_type, topic, cb, qos, raw=False):
            sub = types.SimpleNamespace(
                msg_type=msg_type, topic=topic, qos=qos, raw=raw,
                handle=_FakeSubHandle([]),
            )
            self.subs.append(sub)
            return sub

        def destroy_subscription(self, sub):
            sub.handle.destroyed = True

        def destroy_node(self):
            self.destroyed = True
            for s in self.subs:
                s.handle.destroyed = True

    def create_node(name, **_kw):
        n = FakeRxNode(name)
        created_nodes.append(n)
        return n

    rclpy_mod.create_node = create_node
    rclpy_mod.qos = qos_mod
    saved = {k: sys.modules.get(k) for k in ("rclpy", "rclpy.qos")}
    sys.modules["rclpy"] = rclpy_mod
    sys.modules["rclpy.qos"] = qos_mod
    try:
        yield types.SimpleNamespace(
            QoSProfile=QoSProfile,
            HistoryPolicy=HistoryPolicy,
            ReliabilityPolicy=ReliabilityPolicy,
            DurabilityPolicy=DurabilityPolicy,
            FakeRxNode=FakeRxNode,
            created_nodes=created_nodes,
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _run_obstacle_px4_harness(cli_args, driver_fn):
    """Run real obstacle_px4.main() against a fake rclpy harness and drive callbacks in spin()."""
    clock_ns = [int(1797334600.0 * 1e9)]
    subs = {}
    timers = []
    published = []

    class FakeClock(object):
        def __init__(self, clock_type=None):
            self.clock_type = clock_type

        def now(self):
            return types.SimpleNamespace(nanoseconds=clock_ns[0])

    class FakePublisher(object):
        def publish(self, msg):
            published.append(msg)

    class FakeNode(object):
        def get_name(self):
            return "obstacle_px4"

        def get_clock(self):
            return FakeClock()

        def create_publisher(self, msg_type, topic, qos):
            return FakePublisher()

        def create_subscription(self, msg_type, topic, cb, qos, raw=False):
            subs[topic] = cb
            return types.SimpleNamespace(topic=topic, cb=cb)

        def create_timer(self, period, cb, clock=None):
            timers.append((period, cb))
            return types.SimpleNamespace(period=period, cb=cb)

        def destroy_node(self):
            pass

    class ObstacleDistance(object):
        MAV_FRAME_BODY_FRD = 12
        MAV_DISTANCE_SENSOR_LASER = 0

        def __init__(self):
            self.timestamp = 0
            self.frame = 0
            self.sensor_type = 0
            self.distances = []
            self.increment = 0.0
            self.min_distance = 0
            self.max_distance = 0
            self.angle_offset = 0.0

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.init = lambda *a, **kw: None
    rclpy_mod.create_node = lambda *a, **kw: FakeNode()
    rclpy_mod.spin = lambda node: driver_fn(
        types.SimpleNamespace(clock_ns=clock_ns, subs=subs, timers=timers, published=published)
    )

    param_mod = types.ModuleType("rclpy.parameter")
    param_mod.Parameter = lambda name, value=None: (name, value)

    qos_mod = types.ModuleType("rclpy.qos")
    qos_mod.DurabilityPolicy = types.SimpleNamespace(TRANSIENT_LOCAL=1, VOLATILE=2)
    qos_mod.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
    qos_mod.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1, RELIABLE=2)
    qos_mod.QoSProfile = lambda **kw: types.SimpleNamespace(**kw)
    qos_mod.qos_profile_sensor_data = types.SimpleNamespace(depth=5, reliability=1, durability=2)

    clock_mod = types.ModuleType("rclpy.clock")
    clock_mod.Clock = FakeClock
    clock_mod.ClockType = types.SimpleNamespace(STEADY_TIME=1, ROS_TIME=2)

    ser_mod = types.ModuleType("rclpy.serialization")
    ser_mod.serialize_message = lambda m: m.to_cdr()

    sensor_mod = types.ModuleType("sensor_msgs")
    sensor_msg_mod = types.ModuleType("sensor_msgs.msg")
    sensor_msg_mod.Image = type("Image", (), {})
    sensor_msg_mod.LaserScan = type("LaserScan", (), {})

    px4_mod = types.ModuleType("px4_msgs")
    px4_msg_mod = types.ModuleType("px4_msgs.msg")
    px4_msg_mod.ObstacleDistance = ObstacleDistance
    px4_msg_mod.VehicleAttitude = _MockVehicleAttitude
    px4_msg_mod.VehicleLocalPosition = _MockVehicleLocalPosition

    fake_mods = {
        "rclpy": rclpy_mod,
        "rclpy.parameter": param_mod,
        "rclpy.qos": qos_mod,
        "rclpy.clock": clock_mod,
        "rclpy.serialization": ser_mod,
        "sensor_msgs": sensor_mod,
        "sensor_msgs.msg": sensor_msg_mod,
        "px4_msgs": px4_mod,
        "px4_msgs.msg": px4_msg_mod,
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    old_argv = sys.argv
    try:
        sys.modules.update(fake_mods)
        sys.argv = ["obstacle_px4.py", "--poll-hz", "0"] + list(cli_args)
        op.main()
    finally:
        sys.argv = old_argv
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ===========================================================================
# PART 1: PASSING CONTRACT INVARIANTS & SEEDED FUZZERS
# ===========================================================================

class TestPython36CompatibilityAudit(unittest.TestCase):
    TARGET_FILES = [
        os.path.join(JETSON_DIR, "belly_vel.py"),
        os.path.join(JETSON_DIR, "belly_flow.py"),
        os.path.join(JETSON_DIR, "obstacle_px4.py"),
        os.path.join(JETSON_DIR, "px4_cdr.py"),
        os.path.join(JETSON_DIR, "depth_obstacle.py"),
        os.path.join(JETSON_DIR, "pad.py"),
    ]

    def test_python36_syntax_and_stdlib_compat(self):
        pat_37plus = [
            (r"\btime\.(monotonic_ns|time_ns|perf_counter_ns)\b", "time.*_ns (3.7+)"),
            (r"\bmath\.(isqrt|prod|dist|comb|perm|ulp)\b", "math 3.8+"),
            (r"\.removeprefix\b|\.removesuffix\b", "str.remove* (3.9+)"),
            (r"\bfrom\s+__future__\s+import\s+annotations\b", "future annotations (3.7+)"),
            (r"\bdataclasses\b", "dataclasses (3.7+)"),
            (r"f[\"'][^\"']*\{[^}]*=[^=][^}]*\}", "f-string '=' specifier (3.8+)"),
        ]
        for path in self.TARGET_FILES:
            with open(path, encoding="utf-8") as fp:
                src = fp.read()
            tree = ast.parse(src, filename=path)
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.NamedExpr, "walrus operator in %s" % path)
                if isinstance(node, ast.arguments):
                    self.assertEqual(len(getattr(node, "posonlyargs", [])), 0, "posonlyargs in %s" % path)
            for rx, desc in pat_37plus:
                self.assertIsNone(re.search(rx, src), "%s in %s" % (desc, path))


class TestBellyVelInvariantsAndFuzz(unittest.TestCase):
    def test_gyro_derotation_and_lever_wz_exact_cancellation(self):
        """With real belly_calib.json, exact forward model + gyro + lever_wz recovers body FRD velocity."""
        cal_path, cal = _load_real_belly_calib()
        k = float(cal["k"])
        Ag = np.array(cal["Ag"], float)
        Q = np.array(cal["Q"], float)
        lever = np.array(cal["lever_wz"], float)

        bv = bv_mod.BellyVel(cal_path, enabled=True, fps=30)
        rng = np.random.default_rng(101)
        t = 1000.0
        for trial in range(40):
            vf_true = float(rng.uniform(-1.2, 1.2))
            vr_true = float(rng.uniform(-1.2, 1.2))
            gx = float(rng.uniform(-0.8, 0.8))
            gy = float(rng.uniform(-0.8, 0.8))
            gz = float(rng.uniform(-1.5, 1.5))
            h = float(rng.uniform(0.3, 2.5))
            yaw = float(rng.uniform(-math.pi, math.pi))
            roll = float(rng.uniform(-0.2, 0.2))
            pitch = float(rng.uniform(-0.2, 0.2))
            q = _quat_from_rpy(roll, pitch, yaw)
            R = bv_mod.r_from_q(*q)
            v_ned = R.dot(np.array([vf_true, vr_true, 0.0]))

            bv.frames.clear()
            bv.gyro.clear()
            bv.ekf.clear()
            bv.disagree_t = -1e9
            dt = 2.0 / 30.0
            for j in range(15):
                tj = t + j * 0.02
                bv.on_att(tj, q)
                bv.on_gyro(tj, gx, gy, gz)
                bv.on_lpos(tj, float(v_ned[0]), float(v_ned[1]), float(v_ned[2]), h, True)
            # Invert belly_vel model: v_cam = v_body + wz * lever; trans = k * Q @ v_cam * dt / h; d = trans + Ag @ (w[:2]*dt)
            vcam_true = np.array([vf_true, vr_true]) + gz * lever
            trans_true = k * Q.dot(vcam_true) * dt / h
            d_true = trans_true + Ag.dot(np.array([gx, gy]) * dt)
            for j in range(4):
                tf = t + 0.06 + j * dt
                bv.on_frame({"t": tf + bv.lat_s, "dt": dt, "dx": float(d_true[0]), "dy": float(d_true[1]), "nin": 90})
            res = bv.velocity(t + 0.28)
            self.assertIsNotNone(res, "trial=%d failed: why=%s" % (trial, bv.why))
            vel3, var3 = res
            self.assertAlmostEqual(vel3[0], vf_true, delta=1e-4)
            self.assertAlmostEqual(vel3[1], vr_true, delta=1e-4)
            self.assertGreater(var3[0], 0.0)
            self.assertAlmostEqual(var3[2], 100.0)
            t += 1.0

    def test_height_tilt_flag_and_ground_gate_contracts(self):
        cal_path, _ = _load_real_belly_calib()
        td = tempfile.mkdtemp(prefix="bv_contract_")
        flag_p = os.path.join(td, ".belly_vel")
        try:
            bv = bv_mod.BellyVel(cal_path, flag_path=flag_p, enabled=True, gate=0.4, ground_gate=1.0)
            t0 = 500.0

            def feed_steady(h, h_valid=True, roll_deg=0.0, ekf_vf=0.0, cam_vf=0.0, t_base=500.0, nin=80):
                bv.frames.clear()
                bv.gyro.clear()
                bv.ekf.clear()
                q = _quat_from_rpy(math.radians(roll_deg), 0.0, 0.0)
                dt = 2.0 / 30.0
                for j in range(15):
                    tj = t_base + j * 0.02
                    bv.on_att(tj, q)
                    bv.on_gyro(tj, 0.0, 0.0, 0.0)
                    bv.on_lpos(tj, ekf_vf, 0.0, 0.0, h, h_valid)
                d = bv.k * bv.Q.dot(np.array([cam_vf, 0.0])) * dt / max(h, 0.05)
                for j in range(4):
                    tf = t_base + 0.06 + j * dt
                    bv.on_frame({"t": tf + bv.lat_s, "dt": dt, "dx": float(d[0]), "dy": float(d[1]), "nin": nin})
                return bv.velocity(t_base + 0.28)

            # Height below 0.12 m -> rejected
            self.assertIsNone(feed_steady(0.10, t_base=t0))
            self.assertIn("height", bv.why)
            # Height above 3.0 m -> rejected
            self.assertIsNone(feed_steady(3.10, t_base=t0 + 2))
            self.assertIn("height", bv.why)
            # Invalid rangefinder -> rejected
            self.assertIsNone(feed_steady(1.0, h_valid=False, t_base=t0 + 4))
            self.assertEqual(bv.why, "no rangefinder")
            # Tilt > 25 deg -> rejected
            self.assertIsNone(feed_steady(1.0, roll_deg=27.0, t_base=t0 + 6))
            self.assertEqual(bv.why, "tilt")
            # Airborne disagreement > min(0.4, 2.5*0.12)=0.30 -> rejected & held 1 s
            self.assertIsNone(feed_steady(1.0, ekf_vf=0.35, cam_vf=0.0, t_base=t0 + 8))
            self.assertEqual(bv.why, "disagrees with EKF")
            # Within 1 s holdoff, diff=0.25 > 0.7*0.30=0.21 still rejected
            self.assertIsNone(feed_steady(1.0, ekf_vf=0.25, cam_vf=0.0, t_base=t0 + 8.4))
            self.assertEqual(bv.why, "disagrees with EKF")
            # After > 1 s, diff=0.25 < 0.30 recovers
            self.assertIsNotNone(feed_steady(1.0, ekf_vf=0.25, cam_vf=0.0, t_base=t0 + 10.0))
            self.assertEqual(bv.why, "ok")
            # Ground gate opens to 1.0 m/s
            bv.ground = True
            bv.disagree_t = -1e9
            res_g = feed_steady(0.25, ekf_vf=0.75, cam_vf=0.0, t_base=t0 + 12.0)
            self.assertIsNotNone(res_g)
            self.assertEqual(bv.why, "ok ground")
            # Off switch via flag file
            with open(flag_p, "w") as fp:
                fp.write("0\n")
            bv.last_flag_check = -1e9
            self.assertIsNone(feed_steady(1.0, t_base=t0 + 14.0))
            self.assertEqual(bv.why, "off (flag file)")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_seeded_randomized_finite_fuzzer(self):
        """500-tick seeded fuzzer over finite randomized inputs: every output must be finite & within gate."""
        cal_path, _ = _load_real_belly_calib()
        bv = bv_mod.BellyVel(cal_path, enabled=True)
        rng = np.random.default_rng(2026)
        t = 100.0
        for _ in range(500):
            t += float(rng.uniform(0.03, 0.12))
            roll = float(rng.uniform(-0.6, 0.6))
            pitch = float(rng.uniform(-0.6, 0.6))
            yaw = float(rng.uniform(-math.pi, math.pi))
            bv.on_att(t, _quat_from_rpy(roll, pitch, yaw))
            bv.on_gyro(t, float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5)))
            h = float(rng.uniform(0.05, 4.0))
            bv.on_lpos(t, float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5)), float(rng.normal(0, 0.2)),
                       h, bool(rng.random() > 0.1))
            bv.ground = bool(rng.random() < 0.2)
            dx = float("nan") if rng.random() < 0.15 else float(rng.normal(0, 0.05))
            dy = float("nan") if rng.random() < 0.15 else float(rng.normal(0, 0.05))
            bv.on_frame({"t": t + bv.lat_s, "dt": float(rng.uniform(0.03, 0.25)),
                         "dx": dx, "dy": dy, "nin": int(rng.integers(0, 140))})
            out = bv.velocity(t)
            if out is not None:
                vel3, var3 = out
                self.assertTrue(all(math.isfinite(x) for x in vel3), "non-finite vel3: %r" % (vel3,))
                self.assertTrue(all(math.isfinite(x) and x > 0 for x in var3), "bad var3: %r" % (var3,))


class TestBellyFlowInvariantsAndFuzz(unittest.TestCase):
    def test_rays_xy_matches_tracker_and_handles_origin_and_cutoff(self):
        tr = bf.Tracker(640, 360)
        pts = np.array([[319.5, 179.5], [320.0, 180.0], [100.0, 50.0], [639.0, 359.0], [0.0, 0.0]], dtype=np.float32)
        r1, ok1 = bf.rays_xy(pts, 640, 360)
        r2, ok2 = tr._rays_f32(pts)
        np.testing.assert_allclose(r1, r2, atol=1e-5)
        np.testing.assert_array_equal(ok1, ok2)
        # Optical center maps to exact (0, 0) without division-by-zero
        np.testing.assert_allclose(r1[0], [0.0, 0.0], atol=1e-7)
        self.assertTrue(ok1[0])
        # Corner at ~82 deg > 70 deg cutoff is flagged not ok
        self.assertFalse(ok1[3])

    def test_equidistant_synthetic_translation_and_yaw_recovery(self):
        """Render a textured floor through the exact 150-deg equidistant lens and verify SE(2) recovery."""
        rng = np.random.default_rng(77)
        tex = cv2.GaussianBlur(rng.integers(30, 225, size=(1200, 1200), dtype=np.uint8), (5, 5), 1.3)
        tr = bf.Tracker(640, 360)
        x, y, yaw = 0.0, 0.0, 0.0
        # 18 frames (~1.2 s -> exercises keyframe renewal at 0.5 s!)
        errs_xy, errs_yaw, nins = [], [], []
        for i in range(18):
            step_fwd = 0.015 if i > 0 else 0.0
            step_lat = -0.010 if i > 0 else 0.0
            step_yaw = 0.020 if i > 0 else 0.0
            c, s = math.cos(yaw), math.sin(yaw)
            x += c * step_fwd - s * step_lat
            y += s * step_fwd + c * step_lat
            yaw += step_yaw
            fr = _render_equidistant_floor(tex, 640, 360, x, y, yaw)
            dx, dy, dyaw, nin = tr.step(fr, i * 0.067)
            if i == 0:
                self.assertTrue(math.isnan(dx) and nin == 0)
            else:
                self.assertTrue(math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dyaw))
                self.assertGreaterEqual(nin, 25)
                nins.append(nin)
                errs_xy.append(math.hypot(dx - step_fwd, dy - step_lat))
                errs_yaw.append(abs(dyaw - step_yaw))
        self.assertGreaterEqual(float(np.median(nins)), 60.0)
        self.assertLess(max(errs_xy), 0.005, "SE(2) translation error too high: %r" % errs_xy)
        self.assertLess(max(errs_yaw), 0.005, "SE(2) yaw error too high: %r" % errs_yaw)

    def test_blank_constant_floor_and_sudden_lighting_drop_recovery(self):
        tr = bf.Tracker(640, 360)
        blank = np.full((360, 640), 230, dtype=np.uint8)
        for i in range(5):
            dx, dy, dyaw, nin = tr.step(blank, i * 0.067)
            self.assertTrue(math.isnan(dx) and math.isnan(dy) and nin == 0)

        # Sudden 0.4x exposure drop mid-track must recover on the very next frame
        rng = np.random.default_rng(9)
        tex = cv2.GaussianBlur(rng.integers(40, 220, size=(1200, 1200), dtype=np.uint8), (5, 5), 1.2)
        tr2 = bf.Tracker(640, 360)
        recovered = False
        for i in range(10):
            fr = _render_equidistant_floor(tex, 640, 360, i * 0.02, 0.0, 0.0)
            if i >= 4:
                fr = np.clip(fr.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
            dx, dy, dyaw, nin = tr2.step(fr, i * 0.067)
            if i == 5 and math.isfinite(dx) and nin >= 40:
                recovered = True
        self.assertTrue(recovered, "Tracker failed to recover after sudden exposure drop")


class TestObstaclePx4InvariantsAndFuzz(unittest.TestCase):
    def test_lidar_bins_levelling_sign_kth_and_empty_scan(self):
        # Empty scan -> all UNKNOWN
        out_empty = op.lidar_bins([], 0.0, 0.01, 0.0, 0.0, 1.0)
        self.assertTrue(np.all(out_empty == op.UNKNOWN))

        # 360 beams (1 deg spacing), wall straight ahead (a=0, bin 0) at 2.0 m + 1 noise spike at 0.5 m
        n = 360
        ranges = np.full(n, 9.0, dtype=np.float64)
        for i in (-2, -1, 0, 1, 2):
            ranges[i % n] = 2.0
        ranges[0] = 0.5  # single spike in bin 0
        # kth=3 must reject the 1-ray spike and report 200 cm
        out = op.lidar_bins(ranges, 0.0, math.radians(1.0), 0.0, 0.0, 1.0, kth=3)
        self.assertEqual(int(out[0]), 200)
        self.assertEqual(int(out[18]), 801)  # 90 deg right clear

        # Nose-down pitch (-20 deg FRD => +20 deg FLU passed to lidar_bins):
        # beam straight ahead at 3.0 m has z = -sin(20 deg)*3.0 = -1.026 m -> hits floor at hagl=0.8 m
        r_floor = np.full(n, 9.0)
        r_floor[0] = 3.0
        out_pitched = op.lidar_bins(r_floor, 0.0, math.radians(1.0), 0.0, math.radians(20.0), 0.8,
                                    mount_z=0.17, floor_margin=0.25, kth=1)
        self.assertNotEqual(int(out_pitched[0]), 300)  # floor echo dropped

    def test_rebin_persist_and_merge_contracts(self):
        # rebin_depth: obstacle wins over clear/unknown; clear requires zero unknown sub-bins
        d2 = np.full(39, op.UNKNOWN, dtype=np.uint16)
        d2[18:21] = 601  # all sub-bins near 0 deg clear (> 600 cm)
        b_clr = op.rebin_depth(d2, -38.0, 2.0, 39, 600)
        self.assertEqual(int(b_clr[0]), op.CLEAR)
        # Put 1 unknown sub-bin inside bin 0 -> must NOT be CLEAR
        d2[19] = op.UNKNOWN
        b_mix = op.rebin_depth(d2, -38.0, 2.0, 39, 600)
        self.assertEqual(int(b_mix[0]), op.UNKNOWN)
        # Put 1 obstacle sub-bin (150 cm) -> obstacle wins
        d2[19] = 150
        b_obs = op.rebin_depth(d2, -38.0, 2.0, 39, 600)
        self.assertEqual(int(b_obs[0]), 150)

        # persist_depth: 1-frame spike rejected; 2-frame yaw-rotated obstacle confirmed
        prev = np.full(72, op.CLEAR, dtype=np.int64)
        curr = np.full(72, op.CLEAR, dtype=np.int64)
        curr[0] = 120
        p1 = op.persist_depth(curr, prev, 0.0)
        self.assertEqual(int(p1[0]), op.UNKNOWN)  # 1-frame spike rejected
        # Drone yaws +10 deg CW -> obstacle moves from bin 0 to bin 70 (-2 mod 72)
        curr2 = np.full(72, op.CLEAR, dtype=np.int64)
        curr2[70] = 130
        p2 = op.persist_depth(curr2, curr, dyaw_deg=10.0)
        self.assertEqual(int(p2[70]), 130)  # max(120, 130) confirmed

        # merge: nearer known wins
        lid = np.full(72, 801, dtype=np.int64)
        lid[5] = 400
        dep = np.full(72, op.UNKNOWN, dtype=np.int64)
        dep[5] = 250
        dep[6] = op.CLEAR
        m = op.merge(lid, dep, max_cm=800)
        self.assertEqual(int(m[5]), 250)
        self.assertEqual(int(m[6]), 801)

    def test_obstacle_filter_yaw_wrap_zero_drift_and_fuzzer(self):
        flt = op.ObstacleFilter(max_cm=800, alpha=0.45, hold_s=10.0, release_cms=250.0)
        obs = np.full(72, op.UNKNOWN, dtype=np.uint16)
        obs[0] = 150
        t = 100.0
        flt.update(obs, 0.0, t)
        # Rotate +720 deg in 0.5 deg increments across +/-pi with UNKNOWN obs (held in memory)
        unk = np.full(72, op.UNKNOWN, dtype=np.uint16)
        yaw = 0.0
        for _ in range(1440):
            yaw = math.atan2(math.sin(yaw + math.radians(0.5)), math.cos(yaw + math.radians(0.5)))
            t += 0.005
            out = flt.update(unk, yaw, t)
        # After exact 720 deg turn, obstacle must be back at bin 0 with zero drift!
        self.assertEqual(int(out[0]), 150)

        # Seeded 400-step randomized fuzzer with uint16 inputs
        rng = np.random.default_rng(314)
        flt2 = op.ObstacleFilter(max_cm=800, alpha=0.45, hold_s=0.6, release_cms=250.0)
        t = 1000.0
        for _ in range(400):
            t += float(rng.uniform(0.01, 0.35))
            yaw = float(rng.uniform(-math.pi, math.pi))
            arr = rng.choice([80, 150, 400, 801, op.UNKNOWN], size=72).astype(np.uint16)
            out = flt2.update(arr, yaw, t)
            self.assertEqual(out.dtype, np.uint16)
            self.assertEqual(out.shape, (72,))
            valid = (out <= 801) | (out == op.UNKNOWN)
            self.assertTrue(np.all(valid), "out-of-range filter values: %r" % out[~valid])


class TestPx4CdrInvariantsAndFuzz(unittest.TestCase):
    def test_all_7_parsers_seeded_roundtrip_with_random_padding_v117_and_v118(self):
        """Verify exact CDR1 round-trip for all 7 parsers across 100 random msgs with non-zero padding."""
        with _fake_rclpy_serialization(pad_seed=42):
            p_vav = px4_cdr.AngularVelocityParser(_MockVehicleAngularVelocity)
            p_vac = px4_cdr.AccelerationParser(_MockVehicleAcceleration)
            p_sc = px4_cdr.SensorCombinedParser(_MockSensorCombined)
            p_att = px4_cdr.AttitudeParser(_MockVehicleAttitude)
            p_odom = px4_cdr.OdometryParser(_MockVehicleOdometry)
            p_lpos = px4_cdr.LocalPositionParser(_MockVehicleLocalPosition)
            p_mc17 = px4_cdr.ManualControlParser(_MockManualControlV117)
            p_mc18 = px4_cdr.ManualControlParser(_MockManualControlV118)

        rng = np.random.default_rng(999)
        for _ in range(50):
            # Odometry
            m = _MockVehicleOdometry()
            m.timestamp = int(rng.integers(1, 10**12))
            m.timestamp_sample = int(rng.integers(1, 10**12))
            m.q = [float(np.float32(x)) for x in rng.normal(0, 1, 4)]
            m.angular_velocity = [float(np.float32(x)) for x in rng.normal(0, 5, 3)]
            got = p_odom.unpack(m.to_cdr(pad_rng=rng))
            self.assertEqual(got[:2], (m.timestamp, m.timestamp_sample))
            np.testing.assert_allclose(got[2:6], m.q, atol=1e-6)
            np.testing.assert_allclose(got[6:9], m.angular_velocity, atol=1e-6)

            # LocalPosition (exact v1.17/v1.18 layout with bools, u8s, float64 ref_lat/lon alignment)
            lp = _MockVehicleLocalPosition()
            lp.timestamp = int(rng.integers(1, 10**12))
            lp.timestamp_sample = int(rng.integers(1, 10**12))
            lp.xy_valid = bool(rng.integers(0, 2))
            lp.z_valid = bool(rng.integers(0, 2))
            lp.v_xy_valid = bool(rng.integers(0, 2))
            lp.v_z_valid = bool(rng.integers(0, 2))
            lp.x, lp.y, lp.z = [float(np.float32(x)) for x in rng.normal(0, 20, 3)]
            lp.vx, lp.vy, lp.vz = [float(np.float32(x)) for x in rng.normal(0, 5, 3)]
            lp.xy_reset_counter = int(rng.integers(0, 256))
            lp.vxy_reset_counter = int(rng.integers(0, 256))
            lp.heading_reset_counter = int(rng.integers(0, 256))
            lp.dist_bottom_valid = bool(rng.integers(0, 2))
            lp.dist_bottom = float(np.float32(rng.uniform(0.0, 10.0)))
            g_lp = p_lpos.unpack(lp.to_cdr(pad_rng=rng))
            self.assertEqual(g_lp[:6], (lp.timestamp, lp.timestamp_sample, lp.xy_valid, lp.z_valid, lp.v_xy_valid, lp.v_z_valid))
            np.testing.assert_allclose(g_lp[6:9], (lp.x, lp.y, lp.z), atol=1e-6)
            self.assertEqual(g_lp[9], lp.xy_reset_counter)
            np.testing.assert_allclose(g_lp[10:13], (lp.vx, lp.vy, lp.vz), atol=1e-6)
            self.assertEqual((g_lp[13], g_lp[14], g_lp[15]), (lp.vxy_reset_counter, lp.heading_reset_counter, lp.dist_bottom_valid))
            self.assertAlmostEqual(g_lp[16], lp.dist_bottom, places=5)

            # ManualControl v1.17 & v1.18
            for cls, parser in ((_MockManualControlV117, p_mc17), (_MockManualControlV118, p_mc18)):
                mc = cls()
                mc.timestamp = int(rng.integers(1, 10**12))
                mc.valid = bool(rng.integers(0, 2))
                mc.data_source = int(rng.integers(0, 8))
                mc.roll, mc.pitch, mc.yaw, mc.throttle = [float(np.float32(x)) for x in rng.uniform(-1, 1, 4)]
                mc.aux1, mc.aux2, mc.aux3, mc.aux4, mc.aux5, mc.aux6 = [float(np.float32(x)) for x in rng.uniform(-1, 1, 6)]
                g_mc = parser.unpack(mc.to_cdr(pad_rng=rng))
                self.assertEqual(g_mc[:3], (mc.timestamp, mc.valid, mc.data_source))
                np.testing.assert_allclose(g_mc[3:7], (mc.roll, mc.pitch, mc.yaw, mc.throttle), atol=1e-6)
                np.testing.assert_allclose(g_mc[7:13], (mc.aux1, mc.aux2, mc.aux3, mc.aux4, mc.aux5, mc.aux6), atol=1e-6)

            # VAV, VAC, SensorCombined, Attitude quick check
            vav = _MockVehicleAngularVelocity()
            vav.timestamp, vav.timestamp_sample = 10, 9
            vav.xyz = [0.25, -0.5, 1.0]
            self.assertEqual(p_vav.unpack(vav.to_cdr(pad_rng=rng)), (10, 9, 0.25, -0.5, 1.0))

            vac = _MockVehicleAcceleration()
            vac.timestamp, vac.timestamp_sample = 20, 19
            vac.xyz = [0.5, -0.25, -9.8]
            np.testing.assert_allclose(p_vac.unpack(vac.to_cdr(pad_rng=rng)), (20, 19, 0.5, -0.25, -9.8), atol=1e-5)

            sc = _MockSensorCombined()
            sc.timestamp = 30
            sc.gyro_rad = [0.1, 0.2, 0.3]
            sc.accelerometer_m_s2 = [1.0, 2.0, -9.8]
            np.testing.assert_allclose(p_sc.unpack(sc.to_cdr(pad_rng=rng)), (30, 0.1, 0.2, 0.3, 1.0, 2.0, -9.8), atol=1e-5)

            att = _MockVehicleAttitude()
            att.timestamp, att.timestamp_sample = 40, 39
            att.q = [1.0, 0.0, 0.0, 0.0]
            self.assertEqual(p_att.unpack(att.to_cdr(pad_rng=rng)), (40, 39, 1.0, 0.0, 0.0, 0.0))

    def test_cloud_count_cdr1_le_and_be_alignment(self):
        for flen in range(16):
            raw_le = _build_cdr1_pointcloud2(7, 13, "a" * flen, b"\x00\x01\x00\x00", "<")
            raw_be = _build_cdr1_pointcloud2(7, 13, "a" * flen, b"\x00\x00\x00\x00", ">")
            self.assertEqual(px4_cdr.cloud_count(raw_le), 91)
            self.assertEqual(px4_cdr.cloud_count(raw_be), 91)

    def test_polled_subs_source_time_ordering_and_now(self):
        with _fake_polled_subs_env() as env:
            parent = env.FakeRxNode("sup")
            ps = px4_cdr.PolledSubs(parent, depth=5)
            events = []
            s1 = ps.subscribe(object, "/t1", lambda m: events.append(("t1", m, ps.now())), env.QoSProfile(depth=5))
            s2 = ps.subscribe(object, "/t2", lambda m: events.append(("t2", m, ps.now())), env.QoSProfile(depth=5))
            s1.handle._items.extend([("a1", {"source_timestamp": 2000000000}), ("a2", {"source_timestamp": 4000000000})])
            s2.handle._items.extend([("b1", {"source_timestamp": 1000000000}), ("b2", {"source_timestamp": 3000000000})])
            n = ps.drain()
            self.assertEqual(n, 4)
            self.assertEqual(ps.n_msgs, 4)
            self.assertEqual([e[1] for e in events], ["b1", "a1", "b2", "a2"])
            self.assertEqual([e[2] for e in events], [1.0, 2.0, 3.0, 4.0])
            self.assertIsNone(ps.now())


# ===========================================================================
# PART 2: CONFIRMED PRODUCTION BUG REPRODUCERS
# Each test asserts the REQUIRED SAFE CONTRACT.
# On unmodified production code, every test below FAILS, reproducing the bug.
# ===========================================================================

class TestConfirmedBugsBellyVel(unittest.TestCase):
    def _mk_bv(self, **kw):
        cal_path, _ = _load_real_belly_calib()
        return bv_mod.BellyVel(cal_path, enabled=True, **kw)

    def test_bug_bv01a_nan_hagl_frame_bypasses_ekf_gate(self):
        """[CRITICAL] belly_vel.py:167-171,206-214,271-284:
        A single historical hagl=NaN frame in the 0.25 s window stores (t, nan, nan, nin, True).
        Once e_now recovers to 1.0 m, diff=NaN makes `diff > gate` False and velocity() returns
        ([NaN, NaN, vz], [NaN, NaN, 100.0]) with why='ok'!"""
        bv = self._mk_bv()
        t0 = 1000.0
        dt = 2.0 / 30.0
        bv.on_att(t0, (1.0, 0.0, 0.0, 0.0))
        for k in range(10):
            bv.on_gyro(t0 + k * 0.05, 0.0, 0.0, 0.0)
        # Frame 0 sees transient hagl=NaN with hagl_valid=True
        bv.on_lpos(t0 + 0.10, 0.0, 0.0, 0.0, float("nan"), True)
        bv.on_frame({"t": t0 + 0.10 + bv.lat_s, "dt": dt, "dx": 0.01, "dy": 0.0, "nin": 80})
        # Subsequent frames see valid hagl=1.0 m
        bv.on_lpos(t0 + 0.17, 0.0, 0.0, 0.0, 1.0, True)
        bv.on_frame({"t": t0 + 0.17 + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 80})
        bv.on_lpos(t0 + 0.24, 0.0, 0.0, 0.0, 1.0, True)
        bv.on_frame({"t": t0 + 0.24 + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 80})
        out = bv.velocity(t0 + 0.26)
        # Contract: MUST NEVER return non-finite velocity or variance!
        if out is not None:
            vel3, var3 = out
            self.assertTrue(all(math.isfinite(x) for x in vel3) and all(math.isfinite(x) for x in var3),
                            "BUG-BV-1a: NaN bypassed EKF gate! out=%r why=%r" % (out, bv.why))

    def test_bug_bv01b_nan_attitude_bypasses_tilt_and_ekf_gate(self):
        """[CRITICAL] belly_vel.py:159-161,254,271-284:
        on_att() with NaN quaternion yields self.tilt=0.0 (max(-1, min(1, nan))==1 -> acos(1)==0)
        and self.R=all-NaN -> on_lpos stores vb=[NaN]*3 -> diff=NaN bypasses EKF gate -> why='ok' with NaN vel!"""
        bv = self._mk_bv()
        t0 = 1000.0
        dt = 2.0 / 30.0
        bv.on_att(t0, (float("nan"), float("nan"), float("nan"), float("nan")))
        for k in range(10):
            tk = t0 + k * 0.05
            bv.on_gyro(tk, 0.0, 0.0, 0.0)
            bv.on_lpos(tk, 0.1, 0.0, 0.0, 1.0, True)
        for j in range(3):
            bv.on_frame({"t": t0 + 0.10 + j * dt + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 80})
        out = bv.velocity(t0 + 0.26)
        self.assertIsNone(out, "BUG-BV-1b: NaN attitude bypassed tilt & EKF gate! out=%r why=%r tilt=%.3f" % (
            out, bv.why, bv.tilt))

    def test_bug_bv02a_inf_dt_raises_overflow_error(self):
        """[HIGH] belly_vel.py:201:
        dt=Infinity (valid Python JSON) passes `dt > 0` and crashes int(round(inf*fps)) with OverflowError."""
        bv = self._mk_bv()
        try:
            bv.on_frame({"t": 1000.0, "dt": float("inf"), "dx": 0.0, "dy": 0.0, "nin": 50})
        except OverflowError as exc:
            self.fail("BUG-BV-2a: on_frame crashed with OverflowError on dt=inf: %s" % exc)

    def test_bug_bv02b_nan_or_inf_timestamp_crashes_velocity_zerodiv(self):
        """[HIGH] belly_vel.py:197,240-243:
        Packet with t=NaN or t=Inf causes sel=[] -> ZeroDivisionError in velocity()."""
        for bad_t in (float("nan"), float("inf")):
            bv = self._mk_bv()
            bv.on_frame({"t": bad_t, "dt": 0.067, "dx": 0.0, "dy": 0.0, "nin": 50})
            try:
                out = bv.velocity(1000.0)
            except ZeroDivisionError as exc:
                self.fail("BUG-BV-2b: velocity() crashed with ZeroDivisionError on t=%r: %s" % (bad_t, exc))
            self.assertIsNone(out)

    def test_bug_bv02c_malformed_packet_dict_crashes_on_frame(self):
        """[HIGH] belly_vel.py:197-199 (+ pos_supervisor.py:4425-4431):
        Malformed JSON packets ({}, [], {'t': 'bad'}, {'t': 1, 'dx': 0, 'dy': 0, 'nin': None})
        raise uncaught KeyError/TypeError/ValueError, killing pos_supervisor's belly_rx thread."""
        bv = self._mk_bv()
        for bad_pkt in ({}, [], None, {"t": "bad", "dx": 0, "dy": 0}, {"t": 1.0, "dx": 0, "dy": 0, "nin": None}):
            try:
                bv.on_frame(bad_pkt)
            except Exception as exc:
                self.fail("BUG-BV-2c: on_frame raised %s on malformed packet %r: %s" % (
                    type(exc).__name__, bad_pkt, exc))

    def test_bug_bv03a_backward_clock_jump_poisons_frame_window(self):
        """[HIGH] belly_vel.py:240-241:
        `sel = [f for f in self.frames if f[0] > newest - self.avg_s]` has no upper bound `f[0] <= newest`.
        After a backward clock jump (sess229 -442,595 s), all pre-jump frames stay in `sel` for up to 6 s."""
        bv = self._mk_bv()
        dt = 2.0 / 30.0
        t_old = 1797334600.0
        bv.on_att(t_old, (1.0, 0.0, 0.0, 0.0))
        # Pre-jump: flying fast at +1.0 m/s for 15 frames
        for k in range(30):
            tk = t_old + k * 0.03
            bv.on_gyro(tk, 0.0, 0.0, 0.0)
            bv.on_lpos(tk, 1.0, 0.0, 0.0, 1.0, True)
        d_fast = bv.k * bv.Q.dot(np.array([1.0, 0.0])) * dt / 1.0
        for j in range(15):
            bv.on_frame({"t": t_old + 0.1 + j * dt + bv.lat_s, "dt": dt,
                         "dx": float(d_fast[0]), "dy": float(d_fast[1]), "nin": 80})

        # Wall clock jumps BACKWARD by 442,595 s while drone is hovering still (0.0 m/s)!
        t_new = t_old - 442595.0
        for k in range(15):
            tk = t_new + k * 0.03
            bv.on_gyro(tk, 0.0, 0.0, 0.0)
            bv.on_lpos(tk, 0.0, 0.0, 0.0, 1.0, True)
        for j in range(4):
            bv.on_frame({"t": t_new + 0.1 + j * dt + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 80})
        out = bv.velocity(t_new + 0.35)
        self.assertIsNotNone(out, "BUG-BV-3a: backward clock jump poisoned velocity (why=%s last=%r)" % (bv.why, bv.last))
        self.assertAlmostEqual(out[0][0], 0.0, delta=0.05,
                               msg="BUG-BV-3a: pre-jump 1.0 m/s frames leaked into post-jump window: vf=%.3f" % out[0][0])

    def test_bug_bv03b_backward_clock_jump_latches_disagree_holdoff(self):
        """[HIGH] belly_vel.py:272-275:
        `held = now - self.disagree_t < 1.0` stays True for 442,596 s after a backward clock jump."""
        bv = self._mk_bv(gate=0.4)
        dt = 2.0 / 30.0
        t_old = 1797334600.0
        bv.on_att(t_old, (1.0, 0.0, 0.0, 0.0))
        bv.disagree_t = t_old  # disagreed right before clock jump

        # Jump clock backward by 442,595 s; wait 10 s after jump (well past 1 s holdoff)
        t_new = t_old - 442595.0 + 10.0
        for k in range(15):
            tk = t_new + k * 0.03
            bv.on_gyro(tk, 0.0, 0.0, 0.0)
            # diff = 0.25 m/s: > 0.7 * 0.30 (0.21) so rejected ONLY if holdoff is stuck, < 0.30 gate so should pass!
            bv.on_lpos(tk, 0.25, 0.0, 0.0, 1.0, True)
        for j in range(4):
            bv.on_frame({"t": t_new + 0.1 + j * dt + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 80})
        out = bv.velocity(t_new + 0.35)
        self.assertIsNotNone(out, "BUG-BV-3b: disagree_t holdoff stuck permanently after backward clock jump! why=%s" % bv.why)

    def test_bug_bv04a_stale_ekf_rangefinder_accepted_as_ok(self):
        """[HIGH] belly_vel.py:184-191,247-255:
        Neither _ekf_at() nor velocity() checks age of self.ekf[-1].
        If vehicle_local_position stops for 30 s, BellyVel still outputs why='ok' using 30 s stale hagl/vel."""
        bv = self._mk_bv()
        dt = 2.0 / 30.0
        t0 = 1000.0
        bv.on_att(t0, (1.0, 0.0, 0.0, 0.0))
        bv.on_lpos(t0, 0.0, 0.0, 0.0, 1.0, True)  # last EKF/rangefinder update at t0!
        # 30 seconds later: gyro and camera frames arrive, but EKF/rangefinder is 30 s STALE!
        t_late = t0 + 30.0
        for k in range(15):
            bv.on_gyro(t_late + k * 0.03, 0.0, 0.0, 0.0)
        for j in range(4):
            bv.on_frame({"t": t_late + 0.1 + j * dt + bv.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 80})
        out = bv.velocity(t_late + 0.35)
        self.assertIsNone(out, "BUG-BV-4a: 30 s stale EKF/rangefinder accepted as why=%r! out=%r" % (bv.why, out))

    def test_bug_bv04b_out_of_bounds_hagl_spike_poisoned_into_window(self):
        """[MEDIUM-HIGH] belly_vel.py:210-214:
        on_frame() does not enforce h_min <= h <= h_max; a single 10 m rangefinder glitch in the 0.25 s window
        scales that frame's velocity by 10x and marks it good=True, corrupting vm after e_now recovers to 1.0 m."""
        bv = self._mk_bv()
        dt = 2.0 / 30.0
        t0 = 1000.0
        bv.on_att(t0, (1.0, 0.0, 0.0, 0.0))
        for k in range(15):
            bv.on_gyro(t0 + k * 0.03, 0.0, 0.0, 0.0)
        # True velocity = 0.05 m/s at h=1.0 m
        d_true = bv.k * bv.Q.dot(np.array([0.05, 0.0])) * dt / 1.0
        # Frame 0 happens during a 10.0 m rangefinder spike (> h_max=3.0 m) -> scales velocity to 0.50 m/s!
        bv.on_lpos(t0 + 0.10, 0.05, 0.0, 0.0, 10.0, True)
        bv.on_frame({"t": t0 + 0.10 + bv.lat_s, "dt": dt, "dx": float(d_true[0]), "dy": float(d_true[1]), "nin": 80})
        # Frames 1..2 at valid h=1.0 m
        for j in (1, 2):
            tf = t0 + 0.10 + j * dt
            bv.on_lpos(tf, 0.05, 0.0, 0.0, 1.0, True)
            bv.on_frame({"t": tf + bv.lat_s, "dt": dt, "dx": float(d_true[0]), "dy": float(d_true[1]), "nin": 80})
        out = bv.velocity(t0 + 0.26)
        self.assertIsNotNone(out)
        # Without the 10 m glitch frame, vf should be ~0.05 m/s; with it, vf is biased to ~0.20 m/s!
        self.assertAlmostEqual(out[0][0], 0.05, delta=0.03,
                               msg="BUG-BV-4b: out-of-bounds h=10 m frame polluted velocity: vf=%.3f" % out[0][0])

    def test_bug_bv05_async_writer_close_drops_lines_and_races_fd(self):
        """[MEDIUM-HIGH] belly_vel.py:65-89:
        _AsyncTextWriter._run() calls self._ev.wait(0.5) between every 256-line batch even when
        self._q is non-empty and self._closed is True. With 1600 queued lines, close() hits
        join(timeout=2.0), closes self._f under the live thread, causing ValueError & losing lines."""
        td = tempfile.mkdtemp(prefix="async_wr_bug_")
        p = os.path.join(td, "test.csv")
        thr_excs = []
        old_hook = getattr(threading, "excepthook", None)
        if old_hook is not None:
            threading.excepthook = lambda args: thr_excs.append(args.exc_value)
        try:
            w = bv_mod._AsyncTextWriter(p, "h\n")
            # Queue 1600 lines in a burst (7 batches of 256 -> 6 * 0.5 s = 3.0 s > join timeout 2.0 s!)
            n_lines = 1600
            for i in range(n_lines):
                w.write("%d\n" % i)
            t0 = time.monotonic()
            w.close()
            elapsed = time.monotonic() - t0
            # Give any still-running background thread time to finish/fail before tearing down hook
            w._thr.join(timeout=1.0)
            with open(p) as fp:
                written = fp.read().splitlines()
            self.assertEqual(len(written), n_lines + 1,
                             "BUG-BV-5: _AsyncTextWriter.close() dropped %d/%d lines (elapsed=%.2fs, thr_excs=%r)!" % (
                                 n_lines + 1 - len(written), n_lines, elapsed, thr_excs))
            self.assertEqual(thr_excs, [], "BUG-BV-5: background thread crashed on closed file: %r" % thr_excs)
            self.assertLess(elapsed, 1.0, "BUG-BV-5: close() stalled %.2fs waiting 0.5s/batch!" % elapsed)
        finally:
            if old_hook is not None:
                threading.excepthook = old_hook
            shutil.rmtree(td, ignore_errors=True)

    def test_bug_bv06_tiny_positive_dt_bypasses_lower_bound_guard(self):
        """[MEDIUM] belly_vel.py:201-202:
        `dt = max(1, int(round(dt * self.fps))) / float(self.fps) if dt > 0 else 0.0`
        snaps any tiny positive dt (e.g. 0.001 s) up to 1/30 = 0.0333 s, making `0.01 < dt` dead code."""
        bv = self._mk_bv(fps=30)
        t0 = 1000.0
        bv.on_att(t0, (1.0, 0.0, 0.0, 0.0))
        for k in range(10):
            bv.on_gyro(t0 + k * 0.01, 0.0, 0.0, 0.0)
            bv.on_lpos(t0 + k * 0.01, 0.0, 0.0, 0.0, 1.0, True)
        # Feed dt = 0.001 s (< 0.01 s lower bound on line 202!)
        bv.on_frame({"t": t0 + 0.05 + bv.lat_s, "dt": 0.001, "dx": 0.01, "dy": 0.0, "nin": 80})
        self.assertFalse(bv.frames[-1][4],
                         "BUG-BV-6: dt=0.001 s (< 0.01 s) was snapped to 1/30 s and accepted as good=True!")


class TestConfirmedBugsBellyFlow(unittest.TestCase):
    def test_bug_bf01_noisy_white_floor_hallucinates_high_confidence_zero_flow(self):
        """[CRITICAL] belly_flow.py:94,107,114-121:
        On a completely featureless shiny/white floor with realistic sensor read noise (sigma=2 grey),
        goodFeaturesToTrack (relative qualityLevel=0.01, no absolute eigenvalue floor) + KLT zero-motion
        prior + RANSAC (0.01 ~= 2.44 px) hallucinates ~0 m/s flow with nin ~ 100+ (100% tracked!),
        passing BellyVel's min_nin=25 & std gates and dragging EKF velocity to zero in flight!"""
        W, H = 640, 360
        yy, xx = np.mgrid[0:H, 0:W]
        vignette = 225.0 - 20.0 * (((xx - W / 2.0) / (W / 2.0)) ** 2 + ((yy - H / 2.0) / (H / 2.0)) ** 2)
        tr = bf.Tracker(W, H)
        tracked_high_nin = 0
        nins = []
        for i in range(20):
            rng = np.random.default_rng(7000 + i)
            fr = np.clip(vignette + rng.normal(0.0, 2.0, size=(H, W)), 0, 255).astype(np.uint8)
            dx, dy, dyaw, nin = tr.step(fr, i * 0.067)
            if i > 0 and math.isfinite(dx) and nin >= 25:
                tracked_high_nin += 1
                nins.append(nin)
        self.assertEqual(tracked_high_nin, 0,
                         "BUG-BF-1: Pure sensor noise on featureless white floor falsely tracked %d/19 frames "
                         "with median nin=%d (>= min_nin=25)!" % (
                             tracked_high_nin, int(np.median(nins)) if nins else 0))

    def test_bug_bf02_open_log_unhandled_oserror_on_readonly_dir(self):
        """[HIGH] belly_flow.py:138-152,190,218,223:
        open_log() does not catch OSError (read-only / full disk); main() crashes at startup
        instead of running UDP flow without CSV logging."""
        td = tempfile.mkdtemp(prefix="bf_ro_")
        try:
            os.chmod(td, stat.S_IRUSR | stat.S_IXUSR)
            if os.geteuid() == 0:
                self.skipTest("running as root bypasses chmod 0500")
            try:
                fo = bf.open_log(td)
                if fo is not None:
                    fo.close()
            except OSError as exc:
                self.fail("BUG-BF-2: open_log() crashed with unhandled OSError on read-only log dir: %s" % exc)
        finally:
            os.chmod(td, stat.S_IRWXU)
            shutil.rmtree(td, ignore_errors=True)

    def test_bug_bf03_inplace_buffer_reuse_aliases_key_img_to_zero_flow(self):
        """[MEDIUM] belly_flow.py:91:
        _new_key() stores `self.key_img = g` without .copy(). Reusing a frame buffer in-place
        silently makes KLT track frame against itself, reporting exact (0, 0) with >200 inliers."""
        rng = np.random.default_rng(33)
        tex = cv2.GaussianBlur(rng.integers(30, 225, size=(1200, 1200), dtype=np.uint8), (5, 5), 1.2)
        tr = bf.Tracker(640, 360)
        buf = np.empty((360, 640), dtype=np.uint8)
        buf[:] = _render_equidistant_floor(tex, 640, 360, 0.0, 0.0, 0.0)
        tr.step(buf, 0.0)
        buf[:] = _render_equidistant_floor(tex, 640, 360, 0.05, 0.0, 0.0)
        dx, dy, dyaw, nin = tr.step(buf, 0.067)
        self.assertGreater(abs(dx), 0.03,
                           "BUG-BF-3: in-place buffer reuse aliased key_img -> dx=%.6f (expected ~0.05), nin=%d" % (
                               dx, nin))

    def test_bug_bf04_nonfinite_or_huge_affine_translation_corrupts_tracker_state(self):
        """[MEDIUM] belly_flow.py:117-121:
        estimateAffinePartial2D translation M[0,2], M[1,2] is never checked for finiteness or step bounds;
        a degenerate affine fit with s=1 and M[0,2]=inf/1e4 is accepted and corrupts self._prev_pose."""
        rng = np.random.default_rng(44)
        tex = cv2.GaussianBlur(rng.integers(30, 225, size=(1200, 1200), dtype=np.uint8), (5, 5), 1.2)
        tr = bf.Tracker(640, 360)
        f0 = _render_equidistant_floor(tex, 640, 360, 0.0, 0.0, 0.0)
        f1 = _render_equidistant_floor(tex, 640, 360, 0.02, 0.0, 0.0)
        tr.step(f0, 0.0)
        orig_est = cv2.estimateAffinePartial2D
        try:
            def _bad_est(b, a, **kw):
                M = np.array([[1.0, 0.0, float("inf")], [0.0, 1.0, 0.0]], dtype=np.float64)
                inl = np.ones((len(b), 1), dtype=np.uint8)
                return M, inl
            cv2.estimateAffinePartial2D = _bad_est
            dx, dy, dyaw, nin = tr.step(f1, 0.067)
        finally:
            cv2.estimateAffinePartial2D = orig_est
        self.assertFalse(math.isinf(dx),
                         "BUG-BF-4: non-finite translation M[0,2]=inf accepted! dx=%r _prev_pose=%r" % (
                             dx, tr._prev_pose))


class TestConfirmedBugsObstaclePx4(unittest.TestCase):
    def test_bug_ob01_backward_clock_jump_deadlocks_obstacle_publish_and_depth(self):
        """[CRITICAL] obstacle_px4.py:396-400,440-446:
        on_depth() and publish() gate on `t - st['t_pub']` / `t - st['t_depth']` using wall-clock now_s()
        instead of monotonic time. A backward clock jump (sess229 -442,595 s) completely stops both
        depth processing and obstacle publishing for 5.1 days, defeating ObstacleFilter's clock-jump fix!"""
        pub_after_jump_lidar = [0]
        pub_after_jump_depth = [0]

        def driver_lidar(h):
            scan = types.SimpleNamespace(ranges=[2.0] * 360, angle_min=0.0, angle_increment=math.radians(1.0))
            h.subs["/scan"](scan)
            n_before = len(h.published)
            self.assertEqual(n_before, 1)
            h.clock_ns[0] -= int(442595.0 * 1e9)
            for _ in range(10):
                h.clock_ns[0] += int(0.1 * 1e9)
                h.subs["/scan"](scan)
            pub_after_jump_lidar[0] = len(h.published) - n_before

        def driver_depth(h):
            def pic(k):  # a live camera never sends the same picture twice (obstacle_px4.same_picture)
                return _build_cdr1_image(60, 80, "16UC1", np.full((60, 80), 1500 + k, dtype=np.uint16).tobytes())
            h.subs["/camera/depth/image_rect_raw"](pic(0))
            n_before = len(h.published)
            self.assertEqual(n_before, 1)
            h.clock_ns[0] -= int(442595.0 * 1e9)
            for k in range(10):
                h.clock_ns[0] += int(0.15 * 1e9)
                h.subs["/camera/depth/image_rect_raw"](pic(1 + k % 2))
            pub_after_jump_depth[0] = len(h.published) - n_before

        _run_obstacle_px4_harness(["--no-depth"], driver_lidar)
        _run_obstacle_px4_harness(["--no-lidar"], driver_depth)
        self.assertGreaterEqual(
            min(pub_after_jump_lidar[0], pub_after_jump_depth[0]), 5,
            "BUG-OB-1: backward clock jump deadlocked obstacle_px4 -> lidar_pubs=%d depth_pubs=%d after jump!" % (
                pub_after_jump_lidar[0], pub_after_jump_depth[0]))

    def test_frozen_depth_picture_is_not_published(self):
        """2026-12-24: the last picture sent again and again is no picture; the first new one counts again."""
        def driver(h):
            def send(mm):
                h.clock_ns[0] += int(0.15 * 1e9)
                h.subs["/camera/depth/image_rect_raw"](
                    _build_cdr1_image(60, 80, "16UC1", np.full((60, 80), mm, dtype=np.uint16).tobytes()))
                return len(h.published)
            n = send(1500)
            self.assertEqual([send(1500) for _ in range(10)], [n] * 10)
            self.assertEqual(send(1502), n + 1)
        _run_obstacle_px4_harness(["--no-lidar"], driver)

    def test_bug_ob02a_nan_attitude_turns_all_lidar_walls_clear(self):
        """[CRITICAL] obstacle_px4.py:76-86:
        When roll or pitch or hagl is NaN, `keep = echo & (NaN > floor_margin)` is all False,
        so lidar_bins() marks EVERY 360-deg wall as 801 cm (CLEAR) instead of UNKNOWN!"""
        ranges = np.full(360, 1.2, dtype=np.float64)  # 1.2 m box wall all around drone!
        out = op.lidar_bins(ranges, 0.0, math.radians(1.0), float("nan"), 0.0, 1.0, kth=3)
        self.assertFalse(np.any(out == 801),
                         "BUG-OB-2a: NaN roll turned 1.2 m walls in all 72 bins into 801 cm CLEAR! out[:4]=%r" % (
                             out[:4].tolist(),))

    def test_bug_ob02b_on_att_accepts_nan_quaternion_and_erases_obstacles(self):
        """[CRITICAL] obstacle_px4.py:365-375:
        on_att() never checks isfinite(w,x,y,z). One NaN VehicleAttitude sets roll=NaN, pitch=+90 deg,
        yaw=NaN, causing subsequent lidar scans to publish all 72 bins as 801 cm CLEAR!"""
        last_dists = [None]

        def driver(h):
            # Healthy level attitude + 1.2 m walls all around
            att_ok = _MockVehicleAttitude()
            att_ok.timestamp = 100
            att_ok.q = [1.0, 0.0, 0.0, 0.0]
            h.subs["/fmu/out/vehicle_attitude"](att_ok.to_cdr())
            scan = types.SimpleNamespace(ranges=[1.2] * 360, angle_min=0.0, angle_increment=math.radians(1.0))
            h.subs["/scan"](scan)
            self.assertEqual(h.published[-1].distances[0], 120)

            # Advance monotonic time past on_att's 0.04 s decimation gate, then inject ONE NaN attitude packet
            time.sleep(0.05)
            att_nan = _MockVehicleAttitude()
            att_nan.timestamp = 200
            att_nan.q = [float("nan")] * 4
            h.subs["/fmu/out/vehicle_attitude"](att_nan.to_cdr())

            # Next lidar scan now runs with poisoned roll=NaN, pitch=+90 deg!
            h.clock_ns[0] += int(0.1 * 1e9)
            h.subs["/scan"](scan)
            last_dists[0] = list(h.published[-1].distances)

        _run_obstacle_px4_harness(["--no-depth", "--obs-hold", "0", "--obs-alpha", "1"], driver)
        self.assertEqual(last_dists[0][0], 120,
                         "BUG-OB-2b: single NaN VehicleAttitude erased 120 cm wall to %d cm!" % last_dists[0][0])

    def test_bug_ob03a_floor_clipped_lidar_bin_reported_clear_instead_of_unknown(self):
        """[HIGH] obstacle_px4.py:76-86:
        When pitched forward 25 deg at 0.8 m height, forward lidar beams hit the floor at 2.3 m
        (echo=True, keep=False). lidar_bins() marks that bin 801 cm (CLEAR to 8 m) instead of UNKNOWN,
        hiding any wall at 2.5 m behind the floor intersection."""
        ranges = np.full(360, 9.0, dtype=np.float64)
        for i in (-2, -1, 0, 1, 2):
            ranges[i % 360] = 2.3  # beams hit floor at 2.3 m under 25 deg nose-down pitch
        out = op.lidar_bins(ranges, 0.0, math.radians(1.0), 0.0, math.radians(25.0), 0.8,
                            mount_z=0.17, floor_margin=0.25, kth=3)
        self.assertEqual(int(out[0]), op.UNKNOWN,
                         "BUG-OB-3a: floor-blocked bin 0 reported %d cm (CLEAR) instead of UNKNOWN (65535)!" % int(out[0]))

    def test_bug_ob03b_on_scan_ignores_floor_margin_arg(self):
        """[MEDIUM] obstacle_px4.py:389-390:
        on_scan() never passes floor_margin=a.floor_margin (default 0.25) to lidar_bins(),
        silently using lidar_bins()'s hardcoded default 0.15 m."""
        got_bin0 = [None]

        def driver(h):
            # At hagl=0.20, mount_z=0.17, level: beam height above floor = 0.37 m.
            # With --floor-margin 0.50, echo at 2.0 m (z_abs=0.37 <= 0.50) MUST be filtered out!
            lpos = _MockVehicleLocalPosition()
            lpos.dist_bottom_valid = True
            lpos.dist_bottom = 0.20
            h.subs["/fmu/out/vehicle_local_position"](lpos.to_cdr())
            scan = types.SimpleNamespace(ranges=[2.0] * 360, angle_min=0.0, angle_increment=math.radians(1.0))
            h.subs["/scan"](scan)
            got_bin0[0] = h.published[-1].distances[0]

        _run_obstacle_px4_harness(["--no-depth", "--floor-margin", "0.50", "--obs-hold", "0", "--obs-alpha", "1"], driver)
        self.assertNotEqual(got_bin0[0], 200,
                            "BUG-OB-3b: --floor-margin 0.50 ignored by on_scan(); 0.37 m echo passed as 200 cm!")

    def test_bug_ob04a_parse_image_crashes_on_truncated_or_padded_step(self):
        """[HIGH] depth_obstacle.py:47-66 (+ obstacle_px4.py:401-408):
        parse_image() ignores row-stride `step` (crashes reshape on padded rows) and does no bounds checks."""
        # Valid Image with 4-byte padded row stride (w=5 uint16 -> 10 B/row padded to step=12 B/row)
        raw_padded = _build_cdr1_image(4, 5, "16UC1", bytes(4 * 12), step=12)
        _st, h, w, enc, data = do_mod.parse_image(raw_padded)
        try:
            _ = data.view(np.uint16).reshape(h, w)
        except ValueError as exc:
            self.fail("BUG-OB-4a: padded row step=12 (for w=5 16UC1) breaks reshape in obstacle_px4: %s" % exc)

    def test_bug_ob04b_on_depth_crashes_on_truncated_cdr(self):
        """[HIGH] obstacle_px4.py:401-408:
        Truncated depth CDR raises uncaught struct.error/ValueError in on_depth(), crashing the node."""
        def driver_trunc(h):
            try:
                h.subs["/camera/depth/image_rect_raw"](b"\x00\x01\x00\x00\x01\x02")
            except Exception as exc:
                self.fail("BUG-OB-4b: truncated depth CDR crashed on_depth() with %s: %s" % (
                    type(exc).__name__, exc))

        _run_obstacle_px4_harness(["--no-lidar"], driver_trunc)

    def test_bug_ob04c_on_depth_crashes_on_resolution_change(self):
        """[MEDIUM-HIGH] obstacle_px4.py:416-425:
        st['ob'] is cached once at the first depth frame; a mid-stream resolution change (e.g. 160x120->320x240)
        raises uncaught ValueError in ob.distances(), crashing obstacle_px4."""
        def driver_resize(h):
            raw1 = _build_cdr1_image(120, 160, "16UC1", np.full((120, 160), 1500, dtype=np.uint16).tobytes())
            raw2 = _build_cdr1_image(240, 320, "16UC1", np.full((240, 320), 1500, dtype=np.uint16).tobytes())
            h.subs["/camera/depth/image_rect_raw"](raw1)
            h.clock_ns[0] += int(0.2 * 1e9)
            try:
                h.subs["/camera/depth/image_rect_raw"](raw2)
            except Exception as exc:
                self.fail("BUG-OB-4c: depth resolution change 160x120->320x240 crashed on_depth() with %s: %s" % (
                    type(exc).__name__, exc))

        _run_obstacle_px4_harness(["--no-lidar"], driver_resize)

    def test_bug_ob05a_small_backward_clock_steps_freeze_obstacle_hold(self):
        """[MEDIUM] obstacle_px4.py:184-191:
        Small backward clock steps (0 < last_t - t_val <= 0.5 s) lower last_t without rebasing self.ts.
        Ten -0.4 s steps leave self.ts 4.0 s in the future, freezing a cleared obstacle far past hold_s."""
        flt = op.ObstacleFilter(max_cm=800, hold_s=0.6, release_cms=500.0)
        hit = np.full(72, 801, dtype=np.uint16)
        hit[0] = 100
        clr = np.full(72, 801, dtype=np.uint16)
        t = 1000.0
        flt.update(hit, 0.0, t)
        # 10 small backward steps of -0.4 s each (each > -0.5 s threshold!) -> total -4.0 s
        for _ in range(10):
            t -= 0.4
            flt.update(clr, 0.0, t)
        # Now run forward 2.5 s at 10 Hz (> 0.6 s hold + 1.4 s release = 2.0 s total needed to clear 100->801!)
        out = None
        for _ in range(25):
            t += 0.1
            out = flt.update(clr, 0.0, t)
        self.assertEqual(int(out[0]), 801,
                         "BUG-OB-5a: repeated -0.4 s clock steps froze obstacle at %d cm after 2.5 s clear!" % int(out[0]))

    def test_bug_ob05b_nan_input_latches_obstacle_filter_to_0cm_forever(self):
        """[MEDIUM] obstacle_px4.py:200-231:
        A single NaN in obs_u16 writes NaN into self.mem, which never recovers on subsequent clear frames
        and casts to uint16(nan) == 0 cm emergency obstacle forever!"""
        flt = op.ObstacleFilter(max_cm=800, hold_s=0.5, release_cms=500.0)
        bad = np.full(72, 801.0, dtype=np.float64)
        bad[3] = float("nan")
        flt.update(bad, 0.0, 100.0)
        clr = np.full(72, 801, dtype=np.uint16)
        out = None
        for k in range(1, 40):
            out = flt.update(clr, 0.0, 100.0 + k * 0.1)
        self.assertEqual(int(out[3]), 801,
                         "BUG-OB-5b: single NaN input permanently latched bin 3 to %d cm forever!" % int(out[3]))

    def test_bug_ob06a_write_state_reports_clear_801cm_as_obstacle_at_0deg(self):
        """[MEDIUM] obstacle_px4.py:251-256:
        `if 0 < val < UNKNOWN:` treats 801 (CLEAR sentinel > max_cm=800) as a real obstacle,
        reporting min_cm=801, min_deg=0 on a completely empty clear scan."""
        td = tempfile.mkdtemp(prefix="obs_ws_")
        try:
            p = os.path.join(td, ".obstacles.json")
            now_m = time.monotonic()
            st = {
                "t0": now_m - 1.0,
                "h_state": collections.deque([now_m]),
                "h_lidar": collections.deque([now_m]),
                "h_depth_in": collections.deque(),
                "h_depth": collections.deque(),
                "h_gaps": collections.deque(),
                "prev_b64": None,
            }
            all_clear = np.full(72, 801, dtype=np.uint16)
            op.write_state(p, st, all_clear, True, False)
            with open(p) as fp:
                d = json.load(fp)
            self.assertIsNone(d["min_cm"],
                              "BUG-OB-6a: all-clear [801]*72 scan reported min_cm=%r, min_deg=%r instead of None!" % (
                                  d["min_cm"], d["min_deg"]))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_bug_ob06b_rebin_depth_crashes_when_d2_shorter_than_n(self):
        """[MEDIUM] obstacle_px4.py:105-114:
        If len(d2) < n, `v = d2[:n]` is shorter than `b` (len n), crashing with IndexError."""
        d2_short = np.full(10, 200, dtype=np.uint16)
        try:
            out = op.rebin_depth(d2_short, -38.0, 2.0, 39, 600)
        except IndexError as exc:
            self.fail("BUG-OB-6b: rebin_depth crashed with IndexError when len(d2) < n: %s" % exc)
        self.assertEqual(len(out), 72)


class TestConfirmedBugsPx4Cdr(unittest.TestCase):
    def test_bug_cdr01a_parsers_silently_accept_big_endian_or_bad_header(self):
        """[HIGH] px4_cdr.py:97-328:
        None of the 7 CDR parsers validate raw[:4] == _HDR_LE in unpack(), silently decoding
        big-endian or corrupt-header buffers as garbage floats/timestamps."""
        with _fake_rclpy_serialization():
            parsers = [
                ("VAV", px4_cdr.AngularVelocityParser(_MockVehicleAngularVelocity), _MockVehicleAngularVelocity),
                ("VAC", px4_cdr.AccelerationParser(_MockVehicleAcceleration), _MockVehicleAcceleration),
                ("SC", px4_cdr.SensorCombinedParser(_MockSensorCombined), _MockSensorCombined),
                ("VATT", px4_cdr.AttitudeParser(_MockVehicleAttitude), _MockVehicleAttitude),
                ("VODOM", px4_cdr.OdometryParser(_MockVehicleOdometry), _MockVehicleOdometry),
                ("VLP", px4_cdr.LocalPositionParser(_MockVehicleLocalPosition), _MockVehicleLocalPosition),
                ("MC", px4_cdr.ManualControlParser(_MockManualControlV118), _MockManualControlV118),
            ]
        for name, parser, cls in parsers:
            raw_be = cls().to_cdr(endian=">", hdr=b"\x00\x00\x00\x00")
            with self.assertRaises((ValueError, RuntimeError),
                                   msg="BUG-CDR-1a: %s.unpack() silently accepted CDR_BE header!" % name):
                parser.unpack(raw_be)

    def test_bug_cdr01b_parsers_silently_accept_truncated_or_mismatched_version_buffers(self):
        """[HIGH] px4_cdr.py:93,97-328:
        All 7 parsers compute self.min_len in __init__ but NEVER enforce len(raw) >= self.min_len in unpack()!
        A shorter/mismatched v1.17 buffer passed to a v1.18 parser (or truncated buffer) silently succeeds."""
        with _fake_rclpy_serialization():
            p_att = px4_cdr.AttitudeParser(_MockVehicleAttitude)
            p_odom = px4_cdr.OdometryParser(_MockVehicleOdometry)
            p_lpos = px4_cdr.LocalPositionParser(_MockVehicleLocalPosition)
            p_mc18 = px4_cdr.ManualControlParser(_MockManualControlV118)

        # Truncated Attitude (36 B < min_len 53 B)
        raw_att_trunc = _MockVehicleAttitude().to_cdr()[:36]
        self.assertLess(len(raw_att_trunc), p_att.min_len)
        with self.assertRaises((ValueError, struct.error),
                               msg="BUG-CDR-1b: AttitudeParser silently accepted 36 B buffer (min_len=%d)!" % p_att.min_len):
            p_att.unpack(raw_att_trunc)

        # Truncated Odometry (82 B < min_len 118 B)
        raw_odom_trunc = _MockVehicleOdometry().to_cdr()[:82]
        self.assertLess(len(raw_odom_trunc), p_odom.min_len)
        with self.assertRaises((ValueError, struct.error),
                               msg="BUG-CDR-1b: OdometryParser silently accepted 82 B buffer (min_len=%d)!" % p_odom.min_len):
            p_odom.unpack(raw_odom_trunc)

        # Truncated LocalPosition (168 B < min_len 220 B)
        raw_lpos_trunc = _MockVehicleLocalPosition().to_cdr()[:168]
        self.assertLess(len(raw_lpos_trunc), p_lpos.min_len)
        with self.assertRaises((ValueError, struct.error),
                               msg="BUG-CDR-1b: LocalPositionParser silently accepted 168 B buffer (min_len=%d)!" % p_lpos.min_len):
            p_lpos.unpack(raw_lpos_trunc)

        # Version mismatch: PX4 v1.17 ManualControlSetpoint (shorter, no sticks_moving) fed to v1.18 parser!
        raw_mc17 = _MockManualControlV117().to_cdr()
        self.assertLess(len(raw_mc17), p_mc18.min_len)
        with self.assertRaises((ValueError, struct.error),
                               msg="BUG-CDR-1b: v1.18 ManualControlParser silently accepted shorter v1.17 buffer (%d < %d)!" % (
                                   len(raw_mc17), p_mc18.min_len)):
            p_mc18.unpack(raw_mc17)

    def test_bug_cdr02_polled_subs_exception_drops_other_topics_and_aborts_drain(self):
        """[HIGH] px4_cdr.py:425-444:
        One callback raising an exception inside drain() aborts the loop, permanently dropping
        already-popped messages from ALL other topics and propagating out to crash rclpy.spin()."""
        with _fake_polled_subs_env() as env:
            ps = px4_cdr.PolledSubs(env.FakeRxNode("sup"), depth=5)
            good_received = []

            def bad_cb(_m):
                raise struct.error("corrupt CDR on topic A")

            s_bad = ps.subscribe(object, "/bad", bad_cb, env.QoSProfile(depth=5))
            s_good = ps.subscribe(object, "/good", lambda m: good_received.append(m), env.QoSProfile(depth=5))
            s_bad.handle._items.append(("corrupt", {"source_timestamp": 1000}))
            s_good.handle._items.append(("critical_lpos", {"source_timestamp": 2000}))
            try:
                ps.drain()
            except struct.error as exc:
                self.fail("BUG-CDR-2: single callback exception escaped drain() and dropped /good (%r): %s" % (
                    good_received, exc))
            self.assertEqual(good_received, ["critical_lpos"],
                             "BUG-CDR-2: already-popped /good message was dropped after /bad raised!")

    def test_bug_cdr03a_destroy_inside_callback_still_delivers_destroyed_sub(self):
        """[MEDIUM-HIGH] px4_cdr.py:415-417,427-440:
        When callback A calls poll.destroy(sub_B) (exact pos_supervisor.sub_first pattern),
        messages from sub_B already popped into `got` still invoke sub_B's callback!"""
        with _fake_polled_subs_env() as env:
            ps = px4_cdr.PolledSubs(env.FakeRxNode("sup"), depth=5)
            b_called = []
            subs_holder = {}

            def cb_a(_m):
                ps.destroy(subs_holder["b"])

            s_a = ps.subscribe(object, "/lpos_v1", cb_a, env.QoSProfile(depth=5))
            s_b = ps.subscribe(object, "/lpos", lambda m: b_called.append(m), env.QoSProfile(depth=5))
            subs_holder["b"] = s_b
            s_a.handle._items.append(("m_a", {"source_timestamp": 1000}))
            s_b.handle._items.append(("m_b", {"source_timestamp": 2000}))
            ps.drain()
            self.assertEqual(b_called, [],
                             "BUG-CDR-3a: destroyed subscription callback still fired on %r!" % b_called)

    def test_bug_cdr03b_keep_all_false_delivers_multiple_messages(self):
        """[MEDIUM-HIGH] px4_cdr.py:405,428:
        keep_all=False ('keeps only the newest message per drain') loops 4*depth and fires cb for every
        queued/arriving message instead of delivering only the newest."""
        with _fake_polled_subs_env() as env:
            ps = px4_cdr.PolledSubs(env.FakeRxNode("sup"), depth=5)
            got = []
            sub = ps.subscribe(object, "/att", lambda m: got.append(m), env.QoSProfile(depth=5), keep_all=False)
            for i in range(4):
                sub.handle._items.append(("att_%d" % i, {"source_timestamp": (i + 1) * 1000}))
            ps.drain()
            self.assertEqual(got, ["att_3"],
                             "BUG-CDR-3b: keep_all=False invoked callback %d times (%r) instead of newest only!" % (
                                 len(got), got))

    def test_bug_cdr03e_qos_depth_gt_4x_starves_drain_cap(self):
        """[MEDIUM] px4_cdr.py:405,428:
        drain() hard-caps takes at 4 * self._depth per sub regardless of qos.depth; if qos.depth=100
        with default self._depth=10 (cap 40) and 60 messages are queued, 20 remain stranded in DDS."""
        with _fake_polled_subs_env() as env:
            ps = px4_cdr.PolledSubs(env.FakeRxNode("sup"), depth=10)
            got = []
            sub = ps.subscribe(object, "/imu", lambda m: got.append(m), env.QoSProfile(depth=100), keep_all=True)
            for i in range(60):
                sub.handle._items.append((i, {"source_timestamp": (i + 1) * 1000}))
            n = ps.drain()
            self.assertEqual(n, 60,
                             "BUG-CDR-3e: drain() stopped at %d/60 queued msgs (4*depth cap leaves 20 stranded)!" % n)

    def test_bug_cdr03c_reentrant_drain_clobbers_now_timestamp(self):
        """[MEDIUM] px4_cdr.py:436-442:
        Re-entrant drain() resets self._t = None in its finally block, wiping poll.now() for outer callbacks."""
        with _fake_polled_subs_env() as env:
            ps = px4_cdr.PolledSubs(env.FakeRxNode("sup"), depth=5)
            seen_now = []

            def cb1(_m):
                ps.drain()  # nested drain (empty)
                seen_now.append(("after_nested", ps.now()))

            s1 = ps.subscribe(object, "/t1", cb1, env.QoSProfile(depth=5))
            s1.handle._items.append(("m1", {"source_timestamp": 5000000000}))
            ps.drain()
            self.assertEqual(seen_now, [("after_nested", 5.0)],
                             "BUG-CDR-3c: re-entrant drain() clobbered outer self._t -> %r" % seen_now)

    def test_bug_cdr03d_close_leaves_subs_for_stale_drain(self):
        """[MEDIUM] px4_cdr.py:446-447:
        close() destroys the rx node without clearing self._subs, so a post-close drain() crashes."""
        with _fake_polled_subs_env() as env:
            ps = px4_cdr.PolledSubs(env.FakeRxNode("sup"), depth=5)
            ps.subscribe(object, "/t1", lambda m: None, env.QoSProfile(depth=5))
            ps.close()
            try:
                n = ps.drain()
            except Exception as exc:
                self.fail("BUG-CDR-3d: drain() after close() crashed instead of returning 0: %s" % exc)
            self.assertEqual(n, 0)

    def test_bug_cdr04_cloud_count_endian_and_truncated_buffer(self):
        """[MEDIUM] px4_cdr.py:66-74:
        (1) cloud_count() checks `b[1] == 1` instead of `b[1] & 1`, decoding CDR2_LE (0x07) frame_id length
            as big-endian (0x06000000 = 100 MB offset -> struct.error);
        (2) empty/truncated buffer raises IndexError instead of ValueError."""
        raw_cdr2_le = _build_cdr1_pointcloud2(3, 5, "lidar", enc_hdr=b"\x00\x07\x00\x00", endian="<")
        try:
            got = px4_cdr.cloud_count(raw_cdr2_le)
        except struct.error as exc:
            self.fail("BUG-CDR-4: cloud_count mis-decoded CDR2_LE (b[1]==7) as big-endian and crashed: %s" % exc)
        self.assertEqual(got, 15,
                         "BUG-CDR-4: cloud_count mis-decoded CDR2_LE (b[1]==7): got %d != 15" % got)
        with self.assertRaises(ValueError, msg="BUG-CDR-4: empty buffer should raise ValueError, not IndexError"):
            px4_cdr.cloud_count(b"")


class TestBellyVelYawTurnContinuity(unittest.TestCase):
    """Track 1.2b regression tests for BellyVel yaw-turn blink continuity & gyro-de-rotated holdover."""

    def _mk_bv(self, **kw):
        cal_path, _ = _load_real_belly_calib()
        return bv_mod.BellyVel(cal_path, enabled=True, **kw)

    def _synth_dxy(self, bv, vf, vr, wz, dt, h=1.2):
        vcam = np.array([vf, vr]) + wz * bv.lever
        return bv.Q.dot(vcam * bv.k * dt / h)

    def test_yaw_soft_nin_bridges_18_to_24_inliers_with_inflated_std_and_hard_timeout(self):
        bv = self._mk_bv()
        dt = 2.0 / 30.0
        wz = 0.35
        h = 1.2
        t0 = 1000.0
        # Establish strong nin=35 lock during active yaw turn (wz=0.35 rad/s)
        for k in range(30):
            tk = t0 + k * 0.02
            bv.on_att(tk, (1.0, 0.0, 0.0, 0.0))
            bv.on_gyro(tk, 0.0, 0.0, wz)
            bv.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
        dxy = self._synth_dxy(bv, 0.0, 0.0, wz, dt, h)
        for j in range(5):
            bv.on_frame({"t": t0 + 0.20 + j * dt + bv.lat_s, "dt": dt,
                         "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 35})
        res_strong = bv.velocity(t0 + 0.50)
        self.assertIsNotNone(res_strong)
        self.assertEqual(bv.why, "ok")
        var_strong = res_strong[1][0]

        # Dip inliers into [18, 24] with good=1.00 while continuing yaw turn -> accepted as "ok yaw" with inflated std
        t_cur = t0 + 0.50
        soft_ok = 0
        soft_var = None
        for step in range(1, 13):  # up to +1.2 s (< yaw_nin_hold_s=1.5 s)
            t_cur = t0 + 0.50 + step * 0.10
            for m in range(5):
                tm = t_cur - 0.10 + (m + 1) * 0.02
                bv.on_att(tm, (1.0, 0.0, 0.0, 0.0))
                bv.on_gyro(tm, 0.0, 0.0, wz)
                bv.on_lpos(tm, 0.0, 0.0, 0.0, h, True)
            for tf in (t_cur - dt, t_cur):
                bv.on_frame({"t": tf + bv.lat_s, "dt": dt, "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 21})
            r = bv.velocity(t_cur)
            self.assertIsNotNone(r, "Expected soft yaw lock at +%.1fs (why=%s)" % (step * 0.1, bv.why))
            if step >= 3:  # once 0.25 s window holds only nin=21 frames
                self.assertEqual(bv.why, "ok yaw")
                soft_ok += 1
                soft_var = r[1][0]
        self.assertEqual(soft_ok, 10)
        self.assertGreater(soft_var, var_strong * 2.0,
                           "Expected 1.6x std (~2.56x var) inflation on soft yaw band")

        # Continue past yaw_nin_hold_s=1.5 s (and yaw_hold_s=0.35 s) without any nin>=25 lock -> MUST hard cut off!
        for step in range(13, 28):  # +1.3 s .. +2.7 s
            t_cur = t0 + 0.50 + step * 0.10
            for m in range(5):
                tm = t_cur - 0.10 + (m + 1) * 0.02
                bv.on_att(tm, (1.0, 0.0, 0.0, 0.0))
                bv.on_gyro(tm, 0.0, 0.0, wz)
                bv.on_lpos(tm, 0.0, 0.0, 0.0, h, True)
            for tf in (t_cur - dt, t_cur):
                bv.on_frame({"t": tf + bv.lat_s, "dt": dt, "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 21})
            r = bv.velocity(t_cur)
            if step >= 22:  # >= +2.2 s (> 0.2 s tail of strong lock + 1.5 s soft + 0.35 s hold)
                self.assertIsNone(r, "Sustained nin=21 must cut off after yaw_nin_hold_s + yaw_hold_s (why=%s)" % bv.why)
                self.assertEqual(bv.why, "tracking weak")

        # Straight flight (wz=0.0): nin=21 MUST be rejected even right after a strong lock
        bv_str = self._mk_bv()
        for k in range(30):
            tk = t0 + k * 0.02
            bv_str.on_att(tk, (1.0, 0.0, 0.0, 0.0))
            bv_str.on_gyro(tk, 0.0, 0.0, 0.0)
            bv_str.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
        for j in range(5):
            bv_str.on_frame({"t": t0 + 0.20 + j * dt + bv_str.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 40})
        self.assertIsNotNone(bv_str.velocity(t0 + 0.50))
        for j in range(4):
            bv_str.on_frame({"t": t0 + 0.55 + j * dt + bv_str.lat_s, "dt": dt, "dx": 0.0, "dy": 0.0, "nin": 21})
        for k in range(15):
            tk = t0 + 0.52 + k * 0.02
            bv_str.on_gyro(tk, 0.0, 0.0, 0.0)
            bv_str.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
        self.assertIsNone(bv_str.velocity(t0 + 0.80))
        self.assertEqual(bv_str.why, "tracking weak")

    def test_yaw_gyro_derotated_holdover_rotates_body_vel_and_hard_cuts_off(self):
        bv = self._mk_bv(gate=0.6)
        dt = 2.0 / 30.0
        wz = 0.60  # rad/s clockwise
        h = 1.2
        t0 = 1000.0
        v_ned = np.array([0.30, 0.0, 0.0])  # moving pure North at 0.30 m/s

        def push_state(t_end, t_start):
            t_s = t_start
            while t_s <= t_end + 1e-9:
                yaw = wz * (t_s - t0)
                q = (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
                bv.on_att(t_s, q)
                bv.on_gyro(t_s, 0.0, 0.0, wz)
                bv.on_lpos(t_s, float(v_ned[0]), float(v_ned[1]), 0.0, h, True)
                t_s += 0.01

        push_state(t0 + 0.50, t0)
        for j in range(6):
            tf = t0 + 0.10 + j * dt
            yaw_m = wz * (tf - 0.5 * dt - t0)
            vf_m = math.cos(yaw_m) * v_ned[0]
            vr_m = -math.sin(yaw_m) * v_ned[0]
            dxy = self._synth_dxy(bv, vf_m, vr_m, wz, dt, h)
            bv.on_frame({"t": tf + bv.lat_s, "dt": dt, "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 60})
        t_ok = t0 + 0.46
        res_ok = bv.velocity(t_ok)
        self.assertIsNotNone(res_ok)
        self.assertEqual(bv.why, "ok")
        var_ok = res_ok[1][0]

        # Freeze camera frames (frames stale) while continuing to yaw at 0.60 rad/s
        # At t_ok + 0.30 s, newest frame is stale (> 0.31 s old), holdover bridges with gyro de-rotation!
        push_state(t_ok + 0.50, t0 + 0.51)
        t_h = t_ok + 0.30
        res_h = bv.velocity(t_h)
        self.assertIsNotNone(res_h, "Expected yaw blink holdover at +0.30 s (why=%s)" % bv.why)
        self.assertEqual(bv.why, "ok yaw hold")
        # True body velocity at t_h rotated by dpsi = wz * (t_h - t_ok)
        dpsi_exp = wz * (t_h - t_ok)
        vf_exp = math.cos(dpsi_exp) * res_ok[0][0] + math.sin(dpsi_exp) * res_ok[0][1]
        vr_exp = -math.sin(dpsi_exp) * res_ok[0][0] + math.cos(dpsi_exp) * res_ok[0][1]
        self.assertAlmostEqual(res_h[0][0], vf_exp, delta=0.015)
        self.assertAlmostEqual(res_h[0][1], vr_exp, delta=0.015)
        self.assertGreater(res_h[1][0], var_ok * 3.5, "Holdover variance must be strongly inflated")

        # Hard cutoff past yaw_hold_s = 0.35 s (holdover MUST NOT chain!)
        res_cut = bv.velocity(t_ok + 0.40)
        self.assertIsNone(res_cut, "Holdover must cut off strictly after yaw_hold_s=0.35 s (why=%s)" % bv.why)
        self.assertEqual(bv.why, "frames stale")

        # Repeated velocity() ticks while the last frame ages (no new packet) must NOT slide t_ok forward!
        bv2 = self._mk_bv(gate=0.6)
        for k in range(15):
            tk = t0 + 0.05 * k
            yaw = wz * (tk - t0)
            bv2.on_att(tk, (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)))
            bv2.on_gyro(tk, 0.0, 0.0, wz)
            bv2.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
            dxy = self._synth_dxy(bv2, 0.0, 0.0, wz, dt, h)
            bv2.on_frame({"t": tk, "dt": dt, "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 60})
            bv2.velocity(tk)
        last_pkt_t = t0 + 0.05 * 14
        last_out_dt = 0.0
        for step in range(1, 10):
            tk = last_pkt_t + 0.10 * step
            yaw = wz * (tk - t0)
            bv2.on_att(tk, (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)))
            bv2.on_gyro(tk, 0.0, 0.0, wz)
            bv2.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
            if bv2.velocity(tk) is not None:
                last_out_dt = tk - last_pkt_t
        self.assertLessEqual(last_out_dt, 0.35 + 1e-6,
                             "Aging window stretched yaw holdover to %.2f s > 0.35 s" % last_out_dt)

    def test_yaw_holdover_safe_against_white_floor_crash_high_speed_and_flag(self):
        dt = 2.0 / 30.0
        wz = 0.35
        h = 1.2
        t0 = 1000.0

        def prime_locked(bv, speed_f=0.0, wz_val=wz):
            for k in range(30):
                tk = t0 + k * 0.02
                bv.on_att(tk, (1.0, 0.0, 0.0, 0.0))
                bv.on_gyro(tk, 0.0, 0.0, wz_val)
                bv.on_lpos(tk, speed_f, 0.0, 0.0, h, True)
            dxy = self._synth_dxy(bv, speed_f, 0.0, wz_val, dt, h)
            for j in range(5):
                bv.on_frame({"t": t0 + 0.20 + j * dt + bv.lat_s, "dt": dt,
                             "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 60})
            self.assertIsNotNone(bv.velocity(t0 + 0.50))

        # 1) Blank white floor (dx=NaN, nin=0 -> len(g)=0, good=0.0) while spinning: MUST return None!
        bv_w = self._mk_bv()
        prime_locked(bv_w)
        for k in range(15):
            tk = t0 + 0.52 + k * 0.02
            bv_w.on_gyro(tk, 0.0, 0.0, wz)
            bv_w.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
        for j in range(4):
            bv_w.on_frame({"t": t0 + 0.55 + j * dt + bv_w.lat_s, "dt": dt,
                           "dx": float("nan"), "dy": float("nan"), "nin": 0})
        self.assertIsNone(bv_w.velocity(t0 + 0.78))
        self.assertEqual(bv_w.why, "tracking weak")

        # 2) Fast translation (0.85 m/s > yaw_hold_max_speed=0.60 m/s): MUST NOT hold over on stale frames!
        bv_fast = self._mk_bv()
        prime_locked(bv_fast, speed_f=0.85)
        for k in range(15):
            tk = t0 + 0.52 + k * 0.02
            bv_fast.on_gyro(tk, 0.0, 0.0, wz)
            bv_fast.on_lpos(tk, 0.85, 0.0, 0.0, h, True)
        self.assertIsNone(bv_fast.velocity(t0 + 0.82))
        self.assertEqual(bv_fast.why, "frames stale")

        # 3) Crash spin (|wz| = 3.5 rad/s > yaw_wz_max=1.20) or steep tilt (20 deg > 15 deg): MUST NOT hold!
        bv_crash = self._mk_bv()
        prime_locked(bv_crash)
        tilt20 = math.radians(20.0)
        for k in range(15):
            tk = t0 + 0.52 + k * 0.02
            bv_crash.on_att(tk, (math.cos(0.5 * tilt20), math.sin(0.5 * tilt20), 0.0, 0.0))
            bv_crash.on_gyro(tk, 0.0, 0.0, 3.5)
            bv_crash.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
        self.assertIsNone(bv_crash.velocity(t0 + 0.82))

        # 4) Disabled via flag (enabled=False): MUST NOT emit holdover
        bv_off = self._mk_bv()
        prime_locked(bv_off)
        bv_off.enabled = False
        for k in range(15):
            tk = t0 + 0.52 + k * 0.02
            bv_off.on_gyro(tk, 0.0, 0.0, wz)
            bv_off.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
        self.assertIsNone(bv_off.velocity(t0 + 0.82))
        self.assertEqual(bv_off.why, "off (flag file)")

    def test_yaw_holdover_ekf_gate_and_clock_jump_and_frames_clear(self):
        bv = self._mk_bv(gate=0.4)
        dt = 2.0 / 30.0
        wz = 0.35
        h = 1.2
        t0 = 1000.0
        for k in range(30):
            tk = t0 + k * 0.02
            bv.on_att(tk, (1.0, 0.0, 0.0, 0.0))
            bv.on_gyro(tk, 0.0, 0.0, wz)
            bv.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
        dxy = self._synth_dxy(bv, 0.0, 0.0, wz, dt, h)
        for j in range(5):
            bv.on_frame({"t": t0 + 0.20 + j * dt + bv.lat_s, "dt": dt,
                         "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 60})
        self.assertIsNotNone(bv.velocity(t0 + 0.50))

        # 1) EKF diverges to +0.90 m/s during stale blink -> holdover blocked by EKF gate!
        for k in range(16):
            tk = t0 + 0.52 + k * 0.02
            bv.on_gyro(tk, 0.0, 0.0, wz)
            bv.on_lpos(tk, 0.90, 0.0, 0.0, h, True)
        self.assertIsNone(bv.velocity(t0 + 0.82))
        self.assertEqual(bv.why, "frames stale")

        # 2) External frames.clear() + weak nin=21 frames MUST invalidate prior strong lock
        bv.frames.clear()
        for k in range(15):
            tk = t0 + 0.84 + k * 0.02
            bv.on_gyro(tk, 0.0, 0.0, wz)
            bv.on_lpos(tk, 0.0, 0.0, 0.0, h, True)
        for j in range(4):
            bv.on_frame({"t": t0 + 0.85 + j * dt + bv.lat_s, "dt": dt,
                         "dx": float(dxy[0]), "dy": float(dxy[1]), "nin": 21})
        self.assertIsNone(bv.velocity(t0 + 1.10))
        self.assertEqual(bv.why, "tracking weak")

    def test_log27_yaw_turn_ab_continuity_and_white_floor_safety(self):
        ulg_p = os.path.join(REPO, "data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg")
        csv_p = os.path.join(REPO, "data_bench/fclog/fc_20261216_7/belly_vel_20261216_124456.csv")
        if not (os.path.exists(ulg_p) and os.path.exists(csv_p)):
            self.skipTest("log27 flight logs not present")
        import csv
        from pyulog import ULog
        ul = ULog(ulg_p)
        att = ul.get_dataset("vehicle_attitude").data
        av = ul.get_dataset("vehicle_angular_velocity").data
        lp = ul.get_dataset("vehicle_local_position").data
        t_att, t_av, t_lp = att["timestamp"] * 1e-6, av["timestamp"] * 1e-6, lp["timestamp"] * 1e-6
        q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
        off = 1797425050.4779
        with open(csv_p) as fp:
            rows = list(csv.DictReader(fp))
        t_bel = np.array([float(r["t"]) - off for r in rows])
        b_nin = np.array([int(r["nin_med"]) for r in rows])
        b_good = np.array([float(r["good"]) for r in rows])
        b_stale = np.array([r["why"] == "frames stale" for r in rows])

        def run_window(t_start, t_end, **bv_kw):
            bv = self._mk_bv(**bv_kw)
            ia = ig = il = 0
            dt_f = 1.0 / 15.0
            t_frame = t_start - 1.5
            t_eval = t_start
            sent = tot = 0
            errs = []
            while t_eval <= t_end + 1e-6:
                while t_frame <= t_eval:
                    while ia < len(t_att) and t_att[ia] <= t_frame:
                        bv.on_att(float(t_att[ia]), (float(q0[ia]), float(q1[ia]), float(q2[ia]), float(q3[ia])))
                        ia += 1
                    while ig < len(t_av) and t_av[ig] <= t_frame:
                        bv.on_gyro(float(t_av[ig]), float(av["xyz[0]"][ig]), float(av["xyz[1]"][ig]), float(av["xyz[2]"][ig]))
                        ig += 1
                    while il < len(t_lp) and t_lp[il] <= t_frame:
                        bv.on_lpos(float(t_lp[il]), float(lp["vx"][il]), float(lp["vy"][il]), float(lp["vz"][il]),
                                   float(lp["dist_bottom"][il]), bool(lp["dist_bottom_valid"][il] > 0))
                        il += 1
                    ib = int(np.clip(np.searchsorted(t_bel, t_frame), 0, len(t_bel) - 1))
                    if not b_stale[ib] and bv.ekf and bv.gyro:
                        e_cur = bv.ekf[-1]
                        if e_cur[2] > 0.25:
                            if b_good[ib] <= 0.05:
                                bv.on_frame({"t": float(t_frame), "dt": dt_f, "dx": float("nan"),
                                             "dy": float("nan"), "nin": int(b_nin[ib])})
                            else:
                                w_m = bv._gyro_mean(t_frame - 0.06 - dt_f, t_frame - 0.06)
                                if w_m is not None:
                                    vcam = e_cur[1][:2] + w_m[2] * bv.lever
                                    trans = bv.Q.dot(vcam * bv.k * dt_f / e_cur[2])
                                    dxy = trans + bv.Ag.dot(w_m[:2] * dt_f)
                                    bv.on_frame({"t": float(t_frame), "dt": dt_f, "dx": float(dxy[0]),
                                                 "dy": float(dxy[1]), "nin": int(b_nin[ib])})
                    t_frame += dt_f
                r = bv.velocity(float(t_eval))
                tot += 1
                if r is not None and bv.ekf:
                    sent += 1
                    e_cur = bv.ekf[-1]
                    errs.append(math.hypot(r[0][0] - e_cur[1][0], r[0][1] - e_cur[1][1]))
                t_eval += 0.1
            rmse = math.sqrt(float(np.mean(np.square(errs)))) if errs else 0.0
            return sent, tot, rmse

        # A/B on log27 yaw turn (ULog 163.1..182.2 s = air_t 90.6..109.7 s)
        s_base, n_tot, rmse_base = run_window(163.1, 182.2, yaw_min_nin=25, yaw_hold_s=0.0)
        s_new, _, rmse_new = run_window(163.1, 182.2)
        self.assertLess(s_base / float(n_tot), 0.80)
        self.assertGreater(s_new / float(n_tot), 0.95,
                           "Expected >95%% log27 yaw-turn continuity, got %d/%d" % (s_new, n_tot))
        self.assertLess(rmse_new, 0.02, "log27 yaw-turn RMSE regressed: %.4f m/s" % rmse_new)

        # Safety on log27 white floor (ULog 224.7..239.5 s = air_t 152.2..167.0 s): zero extra false sends
        w_base, _, _ = run_window(224.7, 239.5, yaw_min_nin=25, yaw_hold_s=0.0)
        w_new, _, _ = run_window(224.7, 239.5)
        self.assertEqual(w_new, w_base, "White-floor sends increased: %d -> %d" % (w_base, w_new))

    def test_belly_last_rfc8259_json_when_inactive(self):
        """BellyVel.last must emit strict RFC-8259 JSON (null instead of NaN) when velocity() returns None."""
        bv = self._mk_bv()
        self.assertIsNone(bv.velocity(1000.0))
        self.assertIsInstance(bv.last, dict)
        s = json.dumps(bv.last, allow_nan=False)
        parsed = json.loads(s)
        self.assertEqual(parsed["v"], [None, None])
        self.assertEqual(parsed["ekf"], [None, None])

    def test_mc_bug6_obstacle_filter_bypass_and_negative_lidar_ranges(self):
        """[P1 MC-BUG-6] ObstacleFilter bypass/normal modes and lidar_bins must map NaN/Inf/negative to UNKNOWN."""
        import warnings
        for alpha, hold_s in ((1.0, 0.0), (0.45, 0.6)):
            flt = op.ObstacleFilter(max_cm=800, alpha=alpha, hold_s=hold_s)
            raw = np.array([float("nan"), float("inf"), float("-inf"), -5.0, 400.0, 9999.0] + [801.0] * 66)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                out = flt.update(raw, 0.0, 10.0)
            self.assertEqual(len(caught), 0, "RuntimeWarning in ObstacleFilter(alpha=%s, hold=%s): %r" % (
                alpha, hold_s, caught))
            self.assertEqual(int(out[0]), op.UNKNOWN)
            self.assertEqual(int(out[1]), op.UNKNOWN)
            self.assertEqual(int(out[2]), op.UNKNOWN)
            self.assertEqual(int(out[3]), op.UNKNOWN)
            self.assertEqual(int(out[4]), 400)
            self.assertEqual(int(out[5]), 801)
        lb = op.lidar_bins(
            np.array([-1.0, float("-inf"), 0.0, float("nan"), float("inf"), 2.0]),
            0.0, math.radians(5.0), 0.0, 0.0, 1.0,
        )
        self.assertEqual(int(lb[0]), op.UNKNOWN)   # -1.0 -> UNKNOWN (never CLEAR)
        self.assertEqual(int(lb[71]), op.UNKNOWN)  # -inf -> UNKNOWN (never CLEAR)
        self.assertEqual(int(lb[70]), 801)         # 0.0 no-return -> CLEAR
        self.assertEqual(int(lb[69]), op.UNKNOWN)  # NaN -> UNKNOWN
        self.assertEqual(int(lb[68]), 801)         # +inf -> CLEAR
        self.assertEqual(int(lb[67]), 200)         # 2.0 m -> 200 cm


def _raycast_depth_scene(w, h, fx, mp_deg, roll_deg, pitch_deg, hagl,
                         cam_dz=0.06, cam_dx=0.0, table=None, noise_px=0.0, seed=0):
    """Exact 3D raycast in level FRD for D430 pitched down mp_deg (+nose down)."""
    u = np.arange(w, dtype=np.float64)[None, :]
    v = np.arange(h, dtype=np.float64)[:, None]
    dx_c = (u - w / 2.0) / fx
    dy_c = (v - h / 2.0) / fx
    dz_c = np.ones((h, w), dtype=np.float64)
    mp = math.radians(mp_deg)
    cq, sq = math.cos(mp), math.sin(mp)
    fb = cq * dz_c - sq * dy_c
    rb = np.broadcast_to(dx_c, (h, w))
    db = sq * dz_c + cq * dy_c
    roll, pitch = math.radians(roll_deg), math.radians(pitch_deg)
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    r1 = cr * rb - sr * db
    d1 = sr * rb + cr * db
    f_l = cp * fb + sp * d1
    d_l = -sp * fb + cp * d1
    cam_h = hagl + (sp * cam_dx + cp * cr * cam_dz if cam_dx else cam_dz)
    t = np.where(d_l > 1e-6, cam_h / np.maximum(d_l, 1e-6), np.inf)
    if table is not None:
        x0, x1 = table["x0"], table["x1"]
        y0, y1 = table["y0"], table["y1"]
        zd0, zd1 = cam_h - table["z_top"], cam_h - table["z_bot"]

        def _slab(d, b0, b1):
            ad = np.abs(d) > 1e-9
            sd = np.where(ad, d, 1.0)
            t0, t1 = b0 / sd, b1 / sd
            tmin = np.where(ad, np.minimum(t0, t1), np.where((b0 <= 0) & (0 <= b1), -np.inf, np.inf))
            tmax = np.where(ad, np.maximum(t0, t1), np.where((b0 <= 0) & (0 <= b1), np.inf, np.inf))
            return tmin, tmax

        tx0, tx1 = _slab(f_l, x0, x1)
        ty0, ty1 = _slab(r1, y0, y1)
        tz0, tz1 = _slab(d_l, zd0, zd1)
        t_enter = np.maximum(np.maximum(tx0, ty0), tz0)
        t_exit = np.minimum(np.minimum(tx1, ty1), tz1)
        hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter > 0.05) & (t_enter < t)
        t = np.where(hit, t_enter, t)
    z = np.where(np.isfinite(t) & (t > 0.1) & (t < 20.0), t, 0.0)
    if noise_px > 0.0:
        rng2 = np.random.default_rng(seed)
        disp = np.where(z > 0, (fx * 0.0499) / np.maximum(z, 1e-6), 0.0)
        disp_n = disp + rng2.normal(0.0, noise_px, size=disp.shape)
        z = np.where((z > 0) & (disp_n > 0.2), (fx * 0.0499) / np.maximum(disp_n, 1e-6), 0.0)
    return np.clip(np.rint(z * 1000.0), 0, 65534).astype(np.uint16)


def _reference_obstacles_distances(ob, depth_u16, roll=0.0, pitch=0.0, hagl=1.0):
    """Exact pre-vectorization reference formula (floor_slope=0) for bit-exact parity checks."""
    if depth_u16.size == 0 or depth_u16.ndim != 2:
        return np.full(72, do_mod.UNKNOWN, np.uint16)
    z = depth_u16[::ob.step, ::ob.step].astype(np.float32) * ob.scale
    valid = np.isfinite(z) & (z > 0) & (z < 1e4)
    z = np.where(valid, z, 0.0)
    fwd, right, down = z, ob.xn * z, ob.yn * z
    if ob.mp:
        cq, sq = math.cos(ob.mp), math.sin(ob.mp)
        fwd, down = cq * fwd - sq * down, sq * fwd + cq * down
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    r1 = cr * right - sr * down
    d1 = sr * right + cr * down
    f_l = cp * fwd + sp * d1
    d_l = -sp * fwd + cp * d1
    rng = np.hypot(f_l, r1)
    az = np.degrees(np.arctan2(r1, f_l))
    band_all = valid & (d_l > -ob.above) & (d_l < hagl + ob.cam_dz - ob.floor_margin)
    b_all = np.floor((az - ob.off) / ob.inc + 0.5).astype(np.int32)
    band_all &= (b_all >= 0) & (b_all < ob.n)
    bg, rg = b_all[band_all], rng[band_all]
    rmax_clear = max(ob.rmax * 2.0, ob.rmax + 4.0)
    n_conf = np.bincount(bg[(rg > ob.rmin) & (rg < rmax_clear)], minlength=ob.n)
    cnt_guard = np.bincount(bg[rg < ob.rmax], minlength=ob.n)
    obs_m = (rg > ob.rmin) & (rg < ob.rmax)
    bn, rn = bg[obs_m], rg[obs_m]
    cnt = np.bincount(bn, minlength=ob.n) if bn.size else np.zeros(ob.n, dtype=np.int64)
    out = np.full(72, do_mod.UNKNOWN, np.uint16)
    min_obs = min(ob.kth, ob.min_pts)
    clear_mask = (n_conf >= ob.min_pts) & (cnt_guard < 1)
    out[:ob.n][clear_mask] = int(ob.rmax * 100) + 1
    if bn.size:
        order = np.lexsort((rn, bn))
        rs = rn[order]
        start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        ok = cnt >= min_obs
        idx = start[ok] + np.minimum(ob.kth - 1, cnt[ok] - 1)
        out[:ob.n][ok] = np.clip(rs[idx] * 100, 0, ob.rmax * 100).astype(np.uint16)
    return out


class TestDepthObstaclePitch11AuditAndPadOptimization(unittest.TestCase):
    """Mission #165: 11-12 deg D430 floor-rejection audit + depth_obstacle/pad hardening & optimization."""

    def test_do_bug1_nonfinite_attitude_hagl_and_negative_hagl_return_unknown_no_warnings(self):
        """[HIGH DO-BUG-1] Non-finite roll/pitch/hagl or hagl < 0 must return UNKNOWN with 0 warnings;
        specifically hagl=+inf must NOT disable floor rejection and flag the flat floor as a near wall."""
        import warnings
        w, h, fx = 424, 240, 385.0 * 424 / 640.0
        ob = do_mod.Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h, step=2,
                              mount_pitch_deg=11.5, cam_dz=0.06)
        fl = _raycast_depth_scene(w, h, fx, 11.5, 0.0, -10.0, 0.8, cam_dz=0.06)
        bad_cases = [
            (float("nan"), 0.0, 1.0),
            (0.0, float("nan"), 1.0),
            (0.0, 0.0, float("nan")),
            (0.0, 0.0, float("inf")),
            (0.0, 0.0, float("-inf")),
            (float("inf"), 0.0, 1.0),
            (0.0, float("-inf"), 1.0),
            (0.0, 0.0, -0.5),
        ]
        for roll, pitch, hagl in bad_cases:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                out = ob.distances(fl, roll=roll, pitch=pitch, hagl=hagl)
            self.assertEqual(len(caught), 0, "RuntimeWarning for (r=%s, p=%s, h=%s): %r" % (
                roll, pitch, hagl, caught))
            self.assertTrue(np.all(out == do_mod.UNKNOWN),
                            "DO-BUG-1: bad state (r=%s, p=%s, h=%s) produced non-UNKNOWN min=%d cm!" % (
                                roll, pitch, hagl, int(out.min())))

    def test_do_bug2_resolution_mismatch_autoscales_without_crash(self):
        """[HIGH DO-BUG-2] Feeding 424x240 or 320x240 depth frames into default 640x480 Obstacles
        must auto-scale intrinsics cleanly instead of crashing with ValueError."""
        ob = do_mod.Obstacles(fx=385.0, fy=385.0, cx=320.0, cy=240.0, w=640, h=480, step=2,
                              mount_pitch_deg=11.5, cam_dz=0.06)
        for (w, h) in ((424, 240), (320, 240), (640, 360)):
            fx = 385.0 * w / 640.0
            fl = _raycast_depth_scene(w, h, fx, 11.5, 0.0, -5.0, 1.2, cam_dz=0.06)
            try:
                out = ob.distances(fl, roll=0.0, pitch=math.radians(-5.0), hagl=1.2)
            except ValueError as exc:
                self.fail("DO-BUG-2: resolution %dx%d crashed Obstacles(640x480): %s" % (w, h, exc))
            self.assertEqual(out.shape, (72,))
            obs = out[:ob.n][out[:ob.n] <= int(ob.rmax * 100)]
            self.assertEqual(obs.size, 0, "Auto-scaled %dx%d flat floor had FP min=%s" % (
                w, h, int(obs.min()) if obs.size else "-"))

    def test_do_bug3_main_uses_monotonic_clock_and_catches_bad_cdr_and_nan_mavlink(self):
        """[HIGH DO-BUG-3] depth_obstacle.main() must use time.monotonic() (not wall-clock time.time())
        for rate/staleness/heartbeat timers, guard parse_image against ValueError, and ignore NaN MAVLink."""
        path = os.path.join(JETSON_DIR, "depth_obstacle.py")
        with open(path, encoding="utf-8") as fp:
            src = fp.read()
        main_idx = src.index("def main():")
        main_src = src[main_idx:]
        self.assertNotIn("time.time()", main_src,
                         "DO-BUG-3: depth_obstacle.main() still uses wall-clock time.time()!")
        self.assertIn("time.monotonic()", main_src)
        self.assertIn("except ValueError", main_src,
                      "DO-BUG-3: on_depth() does not catch ValueError from parse_image(raw)!")
        self.assertIn("math.isfinite", main_src,
                      "DO-BUG-3: MAVLink ATTITUDE/OPTICAL_FLOW handler does not guard non-finite values!")

    def test_do_pitch11_12_quaternion_equivalence_and_clean_flat_floor_zero_fp(self):
        """Verify exact quaternion equivalence (<1e-12 m) and 0/105 flat-floor FPs at 11-12 deg pitch
        across 0.5-2.0 m AGL and +-15 deg pitch/roll."""
        rng = np.random.default_rng(11)
        max_err = 0.0
        for _ in range(100):
            roll = float(rng.uniform(-0.35, 0.35))
            pitch = float(rng.uniform(-0.35, 0.35))
            yaw = float(rng.uniform(-math.pi, math.pi))
            mp = math.radians(float(rng.uniform(10.0, 13.0)))
            qw, qx, qy, qz = _quat_from_rpy(roll, pitch, yaw)
            Rq = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ])
            cz, sz = math.cos(-yaw), math.sin(-yaw)
            R_level = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]).dot(Rq)
            pt_c = np.array([float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.0, 1.0)),
                             float(rng.uniform(0.5, 5.0))])
            cq, sq = math.cos(mp), math.sin(mp)
            v_b = np.array([cq * pt_c[2] - sq * pt_c[1], pt_c[0], sq * pt_c[2] + cq * pt_c[1]])
            v_true = R_level.dot(v_b)
            cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
            r1 = cr * v_b[1] - sr * v_b[2]
            d1 = sr * v_b[1] + cr * v_b[2]
            v_do = np.array([cp * v_b[0] + sp * d1, r1, -sp * v_b[0] + cp * d1])
            max_err = max(max_err, float(np.max(np.abs(v_true - v_do))))
        self.assertLess(max_err, 1e-12)

        w, h, fx = 424, 240, 385.0 * 424 / 640.0
        for mp_deg in (11.0, 12.0):
            ob = do_mod.Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h, step=2,
                                  mount_pitch_deg=mp_deg, cam_dz=0.06)
            for hagl in (0.5, 0.8, 1.2, 1.5, 2.0):
                for pitch in (-15, -10, -5, 0, 5, 10, 15):
                    for roll in (-15, 0, 15):
                        img = _raycast_depth_scene(w, h, fx, mp_deg, roll, pitch, hagl, cam_dz=0.06)
                        d = ob.distances(img, roll=math.radians(roll), pitch=math.radians(pitch), hagl=hagl)
                        obs = d[:ob.n][d[:ob.n] <= int(ob.rmax * 100)]
                        self.assertEqual(obs.size, 0,
                                         "Clean flat-floor FP at mp=%.1f h=%.1f p=%+d r=%+d: min=%s cm" % (
                                             mp_deg, hagl, pitch, roll, int(obs.min()) if obs.size else "-"))

    def test_do_bug4_pitch11_noisy_floor_slope_and_lever_arm_rejects_false_walls_keeps_low_tables(self):
        """[MEDIUM-HIGH DO-BUG-4] At 11.5 deg pitch with D430 0.25 px noise & 0.24 m nose lever arm,
        range-proportional floor_slope + cam_dx eliminates noisy flat-floor FPs while preserving
        0.65 m solid/thin-top table and 0.45 m box detection."""
        w, h, fx = 424, 240, 385.0 * 424 / 640.0
        ob_flat = do_mod.Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h, step=2,
                                   mount_pitch_deg=11.5, cam_dz=0.06, floor_slope=0.0, cam_dx=0.0)
        ob_def = do_mod.Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h, step=2,
                                  mount_pitch_deg=11.5, cam_dz=0.06)
        ob_lev = do_mod.Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h, step=2,
                                  mount_pitch_deg=11.5, cam_dz=0.06, cam_dx=0.24)
        self.assertGreater(ob_def.floor_slope, 0.0)

        fp_flat = fp_def = fp_lev = near_def = near_lev = 0
        for hi, hagl in enumerate((0.5, 0.8, 1.2, 1.5, 2.0)):
            for pi, pitch in enumerate((-15, -10, -5, 0, 5, 10, 15)):
                for ri, roll in enumerate((-15, 0, 15)):
                    img = _raycast_depth_scene(w, h, fx, 11.5, roll, pitch, hagl,
                                               cam_dz=0.06, cam_dx=0.24, noise_px=0.25,
                                               seed=hi * 100 + pi * 10 + ri)
                    r_rad, p_rad = math.radians(roll), math.radians(pitch)
                    for tag, ob in (("flat", ob_flat), ("def", ob_def), ("lev", ob_lev)):
                        d = ob.distances(img, roll=r_rad, pitch=p_rad, hagl=hagl)
                        obs = d[:ob.n][d[:ob.n] <= int(ob.rmax * 100)]
                        if obs.size:
                            m_cm = int(obs.min())
                            if tag == "flat":
                                fp_flat += 1
                            elif tag == "def":
                                fp_def += 1
                                if m_cm < 120:
                                    near_def += 1
                            else:
                                fp_lev += 1
                                if m_cm < 120:
                                    near_lev += 1
        self.assertEqual(near_def, 0)
        self.assertEqual(near_lev, 0)
        self.assertLess(fp_def, fp_flat // 2,
                        "Default floor_slope failed to cut noisy floor FPs: %d -> %d" % (fp_flat, fp_def))
        self.assertLessEqual(fp_lev, 2,
                             "floor_slope + cam_dx=0.24 still had %d/105 noisy floor FPs" % fp_lev)

        # Verify 0.65 m solid table, 0.65 m thin-top (0.60..0.65 m) table, and 0.45 m box recall
        for z_bot, z_top, label in ((0.0, 0.65, "solid_0.65m"), (0.60, 0.65, "thin_0.65m"), (0.0, 0.45, "box_0.45m")):
            hits_flat = hits_def = hits_lev = 0
            for x_t in (1.5, 3.0, 5.0):
                tbl = {"x0": x_t, "x1": x_t + 0.8, "y0": -0.6, "y1": 0.6, "z_bot": z_bot, "z_top": z_top}
                for hagl in (0.5, 1.2, 2.0):
                    for pitch in (-10, 0, 10):
                        img = _raycast_depth_scene(w, h, fx, 11.5, 0.0, pitch, hagl,
                                                   cam_dz=0.06, cam_dx=0.24, table=tbl)
                        p_rad = math.radians(pitch)
                        d_fl = ob_flat.distances(img, 0.0, p_rad, hagl)
                        d_df = ob_def.distances(img, 0.0, p_rad, hagl)
                        d_lv = ob_lev.distances(img, 0.0, p_rad, hagl)
                        if np.any(d_fl[:ob_flat.n] <= int(ob_flat.rmax * 100)):
                            hits_flat += 1
                        if np.any(d_df[:ob_def.n] <= int(ob_def.rmax * 100)):
                            hits_def += 1
                        if np.any(d_lv[:ob_lev.n] <= int(ob_lev.rmax * 100)):
                            hits_lev += 1
            self.assertEqual(hits_def, hits_flat,
                             "%s recall regressed with default floor_slope: %d vs %d" % (label, hits_def, hits_flat))
            self.assertEqual(hits_lev, hits_flat,
                             "%s recall regressed with floor_slope+cam_dx: %d vs %d" % (label, hits_lev, hits_flat))

    def test_do_vectorized_exact_zero_cm_parity_across_resolutions_and_dtypes(self):
        """Vectorized Obstacles.distances(floor_slope=0.0) must match naive reference with 0 cm diff
        across 424x240, 640x360, 640x480, uint16 & float32 (including NaN/+Inf/1e38)."""
        rng = np.random.default_rng(2026)
        for (w, h, step) in ((424, 240, 2), (640, 360, 4), (640, 480, 4)):
            fx = 385.0 * w / 640.0
            ob = do_mod.Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h, step=step,
                                  mount_pitch_deg=11.5, cam_dz=0.06, floor_slope=0.0)
            tbl = {"x0": 2.0, "x1": 2.8, "y0": -0.6, "y1": 0.6, "z_bot": 0.0, "z_top": 0.65}
            cases = [
                (_raycast_depth_scene(w, h, fx, 11.5, 8.0, -12.0, 0.8, table=tbl, noise_px=0.25, seed=1),
                 math.radians(8.0), math.radians(-12.0), 0.8),
                (np.full((h, w), 2500, dtype=np.uint16), 0.12, -0.15, 1.2),
                (rng.integers(0, 8000, size=(h, w), dtype=np.uint16), -0.18, 0.14, 1.5),
                (np.zeros((h, w), dtype=np.uint16), 0.0, 0.0, 1.0),
            ]
            for img, r, p, hg in cases:
                d_ref = _reference_obstacles_distances(ob, img, r, p, hg)
                d_got = ob.distances(img, r, p, hg)
                self.assertTrue(np.array_equal(d_ref, d_got),
                                "Parity diff at %dx%d: max_diff=%d cm" % (
                                    w, h, int(np.max(np.abs(d_ref.astype(np.int32) - d_got.astype(np.int32))))))
            # float32 (--sim mode) with NaN, +Inf, -1.0, and huge 1e38
            ob_f = do_mod.Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h, step=step,
                                    scale=1.0, mount_pitch_deg=11.0, cam_dz=0.22, floor_slope=0.0)
            f32 = rng.uniform(0.5, 9.0, size=(h, w)).astype(np.float32)
            f32[::7, ::5] = float("inf")
            f32[::11, ::9] = float("nan")
            f32[0, ::3] = -2.0
            f32[1, ::4] = 1e38
            d_ref_f = _reference_obstacles_distances(ob_f, f32, 0.08, -0.1, 1.2)
            d_got_f = ob_f.distances(f32, 0.08, -0.1, 1.2)
            self.assertTrue(np.array_equal(d_ref_f, d_got_f),
                            "float32 parity diff at %dx%d: max_diff=%d cm" % (
                                w, h, int(np.max(np.abs(d_ref_f.astype(np.int32) - d_got_f.astype(np.int32))))))

    def test_pad_square_ids_edge_safety_and_detector_parity(self):
        """Verify pad.py edge-case safety, exact adaptive-threshold / LUT parity, A3/A4 pose accuracy
        on 640x360 & 424x240 (bright + dim), and 0 FP on textured bright & dim concrete."""
        # Empty / invalid arrays must yield nothing instead of crashing
        self.assertEqual(list(pad_mod.square_ids(np.zeros((0, 0), dtype=np.uint8))), [])
        self.assertEqual(list(pad_mod.square_ids(np.zeros((16,), dtype=np.uint8))), [])

        # Load real A3/A4 pad PNGs if available
        a3_path = os.path.join(REPO, "sim", "rth", "pad_A3.png")
        if os.path.exists(a3_path):
            scripts_dir = os.path.join(REPO, "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import rth_pad
            a3 = cv2.imread(a3_path, 0)
            ray640 = rth_pad.rays(640)
            R = pad_mod.rotation(0.02, -0.02, 0.08)
            frame_b = rth_pad.render(a3, ray640, 0.8, R, [0.02, -0.015])
            frame_d = np.clip(frame_b.astype(np.float32) * 0.32, 0, 255).astype(np.uint8)
            for tag, frm in (("bright", frame_b), ("dim", frame_d)):
                det = pad_mod.Detector("A3", fallback=None)
                res = None
                for k in range(3):
                    res = det.update(frm, 0.8, R, 1.0 + 0.2 * k)
                self.assertIsNotNone(res, "Detector missed A3 640 %s frame" % tag)
                self.assertTrue(res["locked"])
                self.assertEqual(res["ids"], [16, 23, 45])
                self.assertLess(math.hypot(res["n"] - 0.02, res["e"] + 0.015), 0.02,
                                "A3 640 %s pose err too high: %r" % (tag, res))
            # 424x240 scaled frame
            frame_424 = cv2.resize(frame_b, (424, 240))
            det424 = pad_mod.Detector("A3", fallback=None)
            res424 = None
            for k in range(3):
                res424 = det424.update(frame_424, 0.8, R, 1.0 + 0.2 * k)
            self.assertIsNotNone(res424)
            self.assertTrue(res424["locked"])
            self.assertIn(45, res424["ids"])

        # Bare textured concrete bright & dim: 0 false positives across 640x360 and 424x240
        rng = np.random.default_rng(99)
        R0 = pad_mod.rotation(0.0, 0.0, 0.0)
        det_c = pad_mod.Detector("A3", fallback=None)
        for (h, w) in ((360, 640), (240, 424)):
            for mean, std in ((145, 28), (58, 16)):
                base = rng.normal(mean, std, (h, w)).astype(np.float32)
                fine = cv2.GaussianBlur(base, (3, 3), 0.8)
                coarse = cv2.GaussianBlur(rng.normal(0, std * 1.5, (h, w)).astype(np.float32), (21, 21), 5.0)
                conc = np.clip(fine + coarse, 0, 255).astype(np.uint8)
                self.assertIsNone(det_c.update(conc, 1.0, R0, 1.0))

    def test_belly_flow_specular_glare_immune_and_gyro_prior_and_phase_fallback(self):
        """[Wave-4 Phase B P0] Verify promoted belly_flow.py resists polished-floor ceiling reflections,
        uses equidistant gyro KLT prior on fast yaw, enhances dim diffuse floors, and rescues KLT
        dropouts via high-pass Foroosh phase correlation without false-locking blank floors."""
        fw, fh = 640, 360
        rng = np.random.default_rng(456)
        floor_tex = np.clip(cv2.GaussianBlur(rng.normal(92.0, 15.0, (2000, 2000)).astype(np.float32), (3, 3), 0.7),
                            0, 255).astype(np.uint8)
        for g_i in range(0, 2000, 60):
            floor_tex[:, g_i:g_i + 2] = np.clip(floor_tex[:, g_i:g_i + 2].astype(np.int16) - 24, 0, 255).astype(np.uint8)
            floor_tex[g_i:g_i + 2, :] = np.clip(floor_tex[g_i:g_i + 2, :].astype(np.int16) - 24, 0, 255).astype(np.uint8)
        ceil_tex = np.zeros((1600, 1600), dtype=np.float32)
        for cy_l in range(250, 1350, 180):
            for cx_l in range(250, 1350, 180):
                cv2.rectangle(ceil_tex, (cx_l - 38, cy_l - 22), (cx_l + 38, cy_l + 22), 255.0, -1)
        ceil_tex = cv2.GaussianBlur(ceil_tex, (9, 9), 2.0)

        yy_b, xx_b = np.mgrid[0:fh, 0:fw].astype(np.float32)
        rays_fl, _ = bf.rays_xy(np.stack([xx_b.ravel(), yy_b.ravel()], axis=1), fw, fh)
        rx_map = rays_fl[:, 0].reshape(fh, fw).astype(np.float32)
        ry_map = rays_fl[:, 1].reshape(fh, fw).astype(np.float32)

        def _render_shiny(px_m):
            u_fl = (1000.0 + (px_m + rx_map) * 100.0).astype(np.float32)
            v_fl = (1000.0 + ry_map * 100.0).astype(np.float32)
            im = cv2.remap(floor_tex, u_fl, v_fl, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
            u_cl = (800.0 + (px_m + 5.0 * rx_map) * 25.0).astype(np.float32)
            v_cl = (800.0 + 5.0 * ry_map * 25.0).astype(np.float32)
            im += cv2.remap(ceil_tex, u_cl, v_cl, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return np.clip(im + rng.normal(0.0, 1.2, (fh, fw)), 0, 255).astype(np.uint8)

        # 1. Polished floor with 5x-slower virtual ceiling reflections: must recover v_true = 0.75 m/s cleanly
        tr = bf.Tracker(fw, fh)
        v_true = 0.75
        errs = []
        for i in range(8):
            dx, dy, dyaw, nin = tr.step(_render_shiny(i * (v_true / 15.0)), i / 15.0)
            if i >= 1:
                self.assertTrue(math.isfinite(dx), "Tracker lost lock on polished floor at step %d" % i)
                errs.append(abs(dx * 15.0 - v_true))
        self.assertLess(float(np.mean(errs)), 0.03, "Specular glare biased mean vel err: %.4f m/s" % float(np.mean(errs)))
        self.assertLess(float(np.max(errs)), 0.06, "Specular glare spiked max vel err: %.4f m/s" % float(np.max(errs)))

        # 2. Fast yaw (12 deg/frame = 180 deg/s) with equidistant gyro KLT prior
        tr_yaw = bf.Tracker(fw, fh)
        yaw = 0.0
        d_yaw = math.radians(12.0)
        for i in range(7):
            if i > 0:
                yaw += d_yaw
            fr = _render_equidistant_floor(floor_tex[:1200, :1200], fw, fh, 0.0, 0.0, yaw)
            dx, dy, dy_est, nin = tr_yaw.step(fr, i / 15.0, d_yaw=(d_yaw if i > 0 else 0.0))
            if i > 0:
                self.assertTrue(math.isfinite(dy_est))
                self.assertLess(abs(dy_est - d_yaw), 0.015, "Gyro-prior fast yaw err too high: %.4f" % abs(dy_est - d_yaw))
                self.assertGreaterEqual(nin, 35)

        # 3. Phase-correlation fallback rescues sudden KLT keypoint loss on textured floor
        tr_ph = bf.Tracker(fw, fh, use_phase_fallback=True)
        f0 = _render_equidistant_floor(floor_tex[:1200, :1200], fw, fh, 0.0, 0.0, 0.0)
        f1 = _render_equidistant_floor(floor_tex[:1200, :1200], fw, fh, 0.03, 0.0, 0.0)
        tr_ph.step(f0, 0.0)
        tr_ph.key_pts = None  # force KLT miss on f1
        dx_p, dy_p, _, nin_p = tr_ph.step(f1, 1.0 / 15.0)
        self.assertEqual(tr_ph.last_mode, "phase")
        self.assertTrue(math.isfinite(dx_p))
        self.assertAlmostEqual(dx_p, 0.03, delta=0.015)

    def test_pad_sota_hamming_glare_blur_ultradim_edge_refine_and_fractal_optin(self):
        """[Wave-4 Phase B P0] Verify promoted pad.py SOTA upgrades: ultra-dim 4% light, harsh glare+shadow,
        10 px motion blur, fisheye-undistorted edge refinement, opt-in 7-marker Fractal occlusion, and 0 FP."""
        a3_path = os.path.join(REPO, "sim", "rth", "pad_A3.png")
        if not os.path.exists(a3_path):
            self.skipTest("sim/rth/pad_A3.png missing")
        scripts_dir = os.path.join(REPO, "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import rth_pad
        from sim.ap.course import aruco_img

        a3 = cv2.imread(a3_path, 0)
        ray640 = rth_pad.rays(640)
        R = pad_mod.rotation(0.02, -0.02, 0.25)
        true_ne = [0.03, -0.02]
        clean = rth_pad.render(a3, ray640, 0.85, R, true_ne)

        # 1. Ultra-dim 4% light (contrast ~12-16 DN < old 22 gate)
        rng = np.random.default_rng(101)
        dim4 = np.clip(clean.astype(np.float32) * 0.04 + rng.normal(2.0, 1.0, clean.shape), 0, 255).astype(np.uint8)
        det = pad_mod.Detector("A3", fallback=None, lock_frames=1)
        r_dim = det.update(dim4, 0.85, R, 1.0)
        self.assertIsNotNone(r_dim, "Promoted pad.py missed 4% ultra-dim A3 pad!")
        self.assertLess(math.hypot(r_dim["n"] - true_ne[0], r_dim["e"] - true_ne[1]), 0.02)

        # 2. Harsh glare + hard half-shadow
        h, w = clean.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        shad = 0.28 + 0.72 / (1.0 + np.exp(np.clip(-(xx - w * 0.5) / 4.0, -40.0, 40.0)))
        glare = 220.0 * np.exp(-((xx - w * 0.58) ** 2 + (yy - h * 0.48) ** 2) / (2.0 * 30.0 ** 2))
        f_gl = np.clip(clean.astype(np.float32) * shad + glare, 0, 255).astype(np.uint8)
        r_gl = det.update(f_gl, 0.85, R, 2.0)
        self.assertIsNotNone(r_gl, "Promoted pad.py missed glare+shadow A3 pad!")
        self.assertLess(math.hypot(r_gl["n"] - true_ne[0], r_gl["e"] - true_ne[1]), 0.02)

        # 3. 10 px directional motion blur
        kern = np.zeros((11, 11), dtype=np.float32)
        kern[5, :] = 1.0 / 11.0
        f_bl = cv2.filter2D(clean, -1, kern, borderType=cv2.BORDER_REPLICATE)
        r_bl = det.update(f_bl, 0.85, R, 3.0)
        self.assertIsNotNone(r_bl, "Promoted pad.py missed 10 px motion-blurred A3 pad!")
        self.assertLess(math.hypot(r_bl["n"] - true_ne[0], r_bl["e"] - true_ne[1]), 0.02)

        # 4. Opt-in fractal=True rescues 60% occlusion (IDs 45/16/23 covered, corner satellites visible!)
        a3_frac = a3.copy()
        for mid, xr, yr in ((7, -104.0, -168.0), (11, +104.0, -168.0), (19, -104.0, +168.0), (31, +104.0, +168.0)):
            x0 = int(round((297.0 / 2.0 + xr - 22.0) * 10.0))
            y0 = int(round((420.0 / 2.0 + yr - 22.0) * 10.0))
            a3_frac[y0:y0 + 440, x0:x0 + 440] = aruco_img(mid, 440)
        f_frac = rth_pad.render(a3_frac, ray640, 0.85, R, true_ne)
        # Cover central IDs 45, 16, and 23 leaving corner satellites 7, 19, 31 visible
        f_occ = f_frac.copy()
        cv2.rectangle(f_occ, (285, 210), (365, 318), 60, -1)
        det_std = pad_mod.Detector("A3", fallback=None, lock_frames=1, fractal=False)
        det_frac = pad_mod.Detector("A3", fallback=None, lock_frames=1, fractal=True)
        self.assertIsNone(det_std.update(f_occ, 0.85, R, 1.0))
        r_fr = det_frac.update(f_occ, 0.85, R, 1.0)
        self.assertIsNotNone(r_fr, "Opt-in fractal=True failed to recover 60% occluded Fractal A3 pad!")
        self.assertLess(math.hypot(r_fr["n"] - true_ne[0], r_fr["e"] - true_ne[1]), 0.025)

        # 5. Dark noise & textured concrete decoys: 0 FP for BOTH fractal=False and fractal=True
        for k in range(15):
            dark_n = np.clip(rng.normal(14.0, 4.5, (360, 640)), 0, 255).astype(np.uint8)
            self.assertIsNone(det_std.update(dark_n, 1.0, R, 10.0 + k))
            self.assertIsNone(det_frac.update(dark_n, 1.0, R, 10.0 + k))


class TestSafeLandingZoneScorerAdversarial(unittest.TestCase):
    """[Wave-5 Phase B] Tests promoted landing_vision.SafeLandingZoneScorer & MultiFrameSlzMap."""

    @classmethod
    def setUpClass(cls):
        if JETSON_DIR not in sys.path:
            sys.path.insert(0, JETSON_DIR)
        laptop_dir = os.path.join(REPO, "real", "laptop")
        if laptop_dir not in sys.path:
            sys.path.insert(0, laptop_dir)
        import landing_vision as lv
        import rd_sota_safe_landing_zone as rd_slz
        cls.lv = lv
        cls.rd_slz = rd_slz
        cls.sim = rd_slz.D430SceneSimulator()

    def _assert_rfc8259(self, obj):
        s = json.dumps(obj, allow_nan=False)
        self.assertIsInstance(s, str)

    def test_slz_d430_fov_ground_bounds_and_parity_with_rd_prototype(self):
        lv = self.lv
        rd = self.rd_slz
        # Exact D430 11.5-deg blind zone checks across 1.0-1.8 m AGL and +/-10 deg pitch
        for h_m in (1.0, 1.4, 1.8):
            for p_deg in (-10.0, 0.0, 10.0):
                hc1, xn1, xc1 = lv.d430_fov_ground_bounds(h_m, 0.0, math.radians(p_deg))
                hc2, xn2, xc2 = rd.fov_ground_bounds(h_m, 0.0, math.radians(p_deg))
                self.assertAlmostEqual(hc1, hc2, places=9)
                self.assertAlmostEqual(xn1, xn2, places=9)
                if math.isfinite(xc2):
                    self.assertAlmostEqual(xc1, xc2, places=9)
                else:
                    self.assertIsNone(xc1)
        # Adversarial non-finite / negative hagl must fail closed to (None, None, None)
        for bad_h in (0.0, -1.0, float("nan"), float("inf")):
            self.assertEqual(lv.d430_fov_ground_bounds(bad_h), (None, None, None))
        self.assertEqual(lv.d430_fov_ground_bounds(1.4, float("nan"), 0.0), (None, None, None))

        # Bit-exact parity between promoted SafeLandingZoneScorer & rd_sota_safe_landing_zone M3
        rng = np.random.default_rng(77)
        prod_m3 = lv.SafeLandingZoneScorer()
        rd_m3 = rd.M3HeteroscedasticGridSLZ()
        for scen in ("flat_floor_clean", "box_15cm", "steep_slope_15deg", "blank_glossy_holes"):
            cfg = rd._sample_scenario(scen, rng)
            d0 = self.sim.render_depth(cfg["hagl"], cfg["roll"], cfg["pitch"], cfg["scene"], rng,
                                       sigma_disp_px=cfg["sigma_d"], hole_frac=cfg["hole_f"], flying_frac=cfg["fly_f"])
            r_p = prod_m3.score(d0, cfg["hagl_meas"], cfg["roll_meas"], cfg["pitch_meas"], cfg["x_c"], cfg["y_c"])
            r_r = rd_m3.score(d0, cfg["hagl_meas"], cfg["roll_meas"], cfg["pitch_meas"], cfg["x_c"], cfg["y_c"])
            self.assertEqual(r_p["status"], r_r["status"])
            self.assertAlmostEqual(r_p["coverage"], r_r["coverage"], places=9)
            self._assert_rfc8259(r_p)

        # Existing landing_vision API (CAL, floor, central, Matcher) untouched
        self.assertTrue(hasattr(lv, "CAL") and hasattr(lv, "floor") and hasattr(lv, "central") and hasattr(lv, "Matcher"))
        m = lv.Matcher("klt")
        self.assertEqual(m.mask.shape, (180, 320))

    def test_slz_single_frame_scenarios_tilt_and_hazards(self):
        lv = self.lv
        scorer = lv.SafeLandingZoneScorer()
        rng = np.random.default_rng(314)

        # 1. Flat floor under +/-9 deg hover tilt + 0.25 px stereo noise -> SAFE
        for roll_d, pitch_d in ((-8.0, 5.0), (9.0, -7.0), (0.0, 0.0)):
            hagl = 1.4
            roll, pitch = math.radians(roll_d), math.radians(pitch_d)
            _, x_near, _ = lv.d430_fov_ground_bounds(hagl, roll, pitch)
            x_c = max(2.2, x_near + 0.70)
            sc = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0), boxes=[])
            d = self.sim.render_depth(hagl, roll, pitch, sc, rng, sigma_disp_px=0.25, hole_frac=0.10, flying_frac=0.003)
            out = scorer.score(d, hagl, roll, pitch, x_c, 0.0)
            self._assert_rfc8259(out)
            self.assertEqual(out["status"], lv.SLZ_SAFE, "Flat floor failed at (%s,%s): %s" % (roll_d, pitch_d, out))

        # 2. Mild 5 deg safe slope -> SAFE
        x_c = 2.45
        sc_mild = dict(plane_a=math.tan(math.radians(5.0)), plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0), boxes=[])
        d_mild = self.sim.render_depth(1.4, 0.05, -0.04, sc_mild, rng, sigma_disp_px=0.25, hole_frac=0.10)
        out_mild = scorer.score(d_mild, 1.4, 0.05, -0.04, x_c, 0.0)
        self.assertEqual(out_mild["status"], lv.SLZ_SAFE, "Mild 5 deg slope rejected: %s" % out_mild)

        # 3. Hazards MUST return UNSAFE (never SAFE!): 15 cm box, 35 cm crate, 12 cm cable, 18 cm step,
        #    15 deg steep ramp, partial table edge, and full 100%-coverage flat elevated 0.65 m table!
        hazard_scenes = [
            ("box_15cm", dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0),
                              boxes=[(x_c - 0.14, x_c + 0.14, -0.14, 0.14, 0.0, 0.16)])),
            ("box_35cm", dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0),
                              boxes=[(x_c - 0.20, x_c + 0.20, -0.20, 0.20, 0.0, 0.35)])),
            ("cable_12cm", dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0),
                                boxes=[(x_c - 0.48, x_c + 0.48, -0.08, 0.08, 0.0, 0.13)])),
            ("step_18cm", dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0), boxes=[],
                               step=dict(origin=(x_c, 0.0), normal=(1.0, 0.0), h_step=0.18))),
            ("steep_15deg", dict(plane_a=math.tan(math.radians(15.0)), plane_b=0.0, plane_c=0.0,
                                 plane_origin=(x_c, 0.0), boxes=[])),
            ("table_edge", dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0),
                                boxes=[(x_c - 0.05, x_c + 0.90, -0.65, 0.65, 0.59, 0.65)])),
            ("full_elev_table", dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0),
                                     boxes=[(x_c - 0.75, x_c + 0.75, -0.75, 0.75, 0.59, 0.65)])),
        ]
        for hname, hsc in hazard_scenes:
            dh = self.sim.render_depth(1.4, 0.03, -0.02, hsc, rng, sigma_disp_px=0.25, hole_frac=0.10, flying_frac=0.003)
            out_h = scorer.score(dh, 1.4, 0.03, -0.02, x_c, 0.0)
            self._assert_rfc8259(out_h)
            self.assertEqual(out_h["status"], lv.SLZ_UNSAFE, "Hazard %s not flagged UNSAFE: %s" % (hname, out_h))

        # 4. Fail-closed UNKNOWN: 88% blank glossy holes AND overhead blind-zone (x_c=0.0)
        sc_blank = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(x_c, 0.0),
                        boxes=[], blank_holes=0.88, hole_seed=99)
        d_blank = self.sim.render_depth(1.4, 0.0, 0.0, sc_blank, rng, sigma_disp_px=0.25)
        out_blank = scorer.score(d_blank, 1.4, 0.0, 0.0, x_c, 0.0)
        self.assertEqual(out_blank["status"], lv.SLZ_UNKNOWN)

        sc_flat = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(0.0, 0.0), boxes=[])
        d_over = self.sim.render_depth(1.4, 0.0, 0.0, sc_flat, rng, sigma_disp_px=0.25)
        out_over = scorer.score(d_over, 1.4, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(out_over["status"], lv.SLZ_UNKNOWN, "Overhead blind zone must be UNKNOWN!")

    def test_slz_multiframe_approach_blind_zone_memory_and_safe_relocation(self):
        lv = self.lv
        rng = np.random.default_rng(515)
        m3 = lv.SafeLandingZoneScorer()
        m4 = lv.MultiFrameSlzMap()

        # 1. Clear floor approach x = -2.8 -> 0.0 m: overhead M3 blind, M4 fused SAFE
        sc_clear = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(0.0, 0.0), boxes=[])
        m4.reset(origin_xy=(0.0, 0.0))
        d_last = None
        for k in range(10):
            xd = -2.8 + k * (2.8 / 9.0)
            dk = self.sim.render_depth(1.4, 0.02, -0.03, sc_clear, rng, cam_xy=(xd, 0.0),
                                       sigma_disp_px=0.25, hole_frac=0.10, flying_frac=0.003)
            self.assertTrue(m4.update(dk, 1.4, 0.02, -0.03, drone_xy=(xd, 0.0)))
            d_last = dk
        self.assertEqual(m3.score(d_last, 1.4, 0.02, -0.03, 0.0, 0.0)["status"], lv.SLZ_UNKNOWN)
        v_clear = m4.score_spot(0.0, 0.0)
        self._assert_rfc8259(v_clear)
        self.assertEqual(v_clear["status"], lv.SLZ_SAFE)

        # 2. Box on (0,0) approach: M4 fused UNSAFE + find_best_safe_spot finds valid non-overlapping offset
        box = (-0.18, 0.18, -0.18, 0.18, 0.0, 0.25)
        sc_box = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(0.0, 0.0), boxes=[box])
        m4.reset(origin_xy=(0.0, 0.0))
        for k in range(10):
            xd = -2.8 + k * (2.8 / 9.0)
            dk = self.sim.render_depth(1.4, -0.02, -0.04, sc_box, rng, cam_xy=(xd, 0.0),
                                       sigma_disp_px=0.25, hole_frac=0.10, flying_frac=0.003)
            m4.update(dk, 1.4, -0.02, -0.04, drone_xy=(xd, 0.0))
        v_box = m4.score_spot(0.0, 0.0)
        self._assert_rfc8259(v_box)
        self.assertEqual(v_box["status"], lv.SLZ_UNSAFE)
        alt = m4.find_best_safe_spot((0.0, 0.0), search_radius_m=1.05, stride_cells=2)
        self.assertIsNotNone(alt, "MultiFrameSlzMap failed to find nearby safe landing offset!")
        self._assert_rfc8259(alt)
        self.assertEqual(alt["verdict"]["status"], lv.SLZ_SAFE)
        # Verify relocated 1.0 m x 1.0 m footprint does not overlap the true 0.36 m box
        overlap = (min(alt["x"] + 0.5, box[1]) - max(alt["x"] - 0.5, box[0]) > 0.04) and (
            min(alt["y"] + 0.5, box[3]) - max(alt["y"] - 0.5, box[2]) > 0.04)
        self.assertFalse(overlap, "Relocated safe spot overlaps box: %s" % alt)

        # 3. Persistent glossy blank floor over 5 frames must STILL stay fail-closed UNKNOWN
        m4.reset(origin_xy=(2.4, 0.0))
        sc_gl = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(2.4, 0.0),
                     boxes=[], blank_holes=0.88, hole_seed=777)
        for _ in range(5):
            dg = self.sim.render_depth(1.4, 0.0, 0.0, sc_gl, rng, sigma_disp_px=0.25)
            m4.update(dg, 1.4, 0.0, 0.0, drone_xy=(0.0, 0.0))
        self.assertEqual(m4.score_spot(2.4, 0.0)["status"], lv.SLZ_UNKNOWN)

    def test_slz_adversarial_inputs_float_resolution_scaling_and_rfc8259_json(self):
        lv = self.lv
        m3 = lv.SafeLandingZoneScorer()
        m4 = lv.MultiFrameSlzMap()
        rng = np.random.default_rng(909)

        # 1. Malformed depth inputs: None, empty, 1D, 3D, 1x1, all-zero, all-65535, float NaN/Inf
        bad_depths = [
            None,
            np.empty((0, 0), dtype=np.uint16),
            np.zeros((640,), dtype=np.uint16),
            np.zeros((10, 10, 3), dtype=np.uint16),
            np.zeros((1, 1), dtype=np.uint16),
            np.zeros((480, 640), dtype=np.uint16),
            np.full((480, 640), 65535, dtype=np.uint16),
            np.full((480, 640), np.nan, dtype=np.float32),
            np.full((480, 640), np.inf, dtype=np.float32),
            np.full((480, 640), -2.5, dtype=np.float32),
            np.zeros((480, 640), dtype=object),
        ]
        for bd in bad_depths:
            r3 = m3.score(bd, 1.4, 0.0, 0.0, 2.4, 0.0)
            self._assert_rfc8259(r3)
            self.assertEqual(r3["status"], lv.SLZ_UNKNOWN)
            self.assertFalse(m4.update(bd, 1.4, 0.0, 0.0, drone_xy=(0.0, 0.0)))

        # 2. Malformed pose / scalar args (NaN, Inf, negative hagl, extreme 85 deg tilt, out-of-map)
        sc_flat = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(2.4, 0.0), boxes=[])
        d_ok = self.sim.render_depth(1.4, 0.0, 0.0, sc_flat, rng, sigma_disp_px=0.25)
        bad_poses = [
            (float("nan"), 0.0, 0.0, 2.4, 0.0),
            (float("inf"), 0.0, 0.0, 2.4, 0.0),
            (-0.5, 0.0, 0.0, 2.4, 0.0),
            (0.05, 0.0, 0.0, 2.4, 0.0),
            (1.4, float("nan"), 0.0, 2.4, 0.0),
            (1.4, 0.0, math.radians(85.0), 2.4, 0.0),
            (1.4, 0.0, 0.0, float("nan"), 0.0),
            (1.4, 0.0, 0.0, 2.4, float("inf")),
        ]
        for h_b, r_b, p_b, xc_b, yc_b in bad_poses:
            res = m3.score(d_ok, h_b, r_b, p_b, xc_b, yc_b)
            self._assert_rfc8259(res)
            self.assertEqual(res["status"], lv.SLZ_UNKNOWN)
        self.assertFalse(m4.update(d_ok, float("nan"), 0.0, 0.0, drone_xy=(0.0, 0.0)))
        self.assertFalse(m4.update(d_ok, 1.4, 0.0, 0.0, drone_xy=(float("nan"), 0.0)))
        self.assertEqual(m4.score_spot(float("nan"), 0.0)["status"], lv.SLZ_UNKNOWN)
        self.assertEqual(m4.score_spot(99.0, 99.0)["status"], lv.SLZ_UNKNOWN)
        self.assertIsNone(m4.find_best_safe_spot((float("nan"), 0.0)))
        self.assertIsNone(m4.find_best_safe_spot((0.0, 0.0), search_radius_m=-1.0))

        # 2b. [RT4-04] Zero/non-positive/NaN intrinsics & huge 1e300 coords must fail closed with 0 RuntimeWarnings
        import warnings
        with warnings.catch_warnings(record=True) as w_rt4:
            warnings.simplefilter("always", RuntimeWarning)
            for bad_kw in (dict(fx=0.0), dict(fy=-10.0), dict(baseline_m=0.0), dict(fx=float("nan"))):
                r_bad_m3 = lv.SafeLandingZoneScorer(**bad_kw).score(d_ok, 1.4, 0.0, 0.0, 2.4, 0.0)
                self._assert_rfc8259(r_bad_m3)
                self.assertEqual(r_bad_m3["status"], lv.SLZ_UNKNOWN)
                self.assertFalse(lv.MultiFrameSlzMap(**bad_kw).update(d_ok, 1.4, 0.0, 0.0, (0.0, 0.0)))
            r_huge = m3.score(d_ok, 1.4, 0.0, 0.0, 1e300, 0.0)
            self._assert_rfc8259(r_huge)
            self.assertEqual(r_huge["status"], lv.SLZ_UNKNOWN)
            m4_h = lv.MultiFrameSlzMap()
            m4_h.reset(origin_xy=(1e300, -1e300))
            self.assertFalse(m4_h.update(d_ok, 1.4, 0.0, 0.0, drone_xy=(1e300, 0.0), drift_var_add=1e300))
            self.assertEqual(m4_h.score_spot(1e300, 0.0)["status"], lv.SLZ_UNKNOWN)
            self.assertIsNone(m4_h.find_best_safe_spot((1e300, 0.0), search_radius_m=1e300))
        rw_rt4 = [str(x.message) for x in w_rt4 if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(rw_rt4, [], "RT4-04 RuntimeWarnings emitted: %r" % rw_rt4)

        # 3. Half-resolution 320x240 auto-scaling + float32 meter input support
        d_half_f32 = (d_ok[::2, ::2].astype(np.float32) * 0.001)
        d_half_f32[0, 0] = np.nan  # inject NaN pixel into valid float32 frame
        r_half = m3.score(d_half_f32, 1.4, 0.0, 0.0, 2.4, 0.0)
        self._assert_rfc8259(r_half)
        self.assertEqual(r_half["status"], lv.SLZ_SAFE)

        sc_crate = dict(plane_a=0.0, plane_b=0.0, plane_c=0.0, plane_origin=(2.4, 0.0),
                        boxes=[(2.22, 2.58, -0.18, 0.18, 0.0, 0.35)])
        d_crate_half = self.sim.render_depth(1.4, 0.0, 0.0, sc_crate, rng, sigma_disp_px=0.25)[::2, ::2]
        r_crate = m3.score(d_crate_half, 1.4, 0.0, 0.0, 2.4, 0.0)
        self._assert_rfc8259(r_crate)
        self.assertEqual(r_crate["status"], lv.SLZ_UNSAFE)


if __name__ == "__main__":
    unittest.main()
