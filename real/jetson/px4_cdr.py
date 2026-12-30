#!/usr/bin/env python3
"""Self-verifying fast CDR parsers and packers for high-rate PX4 / ROS 2 messages on the Jetson Nano.

Why this exists (2026-12-04):
  On the Jetson Nano (4x Cortex-A57, Python 3.6, ROS 2 Humble), rclpy's Python message deserialization
  and object creation costs ~1.5 ms per message. With PX4 uXRCE-DDS sending vehicle_angular_velocity
  (245 Hz), vehicle_acceleration (100-250 Hz), vehicle_attitude (99 Hz), vehicle_local_position
  (50 Hz), and manual_control_setpoint (25 Hz), Python deserialization alone burned ~175 % of 4 cores
  across px4_imu_to_ros.py (68 %), vio_px4.py (63 %), and obstacle_px4.py (42 %), pushing Nano load
  to 7-10 and VIO -> FC lag to 180-1000+ ms (EKF2_DELAY_MAX = 200 ms).

  Subscribing with raw=True and unpacking fixed-layout CDR bytes via struct.unpack_from is 35-100x
  faster (~0.15 us vs 5-15 us on laptop; proportional on Nano). Every offset is discovered and
  round-trip verified ONCE at startup via rclpy.serialization.serialize_message on a sentinel message,
  so this never depends on hardcoded magic offsets across ROS 2 distros or px4_msgs versions.

Python 3.6-safe; stdlib + rclpy.serialization only.
"""
import math
import struct

_HDR_LE = b"\x00\x01\x00\x00"


def _find_bytes(buf, pat, label):
    idx = buf.find(pat)
    if idx < 0:
        raise RuntimeError("px4_cdr: failed to locate %s in CDR buffer (len=%d)" % (label, len(buf)))
    if buf.find(pat, idx + 1) >= 0:
        raise RuntimeError("px4_cdr: ambiguous offset for %s in CDR buffer" % label)
    return idx


def _find_bool(cls, field, _base_raw=None):
    """Locate a bool field ignoring uninitialized CDR padding bytes by toggling 0/1/0/1."""
    from rclpy.serialization import serialize_message
    m = cls()
    setattr(m, field, False)
    r0a = serialize_message(m)
    setattr(m, field, True)
    r1a = serialize_message(m)
    setattr(m, field, False)
    r0b = serialize_message(m)
    setattr(m, field, True)
    r1b = serialize_message(m)
    diffs = [i for i in range(len(r0a)) if r0a[i] == 0 and r0b[i] == 0 and r1a[i] == 1 and r1b[i] == 1]
    if len(diffs) != 1:
        raise RuntimeError("px4_cdr: failed to locate bool %s (diffs=%s)" % (field, diffs))
    return diffs[0]


def _find_u8(cls, field, _base_raw=None):
    """Locate a uint8 field ignoring uninitialized CDR padding bytes by writing two distinct sentinels."""
    from rclpy.serialization import serialize_message
    m = cls()
    setattr(m, field, 0x5A)
    r1 = serialize_message(m)
    setattr(m, field, 0xA5)
    r2 = serialize_message(m)
    diffs = [i for i in range(len(r1)) if r1[i] == 0x5A and r2[i] == 0xA5]
    if len(diffs) != 1:
        raise RuntimeError("px4_cdr: failed to locate uint8 %s (diffs=%s)" % (field, diffs))
    return diffs[0]


def _check_cdr(raw, min_len, label):
    """Verify CDR_LE encapsulation header and minimum message length before unpacking."""
    if len(raw) < min_len:
        raise ValueError("px4_cdr: truncated %s CDR (%d < %d)" % (label, len(raw), min_len))
    if raw[:4] != _HDR_LE:
        raise ValueError("px4_cdr: non-CDR_LE encapsulation for %s (%r)" % (label, bytes(raw[:4])))


def cloud_count(b):
    """width x height of a serialized (CDR) sensor_msgs/PointCloud2 without decoding points."""
    n_b = len(b)
    if n_b < 16:
        raise ValueError("px4_cdr: truncated PointCloud2 CDR header (%d bytes)" % n_b)
    e = "<" if (b[1] & 1) else ">"
    n = struct.unpack_from(e + "I", b, 12)[0]
    o = 16 + n
    o += (-(o - 4)) % 4  # CDR alignment relative to end of encapsulation header
    if o + 8 > n_b:
        raise ValueError("px4_cdr: truncated PointCloud2 CDR (%d + 8 > %d)" % (o, n_b))
    h, w = struct.unpack_from(e + "II", b, o)
    return h * w


class AngularVelocityParser(object):
    """Fast CDR unpacker for px4_msgs/VehicleAngularVelocity -> (timestamp, timestamp_sample, x, y, z)."""

    def __init__(self, msg_cls):
        from rclpy.serialization import serialize_message
        m = msg_cls()
        m.timestamp = 0x1122334455667788
        m.timestamp_sample = 0x0102030405060708
        m.xyz = [1.25, -2.5, 3.75]
        raw = serialize_message(m)
        if raw[:4] != _HDR_LE:
            raise RuntimeError("px4_cdr: non-CDR_LE encapsulation")
        o_ts = _find_bytes(raw, struct.pack("<Q", m.timestamp), "VAV.timestamp")
        o_tss = _find_bytes(raw, struct.pack("<Q", m.timestamp_sample), "VAV.timestamp_sample")
        o_xyz = _find_bytes(raw, struct.pack("<3f", 1.25, -2.5, 3.75), "VAV.xyz")
        if o_ts != 4 or o_tss != 12 or o_xyz != 20:
            raise RuntimeError("px4_cdr: unexpected VAV layout (%d, %d, %d)" % (o_ts, o_tss, o_xyz))
        self.min_len = len(raw)
        self._st = struct.Struct("<QQ3f")
        assert self.unpack(raw) == (m.timestamp, m.timestamp_sample, 1.25, -2.5, 3.75)

    def unpack(self, raw):
        _check_cdr(raw, self.min_len, "VAV")
        return self._st.unpack_from(raw, 4)


class AccelerationParser(object):
    """Fast CDR unpacker for px4_msgs/VehicleAcceleration -> (timestamp, timestamp_sample, x, y, z)."""

    def __init__(self, msg_cls):
        from rclpy.serialization import serialize_message
        m = msg_cls()
        m.timestamp = 0x1122334455667788
        m.timestamp_sample = 0x0102030405060708
        m.xyz = [0.5, -1.5, -9.75]
        raw = serialize_message(m)
        if raw[:4] != _HDR_LE:
            raise RuntimeError("px4_cdr: non-CDR_LE encapsulation")
        o_ts = _find_bytes(raw, struct.pack("<Q", m.timestamp), "VAC.timestamp")
        o_tss = _find_bytes(raw, struct.pack("<Q", m.timestamp_sample), "VAC.timestamp_sample")
        o_xyz = _find_bytes(raw, struct.pack("<3f", 0.5, -1.5, -9.75), "VAC.xyz")
        if o_ts != 4 or o_tss != 12 or o_xyz != 20:
            raise RuntimeError("px4_cdr: unexpected VAC layout (%d, %d, %d)" % (o_ts, o_tss, o_xyz))
        self.min_len = len(raw)
        self._st = struct.Struct("<QQ3f")
        assert self.unpack(raw) == (m.timestamp, m.timestamp_sample, 0.5, -1.5, -9.75)

    def unpack(self, raw):
        _check_cdr(raw, self.min_len, "VAC")
        return self._st.unpack_from(raw, 4)


class SensorCombinedParser(object):
    """Fast CDR unpacker for px4_msgs/SensorCombined -> (timestamp, gx, gy, gz, ax, ay, az)."""

    def __init__(self, msg_cls):
        from rclpy.serialization import serialize_message
        m = msg_cls()
        m.timestamp = 0x1122334455667788
        m.gyro_rad = [0.125, -0.25, 0.5]
        m.accelerometer_m_s2 = [1.25, -2.5, -9.75]
        raw = serialize_message(m)
        if raw[:4] != _HDR_LE:
            raise RuntimeError("px4_cdr: non-CDR_LE encapsulation")
        self._o_ts = _find_bytes(raw, struct.pack("<Q", m.timestamp), "SC.timestamp")
        self._o_g = _find_bytes(raw, struct.pack("<3f", 0.125, -0.25, 0.5), "SC.gyro")
        self._o_a = _find_bytes(raw, struct.pack("<3f", 1.25, -2.5, -9.75), "SC.acc")
        self.min_len = len(raw)
        self._st_q = struct.Struct("<Q")
        self._st_3f = struct.Struct("<3f")
        assert self.unpack(raw) == (m.timestamp, 0.125, -0.25, 0.5, 1.25, -2.5, -9.75)

    def unpack(self, raw):
        _check_cdr(raw, self.min_len, "SC")
        ts = self._st_q.unpack_from(raw, self._o_ts)[0]
        gx, gy, gz = self._st_3f.unpack_from(raw, self._o_g)
        ax, ay, az = self._st_3f.unpack_from(raw, self._o_a)
        return (ts, gx, gy, gz, ax, ay, az)


class AttitudeParser(object):
    """Fast CDR unpacker for px4_msgs/VehicleAttitude -> (timestamp, timestamp_sample, qw, qx, qy, qz)."""

    def __init__(self, msg_cls):
        from rclpy.serialization import serialize_message
        m = msg_cls()
        m.timestamp = 0x1122334455667788
        m.timestamp_sample = 0x0102030405060708
        m.q = [1.0, 0.25, -0.5, 0.75]
        raw = serialize_message(m)
        if raw[:4] != _HDR_LE:
            raise RuntimeError("px4_cdr: non-CDR_LE encapsulation")
        o_ts = _find_bytes(raw, struct.pack("<Q", m.timestamp), "VATT.timestamp")
        o_tss = _find_bytes(raw, struct.pack("<Q", m.timestamp_sample), "VATT.timestamp_sample")
        o_q = _find_bytes(raw, struct.pack("<4f", 1.0, 0.25, -0.5, 0.75), "VATT.q")
        if o_ts != 4 or o_tss != 12 or o_q != 20:
            raise RuntimeError("px4_cdr: unexpected VATT layout (%d, %d, %d)" % (o_ts, o_tss, o_q))
        self.min_len = len(raw)
        self._st = struct.Struct("<QQ4f")
        assert self.unpack(raw) == (m.timestamp, m.timestamp_sample, 1.0, 0.25, -0.5, 0.75)

    def unpack(self, raw):
        _check_cdr(raw, self.min_len, "VATT")
        return self._st.unpack_from(raw, 4)


class OdometryParser(object):
    """Fast CDR unpacker for px4_msgs/VehicleOdometry -> (timestamp, timestamp_sample, qw, qx, qy, qz, gx, gy, gz).

    VehicleOdometry carries both attitude quaternion q (body FRD -> NED) and bias-corrected body FRD
    angular_velocity at ~98 Hz, letting pos_supervisor replace two subscriptions (vehicle_attitude 98 Hz
    + vehicle_angular_velocity 245 Hz = 343 Hz) with a single 98 Hz subscription.
    """

    def __init__(self, msg_cls):
        from rclpy.serialization import serialize_message
        m = msg_cls()
        m.timestamp = 0x1122334455667788
        m.timestamp_sample = 0x0102030405060708
        m.q = [1.0, 0.25, -0.5, 0.75]
        m.angular_velocity = [0.125, -0.25, 0.5]
        raw = serialize_message(m)
        if raw[:4] != _HDR_LE:
            raise RuntimeError("px4_cdr: non-CDR_LE encapsulation")
        self._o_ts = _find_bytes(raw, struct.pack("<Q", m.timestamp), "VODOM.timestamp")
        self._o_tss = _find_bytes(raw, struct.pack("<Q", m.timestamp_sample), "VODOM.timestamp_sample")
        self._o_q = _find_bytes(raw, struct.pack("<4f", 1.0, 0.25, -0.5, 0.75), "VODOM.q")
        self._o_av = _find_bytes(raw, struct.pack("<3f", 0.125, -0.25, 0.5), "VODOM.angular_velocity")
        self._o_rst = _find_u8(msg_cls, "reset_counter")
        self.min_len = len(raw)
        self._ts_contig = (self._o_tss == self._o_ts + 8)
        self._st_ts = struct.Struct("<QQ")
        self._st_q1 = struct.Struct("<Q")
        self._st_4f = struct.Struct("<4f")
        self._st_3f = struct.Struct("<3f")
        got = self.unpack(raw)
        exp = (m.timestamp, m.timestamp_sample, 1.0, 0.25, -0.5, 0.75, 0.125, -0.25, 0.5)
        assert got == exp, "VODOM verify mismatch: %r != %r" % (got, exp)

    def unpack(self, raw):
        _check_cdr(raw, self.min_len, "VODOM")
        if self._ts_contig:
            ts, tss = self._st_ts.unpack_from(raw, self._o_ts)
        else:
            ts = self._st_q1.unpack_from(raw, self._o_ts)[0]
            tss = self._st_q1.unpack_from(raw, self._o_tss)[0]
        qw, qx, qy, qz = self._st_4f.unpack_from(raw, self._o_q)
        gx, gy, gz = self._st_3f.unpack_from(raw, self._o_av)
        return (ts, tss, qw, qx, qy, qz, gx, gy, gz)

    def reset_counter(self, raw):
        """EKF resets so far (0-255, any kind). Call after unpack(), which checks the message."""
        return raw[self._o_rst]


class LocalPositionParser(object):
    """Fast CDR unpacker for px4_msgs/VehicleLocalPosition.

    Returns tuple:
      (timestamp, timestamp_sample, xy_valid, z_valid, v_xy_valid, v_z_valid,
       x, y, z, xy_rst, vx, vy, vz, vxy_rst, hdg_rst, dist_bottom_valid, dist_bottom)
    """

    def __init__(self, msg_cls):
        from rclpy.serialization import serialize_message
        base = serialize_message(msg_cls())
        if base[:4] != _HDR_LE:
            raise RuntimeError("px4_cdr: non-CDR_LE encapsulation")
        m = msg_cls()
        m.timestamp = 0x1122334455667788
        m.timestamp_sample = 0x0102030405060708
        m.x, m.y, m.z = 11.25, -22.5, -3.75
        m.vx, m.vy, m.vz = 1.25, -2.25, 0.5
        m.dist_bottom = 1.75
        raw = serialize_message(m)
        self._o_ts = _find_bytes(raw, struct.pack("<Q", m.timestamp), "VLP.timestamp")
        self._o_tss = _find_bytes(raw, struct.pack("<Q", m.timestamp_sample), "VLP.timestamp_sample")
        self._o_xyv = _find_bool(msg_cls, "xy_valid", base)
        self._o_zv = _find_bool(msg_cls, "z_valid", base)
        self._o_vxyv = _find_bool(msg_cls, "v_xy_valid", base)
        self._o_vzv = _find_bool(msg_cls, "v_z_valid", base)
        self._o_xyz = _find_bytes(raw, struct.pack("<3f", 11.25, -22.5, -3.75), "VLP.xyz")
        self._o_vxyz = _find_bytes(raw, struct.pack("<3f", 1.25, -2.25, 0.5), "VLP.vxyz")
        self._o_xy_rst = _find_u8(msg_cls, "xy_reset_counter", base)
        self._o_vxy_rst = _find_u8(msg_cls, "vxy_reset_counter", base)
        self._o_hdg_rst = _find_u8(msg_cls, "heading_reset_counter", base)
        self._o_dbv = _find_bool(msg_cls, "dist_bottom_valid", base)
        self._o_db = _find_bytes(raw, struct.pack("<f", 1.75), "VLP.dist_bottom")
        self.min_len = len(raw)
        self._st_ts = struct.Struct("<QQ")
        self._st_3f = struct.Struct("<3f")
        self._st_f = struct.Struct("<f")
        # Round-trip check with all fields populated
        m.xy_valid = True
        m.z_valid = False
        m.v_xy_valid = True
        m.v_z_valid = True
        m.xy_reset_counter = 7
        m.vxy_reset_counter = 9
        m.heading_reset_counter = 11
        m.dist_bottom_valid = True
        raw2 = serialize_message(m)
        got = self.unpack(raw2)
        exp = (m.timestamp, m.timestamp_sample, True, False, True, True,
               11.25, -22.5, -3.75, 7, 1.25, -2.25, 0.5, 9, 11, True, 1.75)
        assert got == exp, "VLP verify mismatch: %r != %r" % (got, exp)

    def unpack(self, raw):
        _check_cdr(raw, self.min_len, "VLP")
        ts, tss = self._st_ts.unpack_from(raw, self._o_ts) if self._o_tss == self._o_ts + 8 else (
            struct.unpack_from("<Q", raw, self._o_ts)[0],
            struct.unpack_from("<Q", raw, self._o_tss)[0],
        )
        x, y, z = self._st_3f.unpack_from(raw, self._o_xyz)
        vx, vy, vz = self._st_3f.unpack_from(raw, self._o_vxyz)
        db = self._st_f.unpack_from(raw, self._o_db)[0]
        return (
            ts, tss,
            bool(raw[self._o_xyv]), bool(raw[self._o_zv]),
            bool(raw[self._o_vxyv]), bool(raw[self._o_vzv]),
            x, y, z, raw[self._o_xy_rst],
            vx, vy, vz, raw[self._o_vxy_rst], raw[self._o_hdg_rst],
            bool(raw[self._o_dbv]), db,
        )


class ManualControlParser(object):
    """Fast CDR unpacker for px4_msgs/ManualControlSetpoint.

    Returns tuple:
      (timestamp, valid, data_source, roll, pitch, yaw, throttle, aux1, aux2, aux3, aux4, aux5, aux6)
    """

    def __init__(self, msg_cls):
        from rclpy.serialization import serialize_message
        base = serialize_message(msg_cls())
        if base[:4] != _HDR_LE:
            raise RuntimeError("px4_cdr: non-CDR_LE encapsulation")
        m = msg_cls()
        m.timestamp = 0x1122334455667788
        m.roll, m.pitch, m.yaw, m.throttle = 0.125, -0.25, 0.375, -0.5
        m.aux1, m.aux2, m.aux3, m.aux4, m.aux5, m.aux6 = 0.1, 0.2, 0.3, 0.4, 0.5, 0.6
        raw = serialize_message(m)
        self._o_ts = _find_bytes(raw, struct.pack("<Q", m.timestamp), "MC.timestamp")
        self._o_val = _find_bool(msg_cls, "valid", base)
        self._o_src = _find_u8(msg_cls, "data_source", base)
        self._o_sticks = _find_bytes(raw, struct.pack("<4f", 0.125, -0.25, 0.375, -0.5), "MC.sticks")
        self._o_aux = _find_bytes(raw, struct.pack("<6f", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6), "MC.aux")
        self.min_len = len(raw)
        self._st_q = struct.Struct("<Q")
        self._st_4f = struct.Struct("<4f")
        self._st_6f = struct.Struct("<6f")
        m.valid = True
        m.data_source = 1
        raw2 = serialize_message(m)
        got = self.unpack(raw2)
        assert got[0] == m.timestamp and got[1] is True and got[2] == 1
        assert abs(got[3] - 0.125) < 1e-6 and abs(got[6] + 0.5) < 1e-6 and abs(got[12] - 0.6) < 1e-6

    def unpack(self, raw):
        _check_cdr(raw, self.min_len, "MC")
        ts = self._st_q.unpack_from(raw, self._o_ts)[0]
        r, p, y, th = self._st_4f.unpack_from(raw, self._o_sticks)
        a1, a2, a3, a4, a5, a6 = self._st_6f.unpack_from(raw, self._o_aux)
        return (ts, bool(raw[self._o_val]), raw[self._o_src], r, p, y, th, a1, a2, a3, a4, a5, a6)


class ImuPacker(object):
    """Zero-allocation CDR packer for sensor_msgs/Imu with fixed frame_id and orientation_covariance[0]=-1.

    Uses rclpy.serialization.serialize_message once to build a template buffer and verify exact field
    offsets, then packs each sample with 3 struct.pack_into calls -> bytes for pub.publish(raw).
    """

    def __init__(self, frame_id="base_link"):
        from rclpy.serialization import deserialize_message, serialize_message
        from sensor_msgs.msg import Imu
        m = Imu()
        m.header.stamp.sec = 1700000123
        m.header.stamp.nanosec = 456789000
        m.header.frame_id = frame_id
        m.orientation_covariance[0] = -1.0
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = 0.125, -0.25, 0.5
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = 1.25, -2.5, 9.75
        raw = serialize_message(m)
        if raw[:4] != _HDR_LE:
            raise RuntimeError("px4_cdr: non-CDR_LE encapsulation for Imu")
        self._o_stamp = _find_bytes(raw, struct.pack("<iI", 1700000123, 456789000), "Imu.stamp")
        self._o_gyro = _find_bytes(raw, struct.pack("<3d", 0.125, -0.25, 0.5), "Imu.gyro")
        self._o_acc = _find_bytes(raw, struct.pack("<3d", 1.25, -2.5, 9.75), "Imu.acc")
        self._buf = bytearray(raw)
        self._st_stamp = struct.Struct("<iI")
        self._st_3d = struct.Struct("<3d")
        # Round-trip verify
        packed = self.pack(1700000999, 123000000, -0.5, 0.25, -0.125, 0.5, -1.5, 9.81)
        chk = deserialize_message(packed, Imu)
        assert chk.header.stamp.sec == 1700000999 and chk.header.stamp.nanosec == 123000000
        assert chk.header.frame_id == frame_id and chk.orientation_covariance[0] == -1.0
        assert math.isclose(chk.angular_velocity.x, -0.5) and math.isclose(chk.linear_acceleration.z, 9.81)

    def pack(self, sec, nanosec, gx, gy, gz, ax, ay, az):
        self._st_stamp.pack_into(self._buf, self._o_stamp, sec, nanosec)
        self._st_3d.pack_into(self._buf, self._o_gyro, gx, gy, gz)
        self._st_3d.pack_into(self._buf, self._o_acc, ax, ay, az)
        return bytes(self._buf)


class PolledSubs(object):
    """Receive high-rate topics without one rclpy executor wake-up per message.

    Why (measured on the Nano 2026-12-12, VIO stack running, load 6.8-8.5): rclpy's Python executor costs
    1.82 ms CPU per delivered message before the callback does anything, even with raw=True and an early
    return. vehicle_attitude + vehicle_local_position (50 Hz each) cost 17.2 % of a core that way; the same
    two topics drained by one 25 Hz timer cost 6.9 % (10 Hz: 3.4 %) with no message lost (1464 vs 1417 in
    15 s). pos_supervisor.py and obstacle_px4.py each took both topics, plus status, RC, VIO and feature
    topics, through the executor.

    How: the subscriptions live on a second node that is never added to an executor, so DDS queues the
    messages (KEEP_LAST, depth >= `depth`) and nothing wakes Python. drain(), called from one timer on the
    spun node, takes everything queued on every subscription and calls the callbacks in source-time order.
    While a callback runs, now() gives that message's DDS source timestamp: the writer's send time (the
    uXRCE-DDS agent or another node on this Jetson, same CLOCK_REALTIME as ROS time without /clock), so
    the times callbacks stamp on data stay per-message instead of all reading the drain time. CycloneDDS
    on Humble leaves received_timestamp at 0, hence the source time. Not for --sim (/clock time).
    """

    def __init__(self, node, depth=10):
        import threading
        import rclpy
        self._threading = threading
        self._rx = rclpy.create_node(node.get_name() + "_rx")
        self._depth = max(1, int(depth))
        self._subs = []
        self._active = set()
        self._t = None
        self._tid = None
        self.n_msgs = 0
        self.n_errors = 0

    def _qos(self, qos, keep_all):
        from rclpy.qos import HistoryPolicy, QoSProfile
        if isinstance(qos, int):
            qos = QoSProfile(depth=qos)
        depth = max(int(qos.depth), self._depth) if keep_all else 1
        return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=depth, reliability=qos.reliability,
                          durability=qos.durability)

    def subscribe(self, msg_type, topic, cb, qos, raw=False, keep_all=True):
        """keep_all=False keeps only the newest message per drain (callbacks that decimate anyway)."""
        q = self._qos(qos, keep_all)
        sub = self._rx.create_subscription(msg_type, topic, lambda _m: None, q, raw=raw)
        cap = max(4 * self._depth, 4 * int(q.depth))
        self._subs.append((sub, cb, bool(keep_all), cap))
        self._active.add(id(sub))
        return sub

    def destroy(self, sub):
        self._active.discard(id(sub))
        self._subs = [sc for sc in self._subs if sc[0] is not sub]
        self._rx.destroy_subscription(sub)

    def now(self):
        """Source time (s) of the message being dispatched on this thread, else None."""
        if self._t is not None and self._tid == self._threading.get_ident():
            return self._t
        return None

    def drain(self):
        if not self._subs:
            return 0
        got = []
        for k, (sub, cb, keep_all, cap) in enumerate(list(self._subs)):
            if id(sub) not in self._active:
                continue
            latest = None
            for _ in range(cap):
                with sub.handle:
                    r = sub.handle.take_message(sub.msg_type, sub.raw)
                if r is None:
                    break
                ts = r[1].get("source_timestamp", 0) if isinstance(r[1], dict) else 0
                if keep_all:
                    got.append((ts, k, len(got), sub, cb, r[0]))
                else:
                    latest = (ts, k, len(got), sub, cb, r[0])
            if latest is not None:
                got.append(latest)
        got.sort(key=lambda g: (g[0], g[1], g[2]))
        delivered = 0
        prev_t, prev_tid = self._t, self._tid
        self._tid = self._threading.get_ident()
        try:
            for ts, _k, _i, sub, cb, m in got:
                if id(sub) not in self._active:
                    continue
                self._t = ts * 1e-9 if ts > 0 else None
                try:
                    cb(m)
                    delivered += 1
                except Exception as e:      # one bad message must not cost the others, but say so
                    self.n_errors += 1
                    if self.n_errors in (1, 100, 1000, 10000):
                        print("PolledSubs: callback error %d on %s: %r"
                              % (self.n_errors, getattr(sub, "topic_name", "?"), e), flush=True)
        finally:
            self._t, self._tid = prev_t, prev_tid
        self.n_msgs += delivered
        return delivered

    def close(self):
        self._active.clear()
        self._subs = []
        self._rx.destroy_node()


class LeanLoop(object):
    """Timers without the rclpy executor: `loop.create_timer(period, cb)` then `loop.spin()`.

    Why: once every subscription is a PolledSubs, all that rclpy.spin(node) still does is run a few timers,
    and it rebuilds its wait set in Python for each one. On the Nano that was 1.6-1.8 ms CPU per wake-up:
    45 % of obstacle_px4.py, 58 % of offboard_node.py and vio_view.py, 20 % of pos_supervisor.py
    (profiles of 2026-12-20). A sleep and a list of due times do the same job.

    Same behaviour as an rclpy timer: first call one period after the start, a late timer runs once and then
    keeps its old grid (no burst to catch up), and an exception in a callback ends spin(). Timers run on
    CLOCK_MONOTONIC, so a clock step does not stop or hurry them. Everything runs on the calling thread.
    The node is never spun: its parameter services do not answer. Not for --sim (/clock needs the executor).
    """

    SLACK = 0.001           # s: a timer due this soon runs now instead of costing one more wake-up

    def __init__(self, node):
        self._node = node
        self._timers = []
        self._stop = False
        self.n_wakes = 0

    def create_timer(self, period, cb, clock=None):         # clock: accepted so that a node can stand in for the loop
        t = [None, max(1e-3, float(period)), cb]
        self._timers.append(t)
        return t

    def destroy_timer(self, t):
        self._timers = [x for x in self._timers if x is not t]

    def stop(self):
        self._stop = True

    def step(self, now):
        """Run what is due at `now`. Returns the next due time (None: no timers)."""
        for t in list(self._timers):
            if t[0] is None:
                t[0] = now + t[1]
            elif t[0] <= now + self.SLACK:
                late = max(0.0, now - t[0])
                t[0] += t[1] * (1.0 + late // t[1])
                t[2]()
        return min([t[0] for t in self._timers if t[0] is not None] or [None])

    def spin(self):
        import time
        ok = self._node.context.ok
        while ok() and not self._stop:
            self.n_wakes += 1
            nxt = self.step(time.monotonic())
            d = (nxt - time.monotonic()) if nxt is not None else 0.1
            if d > 0.0:
                time.sleep(min(d, 0.1))         # 0.1 s: how long a shutdown can go unnoticed
