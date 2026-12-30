#!/usr/bin/env python3
"""YDLIDAR S2 Pro on the Jetson Nano 40-pin header -> sensor_msgs/LaserScan on /scan.

Wiring (lidar 4-pin connector: V5.0, TX, GND, M-C; it has no RX, takes no commands and
streams as soon as its motor turns):
  V5.0 -> 5 V (pin 2/4, ~300 mA at start-up)   GND -> GND
  TX   -> pin 10 (UART1 RX, /dev/ttyTHS1, 3.3 V, 115200 8N1)
  M-C  -> pin 33 (PWM2, /sys/class/pwm/pwmchip0/pwm2; needs real/jetson/setup_lidar_pins.sh)

Protocol: packets "AA 55 CT LSN FSA FSA LSA LSA CS CS" then LSN samples of 2 bytes (distance
mm = word >> 2) or 3 bytes (intensity, then the distance word: this S2 Pro); the checksum tells
which. CT bit 0 marks the first packet of a revolution. Angles are (FSA >> 1) / 64 degrees,
clockwise seen from above, interpolated up to LSA, plus the triangulation correction from the
YDLIDAR SDK.

Motor (M-C). Default: M-C held high (duty 100, scan_hz 0): ~6 Hz, ~330 points per turn.
Fast option: -p duty:=50 (with pwm_hz 100): ~18.5 Hz but only ~70 points per turn.
Measured on the Jetson (Nov 16), M-C straight from the header pin (no buffer): only two speeds.
Steady high = ~6 Hz; anything else (steady low, or PWM at any duty 2-99.6 %, 100 Hz-25 kHz) =
~16-18.6 Hz, so scan_hz control cannot reach 10 Hz. (The ESP32 in lidar.cpp got 30 % = 6 Hz,
80 % = 17 Hz from the same lidar.) The data is clean at both speeds once the lidar has a direct
GND wire to the Jetson (pin 9) twisted with TX. A real buffer on M-C is needed for 10 Hz.
With scan_hz > 0 the node first measures which way M-C works (1.5 s at 30 %, 1.5 s at 80 %),
then integral feedback holds scan_hz. If M-C changes nothing the node says so.

Output (frame_id "laser", REP 103: x forward = the lidar's 0 degree mark, y left, angles
counter-clockwise): one LaserScan per revolution, `bins` equal steps from -pi, the nearest echo
per step, +inf where there was no echo, nan where nothing was measured (a lost packet, or an echo
nearer than range_min: something on the lens). Stamped at the revolution's first packet;
time_increment is 0 (the lidar turns clockwise, so ranges are not in time order).
A static transform parent_frame -> laser is published from the mount_* parameters.

Parameters (ros2 run ... --ros-args -p name:=value):
  port /dev/ttyTHS1   frame_id laser   parent_frame base_link ('' = no TF)
  bins 360   range_min 0.10   range_max 8.0   angle_correction true
  scan_hz 0 (0 = no feedback: hold duty; 10 = closed loop)   duty 100 (fixed / start duty, %; 50 = ~18.5 Hz)
  pwm_chip 0   pwm_channel 2 (pin 33; 0 = pin 32; -1 = no motor control)   pwm_hz 100
  mount_x/y/z (m), mount_yaw (deg, the lidar's 0 mark from the drone's front, counter-clockwise),
  upside_down false (lidar mounted top down: mirrored scan, done in the TF as roll = pi)

Run in the container:  ~/drone_ws/run.sh python3 /scripts/ydlidar_s2.py
"""
import errno
import json
import math
import os
import select
import termios
import threading
import time
import traceback

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster


LINK_DIR = "/dev/shm/drone_vio"      # .lidar_link.json, read by bench_ctl.py


def open_serial(path, baud=115200):
    """Raw 8N1, no flow control. The port comes up 7-bit after boot (getty leftovers), which
    drops the top bit of every byte (AA 55 arrives as 2A 55), so every flag is set here."""
    fd = os.open(path, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        speed = getattr(termios, "B%d" % baud)
        attr = termios.tcgetattr(fd)
        attr[0] = 0                                                          # iflag: no strip/translate
        attr[1] = 0                                                          # oflag
        attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL               # cflag: 8N1, no RTS/CTS
        attr[3] = 0                                                          # lflag: raw
        attr[4] = attr[5] = speed
        attr[6][termios.VMIN] = 0
        attr[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, attr)
        termios.tcflush(fd, termios.TCIFLUSH)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return fd


class Pwm:
    """Sysfs PWM (root in the privileged container). duty in percent."""

    def __init__(self, chip, channel, hz):
        hz_f = float(hz)
        if not math.isfinite(hz_f) or hz_f <= 0.0:
            raise ValueError("PWM frequency must be finite and > 0 (got %r)" % (hz,))
        base = "/sys/class/pwm/pwmchip%d" % chip
        self.dir = "%s/pwm%d" % (base, channel)
        if not os.path.isdir(self.dir):
            self._w(base + "/export", channel)
            for _ in range(50):                      # udev creates the files a moment later
                if os.path.exists(self.dir + "/enable"):
                    break
                time.sleep(0.02)
        self.period = max(1, int(round(1e9 / hz_f)))
        # A freshly exported channel has period 0, and the Tegra driver then rejects every write
        # but the period (EINVAL), "enable 0" included. duty <= period at every step.
        with open(self.dir + "/enable") as f:
            if f.read().strip() == "1":
                self._w(self.dir + "/enable", 0)
        with open(self.dir + "/duty_cycle") as f:
            if int(f.read()) > self.period:
                self._w(self.dir + "/duty_cycle", 0)
        self._w(self.dir + "/period", self.period)
        self._w(self.dir + "/duty_cycle", 0)
        self._w(self.dir + "/enable", 1)
        self.duty = 0.0

    @staticmethod
    def _w(path, value):
        with open(path, "w") as f:
            f.write(str(value))

    def set(self, pct):
        if not isinstance(pct, (int, float)) or not math.isfinite(pct):
            return
        self.duty = min(max(float(pct), 0.0), 100.0)
        self._w(self.dir + "/duty_cycle", int(round(self.period * self.duty / 100.0)))

    def off(self):
        self._w(self.dir + "/enable", 0)


class YdlidarS2(Node):
    def __init__(self):
        super().__init__("ydlidar_s2")
        any_type = ParameterDescriptor(dynamic_typing=True)   # "scan_hz:=8" or "8.0" both work

        def p(name, default):
            return self.declare_parameter(name, default, any_type)

        self.port = p("port", "/dev/ttyTHS1").value
        self.frame = p("frame_id", "laser").value
        parent = p("parent_frame", "base_link").value
        self.nbins = max(1, int(p("bins", 360).value))
        self.rmin = float(p("range_min", 0.10).value)
        if not math.isfinite(self.rmin) or self.rmin < 0.0:
            self.rmin = 0.10
        self.rmax = float(p("range_max", 8.0).value)
        if not math.isfinite(self.rmax) or self.rmax <= self.rmin:
            self.rmax = max(8.0, self.rmin + 1.0)
        self.corr = bool(p("angle_correction", True).value)
        self.target_hz = float(p("scan_hz", 0.0).value)
        self.base_duty = float(p("duty", 100.0).value)
        chip = int(p("pwm_chip", 0).value)
        chan = int(p("pwm_channel", 2).value)
        pwm_hz = float(p("pwm_hz", 100).value)
        mount = [float(p(k, 0.0).value) for k in ("mount_x", "mount_y", "mount_z", "mount_yaw")]
        flip = bool(p("upside_down", False).value)

        self.pub = self.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        if parent:
            self.tf = StaticTransformBroadcaster(self)
            self.tf.sendTransform(self._mount_tf(parent, mount, flip))

        self.pwm = None
        if chan >= 0:
            try:
                self.pwm = Pwm(chip, chan, pwm_hz)
                self.pwm.set(30.0 if self.target_hz > 0 else self.base_duty)   # probe step 1 / fixed
            except OSError as e:
                self.get_logger().warn("no motor control on pwmchip%d/pwm%d (%s): the lidar "
                                       "keeps its own speed" % (chip, chan, e))
        self.probe = 0 if self.pwm and self.target_hz > 0 else 2   # M-C measurement step, 2 = done
        self.probe_at = None
        self.probe_hz = [0.0, 0.0]
        self.mc_dir = -1                              # measured here: M-C high = slow end
        self.mc_works = self.pwm is not None

        self.fmt = 0                                  # bytes per sample once known
        self.fmt_seen = [0, 0]
        self.bad_streak = 0
        self.buf = bytearray()
        self.rev_hz = 0.0
        self.rev_t = None                             # monotonic time of the last revolution start
        self.rev_stamp = None
        self.n_pkt = self.n_bad = self.n_rev = 0
        self.link = [(0, 0)]                          # (packets, bad) once a second, the last 5 s
        self.link_max = 0.0                           # worst share of bad packets since the start
        self.pts_rev = 0
        self.last_pkt = time.monotonic()
        self._new_rev()

        self._fd_lock = threading.Lock()
        self.fd = open_serial(self.port)
        self.get_logger().info("reading %s, publishing /scan (%d bins, frame %s)"
                               % (self.port, self.nbins, self.frame))
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        self.create_timer(10.0, self._status)
        self.create_timer(1.0, self._link_state)

    def _mount_tf(self, parent, mount, flip):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = parent
        t.child_frame_id = self.frame
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = mount[:3]
        yaw, roll = math.radians(mount[3]), math.pi if flip else 0.0
        cy, sy, cr, sr = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(roll / 2), math.sin(roll / 2)
        r = t.transform.rotation                      # q = yaw(z) * roll(x)
        r.w, r.x, r.y, r.z = cy * cr, cy * sr, sy * sr, sy * cr
        return t

    # ------------------------------------------------------------------ serial + packets
    def _close_fd(self):
        with self._fd_lock:
            fd = self.fd
            self.fd = -1
        if fd is not None and fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    def _reader(self):
        reopen_backoff = 0.25
        while self.running and rclpy.ok():
            with self._fd_lock:
                fd = self.fd
            if fd is None or fd < 0:
                time.sleep(reopen_backoff)
                if not (self.running and rclpy.ok()):
                    break
                try:
                    new_fd = open_serial(self.port)
                    with self._fd_lock:
                        if self.running:
                            self.fd = new_fd
                            new_fd = -1
                    if new_fd >= 0:
                        try:
                            os.close(new_fd)
                        except OSError:
                            pass
                        break
                    self.buf.clear()
                    self.rev_t = None
                    reopen_backoff = 0.25
                    self.get_logger().info("reopened %s" % self.port)
                except OSError as e:
                    self.get_logger().warn("cannot reopen %s (%s)" % (self.port, e), throttle_duration_sec=10.0)
                    reopen_backoff = min(reopen_backoff * 1.5, 2.0)
                continue
            try:
                r, _, _ = select.select([fd], [], [], 0.05)
            except (OSError, ValueError) as e:
                if getattr(e, "errno", None) == errno.EINTR:
                    continue
                self.get_logger().warn("serial select error on %s (%s): reopening" % (self.port, e),
                                       throttle_duration_sec=10.0)
                self._close_fd()
                self.buf.clear()
                self.rev_t = None
                continue
            now = time.monotonic()
            if now < self.last_pkt:
                self.last_pkt = now
            if r:
                try:
                    data = os.read(fd, 4096)
                except BlockingIOError:
                    data = None
                except OSError as e:
                    if e.errno == errno.EINTR:
                        continue
                    self.get_logger().warn("serial read error on %s (%s): reopening" % (self.port, e),
                                           throttle_duration_sec=10.0)
                    self._close_fd()
                    self.buf.clear()
                    self.rev_t = None
                    continue
                if data == b"":
                    # EOF / hangup: select() returns readable immediately -> close + reopen with backoff
                    self.get_logger().warn("serial EOF/disconnect on %s: reopening" % self.port,
                                           throttle_duration_sec=10.0)
                    self._close_fd()
                    self.buf.clear()
                    self.rev_t = None
                    continue
                if data:
                    self.buf += data
                    if len(self.buf) > 65536:
                        del self.buf[:-4096]
                    try:
                        self._parse(now)
                    except Exception:
                        if not rclpy.ok():           # Ctrl-C: context gone mid-publish
                            return
                        # going on is better than a dead thread in a live node: nothing would restart that
                        self.get_logger().error("packet handling failed: %s" % traceback.format_exc()[-400:],
                                                throttle_duration_sec=10.0)
                        self.buf.clear()
            if now - self.last_pkt > 2.0:
                self.get_logger().warn("no packets for 2 s on %s (lidar TX -> pin 10, 5 V, GND?)"
                                       % self.port, throttle_duration_sec=30.0)
                self.rev_t = None

    def _checksum_ok(self, b, lsn, per):
        if lsn <= 0 or per not in (2, 3) or len(b) < 10 + per * lsn:
            return False
        h = np.frombuffer(bytes(b[0:8]), dtype="<u2")
        cs = int(np.bitwise_xor.reduce(h))
        s = np.frombuffer(bytes(b[10:10 + per * lsn]), dtype=np.uint8).reshape(lsn, per)
        if per == 2:
            words = s[:, 0].astype(np.uint16) | (s[:, 1].astype(np.uint16) << 8)
        else:                                         # intensity byte, then the distance word
            words = s[:, 0].astype(np.uint16) ^ (s[:, 1].astype(np.uint16) | (s[:, 2].astype(np.uint16) << 8))
        cs ^= int(np.bitwise_xor.reduce(words))
        return cs == (b[8] | b[9] << 8)

    def _parse(self, now):
        b = self.buf
        while True:
            i = b.find(b"\xaa\x55")
            if i < 0:
                del b[:max(len(b) - 1, 0)]
                return
            if i:
                del b[:i]
            if len(b) < 10:
                return
            lsn = b[3]
            if lsn == 0 or lsn > 80 or not (b[4] & 1) or not (b[6] & 1):
                self.n_bad += 1
                del b[:2]
                continue
            n2, n3 = 10 + 2 * lsn, 10 + 3 * lsn
            if self.fmt == 0:
                # Auto-detect 2-byte vs 3-byte samples: all-zero packets (e.g. LSN=1 rev start)
                # pass BOTH XOR checksums, so verify the next packet's AA 55 header at n3 vs n2.
                if len(b) < n3 + 2:
                    return
                ok3 = (b[n3:n3 + 2] == b"\xaa\x55") and self._checksum_ok(b, lsn, 3)
                ok2 = (b[n2:n2 + 2] == b"\xaa\x55") and self._checksum_ok(b, lsn, 2)
                if ok3 and not ok2:
                    self._packet(b[:n3], 3, now)
                    del b[:n3]
                    continue
                if ok2 and not ok3:
                    self._packet(b[:n2], 2, now)
                    del b[:n2]
                    continue
                if ok3:
                    self._packet(b[:n3], 3, now)
                    del b[:n3]
                    continue
                self.n_bad += 1
                del b[:2]
                continue
            n = n3 if self.fmt == 3 else n2
            if len(b) < n:
                return
            if self._checksum_ok(b, lsn, self.fmt):
                self.bad_streak = 0
                self._packet(b[:n], self.fmt, now)
                del b[:n]
            else:
                self.n_bad += 1
                self.bad_streak += 1
                if self.bad_streak >= 60:
                    self.get_logger().warn("60 bad packets in a row (%d-byte mode): re-detecting sample format" % self.fmt)
                    self.fmt = 0
                    self.fmt_seen = [0, 0]
                    self.bad_streak = 0
                del b[:2]

    def _packet(self, b, per, now):
        if not self.fmt:
            self.fmt_seen[per == 3] += 1
            if self.fmt_seen[per == 3] >= 20:
                self.fmt = per
                self.get_logger().info("%d-byte samples%s" % (per, " (with intensity)" if per == 3 else ""))
        self.n_pkt += 1
        self.last_pkt = now
        if b[2] & 1:                                  # first packet of a revolution
            if self.rev_t is not None:
                dt = now - self.rev_t
                if 0.03 < dt < 1.0:
                    self.rev_hz = 0.7 * self.rev_hz + 0.3 / dt if self.rev_hz > 0 else 1.0 / dt
                    self._publish(dt)
                    self._motor(dt, now)
            self.rev_t = now
            self.rev_stamp = self.get_clock().now()
            self.n_rev += 1
            self._new_rev()
        self._add(b, per)

    def _add(self, b, per):
        lsn = b[3]
        if lsn <= 0 or len(b) < 10 + per * lsn:
            self.n_bad += 1
            return
        a0 = ((b[4] | b[5] << 8) >> 1) / 64.0
        a1 = ((b[6] | b[7] << 8) >> 1) / 64.0
        if a0 >= 360.0 or a1 >= 360.0:
            self.n_bad += 1
            return
        span = a1 - a0
        if span < 0:
            span += 360.0
        if lsn > 1 and (span > 270.0 or span > max(45.0, lsn * 8.0)):
            # Backward angle jitter (e.g. a0=100.05, a1=100.00 -> span=359.95 deg) or corrupt header
            # would otherwise spray samples across 360 deg as phantom obstacles.
            self.n_bad += 1
            return
        s = np.frombuffer(bytes(b[10:10 + per * lsn]), dtype=np.uint8).reshape(lsn, per)
        off = per - 2
        d = ((s[:, off].astype(np.uint16) | (s[:, off + 1].astype(np.uint16) << 8)) >> 2).astype(np.float64)
        inten = s[:, 0].astype(np.float32) if per == 3 else np.zeros(lsn, np.float32)
        a = a0 + span * np.arange(lsn) / (lsn - 1) if lsn > 1 else np.full(1, a0)
        no_echo = d == 0
        if self.corr:
            df = np.where(no_echo, 1e9, d)            # no echo = far away
            a = a + np.degrees(np.arctan(21.8 * (155.3 - df) / (155.3 * df)))
        r = d * 0.001
        # Clockwise lidar degrees -> counter-clockwise radians, 0 = the lidar's front mark.
        ang = -np.radians(a)
        k = np.round((ang + math.pi) / self.inc).astype(np.int64) % self.nbins
        # inf = measured, no echo. nan = not measured: a lost packet, or something nearer than range_min on the lens
        far = k[no_echo]
        self.ranges[far[np.isnan(self.ranges[far])]] = np.inf
        keep = r >= max(self.rmin, 1e-6)
        r, k, inten = r[keep], k[keep], inten[keep]
        self.pts_rev += len(r)
        for kk, rr, ii in zip(k, r, inten):           # <= 80 per packet
            if not (self.ranges[kk] <= rr):           # also true for nan
                self.ranges[kk] = rr
                self.inten[kk] = ii

    def _new_rev(self):
        self.inc = 2 * math.pi / self.nbins
        self.ranges = np.full(self.nbins, np.nan, np.float32)
        self.inten = np.zeros(self.nbins, np.float32)
        self.pts_last = self.pts_rev
        self.pts_rev = 0

    def _publish(self, dt):
        if self.rev_stamp is None:
            return
        m = LaserScan()
        m.header.stamp = self.rev_stamp.to_msg()
        m.header.frame_id = self.frame
        m.angle_min = -math.pi
        m.angle_increment = self.inc
        m.angle_max = -math.pi + (self.nbins - 1) * self.inc
        m.time_increment = 0.0
        m.scan_time = dt
        m.range_min = self.rmin
        m.range_max = self.rmax
        m.ranges = self.ranges.tolist()
        m.intensities = self.inten.tolist()
        self.pub.publish(m)

    # ------------------------------------------------------------------ motor (M-C)
    def _pwm_set(self, pct):
        try:
            self.pwm.set(pct)
        except OSError as e:
            self.get_logger().warn("PWM motor write failed (%s): continuing without motor control" % e,
                                   throttle_duration_sec=30.0)

    def _motor(self, dt, now):
        if self.pwm is None:
            return
        if self.probe < 2:
            if self.probe_at is None:
                self.probe_at = now
                self._pwm_set(80.0 if self.probe else 30.0)
                return
            if now < self.probe_at:
                self.probe_at = now
            if now - self.probe_at < 1.5:
                return
            self.probe_hz[self.probe] = self.rev_hz
            self.probe += 1
            self.probe_at = None
            if self.probe < 2:
                return
            d = self.probe_hz[1] - self.probe_hz[0]
            self.mc_works = abs(d) > 0.5
            if self.mc_works:
                self.mc_dir = 1 if d > 0 else -1
            self.get_logger().info(
                "M-C 30 %% -> %.1f Hz, 80 %% -> %.1f Hz: %s" % (
                    self.probe_hz[0], self.probe_hz[1],
                    "more duty = faster" if self.mc_works and self.mc_dir > 0 else
                    "more duty = slower" if self.mc_works else
                    "no effect: is pin 33 set to pwm2 (real/jetson/setup_lidar_pins.sh)?"))
            self._pwm_set(self.base_duty)
            return
        if self.target_hz <= 0 or not self.mc_works:
            return
        self._pwm_set(self.pwm.duty + self.mc_dir * 4.0 * (self.target_hz - self.rev_hz) * min(dt, 0.5))

    def _link_state(self):
        """Share of damaged packets over 5 s for the console and the checks. On 2026-12-24 a loose wire damaged up to 94 % of them
        in the air and none on the ground, and nothing said so. Never lets a full or missing /dev/shm stop the lidar."""
        self.link = self.link[-5:] + [(self.n_pkt, self.n_bad)]
        good, bad = (b - a for a, b in zip(self.link[0], self.link[-1]))
        pct = 100.0 * bad / (good + bad) if good + bad >= 50 else (100.0 if bad > 5 else 0.0)
        self.link_max = max(self.link_max, pct)
        try:
            if os.path.isdir(LINK_DIR):
                tmp = os.path.join(LINK_DIR, ".lidar_link.tmp")
                with open(tmp, "w") as f:
                    f.write(json.dumps({"t": time.time(), "bad_pct": round(pct, 1), "max_pct": round(self.link_max, 1),
                                        "packets": self.n_pkt, "bad": self.n_bad}))
                os.replace(tmp, os.path.join(LINK_DIR, ".lidar_link.json"))
        except OSError:
            pass

    def _status(self):
        self.get_logger().info(
            "%.1f Hz, %d pts/rev, %d packets, %d bad, motor %s" % (
                self.rev_hz if self.rev_t is not None else 0.0, self.pts_last if self.rev_t is not None else 0, self.n_pkt, self.n_bad,
                "%.0f %%" % self.pwm.duty if self.pwm else "not controlled"))

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        if self.pwm:                                  # park at the slow end
            try:
                if self.mc_dir > 0:
                    self.pwm.set(0.0)
                    self.pwm.off()                    # disabled output = low
                else:
                    self.pwm.set(100.0)               # stays enabled: steady high
            except OSError:
                pass
        self._close_fd()


def main():
    rclpy.init()
    node = YdlidarS2()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
