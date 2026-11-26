#!/usr/bin/env python3
"""The 2026 UAV contest course, point to point, flown by the real stack in the sim.

docs/competition-p2p.md has the task, the course and the scores. The loop is sim/ap/run_test.py's
(ArduCopter 4.8 SITL + EKF3 on VIO + flow + rangefinder, real OpenVINS, vio_mavlink.Bridge), with:
  - the 3.0 kg drone (sim/models/ap_drone3kg, airframe rewritten here in make_models()): 16 N per
    motor at 1000 rad/s, 30 cm motor square, ~40 ms motor lag;
  - the course world (sim/ap/course.py): buildings, two gates, a tunnel, pads with ArUco markers;
  - wind: mean wind + gusts + body drag + fans at the gates / tunnel (sim/ap/gust_plugin);
  - a mission node (this file) that keeps a world <- EKF transform (x, y, yaw), corrects it from
    ArUco fixes (belly camera) and lidar scan matching against the known course, and flies a
    path by streaming position + velocity targets in GUIDED. The FC's EKF is never touched.

  python3 sim/ap/p2p_test.py --task t4 --anchors both --depth-anchor --vio-realign   (recommended)
         [--speed 1.0] [--wind 3 --wind-dir 90] [--fans] [--vib-acc 0.5 --vib-gyr 0.05]
         [--imu-delay 0.015] [--mass 4.0] [--mid-markers] [--cam-pitch 90 --exposure 0.002]
         [--task t6 --fast --speed 3 --speed-open 4 --a-lat 2.5 --flow-max 4] [--flow-scale 1 1]
         [--ir-fps 30] [--ov-config sim/openvins_fc_bench] [--tag name] [--instance 0] [--out logs/p2p]

Tasks (world (x, y), docs/competition-p2p.md): t1 hover over the start and land on it; t2 start ->
box -> start; t3 start -> box -> delivery pad (straight, 91 m); t4 start -> box -> slalom -> gate 1
-> gate 2 -> tunnel -> delivery pad; t5 t4 + hover low over the pad + back to the start; t6 three
deliveries (t5 x 3 with pick-up hovers), the contest's timed round. The way back is a straight
line (the rules ask for the buildings, gates and tunnel on the way out only; the line pad -> start
passes >= 2.4 m from the buildings and gate 2); --return-course flies the course backwards
instead (what every T5 / T6 run before 2026-11-24 did).
Anchors: none (only where the drone was placed at boot), aruco, lidar, both.

Defaults and why:
  --speed 1.0      m/s along the path; the sim's earlier go-to tests were at 1 m/s
  --gust 0.5       N 1-sigma random force (the 0.5 m/s2 turbulence of earlier runs on 1.5 kg -> 0.17 on 3 kg)
  --drag 0.03      N/(m/s)^2, frontal area ~0.05 m^2 x Cd ~1
  --fans           6 m/s cross / head wind in boxes around the gates and the tunnel
  --aruco-lat 0.06 s from exposure to a fix (detection on the Jetson at 1280x720)
  --lag 0.08       s VIO pose lag (the Nano), VISO_DELAY_MS set to match
  lidar skew       on: each beam is taken at its own time over the 167 ms turn (--no-skew), and
                   the matcher places each point with the EKF pose at that time (--no-deskew)
  placement        the drone is put on the start H within 5 cm and 2 deg (seeded noise)
  --k-aruco 0.15   per fix (10 Hz), heading a third, capped at 0.05 m / 0.2 deg per fix: the
                   correction moves the FC's target, and 0.5 uncapped made the drone swing until
                   it crashed (2026-11-21). 8 rejected fixes that agree re-lock the transform.
  --k-lidar 0.3    per scan, capped at 0.1 m
  --depth-anchor   D430 depth matched to the course's boxes every 0.2 s, --k-depth 0.3, <= 0.1 m
  heading          lidar and depth matching also turn the world estimate (20 %, <= 0.3 deg per
                   update) when the points separate a turn from a shift (YAW_COND); position-only
                   matching read a 5 deg heading error as an offset and hit a gate (--no-match-yaw)
  --mono / --ov-param / --dots / --vio-vel-only   experiments, see docs/competition-p2p.md
  --vio-cut 30     VIO to the FC only for the first 30 s after take-off (OpenVINS keeps running)
  --no-vio         no OpenVINS; EKF on flow + rangefinder, world position from the ArUco / lidar /
                   depth anchors only (is VIO worth its core and the projector-off depth?)
  --vio-realign    vio_mavlink.Bridge(realign_after=1): VIO unusable for 1 s or jumped -> next
                   session aligned to the EKF (else it came back 3.4 m off and the EKF jumped)
  --vio-fix        the same + sigma_rate 0.1: VIO used 44-76 % of the flight, and the long course
                   got worse with it (journal 2026-11_competition-p2p.md); not recommended
  speed            1 m/s through the gates and tunnel whatever --speed says (course.SLOW_ZONES),
                   except with --fast
  --fast           the contest pace: corners rounded by arcs (course.fast_wps, R 2.7 m in the
                   slalom), a speed profile (--speed, --speed-open on the open fields, v^2/r <=
                   --a-lat 3 m/s^2, --acc 2 m/s^2) and the carrot's acceleration sent to the FC with
                   its position and velocity at 20 Hz; WP_ACC a-lat + 1.5, PSC_JERK_NE 12. The square
                   slalom stops at each of its 6 corners; the arcs are flown at 2.8 m/s.
                   Also with --fast: the acceleration is taken --ff-lead 0.25 s ahead on the path
                   (the FC's acceleration trails its command by 0.26 s); PLND_ENABLED 0 (SITL's
                   default precision landing hovered 7 s); ArUco corrections only when calm
                   (< 1 m/s, < 15 deg tilt) and a snap when 5 fixes in 1 s agree; heading fixed
                   at +x (--turn-back, 180 deg over the pad, broke flow and VIO: not recommended)
  t6               the contest round: 3 x (box pick-up hover, course, put-down hover over the pad,
                   back), then land on the start H; --pick-s / --drop-s 3 s at --handle-alt 1.0 m.
                   With --fast a hover waits for its marker first (pad: 2.6 m and a search while
                   unseen; box 1.3 m) and leaves once the estimate has been within 0.15 m for 1 s
  recommended      python3 sim/ap/p2p_test.py --task t6 --fast --speed 3 --speed-open 4 --a-lat 2.5
                   --flow-max 4 --anchors both --depth-anchor --vio-realign      (278-286 s, batch 8)
  --flow-scale     the flow sensor's scale error, default 1.04 0.97 (uncalibrated); 1 1 = calibrated
  --flow-max       EK3_FLOW_MAX: 4.0 at 3 m/s (2.5 dropped 8-24 % of the flow samples)
  OpenVINS         starts after the EKF origin is set, so its session aligns to the final heading
Output: <out>/<tag>/{summary.json, track.csv, fixes.csv, *.log}; last line "RESULT <tag> {...}".
"""
import argparse
import bisect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

os.environ.setdefault("MAVLINK20", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
import course  # noqa: E402
import run_test as rt  # noqa: E402
import vio_mavlink as vm  # noqa: E402
import rl_policy_np as rlp  # noqa: E402

RHO = 1.2041
OMEGA_MAX = 1000.0      # rad/s at full throttle (900 KV x ~15 V loaded, 10" prop)
F_MAX = 16.0            # N per motor (real drone: thrust/weight 2.33 at 2.8 kg)
MOTOR_TAU = 0.04        # s, rotor speed time constant
ROTOR_DAMP = 0.0001     # N m s / rad on the rotor joints (iris: 0.004)
ARM_XY = 0.15           # m, motor square half side (30 cm)
BELLY_POS = np.array([0.05, 0.0, -0.05])
# optical frame (x right, y down, z view) in body FLU: image top = forward, view = down
R_BC = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# marker axes (x right, y up in the marker image, z out) in world, for a marker lying face up with
# its image's top edge towards +x (checked against truth in the first runs, see fixes.csv)
R_M0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
FX_BELLY = 640.0 / math.tan(math.radians(45))  # 1280 px over 90 deg


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def euler_to_R(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


# ---------------------------------------------------------------- airframe

def cam_z(a):
    """D430 height on the frame: on top (0.10 m) facing forward; under the frame (-0.09 m) when it
    looks down. On top and looking down it saw the drone's own legs and body in the bottom ~20 %
    of the image, features that never move (batches 1-2, found 2026-11-22)."""
    return -0.09 if a.cam_pitch >= 60 else 0.10


def ov_config(src, dst, pitch_deg, cam_z=0.10):
    """Copy an OpenVINS config dir with the camera extrinsics rotated for a D430 pitched down by
    pitch_deg (camera_link pose 0.14 0 0.10, rotation about the body y axis)."""
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    ph = math.radians(pitch_deg)
    Ry = np.array([[math.cos(ph), 0, math.sin(ph)], [0, 1, 0], [-math.sin(ph), 0, math.cos(ph)]])
    R0 = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
    R = R0 @ Ry.T
    f = os.path.join(dst, "kalibr_imucam_chain.yaml")
    txt = open(f).read()
    for cam, y in (("cam0", 0.025), ("cam1", -0.025)):
        tt = -R @ np.array([0.14, y, cam_z])
        rows = ["    - [%.6f, %.6f, %.6f, %.6f]" % (R[k, 0], R[k, 1], R[k, 2], tt[k]) for k in range(3)]
        rows.append("    - [0.0, 0.0, 0.0, 1.0]")
        i = txt.index(cam + ":")
        j = txt.index("T_cam_imu:", i) + len("T_cam_imu:\n")
        k = j
        for _ in range(4):
            k = txt.index("\n", k) + 1
        txt = txt[:j] + "\n".join(rows) + "\n" + txt[k:]
    first, rest = txt.split("\n", 1)  # %YAML:1.0 must stay the first line (OpenCV FileStorage)
    open(f, "w").write(first + "\n# camera pitched down %.1f deg at z %.2f m (sim/ap/p2p_test.py --cam-pitch)\n"
                       % (pitch_deg, cam_z) + rest)
    return dst


def make_models(dst, inst, a):
    """Per-run copies of the airframe: 3 kg drone, real motors, wind plugin, JSON port moved."""
    srcs = (("ap_drone3kg", os.path.join(ROOT, "sim/models/ap_drone3kg")),
            ("iris_with_ardupilot", os.path.join(rt.APGZ, "models/iris_with_ardupilot")),
            ("iris_with_standoffs", os.path.join(rt.APGZ, "models/iris_with_standoffs")))
    for name, src in srcs:
        d = os.path.join(dst, name)
        if os.path.exists(d):
            shutil.rmtree(d)
        shutil.copytree(src, d)
    # body: mass and inertia (inertia of the real 2.8 kg frame estimate, scaled with mass)
    f = os.path.join(dst, "iris_with_standoffs", "model.sdf")
    t = open(f).read()
    other = 0.15 + 4 * 0.025 + 0.039  # standoffs' imu_link, rotors, our sensor links
    k = a.mass / 2.8
    base = ("<mass>%.3f</mass>\n        <inertia>\n          <ixx>%.5f</ixx>\n          <ixy>0</ixy>\n"
            "          <ixz>0</ixz>\n          <iyy>%.5f</iyy>\n          <iyz>0</iyz>\n          <izz>%.5f</izz>"
            % (a.mass - other, 0.0118 * k, 0.0152 * k, 0.0253 * k))
    t = re.sub(r"<mass>1\.5</mass>\s*<inertia>\s*<ixx>0\.008</ixx>\s*<ixy>0</ixy>\s*<ixz>0</ixz>\s*"
               r"<iyy>0\.015</iyy>\s*<iyz>0</iyz>\s*<izz>0\.017</izz>", base, t, count=1)
    assert ("%.3f" % (a.mass - other)) in t, "iris base_link mass not found"
    for old, new in (("0.13 -0.22", "%g %g" % (ARM_XY, -ARM_XY)), ("-0.13 0.2", "%g %g" % (-ARM_XY, ARM_XY)),
                     ("0.13 0.22", "%g %g" % (ARM_XY, ARM_XY)), ("-0.13 -0.2", "%g %g" % (-ARM_XY, -ARM_XY))):
        t = t.replace("<pose>%s 0.023 0 0 0</pose>" % old, "<pose>%s 0.023 0 0 0</pose>" % new)
    # rotor joint damping 0.004 N m s (iris) stands in for motor drag; with it a 40 ms speed loop
    # could not spin the rotors at all (first run, 2026-11-21). Keep a small one, see below.
    t = t.replace("<damping>0.004</damping>", "<damping>%g</damping>" % ROTOR_DAMP)
    open(f, "w").write(t)
    # motors: blade area so a rotor (2 blades, cl = 4.25 x 0.3) makes F_MAX at OMEGA_MAX; speed
    # loop gain = rotor inertia / MOTOR_TAU; JSON port per instance; time sync on (see run_test.py)
    f = os.path.join(dst, "iris_with_ardupilot", "model.sdf")
    t = open(f).read()
    area = F_MAX / (RHO * (0.084 * OMEGA_MAX) ** 2 * 4.25 * 0.3)
    t = t.replace("<area>0.002</area>", "<area>%.6f</area>" % area)
    # first-order speed loop: tau = I / (p + b); steady state p / (p + b), made up in the multiplier
    pg = 0.000167604 / MOTOR_TAU - ROTOR_DAMP
    mult = OMEGA_MAX * (pg + ROTOR_DAMP) / pg
    t = t.replace("<multiplier>838</multiplier>", "<multiplier>%g</multiplier>" % mult)
    t = t.replace("<multiplier>-838</multiplier>", "<multiplier>%g</multiplier>" % -mult)
    t = t.replace("<p_gain>0.20</p_gain>", "<p_gain>%.5f</p_gain>" % pg)
    t = t.replace("<fdm_port_in>9002</fdm_port_in>", "<fdm_port_in>%d</fdm_port_in>" % (9002 + 10 * inst))
    t = t.replace("<no_time_sync>1</no_time_sync>", "<no_time_sync>0</no_time_sync>")
    open(f, "w").write(t)
    # wind: mean + gusts + drag + fans
    zones = ""
    if a.fans:
        for i, (gx, gy) in enumerate(course.GATES):
            zones += "<zone>%g %g %g %g 0.3 3.5 0 %g</zone>" % (gx - 1.5, gx + 1.5, gy - 2, gy + 2, -6 if i == 0 else 6)
        tx, ty = course.TUNNEL
        zones += "<zone>%g %g %g %g 0.3 3.0 -6 0</zone>" % (tx - 1.5, tx + 3.0, ty - 1.5, ty + 1.5)
    wd = math.radians(a.wind_dir)
    plug = ("    <plugin filename=\"GustForce\" name=\"gz::sim::systems::GustForce\">"
            "<link_name>iris_with_standoffs::base_link</link_name><std_xy>%g</std_xy><std_z>%g</std_z>"
            "<tau>1.5</tau><seed>%d</seed><wind>%g %g</wind><drag>%g</drag>%s</plugin>\n  </model>"
            % (a.gust, a.gust / 3, a.seed, a.wind * math.cos(wd), a.wind * math.sin(wd), a.drag, zones))
    f = os.path.join(dst, "ap_drone3kg", "model.sdf")
    t = open(f).read()
    if a.cam_pitch:  # D430 (IR pair + depth) tilted nose-down by cam_pitch deg
        for ln in ("camera_link", "depth_link"):
            old = '<link name="%s">\n      <pose relative_to="iris_with_standoffs::base_link">0.14 0 0.10 0 0 0</pose>' % ln
            assert old in t, ln
            t = t.replace(old, old.replace("0.14 0 0.10 0 0 0", "0.14 0 %.2f 0 %.5f 0" % (cam_z(a), math.radians(a.cam_pitch))))
    if a.ir_fps != 15:
        n = t.count("<update_rate>15</update_rate>")
        assert n == 3, n  # infra1, infra2, depth
        t = t.replace("<update_rate>15</update_rate>", "<update_rate>%d</update_rate>" % a.ir_fps)
    i = t.rindex("</model>")
    open(f, "w").write(t[:i] + plug + t[i + len("</model>"):])


# ---------------------------------------------------------------- world <- EKF transform

class Anchor:
    """p_world = R(th) (e, n) + t ; yaw_world = th + pi/2 - yaw_ekf (NED yaw, from north)."""

    def __init__(self):
        self.th = 0.0
        self.t = np.zeros(2)

    def _r(self, th=None):
        th = self.th if th is None else th
        c, s = math.cos(th), math.sin(th)
        return np.array([[c, -s], [s, c]])

    def to_world(self, n, e):
        return self._r() @ np.array([e, n]) + self.t

    def to_ekf(self, p):
        en = self._r().T @ (np.asarray(p) - self.t)
        return en[1], en[0]

    def vel_to_ekf(self, v):
        en = self._r().T @ np.asarray(v)
        return en[1], en[0]

    def yaw_world(self, yaw_ekf):
        return wrap(self.th + math.pi / 2 - yaw_ekf)

    def yaw_ekf(self, yaw_w):
        return wrap(math.pi / 2 + self.th - yaw_w)

    def init(self, n, e, yaw_ekf, p_w, yaw_w):
        self.th = wrap(yaw_w - (math.pi / 2 - yaw_ekf))
        self.t = np.asarray(p_w, float) - self._r() @ np.array([e, n])

    def update(self, n, e, yaw_ekf, p_w, yaw_w, k_pos, k_yaw, max_step=0.05, max_yaw=math.radians(0.2)):
        """Move the drone's world estimate k_pos of the way to p_w (and the heading k_yaw), at most
        max_step m / max_yaw rad per fix. The correction moves the FC's target, so it is an outer
        loop around the FC's position controller: with k_pos 0.5 at 10 Hz and no limit the drone
        oscillated with growing amplitude over the pad (2026-11-21). 0.05 m per fix = 0.5 m/s."""
        pred = self.to_world(n, e)
        dp = np.asarray(p_w, float) - pred
        if yaw_w is not None:
            dth = k_yaw * wrap(yaw_w - (math.pi / 2 - yaw_ekf) - self.th)
            self.th = wrap(self.th + max(-max_yaw, min(max_yaw, dth)))
        step = k_pos * dp
        L = float(np.linalg.norm(step))
        if L > max_step:
            step *= max_step / L
        self.t = pred + step - self._r() @ np.array([e, n])
        return dp

    def shift(self, dp):
        self.t = self.t + np.asarray(dp)

    def rotate(self, dth, c):
        """Turn the world estimate by dth about world point c (the drone): heading corrections
        from scan / depth matching."""
        c = np.asarray(c, float)
        cs, sn = math.cos(dth), math.sin(dth)
        R = np.array([[cs, -sn], [sn, cs]])
        self.th = wrap(self.th + dth)
        self.t = R @ (self.t - c) + c


class History:
    """Time-stamped samples, linear interpolation (angles unwrapped by the caller's choice)."""

    def __init__(self, keep=4.0):
        self.t, self.v, self.keep = [], [], keep

    def add(self, t, v):
        if self.t and t <= self.t[-1]:
            # (np.asarray here too: a raw tuple made at() fail on tuple - tuple when two Gazebo
            # servers shared one partition and the clock went back, 2026-11-22)
            self.t[-1], self.v[-1] = t, np.asarray(v, float)
            return
        self.t.append(t)
        self.v.append(np.asarray(v, float))
        while self.t and self.t[-1] - self.t[0] > self.keep:
            self.t.pop(0)
            self.v.pop(0)

    def at(self, t):
        if not self.t:
            return None
        i = bisect.bisect_left(self.t, t)
        if i <= 0:
            return self.v[0]
        if i >= len(self.t):
            return self.v[-1]
        t0, t1 = self.t[i - 1], self.t[i]
        w = (t - t0) / max(t1 - t0, 1e-6)
        v0, v1 = self.v[i - 1], self.v[i]
        out = v0 + w * (v1 - v0)
        # last element of every history here is a yaw: interpolate it on the circle
        out[-1] = v0[-1] + w * wrap(v1[-1] - v0[-1])
        return out


# ---------------------------------------------------------------- ArUco

class ArucoDetector:
    def __init__(self, markers, lat):
        import cv2
        self.cv2 = cv2
        self.dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        self.params = cv2.aruco.DetectorParameters_create()
        self.params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.K = np.array([[FX_BELLY, 0, 640.0], [0, FX_BELLY, 360.0], [0, 0, 1.0]])
        self.markers = markers
        self.lat = lat
        self.lock = threading.Lock()
        self.pending = []  # (t_ready, t_img, id, p_world_body(3), yaw_world, px_size)
        self.busy = False
        self.n_frames = 0
        self.last = None

    def on_image(self, msg):
        if self.busy:  # drop frames while the last one is processed (as the real node would)
            return
        self.busy = True
        try:
            t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width)
            self.n_frames += 1
            self.last = img
            corners, ids, _ = self.cv2.aruco.detectMarkers(img, self.dict, parameters=self.params)
            if ids is None:
                return
            for c, mid in zip(corners, ids.flatten()):
                mid = int(mid)
                if mid not in self.markers:
                    continue
                x, y, z, side, yaw = self.markers[mid]
                c = c.reshape(4, 2)
                px = float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))
                if px < 18:
                    continue
                h = side / 2
                obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
                ok, rvec, tvec = self.cv2.solvePnP(obj, c.astype(np.float64), self.K, None,
                                                   flags=self.cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                R_cm, _ = self.cv2.Rodrigues(rvec)
                R_mc = R_cm.T
                p_mc = -R_cm.T @ tvec.reshape(3)
                R_wm = rz(yaw) @ R_M0
                R_wc = R_wm @ R_mc
                p_wc = R_wm @ p_mc + np.array([x, y, z])
                R_wb = R_wc @ R_BC.T
                p_wb = p_wc - R_wb @ BELLY_POS
                yaw_w = math.atan2(R_wb[1, 0], R_wb[0, 0])
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, R_wb[2, 2]))))
                if not (0.2 < p_wb[2] < 8 and tilt < 35):
                    continue
                with self.lock:
                    self.pending.append((t + self.lat, t, mid, p_wb, yaw_w, px))
        finally:
            self.busy = False

    def ready(self, now):
        with self.lock:
            out = [p for p in self.pending if p[0] <= now]
            self.pending = [p for p in self.pending if p[0] > now]
        return out


# ---------------------------------------------------------------- lidar

def solve_xy_yaw(n_xy, pts_xy, rr, w, sensor_xy, lam_min, L=3.0):
    """Weighted least squares for (dx, dy, dyaw) about the sensor, from point-to-plane residuals
    rr = n . (q - p). Yaw is scaled by L metres so the three unknowns are comparable; only the
    eigen-directions with information >= lam_min (in points' worth) are solved. Translation-only
    matching let a 5 deg heading error look like a 0.5-1 m offset and steered the drone into a
    gate post (dp_t5_all_s1, 2026-11-22)."""
    rel = pts_xy - sensor_xy[None, :]
    jy = (n_xy[:, 1] * rel[:, 0] - n_xy[:, 0] * rel[:, 1]) / L
    J = np.stack([n_xy[:, 0], n_xy[:, 1], jy], 1)
    wm = max(float(w.mean()), 1e-9)
    H = (J * (w / wm)[:, None]).T @ J
    g = (J * (w / wm)[:, None]).T @ rr
    lam, V = np.linalg.eigh(H)
    # yaw only when the points tell a turn apart from a shift: all three directions informed and
    # the weakest >= YAW_COND of the strongest. One building corner 3-6 m away gave rank 2 and
    # turned a pure 0.36 m shift into 2.7 deg of yaw (unit test, 2026-11-22).
    if lam[0] >= max(lam_min, YAW_COND * lam[2]):
        x = np.linalg.solve(H, g)
        return x[0], x[1], x[2] / L, 3
    H2, g2 = H[:2, :2], g[:2]
    lam2, V2 = np.linalg.eigh(H2)
    x = np.zeros(2)
    rank = 0
    for l_, v in zip(lam2, V2.T):
        if l_ >= lam_min:
            x += v * (v @ g2) / l_
            rank += 1
    return x[0], x[1], 0.0, rank


class LidarMatcher:
    """2D point-to-line ICP of one scan against the course's known outlines (translation only;
    only the directions the scan constrains are corrected)."""

    def __init__(self):
        self.rects = []  # (xmin, xmax, ymin, ymax, zmin, zmax)
        for name, cx, cy, cz, sx, sy, sz in course.obstacles():
            if name.endswith("_top") or name.endswith("_bottom") or name == "tunnel_roof":
                continue
            self.rects.append((cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2))
        self.rects = np.array(self.rects)

    def segments(self):
        if not hasattr(self, "_seg"):
            seg = []
            for x0, x1, y0, y1, z0, z1 in self.rects:
                for a, b, n in (((x0, y0), (x1, y0), (0, -1)), ((x1, y0), (x1, y1), (1, 0)),
                                ((x1, y1), (x0, y1), (0, 1)), ((x0, y1), (x0, y0), (-1, 0))):
                    seg.append(a + b + n + (z0, z1))
            self._seg = np.array(seg, float)
        return self._seg

    def nearest(self, P, Z, sensor):
        """For each point: the closest side facing the sensor (back faces culled, so a point behind
        a thin wall cannot snap to its far side), at the point's height. Returns distance, the
        closest point on that side and the side's outward normal."""
        S = self.segments()
        ax, ay, bx, by, nx, ny, z0, z1 = [S[:, k][None, :] for k in range(8)]
        vis = (nx * (sensor[0] - ax) + ny * (sensor[1] - ay)) > 0
        ux, uy = bx - ax, by - ay
        L2 = ux * ux + uy * uy
        px, py = P[:, 0:1], P[:, 1:2]
        w = np.clip(((px - ax) * ux + (py - ay) * uy) / L2, 0, 1)
        qx, qy = ax + w * ux, ay + w * uy
        d = np.hypot(px - qx, py - qy)
        ok = vis & (Z[:, None] >= z0 - 0.2) & (Z[:, None] <= z1 + 0.2)
        d = np.where(ok, d, np.inf)
        j = np.argmin(d, 1)
        ii = np.arange(len(P))
        return d[ii, j], np.stack([qx[ii, j], qy[ii, j]], -1), np.stack([S[j, 4], S[j, 5]], -1)

    def near_any(self, p, r=9.0):
        R = self.rects
        dx = np.maximum(np.maximum(R[:, 0] - p[0], p[0] - R[:, 1]), 0)
        dy = np.maximum(np.maximum(R[:, 2] - p[1], p[1] - R[:, 3]), 0)
        return bool((np.hypot(dx, dy) < r).any())

    def match(self, pts, zs, sensor, gate=0.7, min_pts=12, lam_min=6.0):
        """Returns ((dx, dy), dyaw about the sensor, points used, rank)."""
        pts = pts.copy()
        total = np.zeros(2)
        tyaw = 0.0
        n_used = 0
        s = np.asarray(sensor, float)[:2]
        for it in range(5):
            d, q, n = self.nearest(pts, zs, s)
            use = d < gate
            n_used = int(use.sum())
            if n_used < min_pts:
                return None, 0.0, n_used, 0
            rr = np.einsum("ij,ij->i", n[use], q[use] - pts[use])
            dx, dy, dyaw, rank = solve_xy_yaw(n[use], pts[use], rr, np.ones(n_used), s, lam_min)
            if rank == 0:
                return None, 0.0, n_used, 0
            cs, sn = math.cos(dyaw), math.sin(dyaw)
            rel = pts - s[None, :]
            pts = s[None, :] + np.stack([cs * rel[:, 0] - sn * rel[:, 1], sn * rel[:, 0] + cs * rel[:, 1]], 1)
            pts += [dx, dy]
            # compose: total translation of the sensor point and total yaw
            total += [dx, dy]
            s = s + [dx, dy]
            tyaw += dyaw
            gate = max(0.3, gate * 0.7)
            if math.hypot(dx, dy) < 0.005 and abs(dyaw) < 1e-3:
                break
        return total, tyaw, n_used, rank


class DepthMatcher:
    """D430 depth against the course's known boxes (buildings, gate posts and bars, tunnel walls and
    roof): 3D point-to-face ICP, translation in x/y only (height is the rangefinder's), only along
    the directions the points constrain, faces culled when they look away from the camera. Where it
    beats the 2D lidar: it sees a gate's whole frame (posts over 3 m of height and both bars), not
    two thin posts in one plane."""

    def __init__(self):
        F = []  # face: centre(3), normal(3), u axis(3), half sizes (2)
        for name, cx, cy, cz, sx, sy, sz in course.obstacles():
            c = np.array([cx, cy, cz])
            h = np.array([sx, sy, sz]) / 2
            for ax in range(3):
                for sgn in (-1.0, 1.0):
                    n = np.zeros(3)
                    n[ax] = sgn
                    u, v = [k for k in range(3) if k != ax]
                    eu, ev = np.zeros(3), np.zeros(3)
                    eu[u], ev[v] = 1, 1
                    F.append(np.concatenate([c + n * h[ax], n, eu, ev, [h[u], h[v]]]))
        self.F = np.array(F)

    def near_any(self, p, r=7.0):
        return bool((np.linalg.norm(self.F[:, :2] - p[None, :2], axis=1) < r + 3).any())

    def nearest(self, P, sensor):
        F = self.F
        c, n, eu, ev, hu, hv = F[:, 0:3], F[:, 3:6], F[:, 6:9], F[:, 9:12], F[:, 12], F[:, 13]
        vis = np.einsum("fk,fk->f", n, sensor[None, :] - c) > 0
        d = P[:, None, :] - c[None, :, :]                       # N x F x 3
        a = np.clip(np.einsum("nfk,fk->nf", d, eu), -hu, hu)
        b = np.clip(np.einsum("nfk,fk->nf", d, ev), -hv, hv)
        q = c[None] + a[..., None] * eu[None] + b[..., None] * ev[None]
        dist = np.linalg.norm(P[:, None, :] - q, axis=2)
        dist = np.where(vis[None, :], dist, np.inf)
        j = np.argmin(dist, 1)
        ii = np.arange(len(P))
        return dist[ii, j], q[ii, j], n[j]

    def match(self, P, w, sensor, gate=0.5, min_pts=30, lam_min=8.0):
        """Returns ((dx, dy), dyaw about the sensor, points used, rank)."""
        P = P.copy()
        s = np.asarray(sensor, float).copy()
        total = np.zeros(2)
        tyaw = 0.0
        n_used = 0
        for it in range(4):
            d, q, n = self.nearest(P, s)
            use = d < gate
            n_used = int(use.sum())
            if n_used < min_pts:
                return None, 0.0, n_used, 0
            rr = np.einsum("ij,ij->i", n[use], q[use] - P[use])
            dx, dy, dyaw, rank = solve_xy_yaw(n[use][:, :2], P[use][:, :2], rr, w[use], s[:2], lam_min)
            if rank == 0:
                return None, 0.0, n_used, 0
            cs, sn = math.cos(dyaw), math.sin(dyaw)
            rel = P[:, :2] - s[None, :2]
            P[:, :2] = s[None, :2] + np.stack([cs * rel[:, 0] - sn * rel[:, 1], sn * rel[:, 0] + cs * rel[:, 1]], 1)
            P[:, :2] += [dx, dy]
            total += [dx, dy]
            s[:2] += [dx, dy]
            tyaw += dyaw
            gate = max(0.25, gate * 0.7)
            if math.hypot(dx, dy) < 0.005 and abs(dyaw) < 1e-3:
                break
        return total, tyaw, n_used, rank


# ---------------------------------------------------------------- mission

def mission(task, a=None):
    S, B = course.START, course.BOX_XY
    pad = course.PADS[10]
    A = course.ALT
    fast = a is not None and a.fast
    if a is not None and a.sysid:
        return [("hold", "start", S, A, 4.0), ("sysid", "sysid"), ("hold", "end", S, A, 4.0), ("land", "land_start", 0)]
    if a is not None and a.policy:
        # the RL policy flies box -> pad (and back for t5); take-off, the box hover and the
        # landings stay as in the baseline so the scores compare
        if task not in ("t4", "t5"):
            raise SystemExit("--policy: t4 or t5")
        g = policy_goals()
        steps = [("hold", "start", S, A, 6.0), ("path", "to_box", [S, B], A), ("hold", "box", B, 1.2, 5.0),
                 ("policy", "course", g, A)]
        if task == "t4":
            return steps + [("land", "land_pad", 10)]
        if a.return_course:
            back = [(x, y, k, -nx, -ny, hw) for (x, y, k, nx, ny, hw) in reversed(g[:-1])]
        else:
            back = policy_line(pad, S)
        back.append((S[0], S[1], rlp.FINAL, 0.0, 0.0, 0.0))
        return steps + [("hold", "pad_low", pad, 1.2, 5.0), ("policy", "return", back, A),
                        ("land", "land_start", 0)]
    if task == "t6":
        # the contest round: 3 deliveries. Pick-up over the box, put-down over the pad, each a hover
        # of --pick-s / --drop-s at --handle-alt (stands in for the gripper; real time unknown).
        # The course legs are the fast path both ways; the last return lands on the start H.
        fw = course.fast_wps() if fast else [(x, y, 0.0) for x, y in course.path("t4")]
        bw = list(reversed(fw)) if a.return_course else [(pad[0], pad[1], 0.0), (B[0], B[1], 0.0)]
        h = a.handle_alt
        steps = [("hold", "start", S, A, 1.5 if fast else 6.0), ("path", "to_box", [S, B], A),
                 ("hold", "pick1", B, h, a.pick_s)]
        for r in range(1, a.rounds + 1):
            steps += [("path", "course%d" % r, fw, A), ("hold", "drop%d" % r, pad, h, a.drop_s),
                      ("path", "return%d" % r, bw, A)]
            if r < a.rounds:
                steps.append(("hold", "pick%d" % (r + 1), B, h, a.pick_s))
        return steps + [("path", "to_start", [B, S], A), ("land", "land_start", 0)]
    steps = [("hold", "start", S, A, 6.0)]
    if task == "t1":
        return steps + [("hold", "hover", S, A, 20.0), ("land", "land_start", 0)]
    steps += [("path", "to_box", [S, B], A), ("hold", "box", B, 1.2, 5.0)]
    if task == "t2":
        return steps + [("path", "to_start", [B, S], A), ("land", "land_start", 0)]
    if fast and task in ("t4", "t5"):
        p = course.fast_wps()
    else:
        p = course.path(task if task == "t3" else "t4")
    steps += [("path", "course", p, A)]
    if task in ("t3", "t4"):
        return steps + [("land", "land_pad", 10)]
    if a is not None and not a.return_course:
        back = [(pad[0], pad[1], 0.0), (S[0], S[1], 0.0)] if fast else [pad, S]
    elif fast:
        back = list(reversed(p))[:-1] + [(S[0], S[1], 0.0)]
    else:
        back = [pad] + list(reversed(p[1:-1])) + [S]
    return steps + [("hold", "pad_low", pad, 1.2, 5.0), ("path", "return", back, A),
                    ("land", "land_start", 0)]


def policy_goals():
    """What the RL policy is told about the course: where to pass and which way, nothing else (no
    obstacle outlines). (x, y, kind, nx, ny, half width). The slalom's gaps are crossed sideways,
    alternating; the policy finds its own way round the buildings between them."""
    P = rlp.PLANE
    (g1x, g1y), (g2x, g2y) = course.GATES
    tx, ty = course.TUNNEL
    g = []
    for i, (x, y) in enumerate(course.GAPS):
        g.append((x, y, P, 0.0, 1.0 if i % 2 == 0 else -1.0, 1.3))
    g += [(g1x, g1y, P, 1.0, 0.0, 1.0), (g2x, g2y, P, 1.0, 0.0, 1.0),
          (tx - 1.5, ty, P, 1.0, 0.0, 1.5), (tx + 1.5, ty, P, 1.0, 0.0, 1.5)]
    pad = course.PADS[10]
    g.append((pad[0], pad[1], rlp.FINAL, 0.0, 0.0, 0.0))
    return g


def policy_line(p, q, step=8.0):
    """Point goals every <= step m from p towards q (q itself not included): the policy was trained
    on legs of 4-12 m, so a 91 m goal would be outside what it has seen."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(1, int(math.ceil(np.linalg.norm(q - p) / step)))
    return [(float(x), float(y), rlp.POINT, 0.0, 0.0, 0.0) for x, y in (p + (q - p) * i / n for i in range(1, n))]


# velocity steps for --sysid, world frame (vx, vy, seconds) from the start H; the drone stays
# within x -6..13 m, y -4..7 m (open start field)
SYSID = [(1, 0, 4), (0, 0, 3), (-1, 0, 4), (0, 0, 3), (0, 1, 3), (0, 0, 3), (0, -1, 3), (0, 0, 3),
         (2, 0, 4), (0, 0, 4), (-2, 0, 4), (0, 0, 4), (1.5, 1.5, 2.5), (0, 0, 3), (-1.5, -1.5, 2.5), (0, 0, 3),
         (3, 0, 3), (0, 0, 4), (-3, 0, 3), (0, 0, 4), ("rand", 25)]


class PathFollower:
    def __init__(self, pts, speed, acc=0.8):
        self.p = [np.array(q, float) for q in pts]
        self.seg = [np.linalg.norm(self.p[i + 1] - self.p[i]) for i in range(len(self.p) - 1)]
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg)])
        self.L = float(self.cum[-1])
        self.s = 0.0
        self.v = 0.0
        self.speed = speed
        self.acc = acc

    def at(self, s):
        s = min(max(s, 0.0), self.L)
        i = min(int(np.searchsorted(self.cum, s, side="right")) - 1, len(self.seg) - 1)
        u = (self.p[i + 1] - self.p[i]) / max(self.seg[i], 1e-9)
        return self.p[i] + u * (s - self.cum[i]), u, i

    def step(self, dt, lag):
        _, u, i = self.at(self.s)
        vmax = self.speed
        vmax = min(vmax, math.sqrt(2 * self.acc * max(self.L - self.s, 0.0)) + 0.05)
        # slow for each coming corner: v_corner = speed * max(0.2, cos(turn))
        for j in range(i + 1, len(self.p) - 1):
            d = self.cum[j] - self.s
            if d > 6:
                break
            a = self.p[j] - self.p[j - 1]
            b = self.p[j + 1] - self.p[j]
            c = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
            vc = self.speed * max(0.2, c)
            vmax = min(vmax, math.sqrt(vc * vc + 2 * self.acc * max(d, 0.0)))
        pos0, _, _ = self.at(self.s)
        for x0, x1, vz in course.SLOW_ZONES:
            # ahead of a zone: brake so as to enter it at its speed
            d = x0 - pos0[0] if u[0] > 0 else pos0[0] - x1
            if x0 <= pos0[0] <= x1:
                vmax = min(vmax, vz)
            elif 0 < d < 6:
                vmax = min(vmax, math.sqrt(vz * vz + 2 * self.acc * d))
        if lag > 1.0:
            vmax = 0.0
        elif lag > 0.6:
            vmax *= 0.3
        self.v = min(vmax, self.v + self.acc * dt)
        self.s = min(self.L, self.s + self.v * dt)
        pos, u, _ = self.at(self.s)
        return pos, u * self.v

    def done(self):
        return self.s >= self.L - 1e-3


def fillet(wps, ds=0.05):
    """Dense (N, 2) points and curvature of a polyline whose corners are circular arcs of the
    radius given per vertex ((x, y, r) each; r of the two ends ignored)."""
    P = [np.array(w[:2], float) for w in wps]
    pts, kap = [P[0]], [0.0]

    def line(a, b):
        n = max(1, int(np.linalg.norm(b - a) / ds))
        for k in range(1, n + 1):
            pts.append(a + (b - a) * k / n)
            kap.append(0.0)

    cur = P[0]
    for i in range(1, len(P) - 1):
        ua = (P[i] - P[i - 1]) / np.linalg.norm(P[i] - P[i - 1])
        ub = (P[i + 1] - P[i]) / np.linalg.norm(P[i + 1] - P[i])
        th = math.acos(max(-1.0, min(1.0, float(ua @ ub))))
        r = wps[i][2]
        if th < 1e-3 or r <= 0:
            line(cur, P[i])
            cur = P[i]
            continue
        tl = r * math.tan(th / 2)
        p_in = P[i] - ua * tl
        line(cur, p_in)
        sgn = 1.0 if ua[0] * ub[1] - ua[1] * ub[0] > 0 else -1.0
        c = p_in + np.array([-ua[1], ua[0]]) * sgn * r
        a0 = math.atan2(p_in[1] - c[1], p_in[0] - c[0])
        n = max(2, int(r * th / ds))
        for k in range(1, n + 1):
            ang = a0 + sgn * th * k / n
            pts.append(c + r * np.array([math.cos(ang), math.sin(ang)]))
            kap.append(sgn / r)
        cur = P[i] + ub * tl
    line(cur, P[-1])
    return np.array(pts), np.array(kap)


class Trajectory:
    """A smooth path flown on a precomputed speed profile (--fast): speed limited by the zone
    (--speed, --speed-open on the open fields), by the lateral acceleration in arcs (v^2 / r <=
    --a-lat) and by --acc to speed up / brake, to a stop at the end. step() gives the carrot's
    position, velocity and acceleration (along the path + v^2 kappa sideways), all three sent to the
    FC so its position controller follows the arcs on feed-forward instead of on position error.
    The curvature is smoothed over +-0.6 m for the speed and the feed-forward (an arc's curvature
    steps; the FC's jerk limit would otherwise lag it)."""

    def __init__(self, wps, speed, speed_open, a_lat, acc, lead=0.0, speed_gates=None):
        self.lead = lead
        self.P, k = fillet(wps)
        d = np.linalg.norm(np.diff(self.P, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(d)])
        self.L = float(self.cum[-1])
        w = 12  # samples of 5 cm each side
        kk = np.convolve(np.pad(k, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), mode="valid")
        self.kap = kk
        v = np.empty(len(self.P))
        for i, (p, ki) in enumerate(zip(self.P, np.maximum(np.abs(kk), np.abs(k)))):
            vz = speed_open if any(x0 <= p[0] <= x1 for x0, x1 in course.OPEN_X) else speed
            if speed_gates and course.GATE_X[0] <= p[0] <= course.GATE_X[1]:
                vz = min(vz, speed_gates)
            v[i] = min(vz, math.sqrt(a_lat / ki) if ki > 1e-6 else 1e9)
        v[0] = v[-1] = 0.0
        for i in range(1, len(v)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * acc * d[i - 1]))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * acc * d[i]))
        v[0] = min(v[1], 0.3)  # start moving
        self.vp = v
        self.p = [self.P[0], self.P[-1]]
        self.s = 0.0
        self.v = 0.0
        self.acc = acc
        self.hold = False
        self.t_nominal = float(np.sum(d / np.maximum(0.5 * (v[1:] + v[:-1]), 0.05)))

    def _i(self, s):
        return min(int(np.searchsorted(self.cum, s, side="right")) - 1, len(self.P) - 2)

    def at(self, s):
        s = min(max(s, 0.0), self.L)
        i = self._i(s)
        seg = self.P[i + 1] - self.P[i]
        L = max(float(np.linalg.norm(seg)), 1e-9)
        u = seg / L
        return self.P[i] + u * (s - self.cum[i]), u, i

    def step(self, dt, lag):
        i = self._i(self.s)
        vmax = float(np.interp(self.s, self.cum, self.vp))
        if self.L - self.s < 0.05:
            vmax = 0.0
        # far behind: brake along the profile's own deceleration and wait. Not the PathFollower's
        # 0.3x / stop at 0.6 / 1 m: at 3 m/s those steps were acceleration spikes that the FC,
        # already at its lean limit, turned into a 2.5 m overshoot into building 2 (batch 8, run 1)
        if lag > 1.5:
            self.hold = True
        elif lag < 0.8:
            self.hold = False
        if self.hold:
            vmax = 0.0
        v0 = self.v
        self.v = min(vmax, self.v + self.acc * dt) if vmax >= self.v else max(vmax, self.v - self.acc * dt)
        self.v = max(self.v, 0.3 if (vmax > 0 and self.s < 0.5 and not self.hold) else 0.0)
        self.s = min(self.L, self.s + self.v * dt)
        pos, u, i = self.at(self.s)
        if self.s >= self.L - 0.05:  # at the end: hold the point, no feed-forward
            self.s, self.v = self.L, 0.0
            return self.P[-1].copy(), np.zeros(2), np.zeros(2)
        vp = float(np.interp(self.s, self.cum, self.vp))
        if self.lead > 0 and not self.hold and abs(self.v - vp) < 0.3:
            # the acceleration of the path --lead s ahead: the FC's actual acceleration trails its
            # command by 0.26 s (ATC_INPUT_TC 0.15 s + attitude and motor lag, batch 8), and without
            # the lead the drone ran 0.4-0.6 m wide out of every turn and into gate 2's post
            sl = min(self.L, self.s + self.v * self.lead)
            _, ul, il = self.at(sl)
            # along the path: v dv/ds over +-0.25 m, clipped to --acc. (A one-sample difference
            # read the last 5 cm of the profile, 0.45 -> 0 m/s, as -4 m/s^2 and commanded it with
            # the drone at rest: the FC held 0.5-0.7 m short of every path end, batches 8c-8i.)
            j0, j1 = max(il - 5, 0), min(il + 5, len(self.vp) - 1)
            dvds = (self.vp[j1] - self.vp[j0]) / max(self.cum[j1] - self.cum[j0], 1e-6)
            vl = float(self.vp[il])
            a_t = max(-self.acc, min(self.acc, vl * dvds)) if self.v > 0.05 else 0.0
            acc = ul * a_t + np.array([-ul[1], ul[0]]) * vl * vl * float(self.kap[il])
        else:
            a_t = max(-2 * self.acc, min(self.acc, (self.v - v0) / dt)) if dt > 0 else 0.0
            acc = u * a_t + np.array([-u[1], u[0]]) * self.v * self.v * float(self.kap[i])
        return pos, u * self.v, acc

    def done(self):
        return self.s >= self.L - 0.05


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="t4", choices=["t1", "t2", "t3", "t4", "t5", "t6"])
    ap.add_argument("--fast", action="store_true",
                    help="smooth path (arcs, course.fast_wps), speed profile with accel feed-forward, no slow zones")
    ap.add_argument("--speed-open", type=float, help="m/s on the open fields (course.OPEN_X) with --fast; default --speed")
    ap.add_argument("--speed-gates", type=float, help="m/s between the gates (course.GATE_X) with --fast")
    ap.add_argument("--a-lat", type=float, default=3.0, help="m/s^2 sideways in arcs with --fast (v = sqrt(a r))")
    ap.add_argument("--acc", type=float, default=2.0, help="m/s^2 along the path with --fast")
    ap.add_argument("--ff-lead", type=float, default=0.25,
                    help="s: --fast sends the path's acceleration from this far ahead (the FC's lag)")
    ap.add_argument("--flow-scale", type=float, nargs=2, default=[1.04, 0.97],
                    help="flow sensor scale error x y (default: uncalibrated, 4 / 3 %%); 1 1 = FLOW_FXSCALER/FYSCALER calibrated")
    ap.add_argument("--flow-max", type=float, help="EK3_FLOW_MAX rad/s (default 2.5; 4.0 is the top of its range)")
    ap.add_argument("--gui", action="store_true", help="open a Gazebo window chasing the drone (watch only)")
    ap.add_argument("--turn-back", action="store_true",
                    help="turn 180 deg over the pad (and back over the box) so the D430 faces the way back")
    ap.add_argument("--rounds", type=int, default=3, help="t6: deliveries")
    ap.add_argument("--pick-s", type=float, default=3.0, help="t6: hover over the box for the pick-up, s")
    ap.add_argument("--drop-s", type=float, default=3.0, help="t6: hover over the pad for the put-down, s")
    ap.add_argument("--handle-alt", type=float, default=1.0, help="t6: height of those hovers, m")
    ap.add_argument("--anchors", default="aruco", choices=["none", "aruco", "lidar", "both"])
    ap.add_argument("--mid-markers", action="store_true", help="ArUco on the ground before the gates and the tunnel")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--mass", type=float, default=3.0)
    ap.add_argument("--wind", type=float, default=0.0, help="mean wind, m/s")
    ap.add_argument("--wind-dir", type=float, default=90.0, help="deg, direction the air moves to (world; 90 = +y)")
    ap.add_argument("--fans", action="store_true")
    ap.add_argument("--gust", type=float, default=0.5)
    ap.add_argument("--drag", type=float, default=0.03)
    ap.add_argument("--vib-acc", type=float, default=0.0)
    ap.add_argument("--vib-gyr", type=float, default=0.0)
    ap.add_argument("--imu-delay", type=float, default=0.0, help="camera-IMU time offset, s (sensor_noise.py)")
    ap.add_argument("--lag", type=float, default=0.08)
    ap.add_argument("--aruco-lat", type=float, default=0.06)
    ap.add_argument("--no-skew", action="store_true")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--vio-fix", action="store_true",
                    help="vio_mavlink Bridge with sigma_rate 0.1 m/s and realign_after 1 s (opt-in there)")
    ap.add_argument("--vio-realign", action="store_true",
                    help="vio_mavlink Bridge with realign_after 1 s only (absolute sigma rule kept)")
    ap.add_argument("--k-aruco", type=float, default=0.15, help="per fix (10 Hz); yaw gets a third")
    ap.add_argument("--k-lidar", type=float, default=0.3)
    ap.add_argument("--depth-anchor", action="store_true",
                    help="correct the world estimate from D430 depth matched to the course's boxes (5 Hz)")
    ap.add_argument("--k-depth", type=float, default=0.3, help="per depth frame, capped at 0.1 m")
    ap.add_argument("--no-match-yaw", action="store_true",
                    help="lidar / depth matching corrects position only (the first depth batch)")
    ap.add_argument("--flow", default="avg", choices=sorted(rt.FLOW_MODES))
    ap.add_argument("--ov-config", default=os.path.join(ROOT, "sim/openvins_fc"))
    ap.add_argument("--cam-pitch", type=float, default=0.0, help="D430 tilted nose-down, deg (real: 0, level; 90 = "
                    "looking straight down, which also turns on sensor_noise.py --cam-down)")
    ap.add_argument("--exposure", type=float, default=0.008, help="IR exposure for the motion blur, s (bench default 8 ms)")
    ap.add_argument("--ir-fps", type=int, default=15, help="IR pair frame rate (D430 on USB 2: 15)")
    ap.add_argument("--mono", action="store_true",
                    help="OpenVINS on infra1 only (max_cameras 1); also init_max_disparity 15 px: mono static "
                         "init never succeeded otherwise (on the pad it sees no features, in a hover the "
                         "image moves > 4 px), 2026-11-22")
    ap.add_argument("--ov-param", action="append", default=[], help="KEY=VALUE override for OpenVINS")
    ap.add_argument("--dots", type=int, default=0, help="D430 IR projector on: dots drawn on the IR images (0 = off)")
    ap.add_argument("--dots-amp", type=float, default=60.0, help="dot brightness at 1 m, DN (60 ~ daylight guess)")
    ap.add_argument("--no-vio", action="store_true",
                    help="no OpenVINS: EKF on flow velocity + rangefinder only (EK3_SRC1_POSXY 0, VELXY 5), "
                         "position from the anchors alone")
    ap.add_argument("--vio-cut", type=float, default=0.0,
                    help="s after take-off from which VIO poses are no longer sent to the FC (OpenVINS keeps "
                         "running); 0 = never. Batch 9b: is it only the take-off window that matters?")
    ap.add_argument("--vio-vel-only", action="store_true",
                    help="EKF takes VIO velocity only (EK3_SRC1_POSXY 0); Bridge with sigma_rate 0.1 + realign 1")
    ap.add_argument("--iris-roll-gains", action="store_true", help="the iris-only roll gains of run_test.py")
    ap.add_argument("--policy", help="rl/runs/.../policy.npz: the RL policy flies the course legs (velocity "
                    "commands at 15 Hz, GUIDED) between the box and the pad; see docs/rl-policy.md")
    ap.add_argument("--policy-vmax", type=float, default=1.0, help="m/s speed cap given to the policy")
    ap.add_argument("--policy-no-lidar", action="store_true", help="the policy gets D430 depth only")
    ap.add_argument("--return-course", action="store_true",
                    help="t5/t6: fly back through the course (before 2026-11-24) instead of straight")
    ap.add_argument("--sysid", action="store_true",
                    help="velocity-step flight on the start field (fits rl/'s velocity-loop model)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--param", action="append", default=[])
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--tag")
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "p2p"))
    ap.add_argument("--timeout", type=float, default=1500)
    a = ap.parse_args()
    if shutil.which("ros2") is None:
        sys.exit("ros2 not found: run 'source scripts/env.sh' in this shell first")

    tag = a.tag or "%s_%s" % (a.task, a.anchors)
    out = os.path.join(os.path.abspath(a.out), tag)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    inst = a.instance
    course.write(os.path.join(out, "world"), a.mid_markers)
    make_models(os.path.join(out, "models"), inst, a)
    extra = dict(rt.FLOW_MODES[a.flow])
    if a.no_vio:
        # as run_test.py --no-vio: flow velocity is the only horizontal source
        extra.update({"EK3_SRC1_POSXY": 0, "EK3_SRC1_VELXY": 5, "EK3_SRC_OPTIONS": 0})
    else:
        extra["VISO_DELAY_MS"] = round(a.lag * 1000 + 5)
    if a.vio_vel_only:
        # VIO velocity only: its position (whose sigma only grows) never reaches the EKF; flow
        # velocity is still fused with it (EK3_SRC_OPTIONS bit 0)
        extra["EK3_SRC1_POSXY"] = 0
    extra.update({"WP_SPD": max(2.0, 1.5 * a.speed), "WP_ACC": 2.0, "MOT_THST_HOVER": 0.5})
    if a.fast:
        # the FC's shaping limits the correction towards the target, not the feed-forward; give it
        # room above the path's own accelerations, and a jerk limit that lets it follow an arc's
        # entry within ~0.3 s (PSC_JERK_NE default 5 m/s^3)
        extra.update({"WP_SPD": 1.5 * max(a.speed, a.speed_open or a.speed), "WP_ACC": max(2.0, a.a_lat + 1.5),
                      "PSC_JERK_NE": 12.0,
                      # SITL's defaults leave precision landing on: with no beacon LAND hovered 7 s in
                      # "PrecLand: Failsafe Measures" and drifted 1 m (batch 8). The real FC has it off.
                      "PLND_ENABLED": 0})
    if not a.iris_roll_gains:
        extra.update({"ATC_RAT_RLL_P": 0.135, "ATC_RAT_RLL_I": 0.135, "ATC_RAT_RLL_D": 0.0036})
    if a.flow_max:
        extra["EK3_FLOW_MAX"] = a.flow_max
    for kv in a.param:
        k, v = kv.split("=")
        extra[k] = float(v)
    params = rt.param_file(os.path.join(out, "params.parm"), extra)

    procs = rt.Procs(out)
    env = dict(os.environ)
    env["GZ_PARTITION"] = "p2p%d" % inst
    env["ROS_DOMAIN_ID"] = str(60 + inst)
    env["ROS_LOCALHOST_ONLY"] = "1"
    os.environ.update({k: env[k] for k in ("GZ_PARTITION", "ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY")})
    genv = rt.ros_free_env(env)
    genv["GZ_SIM_RESOURCE_PATH"] = ":".join([os.path.join(out, "models"), os.path.join(ROOT, "sim/models"),
                                             os.path.join(rt.APGZ, "models")])
    genv["GZ_SIM_SYSTEM_PLUGIN_PATH"] = ":".join([os.path.join(rt.APGZ, "build"), rt.GUST_BUILD])
    t_wall0 = time.time()
    events = []

    def say(s, t_sim=None):
        line = "[%6.1f wall %6.1f sim] %s" % (time.time() - t_wall0, t_sim or 0.0, s)
        print(line, flush=True)
        events.append(line)

    try:
        procs.start("gz", ["gz", "sim", "-s", "-r", "--headless-rendering", os.path.join(out, "world/world.sdf")], genv)
        if a.gui:
            # a Gazebo window on the same server (same GZ_PARTITION), camera chasing the drone.
            # It only watches: the run and its scores are the same, it costs some GPU.
            procs.start("gz_gui", ["gz", "sim", "-g"], genv)

            def follow():
                time.sleep(12)
                for srv, typ, req in (("/gui/follow", "gz.msgs.StringMsg", 'data: "ap_drone3kg"'),
                                      ("/gui/follow/offset", "gz.msgs.Vector3d", "x: -7.0, y: 3.0, z: 4.0")):
                    subprocess.run(["gz", "service", "-s", srv, "--reqtype", typ, "--reptype", "gz.msgs.Boolean",
                                    "--timeout", "3000", "--req", req], env=genv, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
            threading.Thread(target=follow, daemon=True).start()
        procs.start("bridge", ["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args",
                               "-p", "config_file:=" + os.path.join(HERE, "bridge_p2p.yaml")], env)
        sitl_dir = os.path.join(out, "sitl")
        os.makedirs(sitl_dir)
        defaults = ",".join([os.path.join(rt.AP, "Tools/autotest/default_params/copter.parm"),
                             os.path.join(rt.AP, "Tools/autotest/default_params/gazebo-iris.parm"),
                             os.path.join(out, "params.parm")])
        sitl_cmd = [os.environ.get("AP_SITL_BIN", rt.SITL_BINS["fast" if a.flow == "fast" else "avg"]),
                    "--model", "JSON:127.0.0.1", "--speedup", "1", "-I%d" % inst, "--defaults", defaults]
        from pymavlink import mavutil
        procs.start("sitl_boot1", sitl_cmd + ["-w"], env, cwd=sitl_dir)
        m = mavutil.mavlink_connection("tcp:127.0.0.1:%d" % (5760 + 10 * inst), source_system=255,
                                       autoreconnect=True, retries=60)
        m.wait_heartbeat(timeout=120)
        say("SITL boot 1 up")
        time.sleep(3)
        m.close()
        procs.stop("sitl_boot1")
        procs.start("sitl", sitl_cmd, env, cwd=sitl_dir)
        m = mavutil.mavlink_connection("tcp:127.0.0.1:%d" % (5760 + 10 * inst), source_system=255,
                                       autoreconnect=True, retries=60)
        m.wait_heartbeat(timeout=120)
        say("SITL up (sysid %d)" % m.target_system)
        procs.start("sensor_noise", ["python3", os.path.join(HERE, "sensor_noise.py"), "--light", "1.0",
                                     "--vib-acc", str(a.vib_acc), "--vib-gyr", str(a.vib_gyr),
                                     "--imu-delay", str(a.imu_delay), "--exposure", str(a.exposure),
                                     "--seed", str(a.seed + 4), "--dots", str(a.dots), "--dots-amp", str(a.dots_amp)]
                     + (["--cam-down"] if a.cam_pitch >= 60 else []), env)
        procs.start("mtf01", ["python3", os.path.join(HERE, "mtf01_sim.py"), "--port", str(5762 + 10 * inst),
                              "--scale", str(a.flow_scale[0]), str(a.flow_scale[1]), "--light", "1.0", "--seed", str(a.seed + 2)], env)
        cfg = os.path.abspath(a.ov_config)
        if a.cam_pitch:
            cfg = ov_config(cfg, os.path.join(out, "ov_config"), a.cam_pitch, cam_z(a))
        # OpenVINS starts only once the EKF origin is set (fly() calls this): setting the origin
        # applies the magnetic declination and turns the EKF heading (13 deg at SITL's site);
        # a VIO session aligned before that stays rotated against the EKF. On the ground outdoors
        # OpenVINS initialises at once (textured ground), so the first T4 run aligned at 77 deg
        # instead of 90 and every metre flown went 13 deg sideways (2026-11-21).
        ov_params = (["init_max_disparity=15.0"] if a.mono else []) + a.ov_param
        start_vio = lambda: procs.start("openvins", [
            "ros2", "run", "ov_msckf", "run_subscribe_msckf", "--ros-args", "-r", "__ns:=/ov_msckf",
            "-p", "use_sim_time:=true", "-p", "config_path:=%s/estimator_config.yaml" % cfg,
            "-p", "verbosity:=INFO", "-p", "use_stereo:=%s" % ("false" if a.mono else "true"),
            "-p", "max_cameras:=%d" % (1 if a.mono else 2)]
            + sum([["-p", kv.replace("=", ":=", 1)] for kv in ov_params], []) + [
            "-r", "/camera/infra1/image_rect_raw:=/camera/infra1/image_sim",
            "-r", "/camera/infra2/image_rect_raw:=/camera/infra2/image_sim"], env)
        if a.no_vio:
            start_vio = lambda: None
        result = fly(a, m, out, say, start_vio)
    finally:
        procs.stop()
    result.update({"tag": tag, "task": a.task, "anchors": a.anchors, "speed": a.speed, "mass": a.mass,
                   "wind": a.wind, "fans": a.fans, "vib": [a.vib_acc, a.vib_gyr], "imu_delay": a.imu_delay,
                   "mid_markers": a.mid_markers, "seed": a.seed, "cam_pitch": a.cam_pitch, "vio_fix": a.vio_fix, "vio_realign": a.vio_realign, "no_vio": a.no_vio, "vio_cut": a.vio_cut,
                   "vio_vel_only": a.vio_vel_only, "fast": a.fast, "speed_open": a.speed_open, "a_lat": a.a_lat,
                   "turn_back": a.turn_back, "flow_scale": a.flow_scale, "speed_gates": a.speed_gates, "flow_max": a.flow_max, "ff_lead": a.ff_lead, "depth_anchor": a.depth_anchor, "match_yaw": not a.no_match_yaw, "mono": a.mono, "dots": a.dots, "dots_amp": a.dots_amp, "exposure": a.exposure, "ir_fps": a.ir_fps,
                   "policy": a.policy, "policy_vmax": a.policy_vmax, "policy_lidar": not a.policy_no_lidar, "return_course": a.return_course,
                   "sysid": a.sysid,
                   "ov_config": os.path.basename(os.path.abspath(a.ov_config)), "wall_s": round(time.time() - t_wall0),
                   "events": events})
    json.dump(result, open(os.path.join(out, "summary.json"), "w"), indent=1)
    short = {k: v for k, v in result.items() if k not in ("events", "elements", "fix_count")}
    print("RESULT %s %s" % (tag, json.dumps(short)), flush=True)


def fly(a, m, out, say, start_vio):
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from pymavlink import mavutil
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from gz.transport13 import Node as GzNode
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.msgs10.laserscan_pb2 import LaserScan as GzScan

    rng = np.random.default_rng(a.seed + 100)
    rclpy.init()
    node = rclpy.create_node("p2p_test")
    st = {"t": None, "p": None, "R": None, "v": None}
    truth_h = History(keep=3.0)  # (x, y, z, roll, pitch, yaw) for the lidar skew
    ekf_h = History(keep=4.0)    # (n, e, d, roll, pitch, yaw)
    poses = []
    vf = a.vio_fix or a.vio_vel_only
    br = vm.Bridge(flow_check=True, sigma_rate=0.1 if vf else 0.0,
                   realign_after=1.0 if (vf or a.vio_realign) else 0.0)

    def on_gt(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
        R = quat_to_R(q.x, q.y, q.z, q.w)
        st["t"], st["p"], st["R"], st["v"] = t, np.array([p.x, p.y, p.z]), R, np.array([v.x, v.y, v.z])
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        truth_h.add(t, (p.x, p.y, p.z, roll, pitch, math.atan2(R[1, 0], R[0, 0])))

    def on_pose(msg):
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        poses.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, (p.x, p.y, p.z),
                      (o.x, o.y, o.z, o.w), list(msg.pose.covariance)))

    node.create_subscription(Odometry, "/sim/ground_truth/odom", on_gt, qos_profile_sensor_data)
    node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 50)
    from sensor_msgs.msg import Image as RosImage
    snap = {"ir": None, "t_ir": -1e9}

    def on_ir(msg):
        snap["ir"] = msg

    node.create_subscription(RosImage, "/camera/infra1/image_sim", on_ir, qos_profile_sensor_data)
    for kind in ("msckf", "slam"):
        node.create_subscription(PointCloud2, "/ov_msckf/points_" + kind,
                                 lambda msg, k=kind: br.on_features(k, msg.width * msg.height, st["t"] or 0.0), 5)

    markers = dict(course.MARKERS)
    if a.mid_markers:
        markers.update(course.MID_MARKERS)
    det = ArucoDetector(markers, a.aruco_lat)
    use_aruco = a.anchors in ("aruco", "both")
    use_lidar = a.anchors in ("lidar", "both")
    scans = []
    scan_lock = threading.Lock()
    depth = {"min": float("inf"), "t": 0.0, "img": None}

    def on_scan(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        pol["scan"] = (t, msg.angle_min, msg.angle_step, np.array(msg.ranges, np.float64))
        with scan_lock:
            scans.append((t, msg.angle_min, msg.angle_step, np.array(msg.ranges, np.float64)))

    def on_depth(msg):
        d = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
        depth["img"] = (msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9, d.copy())
        h, w = d.shape
        c = d[h // 3:2 * h // 3, w // 3:2 * w // 3]
        c = c[np.isfinite(c) & (c > 0.3)]
        depth["min"] = float(c.min()) if c.size else float("inf")
        depth["t"] = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9

    gz = GzNode()
    gz.subscribe(GzImage, "/belly/image", det.on_image)
    gz.subscribe(GzScan, "/lidar/scan", on_scan)
    gz.subscribe(GzImage, "/camera/depth", on_depth)
    matcher = LidarMatcher()
    dmatch = DepthMatcher()
    t_depth_done = -1.0
    n_depth = n_depth_match = 0
    # depth pixel rays (212 x 120, 87 deg), every 2nd pixel; optical frame x right, y down, z ahead
    fd = 106.0 / math.tan(1.518 / 2)
    vv, uu = np.mgrid[0:120:2, 0:212:2]
    ray_x, ray_y = ((uu - 105.5) / fd).ravel(), ((vv - 59.5) / fd).ravel()
    ph = math.radians(a.cam_pitch)
    R_bl = np.array([[math.cos(ph), 0, math.sin(ph)], [0, 1, 0], [-math.sin(ph), 0, math.cos(ph)]])
    R_bopt = R_bl @ np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # optical -> body
    p_bcam = np.array([0.14, 0.0, cam_z(a)])
    anchor = Anchor()
    # ---- RL policy (--policy) and velocity steps (--sysid)
    pol = {"scan": None, "net": None, "goals": None, "act": np.zeros(2), "t": -1.0, "rows": [], "ms": [],
           "vcmd": np.zeros(2), "sys_i": -1, "sys_t": 0.0, "sys_rows": [], "rand_t": -1.0}
    if a.policy:
        pol["net"] = rlp.Policy(a.policy)
        # the depth image the bridge gets: 212 x 120, 87 deg (bridge_p2p.yaml), as in the depth anchor
        pol["dbins"] = rlp.DepthBins(fd, fd, 105.5, 59.5, 212, 120, step=1, cam_pitch=ph)
        say("policy %s (%s), vmax %.1f m/s, lidar %s" % (a.policy, pol["net"].meta, a.policy_vmax,
                                                         "off" if a.policy_no_lidar else "on"))

    def vel_world(ek_vel):
        """EKF NED velocity -> world (x, y)."""
        return anchor._r() @ np.array([ek_vel[1], ek_vel[0]])

    def send_vel(v_w, alt):
        """GUIDED velocity-only target (world -> EKF), height held by a P loop on the EKF height:
        ArduPilot takes position, velocity or acceleration for all three axes, not a mix."""
        vn, ve = anchor.vel_to_ekf(v_w)
        h = -br.fc_pos[1][2] if br.fc_pos is not None else alt
        vd = -max(-0.5, min(0.5, 0.8 * (alt - h)))
        m.mav.set_position_target_local_ned_send(0, m.target_system, m.target_component,
                                                 mavutil.mavlink.MAV_FRAME_LOCAL_NED, 0b100111000111,
                                                 0, 0, 0, vn, ve, vd, 0, 0, 0, anchor.yaw_ekf(yaw_cmd), 0)

    def interval(msgid, hz):
        m.mav.command_long_send(m.target_system, m.target_component,
                                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msgid, 1e6 / hz, 0, 0, 0, 0, 0)

    def set_mode(num):
        m.mav.set_mode_send(m.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, num)

    def send_target(p_w, v_w, alt, a_w=None):
        n, e = anchor.to_ekf(p_w)
        vn, ve = anchor.vel_to_ekf(v_w)
        if a_w is None:
            m.mav.set_position_target_local_ned_send(0, m.target_system, m.target_component,
                                                     mavutil.mavlink.MAV_FRAME_LOCAL_NED, 0b100111000000,
                                                     n, e, -alt, vn, ve, 0, 0, 0, 0, anchor.yaw_ekf(yaw_cmd), 0)
        else:  # position + velocity + acceleration (--fast)
            an, ae = anchor.vel_to_ekf(a_w)
            m.mav.set_position_target_local_ned_send(0, m.target_system, m.target_component,
                                                     mavutil.mavlink.MAV_FRAME_LOCAL_NED, 0b100000000000,
                                                     n, e, -alt, vn, ve, 0, an, ae, 0, anchor.yaw_ekf(yaw_cmd), 0)

    steps = mission(a.task, a)
    rows, fixes = [], []
    phase, t_phase = "boot", None
    armed, mode = False, -1
    t_hb = t_req = t_cmd = t_row = t_send = 0.0
    step_i = -1
    step = None
    follower = None
    alt_cmd = course.ALT
    target = np.array(course.START)
    last_t = None
    fail = None
    t_takeoff = t_landed = None
    land_info = {}
    hold_err = {}
    statustext = open(os.path.join(out, "fc_statustext.log"), "w")
    wall0 = time.time()
    fix_count = {}
    n_lidar = 0
    lidar_last = None
    depth_stops = 0
    t_land_start = None
    land_fix_t = []
    vio_started = False
    n_scans = 0
    rejected = []
    relocks = 0
    search_i = -1
    t_search = 0.0
    step_t = {}
    acc_cmd = None
    snap_buf = {}
    snaps = 0
    yaw_cmd = 0.0  # world heading the drone is told to hold
    near_t = None
    mark_t = {}     # times of used ArUco fixes per marker id
    low_ok = False  # pick / drop hover: marker confirmed, go down to --handle-alt

    def ekf_now():
        if br.fc_pos is None or br.fc_yaw is None:
            return None
        n, e, d = br.fc_pos[1]
        return n, e, d, br.fc_yaw

    def next_step(now):
        nonlocal step_i, step, follower, t_phase, phase, alt_cmd, target, t_land_start, yaw_cmd, near_t, low_ok
        step_i += 1
        if step_i >= len(steps):
            return False
        step = steps[step_i]
        phase, t_phase = step[1], now
        near_t = None
        low_ok = False
        if a.turn_back:
            # face the way the drone flies: turn round in the hover over the pad and back over the
            # box, so the D430 sees the gates on the return legs too. Not recommended: during the
            # 60 deg/s turn the flow read +-2 rad/s of garbage and OpenVINS diverged, the EKF
            # velocity was ~1 m/s wrong for 2-3 s, the drone drifted 2 m off the pad with the
            # estimate on it, and the return legs hit the tunnel wall (batch 8e, 3 runs)
            if step[1].startswith(("drop", "return", "pad_low")):
                yaw_cmd = math.pi
            elif step[1].startswith(("pick", "course", "to_box", "start", "box")):
                yaw_cmd = 0.0
        if step[0] == "policy":
            pol["goals"] = rlp.Goals(step[2])
            pol["act"] = np.zeros(2)
            alt_cmd = step[3]
            step_t[step[1]] = now
        elif step[0] == "sysid":
            pol["sys_i"], pol["sys_t"] = 0, now
            step_t[step[1]] = now
        if step[0] == "path":
            if a.fast:
                wp = [q if len(q) == 3 else (q[0], q[1], 0.0) for q in step[2]]
                follower = Trajectory(wp, a.speed, a.speed_open or a.speed, a.a_lat, a.acc, a.ff_lead, a.speed_gates)
            else:
                follower = PathFollower(step[2], a.speed)
            alt_cmd = step[3]
            step_t[step[1]] = now
        elif step[0] == "hold":
            target = np.array(step[2], float)
            step_t[step[1]] = now
        elif step[0] == "land":
            target = np.array(course.PADS[step[2]], float)
            t_land_start = None
        say("step %s (%s)" % (step[1], step[0]), now)
        return True

    while True:
        rclpy.spin_once(node, timeout_sec=0.003)
        now = st["t"]
        r = m.recv_match(blocking=False)
        while r is not None:
            k = r.get_type()
            if k == "STATUSTEXT":
                statustext.write("%.2f %s\n" % (now or 0, r.text))
                statustext.flush()
                if any(s in r.text for s in ("EKF", "external nav", "optical flow", "Arm", "PreArm", "failsafe", "Crash")):
                    say("FC: " + r.text, now)
            elif k in ("ATTITUDE", "LOCAL_POSITION_NED", "OPTICAL_FLOW", "HEARTBEAT", "EKF_STATUS_REPORT"):
                d = r.to_dict()
                if k == "HEARTBEAT":
                    d = {"type": r.type}
                    if r.get_srcComponent() == 1 and r.type not in (6, 18):
                        armed = bool(r.base_mode & 128)
                        mode = r.custom_mode
                br.on_fc(k, r.get_srcSystem(), r.get_srcComponent(), d, now or 0.0)
                if k == "ATTITUDE" and now is not None:
                    st["att"] = (r.roll, r.pitch)
                if k == "LOCAL_POSITION_NED" and now is not None and br.fc_yaw is not None:
                    rp = st.get("att", (0.0, 0.0))
                    ekf_h.add(now, (r.x, r.y, r.z, rp[0], rp[1], br.fc_yaw))
            r = m.recv_match(blocking=False)
        if time.time() - wall0 > a.timeout:
            fail = "wall-clock timeout in %s" % phase
            break
        if now is None:
            continue
        if t_phase is None:
            t_phase = now
        dt = 0.0 if last_t is None else max(0.0, now - last_t)
        last_t = now
        while poses and now - poses[0][0] >= a.lag:
            s_, p_, q_, cov_ = poses.pop(0)
            if a.vio_cut > 0 and t_takeoff is not None and now - t_takeoff > a.vio_cut:
                continue
            br.on_pose(s_, p_, q_, cov_, now)
        for f in br.out():
            m.write(f)
        if now - t_hb > 1.0:
            m.mav.heartbeat_send(6, 8, 0, 0, 0)
            t_hb = now
        if now - t_req > 5.0:
            for msgid, hz in ((30, 50), (32, 50), (100, 20), (193, 5)):
                interval(msgid, hz)
            t_req = now
        flying = phase not in ("boot", "arm")

        # ---- anchors
        for (t_rdy, t_img, mid, p_wb, yaw_w, px) in det.ready(now):
            ek = ekf_h.at(t_img)
            if ek is None or not flying:
                continue
            tr = truth_h.at(t_img)
            est_before = anchor.to_world(ek[0], ek[1])
            used = use_aruco and abs(np.linalg.norm(p_wb[:2] - est_before)) < 1.5 + (2.0 if fix_count.get(mid, 0) == 0 else 0)
            if use_aruco and not used:
                # many rejected fixes that agree with each other: the estimate jumped, not the
                # marker. Re-lock onto them (T2, 2026-11-22: a 3.4 m EKF jump, then every fix
                # was rejected for the rest of the flight).
                rejected.append((now, p_wb[:2] - est_before))
                rejected[:] = [r_ for r_ in rejected if now - r_[0] < 2.0]
                if len(rejected) >= 8:
                    d_ = np.array([r_[1] for r_ in rejected])
                    if np.linalg.norm(d_.std(0)) < 0.3:
                        anchor.update(ek[0], ek[1], ek[5], p_wb[:2], yaw_w, 1.0, 0.0, max_step=1e9)
                        say("ArUco re-lock on id %d: estimate was %.2f m off" % (mid, float(np.linalg.norm(d_.mean(0)))), now)
                        relocks += 1
                        rejected[:] = []
                        used = True
            if used and a.fast and br.fc_pos is not None:
                # only when calm: arriving at the pad at 4 m/s, a snap and the per-fix corrections
                # landed while the drone braked at 20-26 deg pitch; each moved the FC's target, and
                # the drone swung +-1.5 m round the pad for 13 s with the correction chasing it
                # (batch 8g, f6d_v3o4_s2). The fix itself is fine at speed; the outer loop is not.
                v_ = br.fc_pos[2]
                rp_ = st.get("att", (0.0, 0.0))
                calm = math.hypot(v_[0], v_[1]) < 1.0 and max(abs(rp_[0]), abs(rp_[1])) < math.radians(15)
                if not calm:
                    used = False
            if used and a.fast:
                # snap: 5 fixes of one marker within 1 s that agree within 0.1 m and say the
                # estimate is > 0.25 m off -> move it there at once (one step of the FC's target,
                # not the continuous outer loop that swung at gain 0.5). After the 20 m open leg
                # to the pad at 3 m/s the estimate was 1.3 m off and the 0.05 m/fix correction
                # had not taken it out by touchdown (batch 8: landing 1.5-1.7 m off).
                sb = snap_buf.setdefault(mid, [])
                sb.append((now, p_wb[:2] - est_before))
                sb[:] = [x_ for x_ in sb if now - x_[0] < 1.0]
                if len(sb) >= 5:
                    d_ = np.array([x_[1] for x_ in sb])
                    if np.linalg.norm(d_.std(0)) < 0.1 and np.linalg.norm(d_.mean(0)) > 0.25:
                        anchor.shift(d_.mean(0))
                        say("ArUco snap on id %d: estimate was %.2f m off" % (mid, float(np.linalg.norm(d_.mean(0)))), now)
                        snaps += 1
                        sb[:] = []
                        est_before = anchor.to_world(ek[0], ek[1])
            if used:
                anchor.update(ek[0], ek[1], ek[5], p_wb[:2], yaw_w, a.k_aruco, a.k_aruco / 3)
                fix_count[mid] = fix_count.get(mid, 0) + 1
                if step is not None and step[0] == "land" and mid == step[2]:
                    land_fix_t.append(now)
                mark_t.setdefault(mid, []).append(now)
            fixes.append((now, t_img, "aruco", mid, p_wb[0], p_wb[1], p_wb[2], yaw_w,
                          tr[0] if tr is not None else float("nan"), tr[1] if tr is not None else float("nan"),
                          tr[2] if tr is not None else float("nan"), tr[5] if tr is not None else float("nan"),
                          px, int(used)))
        with scan_lock:
            todo, scans[:] = list(scans), []
        n_scans += len(todo)
        for (t_scan, a0, da, ranges) in todo:
            if not flying or ekf_h.at(t_scan) is None or truth_h.at(t_scan - 0.17) is None:
                continue
            ek0 = ekf_h.at(t_scan)
            if not matcher.near_any(anchor.to_world(ek0[0], ek0[1])):
                continue
            N = len(ranges)
            T = 1.0 / 6.0
            tr_end = truth_h.at(t_scan)
            R_end = euler_to_R(tr_end[3], tr_end[4], tr_end[5])
            pw_list, z_list = [], []
            for i in range(N):
                rr = ranges[i]
                if not np.isfinite(rr) or rr < 0.1 or rr > 7.9:
                    continue
                ang = a0 + i * da
                b = np.array([rr * math.cos(ang), rr * math.sin(ang), 0.12])
                w = tr_end[:3] + R_end @ b  # world point Gazebo hit at t_scan
                ti = t_scan - T + (i + 0.5) / N * T if not a.no_skew else t_scan
                # what the spinning lidar reports: that point in the body frame at its own time
                tri = truth_h.at(ti)
                Ri = euler_to_R(tri[3], tri[4], tri[5])
                bi = Ri.T @ (w - tri[:3])
                # mission side: place it with the EKF pose at its time (or at the scan stamp)
                eki = ekf_h.at(ti if not a.no_deskew else t_scan)
                yaw_w = anchor.yaw_world(eki[5])
                Re = euler_to_R(eki[3], -eki[4], yaw_w)  # NED pitch up + -> FLU pitch about y left
                pe = anchor.to_world(eki[0], eki[1])
                pw = np.array([pe[0], pe[1], -eki[2]]) + Re @ bi
                if pw[2] < 0.3:
                    continue
                pw_list.append(pw[:2])
                z_list.append(pw[2])
            if len(pw_list) < 12:
                continue
            sens_l = anchor.to_world(ek0[0], ek0[1])
            dp, dyaw_l, n_used, rank = matcher.match(np.array(pw_list), np.array(z_list), sens_l)
            tr = truth_h.at(t_scan)
            ek = ekf_h.at(t_scan)
            est = anchor.to_world(ek[0], ek[1])
            if dp is not None and np.linalg.norm(dp) < 1.0:
                if use_lidar:
                    # heading first, about the drone (0.2 of it, <= 0.3 deg per scan), then position
                    if not a.no_match_yaw:
                        anchor.rotate(max(-YAW_STEP, min(YAW_STEP, 0.2 * dyaw_l)), sens_l)
                    s_ = a.k_lidar * dp
                    L_ = float(np.linalg.norm(s_))
                    anchor.shift(s_ * min(1.0, 0.1 / max(L_, 1e-9)))  # <= 0.1 m per scan (0.6 m/s)
                    n_lidar += 1
                lidar_last = (now, n_used, rank)
                fixes.append((now, t_scan, "lidar", rank, est[0] + dp[0], est[1] + dp[1], n_used, 0.0,
                              tr[0], tr[1], tr[2], tr[5], 0, int(use_lidar)))

        # ---- depth anchor (5 Hz): D4xx depth noise ~ 0.08 px disparity -> sigma 0.0077 Z^2 m at
        #      424 px / 50 mm, holes where Z > 6 m; each point placed with the EKF pose at the frame
        if flying and depth["img"] is not None and depth["img"][0] - t_depth_done >= 0.2:
            t_d, dimg = depth["img"]
            t_depth_done = t_d
            ekd = ekf_h.at(t_d)
            if ekd is not None:
                pe = anchor.to_world(ekd[0], ekd[1])
                if dmatch.near_any(pe):
                    n_depth += 1
                    Z = dimg[0:120:2, 0:212:2].ravel().astype(np.float64)
                    ok = np.isfinite(Z) & (Z > 0.3) & (Z < 6.0)
                    Z = Z[ok]
                    Z = Z + rng.normal(0, 1, Z.shape) * 0.0077 * Z * Z
                    pc = np.stack([ray_x[ok] * Z, ray_y[ok] * Z, Z], 1)
                    Re = euler_to_R(ekd[3], -ekd[4], anchor.yaw_world(ekd[5]))
                    pw = np.array([pe[0], pe[1], -ekd[2]]) + (Re @ (p_bcam[:, None] + R_bopt @ pc.T)).T
                    keep = pw[:, 2] > 0.3
                    pw, Zk = pw[keep], Z[keep]
                    if len(pw) > 1500:
                        sel = rng.choice(len(pw), 1500, replace=False)
                        pw, Zk = pw[sel], Zk[sel]
                    sensor = np.array([pe[0], pe[1], -ekd[2]]) + Re @ p_bcam
                    if len(pw) >= 30:
                        wts = 1.0 / (0.02 + 0.0077 * Zk * Zk) ** 2
                        dp, dyaw_d, nu, rk = dmatch.match(pw, wts, sensor)
                        if dp is not None and np.linalg.norm(dp) < 1.0 and abs(dyaw_d) < math.radians(15):
                            n_depth_match += 1
                            if a.depth_anchor:
                                if not a.no_match_yaw:
                                    anchor.rotate(max(-YAW_STEP, min(YAW_STEP, 0.2 * dyaw_d)), sensor[:2])
                                s_ = a.k_depth * dp
                                L_ = float(np.linalg.norm(s_))
                                anchor.shift(s_ * min(1.0, 0.1 / max(L_, 1e-9)))  # <= 0.1 m per frame
                            trd = truth_h.at(t_d)
                            fixes.append((now, t_d, "depth", rk, pe[0] + dp[0], pe[1] + dp[1], nu, 0.0,
                                          trd[0], trd[1], trd[2], trd[5], 0, int(a.depth_anchor)))

        el = now - t_phase
        ek = ekf_now()
        est_w = anchor.to_world(ek[0], ek[1]) if ek else None

        # ---- flight state machine
        if phase == "boot":
            if not vio_started and el > 10 and br.fc_yaw is not None:
                m.mav.set_gps_global_origin_send(m.target_system, int(-35.363262e7), int(149.165237e7), 584000, 0)
                if el > 14:  # origin sent a few times, heading settled: now start VIO
                    start_vio()
                    vio_started = True
                    say("EKF origin set; " + ("no VIO" if a.no_vio else "OpenVINS started"), now)
            if vio_started and el > 30 and br.fc_pos is not None and (br.ekf_flags & 0x18) and st["p"] is not None:
                say("EKF flags 0x%x: GUIDED, arm" % br.ekf_flags, now)
                set_mode(4)
                phase, t_phase = "arm", now
            elif el > 150:
                fail = "never ready (EKF flags 0x%x)" % br.ekf_flags
                break
        elif phase == "arm":
            if armed and ek is not None:
                # where the team put the drone: the start H, facing +x, within 5 cm / 2 deg
                p0 = np.array(course.START) + rng.normal(0, 0.05, 2)
                anchor.init(ek[0], ek[1], ek[3], p0, math.radians(rng.normal(0, 2.0)))
                say("armed; anchor from placement, takeoff %.1f m" % course.ALT, now)
                m.mav.command_long_send(m.target_system, m.target_component, 22, 0, 0, 0, 0, 0, 0, 0, course.ALT)
                phase, t_phase, t_cmd = "climb", now, now
                t_takeoff = now
            elif now - t_cmd > 2:
                if mode != 4:
                    set_mode(4)
                else:
                    m.mav.command_long_send(m.target_system, m.target_component, 400, 0, 1, 0, 0, 0, 0, 0, 0)
                t_cmd = now
            if el > 60:
                fail = "could not arm"
                break
        elif phase == "climb":
            alt = st["p"][2] - 0.195
            if not armed and now - t_cmd > 3:
                phase, t_phase = "arm", now
            elif alt < 0.2 and now - t_cmd > 4:
                m.mav.command_long_send(m.target_system, m.target_component, 22, 0, 0, 0, 0, 0, 0, 0, course.ALT)
                t_cmd = now
            elif alt > course.ALT - 0.25 and el > (2 if a.fast else 5):
                next_step(now)
            elif el > 40:
                fail = "takeoff failed"
                break
        elif step is not None and step[0] == "hold":
            handle = a.fast and step[1].startswith(("pick", "drop"))
            alt_h = step[3]
            if handle:
                # stay where the belly camera sees the marker (2.0 m: +-1.1 m along x; the 0.10 m
                # box marker only from <= 1.3 m) until 3 calm fixes of it in 1.5 s, then go down.
                # At 1.0 m it sees +-0.6 m along x: the estimate was 0.9 m off after the open leg,
                # the pad marker never came into view and the hover took the estimate as the spot
                # (batch 8j, f6g_s2, then hit gate 2)
                mk = 10 if step[1].startswith("drop") else 2
                if len([t_ for t_ in mark_t.get(mk, []) if now - t_ < 1.5]) >= 3:
                    low_ok = True
                off_h = np.zeros(2)
                if not low_ok:
                    # pad: 2.6 m (+-1.46 m along x; at 2.1 m a drone 1.0 m off along x had the
                    # marker half out of the frame for 10 s, f6h_s3 drop 3), after 3 s unseen the
                    # landing's search pattern, a point every 2 s
                    alt_h = 2.6 if mk == 10 else 1.3
                    k_ = int((el - 3.0) // 2.0)
                    if mk == 10 and 0 <= k_ < len(SEARCH):
                        off_h = np.array(SEARCH[k_], float)
            else:
                off_h = np.zeros(2)
            if now - t_send > 0.1:
                send_target(target + off_h, (0.0, 0.0), alt_h)
                t_send = now
            if el > step[4] - (1.0 if a.fast else 2.0) and st["p"] is not None:
                hold_err.setdefault(step[1], []).append(float(np.linalg.norm(st["p"][:2] - target)))
            end_ok = True
            if a.fast and est_w is not None and ek is not None and step[1].startswith(("pick", "drop", "box", "pad_low")):
                # a pick-up / put-down needs the drone on the spot and turned: leave only once
                # the estimate has been within 0.15 m of the target for 1 s and the heading
                # within 15 deg (at most --pick-s / --drop-s + 5 s); the clock that counts
                # starts when it first gets there
                yaw_err = abs(wrap(anchor.yaw_world(ek[3]) - yaw_cmd))
                if np.linalg.norm(est_w - target) < 0.15 and yaw_err < math.radians(15):
                    near_t = now if near_t is None else near_t
                else:
                    near_t = None
                end_ok = (near_t is not None and now - near_t >= 1.0 and low_ok and -ek[2] < step[3] + 0.25) or el > step[4] + 15.0
                if near_t is None and el > step[4] - 1.0:
                    hold_err.pop(step[1], None)  # score only the last second before leaving
            if el > step[4] and end_ok and not next_step(now):
                break
        elif step is not None and step[0] == "policy":
            if now - pol["t"] >= 1.0 / 15 - 0.002 and ek is not None and br.fc_pos is not None:
                pol["t"] = now
                t0 = time.perf_counter()
                v_w = vel_world(br.fc_pos[2])
                yaw_w = anchor.yaw_world(ek[3])
                rp_ = st.get("att", (0.0, 0.0))
                G = pol["goals"]
                G.update(est_w, v_w)
                if G.done:
                    say("policy: final goal reached", now)
                    send_vel(np.zeros(2), alt_cmd)
                    target = np.array(step[2][-1][:2])
                    if not next_step(now):
                        break
                    continue
                g1, g2 = G.current()
                target = np.array(g1[:2])
                db = np.full(rlp.N_DEPTH, np.inf)
                if depth["img"] is not None and now - depth["img"][0] < 0.3:
                    Z = depth["img"][1].astype(np.float64)
                    fin_ = np.isfinite(Z)
                    Z[fin_] += rng.normal(0, 1, int(fin_.sum())) * 0.0077 * Z[fin_] ** 2  # D4xx noise, as the depth anchor
                    db = pol["dbins"].bins(Z, rp_[0], rp_[1], -ek[2])
                lb = None
                if not a.policy_no_lidar and pol["scan"] is not None and now - pol["scan"][0] < 0.5:
                    _, a0, da, rr = pol["scan"]
                    lb = rlp.lidar_bins(a0 + da * np.arange(len(rr)), rr)
                elif not a.policy_no_lidar:
                    lb = np.full(rlp.N_LIDAR, np.inf)
                o = rlp.build_obs(est_w, v_w, yaw_w, rp_[0], rp_[1], g1, g2, a.policy_vmax, pol["act"], db, lb)
                act = pol["net"](o)
                pol["act"] = act
                v_cmd = rlp.rot2(yaw_w) @ rlp.action_to_vel(act, a.policy_vmax)
                pol["vcmd"] = v_cmd
                send_vel(v_cmd, alt_cmd)
                t_send = now
                pol["ms"].append((time.perf_counter() - t0) * 1e3)
                p_ = st["p"]
                pol["rows"].append((now, phase, G.i, p_[0], p_[1], est_w[0], est_w[1], v_w[0], v_w[1], v_cmd[0],
                                    v_cmd[1], float(np.min(db)), float(np.min(lb)) if lb is not None else float("nan"),
                                    pol["ms"][-1]))
            if el > 400:
                fail = "policy %s timed out at goal %d" % (phase, pol["goals"].i)
                break
        elif step is not None and step[0] == "sysid":
            if now - pol["t"] >= 1.0 / 15 - 0.002 and br.fc_pos is not None:
                pol["t"] = now
                k = pol["sys_i"]
                cur = SYSID[k]
                if cur[0] == "rand":
                    dur = cur[1]
                    # a policy-like command: new random velocity every 0.4-1.2 s, pulled back to the H
                    if now >= pol["rand_t"]:
                        pw = st["p"][:2]
                        pol["vcmd"] = np.clip(rng.uniform(-1.5, 1.5, 2) - 0.25 * pw, -2, 2)
                        pol["rand_t"] = now + rng.uniform(0.4, 1.2)
                    v_cmd = pol["vcmd"]
                else:
                    dur = cur[2]
                    v_cmd = np.array(cur[:2], float)
                send_vel(v_cmd, alt_cmd)
                t_send = now
                vt = st["R"] @ st["v"]  # odometry twist is in the body frame
                rp_ = st.get("att", (0.0, 0.0))
                ve = vel_world(br.fc_pos[2])
                pol["sys_rows"].append((now, v_cmd[0], v_cmd[1], st["p"][0], st["p"][1], st["p"][2], vt[0], vt[1],
                                        ve[0], ve[1], rp_[0], rp_[1]))
                if now - pol["sys_t"] > dur:
                    pol["sys_i"] += 1
                    pol["sys_t"] = now
                    if pol["sys_i"] >= len(SYSID):
                        target = np.array(course.START, float)
                        if not next_step(now):
                            break
        elif step is not None and step[0] == "path":
            lag = float(np.linalg.norm(est_w - follower.at(follower.s)[0])) if est_w is not None else 0.0
            blocked = depth["min"] < 0.6 and now - depth["t"] < 0.3
            if blocked:
                depth_stops += 1
            if a.fast:
                # counted only: a stop from 3 m/s takes 2 m, and passing a wall in an arc tripped
                # it 52 times in batch 8's first run (each one a 0 -> full speed step)
                blocked = False
            out_ = follower.step(0.0 if blocked else dt, lag)
            pos, vel = out_[0], out_[1]
            if a.fast:
                # 20 Hz: at 3 m/s a 0.1 s old target is 0.3 m behind
                acc_cmd = out_[2] if not blocked else np.zeros(2)
            if now - t_send > (0.05 if a.fast else 0.1):
                send_target(pos, vel if not blocked else (0.0, 0.0), alt_cmd, acc_cmd if a.fast else None)
                t_send = now
            if follower.done() and (lag < 0.25 or el > follower.L / max(a.speed, 0.1) + 30):
                target = np.array(follower.p[-1])
                if not next_step(now):
                    break
            elif el > follower.L / max(a.speed, 0.1) * 3 + 60:
                fail = "path %s stuck (s %.1f of %.1f m)" % (phase, follower.s, follower.L)
                break
        elif step is not None and step[0] == "land":
            pad = target
            seen = [t_ for t_ in land_fix_t if now - t_ < 3.0]
            if t_land_start is None and not seen and el > 3 and (search_i >= 0 or el < 30):
                # no fix of the pad's marker: search around its estimated position at 2.5 m (the
                # belly camera then sees ~5 x 2.8 m). After the 91 m straight leg the estimate was
                # 3.6-8 m off and the marker never came into view (2026-11-22).
                if search_i < 0 or now - t_search > 3.0:
                    search_i += 1
                    t_search = now
                    if search_i >= len(SEARCH):
                        fail = "pad %d marker not found" % step[2]
                        break
                    say("searching for pad %d: point %d" % (step[2], search_i), now)
                off = np.array(SEARCH[search_i])
                if now - t_send > 0.1:
                    send_target(pad + off, (0.0, 0.0), 2.5)
                    t_send = now
                if search_i >= 0:
                    t_phase = now - 3.0  # restart the descent timer when the marker shows up
            elif t_land_start is None:
                # descend to 1.2 m over the pad's estimated position, let the marker refine it
                a_cmd = max(1.2, course.ALT - 0.5 * el)
                if now - t_send > 0.1:
                    send_target(pad, (0.0, 0.0), a_cmd)
                    t_send = now
                recent = [t for t in land_fix_t if now - t < 1.5]
                close = est_w is not None and np.linalg.norm(est_w - pad) < 0.15
                if a_cmd <= 1.2 and ((len(recent) >= 3 and close and el > 4) or el > 12):
                    land_info = {"fixes_recent": len(recent),
                                 "est_err_at_land": round(float(np.linalg.norm(est_w - st["p"][:2])), 3)}
                    set_mode(9)
                    t_land_start = now
                    say("LAND over pad %d (marker fixes in last 1.5 s: %d)" % (step[2], len(recent)), now)
            else:
                if not armed and now - t_land_start > 3:
                    t_landed = now
                    break
                if now - t_land_start > 30:
                    fail = "did not land"
                    break
        # ---- snapshots (IR left + belly) every 20 s in flight, for looking at what the cameras see
        if flying and now - snap["t_ir"] > 20 and snap["ir"] is not None:
            import cv2
            snap["t_ir"] = now
            mm = snap["ir"]
            cv2.imwrite(os.path.join(out, "snap_ir_%03d.png" % int(now)),
                        np.frombuffer(mm.data, np.uint8).reshape(mm.height, mm.width))
            if det.last is not None:
                cv2.imwrite(os.path.join(out, "snap_belly_%03d.jpg" % int(now)), det.last[::2, ::2])
        # ---- record
        if flying and now - t_row >= 0.05 and st["p"] is not None:
            t_row = now
            p = st["p"]
            carrot = follower.at(follower.s)[0] if (step is not None and step[0] == "path") else target
            clr, who = clearance(p)
            vio_q = br.last.get("q", 0)
            rows.append((now, phase, p[0], p[1], p[2], est_w[0] if est_w is not None else float("nan"),
                         est_w[1] if est_w is not None else float("nan"), carrot[0], carrot[1], vio_q,
                         br.ekf_flags, br.sessions, clr, who, depth["min"], anchor.th, anchor.t[0], anchor.t[1],
                         sum(fix_count.values()), n_lidar, (br.last.get("why") or "").split(" ")[0],
                         br.feats.get("msckf", (0, -1))[1], br.feats.get("slam", (0, -1))[1],
                         *(anchor.to_world(br.last["pos"][0], br.last["pos"][1]) if br.last.get("pos") is not None
                           else (float("nan"), float("nan")))))
            if clr < -0.05 and not fail:
                say("CONTACT with %s (clearance %.2f m)" % (who, clr), now)
            if step is not None and (step[0] != "land" or t_land_start is None) and p[2] < 0.35 and el > 3:
                fail = "fell / landed during %s" % phase
                break
            if not (-15 < p[0] < 115 and -15 < p[1] < 32):
                fail = "flew away (%.1f, %.1f) in %s" % (p[0], p[1], phase)
                break
    statustext.close()
    node.destroy_node()
    rclpy.shutdown()
    with open(os.path.join(out, "track.csv"), "w") as f:
        f.write("t,phase,x,y,z,est_x,est_y,tgt_x,tgt_y,vio_q,ekf_flags,vio_sessions,clearance,nearest,"
                "depth_min,anchor_th,anchor_tx,anchor_ty,n_aruco,n_lidar,vio_why,n_msckf,n_slam,vio_x,vio_y\n")
        for r in rows:
            f.write("%.3f,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%.3f,%s,%.2f,%.4f,%.3f,%.3f,%d,%d,%s,%d,%d,%.3f,%.3f\n" % r)
    with open(os.path.join(out, "fixes.csv"), "w") as f:
        f.write("t,t_meas,kind,id_or_rank,x,y,z_or_n,yaw,true_x,true_y,true_z,true_yaw,px,used\n")
        for r in fixes:
            f.write("%.3f,%.3f,%s,%d,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%.3f,%.4f,%.1f,%d\n" % r)
    if pol["sys_rows"]:
        with open(os.path.join(out, "sysid.csv"), "w") as f:
            f.write("t,cmd_x,cmd_y,x,y,z,vx,vy,ekf_vx,ekf_vy,roll,pitch\n")
            for r in pol["sys_rows"]:
                f.write("%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f\n" % r)
    if pol["rows"]:
        with open(os.path.join(out, "policy.csv"), "w") as f:
            f.write("t,phase,goal_i,x,y,est_x,est_y,vx,vy,cmd_x,cmd_y,depth_min,lidar_min,ms\n")
            for r in pol["rows"]:
                f.write("%.3f,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f\n" % r)
    res = score(rows, fail, a)
    if pol["ms"]:
        res["policy_ms_med"] = round(float(np.median(pol["ms"])), 2)
    res["fix_count"] = {str(k): v for k, v in fix_count.items()}
    res["n_aruco"] = sum(fix_count.values())
    res["n_lidar"] = n_lidar
    res["n_scans"] = n_scans
    res["n_lidar_match"] = sum(1 for x in fixes if x[2] == "lidar")
    res["n_depth_frames"] = n_depth
    res["n_depth_match"] = n_depth_match
    for kind in ("lidar", "depth"):
        fx = [x for x in fixes if x[2] == kind]
        if fx:  # how far the corrected position is from the truth, per fix
            e = [math.hypot(x[4] - x[8], x[5] - x[9]) for x in fx]
            res[kind + "_fix_err_med"] = round(float(np.median(e)), 3)
    res["belly_frames"] = det.n_frames
    res["depth_stops"] = depth_stops
    res["relocks"] = relocks
    res["snaps"] = snaps
    res["search_points"] = search_i + 1
    res["hold_err"] = {k: round(float(np.mean(v)), 3) for k, v in hold_err.items()}
    if t_takeoff is not None:
        res["step_t"] = {k: round(v - t_takeoff, 1) for k, v in step_t.items()}
    res.update(land_info)
    if t_takeoff is not None and t_landed is not None:
        res["flight_s"] = round(t_landed - t_takeoff, 1)
    if st["p"] is not None and t_landed is not None:
        pad = course.PADS[steps[-1][2]]
        res["land_err"] = round(float(np.linalg.norm(st["p"][:2] - np.array(pad))), 3)
    ar = [x for x in fixes if x[2] == "aruco"]
    if ar:
        e = [math.hypot(x[4] - x[8], x[5] - x[9]) for x in ar]
        ey = [abs(wrap(x[7] - x[11])) for x in ar]
        res["aruco_fix_err_med"] = round(float(np.median(e)), 3)
        res["aruco_yaw_err_med_deg"] = round(math.degrees(float(np.median(ey))), 2)
    return res


OBST = course.obstacles()
YAW_STEP = math.radians(0.3)  # heading correction cap per lidar scan / depth frame
YAW_COND = 0.012  # weakest / strongest information before yaw is estimated: a lone building corner
#                  3-6 m away 0.007 (no), the gate frame from 2-5 m 0.014-0.053 (yes)
SEARCH = [(0, 0), (2.5, 0), (2.5, 2.5), (0, 2.5), (-2.5, 2.5), (-2.5, 0), (-2.5, -2.5), (0, -2.5), (2.5, -2.5),
          (5, 0), (5, 5), (0, 5), (-5, 5), (-5, 0), (-5, -5), (0, -5), (5, -5)]


def clearance(p):
    """Distance from the drone centre to the nearest obstacle box, minus the drone's radius."""
    best, who = 1e9, ""
    for name, cx, cy, cz, sx, sy, sz in OBST:
        d = np.maximum(np.abs(p - np.array([cx, cy, cz])) - np.array([sx, sy, sz]) / 2, 0.0)
        dist = float(np.linalg.norm(d))
        if dist < best:
            best, who = dist, name
    return best - course.DRONE_R, who


def score(rows, fail, a):
    res = {"fail": fail}
    if not rows:
        return res
    T = np.array([[r[0], r[2], r[3], r[4], r[5], r[6]] for r in rows])
    t, x, y, z, ex, ey = T.T
    fl = np.array([r[1] not in ("climb",) for r in rows])
    err = np.hypot(ex - x, ey - y)
    ok = np.isfinite(err) & fl
    if ok.any():
        res["est_err_max"] = round(float(err[ok].max()), 3)
        res["est_err_mean"] = round(float(err[ok].mean()), 3)
    fly_rows = [r for r in rows if r[1] != "climb"]
    if fly_rows:
        res["vio_fused_pct"] = round(100.0 * sum(r[9] >= 50 for r in fly_rows) / len(fly_rows))
        why = [r[20] or "?" for r in fly_rows if r[9] < 50]
        if why:
            res["vio_low_q_why"] = {k: round(100.0 * why.count(k) / len(fly_rows)) for k in sorted(set(why))}
    clr = np.array([r[12] for r in rows])
    i = int(np.argmin(clr))
    res["min_clearance"] = round(float(clr[i]), 3)
    res["min_clearance_at"] = rows[i][13]
    elems = {}

    def uniq(base):
        """gate1, gate1_back, gate1_3, gate1_4, ... (t5 kept the _back name)"""
        if base not in elems:
            return base
        if base + "_back" not in elems:
            return base + "_back"
        k = 3
        while "%s_%d" % (base, k) in elems:
            k += 1
        return "%s_%d" % (base, k)

    def crossing(axis_vals, c, other):
        """(index, interpolation weight) of each time the track crosses value c."""
        out = []
        for k in range(len(axis_vals) - 1):
            a0, a1 = axis_vals[k] - c, axis_vals[k + 1] - c
            if a0 == a1 or a0 * a1 > 0:
                continue
            w = a0 / (a0 - a1)
            out.append((k, w))
        return out

    for gi, (gx, gy) in enumerate(course.GATES):
        for k, w in crossing(x, gx, y):
            if abs(y[k] - gy) > 4:
                continue
            yy = y[k] + w * (y[k + 1] - y[k])
            zz = z[k] + w * (z[k + 1] - z[k])
            e = err[k] if np.isfinite(err[k]) else float("nan")
            dy, dz = yy - gy, zz - course.GATE_Z
            name = uniq("gate%d" % (gi + 1))
            elems[name] = {"dy": round(float(dy), 3), "dz": round(float(dz), 3), "est_err": round(float(e), 3),
                           "pass": bool(abs(dy) < 1 - course.DRONE_R and abs(dz) < 1 - course.DRONE_R)}
    tx, ty = course.TUNNEL
    inside = (x > tx - 1.5) & (x < tx + 1.5) & (np.abs(y - ty) < 3)
    if inside.any():
        dy = np.abs(y[inside] - ty)
        zc = z[inside]
        elems["tunnel"] = {"dy_max": round(float(dy.max()), 3), "z_min": round(float(zc.min()), 3),
                           "z_max": round(float(zc.max()), 3), "est_err": round(float(np.nanmax(err[inside])), 3),
                           "pass": bool(dy.max() < 1.5 - course.DRONE_R and zc.min() > course.DRONE_R
                                        and zc.max() < 3 - course.DRONE_R)}
    for gi, (gx, gy) in enumerate(course.GAPS):
        for k, w in crossing(y, gy, x):
            if abs(x[k] - gx) > 2.5:
                continue
            xx = x[k] + w * (x[k + 1] - x[k])
            name = uniq("gap%d" % (gi + 1))
            elems[name] = {"dx": round(float(xx - gx), 3), "est_err": round(float(err[k]), 3),
                           "pass": bool(abs(xx - gx) < 1.3 - course.DRONE_R)}
    res["elements"] = elems
    res["elements_passed"] = "%d/%d" % (sum(v["pass"] for v in elems.values()), len(elems))
    if elems:
        g = [abs(v["dy"]) for k, v in elems.items() if k.startswith("gate")]
        if g:
            res["gate_dy_max"] = round(max(g), 3)
    return res


if __name__ == "__main__":
    sys.exit(main())
