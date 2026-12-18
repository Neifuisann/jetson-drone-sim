#!/usr/bin/env python3
"""Fly the Kakute T810 in PX4 SIH (no Gazebo) with noisy vision odometry, and keep the log.

Why (2026-12-14): Takeoff mode tilted 6.9-9.0 deg at MPC_JERK_AUTO 8 on the real drone (log146-148) but
not in the Gazebo runs (docs/auto-takeoff-land.md section 8). Below 1 m above lift-off PX4 copies the EKF's
horizontal velocity into the take-off trajectory every cycle, so the tilt comes from estimate noise, and the
Gazebo runs had clean sim GPS. Here the only horizontal aiding is vision position + velocity built from SIH
ground truth with noise, like the Jetson's /fmu/in/vehicle_visual_odometry (VIO position + belly velocity).
SIH needs no Gazebo, so this runs on any machine that can build px4_sitl_default.

Defaults of the vision noise: 15 Hz, position white 0.01 m + random walk 0.003 m/sqrt(s), velocity white
0.06 m/s + a 0.5 s coloured part 0.02 m/s (the real hover noise is 0.04-0.07 m/s, docs/vio-px4.md "Belly camera
velocity"). The take-off tilt hardly depends on it (2026-12-14: 0.04-0.10 m/s all gave 9.9-12.0 deg at jerk 8 and
4.4-5.8 deg at jerk 2; the real logs gave 6.9-9.0 and 3.5-4.3, so this sim reads ~1.3x high but keeps the ratio).
Lag 0: PX4 fuses it at arrival time and the real uXRCE-DDS link stamps the sample time.

Profiles:
  tko      two take-offs (--takeoffs) as scripts/kakute_tko_test.py: arm in Position (sticks centred), 1.5 s, Takeoff,
           wait for Hold, 6 s, Land, wait for the disarm, 3 s.
  regress  one of everything that shares the auto trajectory: Takeoff -> Hold 5 s -> Position with stick
           pulses (pitch then roll, 2 s each) -> Takeoff selected in the air -> Hold -> Land; Takeoff -> RTL
           (refused without a global position, as on the real no-GPS drone, so Land); Takeoff -> vision lost
           for 8 s in Hold (failsafe) -> vision back.

Usage (from the repo root; PX4 tree with px4_sitl_default built):
    python3 scripts/kakute_tko_sih.py --px4 ~/src/px4 --instance 1 --out out/j8_a.ulg [--profile tko] \
        [--vel-noise 0.06] [PARAM=value ...]
Score: python3 scripts/kakute_tko_score.py out/*.ulg (tko), python3 scripts/kakute_sih_regress_score.py (regress).
Exit 0 = every take-off reached Hold and every landing disarmed.
"""
import argparse
import glob
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time

from pymavlink import mavutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AIRFRAME = os.path.join(ROOT, "sim", "airframes", "10090_sih_t810_kakute")
M = mavutil.mavlink
POSCTL = (3, 0)
TAKEOFF = (4, 2)
LOITER = (4, 3)
LAND = (4, 6)
RTL = (4, 5)
R_EARTH = 6371000.0


class Sim:
    def __init__(self, a):
        self.a = a
        self.rng = random.Random(a.seed)
        self.t0 = time.time()
        self.truth = None          # (t, n, e, d, vn, ve, vd, q)
        self.origin = None
        self.armed = False
        self.main = self.sub = None
        self.nav_state_text = []
        self.sticks = (0, 0, 500, 0)
        self.ev_on = True
        self.next_ev = 0.0
        self.next_man = 0.0
        self.next_hb = 0.0
        self.drift = [0.0, 0.0]
        self.colour = [0.0, 0.0, 0.0]
        self.last_ev = None
        self.m = mavutil.mavlink_connection("udpin:127.0.0.1:%d" % (14540 + a.instance), source_system=245)

    def now(self):
        return time.time() - self.t0

    def log(self, s):
        print("[%6.1f] %s" % (self.now(), s), flush=True)

    def send_ev(self, t):
        if self.truth is None:
            return
        _, n, e, d, vn, ve, vd, q = self.truth
        a = self.a
        dt = 1.0 / a.ev_rate if self.last_ev is None else t - self.last_ev
        self.last_ev = t
        g = self.rng.gauss
        for i in range(2):
            self.drift[i] += g(0, a.pos_walk * math.sqrt(dt))
        k = math.exp(-dt / a.colour_tau)
        for i in range(3):
            self.colour[i] = k * self.colour[i] + math.sqrt(1 - k * k) * g(0, a.colour_noise)
        if not self.ev_on:
            return
        nan = float("nan")
        self.m.mav.odometry_send(
            int(t * 1e6), M.MAV_FRAME_LOCAL_NED, M.MAV_FRAME_LOCAL_NED,
            n + self.drift[0] + g(0, a.pos_noise), e + self.drift[1] + g(0, a.pos_noise), d + g(0, a.pos_noise),
            q,
            vn + self.colour[0] + g(0, a.vel_noise), ve + self.colour[1] + g(0, a.vel_noise),
            vd + self.colour[2] + g(0, a.vel_noise),
            nan, nan, nan, [nan] * 21, [nan] * 21, 0, M.MAV_ESTIMATOR_TYPE_VIO, 100)

    def pump(self, seconds=0.0):
        end = self.now() + seconds
        while True:
            msg = self.m.recv_match(blocking=True, timeout=0.002)
            while msg is not None:
                self.handle(msg)
                msg = self.m.recv_match(blocking=False)
            t = self.now()
            if t >= self.next_ev:
                self.send_ev(t)
                self.next_ev = t + 1.0 / self.a.ev_rate
            if t >= self.next_man:
                x, y, z, r = self.sticks
                self.m.mav.manual_control_send(self.m.target_system or 1, x, y, z, r, 0)
                self.next_man = t + 0.05
            if t >= self.next_hb:
                self.m.mav.heartbeat_send(M.MAV_TYPE_ONBOARD_CONTROLLER, M.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                self.next_hb = t + 1.0
            if t >= end:
                return

    def handle(self, msg):
        typ = msg.get_type()
        if typ == "HIL_STATE_QUATERNION":
            lat, lon = msg.lat * 1e-7, msg.lon * 1e-7
            if self.origin is None:
                self.origin = (lat, lon, msg.alt * 1e-3)
            la0, lo0, h0 = self.origin
            n = math.radians(lat - la0) * R_EARTH
            e = math.radians(lon - lo0) * R_EARTH * math.cos(math.radians(la0))
            d = -(msg.alt * 1e-3 - h0)
            self.truth = (self.now(), n, e, d, msg.vx * 0.01, msg.vy * 0.01, msg.vz * 0.01,
                          list(msg.attitude_quaternion))
        elif typ == "HEARTBEAT" and msg.get_srcComponent() == 1 and msg.type != M.MAV_TYPE_GCS \
                and msg.autopilot == M.MAV_AUTOPILOT_PX4:
            self.armed = bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
            self.main = (msg.custom_mode >> 16) & 0xFF
            self.sub = (msg.custom_mode >> 24) & 0xFF
        elif typ == "STATUSTEXT":
            self.log("PX4: " + msg.text)

    def cmd(self, command, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.m.target_system or 1, 1, command, 0, *p)

    def mode(self, mm):
        self.cmd(M.MAV_CMD_DO_SET_MODE, M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mm[0], mm[1])

    def in_mode(self, mm):
        return self.main == mm[0] and (mm[0] != 4 or self.sub == mm[1])

    def wait(self, cond, timeout):
        end = self.now() + timeout
        while self.now() < end and not cond():
            self.pump(0.05)
        return cond()

    def set_param(self, name, value):
        is_int = isinstance(value, int)
        ptype = M.MAV_PARAM_TYPE_INT32 if is_int else M.MAV_PARAM_TYPE_REAL32
        if is_int:
            import struct
            v = struct.unpack("f", struct.pack("i", value))[0]
        else:
            v = float(value)
        for _ in range(10):
            self.m.mav.param_set_send(self.m.target_system or 1, 1, name.encode(), v, ptype)
            end = self.now() + 0.5
            while self.now() < end:
                msg = self.m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.05)
                if msg is not None and msg.param_id == name:
                    return True
                self.pump(0)
        self.log("WARN: no PARAM_VALUE for %s" % name)
        return False

    # ---- flight pieces ----
    def arm_and_takeoff(self, k):
        self.sticks = (0, 0, 500, 0)
        for _ in range(20):
            self.mode(POSCTL)
            self.pump(0.3)
            self.cmd(M.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            self.pump(1.2)
            if self.armed:
                break
        if not self.armed:
            self.log("FAIL: would not arm (take-off %d)" % k)
            return False
        self.pump(1.5)
        self.log("take-off %d: Takeoff" % k)
        self.mode(TAKEOFF)
        if not self.wait(lambda: self.in_mode(LOITER), 15):
            self.log("FAIL: take-off %d never reached Hold (mode %s/%s)" % (k, self.main, self.sub))
            return False
        self.log("take-off %d: in Hold" % k)
        return True

    def land(self, k, how=LAND, timeout=40):
        if how == RTL:
            self.cmd(M.MAV_CMD_NAV_RETURN_TO_LAUNCH)
        else:
            self.mode(how)
        self.pump(1.0)
        if how == RTL and self.in_mode(LOITER):
            # Commander refuses Return without a global position, as on the real no-GPS drone.
            self.log("landing %d: Return not available (no global position), Land instead" % k)
            self.mode(LAND)
            self.pump(1.0)
        self.log("landing %d: mode %s/%s" % (k, self.main, self.sub))
        if not self.wait(lambda: not self.armed, timeout):
            self.log("FAIL: landing %d did not disarm (mode %s/%s)" % (k, self.main, self.sub))
            return False
        self.log("landing %d: disarmed" % k)
        self.pump(3)
        return True

    def profile_tko(self):
        ok = True
        for k in range(1, self.a.takeoffs + 1):
            if not self.arm_and_takeoff(k):
                self.land(k)
                return False
            self.pump(6)
            ok = self.land(k) and ok
        return ok

    def profile_regress(self):
        ok = self.arm_and_takeoff(1)
        if not ok:
            return False
        self.pump(5)
        self.log("Position: pitch forward pulse")
        self.mode(POSCTL)
        self.pump(1)
        self.sticks = (600, 0, 500, 0)
        self.pump(2)
        self.sticks = (0, 0, 500, 0)
        self.pump(3)
        self.log("Position: roll right pulse")
        self.sticks = (0, 600, 500, 0)
        self.pump(2)
        self.sticks = (0, 0, 500, 0)
        self.pump(3)
        self.log("Takeoff selected in the air")
        self.mode(TAKEOFF)
        ok = self.wait(lambda: self.in_mode(LOITER), 10) and ok
        self.log("in-air Takeoff -> mode %s/%s" % (self.main, self.sub))
        self.pump(4)
        ok = self.land(1) and ok
        ok = self.arm_and_takeoff(2) and ok
        self.pump(4)
        ok = self.land(2, RTL) and ok
        ok = self.arm_and_takeoff(3) and ok
        self.pump(4)
        self.log("vision off for 8 s")
        self.ev_on = False
        self.pump(8)
        self.ev_on = True
        self.log("vision back, mode %s/%s armed %s" % (self.main, self.sub, self.armed))
        if self.armed:
            ok = self.land(3, LAND, 40) and ok
        return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--px4", default=os.path.expanduser("~/src/px4"), help="PX4 tree with px4_sitl_default built")
    ap.add_argument("--instance", type=int, default=1)
    ap.add_argument("--out", required=True, help="where to copy the .ulg")
    ap.add_argument("--profile", choices=("tko", "regress"), default="tko")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--takeoffs", type=int, default=2, help="take-offs in the tko profile (the 2nd can start from a "
                    "tilted rest, as the SIH may leave the airframe leaning after a landing)")
    ap.add_argument("--ev-rate", type=float, default=15.0, help="vision messages per s")
    ap.add_argument("--pos-noise", type=float, default=0.01, help="vision position white noise, m")
    ap.add_argument("--pos-walk", type=float, default=0.003, help="vision position random walk, m/sqrt(s)")
    ap.add_argument("--vel-noise", type=float, default=0.06, help="vision velocity white noise, m/s")
    ap.add_argument("--colour-noise", type=float, default=0.02, help="vision velocity coloured noise, m/s")
    ap.add_argument("--colour-tau", type=float, default=0.5, help="time constant of the coloured part, s")
    ap.add_argument("params", nargs="*", help="PARAM=value, set after boot")
    a = ap.parse_args()
    if a.seed is None:
        a.seed = a.instance * 7919 + int(time.time()) % 10000

    build = os.path.join(a.px4, "build", "px4_sitl_default")
    shutil.copy(AIRFRAME, os.path.join(build, "etc", "init.d-posix", "airframes"))
    work = "/tmp/kakute_sih_%d" % a.instance
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    env = dict(os.environ, PX4_SYS_AUTOSTART="10090", PX4_SIMULATOR="sihsim", PX4_SIM_MODEL="quadx")
    px4 = subprocess.Popen([os.path.join(build, "bin", "px4"), "-d", "-i", str(a.instance), os.path.join(build, "etc")],
                           cwd=work, env=env, stdout=open(os.path.join(work, "px4.out"), "w"),
                           stderr=subprocess.STDOUT, start_new_session=True)
    ok = False
    try:
        s = Sim(a)
        s.m.wait_heartbeat(timeout=30)
        s.log("PX4 up (instance %d, seed %d)" % (a.instance, a.seed))
        s.cmd(M.MAV_CMD_SET_MESSAGE_INTERVAL, 115, 5000)  # HIL_STATE_QUATERNION (ground truth), 200 Hz
        s.pump(1)
        for kv in a.params:
            k, v = kv.split("=", 1)
            s.set_param(k, int(v) if v.lstrip("-").isdigit() else float(v))
        s.pump(12)  # EKF aligns on vision
        ok = s.profile_tko() if a.profile == "tko" else s.profile_regress()
        s.pump(1)
    finally:
        os.killpg(px4.pid, signal.SIGINT)
        try:
            px4.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(px4.pid, signal.SIGKILL)
    logs = sorted(glob.glob(os.path.join(work, "log", "*", "*.ulg")), key=os.path.getmtime)
    if logs:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        shutil.copy(logs[-1], a.out)
        print("log ->", a.out)
    print("RESULT", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
