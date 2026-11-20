#!/usr/bin/env python3
"""ArduCopter SITL test of the VIO + flow position hold (vio_mavlink.py's Bridge + ap_vio_flow.param).

Real EKF3 and position controller, simulated MTF-01P-like flow (FLOW_TYPE 10) and rangefinder, no
GPS, wind. Instead of OpenVINS, this feeds Bridge.on_pose() with the SITL's true pose turned into
what OpenVINS would publish: its own world frame (z up, a random heading and origin per session),
FLU body, 3 mm noise, a slow drift (--drift, m/s per axis), 80 ms old, 15 Hz. Everything the Bridge sends goes to
the SITL exactly as it would go to the FC.

Timeline (GUIDED, holding one point at 1.5 m, wind 3 m/s gusting):
  hold      VIO + flow                          -> truth error from the hold point
  dropout   VIO stops for 10 s                  -> EKF on flow alone, drift
  restart   VIO back as a NEW session (new heading + origin) -> no jump, error again
  flowonly  VIO off for 40 s                    -> flow-only drift for comparison

  python3 real/laptop/sitl_vio_test.py [--out DIR] [--speedup 1]
Needs the SITL binary: cd ~/src/ardupilot && ./waf configure --board sitl && ./waf copter
(reconfigure for the drone afterwards: see real/firmware/ardupilot_micoair743v2/README.md).
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

from pymavlink import mavutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "jetson"))
import vio_mavlink as vm  # noqa: E402

AP = os.path.expanduser("~/src/ardupilot")
HOME = (-35.363261, 149.165230, 584.0)  # ArduPilot's SITL default field; only the physics uses it

SITL_PARAMS = """
SIM_GPS1_ENABLE 0
GPS1_TYPE 0
FLOW_TYPE 10
SIM_FLOW_ENABLE 1
SIM_FLOW_RND 0.05
RNGFND1_TYPE 100
RNGFND1_ORIENT 25
RNGFND1_MIN 0.02
RNGFND1_MAX 12
EK3_RNG_USE_HGT 70
ARMING_SKIPCHK -1
SIM_WIND_SPD 3
SIM_WIND_TURB 1
SIM_WIND_DIR 90
FS_EKF_ACTION 0
"""


def wait_msg(m, kind, timeout=30, cond=None):
    t = time.time()
    while time.time() - t < timeout:
        r = m.recv_match(type=kind, blocking=True, timeout=1)
        if r and (cond is None or cond(r)):
            return r
    raise RuntimeError("timeout waiting for %s" % kind)


def load_params(path):
    out = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            k, v = line.split(",")
            out.append((k.strip(), float(v)))
    return out


def set_params(m, params):
    for k, v in params:
        for _ in range(5):
            m.mav.param_set_send(m.target_system, m.target_component, k.encode(), v,
                                 mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
            r = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
            while r and r.param_id != k:
                r = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
            if r and abs(r.param_value - v) < 1e-4 * max(1, abs(v)):
                break
        else:
            print("WARNING: %s not set" % k)


def start_sitl(workdir, speedup, wipe):
    os.makedirs(workdir, exist_ok=True)
    defaults = os.path.join(AP, "Tools/autotest/default_params/copter.parm")
    cmd = [os.path.join(AP, "build/sitl/bin/arducopter"), "--model", "quad", "--speedup", str(speedup),
           "--defaults", defaults, "-I0", "--home", "%f,%f,%f,0" % HOME]
    if wipe:
        cmd.append("-w")
    log = open(os.path.join(workdir, "sitl.log"), "a")
    p = subprocess.Popen(cmd, cwd=workdir, stdout=log, stderr=subprocess.STDOUT)
    time.sleep(2)
    m = mavutil.mavlink_connection("tcp:127.0.0.1:5760", source_system=255, autoreconnect=True)
    m.wait_heartbeat(timeout=30)
    return p, m


class FakeVio:
    """SITL truth -> an OpenVINS-like pose stream (own frame per session, noise, drift, lag)."""

    def __init__(self, rng, drift):
        self.rng = rng
        self.drift_sd = drift
        self.buf = []  # (t, p_ned, R_ned)
        self.new_session()

    def new_session(self):
        self.yaw0 = self.rng.uniform(-math.pi, math.pi)
        self.p0 = None
        self.drift = [0.0, 0.0, 0.0]
        self.dv = [self.rng.gauss(0, self.drift_sd) for _ in range(3)]  # m/s per axis

    def truth(self, t, p, R):
        self.buf.append((t, p, R))
        self.buf = self.buf[-200:]

    def pose(self, t_now, lag, dt):
        old = [b for b in self.buf if b[0] <= t_now - lag]
        if not old:
            return None
        t, p, R = old[-1]
        if self.p0 is None:
            self.p0 = p
        Rz = vm.rot_z(self.yaw0)
        rel = [p[i] - self.p0[i] for i in range(3)]
        self.drift = [self.drift[i] + self.dv[i] * dt for i in range(3)]
        pL = [a + d + self.rng.gauss(0, 0.003) for a, d in zip(vm.matvec(vm.transpose(Rz), rel), self.drift)]
        RL = vm.matmul(vm.transpose(Rz), R)
        F = vm.FLIP
        pG = [F[i] * pL[i] for i in range(3)]
        RG = [[F[i] * F[j] * RL[i][j] for j in range(3)] for i in range(3)]
        w, x, y, z = vm.quat_from_mat(RG)
        return t, pG, (x, y, z, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "logs", "sitl_vio"))
    ap.add_argument("--speedup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lag", type=float, default=0.08)
    ap.add_argument("--drift", type=float, default=0.002,
                    help="fake VIO drift, m/s per axis (1-sigma). The bench's in-place run ended 0.07 m "
                         "off; 0.002 is ~0.1 m per minute")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    params = load_params(os.path.join(HERE, "..", "params", "ap_vio_flow.param"))
    sitl = [(l.split()[0], float(l.split()[1])) for l in SITL_PARAMS.strip().splitlines()]
    p, m = start_sitl(out, a.speedup, wipe=True)
    print("SITL up, setting params (2 passes, reboot between)")
    set_params(m, sitl + params + [("LOG_BACKEND_TYPE", 1)])
    # VISO_* exist only after VISO_TYPE is set and the FC rebooted: restart the SITL process
    # (its eeprom.bin in the work dir keeps the params)
    m.close()
    p.terminate()
    p.wait(timeout=10)
    p, m = start_sitl(out, a.speedup, wipe=False)
    # SITL logs to its work dir (logs/*.BIN), not over MAVLink like the drone
    set_params(m, sitl + params + [("VISO_DELAY_MS", a.lag * 1000), ("LOG_BACKEND_TYPE", 1)])

    def interval(msgid, hz):
        m.mav.command_long_send(m.target_system, m.target_component,
                                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msgid, 1e6 / hz, 0, 0, 0, 0, 0)
    for msgid, hz in ((108, 50), (30, 20), (32, 20), (100, 20), (193, 5)):
        interval(msgid, hz)

    br = vm.Bridge()
    fake = FakeVio(rng, a.drift)
    lat0 = lon0 = alt0 = None
    rows = []
    phase, t_phase, hold = "boot", time.time(), None
    vio_on = True
    t_pose = t_hb = 0.0
    events = []
    truth_pos = None
    t0 = time.time()
    plan = [("hold", 30), ("dropout", 10), ("restart", 30), ("flowonly", 40), ("back", 15)]
    flow_sign = []
    armed, mode, t_cmd = False, -1, 0.0

    def say(s):
        print("[%5.1f] %s" % (time.time() - t0, s), flush=True)
        events.append((time.time() - t0, s))

    while True:
        now = time.time()
        r = m.recv_match(blocking=True, timeout=0.01)
        while r is not None:
            k = r.get_type()
            if k == "SIM_STATE":
                if lat0 is None:
                    lat0, lon0, alt0 = r.lat_int * 1e-7, r.lon_int * 1e-7, r.alt
                n = (r.lat_int * 1e-7 - lat0) * 111319.5
                e = (r.lon_int * 1e-7 - lon0) * 111319.5 * math.cos(math.radians(lat0))
                truth_pos = [n, e, -(r.alt - alt0)]
                R = vm.mat_from_quat(r.q2, r.q3, r.q4, r.q1)
                fake.truth(now, truth_pos, R)
                truth_vel = [r.vn, r.ve, r.vd]
                truth_R = R
            elif k == "STATUSTEXT":
                say("FC: " + r.text)
            elif k == "COMMAND_ACK" and r.command in (22, 400, 176):
                say("ACK command %d result %d" % (r.command, r.result))
            elif k in ("ATTITUDE", "LOCAL_POSITION_NED", "OPTICAL_FLOW", "HEARTBEAT", "EKF_STATUS_REPORT"):
                d = r.to_dict()
                if k == "HEARTBEAT":
                    d = {"type": r.type}
                    if r.get_srcComponent() == 1:
                        armed = bool(r.base_mode & 128)
                        mode = r.custom_mode
                br.on_fc(k, r.get_srcSystem(), r.get_srcComponent(), d, now)
                if k == "OPTICAL_FLOW" and truth_pos is not None and br.flow and r.ground_distance > 0.5:
                    vb = vm.matvec(vm.transpose(truth_R), truth_vel)
                    flow_sign.append((vb[0], vb[1], br.flow[1], br.flow[2]))
            r = m.recv_match(blocking=False)
        if now - t_hb > 1:
            m.mav.heartbeat_send(6, 8, 0, 0, 0)
            t_hb = now
        if vio_on and now - t_pose >= 1 / 15.0:
            dt = now - t_pose if t_pose else 1 / 15.0
            t_pose = now
            ps = fake.pose(now, a.lag, dt)
            if ps:
                cov = [0.0] * 36
                cov[0] = cov[7] = cov[14] = 1e-4
                cov[21] = cov[28] = cov[35] = 1e-5
                br.on_features("msckf", 30, now)
                br.on_features("slam", 20, now)
                br.on_pose(ps[0], ps[1], ps[2], cov, now)
        for f in br.out():
            m.write(f)

        # --- flight sequence
        el = now - t_phase
        if phase == "boot" and el > 10 and br.fc_pos is not None and br.ekf_flags & 0x10:
            say("EKF has absolute position (flags 0x%x): set EKF origin, GUIDED + arm" % br.ekf_flags)
            # no GPS -> no origin; GUIDED needs one for its altitude target (Loiter on RC doesn't)
            m.mav.set_gps_global_origin_send(m.target_system, int(HOME[0] * 1e7), int(HOME[1] * 1e7),
                                             int(HOME[2] * 1000), 0)
            m.mav.set_mode_send(m.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4)
            phase, t_phase = "arm", now
        elif phase == "arm" and mode == 4 and not armed and now - t_cmd > 2:
            m.mav.command_long_send(m.target_system, m.target_component, 400, 0, 1, 21196, 0, 0, 0, 0, 0)
            t_cmd = now
        elif phase == "arm" and mode != 4 and now - t_cmd > 2:
            m.mav.set_mode_send(m.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4)
            t_cmd = now
        elif phase == "arm" and armed:
            say("armed, takeoff 1.5 m")
            m.mav.command_long_send(m.target_system, m.target_component, 22, 0, 0, 0, 0, 0, 0, 0, 1.5)
            phase, t_phase, t_cmd = "climb", now, now
        elif phase == "arm" and el > 60:
            raise RuntimeError("could not arm in GUIDED")
        elif phase == "boot" and el > 120:
            raise RuntimeError("EKF never got a position (flags 0x%x)" % br.ekf_flags)
        elif phase == "climb" and not armed and now - t_cmd > 3:
            say("disarmed before takeoff, arming again")
            phase = "arm"
        elif phase == "climb" and truth_pos is not None and -truth_pos[2] < 0.3 and now - t_cmd > 3:
            say("still on the ground (armed %s), takeoff again" % armed)
            m.mav.command_long_send(m.target_system, m.target_component, 22, 0, 0, 0, 0, 0, 0, 0, 1.5)
            t_cmd = now
        elif phase == "climb" and el > 60:
            raise RuntimeError("takeoff failed")
        elif phase == "climb" and el > 12 and truth_pos is not None and -truth_pos[2] > 1.2:
            hold = list(truth_pos)
            phase, t_phase = plan[0][0], now
            say("start %s, hold point truth %.2f %.2f" % (phase, hold[0], hold[1]))
        elif phase in dict(plan) and el > dict(plan)[phase]:
            names = [x[0] for x in plan]
            i = names.index(phase)
            if i + 1 == len(names):
                m.set_mode("LAND")
                phase, t_phase = "land", now
                say("LAND")
            else:
                phase, t_phase = names[i + 1], now
                if phase == "dropout":
                    vio_on = False
                elif phase == "restart":
                    fake.new_session()
                    vio_on = True
                elif phase == "flowonly":
                    vio_on = False
                elif phase == "back":
                    fake.new_session()
                    vio_on = True
                say("start %s (VIO %s)" % (phase, "on" if vio_on else "off"))
        elif phase == "land" and el > 15:
            break
        if hold is not None and truth_pos is not None and br.fc_pos is not None:
            err = math.hypot(truth_pos[0] - hold[0], truth_pos[1] - hold[1])
            ekf_err = math.hypot(br.fc_pos[1][0] - truth_pos[0], br.fc_pos[1][1] - truth_pos[1])
            off = (br.fc_pos[1][0] - truth_pos[0], br.fc_pos[1][1] - truth_pos[1])
            rows.append((now - t0, phase, err, truth_pos[0] - hold[0], truth_pos[1] - hold[1], -truth_pos[2],
                         br.last.get("q", 0) if vio_on else 0, br.ekf_flags, ekf_err, off[0], off[1]))

    p.terminate()
    with open(os.path.join(out, "hold.csv"), "w") as f:
        f.write("t,phase,err,dn,de,alt,quality,ekf_flags,ekf_vs_truth,off_n,off_e\n")
        for r in rows:
            f.write("%.2f,%s,%.3f,%.3f,%.3f,%.2f,%d,%d,%.3f,%.3f,%.3f\n" % r)
    summary = {}
    for ph, _ in plan:
        e = [r[2] for r in rows if r[1] == ph]
        if not e:
            continue
        rr = [r for r in rows if r[1] == ph]
        d = math.hypot(rr[-1][3] - rr[0][3], rr[-1][4] - rr[0][4])
        # EKF error growth in the phase: change of the (EKF - truth) offset (its absolute value is
        # just where the EKF origin sits relative to the SITL home)
        dr = [math.hypot(r[9] - rr[0][9], r[10] - rr[0][10]) for r in rr]
        w = [math.hypot(r[3] - rr[0][3], r[4] - rr[0][4]) for r in rr]
        summary[ph] = {"seconds": round(rr[-1][0] - rr[0][0], 1),
                       "truth_wander_max_m": round(max(w), 3), "truth_moved_end_m": round(d, 3),
                       "ekf_drift_max_m": round(max(dr), 3), "ekf_drift_end_m": round(dr[-1], 3),
                       "dist_from_hold_point_end_m": round(e[-1], 3)}
    # sign check of the Bridge's flow -> body velocity mapping
    if flow_sign:
        import statistics
        cx = statistics.mean(a * c for a, b, c, d in flow_sign) / max(1e-9, statistics.mean(a * a for a, b, c, d in flow_sign))
        cy = statistics.mean(b * d for a, b, c, d in flow_sign) / max(1e-9, statistics.mean(b * b for a, b, c, d in flow_sign))
        summary["flow_vs_truth_gain"] = {"x": round(cx, 2), "y": round(cy, 2)}
    summary["events"] = events
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "events"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
