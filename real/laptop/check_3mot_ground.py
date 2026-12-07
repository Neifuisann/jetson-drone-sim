#!/usr/bin/env python3
"""Ground/tether check of the 3-motor FTC build from one PX4 ULog.

usage: python3 check_3mot_ground.py LOG.ulg [--json]

Checks
  1. FT_3MOT_EN / FT_3MOT_FD_EN / CA_R*_SLEW / EKF2_OF_TERR loaded (from the log's params)
  2. failure_detector_status is logged, and at what rate
  3. No false detection: fd_motor == 0 and motor_failure_mask == 0 for the whole log,
     failsafe_flags.fd_motor_failure never set, no '3-motor' disarm messages
  4. Was the sensorless detector actually armed-and-live? It only runs when
     armed AND land detector says not landed AND mean motor cmd > FT_3MOT_ACT_MIN.
     Reports how many seconds the log spent in that window (idle-on-ground = 0 s,
     so an idle-only test cannot prove anything about hover false positives).
  5. Per-motor command spread while live (a weak motor 1 shows as a high M1 mean).
"""
import sys, json
import numpy as np
from pyulog import ULog

def topic(u, name, inst=0):
    for d in u.data_list:
        if d.name == name and d.multi_id == inst:
            return d
    return None

def interp_bool(t_src, v_src, t):
    if len(t_src) == 0:
        return np.zeros_like(t, dtype=bool)
    idx = np.clip(np.searchsorted(t_src, t, side="right") - 1, 0, len(t_src) - 1)
    return v_src[idx].astype(bool)

def main(path, as_json=False):
    u = ULog(path)
    p = u.initial_parameters
    changed = {}
    for (t, k, v) in u.changed_parameters:
        changed.setdefault(k, []).append((round(t / 1e6, 1), v))
    r = {"log": path, "duration_s": round((u.last_timestamp - u.start_timestamp) / 1e6, 1),
         "ver": u.msg_info_dict.get("ver_sw", "?")[:10], "checks": []}

    def add(name, ok, detail):
        r["checks"].append({"name": name, "pass": ok, "detail": detail})

    want = {"FT_3MOT_EN": 1, "FT_3MOT_FD_EN": 1, "EKF2_OF_TERR": 0}
    for k, v in want.items():
        got = p.get(k)
        add("param %s" % k, got is not None and int(got) == v,
            "%s (want %s)%s" % (got, v, (" changed in-log %s" % changed[k]) if k in changed else ""))
    slews = [p.get("CA_R%d_SLEW" % i) for i in range(4)]
    add("param CA_R0..3_SLEW", all(s is not None and abs(s - 0.08) < 1e-3 for s in slews), str(slews))
    act_min = float(p.get("FT_3MOT_ACT_MIN", 0.20))

    fd = topic(u, "failure_detector_status")
    if fd is None:
        add("failure_detector_status logged", False, "topic missing: logger_topics.txt not loaded from SD?")
        fd_t = np.array([]); mask = np.array([]); fdm = np.array([])
    else:
        fd_t = fd.data["timestamp"]
        n = len(fd_t)
        span = (fd_t[-1] - fd_t[0]) / 1e6 if n > 1 else 0
        add("failure_detector_status logged", n > 0, "%d samples, %.1f Hz over %.0f s" % (n, n / span if span else 0, span))
        mask = fd.data.get("motor_failure_mask", np.zeros(n))
        fdm = fd.data.get("fd_motor", np.zeros(n))
        bad = np.flatnonzero((mask != 0) | (fdm != 0))
        add("no motor failure detection", len(bad) == 0,
            "clean" if len(bad) == 0 else "%d samples flagged, first at t=%.2f s mask=0x%x" %
            (len(bad), (fd_t[bad[0]] - u.start_timestamp) / 1e6, int(mask[bad[0]])))
        other = {k: int(np.count_nonzero(fd.data[k])) for k in fd.data if k.startswith("fd_") and k != "fd_motor"}
        other = {k: v for k, v in other.items() if v}
        add("no other failure_detector flags", not other, str(other) if other else "clean")

    ff = topic(u, "failsafe_flags")
    if ff is not None and "fd_motor_failure" in ff.data:
        c = int(np.count_nonzero(ff.data["fd_motor_failure"]))
        add("failsafe_flags.fd_motor_failure never set", c == 0, "%d samples set" % c)

    msgs = [m.message for m in u.logged_messages if "3-motor" in m.message or "motor fail" in m.message.lower()]
    add("no 3-motor cut/disarm messages", not msgs, "; ".join(msgs[:5]) if msgs else "none")

    # live window of the sensorless detector
    am = topic(u, "actuator_motors"); aa = topic(u, "actuator_armed"); ld = topic(u, "vehicle_land_detected")
    live_s = 0.0
    if am is not None:
        t = am.data["timestamp"]
        ctrl = np.vstack([am.data["control[%d]" % i] for i in range(4)]).T
        ctrl = np.nan_to_num(ctrl, nan=0.0)
        armed = interp_bool(aa.data["timestamp"], aa.data["armed"], t) if aa is not None else np.ones(len(t), bool)
        landed = interp_bool(ld.data["timestamp"], ld.data["landed"], t) if ld is not None else np.zeros(len(t), bool)
        mean_u = ctrl.mean(axis=1)
        live = armed & ~landed & (mean_u > act_min)
        dt = np.diff(t, append=t[-1]) / 1e6
        dt = np.where(dt > 0.2, 0, dt)
        live_s = float((dt * live).sum())
        r["armed_s"] = round(float((dt * armed).sum()), 1)
        r["armed_on_ground_s"] = round(float((dt * (armed & landed)).sum()), 1)
        r["detector_live_s"] = round(live_s, 1)
        if armed.any():
            r["armed_mean_u_max"] = round(float(mean_u[armed].max()), 3)
        if live.any():
            m = ctrl[live].mean(axis=0)
            r["live_motor_mean"] = [round(float(x), 3) for x in m]
            r["live_motor_spread"] = round(float(m.max() - m.min()), 3)
    add("detector was live (armed, airborne, mean cmd > %.2f)" % act_min, live_s > 5.0,
        "%.1f s live%s" % (live_s, "" if live_s > 5 else " -> no hover data, FP check only covers ground/idle"))

    sc = topic(u, "sensor_combined")
    if sc is not None and "accelerometer_clipping" in sc.data:
        r["accel_clip_samples"] = int(np.count_nonzero(sc.data["accelerometer_clipping"]))

    r["all_pass"] = all(c["pass"] for c in r["checks"])
    if as_json:
        print(json.dumps(r, indent=1)); return
    print("%s  (%s, %.0f s)" % (path, r["ver"], r["duration_s"]))
    for c in r["checks"]:
        print("  %-4s %-48s %s" % ("OK" if c["pass"] else "FAIL", c["name"], c["detail"]))
    for k in ("armed_s", "armed_on_ground_s", "detector_live_s", "armed_mean_u_max", "live_motor_mean", "live_motor_spread", "accel_clip_samples"):
        if k in r:
            print("  %-22s %s" % (k, r[k]))
    print("  RESULT: %s" % ("PASS" if r["all_pass"] else "SEE FAILS"))

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    for f in a:
        main(f, "--json" in sys.argv)
