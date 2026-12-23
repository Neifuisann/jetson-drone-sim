#!/usr/bin/env python3
"""A flown log through the RTH decision code: when would SC start RTH, and why is it refused?

Usage:
  (run with scripts/ros.sh in front, or after: source scripts/env.sh)
  python3 real/laptop/analysis/rth_replay.py data_bench/fclog/fc_20261223/sess265_log101.ulg [--code <dir with offboard_exec.py>] [--through]

Why: flight #14 run 2 refused RTH twice at 15.3 m, just outside the 15.0 m fence. Run the same log through the old and the new
offboard_exec.py to see that the start changes and nothing else does.
Prints every change of state with the time in the log, the reason and the distance from home. ENTERING = RTH was accepted. "Offboard entry timed out" 3.5 s later is normal
here: the log holds no answer to a request that was never sent. Without --through it stops at the first ACTIVE_RTH, because
from there the flown path is no longer what the code would have flown.
What is not in the ULog is set to good: VIO quality 100, 20 features, ESC 50 C; the battery check is off. Position, height, mode,
switches, obstacles and the landed flag are the flown ones, at 20 Hz.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
TOPICS = ("vehicle_local_position", "vehicle_status", "manual_control_setpoint", "obstacle_distance", "vehicle_land_detected")


def replay(oe, path, through=False, say=print):
    from pyulog import ULog
    D = {d.name: d.data for d in ULog(path, list(TOPICS)).data_list if d.multi_id == 0}
    miss = [n for n in TOPICS[:3] if n not in D]
    if miss:
        raise SystemExit("%s has no %s" % (path, ", ".join(miss)))

    def at(n, t):
        d = D[n]
        return d, max(int(np.searchsorted(d["timestamp"], t * 1e6, side="right")) - 1, 0)
    ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False, require_battery=False), transport=oe.MockTransport())
    ts = D["vehicle_local_position"]["timestamp"]
    t0, t1, last, out = ts[0] / 1e6, ts[-1] / 1e6, None, []
    for t in np.arange(t0, t1, 0.05):
        t = float(t)
        d, i = at("vehicle_local_position", t)
        ex.update_local_position(t, dist_bottom_valid=bool(d["dist_bottom_valid"][i]),
                                 **{k: float(d[k][i]) for k in ("x", "y", "z", "vx", "vy", "vz", "heading", "dist_bottom")})
        s, j = at("vehicle_status", t)
        nav = int(s["nav_state"][j])
        ex.update_status(t, int(s["arming_state"][j]), 2 if nav == 14 else nav, pre_flight_checks_pass=True)  # 14 = offboard, as flown then
        r, k = at("manual_control_setpoint", t)
        ex.update_rc(t, *[float(r[q][k]) for q in ("roll", "pitch", "yaw", "throttle")], aux=(float(r["aux1"][k]), 0, 0, 0, 0, 0), valid=True)
        if "obstacle_distance" in D:
            o, m = at("obstacle_distance", t)
            ex.update_obstacles(t, np.array([o["distances[%d]" % q][m] for q in range(72)], dtype=np.uint16))
        if "vehicle_land_detected" in D:
            q, m = at("vehicle_land_detected", t)
            ex.update_land_detected(t, bool(q["landed"][m]))
        ex.update_vio(t, quality=100, lag_ms=40.0, source="vio", vio_q=100, n_feat=20)
        if hasattr(ex, "update_esc"):
            try:
                ex.update_esc(t, online_flags=15, temps=[50] * 4)
            except TypeError:
                pass
        ex.step(t)
        if ex.state != last:
            h = ex.home_dist_m()
            out.append((t - t0, last, ex.state, str(ex.last_reason), h))
            say("%7.1f s  %-12s -> %-12s home %s  %s" % (t - t0, last or "-", ex.state, "-" if h is None else "%.2f m" % h, str(ex.last_reason)[:150]))
            last = ex.state
        if ex.state == "ACTIVE_RTH" and not through:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--code", default=os.path.join(ROOT, "real", "jetson"))
    ap.add_argument("--through", action="store_true")
    a = ap.parse_args()
    sys.path[:0] = [os.path.abspath(a.code), os.path.join(ROOT, "real", "loopclose")]
    import offboard_exec as oe
    replay(oe, a.log, a.through)
    return 0


if __name__ == "__main__":
    sys.exit(main())
