#!/usr/bin/env python3
"""Every logged RC sample of a flight through the SC switch logic: when does RTH start, when is a landing cancelled?

Usage:
  (run with scripts/ros.sh in front, or after: source scripts/env.sh)
  python3 real/laptop/analysis/sc_replay.py <log.ulg> [<log.ulg> ...] [--code <dir with offboard_exec.py>]
  python3 real/laptop/analysis/sc_replay.py data_bench/fclog/fc_2026122*/*.ulg

Why: one corrupted radio frame read SC "down" for 8 ms on flight #14 run 2 and cancelled the landing. Compare two versions of
offboard_exec.py over all logs with --code: real switch moves must stay, false ones must go.
The logic is told that RTH is landing whenever it is active, the state in which a false cancel hurts most. Start conditions
(position, fence, battery) are not checked here: rth_replay.py does that. Output: event@seconds since the first RC sample.
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def replay(oe, path):
    from pyulog import ULog
    q = [d for d in ULog(path, ["manual_control_setpoint"]).data_list if d.name == "manual_control_setpoint"]
    if not q:
        return 0, []
    r, ev = q[0].data, []
    ex = oe.OffboardExecutive(oe.ExecConfig(dry_run=False), transport=oe.MockTransport())
    ex.start_rth = lambda t, **k: (ev.append((t, "start")), (True, ""))[1]
    ex.cancel = lambda t, **k: ev.append((t, "cancel"))
    t0 = r["timestamp"][0] / 1e6
    for i in range(len(r["timestamp"])):
        t = r["timestamp"][i] / 1e6
        ex.update_rc(t, 0, 0, 0, 0, aux=(float(r["aux1"][i]), 0, 0, 0, 0, 0), valid=bool(r["valid"][i]))
        if ex._sc_rth_active:
            ex.state, ex.last_reason = oe.STATE_LANDING, "rth_land"
        ex._check_rc_rth_switch(t)
    return len(r["timestamp"]), [(k, t - t0) for t, k in ev]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--code", default=os.path.join(ROOT, "real", "jetson"))
    a = ap.parse_args()
    sys.path[:0] = [os.path.abspath(a.code), os.path.join(ROOT, "real", "loopclose")]
    import offboard_exec as oe
    for f in a.logs:
        n, ev = replay(oe, f)
        print("%-40s %5d samples: %s" % (os.path.basename(f), n, " ".join("%s@%.2f" % e for e in ev) or "no switch event"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
