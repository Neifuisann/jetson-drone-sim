#!/usr/bin/env python3
"""Play a flight's Jetson bag into the real pos_supervisor.py process and score it against lidar_truth.py.

Usage:
  source /opt/ros/jazzy/setup.bash; source ros2_ws/install/setup.bash
  python3 real/laptop/replay_bag_supervisor.py <bag dir> --truth <truth.npz> --out <dir> --domain 41
      [--maps data_bench/.../hall_merged_20261220.npz ...] [--sup <other pos_supervisor.py>] [--open-loop] [-- <extra args>]
  python3 real/laptop/replay_bag_supervisor.py --score <out dir>        # score an earlier run again

Why this harness: the lidar worker (map search, ICP choice, relock, map extension) lives inside pos_supervisor.main()
and depends on wall-clock timing, so unit tests and scan_loc.py loc never run it as flown. Here the unmodified node runs
as its own process, at real speed, on the recorded scans, attitude, OpenVINS poses and belly-camera velocity.

How:
  - messages go out as the recorded CDR bytes with their time stamps moved to now, at the recorded pace
  - VehicleStatus is rebuilt (the laptop's px4_msgs is older than the FC's), feature counts come from the flight's
    pos_supervisor CSV, belly frames are the logged velocities turned back into image motion
  - closed loop (default): the flight's EKF never saw the position this run sends, so its x/y get a correction that
    follows the replayed EV position with a time constant of 1.0 s x (std / 0.22 m)^2 (0.4 s at least). That is a
    simple stand-in for EKF2, good for comparing two versions, not for absolute numbers. Yaw stays as flown.
  - the node gets its own copy of the maps, so Auto-Map cannot write into data_bench
The laptop is much faster than the Nano, so matching time is not covered.

Score (against the truth's map; only while that map is the one in use):
  fix_err    accepted lidar fix (init / ok / relock) to the reference
  wrong_fix  share of accepted fixes more than 0.35 m off
  ekf_err    corrected EKF, carried into the map by the node's own map -> EKF transform, to the reference
  nav_err    the corrected EKF's way from take-off against the reference's way from take-off. Needs no map frame, so a
             wrong map lock shows up here as what it does to the drone. This is the number to compare versions on
  home_err   nav_err in the last 5 s in the air: what an RTH without the home snapshot would miss by
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
from lidar_truth import compose, inv, rows  # noqa: E402

T_ODOM, T_LPOS, T_VIO = "/fmu/out/vehicle_odometry", "/fmu/out/vehicle_local_position_v1", "/ov_msckf/poseimu"
T_STATUS, T_SCAN = "/fmu/out/vehicle_status_v4", "/scan"
FIX_OK = ("init", "ok", "relock")


def find_csv(bag, pat):
    d = os.path.abspath(bag)
    for _ in range(3):
        d = os.path.dirname(d)
        hit = [f for f in glob.glob(os.path.join(d, "**", pat), recursive=True)]
        if hit:
            return sorted(hit)[0]
    return None


def feature_counts(path, t0, t1):
    """(t, n) from the flight's supervisor log. Healthy rows only say "at least 8"."""
    out = []
    for r in csv.DictReader(open(path)):
        try:
            t = float(r["t"])
            q = int(r["vio_q"])
        except (ValueError, TypeError):
            continue
        if t0 - 1 <= t <= t1 + 1:
            w = r["vio_why"] or ""
            n = int(w.split()[1]) if w.startswith("feat ") else (0 if q < 0 else (12 if q >= 100 else 2 + int(round(6 * q / 100.0))))
            out.append((t, n))
    return out


def belly_packets(path, calib, t0, t1, lat=0.06, fps=15.0):
    """Logged per-frame velocities -> the image motion belly_flow.py would have sent (inverse of BellyVel.on_frame).
    The velocity was the motion over the time step used then: column dt, or in logs before 2026-12-24 the time since the frame before, rounded
    to whole periods of the 30 fps camera. Until 2026-12-24 this took 1/15 s for all: wrong for the 9-29 % of frames that came early or late."""
    c = json.load(open(calib))
    k, Ag, Q, lev = float(c["k"]), np.array(c["Ag"]), np.array(c["Q"]), np.array(c["lever_wz"])
    out, t_last = [], None
    for r in csv.DictReader(open(path)):
        try:
            t, vf, vr, gx, gy, gz, h, nin = (float(r[x]) for x in ("t_capture", "vf", "vr", "gx", "gy", "gz", "h", "nin"))
        except (ValueError, TypeError):
            continue
        gap, t_last = (t - t_last if t_last is not None else 1.0 / fps), t
        if not 0.02 < gap < 0.2:            # frames left out of the log: not the time between two pictures
            gap = 1.0 / fps
        dt, dt_raw = float(r.get("dt") or round(gap * 30.0) / 30.0), float(r.get("dt_raw") or gap)
        if t0 - 1 <= t <= t1 + 1 and h > 0.05:
            d = Q.dot(np.array([vf, vr]) + gz * lev) * k * dt / h + Ag.dot(np.array([gx, gy]) * dt)
            out.append((t + lat, {"t": t + lat, "dt": dt_raw, "dx": d[0], "dy": d[1], "dyaw": 0.0, "nin": int(nin), "seq": len(out)}))
    return out


def run(a):
    os.environ["ROS_DOMAIN_ID"], os.environ["ROS_LOCALHOST_ONLY"] = str(a.domain), "1"
    import rclpy
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.serialization import serialize_message
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from px4_msgs.msg import VehicleLocalPosition, VehicleOdometry, VehicleStatus
    from sensor_msgs.msg import LaserScan, PointCloud2
    from px4_cdr import LocalPositionParser

    out = os.path.abspath(a.out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out + "/maps")
    for m in a.maps:  # keep the order of age that Auto-Map sorts by
        shutil.copy2(m, out + "/maps/")
    ev = list(rows(a.bag, (T_ODOM, T_LPOS, T_VIO, T_STATUS, T_SCAN)))
    t0, t1 = ev[0][0] * 1e-9, ev[-1][0] * 1e-9
    ev = [(ts * 1e-9, tp, d) for ts, tp, d in ev]
    f = find_csv(a.bag, "pos_supervisor_*.csv")
    ev += [(t, "feat", n) for t, n in feature_counts(f, t0, t1)] if f else []
    fb = find_csv(a.bag, "belly_vel_*_frames.csv")
    calib = os.path.join(ROOT, "real", "jetson", "belly_calib.json")
    ev += [(t, "belly", p) for t, p in belly_packets(fb, calib, t0, t1)] if fb else []
    ev.sort(key=lambda e: e[0])

    port = 24000 + a.domain
    cmd = [sys.executable, a.sup, "--map-dir", out + "/maps", "--lidar-map", a.lidar_map, "--lidar-mount", "-0.01", "0.0",
           "0.07", "--log", out + "/log", "--state-file", out + "/state.json", "--belly-port", str(port),
           "--belly-calib", calib, "--belly-flag", out + "/none"] + a.extra
    log = open(out + "/node.log", "w")
    node_p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    rclpy.init()
    node = rclpy.create_node("bag_replay")
    q = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=20, reliability=ReliabilityPolicy.RELIABLE,
                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
    qbe = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=20, reliability=ReliabilityPolicy.BEST_EFFORT,
                     durability=DurabilityPolicy.VOLATILE)
    pubs = {T_ODOM: node.create_publisher(VehicleOdometry, T_ODOM, q), T_LPOS: node.create_publisher(VehicleLocalPosition, T_LPOS, q),
            T_VIO: node.create_publisher(PoseWithCovarianceStamped, T_VIO, q), T_SCAN: node.create_publisher(LaserScan, T_SCAN, q),
            T_STATUS: node.create_publisher(VehicleStatus, "/fmu/out/vehicle_status_v1", q)}
    pf = {k: node.create_publisher(PointCloud2, "/ov_msckf/points_" + k, q) for k in ("msckf", "slam")}
    o_xyz = LocalPositionParser(VehicleLocalPosition)._o_xyz
    cor, ek, last_ev = [0.0, 0.0], [math.nan, math.nan], [None]

    def on_ev(m):
        x, y, v = m.position[0], m.position[1], max(m.position_variance[0], m.position_variance[1])
        w = time.monotonic()
        dt = min(0.2, w - last_ev[0]) if last_ev[0] is not None else 0.0
        last_ev[0] = w
        if a.open_loop or not (math.isfinite(x) and math.isfinite(y) and math.isfinite(v)):
            return
        g = 1.0 - math.exp(-dt / max(0.4, v / 0.22 ** 2))
        cor[0] += g * (x - ek[0])
        cor[1] += g * (y - ek[1])
    node.create_subscription(VehicleOdometry, "/fmu/in/vehicle_visual_odometry", on_ev, qbe)
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    w_end = time.time() + 30  # wait for the node's subscriptions
    while time.time() < w_end and pubs[T_SCAN].get_subscription_count() == 0:
        if node_p.poll() is not None:
            sys.exit("pos_supervisor.py stopped at start, see %s/node.log" % out)
        time.sleep(0.1)
    time.sleep(1.0)
    # The Jetson records from take-off on, but its supervisor ran before that and saw the arming. Without it the replayed one would think
    # it was started in the air and take no home picture (2026-12-24).
    m = VehicleStatus()
    m.timestamp, m.arming_state, m.nav_state = int(time.time() * 1e6), 1, 2
    pubs[T_STATUS].publish(m)
    time.sleep(0.5)
    shift = time.time() + 0.5 - t0
    s_us, tr = int(round(shift * 1e6)), open(out + "/ekf.csv", "w")
    tr.write("t,x,y,cx,cy,armed\n")
    armed, late = 0, 0.0
    try:
        for t, tp, d in ev:
            while True:
                dt = t + shift - time.time()
                if dt <= 0:
                    break
                rclpy.spin_once(node, timeout_sec=min(dt, 0.005) if dt > 0.0005 else 0)
            late = max(late, -dt)
            if tp == "feat":
                for k, n in (("msckf", 0), ("slam", d)):
                    m = PointCloud2()
                    m.height, m.width = 1, n
                    pf[k].publish(m)
            elif tp == "belly":
                sk.sendto(json.dumps(dict(d, t=d["t"] + shift)).encode(), ("127.0.0.1", port))
            elif tp in (T_SCAN, T_VIO):
                b = bytearray(d)
                s, ns = struct.unpack_from("<iI", b, 4)
                nt = s * 1000000000 + ns + s_us * 1000
                struct.pack_into("<iI", b, 4, nt // 1000000000, nt % 1000000000)
                pubs[tp].publish(bytes(b))
            elif tp == T_STATUS:
                m = VehicleStatus()
                m.timestamp = struct.unpack_from("<Q", d, 4)[0] + s_us
                m.armed_time = struct.unpack_from("<Q", d, 12)[0]
                m.arming_state = armed = d[28]
                m.nav_state = d[45]
                pubs[tp].publish(m)
            else:
                b = bytearray(d)
                t_px, ts_px = struct.unpack_from("<QQ", b, 4)
                struct.pack_into("<QQ", b, 4, t_px + s_us, ts_px + s_us)
                if tp == T_LPOS:
                    x, y = struct.unpack_from("<2f", b, o_xyz)
                    ek[0], ek[1] = x + cor[0], y + cor[1]
                    struct.pack_into("<2f", b, o_xyz, ek[0], ek[1])
                    tr.write("%.3f,%.4f,%.4f,%.4f,%.4f,%d\n" % (ts_px * 1e-6, ek[0], ek[1], cor[0], cor[1], armed))
                pubs[tp].publish(bytes(b))
        time.sleep(1.0)
    finally:
        tr.close()
        os.killpg(node_p.pid, signal.SIGINT)
        try:
            node_p.wait(8)
        except subprocess.TimeoutExpired:
            os.killpg(node_p.pid, signal.SIGKILL)
        node.destroy_node()
        rclpy.shutdown()
    json.dump({"bag": os.path.abspath(a.bag), "truth": os.path.abspath(a.truth) if a.truth else "", "shift": shift,
               "sup": os.path.abspath(a.sup), "late_ms": 1e3 * late}, open(out + "/run.json", "w"))


def score(out):
    r = json.load(open(out + "/run.json"))
    z = np.load(r["truth"])
    tt, tp, good, te = z["t"], z["pose"], z["good"], z["ekf"]
    lg = glob.glob(out + "/log/pos_lidar_*.csv")  # none when the node runs without a map (--lidar-map none --self-map 0)
    L = list(csv.DictReader(open(lg[0]))) if lg else []
    P = list(csv.DictReader(open(glob.glob(out + "/log/pos_supervisor_*.csv")[0])))
    E = np.genfromtxt(out + "/ekf.csv", delimiter=",", names=True)
    base = np.stack([E["t"], E["x"] - E["cx"], -(E["y"] - E["cy"])], 1)  # EKF as flown, FLU
    yaw = np.unwrap(te[:, 2])

    def truth(t):
        """Reference at t: nearest good keyframe (<= 1 s) moved on by the EKF as flown."""
        k = np.nonzero(good & (np.abs(tt - t) <= 1.0))[0]
        if not len(k):
            return None
        k = k[np.argmin(np.abs(tt[k] - t))]
        e = np.array([np.interp(t, base[:, 0], base[:, 1]), np.interp(t, base[:, 0], base[:, 2]), np.interp(t, tt, yaw)])
        return compose(tp[k], compose(inv(te[k]), e))

    in_hall = any("auto-map matched: matched" in ln for ln in open(out + "/node.log"))  # else the node built its own map
    st, fe, ft, m2e = {}, [], [], []
    for x in L:
        t = float(x["t_scan"]) - r["shift"]
        st[x["status"]] = st.get(x["status"], 0) + 1
        if x["map_tx"] != "nan":
            m2e.append((t, float(x["map_tx"]), float(x["map_ty"]), float(x["map_dyaw"])))
        if in_hall and x["status"] in FIX_OK:
            g = truth(t)
            if g is not None:
                fe.append(math.hypot(float(x["mx"]) - g[0], float(x["my"]) - g[1]))
                ft.append(t)
    fe, ft, m2e = np.array(fe), np.array(ft), np.array(m2e)
    ee, et = [], []
    for t in tt[good]:
        k = np.searchsorted(m2e[:, 0], t) - 1 if len(m2e) else -1
        if k < 0:
            continue
        _, tx, ty, dy = m2e[k]
        dx, dyy = np.interp(t, E["t"], E["x"]) - tx, np.interp(t, E["t"], E["y"]) - ty
        c, s = math.cos(dy), math.sin(dy)
        g = truth(t)
        ee.append(math.hypot(c * dx + s * dyy - g[0], -(-s * dx + c * dyy) - g[1]))
        et.append(t)
    ee, et = np.array(ee), np.array(et)
    k0 = np.nonzero(good)[0]
    k0 = k0[tt[k0] - tt[k0[0]] <= 4.0]
    A = [compose(te[k], inv(tp[k])) for k in k0]  # EKF <- map at take-off, before any correction
    A = np.array([np.median([q[0] for q in A]), np.median([q[1] for q in A]), A[0][2]])
    nv = np.array([math.hypot(np.interp(t, E["t"], E["x"]) - g[0], -np.interp(t, E["t"], E["y"]) - g[1])
                   for t, g in ((t, compose(A, truth(t))) for t in tt[good])])
    raw = np.array([math.hypot(*(te[k][:2] - compose(A, tp[k])[:2])) for k in np.nonzero(good)[0]])
    src = {}
    t_air = m2e[0, 0] if m2e.size else tt[0]
    air = [x for x in P if float(x["t"]) - r["shift"] > t_air]
    for x in air:
        src[x["source"]] = src.get(x["source"], 0) + 1
    n = max(1, sum(src.values()))
    ma = [ln for ln in open(out + "/node.log") if "auto-map matched: matched" in ln or "map saved" in ln]
    res = {
        "bag": os.path.basename(r["bag"].rstrip("/")), "map": ma[-1].split("matched ")[-1].split(" (")[0].strip() if ma else "?",
        "lock_s": round(m2e[0, 0] - tt[0], 1) if len(m2e) else None, "scans": len(L),
        "ok": round(sum(st.get(k, 0) for k in FIX_OK) / max(1, len(L)), 3),
        "fix_p50": round(float(np.median(fe)), 3) if len(fe) else None, "fix_p95": round(float(np.percentile(fe, 95)), 3) if len(fe) else None,
        "wrong_fix": round(float((fe > 0.35).mean()), 3) if len(fe) else None,
        "ekf_p50": round(float(np.median(ee)), 3) if len(ee) else None, "ekf_p95": round(float(np.percentile(ee, 95)), 3) if len(ee) else None,
        "ekf_max": round(float(ee.max()), 2) if len(ee) else None,
        "nav_p50": round(float(np.median(nv)), 2), "nav_p95": round(float(np.percentile(nv, 95)), 2),
        "home_err": round(float(np.median(nv[tt[good] > tt[good][-1] - 5])), 2),
        "flown_p50": round(float(np.median(raw)), 2), "flown_home": round(float(np.median(raw[tt[good] > tt[good][-1] - 5])), 2),
        "none": round(src.get("none", 0) / n, 3), "src": {k: round(v / n, 2) for k, v in src.items()}, "status": st,
        "late_ms": round(r["late_ms"]), "auto_map": [ln.split("pos_supervisor: ")[-1].strip()[:150] for ln in open(out + "/node.log")
                                                     if "auto-map lock" in ln or "auto-map check" in ln],
    }
    json.dump(res, open(out + "/score.json", "w"))
    np.savez(out + "/score.npz", fe=fe, ft=ft, ee=ee, et=et)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", nargs="?")
    ap.add_argument("--maps", nargs="*", default=[])
    ap.add_argument("--truth", default="")
    ap.add_argument("--out")
    ap.add_argument("--domain", type=int, default=41)
    ap.add_argument("--sup", default=os.path.join(ROOT, "real", "jetson", "pos_supervisor.py"))
    ap.add_argument("--lidar-map", default="auto")
    ap.add_argument("--open-loop", action="store_true")
    ap.add_argument("--score", default="")
    av = sys.argv[1:]
    k = av.index("--") if "--" in av else len(av)
    a = ap.parse_args(av[:k])
    a.extra = av[k + 1:]
    if not a.score:
        run(a)
    if a.score or a.truth:
        print(json.dumps(score(a.score or a.out)))


if __name__ == "__main__":
    main()
