#!/usr/bin/env python3
"""Offline reference track of a flight in a lidar map, to score the live localiser against.

Usage:
  source /opt/ros/jazzy/setup.bash; source ros2_ws/install/setup.bash
  python3 real/laptop/lidar_truth.py <bag dir or .db3> <map.npz> <out.npz> [--mount -0.01 0 0.07]

Why not just run the live matcher again: it goes scan by scan from a prior, so it repeats its own mistakes
(flight #12 RTH 3 followed a wrong minimum that agreed with a drifted EKF for 10 s). This one looks at the whole
flight at once:
  1. a global search on several dense windows finds the map -> EKF transform (no starting pose needed)
  2. every 0.5 s, +-0.6 s of scans are joined with the EKF's motion and matched by ICP from an 81-point grid of
     starts +-2 m around the EKF, keeping up to 10 different minima
  3. Viterbi picks the chain of minima that fits both the walls and the EKF's motion between keyframes. The EKF drifts
     slowly but its motion over 0.5 s is good, so a jump to a wrong minimum and back costs far more than staying right
A keyframe counts as reference (`good`) only with rank 3, inliers >= 0.55, >= 40 points and a step that agrees with the
EKF to 0.15 m. It is a reference, not a tape measure: it cannot see an error in the map itself.
Out: t, pose (x y yaw in the map, FLU), good, inl, rank, n, ekf (x y yaw FLU at t), T0 (first map -> EKF guess).
"""
import argparse
import glob
import math
import multiprocessing as mp
import os
import sqlite3
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))
import scan_loc as sl  # noqa: E402

EV_TOPIC = "/fmu/in/vehicle_visual_odometry"


def db3_of(path):
    return path if path.endswith(".db3") else sorted(glob.glob(os.path.join(path, "*.db3")))[0]


def rows(path, topics=None):
    """(rx_ns, topic, raw CDR) in receive order. Read-only, so a bag copied without its -wal file opens too."""
    if os.path.isdir(path) and not glob.glob(os.path.join(path, "*.db3")):  # simulator bags are .mcap
        import rosbag2_py
        r = rosbag2_py.SequentialReader()
        r.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
        if topics is not None:
            r.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
        while r.has_next():
            topic, d, ts = r.read_next()
            yield ts, topic, d
        return
    c = sqlite3.connect("file:%s?mode=ro&immutable=1" % os.path.abspath(db3_of(path)), uri=True)
    ids = {i: n for i, n in c.execute("select id, name from topics") if topics is None or n in topics}
    q = "select timestamp, topic_id, data from messages where topic_id in (%s) order by timestamp" % (
        ",".join(str(i) for i in ids) or "-1")
    for ts, i, d in c.execute(q):
        yield ts, ids[i], bytes(d)
    c.close()


def load(path, mount=(-0.01, 0.0, 0.07), rmin=0.35, rmax=12.5):
    """Levelled + deskewed scans and the EKF at each scan, all FLU: dict t, L (list), ekf (N, 4: x y yaw hagl)."""
    from rclpy.serialization import deserialize_message
    from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition
    from sensor_msgs.msg import LaserScan
    lp, at, sc = [], [], []
    for _ts, topic, d in rows(path, ("/scan", "/fmu/out/vehicle_attitude", "/fmu/out/vehicle_local_position_v1")):
        if topic == "/scan":
            m = deserialize_message(d, LaserScan)
            sc.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, np.array(m.ranges, float), m.angle_min,
                       m.angle_increment, m.scan_time))
        elif topic.endswith("attitude"):
            m = deserialize_message(d, VehicleAttitude)
            q = np.array(m.q, float)
            r, p, y = sl.quat_to_rpy(np.array([[q[1], -q[2], -q[3], q[0]]]))
            at.append((m.timestamp_sample * 1e-6, r[0], p[0], y[0]))
        else:
            m = deserialize_message(d, VehicleLocalPosition)
            lp.append((m.timestamp_sample * 1e-6, m.x, -m.y, m.dist_bottom if m.dist_bottom_valid else -m.z))
    lp, at = np.array(lp), np.array(at)
    yaw = np.unwrap(at[:, 3])
    T, LL, E = [], [], []
    for t0, rg, a0, da, st in sc:
        dt = st if 0.03 < st < 0.5 else 0.0
        t = t0 + 0.5 * dt
        if t < max(lp[0, 0], at[0, 0]) or t > min(lp[-1, 0], at[-1, 0]):
            continue
        r, p = np.interp(t, at[:, 0], at[:, 1]), np.interp(t, at[:, 0], at[:, 2])
        y = np.interp(t, at[:, 0], yaw)
        wz = (np.interp(t + 0.08, at[:, 0], yaw) - np.interp(t - 0.08, at[:, 0], yaw)) / 0.16
        h = np.interp(t, lp[:, 0], lp[:, 3])
        L, ang = sl.level_scan(rg, a0, da, r, p, mount, rmin=rmin, rmax=rmax, height=h)
        if dt and len(L):
            L = sl.deskew_scan_yaw(L, ang, -wz, dt)
        T.append(t)
        LL.append(L)
        E.append((np.interp(t, lp[:, 0], lp[:, 1]), np.interp(t, lp[:, 0], lp[:, 2]), sl.wrap(y), h))
    return {"t": np.array(T), "L": LL, "ekf": np.array(E)}


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], sl.wrap(a[2] + b[2])])


def inv(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], sl.wrap(-a[2])])


def window(run, i, half_s=0.6):
    """Scans within half_s of scan i, joined in scan i's body frame with the EKF's motion."""
    t, E = run["t"], run["ekf"]
    out = []
    for j in np.nonzero(np.abs(t - t[i]) <= half_s)[0]:
        if len(run["L"][j]):
            r = compose(inv(E[i, :3]), E[j, :3])
            out.append(run["L"][j] @ sl.rot2(r[2]).T + r[:2])
    return sl.voxel_downsample_2d(np.concatenate(out), 0.06) if out else np.zeros((0, 2))


_G = {}


def _init(mpath, run):
    _G["m"], _G["run"] = sl.GridMap.load(mpath), run


def _global(i):
    m, L = _G["m"], window(_G["run"], i)
    if len(L) < 60:
        return None
    ctr = [m.origin[0] + 0.5 * m.nx * m.res, m.origin[1] + 0.5 * m.ny * m.res]
    best = None
    pyr = sl.bnb_pyramid(m, sigma=0.20)
    half = 0.5 * max(m.nx, m.ny) * m.res
    for yaw0 in np.radians(np.arange(0, 360, 45)):
        r = sl.bnb_search_batched(pyr, L, np.array([ctr[0], ctr[1], yaw0]), xy=half, yaw_deg=23.0)
        p = r[0] if isinstance(r, tuple) else (r["pose"] if isinstance(r, dict) else r)
        if p is None:
            continue
        f = sl.icp(m, L, np.asarray(p, float)[:3])
        if f and f["rank"] == 3 and (best is None or f["inl"] * f["n"] > best[0]):
            best = (f["inl"] * f["n"], f["inl"], f["pose"])
    if best is None:
        return None
    return best[1], compose(best[2], inv(_G["run"]["ekf"][i, :3]))


def inliers(m, L, pose):
    """Share of points within max(0.10 m, 2 sigma) of a map cell; sigma = the S2's range noise, 0.012 x range."""
    W = L @ sl.rot2(pose[2]).T + pose[:2]
    ij = np.floor((W - m.origin) / m.res).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < m.nx) & (ij[:, 1] < m.ny)
    d = np.full(len(L), 9.0)
    d[ok] = m.dist[ij[ok, 1], ij[ok, 0]]
    return float(np.mean(d < np.maximum(0.10, 0.024 * np.hypot(*L.T))))


def _cands(args):
    """i, start pose, half width of the 0.5 m grid of starts."""
    i, base, half = args
    m, L = _G["m"], window(_G["run"], i)
    if len(L) < 16:
        return []
    out = []
    for dx in np.arange(-half, half + 0.01, 0.5):
        for dy in np.arange(-half, half + 0.01, 0.5):
            f = sl.icp(m, L, base + [dx, dy, 0.0])
            if not f or math.hypot(*(f["pose"][:2] - base[:2])) > 1.4 * half:
                continue
            for o in out:
                if math.hypot(*(o[0][:2] - f["pose"][:2])) < 0.10 and abs(sl.wrap(o[0][2] - f["pose"][2])) < 0.05:
                    break
            else:
                out.append((f["pose"], inliers(m, L, f["pose"]), f["rank"], f["n"]))
    out.sort(key=lambda o: -o[1] * min(o[3], 80))
    return out[:10]


def keyframes(run, step_s=0.5, min_h=0.4):
    kf, last = [], -1e9
    for i, t in enumerate(run["t"]):
        if run["ekf"][i, 3] >= min_h and t - last >= step_s:
            kf.append(i)
            last = t
    return kf


def solve(run, mpath, step_s=0.5, min_h=0.4, procs=10, near_start=None):
    E, kf = run["ekf"], keyframes(run, step_s, min_h)
    gk = [i for i in kf if near_start is None or math.hypot(*(E[i, :2] - E[kf[0], :2])) <= near_start]
    with mp.Pool(procs, _init, (mpath, run)) as pool:
        g = [x for x in pool.map(_global, gk[2:-2:max(1, len(gk) // 24)], chunksize=1) if x]
        # vote: the transform most others agree with (it moves by the EKF drift, so allow 1.2 m / 12 deg)
        votes = [sum(o[0] for o in g if math.hypot(*(o[1][:2] - a[1][:2])) < 1.2
                     and abs(sl.wrap(o[1][2] - a[1][2])) < 0.21) for a in g]
        T0 = g[int(np.argmax(votes))][1]
        print("  global: %d windows, best transform has %.0f %% of the votes, T0 %.2f %.2f m %.1f deg" % (
            len(g), 100 * max(votes) / sum(o[0] for o in g), T0[0], T0[1], math.degrees(T0[2])))
        base = [compose(T0, E[i, :3]) for i in kf]
        C = pool.map(_cands, [(i, b, 2.0) for i, b in zip(kf, base)], chunksize=4)
    return dict(viterbi(run, kf, base, C), T0=T0)


def retrack(run, m, kf, base, half=1.0):
    """The same from a known rough track (base poses at the keyframes kf) in GridMap m, in this process."""
    _G["m"], _G["run"] = m, run
    return viterbi(run, kf, base, [_cands((i, b, half)) for i, b in zip(kf, base)])


def viterbi(run, kf, base, C):
    """Best chain of candidate matches C[k] (see _cands) given the EKF's motion between keyframes."""
    t, E = run["t"], run["ekf"]
    cost, back, st = None, [], []
    for k, i in enumerate(kf):
        cs = [(np.asarray(c[0]), 8.0 * (1 - c[1]) * min(1.0, c[3] / 40.0) + (0.0 if c[2] == 3 else 1.0)
               + 4.0 * max(0.0, 1 - c[3] / 40.0), c[1], c[2], c[3]) for c in C[k]]
        if k == 0:
            if not cs:
                cs = [(np.asarray(base[0]), 8.0, 0.0, 0, 0)]
            cost = np.array([c[1] for c in cs])
            back.append(np.zeros(len(cs), int))
            st.append(cs)
            continue
        d = compose(inv(E[kf[k - 1], :3]), E[i, :3])
        pred = [compose(p[0], d) for p in st[-1]]
        for b in np.argsort(cost)[:4]:  # "no usable match here": carry on with the EKF's motion
            cs.append((pred[b], 7.0, 0.0, 0, 0))
        sig = 0.04 + 0.06 * math.hypot(d[0], d[1])
        P = np.array(pred)
        nc, nb = np.empty(len(cs)), np.empty(len(cs), int)
        for j, c in enumerate(cs):
            e = np.hypot(P[:, 0] - c[0][0], P[:, 1] - c[0][1]) / sig
            ey = np.abs(sl.wrap(P[:, 2] - c[0][2])) / math.radians(1.5)
            tr = cost + np.minimum(e * e + ey * ey, 60.0) * 0.5
            nb[j] = int(np.argmin(tr))
            nc[j] = tr[nb[j]] + c[1]
        cost = nc
        back.append(nb)
        st.append(cs)
    j, path = int(np.argmin(cost)), []
    for k in range(len(kf) - 1, -1, -1):
        path.append(st[k][j])
        j = back[k][j]
    path.reverse()
    pose = np.array([p[0] for p in path])
    inl, rank, n = (np.array([p[q] for p in path]) for q in (2, 3, 4))
    ekf = E[kf, :3]
    good = (rank == 3) & (inl >= 0.55) & (n >= 40)
    for k in range(1, len(kf)):
        e = compose(pose[k - 1], compose(inv(ekf[k - 1]), ekf[k]))
        if math.hypot(*(e[:2] - pose[k][:2])) > 0.15:
            good[k] = good[k - 1] = False
    return dict(t=t[kf], pose=pose, good=good, inl=inl, rank=rank, n=n, ekf=ekf)


def with_vio(run, path):
    import vio_offline as vo
    v = vo.read(path)
    yaw = np.unwrap(vo.yaw_of(v))
    k = (run["t"] > v["t"][0]) & (run["t"] < v["t"][-1])
    t = run["t"][k]
    E = np.column_stack([np.interp(t, v["t"], q) for q in (v["x"], v["y"], yaw)] + [run["ekf"][k, 3]])
    E[:, 2] = sl.wrap(E[:, 2])
    return {"t": t, "L": [L for L, q in zip(run["L"], k) if q], "ekf": E}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("map")
    ap.add_argument("out")
    ap.add_argument("--mount", type=float, nargs=3, default=[-0.01, 0.0, 0.07])
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--vio", help="vio_offline.py csv: take the motion between keyframes from it, not from the EKF (hand-carried "
                                  "walks, where the EKF drifts faster)")
    ap.add_argument("--near-start", type=float, metavar="M", help="first search only on scans within M metres of the take-off. For a "
                    "flight that goes past the map's edge: the hall repeats itself, and the far scans agree on a wrong place (flight #15: 11 m off)")
    a = ap.parse_args()
    run = load(a.bag, a.mount)
    if a.vio:
        run = with_vio(run, a.vio)
    r = solve(run, a.map, procs=a.procs, near_start=a.near_start)
    np.savez_compressed(a.out, map=os.path.abspath(a.map), bag=os.path.abspath(a.bag), **r)
    g = r["good"]
    d = np.array([math.hypot(*(p[:2] - compose(r["T0"], e)[:2])) for p, e in zip(r["pose"], r["ekf"])])
    print("%s: %d keyframes, %.0f %% good, inliers p10/p50 %.2f/%.2f, EKF away from T0 max %.2f m" % (
        a.out, len(g), 100 * g.mean(), *np.percentile(r["inl"][g], [10, 50]), d[g].max()))


if __name__ == "__main__":
    main()
