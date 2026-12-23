#!/usr/bin/env python3
"""Drift per distance of lidar odometry WITHOUT a saved map, on flown bags, next to the EKF and VIO.

Usage:
  source /opt/ros/jazzy/setup.bash; source ros2_ws/install/setup.bash
  python3 real/laptop/lidar_odom_eval.py <truth.npz>... [--prior cv|ekf] [--max-kf 50 2000] [--win 5]
truth.npz comes from lidar_truth.py (it names its bag). Without --prior both are run.

Why: outside its map the drone follows VIO and re-anchors LocalSubmapOdom to VIO at every scan, so the lidar never
corrects VIO's drift. This shows what the lidar alone would do on a long unmapped leg.
  --prior ekf  motion guess between scans from the EKF. In these flights the EKF was fed map fixes, so it flatters
  --prior cv   last speed kept (yaw step from the EKF, mostly gyro). No position source at all: the honest one
  --max-kf     keyframes kept. 50 = the live default (forgets the way back); 2000 = keeps the whole flight, so flying
               back over the same place takes the drift out again
Error at distance D: pose change over D metres of flown path against the reference, median and 90th percentile.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "real", "loopclose"), os.path.join(ROOT, "real", "laptop")]
import lidar_truth as lt  # noqa: E402
import gauss_odom as go  # noqa: E402
import scan_loc as sl  # noqa: E402


def odometry(run, prior="cv", max_kf=50, win=5, min_h=0.4, **kw):
    """Track of LocalSubmapOdom from the first airborne scan: (t, pose N x 3, rank, ms per scan)."""
    lo = sl.LocalSubmapOdom(max_kf=max_kf, win_scans=win, **kw)
    T, P, R, ms = [], [], [], []
    od, last, v = None, None, np.zeros(2)
    for t, L, e in zip(run["t"], run["L"], run["ekf"]):
        if e[3] < min_h or len(L) < 8:
            continue
        if od is None:
            od = np.array([e[0], e[1], e[2]])
            lo.anchor(t, od, od, L_body=L)
            last = (t, od.copy(), e[2])
            continue
        dt = t - last[0]
        if prior == "ekf":
            od = np.array([e[0], e[1], e[2]])
        else:  # keep the last speed in the world, turn with the EKF
            od = np.array([od[0] + v[0] * dt, od[1] + v[1] * dt, od[2] + sl.wrap(e[2] - last[2])])
        t0 = time.perf_counter()
        r = lo.step(t, L, od)
        ms.append(1e3 * (time.perf_counter() - t0))
        if r is None:
            lo.anchor(t, od, od, L_body=L)
            p, rk = od.copy(), 0
        else:
            p, rk = np.array(r["pose"]), r["rank"]
        if prior == "cv":
            if dt > 0 and rk >= 2:
                dv = (p[:2] - last[1][:2]) / dt - v
                n = np.hypot(*dv)
                v = v + 0.5 * dv * min(1.0, 1.5 * max(dt, 0.05) / max(n, 1e-9) * 2.0)
            od = p.copy()
            lo.last_odom = od.copy()
        last = (t, p.copy(), e[2])
        T.append(t), P.append(p), R.append(rk)
    return np.array(T), np.array(P).reshape(-1, 3), np.array(R), np.array(ms)


def sensors(bag):
    """What the drone measured without a map: body speed sent to the EKF (belly camera, else VIO), gyro heading, VIO track.
    vel (t, forward, left), yaw (t, integrated FC gyro yaw FLU), vio (t, x, y, yaw FLU)."""
    from px4_msgs.msg import VehicleOdometry
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.serialization import deserialize_message as ds
    vel, gy, vio = [], [], []
    for _ts, topic, d in lt.rows(bag, ("/fmu/in/vehicle_visual_odometry", "/fmu/out/vehicle_odometry", "/ov_msckf/poseimu")):
        if topic == "/fmu/out/vehicle_odometry":
            m = ds(d, VehicleOdometry)
            r, p, _ = sl.quat_to_rpy(np.array([[m.q[1], m.q[2], m.q[3], m.q[0]]]))
            w = m.angular_velocity  # FC gyro, bias removed by the EKF, FRD
            gy.append((1e-6 * m.timestamp_sample, -(w[1] * math.sin(r[0]) + w[2] * math.cos(r[0])) / math.cos(p[0])))
        elif topic.endswith("poseimu"):
            m = ds(d, PoseWithCovarianceStamped)
            q, p = m.pose.pose.orientation, m.pose.pose.position
            vio.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, p.x, p.y, sl.quat_to_rpy(np.array([[q.x, q.y, q.z, q.w]]))[2][0]))
        else:
            m = ds(d, VehicleOdometry)
            if np.all(np.isfinite(m.velocity[:2])):
                vel.append((1e-6 * m.timestamp_sample, m.velocity[0], -m.velocity[1]))
    gy = np.array(gy)
    gy = gy[np.concatenate([[True], np.diff(gy[:, 0]) > 0])]
    yaw = np.concatenate([[0.0], np.cumsum(0.5 * (gy[1:, 1] + gy[:-1, 1]) * np.clip(np.diff(gy[:, 0]), 0, 0.1))])
    return {"vel": np.array(vel).reshape(-1, 3), "yaw": np.column_stack([gy[:, 0], yaw]), "vio": np.array(vio).reshape(-1, 4)}


def gauss(run, sen=None, min_h=0.4, use_vel=True, use_vio=False, match=True, vel_std=0.20, vio_std=0.20, **kw):
    """Track of GaussOdom. sen (sensors()): gyro heading and measured speed; None: yaw steps from the EKF, no speed."""
    g = go.GaussOdom(**kw)
    if not match:
        g.info = 1e-9
    T, P, R, ms, last = [], [], [], [], None
    for t, L, e in zip(run["t"], run["L"], run["ekf"]):
        if e[3] < min_h or len(L) < 8:
            continue
        y = e[2] if sen is None else float(np.interp(t, sen["yaw"][:, 0], sen["yaw"][:, 1]))
        if last is None or t - last[0] > 3.0:
            g.reset(t, e[:3] if last is None else g.x[:3])
            last = (t, y)
        v = None
        if sen is not None and use_vel and len(sen["vel"]):
            V = sen["vel"]
            i = np.searchsorted(V[:, 0], (t - 0.15, t + 0.05))
            if i[1] > i[0]:
                f, l = V[i[0]:i[1], 1:].mean(0)
                c, s = math.cos(g.x[2]), math.sin(g.x[2])
                v = (c * f - s * l, s * f + c * l)
        if use_vio and sen is not None:
            V = sen["vio"]
            i = np.searchsorted(V[:, 0], (t - 0.30, t + 0.02))
            if i[1] - i[0] >= 3 and V[i[1] - 1, 0] - V[i[0], 0] > 0.12:  # VIO's step over 0.3 s, turned into our heading
                d = (V[i[1] - 1, 1:3] - V[i[0], 1:3]) / (V[i[1] - 1, 0] - V[i[0], 0])
                a = g.x[2] - V[i[1] - 1, 3]
                g.velocity(math.cos(a) * d[0] - math.sin(a) * d[1], math.sin(a) * d[0] + math.cos(a) * d[1], vio_std)
        t0 = time.perf_counter()
        r = g.step(t, L, sl.wrap(y - last[1]), v, vel_std)
        ms.append(1e3 * (time.perf_counter() - t0))
        last = (t, y)
        T.append(t), P.append(r["pose"]), R.append(3 if r["inl"] >= 0.5 else 0)
    return np.array(T), np.array(P).reshape(-1, 3), np.array(R), np.array(ms)


def drift(tt, ref, good, t, p, dists):
    """|error| of the pose change over D metres of reference path, per D; also in % of D."""
    ok = good & (tt >= t[0]) & (tt <= t[-1])
    tt, ref = tt[ok], ref[ok]
    if len(tt) < 5:
        return {d: np.zeros(0) for d in dists}
    q = np.column_stack([np.interp(tt, t, p[:, 0]), np.interp(tt, t, p[:, 1]), np.interp(tt, t, np.unwrap(p[:, 2]))])
    k = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ref[:, :2], axis=0).T))])
    out = {}
    for d in dists:
        e = []
        for i in range(len(tt)):
            j = np.searchsorted(k, k[i] + d)
            if j < len(tt):
                a, b = lt.compose(lt.inv(ref[i]), ref[j]), lt.compose(lt.inv(q[i]), q[j])
                e.append(math.hypot(a[0] - b[0], a[1] - b[1]))
        out[d] = np.array(e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("truth", nargs="+")
    ap.add_argument("--prior", choices=("cv", "ekf"))
    ap.add_argument("--max-kf", type=int, nargs="+", default=[50, 2000])
    ap.add_argument("--win", type=int, default=5)
    ap.add_argument("--dist", type=float, nargs="+", default=[5, 10, 20, 40])
    a = ap.parse_args()
    acc = {}
    for f in a.truth:
        z = np.load(f, allow_pickle=True)
        run = lt.load(str(z["bag"]))
        tt, ref, good = z["t"], z["pose"], z["good"].astype(bool)
        tracks = {"ekf as flown": (run["t"], run["ekf"][:, :3], None, None)}
        for pr in ([a.prior] if a.prior else ["cv", "ekf"]):
            for mk in a.max_kf:
                tracks["lidar odom %s kf%d" % (pr, mk)] = odometry(run, pr, mk, a.win)
        sen = sensors(str(z["bag"]))
        tracks["gauss odom"] = gauss(run, sen)
        tracks["gauss odom + vio"] = gauss(run, sen, use_vio=True)
        tracks["speed + gyro only"] = gauss(run, sen, match=False)
        if len(sen["vio"]) > 50:
            tracks["vio alone"] = (sen["vio"][:, 0], sen["vio"][:, 1:], None, None)
        for name, (t, p, rk, ms) in tracks.items():
            if len(t) < 5:
                continue
            for d, e in drift(tt, ref, good, t, p, a.dist).items():
                acc.setdefault((name, d), []).append(e)
            if ms is not None:
                acc.setdefault((name, "ms"), []).append(ms)
                acc.setdefault((name, "r3"), []).append(rk == 3)
        print("%s: %d scans, reference good %.0f %%" % (os.path.basename(f), len(run["t"]), 100 * good.mean()), flush=True)
    names = sorted({k[0] for k in acc})
    print("%-26s" % "error median / p90 (m)" + "".join("%16s" % ("over %g m" % d) for d in a.dist) + "   rank 3   ms/scan")
    for n in names:
        s = "%-26s" % n
        for d in a.dist:
            e = np.concatenate(acc[(n, d)])
            s += "%16s" % ("-" if not len(e) else "%.2f / %.2f" % (np.median(e), np.percentile(e, 90)))
        if (n, "ms") in acc:
            s += "   %4.0f %%   %.1f" % (100 * np.concatenate(acc[(n, "r3")]).mean(), np.median(np.concatenate(acc[(n, "ms")])))
        print(s)


if __name__ == "__main__":
    main()
