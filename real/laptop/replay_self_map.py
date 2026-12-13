#!/usr/bin/env python3
"""Replay a real flight through pos_supervisor.py with --self-map (lidar map built in flight), using the
real 360-point /scan from the Jetson bag, and score what it would have sent to PX4 against a lidar-SLAM track.

  source /opt/ros/jazzy/setup.bash   # only for the extract step
  python3 real/loopclose/scan_loc.py extract data_bench/rec_20261211_130008 data_bench/yaw_study/run140.npz
  (then add the FC EKF + time offset as in data_bench/yaw_study: run140e.npz, off.npy, map140_slam.npz)
  python3 real/laptop/replay_self_map.py data_bench/fclog/log140_20000101_070934.ulg data_bench/yaw_study

Why this check: in flight the EKF follows VIO, and VIO drifted ~1 m in log140 while the FC thought it held
within 0.11 m (lidar SLAM of the same flight). If the positions the supervisor would publish stay on the lidar
track, the closed loop would have held the drone there. Open loop: the logged EKF does not react to the
replayed fixes, so this scores the published target, not the flight it would have flown.
Lidar matching follows lidar_worker() in pos_supervisor.py (local ICP from the EKF prior; 2 m / 25 deg search
for the first lock; 0.6 m / 6 deg search after a loss).
Truth = scan_loc.py map --poses slam --close-loop poses of the whole flight, aligned to the EKF on its first
30 s; it is built from the same lidar, so it is a consistency check, not independent ground truth.
"""
import math
import os
import sys

import numpy as np
from pyulog import ULog

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
sys.path.insert(0, os.path.join(ROOT, "real", "loopclose"))
from pos_supervisor import PositionSupervisor, SelfMap  # noqa: E402
from scan_loc import icp, level_scan, search  # noqa: E402


def main():
    ulg, W = sys.argv[1], sys.argv[2]
    self_s = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
    u = ULog(ulg)
    D = {(d.name, d.multi_id): d.data for d in u.data_list}
    att, lp, vo, mc = D[('vehicle_attitude', 0)], D[('vehicle_local_position', 0)], D.get(('vehicle_visual_odometry', 0)), D.get(('manual_control_setpoint', 0))
    off = float(np.load(os.path.join(W, "off.npy")))
    run = np.load(os.path.join(W, "run140e.npz"))
    scan_t = run["scan_t"] - off
    a_min, a_inc = float(run["angle_min"]), float(run["angle_inc"])
    ev = []
    for i in range(len(att['timestamp'])):
        ev.append((att['timestamp'][i] * 1e-6, 0, i))
    for i in range(len(lp['timestamp'])):
        ev.append((lp['timestamp'][i] * 1e-6, 1, i))
    if mc is not None:
        for i in range(len(mc['timestamp'])):
            ev.append((mc['timestamp'][i] * 1e-6, 2, i))
    if vo is not None:
        for i in range(len(vo['timestamp'])):
            ev.append((vo['timestamp'][i] * 1e-6, 3, i))
    for i in range(len(scan_t)):
        ev.append((scan_t[i] + 0.17, 4, i))  # a scan arrives after its turn (stamped at the start, 6 Hz)
    ev.sort(key=lambda e: (e[0], e[1]))

    sup = PositionSupervisor(rate_hz=10.0, v_nudge=0.08, allow_lidar=True, allow_vio=True)
    sm = SelfMap(seconds=self_s, grow_s=float(sys.argv[4]) if len(sys.argv) > 4 else 15.0)
    gmap = None
    mount = (0.0, 0.0, 0.23)
    tick, next_tick = 0.1, ev[0][0] + 0.1
    pubs = []
    t_ready = None
    last_search = -1e9
    last_wide = -1e9
    n_fix = 0
    fixes = []
    for t, kind, i in ev:
        while next_tick <= t:
            o = sup.step(next_tick)
            if o is not None:
                pubs.append((next_tick, o["pos"][0], o["pos"][1], o["source"], o["ekf_xy"][0], o["ekf_xy"][1]))
            next_tick += tick
        if kind == 0:
            sup.on_ekf_att(t, tuple(float(att['q[%d]' % k][i]) for k in range(4)))
        elif kind == 1:
            sup.on_ekf_lpos(t, float(lp['x'][i]), float(lp['y'][i]), float(lp['z'][i]), float(lp['vx'][i]), float(lp['vy'][i]),
                            float(lp['vz'][i]), hagl=float(lp['dist_bottom'][i]), hagl_valid=bool(lp['dist_bottom_valid'][i]),
                            xy_valid=bool(lp['xy_valid'][i]), xy_rst=int(lp['xy_reset_counter'][i]),
                            vxy_rst=int(lp['vxy_reset_counter'][i]), hdg_rst=int(lp['heading_reset_counter'][i]))
        elif kind == 2:
            sup.on_rc(t, float(mc['roll'][i]), float(mc['pitch'][i]), float(mc['yaw'][i]), float(mc['throttle'][i]))
        elif kind == 3:
            px, py = float(vo['position[0]'][i]), float(vo['position[1]'][i])
            if not (math.isfinite(px) and math.isfinite(py)):
                continue
            ts = float(vo['timestamp_sample'][i]) * 1e-6
            sup.on_vio_pose(ts if abs(ts - t) < 5 else t, (px, py, float(vo['position[2]'][i])),
                            (float(vo['q[1]'][i]), float(vo['q[2]'][i]), float(vo['q[3]'][i]), float(vo['q[0]'][i])),
                            None, t, prealigned_ned=True, ext_quality=int(vo['quality'][i]))
        elif kind == 4:
            ts_ = scan_t[i]
            ek = sup.ekf_at(ts_)
            if ek is None or ek[9] < 0.35:
                continue
            r = run["scans"][i].astype(float)
            r = np.nan_to_num(r, nan=0.0)
            L, _ = level_scan(r, a_min, a_inc, ek[6], -ek[7], mount, rmin=0.35, rmax=11.5, height=ek[9])
            if gmap is None:
                sm.add(ts_, L, ek)
                if sm.ready(ts_):
                    gmap = sm.build()
                    t_ready = t
                    print("self map at FC %.1f s: %s" % (t, sm.info))
                continue
            if len(L) < 16:
                sup.on_lidar_fix(ts_, None, 0, 0.0, len(L), now=t)
                continue
            prior, need, ek = sup.map_prior_from_ekf(ts_, default_init=(ek[0], -ek[1], -ek[8]))
            has = sup.map_to_ekf is not None
            fix = icp(gmap, L, prior)
            ok = fix is not None and fix["rank"] == 3 and fix["inl"] >= (0.90 if not has else 0.80)
            if not ok and (need or not has) and t - last_search > (0.2 if not has else 0.4):
                last_search = t
                p2, _ = search(gmap, L, prior, xy=(2.0 if not has else 0.6), yaw_deg=(25.0 if not has else 6.0))
                f2 = icp(gmap, L, p2)
                if f2 is not None and (fix is None or (f2["rank"], f2["inl"]) > (fix["rank"], fix["inl"])):
                    fix = f2
            if has and need and (fix is None or fix["rank"] < 3 or fix["inl"] < 0.5) and t - last_wide > 1.5:
                last_wide = t  # pos_supervisor lidar_worker: wide 1.5 m / 15 deg search every 1.5 s while lost
                p3, _ = search(gmap, L, prior, xy=1.5, yaw_deg=15.0)
                f3 = icp(gmap, L, p3)
                if f3 is not None and (fix is None or (f3["rank"], f3["inl"]) > (fix["rank"], fix["inl"])):
                    fix = f3
            if fix is not None:
                st = sup.on_lidar_fix(ts_, fix["pose"], fix["rank"], fix["inl"], fix["n"], now=t, u_perp=fix.get("u_perp"),
                                      lxy=fix.get("lxy"), thr=fix.get("thr"))
                n_fix += st in ("ok", "init", "relock", "hover")
                if sm.grow(ts_, L, fix["pose"], st, fix["rank"], fix["inl"]):
                    g2 = sm.rebuild(ts_)
                    if g2 is not None:
                        gmap = g2
                if sup.map_to_ekf is not None:
                    nx_, ny_, _ = sup._map_pose_to_ned(fix["pose"])
                    fixes.append((ts_, nx_, ny_, st, fix["rank"], fix["inl"]))
            else:
                sup.on_lidar_fix(ts_, None, 0, 0.0, 0, now=t)

    P = np.array([(p[0], p[1], p[2], p[4], p[5]) for p in pubs])
    src = np.array([p[3] for p in pubs])
    # truth (lidar SLAM, NED), aligned to the EKF on its first 30 s
    U = np.load(os.path.join(W, "map140_slam.npz"))["poses"]
    E = run["ekf"]
    tU = U[:, 0] - off
    X = np.c_[np.interp(U[:, 0], E[:, 0], E[:, 1]), np.interp(U[:, 0], E[:, 0], E[:, 2])]
    L_ = U[:, 1:3]
    s = tU < tU[0] + 30
    ma, mb = L_[s].mean(0), X[s].mean(0)
    H = (L_[s] - ma).T @ (X[s] - mb)
    yw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[math.cos(yw), -math.sin(yw)], [math.sin(yw), math.cos(yw)]])
    F = (L_ - ma) @ R.T + mb
    F[:, 1] *= -1  # FLU y -> NED y
    m = (P[:, 0] >= tU[0]) & (P[:, 0] <= tU[-1])
    P, src = P[m], src[m]
    tx, ty = np.interp(P[:, 0], tU, F[:, 0]), np.interp(P[:, 0], tU, F[:, 1])
    e_pub = np.hypot(P[:, 1] - tx, P[:, 2] - ty)
    e_ekf = np.hypot(P[:, 3] - tx, P[:, 4] - ty)
    print("self map builds: %d (%s)" % (sm.builds, sm.info))
    print("lidar fixes used: %d; sources after the map: %s" % (n_fix, {k: int((src[P[:, 0] > (t_ready or 1e18)] == k).sum()) for k in set(src)}))
    print("\nerror vs lidar-SLAM track (m): published target | FC EKF (what flew)")
    t0 = P[0, 0]
    for k in range(0, int(P[-1, 0] - t0), 60):
        q = (P[:, 0] >= t0 + k) & (P[:, 0] < t0 + k + 60)
        if q.sum():
            print("  FC %3.0f-%3.0f s   median %.2f max %.2f | median %.2f max %.2f" % (
                t0 + k, t0 + k + 60, np.median(e_pub[q]), e_pub[q].max(), np.median(e_ekf[q]), e_ekf[q].max()))
    q = (P[:, 0] >= 257) & (P[:, 0] <= 292)
    print("  360 turn (257-292 s): published median %.2f max %.2f | EKF median %.2f max %.2f" % (
        np.median(e_pub[q]), e_pub[q].max(), np.median(e_ekf[q]), e_ekf[q].max()))
    if t_ready is not None:
        q = P[:, 0] > t_ready + 5
        print("  after the map (+5 s): published median %.2f p95 %.2f | EKF median %.2f p95 %.2f" % (
            np.median(e_pub[q]), np.percentile(e_pub[q], 95), np.median(e_ekf[q]), np.percentile(e_ekf[q], 95)))
    Fx = np.array([(f[0], f[1], f[2]) for f in fixes])
    fst = np.array([f[3] for f in fixes])
    ef = np.hypot(Fx[:, 1] - np.interp(Fx[:, 0], tU, F[:, 0]), Fx[:, 2] - np.interp(Fx[:, 0], tU, F[:, 1]))
    from collections import Counter
    print("\nlidar fix (map pose in NED) vs lidar-SLAM track, and fix statuses per minute:")
    for k in range(0, int(P[-1, 0] - t0), 60):
        q = (Fx[:, 0] >= t0 + k) & (Fx[:, 0] < t0 + k + 60)
        if q.sum():
            print("  FC %3.0f-%3.0f s  n %3d  median %.2f p95 %.2f  %s" % (t0 + k, t0 + k + 60, q.sum(), np.median(ef[q]),
                  np.percentile(ef[q], 95), dict(Counter(fst[q]).most_common(4))))
    q = (Fx[:, 0] >= 257) & (Fx[:, 0] <= 292)
    print("  360 turn: n %d median %.2f p95 %.2f" % (q.sum(), np.median(ef[q]), np.percentile(ef[q], 95)))
    np.savez(os.path.join(W, "replay_self_map.npz"), P=P, src=src, e_pub=e_pub, e_ekf=e_ekf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
