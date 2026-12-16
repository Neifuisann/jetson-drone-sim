#!/usr/bin/env python3
"""python3 scripts/rth_test.py --out /tmp/rth-offline [--core | --case clear]

Socket-free regression, not PX4. 20 Hz velocity lag model, analytic lidar
and forward depth, actual ICP and 5 Hz projected grey pad images. Use a
0.4 m swept radius even for the short side of the frame. All obstacles
are defined in north/east metres. Truth is reserved for sensors and scoring.

Core cases (6, shared with Gazebo SITL):
  clear, blocked, wall, blank, dark, table
Extended offline stress & safety cases (8):
  blocked_crumbs  - blocked pillar with recorded safe outbound breadcrumbs
  multi_obs       - multi-pillar + wall slalom without breadcrumbs
  table_path      - 0.64 m low table directly on return line (depth-only!)
  dead_end        - enclosed cul-de-sac (overhead=False -> safe hold, 0 contacts)
  drift_stress    - elevated drift (0.55-0.75 m) + noise recovering via lidar map
  range_jump      - 0.30 m range discontinuity during descent -> safe recover/hold
  takeover        - mid-return fast stick / SB takeover via RthHandoverGate -> cancel
  pad_loss        - pad vanishes mid-descent -> freeze descent & safe hold (no map)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from rth_pad import ROOT, rays, render
sys.path.insert(0, str(ROOT / 'real/loopclose'))
from scan_loc import GridMap, icp
from pad import Detector, rotation
from rth import Return, HomeStore, BreadcrumbTrail, RthHandoverGate, limit, wrap
from obstacle_px4 import lidar_bins, merge

CORE_CASES = ['clear', 'blocked', 'wall', 'blank', 'dark', 'table']
EXTENDED_CASES = ['blocked_crumbs', 'multi_obs', 'table_path', 'dead_end',
                  'drift_stress', 'range_jump', 'takeover', 'pad_loss']
CASES = CORE_CASES + EXTENDED_CASES
RADIUS = .40


def boxes(case):
    # Centres (N, E), half-widths (dN, dE), and top heights (m).
    room = [[-2.6, 0, .05, 4, 3], [8, 0, .05, 4, 3],
            [2.7, -4, 5.3, .05, 3], [2.7, 4, 5.3, .05, 3]]
    extra = {
        'blocked': [[2.8, 0, .18, .16, 2]],
        'blocked_crumbs': [[2.8, 0, .18, .16, 2]],
        'wall': [[2.7, 1.5, 2.1, .06, 2]],
        'table': [[.4, 1.65, .5, .35, .64]],
        'table_path': [[2.6, 0.0, .45, .35, .64]],
        'multi_obs': [[3.8, 0.25, .20, .20, 2.0],
                      [1.9, -0.55, .20, .20, 2.0],
                      [2.8, 2.35, 1.8, .08, 2.0]],
        'dead_end': [[3.8, 0.0, .08, 4.0, 2.5]],  # Full dividing wall cutting room in half
    }.get(case, [])
    return np.array(room + extra, dtype=np.float64)


def clearance(xy, obstacles):
    return float(np.linalg.norm(np.maximum(abs(xy - obstacles[:, :2]) - obstacles[:, 2:4], 0),
                                axis=1).min() - RADIUS)


def scan(xy, yaw, objects, angles):
    d = np.array([np.cos(yaw + angles), np.sin(yaw + angles)]).T
    d[abs(d) < 1e-8] = 1e-8
    a = (objects[:, :2] - objects[:, 2:4] - xy)[:, None, :] / d
    b = (objects[:, :2] + objects[:, 2:4] - xy)[:, None, :] / d
    near, far = np.minimum(a, b).max(2), np.maximum(a, b).min(2)
    return np.min(np.where((near <= far) & (near > 0), near, 8.), axis=0).clip(0, 8)


def cloud(ranges, a):
    valid = (ranges > .15) & (ranges < 7.99)
    return np.column_stack([np.cos(a[valid]), np.sin(a[valid])]) * ranges[valid, None]


class HomeMap:
    def __init__(self, points):
        self.grid = GridMap.build(points, min_hits=1)
        self._last_pose = None
        self._last_est = None

    def offset(self, points, estimate, yaw):
        est = np.asarray(estimate, dtype=np.float64)
        if np.linalg.norm(est) > 3.50:
            self._last_pose = None
            return None
        # Warm-start ICP from last locked pose moved by EKF delta so slow descent
        # never drops lock when total drift (flow + bias) approaches 0.9-1.1 m.
        seeds = []
        if self._last_pose is not None and self._last_est is not None:
            delta = est - self._last_est
            if np.linalg.norm(delta) < 0.60:
                seeds.append([self._last_pose[0] + delta[0], self._last_pose[1] + delta[1], yaw])
        seeds.append([est[0], est[1], yaw])
        for seed in seeds:
            f = icp(self.grid, points, seed, gate=.85)
            if f and f['rank'] == 3 and f['inl'] > .55 and abs(wrap(f['pose'][2] - yaw)) < .22:
                if np.linalg.norm(f['pose'][:2] - est) <= 1.25:
                    self._last_pose = np.array(f['pose'][:2], dtype=np.float64)
                    self._last_est = est.copy()
                    return -f['pose'][:2]
        return None


def route(case):
    if case in ('blocked', 'blocked_crumbs', 'table_path'):
        return [np.array([0., -1.8]), np.array([5.5, -1.8]), np.array([5.5, 0.])]
    if case == 'multi_obs':
        return [np.array([0., -2.2]), np.array([5.5, -2.2]), np.array([5.5, 0.])]
    if case == 'dead_end':
        # Spawn-side is north of dividing wall after crossing a closed door -> simulated
        # by starting return at (5.5, 0) while a full wall at N=3.8 blocks home.
        return [np.array([5.5, 0.])]
    return [np.array([5.5, 0.])]


def bias(case, rep):
    if case == 'drift_stress':
        m = [.55, .65, .75][rep]
        return m * np.array([.8, -.6])
    m = [.3, .45, .6][rep]
    return m * np.array([0., -1.]) if case == 'wall' else m * np.array([.8, -.6])


def run(case, rep, ray, art):
    obj = boxes(case)
    # In dead_end, outbound flight reaches (5.5, 0) before the dividing door closes!
    obj_out = boxes('clear') if case == 'dead_end' else obj
    rng = np.random.RandomState(77 + rep)
    dt = .05
    yaw, h = 0., .196
    p, vel = np.zeros(2), np.zeros(4)
    angles = np.radians(np.arange(360))
    path = route(case)
    drift = bias(case, rep)
    nav = None
    gate = None
    home_store = HomeStore()
    home_store.update(0.0, armed=True, landed=True, pos_ned=[0., 0., 0.], yaw=0., h=h)
    trail = BreadcrumbTrail(spacing_m=0.45, min_clearance_m=0.45, swept_radius_m=RADIUS)
    trail.reset((0.0, 0.0))
    det = Detector('A3')
    fix = mapped = None
    costs, trace = [], []
    nearest = 99.
    steps = 0
    last_phase = ''
    landed = False
    start = None
    range_jump_injected = False
    takeover_triggered = False
    takeover_stop_ok = False
    home_map = None
    bins = np.full(72, 800, dtype=np.uint16)

    for k in range(3200):
        t = k * dt
        active_obj = obj_out if nav is None else obj
        nearest = min(nearest, clearance(p, active_obj))

        if nav is None:
            cmd = np.zeros(4)
            cmd[2] = np.clip(h - 1.05, -.45, .2)
            if h > 1.:
                if not steps:
                    home_map = HomeMap(cloud(scan(p, yaw, obj_out[obj_out[:, 4] > h], angles), angles))
                steps += 1
                if case == 'blocked_crumbs' and k % 4 == 0:
                    r_out = scan(p, yaw, obj_out[obj_out[:, 4] > h + .07], angles)
                    lid_out = lidar_bins(r_out, 0, -math.pi / 180, 0, 0, h)
                    trail.record(p, h, lid_out, pos_valid=True, airborne=True)
                cmd[:2] = limit(path[0] - p, .55)
                cmd[3] = np.clip(wrap(.65 - yaw), -.24, .24)
                if np.linalg.norm(path[0] - p) < .05:
                    path.pop(0)
                    if not path:
                        crumbs = trail.points() if case == 'blocked_crumbs' else None
                        start = t
                        if case == 'takeover':
                            gate = RthHandoverGate(prestream_s=2.0, ack_timeout_s=1.0, man_override_spd=1.0)
                            ok, why = gate.request_rth(
                                t, True, False, gate.NAV_POSCTL, 'mid', home_store.record(),
                                [p[0], p[1], -h], yaw, h, True, True, [0., 0., 0., 0.],
                                cruise_height=1.05, breadcrumbs=crumbs)
                            assert ok, why
                            nav = gate.nav
                        else:
                            nav = Return(0., breadcrumbs=crumbs)
        else:
            estimate = p + drift * min(1., (t - start) / 5.)
            if k % 4 == 0 or last_phase == '':
                r = scan(p, yaw, obj[obj[:, 4] > h + .07], angles)
                r = np.where(r < 8, r + rng.normal(0, .005, len(r)), 8.)
                lid = lidar_bins(r, 0, -math.pi / 180, 0, 0, h)
                depth = np.full(72, 65535)
                cone = np.arange(-8, 9)
                depth[cone] = (scan(p, yaw, obj, np.radians(cone * 5)) * 100).astype(int)
                bins = merge(lid, depth)
                mapped = home_map.offset(cloud(r, angles), estimate, yaw)
                if nav.phase in ('acquire', 'descend') and not nav.fallback:
                    R = rotation(0, 0, yaw)
                    if case == 'pad_loss' and nav.phase == 'descend' and h < 0.72:
                        img = np.full((360, 640), 125, np.uint8)
                    elif case == 'blank':
                        img = np.full((360, 640), 125, np.uint8)
                    else:
                        img = render(art, ray, h, R, -p)
                    if case == 'dark':
                        img = img // 128
                    tic = time.process_time()
                    fix = det.update(img, h, R, t)
                    costs.append(1000 * (time.process_time() - tic))

            h_meas = h
            overhead_ok = False
            if case == 'range_jump':
                overhead_ok = (rep != 2)  # reps 0,1 test recovery climb; rep 2 tests overhead=False hold
                if nav.phase == 'descend' and h <= 0.65 and not range_jump_injected:
                    range_jump_injected = True
                if range_jump_injected:
                    h_meas = max(0.15, h - 0.30)

            if case == 'takeover':
                dt_since = t - start
                nav_state = gate.NAV_OFFBOARD if gate.ack_ok else gate.NAV_POSCTL
                sb_pos = 'mid'
                sticks = [0.0, 0.0, 0.0, 0.0]
                if dt_since >= 6.0 and not takeover_triggered:
                    takeover_triggered = True
                    if rep == 0:
                        sticks = [0.35, 0.0, 0.0, 0.0]  # Fast pitch stick override
                    elif rep == 1:
                        sb_pos = 'down'  # SB Land
                    else:
                        sb_pos = 'up'  # SB Takeoff/Hold
                obs = {
                    't': t, 'pos_ned': (estimate[0], estimate[1], -h_meas),
                    'vel_ned': tuple(vel[:3]), 'yaw': yaw, 'h': h_meas,
                    'h_valid': True, 'bins': bins, 'bins_fresh': True,
                    'home': home_store.record(), 'mapped': mapped, 'fix': fix,
                    'fresh': True, 'pilot_override': False, 'overhead_clear': False,
                }
                g_out = gate.step(t, True, False, nav_state, sb_pos, sticks, obs)
                if g_out['send_cmd'] == ('DO_SET_MODE', 1, 6, 0):
                    gate.notify_mode_ack(True)
                if takeover_triggered:
                    takeover_stop_ok = (not g_out['stream_active'] and gate.state == 'CANCELLED')
                    if takeover_stop_ok:
                        break
                sp = g_out['setpoint']
                cmd = (np.array([sp['vn'], sp['ve'], sp['vd'], sp['yaw_rate']], dtype=np.float64)
                       if sp is not None else np.zeros(4))
            else:
                cmd = nav.step(t, -estimate, yaw, h_meas, bins, mapped, fix, overhead=overhead_ok)

            if nav.phase != last_phase:
                trace.append([round(t - start, 2), nav.phase])
                last_phase = nav.phase
            if nav.phase in ('hold', 'cancel'):
                break
            if nav.phase == 'land':
                cmd[2] = .30
                if h <= .196:
                    landed = True
                    break
        vel += dt / .20 * (cmd - vel)
        p += dt * (vel[:2] + rng.normal(0, .006, 2))
        yaw = wrap(yaw + dt * vel[3])
        h -= vel[2] * dt

    return dict(
        engine='kinematic', case=case, rep=rep, drift_m=float(np.linalg.norm(drift)),
        landed=landed, error=float(np.linalg.norm(p)) if landed else None,
        clearance=nearest, contacts=int(nearest <= 0), events=nav.events if nav else [],
        phases=trace, phase=nav.phase if nav else 'none',
        reason=(nav.reason if nav else '') or ('' if landed else 'timeout'),
        fallback=bool(nav.fallback) if nav else False,
        takeover_ok=takeover_stop_ok if case == 'takeover' else None,
        home_s=None if (nav is None or nav.arrival is None) else nav.arrival - start,
        lock_s=None if (nav is None or nav.lock is None or nav.arrival is None) else nav.lock - nav.arrival,
        cpu_ms=float(np.mean(costs)) if costs else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--case', choices=CASES)
    ap.add_argument('--core', action='store_true', help='Run only the 6 core Gazebo-matched cases')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    ray = rays(640)
    art = cv2.imread(str(ROOT / 'sim/rth/pad_A3.png'), 0)
    selected = [args.case] if args.case else (CORE_CASES if args.core else CASES)
    for case in selected:
        for i in range(3):
            row = run(case, i, ray, art)
            (args.out / ('%s_%s.json' % (case, i))).write_text(json.dumps(row, indent=2))
            print(case, i, row['phase'], row['error'], round(row['clearance'], 4),
                  row['reason'], row['events'], flush=True)


if __name__ == '__main__':
    main()
