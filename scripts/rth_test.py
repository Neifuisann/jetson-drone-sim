#!/usr/bin/env python3
"""python3 scripts/rth_test.py --out /tmp/rth-offline [--case clear]

Socket-free regression, not PX4. 20 Hz velocity lag model, analytic lidar
and forward depth, actual ICP and 5 Hz projected grey pad images. Use a
0.4 m swept radius even for the short side of the frame. All obstacles
are defined in north/east metres. Truth is reserved for sensors and scoring.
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
sys.path.insert(0, str(ROOT/'real/loopclose'))
from scan_loc import GridMap, icp
from pad import Detector, rotation
from rth import Return, limit, wrap
from obstacle_px4 import lidar_bins, merge

CASES = ['clear', 'blocked', 'wall', 'blank', 'dark', 'table']
RADIUS = .40


def boxes(case):
    # Centres, half-widths and top heights. The outbound leg goes around
    # the west side so the centre-line obstruction tests the return only.
    room = [[-2.6, 0, .05, 4, 3], [8, 0, .05, 4, 3],
            [2.7, -4, 5.3, .05, 3], [2.7, 4, 5.3, .05, 3]]
    return np.array(room + {'blocked': [[2.8, 0, .18, .16, 2]],
                            'wall': [[2.7, 1.5, 2.1, .06, 2]],
                            'table': [[.4, 1.65, .5, .35, .64]]}.get(case, []))


def clearance(xy, obstacles):
    return float(np.linalg.norm(np.maximum(abs(xy-obstacles[:, :2])-obstacles[:, 2:4], 0),
                                axis=1).min()-RADIUS)


def scan(xy, yaw, objects, angles):
    d = np.array([np.cos(yaw+angles), np.sin(yaw+angles)]).T
    d[abs(d) < 1e-8] = 1e-8
    a = (objects[:, :2]-objects[:, 2:4]-xy)[:, None, :]/d
    b = (objects[:, :2]+objects[:, 2:4]-xy)[:, None, :]/d
    near, far = np.minimum(a, b).max(2), np.maximum(a, b).min(2)
    return np.min(np.where((near <= far) & (near > 0), near, 8.), axis=0).clip(0, 8)


def cloud(ranges, a):
    valid = (ranges > .15) & (ranges < 7.99)
    return np.column_stack([np.cos(a[valid]), np.sin(a[valid])])*ranges[valid, None]


class HomeMap:
    def __init__(self, points):
        self.grid = GridMap.build(points, min_hits=1)

    def offset(self, points, estimate, yaw):
        if np.linalg.norm(estimate) > 2.65:
            return None
        f = icp(self.grid, points, [*estimate, yaw], gate=.85)
        if f and f['rank'] == 3 and f['inl'] > .55 and abs(wrap(f['pose'][2]-yaw)) < .12:
            if np.linalg.norm(f['pose'][:2]-estimate) <= .8:
                return -f['pose'][:2]
        return None


def route(case):
    return ([np.array([n, e]) for n, e in [(0, -1.8), (5.5, -1.8)]]
            if case == 'blocked' else []) + [np.array([5.5, 0.])]


def bias(case, rep):
    m = [.3, .45, .6][rep]
    return m*np.array([0., -1.]) if case == 'wall' else m*np.array([.8, -.6])


def run(case, rep, ray, art):
    obj = boxes(case)
    rng = np.random.RandomState(77+rep)
    dt = .05
    yaw, h = 0., .196
    p, vel = np.zeros(2), np.zeros(4)
    angles = np.radians(np.arange(360))
    path = route(case)
    drift = bias(case, rep)
    nav = None
    det = Detector('A3')
    fix = mapped = None
    costs, trace = [], []
    nearest = 99.
    steps = 0
    last_phase = ''
    landed = False
    start = None
    for k in range(2400):
        t = k*dt
        nearest = min(nearest, clearance(p, obj))
        if nav is None:
            cmd = np.zeros(4)
            cmd[2] = np.clip(h-1.05, -.45, .2)
            if h > 1.:
                if not steps:
                    home_map = HomeMap(cloud(scan(p, yaw, obj[obj[:, 4]>h], angles), angles))
                steps += 1
                cmd[:2] = limit(path[0]-p, .55)
                cmd[3] = np.clip(wrap(.65-yaw), -.24, .24)
                if np.linalg.norm(path[0]-p) < .05:
                    path.pop(0)
                    if not path:
                        nav, start = Return(0.), t
        else:
            estimate = p+drift*min(1., (t-start)/5.)
            if k % 4 == 0 or last_phase == '':
                r = scan(p, yaw, obj[obj[:, 4]>h+.07], angles)
                r = np.where(r < 8, r+rng.normal(0, .005, len(r)), 8.)
                lid = lidar_bins(r, 0, -math.pi/180, 0, 0, h)
                depth = np.full(72, 65535)
                cone = np.arange(-8, 9)
                depth[cone] = (scan(p, yaw, obj, np.radians(cone*5))*100).astype(int)
                bins = merge(lid, depth)
                mapped = home_map.offset(cloud(r, angles), estimate, yaw)
                if nav.phase in ('acquire', 'descend') and not nav.fallback:
                    R = rotation(0, 0, yaw)
                    img = (np.full((360, 640), 125, np.uint8) if case == 'blank'
                           else render(art, ray, h, R, -p))
                    if case == 'dark':
                        img = img//128
                    tic = time.process_time()
                    fix = det.update(img, h, R, t)
                    costs.append(1000*(time.process_time()-tic))
            cmd = nav.step(t, -estimate, yaw, h, bins, mapped, fix)
            if nav.phase != last_phase:
                trace.append([round(t-start, 2), nav.phase])
                last_phase = nav.phase
            if nav.phase == 'hold':
                break
            if nav.phase == 'land':
                cmd[2] = .30
                if h <= .196:
                    landed = True
                    break
        vel += dt/.20*(cmd-vel)
        p += dt*(vel[:2]+rng.normal(0, .006, 2))
        yaw = wrap(yaw+dt*vel[3])
        h -= vel[2]*dt
    return dict(engine='kinematic', case=case, rep=rep, drift_m=float(np.linalg.norm(drift)),
                landed=landed, error=float(np.linalg.norm(p)) if landed else None,
                clearance=nearest, contacts=int(nearest <= 0), events=nav.events, phases=trace,
                reason=nav.reason or ('' if landed else 'timeout'), fallback=nav.fallback,
                home_s=None if nav.arrival is None else nav.arrival-start,
                lock_s=None if nav.lock is None else nav.lock-nav.arrival,
                cpu_ms=float(np.mean(costs)) if costs else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--case', choices=CASES)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    ray = rays(640)
    art = cv2.imread(str(ROOT/'sim/rth/pad_A3.png'), 0)
    for case in ([args.case] if args.case else CASES):
        for i in range(3):
            row = run(case, i, ray, art)
            (args.out/('%s_%s.json' % (case, i))).write_text(json.dumps(row, indent=2))
            print(case, i, row['error'], row['clearance'], row['reason'], row['events'], flush=True)


if __name__ == '__main__':
    main()
