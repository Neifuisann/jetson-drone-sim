#!/usr/bin/env python3
"""python3 pad_check.py A3 [--seconds 60] [--forward 0] [--right 0.05]

Disarmed hand test only. Expected offset is pad relative to the IMU in
body metres. Hold level and still at each station. 5 Hz is enough to
test the three-frame gate without decoding the camera a second time.
The shell timeout also covers a blocked GDP connection. Never publishes.

Lean of the camera (it sits on four O-rings): hang a string with a nut from the
middle of the drone (the FC), hold the nut over the middle of the sheet at 1.0
and 0.6 m, 10 s each, and start with --right 0 (lower down the sheet leaves the
picture: the camera is 0.22 m behind the FC). An error that grows with the height is
a lean, one that stays the same is the lever. Video of 2026-12-20: 4-6 deg
backwards, which is 8 cm too far forward from 1 m and 3 cm from 0.35 m.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from pad import Detector, rotation

PIPE = ('tcpclientsrc host=127.0.0.1 port=5612 ! gdpdepay ! '
        'video/x-raw,format=GRAY8,width=640,height=360 ! '
        'appsink drop=true max-buffers=1 sync=false')


def lean(points):
    """points: (height, forward, right) errors in m. Returns (lean forward deg, lean right deg, offset forward m, offset right m)
    or None when the heights are less than 0.3 m apart. A camera leaning backwards shows the sheet too far forward."""
    p = np.array(points, dtype=float).reshape(-1, 3)
    if len(p) < 6 or p[:, 0].max() - p[:, 0].min() < .3:
        return None
    a = np.column_stack((p[:, 0], np.ones(len(p))))
    k = np.linalg.lstsq(a, p[:, 1:], rcond=None)[0]
    return (-float(np.degrees(np.arctan(k[0, 0]))), -float(np.degrees(np.arctan(k[0, 1]))), float(k[1, 0]), float(k[1, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('size', choices=['A3', 'A4'])
    ap.add_argument('--seconds', type=int, default=60)
    ap.add_argument('--forward', type=float, default=0.)
    ap.add_argument('--right', type=float, default=.05)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    detector = Detector(args.size)
    path = os.path.expanduser('~/drone_ws/data/pad_%s.jsonl' % time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(path, 'aruco' if detector.native else 'square', flush=True)
    cap = cv2.VideoCapture(PIPE, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise SystemExit('No GDP stream on 5612. Check belly-cam and BELLY_FLOW.')
    start = time.monotonic()
    due = start
    groups = {1.: [], .6: [], .3: []}
    with open(path, 'x', buffering=1) as out:
        while time.monotonic() - start < args.seconds:
            time.sleep(max(0., due-time.monotonic()))
            ok, g = cap.read()
            if not ok:
                raise SystemExit('GDP stream ended')
            now = time.monotonic()
            due = now + .2
            with open('/dev/shm/drone_vio/.vio_px4.json') as f:
                state = json.load(f)
            age = time.time()-state['t']
            fc = state['fc']
            rng, status = fc['rng'], fc['status']
            if status.get('arming_state') != 1 or status.get('age', 99)+age > 1:
                raise SystemExit('Need fresh DISARMED status')
            if (not 0 <= age < .45 or rng['age']+age > .5 or not rng['dist_bottom_valid']
                    or state.get('ekf_age', 99) > .5 or 'att_deg' not in state):
                detector.reset()
                print('Waiting for fresh range / EKF', flush=True)
                continue
            R = rotation(*np.radians(state['att_deg']))
            h = rng['dist_bottom']
            if g.ndim == 3:
                g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
            before = time.process_time()
            fix = detector.update(g, h, R, now)
            row = dict(t=round(now-start, 2), h=h, att=state['att_deg'], fix=fix,
                       ms=round(1000*(time.process_time()-before), 3), load=os.getloadavg()[0])
            if fix and fix['locked']:
                expected = rotation(0, 0, np.radians(state['att_deg'][2]))[:2, :2].dot(
                    [args.forward, args.right])
                wrong = np.array([fix['n'], fix['e']])-expected
                row['error_m'] = round(float(np.linalg.norm(wrong)), 4)
                # the same error in body axes: forward, right
                row['error_fr'] = [round(float(x), 4) for x in rotation(0, 0, np.radians(state['att_deg'][2]))[:2, :2].T.dot(wrong)]
            for target in groups:
                if abs(h-target) <= .035:
                    groups[target].append(row)
            line = json.dumps(row)
            print(line, file=out)
            print(line, flush=True)
    cap.release()
    for target, rows in groups.items():
        errors = [r['error_m'] for r in rows if 'error_m' in r]
        print(target, 'm locked', len(errors), '/', len(rows), 'median error m',
              np.median(errors) if errors else 'unknown', 'mean CPU ms',
              np.mean([r['ms'] for r in rows]) if rows else 'unknown')
        if errors:
            print('      forward, right: %+.3f %+.3f m' % tuple(np.median([r['error_fr'] for r in rows if 'error_fr' in r], axis=0)))
    # one point per height: the station with the most pictures must not outweigh the others
    st = [(np.median([r['h'] for r in v]),) + tuple(np.median([r['error_fr'] for r in v], axis=0))
          for v in ([r for r in rows if 'error_fr' in r] for rows in groups.values()) if len(v) >= 3]
    k = lean([x for x in st for _ in range(6)]) if len(st) >= 2 else None
    if k is None:
        print('Lean: hold still at 1.0 and at 0.6 m')
    else:
        print('Camera leans %+.1f deg forward, %+.1f deg right; left at height 0: %+.3f %+.3f m' % k)


if __name__ == '__main__':
    main()
