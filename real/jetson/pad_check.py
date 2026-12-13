#!/usr/bin/env python3
"""python3 pad_check.py A3 [--seconds 60] [--forward 0] [--right 0.05]

Disarmed hand test only. Expected offset is pad relative to the IMU in
body metres. Hold level and still at each station. 5 Hz is enough to
test the three-frame gate without decoding the camera a second time.
The shell timeout also covers a blocked GDP connection. Never publishes.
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
                row['error_m'] = round(float(np.linalg.norm([fix['n'], fix['e']]-expected)), 4)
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


if __name__ == '__main__':
    main()
