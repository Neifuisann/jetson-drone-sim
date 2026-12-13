#!/usr/bin/env python3
"""Replay selected 2026-12-12 belly endpoints, from the repository root.

  python3 real/laptop/landing_eval.py

Use video PTS from belly_track.py because MJPEG seeking can return a
different frame. Last crossing on descent avoids earlier passes. Test the
same ascent key against three queries 0.2 s apart (5 Hz). Decode, ULog
lookup and key preparation are outside the one-thread query CPU timer.
Full-resolution SIFT is a laptop-only cross-check, never ground truth.
"""
import glob
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pyulog import ULog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jetson'))
from belly_vel import r_from_q
from landing_vision import Matcher, floor

# Segment start times relative to the ULog. For 148, scale change vs
# range fixes the ambiguous yaw fit. Keep the two starts 60 s apart.
CASES = {
    142: ('belly/flight_20261212', (0, 13.80), (9, 553.65)),
    148: ('flight_20261212_2000/belly_f3', (0, -26.485), (1, 33.515)),
    145: ('flight_20261212_1831/belly', (0, 7.549), (5, 307.49)),
}


def frames(n, folder, seg, log, targets, descent, parked=False):
    j, start = seg
    f = next(folder.glob('belly_*_%04d.mkv' % j))
    times = np.load(folder / ('track_' + f.stem + '.npz'))['t'] + start
    ds = log.get_dataset('distance_sensor').data
    att = log.get_dataset('vehicle_attitude').data
    stamps = times * 1e6 + log.start_timestamp
    heights = np.interp(stamps, ds['timestamp'], ds['current_distance'])
    indices = []
    for target in targets:
        if parked:
            # Same parked aircraft at FC 2 and 3 s, before liftoff at 5 s.
            indices.append(np.argmin(abs(times-target)))
        elif descent:
            i = np.flatnonzero(heights >= target)[-1]
            if i + 1 < len(times) and target - heights[i+1] < heights[i] - target:
                i += 1
            indices.extend(np.argmin(abs(times - times[i] - dt)) for dt in (-.2, 0, .2))
        else:
            indices.append(0 if n == 145 else np.argmin(abs(heights-target)))
    data = {}
    cap = cv2.VideoCapture(str(f))
    for i in range(max(indices)+1):
        if not cap.grab():
            raise ValueError('Missing video frame %d' % i)
        if i in indices:
            img = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
            k = np.argmin(abs(att['timestamp'] - stamps[i]))
            rot = r_from_q(*(att['q[%d]' % a][k] for a in range(4)))
            data[i] = (cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA),
                       heights[i], rot, img, times[i])
    cap.release()
    return [data[i] for i in indices]


def reference(a, b, mask):
    # Different features and a pixel similarity model. Only report
    # pairs with strong support. Metric conversion shares calibration.
    def features(frame):
        img = frame[3]
        im = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), 6), -4, 128)
        kp, desc = cv2.SIFT_create(contrastThreshold=.05).detectAndCompute(
            im, cv2.resize(mask, (1280, 720), interpolation=cv2.INTER_NEAREST))
        return (np.float32([p.pt for p in kp]) - 1.5) / 4, desc
    p, d = features(a)
    q, e = features(b)
    matches = [(u.queryIdx, u.trainIdx) for u, v in cv2.BFMatcher().knnMatch(d, e, k=2)
               if u.distance < .74*v.distance]
    if len(matches) < 12:
        return None
    i, j = np.array(matches).T
    m, valid = cv2.estimateAffinePartial2D(q[j], p[i], ransacReprojThreshold=3)
    if m is None or valid.sum() < 12 or not .8 < np.linalg.norm(m[:, 0]) < 1.2:
        return None
    ok = valid.ravel() > 0
    delta = floor(p[i[ok]], *a[1:3]) - floor(q[j[ok]], *b[1:3])
    print('SIFT inliers', len(delta), 'NE m', np.median(delta, axis=0))
    return np.median(delta, axis=0)


def main():
    cv2.setNumThreads(1)
    for n, (folder, up, down) in CASES.items():
        log = ULog(glob.glob('data_bench/fclog/log%d_*.ulg' % n)[0],
                   ['distance_sensor', 'vehicle_attitude'])
        if n == 148:
            first, last = frames(n, path, up, log, [2., 3.], False, parked=True)
            for name in ('orb', 'klt'):
                m = Matcher(name)
                count, centre, offset = m.measure(m.prepare(first[0]), *first[1:3], *last[:3])
                print('parked', name, count, centre, 'apparent motion m',
                      None if offset is None else np.linalg.norm(offset))
        targets = [.9, .8] if n == 145 else [.3, .5, .8, 1.]
        path = Path('data_bench') / folder
        keys = frames(n, path, up, log, targets, False)
        queries = frames(n, path, down, log, targets, True)
        for k, (target, a) in enumerate(zip(targets, keys)):
            group = queries[k*3:k*3+3]
            b = group[1]
            print(n, target, 'FC %.3f -> %.3f s, %.3f -> %.3f m' % (a[4], b[4], a[1], b[1]))
            ref = reference(a, b, Matcher('orb').mask)
            for method in ('orb', 'klt'):
                matcher = Matcher(method)
                key = matcher.prepare(a[0])
                def run():
                    return [matcher.measure(key, a[1], a[2], *frame[:3]) for frame in group]
                results = run()
                start = time.process_time()
                for _ in range(10):
                    run()
                ms = (time.process_time() - start)*1000/30
                votes = [r[0] for r in results]
                centre = [int(r[1]) for r in results]
                passed = min(votes) >= 12 and all(centre)
                print(method, votes, centre, '%.3f ms/frame' % ms, 'support', passed)
                if ref is not None and results[1][2] is not None:
                    print('candidate NE m', results[1][2], 'difference m',
                          np.linalg.norm(results[1][2]-ref))


if __name__ == '__main__':
    main()
