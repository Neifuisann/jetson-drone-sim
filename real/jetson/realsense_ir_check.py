#!/usr/bin/env python3
"""Sweep D430 infrared exposure x gain with the projector off and score each for VIO.

The camera must be free: stop the boot depth supervisor first
(`pkill -f realsense_start.py`), restart it afterwards (`python3 realsense_start.py`
from ~/ps4cam-drone-depth, or reboot). Keep the camera still; people moving in view
are tolerated (noise is a robust estimate).

Per setting, on the left/right IR images at the VIO resolution (424x240 by default):
  mean   mean grey level (0-255)
  sat%   share of pixels at 250 or more
  snr    mean / temporal noise (noise from frame-to-frame differences, median-based);
         the sim's OpenVINS held at ~10, degraded at ~6, failed at ~2.4 (docs/sim.md, VIO section)
  fast   FAST corners (threshold 20, after histogram equalisation, as OpenVINS does),
         mean of left and right
  blur   pixels smeared at a 90 deg/s yaw during the exposure, at this resolution
Saves the left IR image of each setting to --out for a look.
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs

EXPOSURES = (1000, 2000, 3000, 4000, 6000, 8000, 10000)
GAINS = (16, 32, 64, 96, 128)


def temporal_noise(frames):
    """Robust per-pixel noise sigma from successive differences (motion pixels ignored)."""
    diffs = [np.abs(frames[i + 1].astype(np.int16) - frames[i].astype(np.int16)) for i in range(len(frames) - 1)]
    d = np.concatenate([x.ravel() for x in diffs]).astype(np.float32)
    mad = np.median(d)
    if mad == 0:  # quantised, very clean: fall back to the std of small differences
        small = d[d <= 3]
        return max(float(np.sqrt(np.mean(small ** 2) / 2)), 0.3)
    return float(1.4826 * mad / math.sqrt(2))  # |a-b| of two N(0,s) is half-normal with scale s*sqrt2


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--width', type=int, default=424)
    p.add_argument('--height', type=int, default=240)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--frames', type=int, default=8, help='frames scored per setting')
    p.add_argument('--emitter', type=int, default=0, help='1 = projector on (to compare)')
    p.add_argument('--out', default=os.path.expanduser('~/ir_check'))
    p.add_argument('--exposures', default=','.join(map(str, EXPOSURES)), help='us, comma separated')
    p.add_argument('--gains', default=','.join(map(str, GAINS)), help='comma separated')
    p.add_argument('--reset', action='store_true',
                   help='hardware-reset the D430 first (needed after the depth supervisor: opens, then no frames)')
    args = p.parse_args()
    exposures = [int(x) for x in args.exposures.split(',')]
    gains = [int(x) for x in args.gains.split(',')]
    if args.reset:
        rs.context().devices[0].hardware_reset()
        for _ in range(30):
            time.sleep(0.5)
            if len(rs.context().devices):
                break
        time.sleep(1)
    os.makedirs(args.out, exist_ok=True)

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.infrared, 1, args.width, args.height, rs.format.y8, args.fps)
    cfg.enable_stream(rs.stream.infrared, 2, args.width, args.height, rs.format.y8, args.fps)
    profile = pipe.start(cfg)
    sensor = profile.get_device().first_depth_sensor()
    sensor.set_option(rs.option.emitter_enabled, float(args.emitter))
    sensor.set_option(rs.option.enable_auto_exposure, 0)
    intr = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile().get_intrinsics()
    fast = cv2.FastFeatureDetector_create(threshold=20)
    blur_per_us = intr.fx * math.radians(90) / 1e6

    rows = []
    print('{:>6} {:>4} {:>6} {:>5} {:>6} {:>5} {:>5}'.format('exp_us', 'gain', 'mean', 'sat%', 'snr', 'fast', 'blur'))
    try:
        for exposure in exposures:
            for gain in gains:
                sensor.set_option(rs.option.exposure, float(exposure))
                sensor.set_option(rs.option.gain, float(gain))
                for _ in range(6):  # settings take a couple of frames to apply
                    pipe.wait_for_frames()
                left, right = [], []
                for _ in range(args.frames):
                    fs = pipe.wait_for_frames()
                    left.append(np.asanyarray(fs.get_infrared_frame(1).get_data()).copy())
                    right.append(np.asanyarray(fs.get_infrared_frame(2).get_data()).copy())
                both = np.stack(left + right)
                mean = float(both.mean())
                sat = float((both >= 250).mean() * 100)
                noise = (temporal_noise(left) + temporal_noise(right)) / 2
                corners = np.mean([len(fast.detect(cv2.equalizeHist(img))) for img in (left[-1], right[-1])])
                row = dict(exposure_us=exposure, gain=gain, mean=round(mean, 1), sat_pct=round(sat, 2),
                           noise=round(noise, 2), snr=round(mean / noise, 1), fast=int(corners),
                           blur_px=round(exposure * blur_per_us, 2))
                rows.append(row)
                print('{exposure_us:>6} {gain:>4} {mean:>6} {sat_pct:>5} {snr:>6} {fast:>5} {blur_px:>5}'.format(**row),
                      flush=True)
                cv2.imwrite(os.path.join(args.out, 'ir_{}us_g{}.png'.format(exposure, gain)), left[-1])
                if sat > 5:  # brighter gains only saturate more at this exposure
                    break
    finally:
        pipe.stop()
    with open(os.path.join(args.out, 'sweep.json'), 'w') as f:
        json.dump(dict(width=args.width, height=args.height, emitter=args.emitter, fx=intr.fx, rows=rows), f, indent=1)


if __name__ == '__main__':
    main()
