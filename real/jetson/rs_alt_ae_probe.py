#!/usr/bin/env python3
"""Probe D430 (fw 5.17) --alternate camera AE limits, hardware AE ROI, live laser_power / setpoint
writes while emitter_on_off=1, and Nano CPU time for the 256-entry photometric LUT.

Run on the Jetson host (python3.6, camera free; stop VIO / boot depth supervisor first):
  python3 ~/drone_ws/scripts/rs_alt_ae_probe.py [--no-reset]

Measures (no guessing):
  1. Exposure cap sweep (6000 / 10000 / 14000 / 16000 us) with camera AE + emitter_on_off=1:
     clean ROI p50 / spread (p95-p05), dotted p50 / sat%, actual exp / gain, depth fill %, drops.
  2. Hardware AE ROI (middle band y 25-87.5 %, x 10-90 %) vs full frame.
  3. Live writes while streaming with emitter_on_off=1 (without toggling emitter_on_off off):
     - laser_power (150 -> 90 -> 60 -> 240 -> 150 mW): OK/error, write ms, drops, clean grey, fill %
     - advanced-mode meanIntensitySetPoint (1200 -> 2000 -> 2600): OK/error, write ms, drops, response
  4. 2x 640x480 uint8 LUT CPU time on this machine (cv2.LUT vs numpy indexing).
"""
import argparse
import os
import sys
import time

import numpy as np
import pyrealsense2 as rs
try:
    import cv2
except ImportError:
    cv2 = None

MD = rs.frame_metadata_value
ROI = (64, 120, 576, 420)  # x0, y0, x1, y1 on 640x480


def reset_dev():
    ctx = rs.context()
    if not len(ctx.devices):
        sys.exit("no RealSense found")
    ctx.devices[0].hardware_reset()
    time.sleep(3)
    for _ in range(30):
        time.sleep(0.5)
        ctx = rs.context()
        if len(ctx.devices):
            return ctx, ctx.devices[0]
    sys.exit("RealSense did not come back after hardware reset")


def set_roi(depth, roi):
    x0, y0, x1, y1 = roi
    rs_roi = depth.as_roi_sensor()
    r = rs.region_of_interest()
    r.min_x, r.min_y, r.max_x, r.max_y = int(x0), int(y0), int(x1 - 1), int(y1 - 1)
    rs_roi.set_region_of_interest(r)


def measure(pipe, seconds=2.5, settle_s=1.0):
    """Collect stats on clean vs dotted frames (auto-detecting which parity fills more)."""
    t0 = time.time()
    while time.time() - t0 < settle_s:
        pipe.wait_for_frames(2000)
    buckets = {0: {"p50": [], "spread": [], "sat": [], "fill": [], "exp": [], "gain": []},
               1: {"p50": [], "spread": [], "sat": [], "fill": [], "exp": [], "gain": []}}
    last_fn = None
    drops = 0
    t_end = time.time() + seconds
    x0, y0, x1, y1 = ROI
    while time.time() < t_end:
        fs = pipe.wait_for_frames(2000)
        f1 = fs.get_infrared_frame(1)
        fd = fs.get_depth_frame()
        if not f1:
            continue
        fn = f1.get_frame_number()
        if last_fn is not None and fn > last_fn + 1:
            drops += fn - last_fn - 1
        last_fn = fn
        m = fn % 2
        if hasattr(MD, "frame_emitter_mode") and f1.supports_frame_metadata(MD.frame_emitter_mode):
            m = 1 if f1.get_frame_metadata(MD.frame_emitter_mode) > 0 else 0
        img = np.asanyarray(f1.get_data())
        sub = img[y0:y1:4, x0:x1:4]
        p05, p50, p95 = np.percentile(sub, [5, 50, 95])
        sat = float((sub >= 250).mean()) * 100.0
        fill = float((np.asanyarray(fd.get_data())[::8, ::8] > 0).mean()) * 100.0 if fd else 0.0
        exp_us = float(f1.get_frame_metadata(MD.actual_exposure)) if f1.supports_frame_metadata(MD.actual_exposure) else 0.0
        gain = float(f1.get_frame_metadata(MD.gain_level)) if f1.supports_frame_metadata(MD.gain_level) else 0.0
        b = buckets[m]
        b["p50"].append(p50)
        b["spread"].append(p95 - p05)
        b["sat"].append(sat)
        b["fill"].append(fill)
        b["exp"].append(exp_us)
        b["gain"].append(gain)
    # Dotted = whichever parity has higher depth fill (or higher p50 if tie)
    f0 = np.mean(buckets[0]["fill"]) if buckets[0]["fill"] else -1
    f1_ = np.mean(buckets[1]["fill"]) if buckets[1]["fill"] else -1
    if abs(f0 - f1_) > 2.0:
        d_k, c_k = (0, 1) if f0 > f1_ else (1, 0)
    else:
        p0 = np.mean(buckets[0]["p50"]) if buckets[0]["p50"] else -1
        p1 = np.mean(buckets[1]["p50"]) if buckets[1]["p50"] else -1
        d_k, c_k = (0, 1) if p0 >= p1 else (1, 0)
    c, d = buckets[c_k], buckets[d_k]
    def avg(xs):
        return float(np.mean(xs)) if xs else float("nan")
    return dict(
        n_clean=len(c["p50"]), n_dot=len(d["p50"]), drops=drops,
        exp=avg(c["exp"]), gain=avg(c["gain"]),
        c_p50=avg(c["p50"]), c_spread=avg(c["spread"]), c_sat=avg(c["sat"]), c_fill=avg(c["fill"]),
        d_p50=avg(d["p50"]), d_sat=avg(d["sat"]), d_fill=avg(d["fill"]),
    )


def fmt_row(label, r):
    return ("%-24s | exp %5.0f us g%3.0f | clean p50 %4.1f spr %4.1f sat %4.1f%% | "
            "dot p50 %5.1f sat %4.1f%% | fill %4.1f%% (clean %4.1f%%) | n %2d/%2d drop %d") % (
        label, r["exp"], r["gain"], r["c_p50"], r["c_spread"], r["c_sat"],
        r["d_p50"], r["d_sat"], r["d_fill"], r["c_fill"], r["n_clean"], r["n_dot"], r["drops"])


def open_alt_pipe(ctx, dev, exp_cap, setpoint=2000, laser=150, use_roi=True):
    depth = dev.first_depth_sensor()
    for opt, val in ((rs.option.emitter_on_off, 0), (rs.option.emitter_enabled, 1)):
        if depth.supports(opt):
            depth.set_option(opt, val)
    adv = rs.rs400_advanced_mode(dev)
    if adv.is_enabled():
        c = adv.get_ae_control()
        c.meanIntensitySetPoint = int(setpoint)
        adv.set_ae_control(c)
    depth.set_option(rs.option.enable_auto_exposure, 1)
    for opt, val in (("auto_exposure_limit_toggle", 1), ("auto_exposure_limit", exp_cap),
                     ("auto_gain_limit_toggle", 1), ("auto_gain_limit", 248)):
        o = getattr(rs.option, opt, None)
        if o is not None and depth.supports(o):
            depth.set_option(o, float(val))
    depth.set_option(rs.option.laser_power, float(laser))
    cfg = rs.config()
    cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
    cfg.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
    cfg.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipe = rs.pipeline(ctx)
    pipe.start(cfg)
    t_on = time.time() + 1.0
    while time.time() < t_on:
        pipe.wait_for_frames(3000)
    if use_roi:
        try:
            set_roi(depth, ROI)
        except RuntimeError as e:
            print("ROI failed:", e, flush=True)
    depth.set_option(rs.option.emitter_on_off, 1)
    return pipe, depth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-reset", action="store_true")
    a = ap.parse_args()

    if a.no_reset:
        ctx = rs.context()
        if not len(ctx.devices):
            sys.exit("no RealSense found")
        dev = ctx.devices[0]
    else:
        ctx, dev = reset_dev()
    print("Device: %s fw %s USB %s" % (
        dev.get_info(rs.camera_info.name), dev.get_info(rs.camera_info.firmware_version),
        dev.get_info(rs.camera_info.usb_type_descriptor)), flush=True)

    print("\n=== 1. EXPOSURE LIMIT SWEEP (camera AE + emitter_on_off=1, setpoint 2000, laser 150 mW) ===")
    for label, cap, use_roi in [
        ("6ms  full-frame (old)", 6000, False),
        ("6ms  with AE ROI",      6000, True),
        ("10ms with AE ROI",     10000, True),
        ("14ms with AE ROI",     14000, True),
        ("16ms with AE ROI",     16000, True),
    ]:
        pipe, depth = open_alt_pipe(ctx, dev, cap, setpoint=2000, laser=150, use_roi=use_roi)
        try:
            r = measure(pipe, seconds=2.5, settle_s=1.0)
            print(fmt_row(label, r), flush=True)
        finally:
            pipe.stop()

    print("\n=== 2. LIVE WRITES WHILE STREAMING (14ms cap + ROI + emitter_on_off=1, NO toggling) ===")
    pipe, depth = open_alt_pipe(ctx, dev, 14000, setpoint=2000, laser=150, use_roi=True)
    try:
        r0 = measure(pipe, seconds=2.0, settle_s=0.5)
        print(fmt_row("baseline 150mW sp2000", r0), flush=True)

        # Test live laser_power writes
        for lp in (90, 60, 240, 150):
            t0 = time.time()
            try:
                depth.set_option(rs.option.laser_power, float(lp))
                ms = (time.time() - t0) * 1e3
                r = measure(pipe, seconds=2.0, settle_s=0.8)
                print(fmt_row("live laser=%3dmW (%3.0fms)" % (lp, ms), r), flush=True)
            except RuntimeError as e:
                print("live laser=%d mW FAILED: %s" % (lp, e), flush=True)
                break

        # Test live meanIntensitySetPoint writes
        adv = rs.rs400_advanced_mode(dev)
        for sp in (1200, 2000, 2600, 2000):
            t0 = time.time()
            try:
                c = adv.get_ae_control()
                c.meanIntensitySetPoint = int(sp)
                adv.set_ae_control(c)
                ms = (time.time() - t0) * 1e3
                r = measure(pipe, seconds=2.0, settle_s=0.8)
                print(fmt_row("live sp=%4d (%3.0fms)" % (sp, ms), r), flush=True)
            except RuntimeError as e:
                print("live sp=%d FAILED: %s" % (sp, e), flush=True)
                break

        # Test live auto_exposure_limit write
        t0 = time.time()
        try:
            depth.set_option(rs.option.auto_exposure_limit, 10000.0)
            ms = (time.time() - t0) * 1e3
            r = measure(pipe, seconds=1.5, settle_s=0.6)
            print(fmt_row("live exp_lim=10ms(%2.0fms)" % ms, r), flush=True)
        except RuntimeError as e:
            print("live auto_exposure_limit FAILED: %s" % e, flush=True)
    finally:
        pipe.stop()

    print("\n=== 3. LOCAL CPU BENCHMARK: 2x 640x480 LUT ===")
    img = np.random.randint(0, 256, (480, 640), dtype=np.uint8)
    lut = np.arange(256, dtype=np.uint8)
    if cv2 is not None:
        t0 = time.time()
        for _ in range(100):
            _ = cv2.LUT(img, lut)
            _ = cv2.LUT(img, lut)
        print("cv2.LUT 2x640x480: %.2f ms/pair (%.1f%% of 1 core @ 15Hz)" % (
            (time.time() - t0) * 10.0, (time.time() - t0) * 10.0 * 15.0 / 10.0), flush=True)
    t0 = time.time()
    for _ in range(100):
        _ = lut[img]
        _ = lut[img]
    print("numpy lut[img] 2x640x480: %.2f ms/pair (%.1f%% of 1 core @ 15Hz)" % (
        (time.time() - t0) * 10.0, (time.time() - t0) * 10.0 * 15.0 / 10.0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
