#!/usr/bin/env python3
"""Stress-check D430 stream configurations on the link it is on (USB 2 on the drone).

For each configuration, opens the streams through a pipeline exactly as rs_ir_pub.py does and,
for --seconds, counts per stream:
  fps      delivered frames per second
  drop     frames lost on the way: gaps in the camera's own frame counter (hardware frame
           numbers, so a frame the camera made but USB/the driver lost shows up here)
  maxgap   longest time between two frames of the stream, ms (what a VIO would starve on)
  lag      host arrival time - camera (global) timestamp, median / max ms
  pair     IR framesets where left and right carry different frame numbers (stereo out of step)
plus stalls (wait_for_frames timeouts) and the CPU this process used.
--alternate: projector lights every other frame (emitter_on_off); each frame's metadata says which.
Then also: IR pairs that were clean (no dots: what VIO gets) and depth frames that were lit (dots:
what depth wants), their rate and longest gap.

Run on the Jetson host (python3.6, pyrealsense2 from ~/.local), camera free (boot depth
supervisor stopped: kill $(cat ~/.cache/ps4cam/startup.lock)):
  python3 rs_usb_check.py --matrix                 all configurations in MATRIX, 30 s each
  python3 rs_usb_check.py --streams ir:640x480@15,depth:640x480@15 --seconds 600
Stream spec: ir:WxH@FPS (both IR), ir1:..., depth:..., comma separated.
"""
import argparse
import os
import sys
import time

import pyrealsense2 as rs

MATRIX = [
    "ir:640x480@15",
    "ir:640x480@30",
    "ir:640x480@15,depth:480x270@15",
    "ir:640x480@15,depth:640x480@15",
    "ir:640x480@30,depth:640x480@30",
]


def parse(spec):
    out = []
    for part in spec.split(","):
        kind, rest = part.split(":")
        wh, fps = rest.split("@")
        w, h = (int(v) for v in wh.split("x"))
        if kind == "ir":
            out += [("ir", 1, w, h, int(fps)), ("ir", 2, w, h, int(fps))]
        elif kind in ("ir1", "ir2"):
            out.append(("ir", int(kind[2]), w, h, int(fps)))
        elif kind == "depth":
            out.append(("depth", 0, w, h, int(fps)))
        else:
            raise ValueError(part)
    return out


def reset(ctx):
    ctx.devices[0].hardware_reset()
    time.sleep(3)
    for _ in range(30):
        time.sleep(0.5)
        ctx = rs.context()
        if len(ctx.devices):
            return ctx
    sys.exit("RealSense did not come back after the hardware reset")


def cpu_s():
    t = os.times()
    return t.user + t.system


def run(ctx, spec, seconds, exposure, gain, emitter, alternate=False, laser=240):
    streams = parse(spec)
    dev = ctx.devices[0]
    depth = dev.first_depth_sensor()
    # fw 5.17 refuses exposure/gain writes while emitter_on_off is on: settings first
    for opt, val in ((rs.option.emitter_on_off, 0), (rs.option.emitter_enabled, 1 if alternate else emitter)):
        if depth.supports(opt):
            depth.set_option(opt, val)
    depth.set_option(rs.option.enable_auto_exposure, 0)
    depth.set_option(rs.option.exposure, exposure)
    depth.set_option(rs.option.gain, gain)
    depth.set_option(rs.option.global_time_enabled, 1)
    if alternate:
        depth.set_option(rs.option.laser_power, laser)
        depth.set_option(rs.option.emitter_on_off, 1)
    LIT = rs.frame_metadata_value.frame_laser_power_mode
    alt = {"clean": 0, "lit_depth": 0, "nometa": 0, "t_clean": None, "gap_clean": 0.0, "t_lit": None, "gap_lit": 0.0}
    cfg = rs.config()
    cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
    for kind, idx, w, h, fps in streams:
        if kind == "ir":
            cfg.enable_stream(rs.stream.infrared, idx, w, h, rs.format.y8, fps)
        else:
            cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
    pipe = rs.pipeline(ctx)
    pipe.start(cfg)
    keys = [("ir%d" % i if k == "ir" else "depth") for k, i, _, _, _ in streams]
    st = {k: {"n": 0, "drop": 0, "last_fn": None, "last_t": None, "maxgap": 0.0, "lags": []} for k in keys}
    stalls = pair_bad = pairs = 0
    c0, t0 = cpu_s(), time.time()
    first = True
    while time.time() - t0 < seconds:
        try:
            fs = pipe.wait_for_frames(1000)
        except RuntimeError:
            stalls += 1
            continue
        now = time.time()
        if first:  # the first frames after start come in a burst; measure the steady state
            first = False
            t0, c0 = now, cpu_s()
            continue
        fns = {}
        for f in fs:
            p = f.get_profile()
            k = "depth" if p.stream_type() == rs.stream.depth else "ir%d" % p.stream_index()
            if k not in st:
                continue
            s = st[k]
            fn = f.get_frame_number()
            if s["last_fn"] is not None and fn == s["last_fn"]:
                continue  # syncer repeats the previous frame of a slower stream
            fns[k] = fn
            if s["last_fn"] is not None and fn > s["last_fn"] + 1:
                s["drop"] += fn - s["last_fn"] - 1
            s["last_fn"] = fn
            if s["last_t"] is not None:
                s["maxgap"] = max(s["maxgap"], now - s["last_t"])
            s["last_t"] = now
            s["n"] += 1
            s["lags"].append(now * 1e3 - f.get_timestamp())
        if "ir1" in fns and "ir2" in fns:
            pairs += 1
            pair_bad += fns["ir1"] != fns["ir2"]
        if alternate and fns:
            f = fs.get_infrared_frame(1) if "ir1" in fns else fs.get_depth_frame()
            if not f.supports_frame_metadata(LIT):
                alt["nometa"] += 1
            elif f.get_frame_metadata(LIT):
                if "depth" in fns:
                    alt["lit_depth"] += 1
                    if alt["t_lit"] is not None:
                        alt["gap_lit"] = max(alt["gap_lit"], now - alt["t_lit"])
                    alt["t_lit"] = now
            elif "ir1" in fns and "ir2" in fns and fns["ir1"] == fns["ir2"]:
                alt["clean"] += 1
                if alt["t_clean"] is not None:
                    alt["gap_clean"] = max(alt["gap_clean"], now - alt["t_clean"])
                alt["t_clean"] = now
    dt = time.time() - t0
    cpu = (cpu_s() - c0) / dt * 100
    pipe.stop()
    if alternate:
        depth.set_option(rs.option.emitter_on_off, 0)
    print("%-34s %ds  stalls %d  pairs %d bad %d  cpu %.0f%%" % (spec, dt, stalls, pairs, pair_bad, cpu), flush=True)
    for k in keys:
        s = st[k]
        lags = sorted(s["lags"]) or [float("nan")]
        print("    %-5s fps %5.1f  drop %4d  maxgap %4.0f ms  lag med %5.1f max %6.1f ms" % (
            k, s["n"] / dt, s["drop"], s["maxgap"] * 1e3, lags[len(lags) // 2], lags[-1]), flush=True)
    if alternate:
        print("    alternate: clean IR pairs %.1f Hz (max gap %.0f ms), lit depth %.1f Hz (max gap %.0f ms), "
              "no metadata %d" % (alt["clean"] / dt, alt["gap_clean"] * 1e3, alt["lit_depth"] / dt,
                                  alt["gap_lit"] * 1e3, alt["nometa"]), flush=True)
    return stalls == 0 and pair_bad == 0 and all(st[k]["drop"] == 0 for k in keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", help="one configuration, e.g. ir:640x480@15,depth:480x270@15")
    ap.add_argument("--matrix", action="store_true", help="run every configuration in MATRIX")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--exposure", type=float, default=3000)
    ap.add_argument("--gain", type=float, default=160)
    ap.add_argument("--emitter", type=int, default=0, help="projector on (1) / off (0)")
    ap.add_argument("--alternate", action="store_true", help="projector on every other frame (emitter_on_off)")
    ap.add_argument("--laser", type=float, default=240, help="laser power with --alternate (depth service: 240)")
    ap.add_argument("--no-reset", action="store_true")
    a = ap.parse_args()
    ctx = rs.context()
    if not len(ctx.devices):
        sys.exit("no RealSense found")
    dev = ctx.devices[0]
    print("%s fw %s on USB %s" % (dev.get_info(rs.camera_info.name), dev.get_info(rs.camera_info.firmware_version),
                                  dev.get_info(rs.camera_info.usb_type_descriptor)), flush=True)
    if not a.no_reset:
        ctx = reset(ctx)
    specs = MATRIX if a.matrix else [a.streams or MATRIX[0]]
    ok = True
    for spec in specs:
        try:
            ok &= run(ctx, spec, a.seconds, a.exposure, a.gain, a.emitter, a.alternate, a.laser)
        except RuntimeError as e:
            ok = False
            print("%-34s FAILED: %s" % (spec, e), flush=True)
            ctx = reset(ctx)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
