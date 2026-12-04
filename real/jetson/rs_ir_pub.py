#!/usr/bin/env python3
"""Publish the RealSense D430's IR pair for OpenVINS (runs in drone-ros:vio via vio_bench.sh).

  /camera/infra1/image_rect_raw   mono8, left IR  (OpenVINS cam0)
  /camera/infra2/image_rect_raw   mono8, right IR (OpenVINS cam1)
  /camera/depth/image_rect_raw    16UC1, mm, in the left IR camera's frame (off with --no-depth)

USB 2 (the drone, 2026-11-19): the camera shares the Jetson's one 480 Mbit/s hub with the Wi-Fi
radio and the FC. 640x480 @ 15 fps IR pair + depth (18.4 MB/s) had no dropped frame in 5 min next
to 19 MB/s of two-way Wi-Fi and all four cores busy; 30 fps of all three (36.9 MB/s) next to Wi-Fi
starved the camera for 17 s. Hence 15 fps native (rs_usb_check.py measures a configuration).
If frames stop for --stall seconds (bus overload, glitch, re-plug) the pipeline is reopened, then
the camera hardware-reset, until frames flow again; every 5 s the log line reports dropped frames
(gaps in the camera's frame counter), split stereo pairs (skipped), stalls and reopens.

The D4xx IR streams come out of the camera already rectified (zero distortion, same focal
length, right camera offset only along x), so the Kalibr camera file is fully determined by the
factory calibration; --write-calib dumps it in OpenVINS's kalibr_imucam_chain.yaml format, with
T_cam_imu taken from --imu-rot (camera-from-IMU rotation, see vio_bench.sh).

Projector off: its dot pattern moves with the camera, so KLT would track dots instead of the
scene. Firmware 5.17 refuses exposure/gain writes while emitter_on_off is on, so that goes off first.

--alternate (USB 3, 2026-12-03): the camera runs 30 fps with the projector on every other frame
(emitter_on_off). Clean frames -> the IR pair at 15 Hz (what OpenVINS had before), dotted frames ->
depth at 15 Hz. Why: passive depth fills only where the scene has texture (60 % of the pixels on the
desk view, holes on blank walls, single-frame 20-34 cm speckles that made PX4 brake backwards in
log67); with the dots 76-81 % (probe 2026-12-03, 1.5-6 ms exposure; 0 dropped frames at 30 fps).
  - Which frames carry dots: the per-frame emitter metadata, checked against the depth fill of each
    label every frame (dotted frames fill more). With emitter_on_off switched on BEFORE the stream
    started the labels came out inverted (probe 1); it is switched on after the first frames, and if
    the label said "dotted" for the frames that fill less (by > 4 points over ~30 frames each) the
    labels are flipped and that is logged. When the dots do not show (sunlight, saturated) both fill
    alike and the choice does not matter for depth or for KLT. If the metadata label does not
    alternate for 30 frames (1 s; 2026-12-03 a start labelled every frame "dotted", no IR reached
    OpenVINS) the frame counter's parity is used instead and the fill check finds the phase.
  - Alternation goes on 1 s after the first frames: switched on at the first frame, the camera's AE
    stayed at gain 16 whatever its setpoint (2026-12-03).
  - Exposure (--alt-ae camera, the default): the camera's own auto exposure, capped at --ae-exp-knee
    (6000 us) and --ae-gain-max (248) with auto_exposure_limit / auto_gain_limit, no writes while
    streaming. It meters on the DOTTED frames (dim desk 2026-12-03: dotted grey 58-122 vs clean
    20-32), so with the factory target the clean frames came out at grey 17 (black level). Hence
    --alt-ae-setpoint 2000 (advanced-mode meanIntensitySetPoint, factory 1536; the camera keeps it
    until a reset, so it is written on every start, before the limits). Dim desk, 6 ms cap:
      setpoint 1000: gain 65, clean grey 20, dotted fill 55 %; 1500: gain 127, grey 24, 52 %;
      2000: gain 217, grey 30, 44-47 %; 2500+: gain 246, grey 32, 42 %. Passive: fill 27-30 %.
    More gain costs some depth fill (noise) but VIO comes first.
    Why not this script's controller: a write with emitter_on_off on fails (set_xu I/O error);
    off -> write -> on works, but "off" means dots on EVERY frame meanwhile; measured 2026-12-03 a
    write costs ~13 frames (~430 ms), and frames around a write can carry the wrong label, so
    dotted frames reached the controller (grey readings 29-102 swinging in a still scene) and it
    hunted: clean IR 10-12.5 Hz, OpenVINS reset twice. --alt-ae own keeps it, limited to one write
    per --alt-ae-gap (4 s), dropping the frames from a write until 0.15 s after it.
  - --alt-exp-max (6000 us) caps the own controller too: at 12 ms x gain 248 the dots washed out
    (fill 36 %).
  - The depth stream is required (it is what the mode is for); the IR stamps and the time shift are
    unchanged (clean frames, mid-exposure).

Exposure (--exposure 0, the default since 2026-11-21): this script's own controller, not the
camera's auto exposure. Why: outdoors (afternoon, rec_20261121_101232) wanted 3000 us x gain 80,
the lamp-lit hall 8-12 ms x 248 (exposure sweep 2026-11-21) - no one fixed setting covers both.
  - Brightness B = exposure x gain (the hall sweep: signal above the black level of ~17 grey is
    linear in it). B is split as: exposure up to --ae-exp-knee (6000 us, 1.8 px of blur at
    90 deg/s in OpenVINS's 320x240) at --ae-gain-base (80); then gain up to --ae-gain-max (248);
    then exposure up to --ae-exp-max (12000 us, the longest that kept the hall's detail after
    CLAHE without 30 ms of blur). In each band one value moves, so one write per step.
  - Aim: mean grey --ae-target (80) on the left image. The scene's response is measured from the
    exposure/gain the camera reports for that very frame (metadata), so the 1-2 frames a write
    takes to show do not make it overshoot. Steps <= 1.25x (KLT on CLAHE images shrugs that off),
    2x when far off (> 3x, or > 10 % clipped: a doorway). More than --ae-sat-max clipped only
    ever darkens.
  - Each exposure or gain write blocks ~65-75 ms on USB 2 (2026-11-21), so a writer thread does
    them; the next step waits until the frames show the last one (or 0.6 s).
--exposure N (us) with --gain G: fixed, as before.

Timestamps: librealsense's global time domain (camera hardware clock mapped onto the host's
wall clock), i.e. the same clock fc_mavlink_imu.py stamps the FC IMU with. That stamp is the END
of the exposure (frame_timestamp - sensor_timestamp = exposure/2 in the metadata, 2026-11-21), so
each frame is stamped exposure/2 earlier, at the middle, from the exposure the camera reports for
that frame. The camera-IMU time shift is then one number for every exposure: 14.8 ms (the
Kalibr fits of 14.8 ms - E/2 on end-of-exposure stamps, docs/calibration.md). Recordings made
before this (no /camera/infra1/exposure topic) still need 14.8 ms - E/2.
/camera/infra1/exposure (geometry_msgs/Vector3Stamped, same stamp as the image): x exposure us,
y gain, z mean grey of the left image.

The boot depth supervisor (~/ps4cam-drone-depth/realsense_start.py) owns the camera; stop it
first: kill $(cat ~/.cache/ps4cam/startup.lock)
"""
import argparse
import array
import math
import sys
import threading
import time

import numpy as np
import pyrealsense2 as rs

BLACK = 17.0  # grey level with no light (hall sweep 2026-11-21, docs/journal)
MD = rs.frame_metadata_value


class AutoExposure:
    """Exposure/gain controller, see the module docstring. update() runs per frame in the publish
    loop and only decides; the writer thread talks to the camera."""

    def __init__(self, a, sensor_fn, lock):
        self.a = a
        self.sensor_fn = sensor_fn  # -> the current depth sensor (changes when the camera is reopened)
        self.lock = lock            # shared with Camera._configure
        self.b_min = a.ae_exp_min * a.ae_gain_base
        self.b_max = a.ae_exp_max * a.ae_gain_max
        self.cmd = self.split(a.ae_exp_knee * a.ae_gain_base)  # start mid-range
        self.t_cmd = 0.0
        self.writes = 0
        self.write_ms = 0.0
        self.t_busy = 0.0  # --alternate: frames from a write's start until 0.15 s after it are dropped
        self.t_done = 0.0
        self.ev = threading.Event()
        threading.Thread(target=self._writer, daemon=True).start()

    def split(self, b):
        """Brightness exposure x gain -> (exposure us, gain), one value moving per band."""
        a = self.a
        b = min(max(b, self.b_min), self.b_max)
        if b <= a.ae_exp_knee * a.ae_gain_base:
            return int(round(b / a.ae_gain_base)), int(a.ae_gain_base)
        if b <= a.ae_exp_knee * a.ae_gain_max:
            return int(a.ae_exp_knee), int(round(b / a.ae_exp_knee))
        return int(round(b / a.ae_gain_max)), int(a.ae_gain_max)

    def update(self, mean, sat, exp_act, gain_act):
        """One frame's mean grey, clipped fraction and the exposure/gain it was taken with."""
        a = self.a
        e_c, g_c = self.cmd
        shown = abs(exp_act - e_c) <= max(2, 0.01 * e_c) and abs(gain_act - g_c) <= 1
        if not shown and time.time() - self.t_cmd < 0.6:
            return  # the last write is not in the frames yet
        # --alternate: each write is a ~134 ms burst of dotted frames -> few, larger writes
        alt = getattr(a, "alternate", False)
        if alt and time.time() - self.t_cmd < a.alt_ae_gap:
            return
        sig = mean - BLACK
        ratio = 4.0 if sig < 1 else (a.ae_target - BLACK) / sig
        # alternate: a lamp in view made the clip rule fight the grey target, a write every ~1.7 s
        if sat > (0.1 if alt else a.ae_sat_max):
            ratio = min(ratio, 0.7)
        if (0.75 < ratio < 1.33) if alt else (0.9 < ratio < 1.1):
            return
        step = 2.0 if (alt or ratio > 3 or ratio < 1 / 3.0 or sat > 0.1) else 1.25
        ratio = min(max(ratio, 1 / step), step)
        new = self.split(exp_act * gain_act * ratio)
        if abs(new[0] - e_c) <= max(2, 0.01 * e_c) and new[1] == g_c:
            return  # at a limit
        self.cmd = new
        self.t_cmd = time.time()
        self.ev.set()

    def _writer(self):
        done = (None, None)
        while True:
            self.ev.wait()
            self.ev.clear()
            e, g = self.cmd
            try:
                with self.lock:
                    s = self.sensor_fn()
                    if s is None:
                        continue
                    t0 = self.t_busy = time.time()
                    alt = getattr(self.a, "alternate", False)
                    if alt:  # firmware 5.17 refuses exposure/gain writes while emitter_on_off is on
                        s.set_option(rs.option.emitter_on_off, 0)
                    try:
                        if e != done[0]:
                            s.set_option(rs.option.exposure, float(e))
                        if g != done[1]:
                            s.set_option(rs.option.gain, float(g))
                    finally:
                        if alt:
                            s.set_option(rs.option.emitter_on_off, 1)
                    self.write_ms = (time.time() - t0) * 1e3
                    self.t_done = time.time()
                done = (e, g)
                self.writes += 1
            except RuntimeError as ex:  # camera gone mid-write: the reopen applies self.cmd
                done = (None, None)
                print("exposure write failed: %s" % ex, flush=True)


def kalibr_yaml(intr, baseline_m, topic_l, topic_r, R_ci, timeshift=0.0):
    """OpenVINS kalibr_imucam_chain.yaml text. R_ci: 3x3 camera(left)-from-IMU rotation, rows."""
    def cam(name, tx, topic, overlap):
        rows = []
        for i in range(3):
            # T_cam_imu = [R_ci | t]; cameras sit at the IMU origin except for the stereo baseline
            t = tx if i == 0 else 0.0
            rows.append("    - [%s, %.5f]" % (", ".join("%.6f" % v for v in R_ci[i]), t))
        rows.append("    - [0.0, 0.0, 0.0, 1.0]")
        return "\n".join([
            "%s:" % name,
            "  T_cam_imu:",
            "\n".join(rows),
            "  cam_overlaps: [%d]" % overlap,
            "  camera_model: pinhole",
            "  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]",
            "  distortion_model: radtan",
            "  intrinsics: [%.4f, %.4f, %.4f, %.4f]" % (intr.fx, intr.fy, intr.ppx, intr.ppy),
            "  resolution: [%d, %d]" % (intr.width, intr.height),
            "  rostopic: %s" % topic,
            "  timeshift_cam_imu: %.4f" % timeshift,
        ])
    head = ("%%YAML:1.0\n"
            "# Written by real/jetson/rs_ir_pub.py --write-calib from the D430's factory calibration.\n"
            "# IR streams are rectified: no distortion, right camera %.1f mm along +x of the left.\n"
            "# T_cam_imu rotation from --imu-rot, timeshift_cam_imu from --timeshift (t_imu = t_cam + shift);\n"
            "# translation of the FC IMU vs the camera not measured (0).\n" % (baseline_m * 1000))
    # right camera: p_r = p_l - [b,0,0]  ->  t_r = t_l - b
    return head + cam("cam0", 0.0, topic_l, 1) + "\n" + cam("cam1", -baseline_m, topic_r, 0) + "\n"


ROTATIONS = {
    # camera optical frame (x right, y down, z forward) from FC body FRD, by where the FC's
    # forward arrow points as seen from behind the camera. FC level, camera level.
    "fwd": [[0, 1, 0], [0, 0, 1], [1, 0, 0]],      # FC x = camera forward
    "back": [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],   # FC x = camera backward
    "right": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],   # FC x = camera's right
    "left": [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],    # FC x = camera's left
    # Kakute drone (payload design, user-confirmed 2026-12-02): camera faces the nose, pitched 12 deg
    # down about its own x axis. Rows: x_c = body y; y_c = -sin12 x + cos12 z; z_c = cos12 x + sin12 z.
    # (cam_tilt_check.py's floor fit gave 11.7 deg once, but 9-20 deg over the shiny hall floor.)
    "fwd_down12": [[0, 1, 0], [-0.20791, 0, 0.97815], [0.97815, 0, 0.20791]],
}
# Measured, already camera-from-FLU (the /fmu_imu axes): cam_imu_check.py --solve-rotation on two
# hand-held recordings of the Omnibus F4 Pro bench FC (2026-11-18, rec_20261118_070331 / _070935,
# runs 0.4 deg apart, mean taken). 4.3 deg from the nominal "right": the FC and the camera are not
# exactly level/square on the bench.
ROTATIONS_FLU = {
    "bench": [[0.9978, -0.0470, -0.0458], [-0.0476, -0.0368, -0.9982], [0.0452, 0.9982, -0.0390]],
}


# The IMU messages OpenVINS gets are FLU (fc_mavlink_imu.py --ros flips y and z); FRD->FLU is
# diag(1,-1,-1), so R_cam_FLU = R_cam_FRD * diag(1,-1,-1): negate columns 2 and 3.
def frd_to_flu(R):
    return [[r[0], -r[1], -r[2]] for r in R]


class Camera:
    """The D430's IR pair (+ depth) through one pipeline, reopened/reset when it stops delivering."""

    def __init__(self, a):
        self.a = a
        self.serial = None
        self.pipe = None
        self.ctx = None
        self.lock = threading.Lock()  # camera option writes: _configure vs the exposure writer
        self.ae = None  # AutoExposure with --exposure 0

    def depth_sensor(self):
        try:
            return self.pipe.get_active_profile().get_device().first_depth_sensor() if self.pipe else None
        except RuntimeError:
            return None

    def _find(self, wait_s):
        """A context that sees our camera (by serial once known), waiting up to wait_s for it."""
        end = time.time() + wait_s
        while True:
            ctx = rs.context()
            for d in ctx.devices:
                if self.serial is None or d.get_info(rs.camera_info.serial_number) == self.serial:
                    return ctx, d
            if time.time() >= end:
                return None, None
            time.sleep(0.5)

    def _reset(self, dev):
        dev.hardware_reset()
        time.sleep(3)  # it drops off the bus; _find waits for it to come back

    def _configure(self, dev):
        with self.lock:
            self._configure_locked(dev)

    def _configure_locked(self, dev):
        a = self.a
        depth = dev.first_depth_sensor()
        # alternate: projector enabled, emitter_on_off only once streaming (set_alternate)
        for opt, val in ((rs.option.emitter_on_off, 0), (rs.option.emitter_enabled, 1 if a.alternate else 0)):
            if depth.supports(opt):
                try:
                    depth.set_option(opt, val)
                except RuntimeError as e:
                    print("could not set %s: %s" % (opt, e), flush=True)
        if self.camera_ae():
            # --alternate: the camera's AE, capped (module docstring)
            # its AE meters on the dotted frames (brighter): raise its target so the clean ones get
            # gain. The value stays in the camera until a reset, so it is written every time,
            # and BEFORE the limits: written after them, the AE stayed at gain 16 (2026-12-03).
            try:
                adv = rs.rs400_advanced_mode(dev)
                if adv.is_enabled():
                    c = adv.get_ae_control()
                    c.meanIntensitySetPoint = int(a.alt_ae_setpoint)
                    adv.set_ae_control(c)
                else:
                    print("WARNING: advanced mode off: AE setpoint left at the camera's", flush=True)
            except (RuntimeError, AttributeError) as e:
                print("could not set the AE setpoint: %s" % e, flush=True)
            depth.set_option(rs.option.enable_auto_exposure, 1)
            for opt, val in (("auto_exposure_limit_toggle", 1), ("auto_exposure_limit", a.ae_exp_knee),
                             ("auto_gain_limit_toggle", 1), ("auto_gain_limit", a.ae_gain_max)):
                o = getattr(rs.option, opt, None)
                if o is not None and depth.supports(o):
                    depth.set_option(o, float(val))
                else:
                    print("WARNING: camera has no %s: its AE is not capped" % opt, flush=True)
        else:
            # never the camera's own auto exposure: --exposure 0 is AutoExposure's current command
            exp, gain = (a.exposure, a.gain) if a.exposure > 0 else self.ae.cmd
            depth.set_option(rs.option.enable_auto_exposure, 0)
            depth.set_option(rs.option.exposure, float(exp))
            depth.set_option(rs.option.gain, float(gain))
        if depth.supports(rs.option.global_time_enabled):
            depth.set_option(rs.option.global_time_enabled, 1)
        if a.alternate:
            depth.set_option(rs.option.laser_power, float(a.laser_power))
            if self.pipe is not None:  # streaming (a settings fix): alternation back on now
                depth.set_option(rs.option.emitter_on_off, 1)

    def camera_ae(self):
        return self.a.alternate and self.a.exposure <= 0 and self.a.alt_ae == "camera"

    def set_alternate(self):
        """emitter_on_off on, after the first frames (before streaming the labels came out inverted)."""
        with self.lock:
            self.depth_sensor().set_option(rs.option.emitter_on_off, 1)

    def open(self, reset):
        """Find, optionally hardware-reset, configure and start; True once the first frames arrived."""
        try:
            return self._open(reset)
        except RuntimeError as e:  # the camera went away mid-open (librealsense raises RuntimeError)
            print("open failed: %s" % e, flush=True)
            self.close()
            return False

    def _open(self, reset):
        self.close()
        ctx, dev = self._find(30)
        if dev is None:
            print("RealSense %s not on the bus" % (self.serial or ""), flush=True)
            return False
        self.serial = dev.get_info(rs.camera_info.serial_number)
        if reset:
            print("hardware reset", flush=True)
            self._reset(dev)
            ctx, dev = self._find(30)
            if dev is None:
                print("RealSense did not come back after the hardware reset", flush=True)
                return False
        usb = dev.get_info(rs.camera_info.usb_type_descriptor)
        self._configure(dev)
        a = self.a
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.infrared, 1, a.width, a.height, rs.format.y8, a.fps)
        cfg.enable_stream(rs.stream.infrared, 2, a.width, a.height, rs.format.y8, a.fps)
        if a.depth:
            cfg.enable_stream(rs.stream.depth, a.width, a.height, rs.format.z16, a.fps)
        self.ctx = ctx  # the context that sees the device after a reset
        self.pipe = rs.pipeline(ctx)
        prof = self.pipe.start(cfg)
        try:
            self.pipe.wait_for_frames(3000)
            if a.alternate:
                # 1 s of frames first: switched on at the first frame, the camera's AE stayed at gain 16
                # whatever its setpoint (2026-12-03)
                t_on = time.time() + 1.0
                while time.time() < t_on:
                    self.pipe.wait_for_frames(3000)
                self.set_alternate()
        except RuntimeError:
            print("started, but no frames within 3 s", flush=True)
            self.close()
            return False
        s1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        s2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self.intr = s1.get_intrinsics()
        self.baseline = abs(s2.get_extrinsics_to(s1).translation[0])
        print("RealSense %s fw %s on USB %s: IR pair%s %dx%d @ %d, fx %.1f, baseline %.1f mm, exposure %s us gain %s" % (
            dev.get_info(rs.camera_info.name), dev.get_info(rs.camera_info.firmware_version), usb,
            (" + depth, projector on alternate frames" if a.alternate else " + depth") if a.depth else "", self.intr.width, self.intr.height, a.fps, self.intr.fx,
            self.baseline * 1000, a.exposure or ("camera AE <= %d" % a.ae_exp_knee if self.camera_ae() else "auto"),
            a.gain if a.exposure > 0 else "auto"), flush=True)
        if a.fps > 15 and usb.startswith("2"):
            print("WARNING: %d fps on USB 2 leaves no room for Wi-Fi on the shared hub (rs_usb_check.py)" % a.fps,
                  flush=True)
        return True

    def ensure_settings(self):
        """Re-apply projector/exposure if the camera lost them; True if they had to be fixed.

        librealsense's pipeline reconnects by itself after the camera drops off the bus (reset,
        loose connector) and the frames just resume, but the camera comes back with its defaults:
        projector on, auto exposure (seen 2026-11-19), i.e. VIO would track the dot pattern."""
        try:
            dev = self.pipe.get_active_profile().get_device()
            depth = dev.first_depth_sensor()
            self.lock.acquire()  # not mid-write: --alternate's writer turns emitter_on_off off briefly
            try:
                bad = self._settings_bad(depth)
            finally:
                self.lock.release()
            if bad:
                self._configure(dev)
            return bad
        except RuntimeError as e:
            print("settings check failed: %s" % e, flush=True)
            return False

    def _settings_bad(self, depth):
        a = self.a
        if a.alternate:
            bad = (depth.get_option(rs.option.emitter_enabled) != 1
                   or depth.get_option(rs.option.emitter_on_off) != 1
                   or depth.get_option(rs.option.enable_auto_exposure) != (1 if self.camera_ae() else 0))
        else:
            bad = (depth.get_option(rs.option.emitter_enabled) != 0
                   or depth.get_option(rs.option.enable_auto_exposure) != 0)
        if a.exposure > 0:  # with AutoExposure the writer owns exposure/gain
            bad |= (abs(depth.get_option(rs.option.exposure) - a.exposure) > 1
                    or abs(depth.get_option(rs.option.gain) - a.gain) > 1)
        return bad

    def recover(self, stop):
        """Reopen until frames flow again: first a plain restart, then hardware resets, backing off."""
        attempt = 0
        while not stop():
            if self.open(reset=attempt > 0):
                return True
            attempt += 1
            time.sleep(min(attempt, 5))
        return False

    def close(self):
        if self.pipe is not None:
            try:
                self.pipe.stop()
            except RuntimeError:
                pass
            self.pipe = None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15,
                    help="camera rate; 15 (default) is what USB 2 carries with room for Wi-Fi (docs/jetson.md)")
    ap.add_argument("--no-depth", dest="depth", action="store_false",
                    help="IR pair only (default also publishes depth from the same frames)")
    ap.add_argument("--alternate", action="store_true",
                    help="USB 3: 30 fps, projector on every other frame; IR pair from the clean frames, depth "
                         "from the dotted ones, 15 Hz each (module docstring)")
    ap.add_argument("--laser-power", type=float, default=150, help="mW, with --alternate (D430 0-360, default 150)")
    ap.add_argument("--alt-ae", choices=["camera", "own"], default="camera",
                    help="exposure with --alternate --exposure 0: the camera's capped AE (default) or this "
                         "script's controller, rate-limited (module docstring)")
    ap.add_argument("--alt-ae-setpoint", type=float, default=2000,
                    help="camera AE target (advanced mode meanIntensitySetPoint, factory 1536) with --alternate")
    ap.add_argument("--alt-exp-max", type=float, default=6000,
                    help="us, --ae-exp-max with --alternate: longer exposures wash out the dots")
    ap.add_argument("--alt-ae-gap", type=float, default=4.0,
                    help="s between exposure writes with --alternate --alt-ae own (each write = ~134 ms of "
                         "dotted frames)")
    ap.add_argument("--exposure", type=float, default=0,
                    help="us, fixed; 0 (default) = this script's controller (module docstring)")
    ap.add_argument("--gain", type=float, default=160, help="with a fixed --exposure")
    ap.add_argument("--ae-target", type=float, default=80, help="mean grey the controller aims for")
    ap.add_argument("--ae-exp-min", type=float, default=50, help="us")
    ap.add_argument("--ae-exp-knee", type=float, default=6000, help="us; above it gain rises first")
    ap.add_argument("--ae-exp-max", type=float, default=12000, help="us; blur cap")
    ap.add_argument("--ae-gain-base", type=float, default=80)
    ap.add_argument("--ae-gain-max", type=float, default=248)
    ap.add_argument("--ae-sat-max", type=float, default=0.02, help="clipped fraction (>= 250) allowed")
    ap.add_argument("--stall", type=float, default=1.0,
                    help="s without a frameset before the camera is reopened (then reset)")
    ap.add_argument("--no-reset", action="store_true", help="skip the hardware reset at start")
    ap.add_argument("--write-calib", help="write OpenVINS kalibr_imucam_chain.yaml here and exit")
    ap.add_argument("--imu-rot", default="fwd", choices=sorted(ROTATIONS) + sorted(ROTATIONS_FLU),
                    help="where the FC's forward arrow points, seen from behind the camera, or 'bench' = "
                         "the measured rotation of the bench (ROTATIONS_FLU)")
    ap.add_argument("--timeshift", type=float, default=0.0,
                    help="s, written as timeshift_cam_imu (t_imu = t_cam + shift) with --write-calib")
    a = ap.parse_args()
    if a.alternate:
        if not a.depth:
            sys.exit("--alternate is for depth: drop --no-depth")
        if a.fps == 15:
            a.fps = 30  # 15 clean + 15 dotted
        a.ae_exp_max = min(a.ae_exp_max, a.alt_exp_max)

    if not len(rs.context().devices):
        sys.exit("no RealSense found (is the depth supervisor holding it? kill $(cat ~/.cache/ps4cam/startup.lock))")
    cam = Camera(a)
    if a.exposure <= 0 and not cam.camera_ae():
        cam.ae = AutoExposure(a, cam.depth_sensor, cam.lock)
    # Reset on start: after the depth supervisor (or a killed run) the D430 can open fine and then
    # never deliver a frame ("Frame didn't arrive"); a hardware reset clears it (2026-11-16).
    if not cam.open(reset=not a.no_reset) and not cam.recover(lambda: False):
        sys.exit("RealSense would not start")
    intr = cam.intr

    if a.write_calib:
        R = ROTATIONS_FLU[a.imu_rot] if a.imu_rot in ROTATIONS_FLU else frd_to_flu(ROTATIONS[a.imu_rot])
        with open(a.write_calib, "w") as f:
            f.write(kalibr_yaml(intr, cam.baseline, "/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw",
                                R, a.timeshift))
        print("wrote", a.write_calib, flush=True)
        cam.close()
        return 0

    import rclpy
    from geometry_msgs.msg import Vector3Stamped
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("rs_ir_pub")
    pubs = [node.create_publisher(Image, "/camera/infra%d/image_rect_raw" % i, 5) for i in (1, 2)]
    pub_d = node.create_publisher(Image, "/camera/depth/image_rect_raw", 5) if a.depth else None
    pub_e = node.create_publisher(Vector3Stamped, "/camera/infra1/exposure", 5)

    def msg(fr, t, frame_id, encoding, bpp):
        m = Image()
        sec = int(t)
        m.header.stamp.sec = sec
        m.header.stamp.nanosec = int((t - sec) * 1e9)
        m.header.frame_id = frame_id
        m.height, m.width = intr.height, intr.width
        m.encoding = encoding
        m.step = intr.width * bpp
        # array('B') goes straight to the C buffer; bytes makes Humble's setter check
        # every element in Python (2 Hz, 460 ms lag at 640x480).
        buf = array.array("B")
        buf.frombytes(memoryview(fr.get_data()).cast("B"))  # depth exposes uint16
        m.data = buf
        return m

    # health, reported every 5 s: drops = gaps in the camera's own frame counter (made by the
    # camera, lost on USB/in the driver), split = left/right from different exposures (skipped)
    n_pub = n_depth = drops = split = stalls = reopens = restarts = fixes = 0
    t_check = time.time()
    t_skip = 0.0  # frames before this were exposed with the lost settings: not published
    last_fn = None
    t_print = time.time()
    t_frame = time.time()
    domain = None
    stall_ms = int(a.stall * 1000)
    no_md = [False]
    exp_sum = gain_sum = mean_sum = 0.0
    # --alternate: depth fill (EMA, %) per raw metadata label, and whether the labels are flipped
    alt = {"fill": {0: None, 1: None}, "inv": False, "flips": 0, "nd": 0, "nc": 0,
           "same": 0, "last_m": None, "parity": False, "ns": 0}

    def dotted(fr, fd):
        """True if this frameset was taken with the projector on (see --alternate)."""
        m = None
        for k in ("frame_emitter_mode", "frame_laser_power"):
            v = getattr(MD, k, None)
            if v is not None and fr.supports_frame_metadata(v):
                m = 1 if fr.get_frame_metadata(v) > 0 else 0
                break
        # The projector toggles every frame, so the metadata must alternate. If it does not
        # (no frame_emitter_mode, and frame_laser_power is the set power on every frame; seen
        # 2026-12-03: every frame "dotted", no IR to OpenVINS), use the frame counter's parity;
        # the fill check below then finds the phase.
        alt["same"] = alt["same"] + 1 if m is not None and m == alt["last_m"] else 0
        alt["last_m"] = m
        if m is None or alt["same"] >= 30:  # 1 s: longer than an exposure write burst (~4 frames)
            if not alt["parity"]:
                alt["parity"] = True
                print("alternate: emitter metadata %s - labelling by frame-number parity" % (
                    "missing" if m is None else "does not alternate"), flush=True)
            m = fr.get_frame_number() % 2
        if fd:
            fill = float((np.asanyarray(fd.get_data())[::8, ::8] > 0).mean()) * 100
            e = alt["fill"][m]
            alt["fill"][m] = fill if e is None else 0.9 * e + 0.1 * fill
            f0, f1_ = alt["fill"][0], alt["fill"][1]
            if f0 is not None and f1_ is not None:
                inv = f0 > f1_ + 4 if not alt["inv"] else not (f1_ > f0 + 4)
                if inv != alt["inv"]:
                    alt["inv"], alt["flips"] = inv, alt["flips"] + 1
                    print("alternate: frames labelled %s fill more (%.0f vs %.0f %%): labels %s" % (
                        "clean" if inv else "dotted", max(f0, f1_), min(f0, f1_), "flipped" if inv else "as reported"),
                        flush=True)
        return bool(m) != alt["inv"]

    def exposure_of(fr):
        """(exposure us, gain) this frame was taken with: the camera's metadata, else what was set."""
        if fr.supports_frame_metadata(MD.actual_exposure) and fr.supports_frame_metadata(MD.gain_level):
            return float(fr.get_frame_metadata(MD.actual_exposure)), float(fr.get_frame_metadata(MD.gain_level))
        if not no_md[0]:
            no_md[0] = True
            print("WARNING: no exposure metadata - stamping from the set exposure", flush=True)
        if a.exposure > 0:
            return float(a.exposure), float(a.gain)
        return tuple(float(v) for v in cam.ae.cmd) if cam.ae is not None else (float(a.ae_exp_knee), float(a.ae_gain_base))
    try:
        while rclpy.ok():
            try:
                fs = cam.pipe.wait_for_frames(stall_ms)
            except RuntimeError:
                stalls += 1
                print("no frames for %.1f s - reopening the camera" % (time.time() - t_frame), flush=True)
                if not cam.recover(lambda: not rclpy.ok()):
                    break
                reopens += 1
                last_fn = None
                t_frame = time.time()
                continue
            now = time.time()
            if now - t_frame > a.stall:  # a gap librealsense bridged itself (its own reconnect)
                stalls += 1
            t_frame = now
            f1, f2 = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
            if not f1 or not f2:
                split += 1
                continue
            fn1, fn2 = f1.get_frame_number(), f2.get_frame_number()
            if fn1 != fn2:
                split += 1
                continue
            if last_fn is not None:
                if fn1 == last_fn:
                    continue
                if fn1 > last_fn + 1:
                    drops += fn1 - last_fn - 1
                elif fn1 < last_fn:  # counter restarted: the camera was reset/re-plugged underneath us
                    restarts += 1
                    print("camera restarted underneath (frame %d after %d) - re-applying settings" % (fn1, last_fn),
                          flush=True)
                    t_check = 0
            last_fn = fn1
            if now - t_check >= 2:
                t_check = now
                if cam.ensure_settings():
                    fixes += 1
                    t_skip = now + 0.3
                    print("camera settings were lost (projector/exposure) - re-applied", flush=True)
            if now < t_skip:
                continue
            if domain is None:
                domain = f1.get_frame_timestamp_domain()
                print("timestamp domain:", domain, flush=True)
            exp_us, gain = exposure_of(f1)
            half = exp_us * 0.5e-6
            gt = domain == rs.timestamp_domain.global_time
            # global time stamps the end of the exposure: stamp its middle (module docstring)
            t = f1.get_timestamp() * 1e-3 - half if gt else time.time()
            if a.alternate:
                fd = fs.get_depth_frame()
                if dotted(f1, fd):
                    if fd and rclpy.ok():
                        pub_d.publish(msg(fd, fd.get_timestamp() * 1e-3 - half if gt else t,
                                          "camera_infra1_optical_frame", "16UC1", 2))
                        n_depth += 1
                    alt["nd"] += 1
                    continue
                if cam.ae is not None and (cam.ae.t_busy > cam.ae.t_done or now - cam.ae.t_done < 0.15):
                    alt["ns"] += 1  # around an exposure write the labels can be wrong: no dots to KLT
                    continue
                alt["nc"] += 1
            g = np.asanyarray(f1.get_data())[::4, ::4]
            mean, sat = float(g.mean()), float((g >= 250).mean())
            if cam.ae is not None:
                cam.ae.update(mean, sat, exp_us, gain)
            if not rclpy.ok():
                break
            pubs[0].publish(msg(f1, t, "camera_infra1_optical_frame", "mono8", 1))
            pubs[1].publish(msg(f2, t, "camera_infra2_optical_frame", "mono8", 1))
            em = Vector3Stamped()
            em.header.stamp.sec = int(t)
            em.header.stamp.nanosec = int((t - int(t)) * 1e9)
            em.header.frame_id = "camera_infra1_optical_frame"
            em.vector.x, em.vector.y, em.vector.z = exp_us, gain, mean
            pub_e.publish(em)
            if pub_d is not None and not a.alternate:
                fd = fs.get_depth_frame()
                if fd:  # depth is in the left IR camera's frame (D4xx), 1 mm per unit, same exposure
                    pub_d.publish(msg(fd, fd.get_timestamp() * 1e-3 - half if gt else t,
                                      "camera_infra1_optical_frame", "16UC1", 2))
                    n_depth += 1
            n_pub += 1
            exp_sum += exp_us
            gain_sum += gain
            mean_sum += mean
            if now - t_print >= 5:
                ae = (" auto %d writes" % cam.ae.writes) if cam.ae is not None else ""
                if a.alternate:
                    f0, f1_ = alt["fill"][0], alt["fill"][1]
                    ae += ", alternate: %d clean / %d dotted / %d at writes, depth fill %s / %s %% (label 0/1)%s" % (
                        alt["nc"], alt["nd"], alt["ns"], "%.0f" % f0 if f0 is not None else "-",
                        "%.0f" % f1_ if f1_ is not None else "-", ", labels flipped" if alt["inv"] else "")
                    alt["nc"] = alt["nd"] = alt["ns"] = 0
                print("published %.1f Hz (depth %.1f), exp %.0f us gain %.0f grey %.0f%s, stamp lag %.1f ms, "
                      "dropped %d, split %d, stalls %d, reopens %d, restarts %d, settings fixed %d" % (
                          n_pub / (now - t_print), n_depth / (now - t_print), exp_sum / n_pub, gain_sum / n_pub,
                          mean_sum / n_pub, ae, (now - t) * 1e3, drops, split, stalls, reopens, restarts, fixes),
                      flush=True)
                n_pub, n_depth, t_print = 0, 0, now
                exp_sum = gain_sum = mean_sum = 0.0
    except KeyboardInterrupt:
        pass
    except Exception:  # SIGTERM/SIGINT shut the ROS context down mid-publish
        if rclpy.ok():
            raise
    finally:
        cam.close()
        node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
