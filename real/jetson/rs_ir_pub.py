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
scene. Exposure/gain fixed (default 4000 us / 64, the indoor values from realsense_ir_check.py);
auto exposure changes brightness under the tracker. Firmware 5.17 refuses exposure/gain writes
while emitter_on_off is on, so that goes off first.

Timestamps: librealsense's global time domain (camera hardware clock mapped onto the host's
wall clock), i.e. the same clock fc_mavlink_imu.py stamps the FC IMU with. What is left of the
offset is estimated by OpenVINS (calib_cam_timeoffset).

The boot depth supervisor (~/ps4cam-drone-depth/realsense_start.py) owns the camera; stop it
first: kill $(cat ~/.cache/ps4cam/startup.lock)
"""
import argparse
import array
import sys
import time

import pyrealsense2 as rs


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
        a = self.a
        depth = dev.first_depth_sensor()
        for opt, val in ((rs.option.emitter_on_off, 0), (rs.option.emitter_enabled, 0)):
            if depth.supports(opt):
                try:
                    depth.set_option(opt, val)
                except RuntimeError as e:
                    print("could not set %s: %s" % (opt, e), flush=True)
        if a.exposure > 0:
            depth.set_option(rs.option.enable_auto_exposure, 0)
            depth.set_option(rs.option.exposure, a.exposure)
            depth.set_option(rs.option.gain, a.gain)
        else:
            depth.set_option(rs.option.enable_auto_exposure, 1)
        if depth.supports(rs.option.global_time_enabled):
            depth.set_option(rs.option.global_time_enabled, 1)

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
            " + depth" if a.depth else "", self.intr.width, self.intr.height, a.fps, self.intr.fx,
            self.baseline * 1000, a.exposure or "auto", a.gain), flush=True)
        if a.fps > 15 and usb.startswith("2"):
            print("WARNING: %d fps on USB 2 leaves no room for Wi-Fi on the shared hub (rs_usb_check.py)" % a.fps,
                  flush=True)
        return True

    def ensure_settings(self):
        """Re-apply projector/exposure if the camera lost them; True if they had to be fixed.

        librealsense's pipeline reconnects by itself after the camera drops off the bus (reset,
        loose connector) and the frames just resume, but the camera comes back with its defaults:
        projector on, auto exposure (seen 2026-11-19), i.e. VIO would track the dot pattern."""
        a = self.a
        try:
            dev = self.pipe.get_active_profile().get_device()
            depth = dev.first_depth_sensor()
            bad = depth.get_option(rs.option.emitter_enabled) != 0
            if a.exposure > 0:
                bad |= (depth.get_option(rs.option.enable_auto_exposure) != 0
                        or abs(depth.get_option(rs.option.exposure) - a.exposure) > 1
                        or abs(depth.get_option(rs.option.gain) - a.gain) > 1)
            if bad:
                self._configure(dev)
            return bad
        except RuntimeError as e:
            print("settings check failed: %s" % e, flush=True)
            return False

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
    ap.add_argument("--exposure", type=float, default=4000, help="us; 0 = auto exposure")
    ap.add_argument("--gain", type=float, default=64)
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

    if not len(rs.context().devices):
        sys.exit("no RealSense found (is the depth supervisor holding it? kill $(cat ~/.cache/ps4cam/startup.lock))")
    cam = Camera(a)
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
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("rs_ir_pub")
    pubs = [node.create_publisher(Image, "/camera/infra%d/image_rect_raw" % i, 5) for i in (1, 2)]
    pub_d = node.create_publisher(Image, "/camera/depth/image_rect_raw", 5) if a.depth else None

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
            t = f1.get_timestamp() * 1e-3  # ms -> s, global (host) time
            if domain != rs.timestamp_domain.global_time:
                t = time.time()
            if not rclpy.ok():
                break
            pubs[0].publish(msg(f1, t, "camera_infra1_optical_frame", "mono8", 1))
            pubs[1].publish(msg(f2, t, "camera_infra2_optical_frame", "mono8", 1))
            if pub_d is not None:
                fd = fs.get_depth_frame()
                if fd:  # depth is in the left IR camera's frame (D4xx), 1 mm per unit
                    pub_d.publish(msg(fd, fd.get_timestamp() * 1e-3 if domain == rs.timestamp_domain.global_time
                                      else t, "camera_infra1_optical_frame", "16UC1", 2))
                    n_depth += 1
            n_pub += 1
            if now - t_print >= 5:
                print("published %.1f Hz (depth %.1f), stamp lag %.1f ms, dropped %d, split %d, stalls %d, "
                      "reopens %d, restarts %d, settings fixed %d" % (
                          n_pub / (now - t_print), n_depth / (now - t_print), (now - t) * 1e3, drops, split,
                          stalls, reopens, restarts, fixes), flush=True)
                n_pub, n_depth, t_print = 0, 0, now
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
