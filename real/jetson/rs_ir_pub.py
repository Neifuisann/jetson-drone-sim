#!/usr/bin/env python3
"""Publish the RealSense D430's IR pair for OpenVINS (runs in drone-ros:vio via vio_bench.sh).

  /camera/infra1/image_rect_raw   mono8, left IR  (OpenVINS cam0)
  /camera/infra2/image_rect_raw   mono8, right IR (OpenVINS cam1)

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


def kalibr_yaml(intr, baseline_m, topic_l, topic_r, R_ci):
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
            "  timeshift_cam_imu: 0.0",
        ])
    head = ("%%YAML:1.0\n"
            "# Written by real/jetson/rs_ir_pub.py --write-calib from the D430's factory calibration.\n"
            "# IR streams are rectified: no distortion, right camera %.1f mm along +x of the left.\n"
            "# T_cam_imu rotation from --imu-rot; translation of the FC IMU vs the camera not measured\n"
            "# (OpenVINS refines both online with calib_cam_extrinsics: true).\n" % (baseline_m * 1000))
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
# The IMU messages OpenVINS gets are FLU (fc_mavlink_imu.py --ros flips y and z); FRD->FLU is
# diag(1,-1,-1), so R_cam_FLU = R_cam_FRD * diag(1,-1,-1): negate columns 2 and 3.
def frd_to_flu(R):
    return [[r[0], -r[1], -r[2]] for r in R]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--exposure", type=float, default=4000, help="us; 0 = auto exposure")
    ap.add_argument("--gain", type=float, default=64)
    ap.add_argument("--every", type=int, default=2, help="publish every Nth frame pair (30 fps / 2 = 15 Hz)")
    ap.add_argument("--no-reset", action="store_true", help="skip the hardware reset at start")
    ap.add_argument("--write-calib", help="write OpenVINS kalibr_imucam_chain.yaml here and exit")
    ap.add_argument("--imu-rot", default="fwd", choices=sorted(ROTATIONS),
                    help="where the FC's forward arrow points, seen from behind the camera")
    a = ap.parse_args()

    ctx = rs.context()
    if not len(ctx.devices):
        sys.exit("no RealSense found (is the depth supervisor holding it? kill $(cat ~/.cache/ps4cam/startup.lock))")
    dev = ctx.devices[0]
    print("RealSense %s fw %s on USB %s" % (dev.get_info(rs.camera_info.name),
          dev.get_info(rs.camera_info.firmware_version), dev.get_info(rs.camera_info.usb_type_descriptor)), flush=True)

    if not a.no_reset:
        # After the depth supervisor (or a killed run) the D430 can open fine and then never
        # deliver a frame ("Frame didn't arrive"); a hardware reset clears it (2026-11-16).
        dev.hardware_reset()
        time.sleep(3)
        for _ in range(20):
            time.sleep(0.5)
            ctx = rs.context()
            if len(ctx.devices):
                break
        else:
            sys.exit("RealSense did not come back after the hardware reset")
        dev = ctx.devices[0]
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

    cfg = rs.config()
    cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
    cfg.enable_stream(rs.stream.infrared, 1, a.width, a.height, rs.format.y8, a.fps)
    cfg.enable_stream(rs.stream.infrared, 2, a.width, a.height, rs.format.y8, a.fps)
    pipe = rs.pipeline(ctx)  # ctx: the one that sees the device after the reset
    prof = pipe.start(cfg)
    s1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    s2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    intr = s1.get_intrinsics()
    baseline = abs(s2.get_extrinsics_to(s1).translation[0])
    print("IR %dx%d @ %d, fx %.1f, baseline %.1f mm, exposure %s us gain %s" % (
        intr.width, intr.height, a.fps, intr.fx, baseline * 1000, a.exposure or "auto", a.gain), flush=True)

    if a.write_calib:
        R = frd_to_flu(ROTATIONS[a.imu_rot])
        with open(a.write_calib, "w") as f:
            f.write(kalibr_yaml(intr, baseline, "/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw", R))
        print("wrote", a.write_calib, flush=True)
        pipe.stop()
        return 0

    import rclpy
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("rs_ir_pub")
    pubs = [node.create_publisher(Image, "/camera/infra%d/image_rect_raw" % i, 5) for i in (1, 2)]
    n = n_pub = 0
    t_print = time.time()
    domain = None
    try:
        while rclpy.ok():
            fs = pipe.wait_for_frames(2000)
            n += 1
            if n % a.every:
                continue
            f1, f2 = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
            if domain is None:
                domain = f1.get_frame_timestamp_domain()
                print("timestamp domain:", domain, flush=True)
            t = f1.get_timestamp() * 1e-3  # ms -> s, global (host) time
            if domain != rs.timestamp_domain.global_time:
                t = time.time()
            sec = int(t)
            if not rclpy.ok():
                break
            for pub, fr, frame_id in ((pubs[0], f1, "camera_infra1_optical_frame"), (pubs[1], f2, "camera_infra2_optical_frame")):
                m = Image()
                m.header.stamp.sec = sec
                m.header.stamp.nanosec = int((t - sec) * 1e9)
                m.header.frame_id = frame_id
                m.height, m.width = intr.height, intr.width
                m.encoding = "mono8"
                m.step = intr.width
                # array('B') goes straight to the C buffer; bytes makes Humble's setter check
                # every element in Python (2 Hz, 460 ms lag at 640x480).
                buf = array.array("B")
                buf.frombytes(fr.get_data())
                m.data = buf
                pub.publish(m)
            n_pub += 1
            now = time.time()
            if now - t_print >= 5:
                print("published %.1f Hz, stamp lag %.1f ms" % (n_pub / (now - t_print), (now - t) * 1e3), flush=True)
                n_pub, t_print = 0, now
    except KeyboardInterrupt:
        pass
    except Exception as e:  # SIGTERM/SIGINT shut the ROS context down mid-publish
        if rclpy.ok():
            raise
    finally:
        pipe.stop()
        node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
