#!/usr/bin/env python3
"""D430 depth -> ArduPilot proximity (MAVLink OBSTACLE_DISTANCE), so Loiter brakes before walls.

The DJI-style use of the depth camera on this drone (2026-11-20): the stereo VIO already gets
everything the IR pair can say about the drone's own motion, so depth adds no position-hold
accuracy. What it adds is a sense of what is ahead: ArduPilot's simple avoidance (PRX1_TYPE 2,
AVOID_ENABLE bit 1, real/params/ap_depth_avoid.param) stops or backs the drone off a wall in
Loiter / AltHold whatever the sticks or a drifting estimate do.

  /camera/depth/image_rect_raw (rs_ir_pub.py, 16UC1 mm, left IR frame, 640x480 @ 15 fps)
  -> every 4th pixel -> 3D points -> levelled with the FC's roll/pitch (ATTITUDE via the router)
  -> keep points between --above 0.5 m above the camera and --floor-margin 0.25 m above the floor (height from
     the FC's OPTICAL_FLOW ground_distance; 1 m if unknown), so the floor never reads as a wall
     when the drone pitches forward
  -> 2-degree azimuth bins over the camera's horizontal field of view (~79 deg at fx 385)
  -> per bin the --kth (10th) nearest point, in cm: robust to single speckles
  -> OBSTACLE_DISTANCE (BODY_FRD, 0 = forward, clockwise positive) to fc_mavlink_imu.py --udp.
  A bin with fewer than --min-pts (12) valid points is "unknown" (UINT16_MAX), not "clear": passive
  depth (projector off for VIO) has holes on blank walls, and a hole must not look like free space.

Limits: projector off -> blank, untextured walls give no depth; ranges past ~6 m are noisy
(50 mm baseline), hence --max 6.0. Forward field of view only: nothing behind or to the sides.

Images arrive serialized (raw=True) and are read straight from the CDR bytes with numpy: a
Python Image message costs a large share of a Nano core at 15 Hz (see vio_view.py).
Python 3.6.
"""
import argparse
import math
import os
import socket
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc_mavlink_imu import Parser, frame_v2  # noqa: E402

CRC_OBSTACLE_DISTANCE, CRC_HEARTBEAT = 23, 50
MAV_FRAME_BODY_FRD = 12
COMPID = 196  # MAV_COMP_ID_OBSTACLE_AVOIDANCE
UNKNOWN = 65535


def parse_image(raw):
    """sensor_msgs/Image CDR bytes -> (stamp_s, height, width, encoding, numpy uint8 view of data)."""
    def al(o, n):
        return o + (-(o - 4)) % n  # CDR alignment counts from after the 4-byte encapsulation header
    o = 4
    sec, nsec = struct.unpack_from("<iI", raw, o)
    o += 8
    n = struct.unpack_from("<I", raw, o)[0]
    o += 4 + n
    o = al(o, 4)
    h, w = struct.unpack_from("<II", raw, o)
    o += 8
    n = struct.unpack_from("<I", raw, o)[0]
    enc = bytes(raw[o + 4:o + 4 + n]).rstrip(b"\0").decode()
    o += 4 + n + 1  # + is_bigendian
    o = al(o, 4)
    o += 4  # step
    n = struct.unpack_from("<I", raw, o)[0]
    o += 4
    return sec + nsec * 1e-9, h, w, enc, np.frombuffer(raw, np.uint8, n, o)


class Obstacles:
    def __init__(self, fx=385.0, fy=385.0, cx=320.0, cy=240.0, w=640, h=480, step=4, inc_deg=2.0,
                 rmin=0.35, rmax=6.0, above=0.5, floor_margin=0.25, kth=10, min_pts=12, scale=0.001,
                 mount_pitch_deg=0.0, cam_dz=0.0):
        # mount_pitch_deg: the camera's own tilt on the frame, nose-down positive (Kakute drone: 8.6 deg,
        #   Kalibr 2026-12-02). Without it a tilted camera's floor reads as a wall where the optical axis
        #   meets it (0.25 m / tan 10 deg = 1.4 m ahead on the ground, 2026-12-02).
        # cam_dz: camera height above whatever hagl measures (the rangefinder), m.
        self.mp = math.radians(mount_pitch_deg)
        self.cam_dz = cam_dz
        u = np.arange(0, w, step, dtype=np.float32)
        v = np.arange(0, h, step, dtype=np.float32)
        self.xn = ((u - cx) / fx)[None, :]  # right per unit depth
        self.yn = ((v - cy) / fy)[:, None]  # down per unit depth
        self.step = step
        self.hfov = 2 * math.degrees(math.atan(max(cx, w - cx) / fx))
        self.n = min(72, int(self.hfov // inc_deg))
        self.inc = inc_deg
        self.off = -self.n * inc_deg / 2.0 + inc_deg / 2.0  # centre of element 0
        self.rmin, self.rmax, self.above, self.floor_margin = rmin, rmax, above, floor_margin
        self.kth, self.min_pts, self.scale = kth, min_pts, scale

    def distances(self, depth_u16, roll=0.0, pitch=0.0, hagl=1.0):
        """72 uint16 distances (cm) for OBSTACLE_DISTANCE, element 0 at self.off degrees."""
        if depth_u16.size == 0 or depth_u16.ndim != 2:
            return np.full(72, UNKNOWN, np.uint16)
        z = depth_u16[::self.step, ::self.step].astype(np.float32) * self.scale
        valid = np.isfinite(z) & (z > 0)
        z = np.where(valid, z, 0.0)
        # camera optical (x right, y down, z fwd) -> body FRD (camera forward, level on the frame)
        fwd, right, down = z, self.xn * z, self.yn * z
        if self.mp:
            # camera -> body: the camera looks mount_pitch below the body's forward axis
            cq, sq = math.cos(self.mp), math.sin(self.mp)
            fwd, down = cq * fwd - sq * down, sq * fwd + cq * down
        # body -> level frame (undo roll, then pitch): R = Ry(pitch) Rx(roll)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        r1 = cr * right - sr * down
        d1 = sr * right + cr * down
        f_l = cp * fwd + sp * d1
        d_l = -sp * fwd + cp * d1
        rng = np.hypot(f_l, r1)
        az = np.degrees(np.arctan2(r1, f_l))
        band_all = valid & (d_l > -self.above) & (d_l < hagl + self.cam_dz - self.floor_margin)
        b_all = np.floor((az - self.off) / self.inc + 0.5).astype(np.int32)
        band_all &= (b_all >= 0) & (b_all < self.n)
        bg, rg = b_all[band_all], rng[band_all]
        rmax_clear = max(self.rmax * 2.0, self.rmax + 4.0)
        n_conf = np.bincount(bg[(rg > self.rmin) & (rg < rmax_clear)], minlength=self.n)
        cnt_guard = np.bincount(bg[rg < self.rmax], minlength=self.n)
        obs_m = (rg > self.rmin) & (rg < self.rmax)
        bn, rn = bg[obs_m], rg[obs_m]
        cnt = np.bincount(bn, minlength=self.n) if bn.size else np.zeros(self.n, dtype=np.int64)
        out = np.full(72, UNKNOWN, np.uint16)
        min_obs = min(self.kth, self.min_pts)
        near_guard = 1
        clear_mask = (n_conf >= self.min_pts) & (cnt_guard < near_guard)
        out[:self.n][clear_mask] = int(self.rmax * 100) + 1  # confident far space, no near points
        if bn.size:
            order = np.lexsort((rn, bn))
            bs, rs = bn[order], rn[order]
            start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
            ok = cnt >= min_obs
            idx = start[ok] + np.minimum(self.kth - 1, cnt[ok] - 1)
            out[:self.n][ok] = np.clip(rs[idx] * 100, 0, self.rmax * 100).astype(np.uint16)
        return out


def passive_stereo_depth(left_u8, right_u8, fx=385.0, baseline=0.0499, half=True, block=7, uniq=15,
                         sp=200, grad_thr=8, spec_thr=245, pre="zm15", mode="3way_lr"):
    """Pure-OpenCV passive stereo depth (Half_3WAY_ZM15_g8_sp245 default) -> (depth_u16_mm, valid_fill)."""
    import cv2
    if half:
        L = cv2.pyrDown(left_u8)
        R = cv2.pyrDown(right_u8)
        fx_eff = fx * 0.5
        ndisp = 32
    else:
        L = left_u8
        R = right_u8
        fx_eff = fx
        ndisp = 64
    spec_mask = None
    if spec_thr and spec_thr > 0:
        spec_mask = cv2.dilate((L >= spec_thr).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    L_grad = L
    if pre == "zm15":
        Lm = cv2.boxFilter(L, cv2.CV_32F, (15, 15))
        Rm = cv2.boxFilter(R, cv2.CV_32F, (15, 15))
        L = np.clip(128.0 + 2.0 * (L.astype(np.float32) - Lm), 0, 255).astype(np.uint8)
        R = np.clip(128.0 + 2.0 * (R.astype(np.float32) - Rm), 0, 255).astype(np.uint8)
    if mode == "sgbm_3way":
        bm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=block,
                                   P1=8 * block * block, P2=32 * block * block,
                                   uniquenessRatio=uniq, speckleWindowSize=100, speckleRange=2,
                                   disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        disp = bm.compute(L, R).astype(np.float32) / 16.0
        valid = disp > 0.5
    else:
        sgbm_mode = cv2.STEREO_SGBM_MODE_SGBM_3WAY if mode == "3way_lr" else cv2.STEREO_SGBM_MODE_SGBM
        bmL = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=block,
                                    P1=8 * block * block, P2=32 * block * block,
                                    uniquenessRatio=uniq, speckleWindowSize=sp, speckleRange=2,
                                    disp12MaxDiff=1, mode=sgbm_mode)
        disp = bmL.compute(L, R).astype(np.float32) / 16.0
        dispR = -cv2.flip(bmL.compute(cv2.flip(R, 1), cv2.flip(L, 1)), 1).astype(np.float32) / 16.0
        h, w = disp.shape
        xs = np.arange(w)[None, :]
        xr = np.rint(xs - disp).astype(np.int32)
        inb = (disp > 0.5) & (xr >= 0) & (xr < w)
        lr_ok = np.zeros_like(inb)
        ys, x0 = np.where(inb)
        lr_ok[ys, x0] = np.abs(disp[ys, x0] + dispR[ys, xr[ys, x0]]) <= 1.0
        if grad_thr > 0:
            gx = np.abs(cv2.Sobel(L_grad, cv2.CV_32F, 1, 0, ksize=3))
            gm = cv2.boxFilter(gx, -1, (block, block)) >= grad_thr
            valid = lr_ok & gm
        else:
            valid = lr_ok
    if spec_mask is not None:
        valid &= ~spec_mask
    depth_u16 = np.zeros(disp.shape, dtype=np.uint16)
    z_m = np.zeros_like(disp)
    z_m[valid] = (fx_eff * baseline) / disp[valid]
    keep = valid & (z_m >= 0.20) & (z_m <= 25.0)
    depth_u16[keep] = np.clip(np.rint(z_m[keep] * 1000.0), 1, 65534).astype(np.uint16)
    return depth_u16, float(keep.mean())


def obstacle_frame(dist, stamp, ob, seq, sysid):
    payload = struct.pack("<Q72HHHBBffB", int(stamp * 1e6), *[int(d) for d in dist], int(ob.rmin * 100),
                          int(ob.rmax * 100), 0, int(ob.inc), float(ob.inc), float(ob.off), MAV_FRAME_BODY_FRD)
    return frame_v2(330, CRC_OBSTACLE_DISTANCE, payload, seq, sysid, COMPID)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", default="127.0.0.1:14600")
    ap.add_argument("--rate", type=float, default=10.0, help="max OBSTACLE_DISTANCE rate, Hz")
    ap.add_argument("--fx", type=float, default=385.0, help="depth intrinsics (factory, 640x480)")
    ap.add_argument("--rmin", type=float, default=0.35, help="m, min obstacle range")
    ap.add_argument("--max", type=float, default=6.0, help="m; farther points are noise at 50 mm baseline")
    ap.add_argument("--above", type=float, default=0.5, help="m above the camera still counted")
    ap.add_argument("--floor-margin", type=float, default=0.25, help="m above the floor to ignore")
    ap.add_argument("--kth", type=int, default=10)
    ap.add_argument("--min-pts", type=int, default=12)
    ap.add_argument("--cam-pitch", type=float, default=0.0, help="deg, camera tilt on frame, nose down")
    ap.add_argument("--cam-z", type=float, default=0.0, help="m, camera height above rangefinder")
    a = ap.parse_args()

    import rclpy
    from sensor_msgs.msg import Image

    host, port = a.router.rsplit(":", 1)
    dest = (host, int(port))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.setblocking(False)
    st = {"roll": 0.0, "pitch": 0.0, "hagl": 1.0, "t_att": 0.0, "t_sent": 0.0, "seq": 0, "sysid": 1,
          "n": 0, "nearest": None, "ms": 0.0, "ob": None}

    rclpy.init()
    node = rclpy.create_node("depth_obstacle")

    def on_depth(raw):
        now = time.time()
        if now - st["t_sent"] < 1.0 / a.rate:
            return
        t0 = time.time()
        stamp, h, w, enc, data = parse_image(raw)
        if enc != "16UC1":
            return
        if st["ob"] is None:
            fx = a.fx * w / 640.0
            st["ob"] = Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h,
                                 step=max(1, w // 160), rmin=a.rmin, rmax=a.max, above=a.above,
                                 floor_margin=a.floor_margin, kth=a.kth, min_pts=a.min_pts,
                                 mount_pitch_deg=a.cam_pitch, cam_dz=a.cam_z)
            print("depth_obstacle: %d bins of %.0f deg from %+.0f deg, %.2f-%.1f m (%dx%d)" % (
                st["ob"].n, st["ob"].inc, st["ob"].off, st["ob"].rmin, st["ob"].rmax, w, h), flush=True)
        ob = st["ob"]
        depth = data.view(np.uint16).reshape(h, w)
        if now - st["t_att"] > 0.5:
            st["roll"] = st["pitch"] = 0.0  # no attitude: assume level
        dist = ob.distances(depth, st["roll"], st["pitch"], st["hagl"])
        sock.sendto(obstacle_frame(dist, stamp, ob, st["seq"], st["sysid"]), dest)
        st["seq"] += 1
        st["t_sent"] = now
        st["n"] += 1
        known = dist[:ob.n][dist[:ob.n] <= ob.rmax * 100]
        st["nearest"] = int(known.min()) if known.size else None
        st["ms"] += (time.time() - t0) * 1e3

    node.create_subscription(Image, "/camera/depth/image_rect_raw", on_depth, 2, raw=True)
    parser = Parser()
    t_hb = t_print = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.time()
            while True:
                try:
                    data, _ = sock.recvfrom(65535)
                except (BlockingIOError, InterruptedError):
                    break
                for name, sysid, compid, m, _raw in parser.feed(data):
                    if name == "ATTITUDE":
                        st["roll"], st["pitch"], st["t_att"] = m["roll"], m["pitch"], now
                    elif name == "OPTICAL_FLOW" and 0.05 < m["ground_distance"] < 20:
                        st["hagl"] = m["ground_distance"]
                    elif name == "HEARTBEAT" and compid == 1 and m["type"] not in (6, 18):
                        st["sysid"] = sysid
            if now - t_hb >= 1.0:  # keeps us a router peer (ATTITUDE comes back)
                payload = struct.pack("<IBBBBB", 0, 18, 8, 0, 4, 3)
                sock.sendto(frame_v2(0, CRC_HEARTBEAT, payload, st["seq"], st["sysid"], COMPID), dest)
                st["seq"] += 1
                t_hb = now
            if now - t_print >= 5.0:
                n = max(st["n"], 1)
                print("depth_obstacle: %.1f Hz, %.1f ms/frame, nearest %s, roll/pitch %+.0f/%+.0f deg, hagl %.2f m" % (
                    st["n"] / (now - t_print) if t_print else 0, st["ms"] / n,
                    "%d cm" % st["nearest"] if st["nearest"] is not None else "-",
                    math.degrees(st["roll"]), math.degrees(st["pitch"]), st["hagl"]), flush=True)
                st["n"], st["ms"], t_print = 0, 0.0, now
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    sys.exit(main())
