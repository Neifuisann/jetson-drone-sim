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


_ENC_BPP = {
    "16UC1": 2, "16SC1": 2, "mono16": 2,
    "32FC1": 4,
    "mono8": 1, "8UC1": 1,
    "rgb8": 3, "bgr8": 3,
    "rgba8": 4, "bgra8": 4,
}


def parse_image(raw):
    """sensor_msgs/Image CDR bytes -> (stamp_s, height, width, encoding, contiguous numpy uint8 data).

    Validates bounds, respects CDR endianness, strips padded row strides (`step > w * bpp`), and
    byte-swaps big-endian pixel payloads to native little-endian for downstream `.view()` callers.
    """
    n_raw = len(raw)
    if n_raw < 16:
        raise ValueError("truncated Image CDR header (%d bytes)" % n_raw)
    e = "<" if (raw[1] & 1) else ">"

    def al(o, n):
        return o + (-(o - 4)) % n  # CDR alignment counts from after the 4-byte encapsulation header

    o = 4
    sec, nsec = struct.unpack_from(e + "iI", raw, o)
    o += 8
    n_fid = struct.unpack_from(e + "I", raw, o)[0]
    o += 4 + n_fid
    o = al(o, 4)
    if o + 12 > n_raw:
        raise ValueError("truncated Image CDR dimensions/encoding")
    h, w = struct.unpack_from(e + "II", raw, o)
    o += 8
    n_enc = struct.unpack_from(e + "I", raw, o)[0]
    if o + 4 + n_enc + 1 > n_raw:
        raise ValueError("truncated Image CDR encoding string")
    try:
        enc = bytes(raw[o + 4:o + 4 + n_enc]).rstrip(b"\0").decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("invalid Image CDR encoding string") from exc
    is_bigendian = raw[o + 4 + n_enc]
    o += 4 + n_enc + 1
    o = al(o, 4)
    if o + 8 > n_raw:
        raise ValueError("truncated Image CDR step/data length")
    step, n_data = struct.unpack_from(e + "II", raw, o)
    o += 8
    if o + n_data > n_raw:
        raise ValueError("truncated Image CDR data (%d + %d > %d)" % (o, n_data, n_raw))
    data = np.frombuffer(raw, np.uint8, n_data, o)
    bpp = _ENC_BPP.get(enc)
    if bpp is not None and h > 0 and w > 0:
        row_bytes = w * bpp
        stride = step if step > 0 else row_bytes
        if stride < row_bytes or n_data < h * stride:
            raise ValueError("Image data size mismatch (h=%d w=%d bpp=%d step=%d n=%d)" % (
                h, w, bpp, step, n_data))
        if stride > row_bytes:
            data = np.ascontiguousarray(data[:h * stride].reshape(h, stride)[:, :row_bytes]).ravel()
        elif n_data > h * row_bytes:
            data = data[:h * row_bytes]
        if is_bigendian and bpp in (2, 4):
            dt = np.uint16 if bpp == 2 else np.uint32
            data = data.view(dt).byteswap().view(np.uint8)
    return sec + nsec * 1e-9, h, w, enc, data


class Obstacles:
    def __init__(self, fx=385.0, fy=385.0, cx=320.0, cy=240.0, w=640, h=480, step=4, inc_deg=2.0,
                 rmin=0.35, rmax=6.0, above=0.5, floor_margin=0.25, kth=10, min_pts=12, scale=0.001,
                 mount_pitch_deg=0.0, cam_dz=0.0, floor_slope=0.025, cam_dx=0.0):
        # mount_pitch_deg: the camera's own tilt on the frame, nose-down positive (Kakute drone:
        #   11-12 deg cradle / 8.6 deg older Kalibr). Without it a tilted camera's floor reads as a
        #   wall where the optical axis meets it (0.25 m / tan 10 deg = 1.4 m ahead, 2026-12-02).
        # cam_dz: camera height above whatever hagl measures (the rangefinder), m.
        # cam_dx: camera forward lever arm ahead of the rangefinder/CG, m (pitch shifts cam height).
        # floor_slope: extra range-proportional floor margin (m/m, default 0.025 ~= 1.43 deg) so
        #   D430 stereo noise and dynamic braking attitude lag do not flag far flat floor as walls
        #   while keeping 0.45-0.65 m low tables/boxes visible out to 5-6 m (0.0 disables).
        self.mp = math.radians(mount_pitch_deg)
        self.cam_dz = float(cam_dz)
        self.cam_dx = float(cam_dx)
        self.floor_slope = max(0.0, float(floor_slope))
        self._fx = float(fx)
        self._fy = float(fy)
        self._cx = float(cx)
        self._cy = float(cy)
        self._w = int(w)
        self._h = int(h)
        self.step = int(step)
        self.hfov = 2 * math.degrees(math.atan(max(cx, w - cx) / fx))
        self.n = min(72, int(self.hfov // inc_deg))
        self.inc = float(inc_deg)
        self.off = -self.n * inc_deg / 2.0 + inc_deg / 2.0  # centre of element 0
        self.rmin, self.rmax, self.above, self.floor_margin = (
            float(rmin), float(rmax), float(above), float(floor_margin))
        self.kth, self.min_pts, self.scale = int(kth), int(min_pts), float(scale)
        self._k_rad = np.float32(180.0 / (math.pi * self.inc))
        self._b_off = np.float32(0.5 - self.off / self.inc)
        self._rmax_clear = max(self.rmax * 2.0, self.rmax + 4.0)
        self._rmax_cm = int(self.rmax * 100.0)
        self._clear_cm = self._rmax_cm + 1
        self._build_grid(self._w, self._h)

    def _build_grid(self, w_in, h_in):
        sx = (float(w_in) / float(self._w)) if self._w > 0 else 1.0
        sy = (float(h_in) / float(self._h)) if self._h > 0 else 1.0
        u = np.arange(0, w_in, self.step, dtype=np.float32)
        v = np.arange(0, h_in, self.step, dtype=np.float32)
        fx, fy = self._fx * sx, self._fy * sy
        cx, cy = self._cx * sx, self._cy * sy
        self.xn = ((u - cx) / fx)[None, :]  # right per unit depth
        self.yn = ((v - cy) / fy)[:, None]  # down per unit depth
        self._rb_x = self.xn.ravel().astype(np.float32)
        db0_y = self.yn.ravel().astype(np.float32)
        if self.mp:
            # camera -> body: the camera looks mount_pitch below the body's forward axis
            cq, sq = math.cos(self.mp), math.sin(self.mp)
            self._fb_y = (cq - sq * db0_y).astype(np.float32)
            self._db_y = (sq + cq * db0_y).astype(np.float32)
        else:
            self._fb_y = np.ones_like(db0_y, dtype=np.float32)
            self._db_y = db0_y
        self._cur_w = int(w_in)
        self._cur_h = int(h_in)

    def distances(self, depth_u16, roll=0.0, pitch=0.0, hagl=1.0):
        """72 uint16 distances (cm) for OBSTACLE_DISTANCE, element 0 at self.off degrees."""
        if (depth_u16 is None or depth_u16.size == 0 or depth_u16.ndim != 2
                or not (math.isfinite(roll) and math.isfinite(pitch) and math.isfinite(hagl))
                or hagl < 0.0):
            return np.full(72, UNKNOWN, np.uint16)
        h_in, w_in = depth_u16.shape
        if h_in != self._cur_h or w_in != self._cur_w:
            self._build_grid(w_in, h_in)
        sub = depth_u16[::self.step, ::self.step]
        scale = np.float32(self.scale)
        z = sub.astype(np.float32)
        if sub.dtype == np.uint16:
            valid = sub > 0
        else:
            z_max_raw = np.float32(1e4 / max(self.scale, 1e-9))
            valid = np.isfinite(z) & (z > np.float32(0.0)) & (z < z_max_raw)
        # body -> level frame (undo roll, then pitch): R = Ry(pitch) Rx(roll)
        # Separable rank-1 vertical projection d_l = z * ((m20*fb_y + m22*db_y)[:,None] + (m21*rb_x)[None,:])
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        dl_y = (np.float32(-sp) * self._fb_y + np.float32(cp * cr) * self._db_y) * scale
        if sr != 0.0:
            u_dl_s = dl_y[:, None] + (np.float32(cp * sr) * scale * self._rb_x)[None, :]
        else:
            u_dl_s = dl_y[:, None]
        d_l = z * u_dl_s
        h_cam = (hagl + sp * self.cam_dx + cp * cr * self.cam_dz) if self.cam_dx else (hagl + self.cam_dz)
        h_lim = np.float32(h_cam - self.floor_margin)
        lo_lim = np.float32(-self.above)
        in_z = valid & (d_l > lo_lim) & (d_l < h_lim)
        vy, vx = np.nonzero(in_z)
        if not vy.size:
            return np.full(72, UNKNOWN, np.uint16)
        # Compute horizontal range and azimuth only on in-band valid pixels
        zv = z[vy, vx] * scale
        fl_y = np.float32(cp) * self._fb_y + np.float32(sp * cr) * self._db_y
        if sp * sr != 0.0:
            u_fl = fl_y[vy] + np.float32(sp * sr) * self._rb_x[vx]
        else:
            u_fl = fl_y[vy]
        if sr != 0.0:
            u_r1 = np.float32(cr) * self._rb_x[vx] - np.float32(sr) * self._db_y[vy]
        else:
            u_r1 = np.float32(cr) * self._rb_x[vx]
        rng = zv * np.hypot(u_fl, u_r1)
        if self.floor_slope > 0.0:
            keep = d_l[vy, vx] < (h_lim - np.float32(self.floor_slope) * rng)
            if not keep.any():
                return np.full(72, UNKNOWN, np.uint16)
            u_fl, u_r1, rng = u_fl[keep], u_r1[keep], rng[keep]
        b_all = np.floor(np.arctan2(u_r1, u_fl) * self._k_rad + self._b_off).astype(np.int32)
        in_fov = (b_all >= 0) & (b_all < self.n)
        bg, rg = b_all[in_fov], rng[in_fov]
        if not bg.size:
            return np.full(72, UNKNOWN, np.uint16)
        n_conf = np.bincount(bg[(rg > self.rmin) & (rg < self._rmax_clear)], minlength=self.n)
        cnt_guard = np.bincount(bg[rg < self.rmax], minlength=self.n)
        obs_m = (rg > self.rmin) & (rg < self.rmax)
        bn, rn = bg[obs_m], rg[obs_m]
        out = np.full(72, UNKNOWN, np.uint16)
        min_obs = min(self.kth, self.min_pts)
        clear_mask = (n_conf >= self.min_pts) & (cnt_guard < 1)
        out[:self.n][clear_mask] = self._clear_cm  # confident far space, no near points
        if bn.size:
            cnt = np.bincount(bn, minlength=self.n)
            ok = cnt >= min_obs
            if ok.any():
                stride = self._rmax_cm + 1
                if stride > 1 and self.n * stride <= 100000:
                    # O(N) bit-exact kth-cm selection via 2D counting histogram (monotone truncation)
                    cm = np.clip(rn * np.float32(100.0), np.float32(0.0), np.float32(self._rmax_cm)).astype(np.int32)
                    hist = np.bincount(bn * stride + cm, minlength=self.n * stride).reshape(self.n, stride)
                    cs = np.cumsum(hist[ok], axis=1)
                    target = np.minimum(self.kth, cnt[ok])[:, None]
                    out[:self.n][ok] = np.argmax(cs >= target, axis=1).astype(np.uint16)
                else:
                    order = np.lexsort((rn, bn))
                    rs = rn[order]
                    start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
                    idx = start[ok] + np.minimum(self.kth - 1, cnt[ok] - 1)
                    out[:self.n][ok] = np.clip(rs[idx] * 100.0, 0.0, self._rmax_cm).astype(np.uint16)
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
    ap.add_argument("--floor-slope", type=float, default=0.025,
                    help="m/m extra floor margin with range (~1.4 deg cone against noise/lag)")
    ap.add_argument("--kth", type=int, default=10)
    ap.add_argument("--min-pts", type=int, default=12)
    ap.add_argument("--cam-pitch", type=float, default=0.0, help="deg, camera tilt on frame, nose down")
    ap.add_argument("--cam-z", type=float, default=0.0, help="m, camera height above rangefinder")
    ap.add_argument("--cam-x", type=float, default=0.0, help="m, camera forward lever arm ahead of rangefinder")
    a = ap.parse_args()

    import rclpy
    from sensor_msgs.msg import Image

    host, port = a.router.rsplit(":", 1)
    dest = (host, int(port))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.setblocking(False)
    st = {"roll": 0.0, "pitch": 0.0, "hagl": 1.0, "t_att": -1e9, "t_sent": -1e9, "seq": 0, "sysid": 1,
          "n": 0, "nearest": None, "ms": 0.0, "ob": None}

    rclpy.init()
    node = rclpy.create_node("depth_obstacle")

    def on_depth(raw):
        now = time.monotonic()
        if now - st["t_sent"] < 1.0 / a.rate:
            return
        t0 = time.monotonic()
        try:
            stamp, h, w, enc, data = parse_image(raw)
        except ValueError:
            return
        if enc != "16UC1" or h <= 0 or w <= 0 or data.size < h * w * 2:
            return
        if st["ob"] is None:
            fx = a.fx * w / 640.0
            st["ob"] = Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h,
                                 step=max(1, w // 160), rmin=a.rmin, rmax=a.max, above=a.above,
                                 floor_margin=a.floor_margin, kth=a.kth, min_pts=a.min_pts,
                                 mount_pitch_deg=a.cam_pitch, cam_dz=a.cam_z,
                                 floor_slope=a.floor_slope, cam_dx=a.cam_x)
            print("depth_obstacle: %d bins of %.0f deg from %+.0f deg, %.2f-%.1f m (%dx%d)" % (
                st["ob"].n, st["ob"].inc, st["ob"].off, st["ob"].rmin, st["ob"].rmax, w, h), flush=True)
        ob = st["ob"]
        depth = data[:h * w * 2].view(np.uint16).reshape(h, w)
        if now - st["t_att"] > 0.5:
            st["roll"] = st["pitch"] = 0.0  # no attitude: assume level
        dist = ob.distances(depth, st["roll"], st["pitch"], st["hagl"])
        sock.sendto(obstacle_frame(dist, stamp, ob, st["seq"], st["sysid"]), dest)
        st["seq"] += 1
        st["t_sent"] = now
        st["n"] += 1
        known = dist[:ob.n][dist[:ob.n] <= ob.rmax * 100]
        st["nearest"] = int(known.min()) if known.size else None
        st["ms"] += (time.monotonic() - t0) * 1e3

    node.create_subscription(Image, "/camera/depth/image_rect_raw", on_depth, 2, raw=True)
    parser = Parser()
    t_hb = -1e9
    t_print = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.monotonic()
            while True:
                try:
                    data, _ = sock.recvfrom(65535)
                except (BlockingIOError, InterruptedError):
                    break
                for name, sysid, compid, m, _raw in parser.feed(data):
                    if name == "ATTITUDE":
                        r_val, p_val = m["roll"], m["pitch"]
                        if math.isfinite(r_val) and math.isfinite(p_val):
                            st["roll"], st["pitch"], st["t_att"] = r_val, p_val, now
                    elif name == "OPTICAL_FLOW":
                        gd = m["ground_distance"]
                        if math.isfinite(gd) and 0.05 < gd < 20.0:
                            st["hagl"] = gd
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
                    st["n"] / max(now - t_print, 1e-6), st["ms"] / n,
                    "%d cm" % st["nearest"] if st["nearest"] is not None else "-",
                    math.degrees(st["roll"]), math.degrees(st["pitch"]), st["hagl"]), flush=True)
                st["n"], st["ms"], t_print = 0, 0.0, now
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    sys.exit(main())
