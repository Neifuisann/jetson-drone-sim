#!/usr/bin/env python3
"""2D lidar + D430 depth -> one 360-degree obstacle map for PX4 collision prevention
(/fmu/in/obstacle_distance over uXRCE-DDS; CP_DIST > 0 on the FC). The PX4 version of depth_obstacle.py,
with the lidar merged in. docs/lidar-loc.md, "Obstacles".

  python3 obstacle_px4.py [--no-depth] [--no-lidar] [--lidar-yaw 0] [--sim]

Why both, and why merged here:
  lidar   one horizontal slice, 360 deg, 6 Hz, sees blank walls and works in the dark. It misses anything
          above or below its plane: on the T810 layout the scan plane is ~7 cm above the top plate, so a
          0.8 m table is invisible to it at 1.0 m flight height (the Kakute sim flew into the side of one
          in every run at 1.0 m, docs/kakute-h7-improvements.md).
  depth   forward cone only (~79 deg), but in 3D: points from --above (0.5 m) over the camera down to
          --floor-margin (0.15 m) above the floor count, so the table edge shows up before the legs reach
          it. Passive depth (projector off for VIO) has holes and speckle drops on blank walls: a bin with
          too few points is "unknown", never "clear" (depth_obstacle.py's rule).
  merged  PX4 keeps one obstacle map fed by obstacle_distance messages; two senders on the same topic would
          overwrite each other's bins (the last one wins, not the nearest). So both go into one message:
          per 5-degree bin the nearer of the two known values; unknown only if neither knows.
Why the depth & filtering defaults (updated 2026-12-02 after log67_flight.ulg & SITL):
  raw=True + --depth-rate 10  subscribe to serialized CDR bytes (depth_obstacle.parse_image) and drop
          depth frames above --depth-rate (10 Hz -> ~7.5 Hz at 15 fps) so rclpy does not deserialize 15 Hz
          Image msgs on the Nano (~45% CPU wasted before). Publish on both scan and depth (--rate 20 Hz is
          only a gate): 11-12 Hz in laptop SITL, 6.6-9.3 Hz on the Nano next to OpenVINS (2026-12-03: depth
          in 6-15 Hz, processed 1.5-8.7 Hz at load 4-8; --rate 12 dropped scans and gave 6-7.5 Hz).
  --depth-rmin 0.35 (--sim 0.2), --depth-kth 10, --depth-min-pts 12, --depth-persist 2
          log67_flight.ulg (and props-off sess152_log100_preflight.ulg) showed 168 single-frame 20-34 cm
          passive-stereo noise spikes on the right side (10-40 deg, 0 on the left); with CP_DIST 0.8 PX4
          computed negative scale and reversed stick acceleration. Filtering < 0.35 m (clears arms/props
          at r ~ 0.28 m), requiring 12 pts & 10th-nearest per 2-deg bin, and 2-frame persistence removes
          1-frame speckle drops while passing persistent obstacles after one extra depth frame (~0.13 s).
  --lidar-kth 3 + ObstacleFilter (--obs-alpha 0.45, --obs-hold 0.6 s, --obs-release 2.5 m/s)
          3rd-nearest (median) of ~5 lidar beams per 5-deg bin + yaw-rotated EMA damps +-2 cm lidar
          jitter that flipped PX4 _closest_dist_dir between adjacent bins during straight approaches;
          0.6 s asymmetric hold + fast attack prevents braking-tilt limit cycles when the fixed 2D lidar
          pitches/rolls above an edge like crate_tall (106 -> 801 cm snap). Use --obs-hold 0 --obs-alpha 1
          to bypass filtering.
Bins: 72 x 5 deg, BODY_FRD, bin 0 centred straight ahead, clockwise positive (PX4 convention). Lidar
beams: REP 103 (counter-clockwise), turned by --lidar-yaw (the lidar's 0 mark from the nose, CCW, deg);
beams that come within --floor-margin of the floor after levelling with the FC attitude are dropped (a
pitched drone's beam meets the floor and would read as a wall). No echo in a lidar bin = clear to 8 m.
Python 3.6-safe; the depth part is depth_obstacle.Obstacles / parse_image (CDR fast path).
--state-file F  every 0.5 s: the merged bins PX4 gets, which sources were fresh, the publish rate, and once a
          second a 80 x 60 depth preview (uint8, 2.5 cm steps, 0 = no depth, base64), written atomically for
          bench_ctl.py /flight -> real/laptop/flight_console.py (obstacle + depth view over the wfb tunnel,
          ~6 KB per second). vio_bench.sh --px4 passes /data/.obstacles.json.
"""
import argparse
import base64
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

UNKNOWN = 65535
CLEAR = UNKNOWN - 1
NB, INC = 72, 5.0


def lidar_bins(ranges, a0, da, roll, pitch, hagl, yaw_off=0.0, mount_z=0.07, rmin=0.15, rmax=8.0,
               floor_margin=0.15, kth=2):
    """LaserScan ranges -> 72 uint16 cm, bin 0 ahead, clockwise positive. kth nearest echo per bin."""
    r = np.asarray(ranges, np.float64)
    a = a0 + da * np.arange(len(r)) + yaw_off
    echo = np.isfinite(r) & (r > rmin) & (r < rmax)
    r = np.where(echo, r, 0.0)
    x, y = r * np.cos(a), r * np.sin(a)
    # levelled height of each echo relative to the lidar (z up): Ry(pitch) Rx(roll), FLU body
    z = -math.sin(pitch) * x + math.cos(pitch) * math.sin(roll) * y
    keep = echo & (z + hagl + mount_z > floor_margin)
    az = (-np.degrees(a)) % 360.0  # FRD azimuth, clockwise
    b = np.floor(az / INC + 0.5).astype(int) % NB
    out = np.full(NB, int(rmax * 100) + 1, np.int64)  # no echo = clear
    seen = np.bincount(b, minlength=NB) > 0
    out[~seen] = UNKNOWN  # no beam at all fell in the bin
    if keep.any():
        bk, rk = b[keep], np.hypot(x, y)[keep]
        order = np.lexsort((rk, bk))
        bs, rs = bk[order], rk[order]
        cnt = np.bincount(bs, minlength=NB)
        start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        ok = cnt > 0
        idx = start[ok] + np.minimum(kth - 1, cnt[ok] - 1)
        out[ok] = np.clip(rs[idx] * 100, 0, rmax * 100).astype(np.int64)
    return out


def rebin_depth(d2, off_deg, inc_deg, n, rmax_cm):
    """depth_obstacle.Obstacles output (n bins of inc_deg from off_deg) -> 72 x 5 deg (min of known)."""
    out = np.full(NB, UNKNOWN, np.int64)
    for k in range(n):
        v = int(d2[k])
        if v == UNKNOWN:
            continue
        if v > rmax_cm:  # "seen, nothing near" in depth_obstacle terms
            v = CLEAR    # clear (mapped to max+1 at merge)
        b = int(math.floor(((off_deg + k * inc_deg) % 360.0) / INC + 0.5)) % NB
        out[b] = min(out[b], v)
    return out


def persist_depth(curr, prev):
    """Require an obstacle in a bin for 2 consecutive depth frames; reject 1-frame drops."""
    if prev is None:
        return curr.copy()
    out = curr.copy()
    obs_c = curr < CLEAR
    obs_p = prev < CLEAR
    both = obs_c & obs_p
    out[both] = np.maximum(curr[both], prev[both])
    one = obs_c & (~obs_p)
    out[one] = prev[one]
    return out


def merge(lidar, depth, max_cm=800):
    out = np.full(NB, UNKNOWN, np.int64)
    for src in (lidar, depth):
        if src is None:
            continue
        v = np.where(src == CLEAR, max_cm + 1, src)
        known = v != UNKNOWN
        out[known] = np.minimum(np.where(out[known] == UNKNOWN, max_cm + 1, out[known]), v[known])
    return out.astype(np.uint16)


class ObstacleFilter:
    """Yaw-stabilized 72-bin asymmetric temporal filter (fast attack, EMA hold, smooth release)."""

    def __init__(self, max_cm=800, alpha=0.45, hold_s=0.6, release_cms=250.0, snap_cm=20.0):
        self.max_cm = float(max_cm)
        self.alpha = float(alpha)
        self.hold_s = float(hold_s)
        self.release_cms = float(release_cms)
        self.snap_cm = float(snap_cm)
        self.mem = np.full(NB, float(UNKNOWN), np.float64)
        self.ts = np.full(NB, -1e9, np.float64)
        self.last_yaw = None
        self.yaw_accum_deg = 0.0
        self.last_t = None

    def update(self, obs_u16, yaw_rad, t):
        obs = np.asarray(obs_u16, np.float64)
        if self.hold_s <= 0.0 and self.alpha >= 1.0:
            return obs.astype(np.uint16)
        if self.last_yaw is not None and yaw_rad is not None:
            dyaw = math.degrees(math.atan2(math.sin(yaw_rad - self.last_yaw), math.cos(yaw_rad - self.last_yaw)))
            self.yaw_accum_deg += dyaw
            shift = int(round(self.yaw_accum_deg / INC))
            if shift != 0:
                self.mem = np.roll(self.mem, -shift)
                self.ts = np.roll(self.ts, -shift)
                self.yaw_accum_deg -= shift * INC
        if yaw_rad is not None:
            self.last_yaw = float(yaw_rad)
        dt = max(0.0, min(float(t) - self.last_t, 0.5)) if self.last_t is not None else 0.0
        self.last_t = float(t)

        for i in range(NB):
            o = float(obs[i])
            if o >= UNKNOWN - 0.5:
                if self.mem[i] <= self.max_cm and (t - self.ts[i]) >= self.hold_s:
                    self.mem[i] = min(self.max_cm + 1.0, self.mem[i] + self.release_cms * dt)
                continue
            m = self.mem[i]
            if m >= UNKNOWN - 0.5 or (m > self.max_cm and o <= self.max_cm) or o < (m - self.snap_cm):
                self.mem[i] = o
                self.ts[i] = t
            elif o <= self.max_cm and abs(o - m) <= self.snap_cm:
                self.mem[i] = self.alpha * o + (1.0 - self.alpha) * m
                self.ts[i] = t
            else:
                if (t - self.ts[i]) >= self.hold_s:
                    self.mem[i] = min(o, m + self.release_cms * dt)

        out = np.where(self.mem >= UNKNOWN - 0.5, float(UNKNOWN), np.clip(np.round(self.mem), 0.0, self.max_cm + 1.0))
        return out.astype(np.uint16)


def write_state(path, st, bins, lidar_ok, depth_ok):
    """Small JSON for bench_ctl.py; never let a full disk or a race stop the obstacle feed."""
    now = time.time()
    dt = max(now - st["t_rate"], 1e-3)
    o = {"t": now, "bins": [int(v) for v in bins], "inc_deg": INC, "lidar": lidar_ok, "depth": depth_ok,
         "rate_hz": round(st["n_state"] / dt, 1), "lidar_hz": round(st["n_lidar"] / dt, 1),
         "depth_in_hz": round(st["n_depth_in"] / dt, 1), "depth_hz": round(st["n_depth"] / dt, 1)}
    st["n_state"] = st["n_lidar"] = st["n_depth_in"] = st["n_depth"] = 0
    st["t_rate"] = now
    if st["prev_b64"] is not None:
        o["depth_img"], o["depth_w"], o["depth_h"] = st["prev_b64"]
    try:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(o, f)
        os.replace(tmp, path)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--lidar-yaw", type=float, default=0.0, help="deg, lidar 0 mark from the nose, CCW")
    ap.add_argument("--lidar-kth", type=int, default=3, help="kth nearest beam per 5-deg lidar bin (3 = median)")
    ap.add_argument("--lidar-z", type=float, default=None,
                    help="m, scan plane above the rangefinder (hagl = dist_bottom). Kakute drone 0.17: scan plane "
                         "74.5 mm over the arm axis, PB04 98.5 mm under it (docs/drone-layout.md); --sim 0.07")
    ap.add_argument("--cam-pitch", type=float, default=None,
                    help="deg, the D430's tilt on the frame, nose down. Drone 8.6 (Kalibr 2026-12-02); --sim 0")
    ap.add_argument("--cam-z", type=float, default=None,
                    help="m, the D430 above the rangefinder. Drone 0.06 (centre -40 vs PB04 -98.5 mm); --sim 0")
    ap.add_argument("--rate", type=float, default=20.0,
                    help="max OBSTACLE_DISTANCE publish rate, Hz: only a gate, so each new depth (~7.5 Hz) or "
                         "lidar (~6 Hz) result goes out (12 Hz dropped most lidar scans on the Nano: 6-7 Hz to PX4)")
    ap.add_argument("--depth-rate", type=float, default=10.0, help="max depth processing rate, Hz")
    ap.add_argument("--fx", type=float, default=385.0)
    ap.add_argument("--above", type=float, default=0.5)
    ap.add_argument("--depth-rmin", type=float, default=None,
                    help="m, min depth obstacle range (drone 0.35 clears arm/prop tips at r ~ 0.28 m; --sim 0.2)")
    ap.add_argument("--depth-kth", type=int, default=10, help="kth nearest point per 2-deg depth bin")
    ap.add_argument("--depth-min-pts", type=int, default=12, help="min valid points for a depth bin to be known")
    ap.add_argument("--depth-persist", type=int, default=2,
                    help="consecutive depth frames to confirm an obstacle (<=1 disables)")
    ap.add_argument("--obs-alpha", type=float, default=0.45, help="bin EMA weight when tracking same obstacle")
    ap.add_argument("--obs-hold", type=float, default=0.6, help="s: hold bin minimum before clearing (>0 active)")
    ap.add_argument("--obs-release", type=float, default=2.5, help="m/s: release speed after --obs-hold expires")
    ap.add_argument("--sim", action="store_true", help="use /clock; depth in metres (32FC1)")
    ap.add_argument("--state-file", default="", help="write a small JSON state for the laptop console")
    a = ap.parse_args()
    if a.lidar_z is None:
        a.lidar_z = 0.07 if a.sim else 0.17
    if a.cam_pitch is None:
        a.cam_pitch = 0.0 if a.sim else 8.6
    if a.cam_z is None:
        a.cam_z = 0.0 if a.sim else 0.06
    if a.depth_rmin is None:
        a.depth_rmin = 0.2 if a.sim else 0.35

    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Image, LaserScan
    from px4_msgs.msg import ObstacleDistance, VehicleAttitude, VehicleLocalPosition
    from px4_cdr import AttitudeParser, LocalPositionParser

    rclpy.init()
    node = rclpy.create_node("obstacle_px4", parameter_overrides=[Parameter("use_sim_time", value=a.sim)])
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = node.create_publisher(ObstacleDistance, "/fmu/in/obstacle_distance", qos)
    att_parser = AttitudeParser(VehicleAttitude)
    lpos_parser = LocalPositionParser(VehicleLocalPosition)
    st = {"roll": 0.0, "pitch": 0.0, "yaw": None, "hagl": 1.0, "lidar": None, "t_lidar": -1e9, "depth": None,
          "prev_depth": None, "t_depth": -1e9, "t_pub": -1e9, "n": 0,
          "off_us": 0 if not a.sim else None, "off_n": 0, "off_max": -1e18,
          "t_att_w": -1e9, "t_lpos_w": -1e9,
          "t_state": -1e9, "t_prev": -1e9, "prev_b64": None, "n_state": 0, "t_rate": time.time(),
          "n_depth_in": 0, "n_depth": 0, "n_lidar": 0}
    filt = ObstacleFilter(max_cm=800, alpha=a.obs_alpha, hold_s=a.obs_hold,
                          release_cms=a.obs_release * 100.0) if (a.obs_hold > 0.0 or a.obs_alpha < 1.0) else None
    if not a.no_depth:
        from depth_obstacle import Obstacles, parse_image

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def on_att(raw):
        # Raw CDR + 25 Hz decimation: avoids ~99 Hz full Python deserialization on the Nano
        w_now = time.monotonic()
        if not (a.sim and st["off_n"] < 100) and w_now - st["t_att_w"] < 0.04:
            return
        st["t_att_w"] = w_now
        ts, _tss, w, x, y, z = att_parser.unpack(raw)
        if a.sim and st["off_n"] < 100:
            n = now_s()
            if n > 0:
                st["off_max"] = max(st["off_max"], ts - n * 1e6)
                st["off_n"] += 1
                if st["off_n"] >= 20:
                    st["off_us"] = st["off_max"]
        st["roll"] = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        st["pitch"] = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        st["yaw"] = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def on_lpos(raw):
        w_now = time.monotonic()
        if w_now - st["t_lpos_w"] < 0.05:
            return
        st["t_lpos_w"] = w_now
        tup = lpos_parser.unpack(raw)
        if tup[15] and math.isfinite(tup[16]):
            st["hagl"] = tup[16]

    def on_scan(m):
        st["n_lidar"] += 1
        # FRD roll/pitch -> FLU for the levelling: roll same sign, pitch opposite (nose up positive in FLU y)
        st["lidar"] = lidar_bins(m.ranges, m.angle_min, m.angle_increment, st["roll"], -st["pitch"],
                                 st["hagl"], math.radians(a.lidar_yaw), a.lidar_z, kth=a.lidar_kth)
        st["t_lidar"] = now_s()
        publish()

    def on_depth(raw):
        st["n_depth_in"] += 1
        t = now_s()
        if t - st["t_depth"] < 1.0 / a.depth_rate:
            return
        _stamp, h, w, enc, data = parse_image(raw)
        if st.get("ob") is None:
            # --fx is for 640 x 480; other sizes scale it (the sim's 424 x 240 at 87 deg: fx 223)
            fx = a.fx * w / 640.0 if not a.sim else (w / 2.0) / math.tan(math.radians(43.5))
            st["ob"] = Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h,
                                 step=max(1, w // 160), rmin=a.depth_rmin, above=a.above,
                                 kth=a.depth_kth, min_pts=a.depth_min_pts,
                                 mount_pitch_deg=a.cam_pitch, cam_dz=a.cam_z)
        ob = st["ob"]
        if enc == "32FC1":
            d = data.view(np.float32).reshape(h, w)
            du = np.where(np.isfinite(d) & (d > 0.0), np.minimum(d * 1000.0, 65535.0), 0.0).astype(np.uint16)
        elif enc == "16UC1":
            du = data.view(np.uint16).reshape(h, w)
        else:
            return
        if a.state_file and t - st["t_prev"] >= 1.0:
            st["t_prev"] = t
            sy, sx = max(1, h // 60), max(1, w // 80)
            small = np.minimum(du[::sy, ::sx][:60, :80].astype(np.uint32) // 25, 255).astype(np.uint8)
            st["prev_b64"] = (base64.b64encode(small.tobytes()).decode(), small.shape[1], small.shape[0])
        d2 = ob.distances(du, st["roll"], st["pitch"], st["hagl"])
        raw_bins = rebin_depth(d2, ob.off, ob.inc, ob.n, int(ob.rmax * 100))
        st["depth"] = persist_depth(raw_bins, st["prev_depth"]) if a.depth_persist > 1 else raw_bins
        st["prev_depth"] = raw_bins
        st["t_depth"] = t
        st["n_depth"] += 1
        publish()

    def publish():
        if st["off_us"] is None:
            return
        t = now_s()
        if t - st["t_pub"] < 1.0 / a.rate:
            return
        lid = st["lidar"] if t - st["t_lidar"] < 0.5 else None
        dep = st["depth"] if t - st["t_depth"] < 0.5 else None
        if lid is None and dep is None:
            return
        merged = merge(lid, dep)
        if filt is not None:
            merged = filt.update(merged, st["yaw"], t)
        msg = ObstacleDistance()
        msg.timestamp = int(t * 1e6 + st["off_us"])
        msg.frame = ObstacleDistance.MAV_FRAME_BODY_FRD
        msg.sensor_type = ObstacleDistance.MAV_DISTANCE_SENSOR_LASER
        msg.distances = [int(v) for v in merged]
        msg.increment = INC
        msg.min_distance = 15
        msg.max_distance = 800
        msg.angle_offset = 0.0
        pub.publish(msg)
        st["t_pub"] = t
        st["n"] += 1
        st["n_state"] += 1
        if a.state_file and t - st["t_state"] >= 0.5:
            st["t_state"] = t
            write_state(a.state_file, st, msg.distances, lid is not None, dep is not None)

    node.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", on_att, qos, raw=True)
    for name in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
        node.create_subscription(VehicleLocalPosition, name, on_lpos, qos, raw=True)
    if not a.no_lidar:
        node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
    if not a.no_depth:
        node.create_subscription(Image, "/camera/depth/image_rect_raw", on_depth, qos_profile_sensor_data, raw=True)
        if a.no_lidar:
            node.create_timer(1.0 / a.rate, publish)

    def report():
        lid = st["lidar"]
        near = ""
        if lid is not None:
            k = int(np.argmin(np.where(lid == UNKNOWN, 99999, lid)))
            near = " | lidar nearest %d cm at %d deg" % (lid[k], k * INC)
        print("obstacle_px4: %d msgs in 5 s%s" % (st["n"], near), flush=True)
        st["n"] = 0

    from rclpy.clock import Clock, ClockType
    node.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    sys.exit(main())
