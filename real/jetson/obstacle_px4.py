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
          --floor-margin (0.25 m) above the floor count, so the table edge shows up before the legs reach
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
  --lidar-kth 3 + --lidar-rmin 0.50 (--sim 0.15) + --lidar-persist 2 + ObstacleFilter (--obs-alpha 0.45, --obs-hold 0.6 s, --obs-release 2.5 m/s)
          3rd-nearest (median) of ~5 lidar beams per 5-deg bin; rmin 0.50 m clears T810 arm/mast/prop self-hits
          (log32 2026-12-19 CP#7: 1 single scan at t=289.93 s grazed the rear mast at 180-183 deg / 37-47 cm,
          latched 0.6 s in ObstacleFilter, and made PX4 push +3.16 m/s forward into the 107 cm front wall).
          --lidar-persist 2 also requires 2 consecutive scans (yaw-compensated, +-1 bin) to confirm any sudden
          < 85 cm lidar hit that jumped from >= 120 cm (0 ms extra lag on approaching walls already < 120 cm).
          Yaw-rotated EMA damps +-2 cm lidar jitter that flipped PX4 _closest_dist_dir between adjacent bins
          during straight approaches; 0.6 s asymmetric hold + fast attack prevents braking-tilt limit cycles when
          the fixed 2D lidar pitches/rolls above an edge like crate_tall (106 -> 801 cm snap). Use --obs-hold 0
          --obs-alpha 1 to bypass filtering.
--poll-hz 25  vehicle_attitude + vehicle_local_position (50 Hz each) are queued on an unspun node and the
          newest of each is taken 25 times a second (px4_cdr.PolledSubs) instead of 100 executor wake-ups/s
          at 1.82 ms CPU each on the Nano (2026-12-12). 0 = per-message callbacks; --sim always uses those.
Bins: 72 x 5 deg, BODY_FRD, bin 0 centred straight ahead, clockwise positive (PX4 convention). Lidar
beams: REP 103 (counter-clockwise), turned by --lidar-yaw (the lidar's 0 mark from the nose, CCW, deg);
beams that come within --floor-margin of the floor after levelling with the FC attitude are dropped (a
pitched drone's beam meets the floor and would read as a wall). No echo in a lidar bin = clear to 8 m.
Python 3.6-safe; the depth part is depth_obstacle.Obstacles / parse_image (CDR fast path).
--state-file F  every 0.1 s (10 Hz): the merged bins PX4 gets, which sources were fresh, the sliding-window
          publish rates, and up to 10 Hz 80 x 60 depth preview (uint8, 2.5 cm steps, 0 = no depth, base64),
          written atomically to tmpfs for bench_ctl.py /flight -> real/laptop/flight_console.py. vio_bench.sh --px4
          passes /dev/shm/drone_vio/.obstacles.json.
"""
import argparse
import base64
import collections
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
_LB_CACHE = {}
_LB_CACHE_MAX = 32


def lidar_bins(ranges, a0, da, roll, pitch, hagl, yaw_off=0.0, mount_z=0.07, rmin=0.15, rmax=8.0,
               floor_margin=0.15, kth=2):
    """LaserScan ranges -> 72 uint16 cm, bin 0 ahead, clockwise positive. kth nearest echo per bin."""
    if not (math.isfinite(roll) and math.isfinite(pitch) and math.isfinite(hagl) and
            math.isfinite(a0) and math.isfinite(da) and math.isfinite(yaw_off) and
            math.isfinite(rmin) and math.isfinite(rmax) and math.isfinite(floor_margin) and rmax > 0.0):
        return np.full(NB, UNKNOWN, np.int64)
    r = np.asarray(ranges, np.float64)
    n = r.size
    if n == 0:
        return np.full(NB, UNKNOWN, np.int64)
    key = (n, float(a0), float(da), float(yaw_off))
    cached = _LB_CACHE.get(key)
    if cached is None:
        a = a0 + da * np.arange(n, dtype=np.float64) + yaw_off
        ca, sa = np.cos(a), np.sin(a)
        b = np.floor(((-np.degrees(a)) % 360.0) / INC + 0.5).astype(np.int32) % NB
        if len(_LB_CACHE) >= _LB_CACHE_MAX:
            _LB_CACHE.clear()
        cached = (ca, sa, b)
        _LB_CACHE[key] = cached
    ca, sa, b = cached
    fin = np.isfinite(r)
    echo = fin & (r > rmin) & (r < rmax)
    # Only rays that genuinely saw clear space (>= rmax, +inf, or 0 no-return) mark a bin clear;
    # bins where every beam hit the floor, was blocked within rmin, or had negative/-inf/NaN stay UNKNOWN.
    clear_ray = (r == 0.0) | (fin & (r >= rmax)) | np.isposinf(r)
    out = np.full(NB, UNKNOWN, np.int64)
    if clear_ray.any():
        out[np.bincount(b[clear_ray], minlength=NB) > 0] = int(rmax * 100) + 1
    if echo.any():
        re, cae, sae, be = r[echo], ca[echo], sa[echo], b[echo]
        xe, ye = re * cae, re * sae
        # levelled height of each echo relative to the lidar (z up): Ry(pitch) Rx(roll), FLU body
        z = -math.sin(pitch) * xe + math.cos(pitch) * math.sin(roll) * ye
        keep = (z + hagl + mount_z) > floor_margin
        if keep.any():
            bk, rk = be[keep], np.hypot(xe[keep], ye[keep])
            order = np.lexsort((rk, bk))
            bs, rs = bk[order], rk[order]
            cnt = np.bincount(bs, minlength=NB)
            start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
            ok = cnt > 0
            k_idx = max(0, int(kth) - 1)
            idx = start[ok] + np.minimum(k_idx, cnt[ok] - 1)
            out[ok] = np.clip(rs[idx] * 100, 0, rmax * 100).astype(np.int64)
    return out


def rebin_depth(d2, off_deg, inc_deg, n, rmax_cm):
    """depth_obstacle.Obstacles output (n bins of inc_deg from off_deg) -> 72 x 5 deg.
    An obstacle (< CLEAR) wins; CLEAR requires all constituent sub-bins to be CLEAR (no UNKNOWN leakage)."""
    out = np.full(NB, UNKNOWN, np.int64)
    if n <= 0:
        return out
    v = np.asarray(d2[:n], np.int64)
    n_eff = len(v)
    if n_eff <= 0:
        return out
    b = np.floor(((off_deg + np.arange(n_eff, dtype=np.float64) * inc_deg) % 360.0) / INC + 0.5).astype(np.int64) % NB
    n_sub = np.bincount(b, minlength=NB)
    is_unk = (v == UNKNOWN)
    is_clr = (~is_unk) & (v > rmax_cm)
    is_obs = (~is_unk) & (~is_clr)
    n_unk = np.bincount(b[is_unk], minlength=NB) if is_unk.any() else np.zeros(NB, np.int64)
    n_clr = np.bincount(b[is_clr], minlength=NB) if is_clr.any() else np.zeros(NB, np.int64)
    if is_obs.any():
        np.minimum.at(out, b[is_obs], v[is_obs])
    min_sub = 1 if inc_deg >= INC - 1e-6 else max(2, int(INC // inc_deg))
    out[(out == UNKNOWN) & (n_sub >= min_sub) & (n_unk == 0) & (n_clr > 0)] = CLEAR
    return out


def persist_depth(curr, prev, dyaw_deg=0.0):
    """Require an obstacle in a bin for 2 consecutive depth frames (yaw-compensated); reject 1-frame spikes/clears."""
    if prev is None:
        return np.where(curr < CLEAR, UNKNOWN, curr)
    shift = int(round(float(dyaw_deg) / INC)) if math.isfinite(dyaw_deg) else 0
    if shift != 0:
        prev = np.roll(prev, -shift)
    out = curr.copy()
    obs_c = curr < CLEAR
    obs_p = prev < CLEAR
    both = obs_c & obs_p
    out[both] = np.maximum(curr[both], prev[both])
    one = obs_c & (~obs_p)
    out[one] = np.where(prev[one] == CLEAR, UNKNOWN, prev[one])
    clr_after_obs = (curr == CLEAR) & obs_p
    out[clr_after_obs] = UNKNOWN
    return out


def persist_lidar_close(curr, prev, dyaw_deg=0.0, close_cm=85, margin_cm=35):
    """Block 1-scan close (< close_cm) lidar self-hit spikes while keeping 0-lag response on real walls.
    Any bin jumping from >= close_cm + margin_cm (or CLEAR/UNKNOWN) to < close_cm in one scan is held
    at the previous value (or UNKNOWN if no previous scan) until a 2nd consecutive scan confirms it
    within +-1 yaw-compensated bin (log32 CP#7 180-deg 47 cm single-scan rear self-hit fix)."""
    out = curr.copy()
    near_c = (curr >= 0) & (curr < int(close_cm))
    if not near_c.any():
        return out
    if prev is None:
        out[near_c] = UNKNOWN
        return out
    shift = int(round(float(dyaw_deg) / INC)) if math.isfinite(dyaw_deg) else 0
    p = np.roll(prev, -shift) if shift != 0 else prev
    # Minimum across yaw-compensated +-1 adjacent bin (tolerates +-5 deg yaw jitter)
    p_valid = np.where((p >= 0) & (p < CLEAR), p, CLEAR)
    p_nbr = np.minimum(p_valid, np.minimum(np.roll(p_valid, 1), np.roll(p_valid, -1)))
    unconfirmed = near_c & (p_nbr >= int(close_cm) + int(margin_cm))
    if unconfirmed.any():
        out[unconfirmed] = np.where(p[unconfirmed] < CLEAR, p[unconfirmed], UNKNOWN)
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
        self.mem = [float(UNKNOWN)] * NB
        self.ts = [-1e9] * NB
        self.last_yaw = None
        self.yaw_accum_deg = 0.0
        self.last_t = None
        self._last_mono = None

    def update(self, obs_u16, yaw_rad, t):
        obs_l = obs_u16.tolist() if hasattr(obs_u16, "tolist") else obs_u16
        n_obs = len(obs_l)
        max_cm = self.max_cm
        max_p1 = int(max_cm + 1.0)
        unk = float(UNKNOWN)
        unk_thr = unk - 0.5
        if self.hold_s <= 0.0 and self.alpha >= 1.0:
            out = [UNKNOWN] * NB
            lim = NB if n_obs >= NB else n_obs
            for i in range(lim):
                ov = float(obs_l[i])
                if math.isfinite(ov) and 0.0 <= ov < unk_thr:
                    rv = int(round(ov))
                    out[i] = 0 if rv < 0 else (max_p1 if rv > max_p1 else rv)
            return np.array(out, dtype=np.uint16)

        m = self.mem
        ts = self.ts
        yaw_ok = yaw_rad is not None and math.isfinite(yaw_rad)
        if self.last_yaw is not None and yaw_ok:
            yaw_f = float(yaw_rad)
            dyaw = math.degrees(math.atan2(math.sin(yaw_f - self.last_yaw), math.cos(yaw_f - self.last_yaw)))
            self.yaw_accum_deg += dyaw
            shift = int(round(self.yaw_accum_deg / INC))
            if shift != 0:
                s = shift % NB
                m = m[s:] + m[:s]
                ts = ts[s:] + ts[:s]
                self.mem = m
                self.ts = ts
                self.yaw_accum_deg -= shift * INC
        if yaw_ok:
            self.last_yaw = float(yaw_rad)
        if t is not None and math.isfinite(t):
            t_val = float(t)
            if self.last_t is not None and t_val < self.last_t:
                if t_val < self.last_t - 0.5:
                    # Large backward clock jump (e.g., Jetson clock sync while running): rebase held
                    # timestamps so hold_exp = (t_val - self.ts) >= hold_s never freezes obstacles.
                    for i in range(NB):
                        ts[i] = t_val
                else:
                    # Small backward clock step/slew: shift held timestamps back by the same delta so
                    # repeated small steps never leave self.ts arbitrarily far in the future.
                    d_b = t_val - self.last_t
                    for i in range(NB):
                        nt = ts[i] + d_b
                        ts[i] = nt if nt < t_val else t_val
                dt = 0.0
            else:
                dt = max(0.0, min(t_val - self.last_t, 0.5)) if self.last_t is not None else 0.0
            self.last_t = t_val
            self._last_mono = None
        else:
            now_m = time.monotonic()
            dt = max(0.0, min(now_m - self._last_mono, 0.5)) if self._last_mono is not None else 0.0
            self._last_mono = now_m
            t_val = (self.last_t + dt) if self.last_t is not None else 0.0
            self.last_t = t_val

        alpha = self.alpha
        oma = 1.0 - alpha
        hold_s = self.hold_s
        snap_cm = self.snap_cm
        step_rel = self.release_cms * dt
        out = [UNKNOWN] * NB
        for i in range(NB):
            ov = float(obs_l[i]) if i < n_obs else unk
            mv = m[i]
            if not math.isfinite(ov) or ov < 0.0 or ov >= unk_thr:
                # Unknown observation: clear immediately if mem > max_cm, else release linearly once hold_s expired
                if mv > max_cm:
                    mv = unk
                    m[i] = unk
                elif (t_val - ts[i]) >= hold_s:
                    nxt = mv + step_rel
                    mv = unk if nxt > max_cm else nxt
                    m[i] = mv
            else:
                # Known observation: fast attack / EMA tracking / delayed smooth release
                if mv >= unk_thr or (mv > max_cm and ov <= max_cm) or ov < (mv - snap_cm):
                    mv = ov
                    m[i] = mv
                    ts[i] = t_val
                elif ov <= max_cm and abs(ov - mv) <= snap_cm:
                    mv = alpha * ov + oma * mv
                    m[i] = mv
                    ts[i] = t_val
                elif (t_val - ts[i]) >= hold_s:
                    nxt = mv + step_rel
                    mv = ov if ov < nxt else nxt
                    m[i] = mv
            if mv < unk_thr:
                rv = int(round(mv))
                out[i] = 0 if rv < 0 else (max_p1 if rv > max_p1 else rv)
        return np.array(out, dtype=np.uint16)


def write_state(path, st, bins, lidar_ok, depth_ok, max_cm=800):
    """Small JSON for bench_ctl.py (5 Hz); never let a full disk or a race stop the obstacle feed."""
    now = time.time()
    now_m = time.monotonic()
    win = min(2.0, max(now_m - st["t0"], 0.2))
    for k in ("h_state", "h_lidar", "h_depth_in", "h_depth"):
        dq = st[k]
        while dq and now_m - dq[0] > 2.0:
            dq.popleft()
    gaps = st.get("h_gaps")
    if gaps is not None:
        while gaps and now_m - gaps[0][0] > 10.0:
            gaps.popleft()
        max_gap_ms = round(max((g[1] for g in gaps), default=0.0) * 1e3, 1)
    else:
        max_gap_ms = None
    bins_i = [int(v) for v in bins]
    min_cm = None
    min_deg = None
    for idx, val in enumerate(bins_i):
        if 0 < val <= max_cm and (min_cm is None or val < min_cm):
            min_cm = val
            min_deg = int(round(idx * INC))
    o = {"t": now, "bins": bins_i, "inc_deg": INC, "lidar": lidar_ok, "depth": depth_ok,
         "min_cm": min_cm, "min_deg": min_deg, "max_gap_ms": max_gap_ms,
         "rate_hz": round(len(st["h_state"]) / win, 1),
         "lidar_hz": round(len(st["h_lidar"]) / win, 1),
         "depth_in_hz": round(len(st["h_depth_in"]) / win, 1),
         "depth_hz": round(len(st["h_depth"]) / win, 1)}
    if st["prev_b64"] is not None:
        o["depth_img"], o["depth_w"], o["depth_h"] = st["prev_b64"]
        if st.get("depth_stamp") is not None:
            o["depth_stamp"] = st["depth_stamp"]  # original frame time, even if a preview is reused
    try:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = "%s.%d.tmp" % (path, os.getpid())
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
    ap.add_argument("--lidar-rmin", type=float, default=None,
                    help="m, min lidar obstacle range (drone 0.50 clears T810 arm/mast/prop self-hits; --sim 0.15)")
    ap.add_argument("--lidar-persist", type=int, default=2,
                    help="consecutive lidar scans to confirm sudden < 0.85 m hits (<=1 disables; log32 CP#7 fix)")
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
    ap.add_argument("--floor-margin", type=float, default=0.25,
                    help="m, ignore depth points within this height above the floor")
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
    ap.add_argument("--poll-hz", type=float, default=25.0,
                    help="Hz, take attitude / local position from a timer, not per message (0 = off; not in --sim)")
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
    if a.lidar_rmin is None:
        a.lidar_rmin = 0.15 if a.sim else 0.50

    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Image, LaserScan
    from px4_msgs.msg import ObstacleDistance, VehicleAttitude, VehicleLocalPosition
    from px4_cdr import AttitudeParser, LocalPositionParser, PolledSubs

    rclpy.init()
    node = rclpy.create_node("obstacle_px4", parameter_overrides=[Parameter("use_sim_time", value=a.sim)])
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = node.create_publisher(ObstacleDistance, "/fmu/in/obstacle_distance", qos)
    poll = PolledSubs(node) if (a.poll_hz > 0 and not a.sim) else None
    # the poll rate is the decimation when polling (the newest message per drain)
    dec_att, dec_lpos = (0.0, 0.0) if poll is not None else (0.04, 0.05)
    att_parser = AttitudeParser(VehicleAttitude)
    lpos_parser = LocalPositionParser(VehicleLocalPosition)
    st = {"roll": 0.0, "pitch": 0.0, "yaw": None, "hagl": 1.0, "lidar": None, "prev_lidar": None,
          "prev_lidar_yaw": None, "t_lidar": -1e9, "depth": None,
          "prev_depth": None, "prev_depth_yaw": None, "t_depth": -1e9, "t_pub": -1e9, "n": 0,
          "off_us": 0 if not a.sim else None, "off_n": 0, "off_max": -1e18,
          "t_att_w": -1e9, "t_lpos_w": -1e9,
          "t_state": -1e9, "t_prev": -1e9, "prev_b64": None, "last_bins": None, "t0": time.monotonic(),
          "last_pub_m": None,
          "h_state": collections.deque(maxlen=400), "h_lidar": collections.deque(maxlen=400),
          "h_depth_in": collections.deque(maxlen=400), "h_depth": collections.deque(maxlen=400),
          "h_gaps": collections.deque(maxlen=400)}
    filt = ObstacleFilter(max_cm=800, alpha=a.obs_alpha, hold_s=a.obs_hold,
                          release_cms=a.obs_release * 100.0) if (a.obs_hold > 0.0 or a.obs_alpha < 1.0) else None
    if not a.no_depth:
        from depth_obstacle import Obstacles, parse_image

    def now_s():
        return node.get_clock().now().nanoseconds * 1e-9

    def on_att(raw):
        # Raw CDR + 25 Hz decimation: avoids ~99 Hz full Python deserialization on the Nano
        w_now = time.monotonic()
        if not (a.sim and st["off_n"] < 100) and w_now - st["t_att_w"] < dec_att:
            return
        try:
            ts, _tss, w, x, y, z = att_parser.unpack(raw)
        except (ValueError, IndexError, Exception):
            return
        if not (math.isfinite(w) and math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return
        n2 = w * w + x * x + y * y + z * z
        if n2 < 1e-12:
            return
        inv_n = 1.0 / math.sqrt(n2)
        w, x, y, z = w * inv_n, x * inv_n, y * inv_n, z * inv_n
        st["t_att_w"] = w_now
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
        if w_now - st["t_lpos_w"] < dec_lpos:
            return
        try:
            tup = lpos_parser.unpack(raw)
        except (ValueError, IndexError, Exception):
            return
        st["t_lpos_w"] = w_now
        if tup[15] and math.isfinite(tup[16]) and tup[16] >= 0.0:
            st["hagl"] = tup[16]

    def on_scan(m):
        st["h_lidar"].append(time.monotonic())
        t = now_s()
        if t < st["t_lidar"] or t - st["t_lidar"] > 0.6:
            st["prev_lidar"] = None
            st["prev_lidar_yaw"] = None
        # FRD roll/pitch -> FLU for the levelling: roll same sign, pitch opposite (nose up positive in FLU y)
        raw_lid = lidar_bins(m.ranges, m.angle_min, m.angle_increment, st["roll"], -st["pitch"],
                             st["hagl"], math.radians(a.lidar_yaw), a.lidar_z, rmin=a.lidar_rmin,
                             floor_margin=a.floor_margin, kth=a.lidar_kth)
        dyaw_deg = 0.0
        if st["yaw"] is not None and st["prev_lidar_yaw"] is not None:
            dy = st["yaw"] - st["prev_lidar_yaw"]
            dyaw_deg = math.degrees(math.atan2(math.sin(dy), math.cos(dy)))
        st["lidar"] = persist_lidar_close(raw_lid, st["prev_lidar"], dyaw_deg) if a.lidar_persist > 1 else raw_lid
        st["prev_lidar"] = raw_lid
        st["prev_lidar_yaw"] = st["yaw"]
        st["t_lidar"] = t
        publish()

    def on_depth(raw):
        st["h_depth_in"].append(time.monotonic())
        t = now_s()
        if t < st["t_depth"]:
            # Backward clock jump: rebase depth gating & drop stale pre-jump persistence buffer
            st["t_depth"] = -1e9
            st["depth"] = None
            st["prev_depth"] = None
            st["prev_depth_yaw"] = None
        if t < st["t_prev"]:
            st["t_prev"] = -1e9
        want_proc = (t - st["t_depth"] >= 1.0 / a.depth_rate)
        want_prev = bool(a.state_file and t - st["t_prev"] >= 0.10)
        if not want_proc and not want_prev:
            return
        try:
            _stamp, h, w, enc, data = parse_image(raw)
            if h <= 0 or w <= 0:
                return
            if enc == "32FC1":
                d = data.view(np.float32).reshape(h, w)
                du = np.where(np.isfinite(d) & (d > 0.0), np.minimum(d * 1000.0, 65535.0), 0.0).astype(np.uint16)
            elif enc == "16UC1":
                du = data.view(np.uint16).reshape(h, w)
            else:
                return
        except (ValueError, IndexError, TypeError, Exception):
            return
        if want_prev:
            st["t_prev"] = t
            st["depth_stamp"] = _stamp
            sy, sx = max(1, h // 60), max(1, w // 80)
            small = np.minimum(du[::sy, ::sx][:60, :80].astype(np.uint32) // 25, 255).astype(np.uint8)
            st["prev_b64"] = (base64.b64encode(small.tobytes()).decode(), small.shape[1], small.shape[0])
        if not want_proc:
            return
        if st.get("ob") is None or st.get("ob_shape") != (h, w):
            # --fx is for 640 x 480; other sizes scale it (the sim's 424 x 240 at 87 deg: fx 223)
            fx = a.fx * w / 640.0 if not a.sim else (w / 2.0) / math.tan(math.radians(43.5))
            st["ob"] = Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h,
                                 step=max(1, w // 160), rmin=a.depth_rmin, above=a.above,
                                 floor_margin=a.floor_margin, kth=a.depth_kth, min_pts=a.depth_min_pts,
                                 mount_pitch_deg=a.cam_pitch, cam_dz=a.cam_z)
            st["ob_shape"] = (h, w)
            st["prev_depth"] = None
        ob = st["ob"]
        d2 = ob.distances(du, st["roll"], st["pitch"], st["hagl"])
        raw_bins = rebin_depth(d2, ob.off, ob.inc, ob.n, int(ob.rmax * 100))
        dyaw_deg = 0.0
        if st["yaw"] is not None and st["prev_depth_yaw"] is not None:
            dy = st["yaw"] - st["prev_depth_yaw"]
            dyaw_deg = math.degrees(math.atan2(math.sin(dy), math.cos(dy)))
        if t - st["t_depth"] > 1.0:
            st["prev_depth"] = None
        st["depth"] = persist_depth(raw_bins, st["prev_depth"], dyaw_deg) if a.depth_persist > 1 else raw_bins
        st["prev_depth"] = raw_bins
        st["prev_depth_yaw"] = st["yaw"]
        st["t_depth"] = t
        st["h_depth"].append(time.monotonic())
        publish()

    def publish():
        if st["off_us"] is None:
            return
        t = now_s()
        if t < st["t_pub"]:
            # Backward wall-clock jump: reset publish gate so obstacle stream never deadlocks
            st["t_pub"] = -1e9
        if t - st["t_pub"] < 1.0 / a.rate:
            return
        lid = st["lidar"] if 0.0 <= t - st["t_lidar"] < 0.5 else None
        dep = st["depth"] if 0.0 <= t - st["t_depth"] < 0.5 else None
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
        first = st["last_bins"] is None
        w_now = time.monotonic()
        if st["last_pub_m"] is not None:
            st["h_gaps"].append((w_now, max(0.0, w_now - st["last_pub_m"])))
        st["last_pub_m"] = w_now
        st["t_pub"] = t
        st["n"] += 1
        st["h_state"].append(w_now)
        st["last_bins"] = msg.distances
        if a.state_file and (first or w_now - st["t_state"] >= 0.09):
            st["t_state"] = w_now
            write_state(a.state_file, st, msg.distances, lid is not None, dep is not None)

    if poll is not None:
        poll.subscribe(VehicleAttitude, "/fmu/out/vehicle_attitude", on_att, qos, raw=True, keep_all=False)
        for name in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
            poll.subscribe(VehicleLocalPosition, name, on_lpos, qos, raw=True, keep_all=False)
        node.create_timer(1.0 / a.poll_hz, poll.drain)
    else:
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

    def on_state_timer():
        if st["last_bins"] is None:
            return
        t = now_s()
        w_now = time.monotonic()
        if not (0.0 <= t - st["t_pub"] < 1.0) or w_now - st["t_state"] < 0.08:
            return
        st["t_state"] = w_now
        write_state(a.state_file, st, st["last_bins"],
                    0.0 <= t - st["t_lidar"] < 0.5, 0.0 <= t - st["t_depth"] < 0.5)

    from rclpy.clock import Clock, ClockType
    node.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    if a.state_file:
        node.create_timer(0.1, on_state_timer, clock=Clock(clock_type=ClockType.STEADY_TIME))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if poll is not None:
            poll.close()
        node.destroy_node()


if __name__ == "__main__":
    sys.exit(main())
