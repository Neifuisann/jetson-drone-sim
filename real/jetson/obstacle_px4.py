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
          Since 2026-12-19 the two frames must also agree on the range (+-max(30 cm, 25 %)), else the bin is
          unknown and the lidar decides: sess257 was held at x = -5.8 m facing a sunlit doorway by depth bins
          jumping 83 / 152 / 283 cm frame to frame while the lidar saw 10 m ahead.
  --lidar-pair 0.15  two neighbouring beams within 0.15 m of each other count as an object, whatever is behind them. With the 3rd-nearest beam alone
          a 5 cm post in front of a wall was the wall until under 0.5 m, beside and behind the drone where the depth camera does not look
          (2026-12-24, not flown). 0 = off.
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
          A bin nobody measures any more keeps its last value for the hold (0.35 s when it was clear: two lidar turns, one lost packet
          blanks 5-6 bins for a turn), then it is unknown. Until 2026-12-24 it counted up to 8 m instead, and with a dead lidar the drone
          flew on into the wall. A lidar silent for 0.5 s makes its bins unknown at once.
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
_RB_CACHE = {}


def lidar_bins(ranges, a0, da, roll, pitch, hagl, yaw_off=0.0, mount_z=0.07, rmin=0.15, rmax=8.0,
               floor_margin=0.15, kth=2, pair_m=0.0):
    """LaserScan ranges -> 72 uint16 cm, bin 0 ahead, clockwise positive. kth nearest echo per bin.

    pair_m > 0: two neighbouring beams within pair_m of each other are an object too, even with a wall behind them (a thin post fills
    one or two beams of a 5 deg bin, and the kth nearest is then the wall). It only ever makes a bin nearer."""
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
            if pair_m > 0.0 and n > 1:
                q = np.full(n, np.inf)
                q[np.flatnonzero(echo)[keep]] = np.hypot(xe[keep], ye[keep])
                with np.errstate(invalid="ignore"):         # inf - inf = nan = not a pair
                    near = np.abs(np.diff(q)) <= pair_m
                    ends = bool(abs(n * abs(da) - 2.0 * math.pi) < 1.5 * abs(da) and abs(q[0] - q[-1]) <= pair_m)
                two = np.zeros(n, bool)
                two[1:] |= near
                two[:-1] |= near
                two[0] |= ends
                two[-1] |= ends
                if two.any():
                    np.minimum.at(out, b[two], np.clip(q[two] * 100, 0, rmax * 100).astype(np.int64))
    return out


def level_scan(ranges, a0, da, roll, pitch, hagl, yaw_off=0.0, mount_z=0.17, rmin=0.5, floor_margin=0.25):
    """LaserScan -> (angle clockwise from the nose 0..2 pi, range) for people_track.py. NaN = not measured: a lost packet, the drone's
    own arms (nearer than rmin) or the floor. roll, pitch as for lidar_bins."""
    r = np.array(ranges, np.float64)
    a = a0 + da * np.arange(r.size) + yaw_off
    echo = np.isfinite(r) & (r > 0.0)
    f = np.where(echo, r, 0.0)
    z = -math.sin(pitch) * f * np.cos(a) + math.cos(pitch) * math.sin(roll) * f * np.sin(a)
    r[echo & ((f < rmin) | (z + hagl + mount_z <= floor_margin))] = np.nan
    return (-a) % (2.0 * math.pi), r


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
    key = (float(off_deg), float(inc_deg), n_eff)
    if key not in _RB_CACHE:                # which bin each one falls in only depends on the camera's field of view
        if len(_RB_CACHE) >= _LB_CACHE_MAX:
            _RB_CACHE.clear()
        b = np.floor(((off_deg + np.arange(n_eff, dtype=np.float64) * inc_deg) % 360.0) / INC + 0.5).astype(np.int64) % NB
        _RB_CACHE[key] = (b, np.bincount(b, minlength=NB))
    b, n_sub = _RB_CACHE[key]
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


def _cluster_widths(bins, clear_val=CLEAR, agree_cm=35, agree_frac=0.25):
    """Contiguous circular run length of range-consistent obstacle bins per 5-deg bin (length NB)."""
    n = len(bins)
    w = np.zeros(n, dtype=np.int32)
    vals = [int(v) for v in (bins.tolist() if hasattr(bins, "tolist") else bins)]     # lists: read one by one below
    is_obs = [0 < v < clear_val for v in vals]
    if not any(is_obs):
        return w
    # Adjacency between i and (i+1)%n when both are obstacles with mutually agreeing range
    adj = [False] * n
    for i in range(n):
        j = (i + 1) % n
        if is_obs[i] and is_obs[j]:
            mn = vals[i] if vals[i] < vals[j] else vals[j]
            tol = max(int(agree_cm), int(float(agree_frac) * float(mn)))
            if abs(vals[i] - vals[j]) <= tol:
                adj[i] = True
    if all(adj):
        w[:] = n
        return w
    # Find a break point so circular wrap-around is handled cleanly in one linear pass
    start_idx = 0
    for i in range(n):
        if not adj[(i - 1) % n]:
            start_idx = i
            break
    i = 0
    while i < n:
        idx = (start_idx + i) % n
        if not is_obs[idx]:
            i += 1
            continue
        run = 1
        while run < n and adj[(start_idx + i + run - 1) % n]:
            run += 1
        for k in range(run):
            w[(start_idx + i + k) % n] = run
        i += run
    return w


class DepthDoorwayGuard(object):
    """Sunlit-doorway repeating-texture harmonic-lock & ego-motion guard (Flight #8 sess257 fix).

    Marks a persisted depth obstacle bin UNKNOWN (so 2D lidar decides in merge()) ONLY when BOTH
    in_harm (0.70 <= d <= 3.20 m; never erases < 0.70 m) AND lid_clr (co-located 2D lidar confirms
    clear >= 7.0 m; never suppresses obstacles when lidar is None or also sees an obstacle), AND:
      (a) Narrow isolated spike (cw <= 2 bins) with high recent temporal jump variance
          (>= 3 jumps > 0.40 m in last 1.5 s) that is NOT steady for the last 3 consecutive frames
          within +-0.20 m (sub-bin yaw sway from k+-1 and single-frame dropout recoveries at the
          same range do not count as jumps, preserving real thin vertical poles), OR
      (b) Isolated thin horizontal strip (cw <= 2 bins AND vert_cont == False; wide horizontal
          tabletops with cw >= 3 are NEVER erased solely for vert_cont == False), OR
          ego-motion range-rate residual failure (r_obs stays frozen while drone advances >= 0.35 m
          at v_toward >= 0.25 m/s; decays with tau=1.5 s below 0.25 m/s so hover EKF bias never
          erases obstacles), OR wide (cw >= 3) multi-band harmonic oscillation (>= 3 jumps with
          >= 2 large swings > 0.60 m and NOT steady for the last 3 consecutive frames).

    Real thin vertical poles, thin-edge 0.60 m tabletops, and wide sub-lidar tables pass through
    100% untouched while sunlit-doorway harmonic locks are cleanly rejected.
    """

    def __init__(self, jump_cm=40, jump_win_s=1.5, min_jumps=3, narrow_max_bins=2,
                 harmonic_lo_cm=70, harmonic_hi_cm=320, lidar_clear_cm=700,
                 ego_min_adv_m=0.35, ego_res_m=0.25, ego_close_frac=0.35,
                 wide_jump_cm=60, steady_cm=20, steady_frames=3,
                 ego_min_speed_mps=0.25, ego_decay_tau_s=1.5):
        self.jump_cm = int(jump_cm)
        self.wide_jump_cm = int(wide_jump_cm)
        self.jump_win_s = float(jump_win_s)
        self.min_jumps = int(min_jumps)
        self.narrow_max_bins = int(narrow_max_bins)
        self.steady_cm = int(steady_cm)
        self.steady_frames = int(steady_frames)
        self.harmonic_lo_cm = int(harmonic_lo_cm)
        self.harmonic_hi_cm = int(harmonic_hi_cm)
        self.lidar_clear_cm = int(lidar_clear_cm)
        self.ego_min_adv_m = float(ego_min_adv_m)
        self.ego_res_m = float(ego_res_m)
        self.ego_close_frac = float(ego_close_frac)
        self.ego_min_speed_mps = float(ego_min_speed_mps)
        self.ego_decay_tau_s = float(ego_decay_tau_s)
        self.reset()

    def reset(self):
        self.prev_raw = [UNKNOWN] * NB
        self.jump_ts = [collections.deque() for _ in range(NB)]  # (t_val, delta_cm, is_drop)
        self.last_harm = [None] * NB  # (t_val, rc_cm)
        self.steady_cnt = [0] * NB
        self.ego_r0 = [None] * NB
        self.ego_adv = [0.0] * NB
        self.last_t = None
        self._sim_t = 0.0
        self._yaw_accum = 0.0
        self.last_rejected = 0

    def _roll(self, shift):
        if shift == 0:
            return
        s = shift % NB
        self.prev_raw = self.prev_raw[s:] + self.prev_raw[:s]
        self.jump_ts = self.jump_ts[s:] + self.jump_ts[:s]
        self.last_harm = self.last_harm[s:] + self.last_harm[:s]
        self.steady_cnt = self.steady_cnt[s:] + self.steady_cnt[:s]
        self.ego_r0 = self.ego_r0[s:] + self.ego_r0[:s]
        self.ego_adv = self.ego_adv[s:] + self.ego_adv[:s]

    def filter(self, raw_curr, persisted, t=None, dyaw_deg=0.0, lidar=None,
               vert_cont=None, vel_body=None):
        """Return copy of persisted (int64[NB]) with doorway harmonic phantoms marked UNKNOWN."""
        out = np.asarray(persisted, dtype=np.int64).copy()
        if len(out) != NB or raw_curr is None or len(raw_curr) != NB:
            self.last_rejected = 0
            return out
        # The loops below read every bin one by one: Python ints from a list, not numpy scalars
        raw_curr = [int(v) for v in (raw_curr.tolist() if hasattr(raw_curr, "tolist") else raw_curr)]
        out_l = out.tolist()
        if dyaw_deg is not None and math.isfinite(float(dyaw_deg)):
            self._yaw_accum += float(dyaw_deg)
            shift = int(round(self._yaw_accum / INC))
            if shift != 0:
                self._roll(shift)
                self._yaw_accum -= shift * INC
        if t is not None and math.isfinite(float(t)):
            t_val = float(t)
            if self.last_t is not None and t_val < self.last_t:
                if t_val < self.last_t - 0.5:
                    for k in range(NB):
                        self.jump_ts[k].clear()
                        self.last_harm[k] = None
                        self.steady_cnt[k] = 0
                        self.ego_r0[k] = None
                        self.ego_adv[k] = 0.0
                dt = 0.0
            else:
                dt = max(0.0, min(t_val - self.last_t, 1.5)) if self.last_t is not None else 0.0
            self.last_t = t_val
        else:
            dt = 0.13
            self._sim_t += dt
            t_val = self._sim_t
            self.last_t = t_val

        # 1. Update per-bin temporal jump history on raw depth measurements (with sub-bin yaw sway,
        #    single-frame same-range dropout recovery, and 3-frame steady-clearance protections).
        prev_snap = list(self.prev_raw)
        cutoff = t_val - self.jump_win_s
        for k in range(NB):
            dq = self.jump_ts[k]
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            lh = self.last_harm[k]
            if lh is not None and lh[0] < cutoff:
                self.last_harm[k] = None
                lh = None
            rc = raw_curr[k]
            rp = prev_snap[k]
            if rc != UNKNOWN:
                c_obs = (0 < rc < CLEAR)
                p_obs = (0 < rp < CLEAR)
                c_harm = (self.harmonic_lo_cm <= rc <= self.harmonic_hi_cm)
                p_harm = (self.harmonic_lo_cm <= rp <= self.harmonic_hi_cm)
                if c_obs and p_obs and abs(rc - rp) <= self.steady_cm:
                    self.steady_cnt[k] = min(self.steady_cnt[k] + 1, 100)
                elif c_obs:
                    self.steady_cnt[k] = 1
                else:
                    self.steady_cnt[k] = 0
                if self.steady_cnt[k] >= self.steady_frames:
                    dq.clear()
                # Sub-bin yaw sway check: on harmonic<->background/CLEAR edge transitions, skip
                # counting a jump if an adjacent bin (k-1 or k+1) held a matching range in prev frame.
                nbr_match = False
                if c_obs and not (c_harm and p_harm):
                    for d_n in (-1, 1):
                        rn = prev_snap[(k + d_n) % NB]
                        if 0 < rn < CLEAR and abs(rn - rc) <= self.jump_cm:
                            nbr_match = True
                            break
                if rp != UNKNOWN and not nbr_match:
                    if c_obs and p_obs:
                        delta = abs(rc - rp)
                        if delta > self.jump_cm:
                            # Single-frame dropout to background (> harmonic_hi_cm) returning to the
                            # same physical range as last_harm is a pole/edge recovery, not harmonic hopping.
                            if c_harm and (not p_harm) and lh is not None and abs(rc - lh[1]) <= self.jump_cm:
                                if dq and dq[-1][2]:
                                    dq.pop()
                            else:
                                dq.append((t_val, delta, bool(p_harm and (not c_harm))))
                    elif c_harm and rp == CLEAR:
                        if lh is not None and abs(rc - lh[1]) <= self.jump_cm:
                            if dq and dq[-1][2]:
                                dq.pop()
                        else:
                            dq.append((t_val, max(self.wide_jump_cm + 1, 200), False))
                    elif p_harm and rc == CLEAR:
                        # If adjacent bin now holds the obstacle range (pole yaw sway in open room), do not count.
                        swayed_out = False
                        for d_n in (-1, 1):
                            rn_c = raw_curr[(k + d_n) % NB]
                            if 0 < rn_c < CLEAR and abs(rn_c - rp) <= self.jump_cm:
                                swayed_out = True
                                break
                        if not swayed_out:
                            dq.append((t_val, max(self.wide_jump_cm + 1, 200), True))
                if c_harm:
                    self.last_harm[k] = (t_val, rc)
                self.prev_raw[k] = rc

        # 2. Update ego-compensated range-rate tracker for bins locked in 0.70-3.20 m
        #    Gated on meaningful closing speed (v_toward >= 0.25 m/s) with exponential decay (tau = 1.5 s)
        #    below threshold so stationary hover EKF velocity bias never erases real obstacles.
        vx_b = vy_b = None
        if vel_body is not None and len(vel_body) >= 2 and dt > 0.0:
            vx_f, vy_f = float(vel_body[0]), float(vel_body[1])
            if math.isfinite(vx_f) and math.isfinite(vy_f):
                vx_b, vy_b = vx_f, vy_f
        decay = math.exp(-dt / self.ego_decay_tau_s) if (dt > 0.0 and self.ego_decay_tau_s > 0.0) else 1.0
        for k in range(NB):
            rv = out_l[k]
            rc = raw_curr[k]
            fresh_harm = (self.harmonic_lo_cm <= rc <= self.harmonic_hi_cm)
            if not (self.harmonic_lo_cm <= rv <= self.harmonic_hi_cm):
                if fresh_harm:
                    rv = rc
                else:
                    self.ego_r0[k] = None
                    self.ego_adv[k] = 0.0
                    continue
            r_m = rv * 0.01
            if self.ego_r0[k] is None:
                self.ego_r0[k] = r_m
                self.ego_adv[k] = 0.0
            elif vx_b is not None and fresh_harm:
                ang = math.radians(k * INC)
                v_toward = vx_b * math.cos(ang) + vy_b * math.sin(ang)
                if v_toward >= self.ego_min_speed_mps:
                    self.ego_adv[k] += v_toward * dt
                else:
                    self.ego_adv[k] *= decay
                    if v_toward < -0.15 or self.ego_adv[k] < 0.02:
                        self.ego_r0[k] = r_m
                        self.ego_adv[k] = 0.0
            elif dt > 0.0:
                self.ego_adv[k] *= decay
                if self.ego_adv[k] < 0.02:
                    self.ego_r0[k] = r_m
                    self.ego_adv[k] = 0.0

        # 3. Evaluate narrow-spike variance (a) and lidar cross-check + continuity/ego-motion/wide-osc (b)
        cluster_w = None        # worked out for the first bin that needs it; no bin has been changed before that
        has_lid = (lidar is not None and len(lidar) == NB)
        has_vc = (vert_cont is not None and len(vert_cont) == NB)
        n_rej = 0
        for k in range(NB):
            rv = out_l[k]
            if not (0 < rv < CLEAR):
                continue
            in_harm = (self.harmonic_lo_cm <= rv <= self.harmonic_hi_cm)
            lid_clr = bool(has_lid and self.lidar_clear_cm <= int(lidar[k]) < UNKNOWN)
            if not (in_harm and lid_clr):
                continue
            dq = self.jump_ts[k]
            n_jumps = len(dq)
            n_large = sum(1 for item in dq if item[1] > self.wide_jump_cm)
            is_steady = (self.steady_cnt[k] >= self.steady_frames)
            if cluster_w is None:
                cluster_w = _cluster_widths(out_l)
            cw = int(cluster_w[k])
            ego_fail = False
            if self.ego_r0[k] is not None and self.ego_adv[k] >= self.ego_min_adv_m:
                r_m = rv * 0.01
                actual_close = self.ego_r0[k] - r_m
                res_m = (r_m - self.ego_r0[k]) + self.ego_adv[k]
                if actual_close < self.ego_close_frac * self.ego_adv[k] and res_m >= self.ego_res_m:
                    ego_fail = True
            rej_a = bool(cw <= self.narrow_max_bins and n_jumps >= self.min_jumps and not is_steady)
            vc_fail = bool(cw <= self.narrow_max_bins and has_vc and not bool(vert_cont[k]))
            wide_harm = bool(cw > self.narrow_max_bins and n_jumps >= self.min_jumps
                             and n_large >= 2 and not is_steady)
            rej_b = bool(vc_fail or ego_fail or wide_harm)
            if rej_a or rej_b:
                out[k] = UNKNOWN
                n_rej += 1
        self.last_rejected = n_rej
        return out


def persist_depth(curr, prev, dyaw_deg=0.0, agree_cm=30, agree_frac=0.25,
                  guard=None, t=None, lidar=None, vert_cont=None,
                  vel_body=None, doorway_guard=True):
    """Require an obstacle in a bin for 2 consecutive depth frames (yaw-compensated) AT THE SAME RANGE;
    reject 1-frame spikes/clears, plus optional sunlit-doorway harmonic-lock guard (DepthDoorwayGuard).

    Range agreement (2026-12-19, sess257): facing a sunlit doorway the D430 gave a different near value in
    the same bin every frame (83 -> 152 -> 283 cm while the lidar saw 10 m), and "obstacle in both frames"
    confirmed them, so PX4 held the drone at x = -5.8 m on full stick. A real obstacle keeps its range
    between frames 0.13 s apart (1 m/s -> 13 cm), so both ranges must agree within
    max(agree_cm, agree_frac * nearer); disagreeing bins become UNKNOWN, which lets the lidar's value through
    in merge() (UNKNOWN never reads as clear)."""
    if prev is None:
        out = np.where(curr < CLEAR, UNKNOWN, curr)
        if guard is not None and doorway_guard:
            out = guard.filter(curr, out, t=t, dyaw_deg=dyaw_deg, lidar=lidar,
                               vert_cont=vert_cont, vel_body=vel_body)
        return out
    shift = int(round(float(dyaw_deg) / INC)) if math.isfinite(dyaw_deg) else 0
    if shift != 0:
        prev = np.roll(prev, -shift)
    out = curr.copy()
    obs_c = curr < CLEAR
    obs_p = prev < CLEAR
    both = obs_c & obs_p
    if both.any():
        c, p = curr[both], prev[both]
        tol = np.maximum(int(agree_cm), (float(agree_frac) * np.minimum(c, p)).astype(np.int64))
        out[both] = np.where(np.abs(c - p) <= tol, np.maximum(c, p), UNKNOWN)
    one = obs_c & (~obs_p)
    out[one] = np.where(prev[one] == CLEAR, UNKNOWN, prev[one])
    clr_after_obs = (curr == CLEAR) & obs_p
    out[clr_after_obs] = UNKNOWN
    if guard is not None and doorway_guard:
        out = guard.filter(curr, out, t=t, dyaw_deg=dyaw_deg, lidar=lidar,
                           vert_cont=vert_cont, vel_body=vel_body)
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
    """Yaw-stabilized 72-bin asymmetric temporal filter (fast attack, EMA hold, smooth release)
    with optional ego-compensated range-rate doorway harmonic release (doorway_guard=True)."""

    def __init__(self, max_cm=800, alpha=0.45, hold_s=0.6, release_cms=250.0, snap_cm=20.0,
                 doorway_guard=True, ego_min_adv_m=0.35, ego_res_m=0.25,
                 ego_min_speed_mps=0.25, ego_decay_tau_s=1.5, clear_hold_s=0.35):
        self.max_cm = float(max_cm)
        self.alpha = float(alpha)
        self.hold_s = float(hold_s)
        self.clear_hold_s = min(float(clear_hold_s), self.hold_s)
        self.release_cms = float(release_cms)
        self.snap_cm = float(snap_cm)
        self.doorway_guard = bool(doorway_guard)
        self.ego_min_adv_m = float(ego_min_adv_m)
        self.ego_res_m = float(ego_res_m)
        self.ego_min_speed_mps = float(ego_min_speed_mps)
        self.ego_decay_tau_s = float(ego_decay_tau_s)
        self.mem = [float(UNKNOWN)] * NB
        self.ts = [-1e9] * NB
        self._ego_r0 = [None] * NB
        self._ego_adv = [0.0] * NB
        self.last_yaw = None
        self.yaw_accum_deg = 0.0
        self.last_t = None
        self._last_mono = None
        self.last_ego_released = 0

    def update(self, obs_u16, yaw_rad, t, vel_body=None, lidar_u16=None, lidar_lost=False):
        """lidar_lost: the lidar is expected but silent, so a bin the depth camera does not know is unknown at once."""
        obs_l = obs_u16.tolist() if hasattr(obs_u16, "tolist") else obs_u16
        n_obs = len(obs_l)
        max_cm = self.max_cm
        max_p1 = int(max_cm + 1.0)
        unk = float(UNKNOWN)
        unk_thr = unk - 0.5
        self.last_ego_released = 0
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
        er0 = self._ego_r0
        eadv = self._ego_adv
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
                er0 = er0[s:] + er0[:s]
                eadv = eadv[s:] + eadv[:s]
                self.mem = m
                self.ts = ts
                self._ego_r0 = er0
                self._ego_adv = eadv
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
                        er0[i] = None
                        eadv[i] = 0.0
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

        vx_b = vy_b = None
        if self.doorway_guard and vel_body is not None and len(vel_body) >= 2 and dt > 0.0:
            vx_f, vy_f = float(vel_body[0]), float(vel_body[1])
            if math.isfinite(vx_f) and math.isfinite(vy_f):
                vx_b, vy_b = vx_f, vy_f
        lid_l = (lidar_u16.tolist() if hasattr(lidar_u16, "tolist") else lidar_u16) if lidar_u16 is not None else None
        has_lid = (lid_l is not None and len(lid_l) >= NB)

        alpha = self.alpha
        oma = 1.0 - alpha
        hold_s = self.hold_s
        snap_cm = self.snap_cm
        step_rel = self.release_cms * dt
        ego_decay = math.exp(-dt / self.ego_decay_tau_s) if (dt > 0.0 and self.ego_decay_tau_s > 0.0) else 1.0
        out = [UNKNOWN] * NB
        n_ego_rel = 0
        for i in range(NB):
            ov = float(obs_l[i]) if i < n_obs else unk
            mv = m[i]
            fresh_obs = bool(math.isfinite(ov) and 0.0 <= ov < unk_thr)
            if not fresh_obs:
                # Unknown observation: the last value for a short time, then unknown. Never further than it was measured.
                if lidar_lost or (t_val - ts[i]) >= (self.clear_hold_s if mv > max_cm else hold_s):
                    mv = unk
                    m[i] = unk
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
                if mv > max_cm:
                    mv = m[i] = ov              # clear, and seen just now
                    ts[i] = t_val
            # Ego-compensated range-rate doorway guard: release frozen harmonic phantom (0.70-3.20 m)
            # immediately when co-located 2D lidar sees clear >= 7.0 m and drone advances >= 0.25 m/s
            # toward it. ONLY accumulate eadv on fresh non-UNKNOWN frames (ov < unk_thr), and decay
            # with tau = 1.5 s below 0.25 m/s so hover EKF bias or hold_s dropouts never erase tables.
            if self.doorway_guard and 70.0 <= mv <= 320.0:
                r_m = mv * 0.01
                if er0[i] is None:
                    if fresh_obs:
                        er0[i] = r_m
                        eadv[i] = 0.0
                elif fresh_obs and vx_b is not None:
                    ang = math.radians(i * INC)
                    v_toward = vx_b * math.cos(ang) + vy_b * math.sin(ang)
                    if v_toward >= self.ego_min_speed_mps:
                        eadv[i] += v_toward * dt
                        if eadv[i] >= self.ego_min_adv_m and has_lid:
                            lv = float(lid_l[i])
                            if math.isfinite(lv) and 700.0 <= lv < unk_thr:
                                actual_close = er0[i] - r_m
                                res_m = (r_m - er0[i]) + eadv[i]
                                if actual_close < 0.35 * eadv[i] and res_m >= self.ego_res_m:
                                    mv = min(lv, float(max_p1))
                                    m[i] = mv
                                    ts[i] = t_val
                                    er0[i] = None
                                    eadv[i] = 0.0
                                    n_ego_rel += 1
                    else:
                        eadv[i] *= ego_decay
                        if v_toward < -0.15 or eadv[i] < 0.02:
                            er0[i] = r_m
                            eadv[i] = 0.0
                elif dt > 0.0:
                    eadv[i] *= ego_decay
                    if eadv[i] < 0.02:
                        er0[i] = r_m if fresh_obs else None
                        eadv[i] = 0.0
            else:
                er0[i] = None
                eadv[i] = 0.0
            if mv < unk_thr:
                rv = int(round(mv))
                out[i] = 0 if rv < 0 else (max_p1 if rv > max_p1 else rv)
        self.last_ego_released = n_ego_rel
        return np.array(out, dtype=np.uint16)


def same_picture(st, du):
    """True when this depth picture is the one before: the camera or its driver hangs and repeats the last frame.

    A live D430 never does that: in 116 pairs of frames of a still desk (data_bench/depth_cap) at least 67 % of the pixels changed.
    An empty picture (all 0) is not judged here. Not for the simulator, its depth has no noise."""
    n = max(1, du.shape[1] // 40)          # 16 at 640 x 480, 4 at the 160 x 120 of /camera/depth/small: the same pixels
    s = du[::n, ::n].copy()
    old, st["depth_sample"] = st.get("depth_sample"), s
    return bool(old is not None and old.shape == s.shape and s.any() and np.array_equal(old, s))


def too_few(du, frac=0.02):
    """True for a picture with depth in under 2 % of its pixels (lens covered, dark, IR sensor dead): it sees nothing, so it is no picture.

    In 211 log lines of flights #12 and #15-#17 the fill (mean of about 1 s) was never under 14 % in the air, and 4 % at the lowest at any
    time. Not for the simulator, where open space has no depth."""
    n = max(1, du.shape[1] // 80)
    s = du[::n, ::n]
    return bool(np.count_nonzero(s) < frac * s.size)


def write_state(path, st, bins, lidar_ok, depth_ok, max_cm=800, age_s=0.0):
    """Small JSON for bench_ctl.py and offboard_node.py; never let a full disk or a race stop the obstacle feed.

    age_s: how old the bins are; "t" is the time of the bins, so that a repeated picture does not look new."""
    now = time.time() - max(0.0, age_s)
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
         "depth_on": bool(st.get("depth_on")),       # expected at all; offboard_exec.py slows down when it goes silent
         "lidar_on": bool(st.get("lidar_on")),       # the same for the lidar; the console says it when it goes silent
         # of the 15 sectors ahead, how many the depth camera itself knows (logged only: no limit measured yet)
         "depth_front": (None if not depth_ok or st.get("depth") is None
                         else int(np.count_nonzero(np.asarray(st["depth"])[np.arange(-7, 8)] != UNKNOWN))),
         "depth_same": st.get("depth_same", 0),      # pictures dropped because they repeated the one before
         "depth_few": st.get("depth_few", 0),        # pictures dropped because they were almost empty
         # walking people as offsets from the drone; None = not followed, the planners then use their own tracker
         "people": st.get("people") if lidar_ok else None, "people_age": round(max(0.0, now - st.get("t_people_w", now)), 3),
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
            f.write(json.dumps(o))      # json.dump() uses the slow pure-Python encoder
        os.replace(tmp, path)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--lidar-yaw", type=float, default=0.0, help="deg, lidar 0 mark from the nose, CCW")
    ap.add_argument("--lidar-kth", type=int, default=3, help="kth nearest beam per 5-deg lidar bin (3 = median)")
    ap.add_argument("--lidar-pair", type=float, default=0.15, help="m: two neighbouring beams this close together are an object too (0 = off)")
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
    ap.add_argument("--cam-x", type=float, default=None,
                    help="m, the D430 forward lever arm ahead of rangefinder/CG. Drone 0.14; --sim 0")
    ap.add_argument("--fly-grad-mm", type=int, default=250,
                    help="flying-pixel abs gradient threshold mm (0 disables)")
    ap.add_argument("--fly-rel-frac", type=float, default=0.12,
                    help="flying-pixel relative depth gradient fraction")
    ap.add_argument("--fly-min-nbrs", type=int, default=2,
                    help="flying-pixel min agreeing 4-connected neighbors (0 disables)")
    ap.add_argument("--floor-ransac", action="store_true",
                    help="opt-in 3D bottom-half floor-plane RANSAC self-calib (+-3 deg, pitch_eff <= pitch+2 deg; default OFF)")
    ap.add_argument("--no-doorway-guard", dest="doorway_guard", action="store_false",
                    help="disable sunlit-doorway harmonic-lock & ego-motion guard (default ON)")
    ap.set_defaults(doorway_guard=True)
    ap.add_argument("--rate", type=float, default=20.0,
                    help="max OBSTACLE_DISTANCE publish rate, Hz: only a gate, so each new depth (~7.5 Hz) or "
                         "lidar (~6 Hz) result goes out (12 Hz dropped most lidar scans on the Nano: 6-7 Hz to PX4)")
    ap.add_argument("--depth-topic", default="/camera/depth/image_rect_raw",
                    help="vio_bench.sh gives /camera/depth/small: every 4th pixel, the ones used here anyway, 38 kB instead of 614 kB")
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
    ap.add_argument("--sim-depth-off", default="", help="--sim only: drop depth images while this file exists (D430 failure test)")
    ap.add_argument("--no-people", dest="people", action="store_false",
                    help="do not follow walking people in the lidar turns (people_track.py); the planners then use their own tracker")
    ap.add_argument("--state-file", default="", help="write a small JSON state for the laptop console")
    a = ap.parse_args()
    if a.lidar_z is None:
        a.lidar_z = 0.07 if a.sim else 0.17
    if a.cam_pitch is None:
        a.cam_pitch = 0.0 if a.sim else 8.6
    if a.cam_z is None:
        a.cam_z = 0.0 if a.sim else 0.06
    if a.cam_x is None:
        a.cam_x = 0.0 if a.sim else 0.14
    if a.depth_rmin is None:
        a.depth_rmin = 0.2 if a.sim else 0.35
    if a.lidar_rmin is None:
        a.lidar_rmin = 0.15 if a.sim else 0.50

    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Image, LaserScan
    from px4_msgs.msg import ObstacleDistance, VehicleAttitude, VehicleLocalPosition
    from px4_cdr import AttitudeParser, LeanLoop, LocalPositionParser, PolledSubs

    rclpy.init()
    node = rclpy.create_node("obstacle_px4", parameter_overrides=[Parameter("use_sim_time", value=a.sim)])
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = node.create_publisher(ObstacleDistance, "/fmu/in/obstacle_distance", qos)
    poll = PolledSubs(node) if (a.poll_hz > 0 and not a.sim) else None
    # scans and depth pictures: every message, looked for 50 times a second (at most 20 ms late), without the executor
    sense = PolledSubs(node, depth=2) if poll is not None else None
    loop = LeanLoop(node) if poll is not None else node
    # the poll rate is the decimation when polling (the newest message per drain)
    dec_att, dec_lpos = (0.0, 0.0) if poll is not None else (0.04, 0.05)
    att_parser = AttitudeParser(VehicleAttitude)
    lpos_parser = LocalPositionParser(VehicleLocalPosition)
    st = {"roll": 0.0, "pitch": 0.0, "yaw": None, "hagl": 1.0,
          "vn": None, "ve": None, "t_vel": -1e9,
          "lidar": None, "prev_lidar": None,
          "prev_lidar_yaw": None, "t_lidar": -1e9, "depth": None,
          "depth_on": not a.no_depth, "lidar_on": not a.no_lidar,
          "prev_depth": None, "prev_depth_yaw": None, "t_depth": -1e9, "t_pub": -1e9, "n": 0,
          "off_us": 0 if not a.sim else None, "off_n": 0, "off_max": -1e18,
          "t_att_w": -1e9, "t_lpos_w": -1e9, "ne": None, "ne_rst": None, "t_ne": -1e9, "people": None,
          "h_yaw": collections.deque(maxlen=60),
          "t_state": -1e9, "t_prev": -1e9, "prev_b64": None, "last_bins": None, "t0": time.monotonic(),
          "last_pub_m": None,
          "h_state": collections.deque(maxlen=400), "h_lidar": collections.deque(maxlen=400),
          "h_depth_in": collections.deque(maxlen=400), "h_depth": collections.deque(maxlen=400),
          "h_gaps": collections.deque(maxlen=400)}
    filt = ObstacleFilter(max_cm=800, alpha=a.obs_alpha, hold_s=a.obs_hold,
                          release_cms=a.obs_release * 100.0,
                          doorway_guard=a.doorway_guard) if (a.obs_hold > 0.0 or a.obs_alpha < 1.0) else None
    d_guard = DepthDoorwayGuard() if a.doorway_guard else None
    if not a.no_depth:
        from depth_obstacle import Obstacles, parse_image

    ptrack = None
    if a.people and a.state_file and not a.no_lidar:
        from people_track import PeopleTracker
        ptrack = PeopleTracker()

    def track_people(m, t):
        """Walking people around the drone, as offsets from the drone (m north, m east): the reader adds its own position."""
        if st["yaw"] is None or st["ne"] is None or not 0.0 <= t - st["t_ne"] < 0.5 or len(st["h_yaw"]) < 2 or not len(m.ranges):
            st["people"] = None
            return
        ang, r = level_scan(m.ranges, m.angle_min, m.angle_increment, st["roll"], -st["pitch"], st["hagl"],
                            math.radians(a.lidar_yaw), a.lidar_z, a.lidar_rmin, a.floor_margin)
        # the lidar turns clockwise and sends the turn when it is complete: a beam ahead is one turn old, one just before the nose is new
        turn = float(m.scan_time) if 0.05 < m.scan_time < 0.4 else (0.0 if a.sim else 0.165)
        h = np.array(st["h_yaw"])
        y = np.interp(t - turn * (1.0 - ang / (2.0 * math.pi)), h[:, 0], np.unwrap(h[:, 1]))
        rst = (st["ne_rst"], st["hdg_rst"])
        if st.get("people_rst") != rst:         # the position or heading jumped: old places are somewhere else now
            st["people_rst"] = rst
            ptrack.reset()
        pn, pe = st["ne"]
        st["people"] = [{"id": p["id"], "dn": round(p["pn"] - pn, 2), "de": round(p["pe"] - pe, 2), "vn": round(p["vn"], 2),
                         "ve": round(p["ve"], 2), "r": round(p["r"], 2)} for p in ptrack.update(t, (pn, pe), 0.0, ang + y, r)]
        st["t_people_w"] = time.time()

    def body_vel(t_now):
        if (st["yaw"] is None or st["vn"] is None or st["ve"] is None
                or not (0.0 <= t_now - st["t_vel"] < 0.5)):
            return None
        cy, sy = math.cos(st["yaw"]), math.sin(st["yaw"])
        return (st["vn"] * cy + st["ve"] * sy, -st["vn"] * sy + st["ve"] * cy)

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
        if ptrack is not None:
            t = now_s()
            if st["h_yaw"] and t < st["h_yaw"][-1][0]:
                st["h_yaw"].clear()
            st["h_yaw"].append((t, st["yaw"]))

    def on_lpos(raw):
        w_now = time.monotonic()
        if w_now - st["t_lpos_w"] < dec_lpos:
            return
        try:
            tup = lpos_parser.unpack(raw)
        except (ValueError, IndexError, Exception):
            return
        st["t_lpos_w"] = w_now
        st["ne"] = (float(tup[6]), float(tup[7])) if tup[2] and math.isfinite(tup[6]) and math.isfinite(tup[7]) else None
        st["ne_rst"], st["hdg_rst"], st["t_ne"] = tup[9], tup[14], now_s()
        if tup[15] and math.isfinite(tup[16]) and tup[16] >= 0.0:
            st["hagl"] = tup[16]
        if tup[4] and math.isfinite(tup[10]) and math.isfinite(tup[11]):
            st["vn"], st["ve"], st["t_vel"] = float(tup[10]), float(tup[11]), now_s()

    def on_scan(m):
        st["h_lidar"].append(time.monotonic())
        t = now_s()
        if t < st["t_lidar"] or t - st["t_lidar"] > 0.6:
            st["prev_lidar"] = None
            st["prev_lidar_yaw"] = None
        # FRD roll/pitch -> FLU for the levelling: roll same sign, pitch opposite (nose up positive in FLU y)
        raw_lid = lidar_bins(m.ranges, m.angle_min, m.angle_increment, st["roll"], -st["pitch"],
                             st["hagl"], math.radians(a.lidar_yaw), a.lidar_z, rmin=a.lidar_rmin,
                             floor_margin=a.floor_margin, kth=a.lidar_kth, pair_m=a.lidar_pair)
        dyaw_deg = 0.0
        if st["yaw"] is not None and st["prev_lidar_yaw"] is not None:
            dy = st["yaw"] - st["prev_lidar_yaw"]
            dyaw_deg = math.degrees(math.atan2(math.sin(dy), math.cos(dy)))
        st["lidar"] = persist_lidar_close(raw_lid, st["prev_lidar"], dyaw_deg) if a.lidar_persist > 1 else raw_lid
        st["prev_lidar"] = raw_lid
        st["prev_lidar_yaw"] = st["yaw"]
        st["t_lidar"] = t
        if ptrack is not None:
            try:
                track_people(m, t)
            except (ValueError, IndexError, TypeError, FloatingPointError) as e:     # never cost an obstacle message
                st["people"] = None
                node.get_logger().warn("people_track: %r" % (e,), throttle_duration_sec=10.0)
        publish()

    def on_depth(raw):
        if a.sim and a.sim_depth_off and os.path.exists(a.sim_depth_off):
            return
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
        if not a.sim and same_picture(st, du):
            st["depth_same"] = st.get("depth_same", 0) + 1
            return                      # like no picture: after 0.5 s "depth" goes false and offboard_exec.py slows down
        if want_prev:
            st["t_prev"] = t
            st["depth_stamp"] = _stamp
            sy, sx = max(1, h // 60), max(1, w // 80)
            small = np.minimum(du[::sy, ::sx][:60, :80].astype(np.uint32) // 25, 255).astype(np.uint8)
            st["prev_b64"] = (base64.b64encode(small.tobytes()).decode(), small.shape[1], small.shape[0])
        if not want_proc:
            return
        if not a.sim and too_few(du):
            st["depth_few"] = st.get("depth_few", 0) + 1
            return                      # like no picture, see same_picture above
        if st.get("ob") is None or st.get("ob_shape") != (h, w):
            # --fx is for 640 x 480; other sizes scale it (the sim's 424 x 240 at 87 deg: fx 223)
            fx = a.fx * w / 640.0 if not a.sim else (w / 2.0) / math.tan(math.radians(43.5))
            st["ob"] = Obstacles(fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0, w=w, h=h,
                                 step=max(1, w // 160), rmin=a.depth_rmin, above=a.above,
                                 floor_margin=a.floor_margin, kth=a.depth_kth, min_pts=a.depth_min_pts,
                                 mount_pitch_deg=a.cam_pitch, cam_dz=a.cam_z, cam_dx=a.cam_x,
                                 fly_grad_mm=a.fly_grad_mm, fly_rel_frac=a.fly_rel_frac,
                                 fly_min_nbrs=a.fly_min_nbrs, floor_ransac=a.floor_ransac)
            st["ob_shape"] = (h, w)
            st["prev_depth"] = None
            if d_guard is not None:
                d_guard.reset()
        ob = st["ob"]
        d2 = ob.distances(du, st["roll"], st["pitch"], st["hagl"])
        raw_bins = rebin_depth(d2, ob.off, ob.inc, ob.n, int(ob.rmax * 100))
        dyaw_deg = 0.0
        if st["yaw"] is not None and st["prev_depth_yaw"] is not None:
            dy = st["yaw"] - st["prev_depth_yaw"]
            dyaw_deg = math.degrees(math.atan2(math.sin(dy), math.cos(dy)))
        if t - st["t_depth"] > 1.0:
            st["prev_depth"] = None
        lid_fresh = st["lidar"] if 0.0 <= t - st["t_lidar"] < 0.5 else None
        vc = None
        if d_guard is not None and lid_fresh is not None:
            # Compute vertical continuity lazily ONLY when a depth bin (current or persisted prev)
            # conflicts with clear lidar (>= 7 m), using ob.last_floor_plane effective pose when active.
            lid_ok = (lid_fresh >= d_guard.lidar_clear_cm) & (lid_fresh < UNKNOWN)
            conflict = (raw_bins >= d_guard.harmonic_lo_cm) & (raw_bins <= d_guard.harmonic_hi_cm) & lid_ok
            if st["prev_depth"] is not None:
                shift_vc = int(round(float(dyaw_deg) / INC)) if math.isfinite(dyaw_deg) else 0
                prev_vc = np.roll(st["prev_depth"], -shift_vc) if shift_vc != 0 else st["prev_depth"]
                conflict = conflict | (
                    (prev_vc >= d_guard.harmonic_lo_cm) & (prev_vc <= d_guard.harmonic_hi_cm) & lid_ok
                )
            if conflict.any():
                fp = getattr(ob, "last_floor_plane", None)
                if fp is not None:
                    r_vc = float(fp["roll_eff"])
                    p_vc = float(fp["pitch_eff"])
                    cr_e, cp_e, sp_e = math.cos(r_vc), math.cos(p_vc), math.sin(p_vc)
                    dz_off = (sp_e * ob.cam_dx + cp_e * cr_e * ob.cam_dz) if ob.cam_dx else ob.cam_dz
                    h_vc = max(0.05, float(fp["h_cam"]) - dz_off)
                else:
                    r_vc, p_vc, h_vc = st["roll"], st["pitch"], st["hagl"]
                vc = ob.bin_vertical_continuity(du, r_vc, p_vc, h_vc)
        vb = body_vel(t)
        if a.depth_persist > 1:
            st["depth"] = persist_depth(raw_bins, st["prev_depth"], dyaw_deg,
                                        guard=d_guard, t=t, lidar=lid_fresh, vert_cont=vc,
                                        vel_body=vb, doorway_guard=a.doorway_guard)
        elif d_guard is not None:
            st["depth"] = d_guard.filter(raw_bins, raw_bins, t=t, dyaw_deg=dyaw_deg,
                                         lidar=lid_fresh, vert_cont=vc, vel_body=vb)
        else:
            st["depth"] = raw_bins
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
            merged = filt.update(merged, st["yaw"], t, vel_body=body_vel(t), lidar_u16=lid,
                                 lidar_lost=lid is None and not a.no_lidar)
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
        loop.create_timer(1.0 / a.poll_hz, poll.drain)
        loop.create_timer(1.0 / max(50.0, a.poll_hz), sense.drain)
    else:
        node.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", on_att, qos, raw=True)
        for name in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
            node.create_subscription(VehicleLocalPosition, name, on_lpos, qos, raw=True)
    sense_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2)
    if not a.no_lidar:
        if sense is not None:
            sense.subscribe(LaserScan, "/scan", on_scan, sense_qos, keep_all=False)
        else:
            node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
    if not a.no_depth:
        if sense is not None:
            sense.subscribe(Image, a.depth_topic, on_depth, sense_qos, raw=True, keep_all=False)
        else:
            node.create_subscription(Image, a.depth_topic, on_depth, qos_profile_sensor_data, raw=True)
        if a.no_lidar:
            loop.create_timer(1.0 / a.rate, publish)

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
                    0.0 <= t - st["t_lidar"] < 0.5, 0.0 <= t - st["t_depth"] < 0.5, age_s=t - st["t_pub"])

    from rclpy.clock import Clock, ClockType
    loop.create_timer(5.0, report, clock=Clock(clock_type=ClockType.STEADY_TIME))
    if a.state_file:
        loop.create_timer(0.1, on_state_timer, clock=Clock(clock_type=ClockType.STEADY_TIME))
    try:
        if poll is not None:
            loop.spin()
        else:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if poll is not None:
            poll.close()
            sense.close()
        node.destroy_node()


if __name__ == "__main__":
    sys.exit(main())
