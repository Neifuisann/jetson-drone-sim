"""Transport-free PX4 v1.18 RTH & Precision Landing controller.

Pure Python 3.6 + NumPy. Exercise with:
  python3 scripts/rth_checks.py
  OPENBLAS_NUM_THREADS=1 python3 scripts/rth_test.py --out /tmp/rth-offline

Design rationale (2026-12-16):
- Swept vehicle radius 0.40 m + 0.80 m clearance = 1.20 m standoff (soft A*
  cost out to 1.65 m) so returns clear obstacles with >= 0.70 m gap even under
  0.20 s velocity lag and EKF drift.
- Yaw rate capped at 0.244 rad/s (14 deg/s) so OpenVINS VIO keeps tracking
  during turns, and the vehicle turns to face travel legs so the forward D430
  depth cone sweeps low obstacles (tables) ahead of motion.
- Two-layer navigation:
  1. Outbound safe breadcrumb retracing with live line-of-sight shortcutting.
  2. Sparse timestamped 2D occupancy map (0.20 m cells, 30 s decay, forward
     depth cells protected from 2D lidar over-the-top erasure) + stamped
     distance-field A* detouring + dead-end detection (backtrack, climb-over
     ONLY if overhead=True, else safe hold + pilot alert).
  3. 20 Hz swept-corridor reactive safety shield: never advances into unknown
     (65535) forward sectors or closer than standoff_m.
- Precision landing (3-tier policy, no low hover without an AprilTag pad):
  1. Tier 1 (A3 nested pad IDs 45/16/23 locked): precision visual descent to
     0.30 m -> PX4 AUTO_LAND. Losing an established lock freezes descent and
     holds after 2.0 s (never silently downgrades).
  2. Tier 2 (No pad after 4.0 s -> takeoff lidar-map fallback): center XY at
     >= 0.60 m safe optical-flow height (tol 0.15 m) and commit directly to
     continuous AUTO_LAND at 0.60 m (zero low-altitude ground-effect hover).
  3. Tier 3 (No pad & no map, allow_clear_home_land=True): if all 72 bins are
     known & >= 1.20 m clear, h >= 0.50 m, and |home_vec| <= 0.30 m, center at
     >= 0.60 m and commit straight to continuous AUTO_LAND on EKF home; if any
     bin is unknown/obstructed or allow_clear_home_land=False, hold safely.
  4. Range discontinuity > 0.12 m during descent: 0.30 m recovery climb ONLY
     with overhead=True (else immediate hold).
- Persistent arming-time HomeStore, safe BreadcrumbTrail, and PX4 v1.18
  RthHandoverGate (20 Hz 2.0 s pre-stream -> DO_SET_MODE(1,6) -> pilot/SB
  takeover cancel). Never arms the FC; live DDS publishing belongs solely to
  offboard_exec.py.
"""
import heapq
import json
import math
import os
import numpy as np

UNKNOWN_CM = 65535
NB = 72

RTH_DEFAULTS = {
    'swept_radius_m': 0.40,
    'standoff_m': 1.20,
    'plan_margin_m': 0.16,
    'soft_standoff_m': 1.85,
    'min_standoff_m': 1.04,
    'cruise_speed_ms': 0.55,
    'detour_speed_ms': 0.48,
    'retrace_speed_ms': 0.55,
    'land_xy_speed_ms': 0.14,
    'max_accel_xy_ms2': 1.20,
    'climb_speed_ms': 0.20,
    'descend_speed_ms': 0.16,
    'yaw_rate_max_rads': 0.244,
    'cruise_height_m': 1.05,
    'land_handoff_h_m': 0.30,
    'fallback_land_handoff_h_m': 0.60,
    'fallback_center_tol_m': 0.15,
    'clear_home_max_err_m': 0.30,
    'clear_home_min_h_m': 0.50,
    'allow_clear_home_land': True,
    'acquire_timeout_s': 4.0,
    'pad_lost_timeout_s': 2.0,
    'map_lost_timeout_s': 1.5,
    'pad_max_offset_m': 0.85,
    'range_jump_m': 0.12,
    'recover_climb_m': 0.30,
    'recover_timeout_s': 1.6,
    'grid_res_m': 0.20,
    'grid_ttl_s': 30.0,
    'replan_period_s': 0.45,
    'block_hold_s': 2.0,
    'stagnation_timeout_s': 36.0,
    'max_climb_over_h_m': 2.20,
    'climb_over_step_m': 0.80,
    'breadcrumb_reach_m': 0.35,
    'detour_reach_m': 0.28,
    'home_reach_m': 0.12,
    'height_reach_m': 0.12,
    'face_yaw_tol_rad': 0.15,
    'move_yaw_tol_rad': 0.34,
    'align_yaw_tol_rad': 0.06,
    'center_tol_m': 0.07,
    'soft_weight': 4.0,
    'max_expansions': 3500,
    'plan_horizon_m': 10.0,
}

# Precompute 72 unit-bin angles in body FRD (bin 0 ahead, CW positive).
# RealSense D430 horizontal FOV is 87 deg (+-43.5 deg).
_BIN_ANGLES = np.arange(NB, dtype=np.float64) * (math.pi / 36.0)
_DEPTH_CONE_MASK = (_BIN_ANGLES <= math.radians(44.0)) | (_BIN_ANGLES >= math.radians(316.0))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def limit(v, speed):
    n = float(np.linalg.norm(v))
    if n <= 1e-9 or speed <= 0.0:
        return np.zeros_like(v, dtype=np.float64)
    return np.asarray(v, dtype=np.float64) * min(1.0, float(speed) / n)


def corridor_clearance(dirs, bins, clear, u, standoff):
    """Exact swept-circle distance along unit direction u before hitting a bin.

    Returns (s_max_m, blocked_by_unknown). Any UNKNOWN (65535) bin inside the
    forward cone (along > 0.85, ~32 deg) forces s_max = 0.0 so the vehicle
    never advances blindly into an unmeasured sector.
    """
    along = dirs.dot(u)
    unk = (bins == UNKNOWN_CM)
    if np.any(unk & (along > 0.85)):
        return 0.0, True
    known = (~unk) & (along > 0.01)
    if not np.any(known):
        return 8.0, False
    d = clear[known]
    a = along[known]
    perp = np.abs(dirs[known, 0] * u[1] - dirs[known, 1] * u[0]) * d
    in_tube = perp < standoff
    if not np.any(in_tube):
        return 8.0, False
    dt = d[in_tube]
    at = a[in_tube]
    pt = perp[in_tube]
    s_vals = dt * at - np.sqrt(np.maximum(0.0, standoff * standoff - pt * pt))
    return float(np.min(s_vals)), False


class HomeStore(object):
    """Persistent arming-time home-point store.

    Freezes home on arming/liftoff, survives brief EKF glitches, never
    overwrites mid-flight unless set_explicit() or reset() is called, and
    only unfreezes on the next arming after a landed disarm.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._rec = {
            'n': 0.0, 'e': 0.0, 'd': 0.0, 'yaw': 0.0,
            'h_ground': 0.196, 't_set': 0.0, 'valid': False, 'source': 'none',
        }
        self._frozen = False
        self._was_armed = False
        self._rearm_refresh = False
        self._last_ground = None

    @property
    def valid(self):
        return bool(self._rec['valid'])

    @property
    def frozen(self):
        return bool(self._frozen)

    def record(self):
        return dict(self._rec)

    def set_explicit(self, t, n, e, d, yaw, h_ground=0.196, source='explicit'):
        vals = [t, n, e, d, yaw, h_ground]
        if not np.isfinite(vals).all():
            return False
        self._rec = {
            'n': float(n), 'e': float(e), 'd': float(d),
            'yaw': float(wrap(yaw)),
            'h_ground': float(h_ground),
            't_set': float(t),
            'valid': True,
            'source': str(source),
        }
        self._frozen = True
        self._rearm_refresh = False
        return True

    def update(self, t, armed, landed, pos_ned, yaw, h, pos_valid=True, h_valid=True):
        pos_ok = (pos_valid and pos_ned is not None and len(pos_ned) >= 2
                  and np.isfinite(pos_ned[:2]).all() and np.isfinite(yaw))
        n = float(pos_ned[0]) if pos_ok else 0.0
        e = float(pos_ned[1]) if pos_ok else 0.0
        d = float(pos_ned[2]) if (pos_ok and len(pos_ned) >= 3 and np.isfinite(pos_ned[2])) else 0.0
        h_g = float(h) if (h_valid and h is not None and np.isfinite(h) and 0.05 < float(h) < 1.2) else 0.196

        if not armed:
            if self._was_armed and landed:
                self._rearm_refresh = True
            if pos_ok and landed:
                self._last_ground = {'t': float(t), 'n': n, 'e': e, 'd': d,
                                     'yaw': float(wrap(yaw)), 'h_ground': h_g}
            self._was_armed = False
            return self.record()

        # Armed: capture once on rising edge (or if not yet frozen).
        if not self._was_armed and self._rearm_refresh:
            self._frozen = False
            self._rearm_refresh = False

        if not self._frozen:
            if pos_ok:
                src = 'arming' if (not self._was_armed and landed) else (
                    'liftoff' if not landed else 'arming_delayed')
                self._rec = {
                    'n': n, 'e': e, 'd': d, 'yaw': float(wrap(yaw)),
                    'h_ground': h_g, 't_set': float(t), 'valid': True, 'source': src,
                }
                self._frozen = True
            elif (not landed and self._last_ground is not None
                  and 0.0 <= float(t) - self._last_ground['t'] <= 2.5):
                g = self._last_ground
                self._rec = {
                    'n': g['n'], 'e': g['e'], 'd': g['d'], 'yaw': g['yaw'],
                    'h_ground': g['h_ground'], 't_set': float(t),
                    'valid': True, 'source': 'pre_arm_ground',
                }
                self._frozen = True

        self._was_armed = True
        return self.record()

    def vector_to_home(self, pos_ned):
        if not self._rec['valid'] or pos_ned is None or len(pos_ned) < 2:
            return None
        if not np.isfinite(pos_ned[:2]).all():
            return None
        return np.array([self._rec['n'] - float(pos_ned[0]),
                         self._rec['e'] - float(pos_ned[1])], dtype=np.float64)

    def save_shm(self, path='/dev/shm/drone_vio/.rth_home.json'):
        """Atomic tmpfs write; never call on an SD card path from callbacks."""
        d_dir = os.path.dirname(path)
        if d_dir:
            os.makedirs(d_dir, exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self._rec, f)
        os.replace(tmp, path)

    def load_shm(self, path='/dev/shm/drone_vio/.rth_home.json'):
        if not os.path.exists(path):
            return False
        with open(path) as f:
            rec = json.load(f)
        if not isinstance(rec, dict) or not rec.get('valid'):
            return False
        return self.set_explicit(
            rec.get('t_set', 0.0), rec['n'], rec['e'], rec.get('d', 0.0),
            rec.get('yaw', 0.0), rec.get('h_ground', 0.196),
            source=rec.get('source', 'shm'))


class BreadcrumbTrail(object):
    """Records safe visited outbound NED (n, e) poses for cluttered RTH."""

    def __init__(self, spacing_m=0.45, min_clearance_m=0.45, swept_radius_m=0.40,
                 max_points=500, loop_prune_m=0.40):
        self.spacing_m = float(spacing_m)
        self.min_dist_cm = int(round((float(swept_radius_m) + float(min_clearance_m)) * 100.0))
        self.max_points = int(max_points)
        self.loop_prune_m = float(loop_prune_m)
        self._pts = []

    def reset(self, home_ne=None):
        self._pts = []
        if home_ne is not None and len(home_ne) >= 2 and np.isfinite(home_ne[:2]).all():
            self._pts.append((float(home_ne[0]), float(home_ne[1])))

    def record(self, pos_ne, h, bins=None, pos_valid=True, airborne=True):
        if (not airborne or not pos_valid or pos_ne is None or len(pos_ne) < 2
                or not np.isfinite(pos_ne[:2]).all() or not np.isfinite(h) or h < 0.45):
            return False
        if bins is not None:
            b = np.asarray(bins)
            if len(b) != NB:
                return False
            known = b != UNKNOWN_CM
            if int(np.sum(known)) < NB // 2:
                return False
            if int(np.min(b[known])) < self.min_dist_cm:
                return False
        pn, pe = float(pos_ne[0]), float(pos_ne[1])
        if self._pts:
            # Prune outbound loops so RTH does not re-fly circles.
            for idx in range(len(self._pts) - 2):
                dn = pn - self._pts[idx][0]
                de = pe - self._pts[idx][1]
                if dn * dn + de * de <= self.loop_prune_m * self.loop_prune_m:
                    self._pts = self._pts[:idx + 1]
                    return False
            ln, le = self._pts[-1]
            if math.hypot(pn - ln, pe - le) < self.spacing_m:
                return False
        self._pts.append((pn, pe))
        if len(self._pts) > self.max_points:
            # Keep index 0 (home) and drop oldest intermediate breadcrumb.
            self._pts.pop(1)
        return True

    def points(self):
        return list(self._pts)


class _ObstacleMap(object):
    """Sparse timestamped 2D occupancy map + fast stamped distance-field A*.

    Cells live in the continuous home-referenced EKF frame (res = 0.20 m).
    Cells observed inside the forward +-35 deg depth cone are tagged
    depth_seen=True so a side/rear 2D lidar ray passing OVER a low table can
    never erase that table while the drone detours around it.
    """

    def __init__(self, res=0.20, ttl=30.0, soft_r=1.65):
        self.res = float(res)
        self.ttl = float(ttl)
        self.cells = {}  # (ix, iy) -> [t_seen, depth_seen]
        self.last_t = -1e9
        rk = int(math.ceil(soft_r / self.res)) + 1
        self._rk = rk
        grid_idx = np.arange(-rk, rk + 1, dtype=np.float32) * float(self.res)
        gx, gy = np.meshgrid(grid_idx, grid_idx, indexing='ij')
        self._kern = np.hypot(gx, gy).astype(np.float32)

    def _cell(self, x, y):
        return int(round(x / self.res)), int(round(y / self.res))

    def update(self, t, pos, yaw, bins, clear):
        if t - self.last_t < 0.08:
            return
        self.last_t = t
        res = self.res
        px, py = float(pos[0]), float(pos[1])
        rad_to_bin = 36.0 / math.pi

        # 1. Exact angular-bin clearing + TTL expiry over existing cells.
        #    Checks each stored cell against the 5-deg bin that covers its azimuth,
        #    so cells between rays at 3-7 m range are cleanly erased when live
        #    sensors see past them (5x faster than ray-marching and eliminates
        #    drift smear / phantom speckles).
        if self.cells:
            cut = t - self.ttl
            cut_sh = t - min(self.ttl, 15.0)
            drop = []
            for key, info in self.cells.items():
                t_seen, depth_seen, is_shadow, hits = info
                if t_seen < (cut_sh if is_shadow else cut):
                    drop.append(key)
                    continue
                if t - t_seen <= 0.12:
                    continue
                dx = key[0] * res - px
                dy = key[1] * res - py
                dc = math.hypot(dx, dy)
                if dc < 0.15 or dc > 7.5:
                    continue
                ang_rel = wrap(math.atan2(dy, dx) - yaw)
                k = int(round((ang_rel % (2.0 * math.pi)) * rad_to_bin)) % NB
                if bins[k] == UNKNOWN_CM:
                    continue
                if dc < float(clear[k]) - 0.25:
                    if bool(_DEPTH_CONE_MASK[k]) or not depth_seen:
                        drop.append(key)
            for key in drop:
                del self.cells[key]

        # 2. Insert new obstacle hits + 2.5D occlusion shadow behind near forward-depth hits.
        #    Cells beyond 2.0 m require 2 hits to filter 1-frame speckles; near hits
        #    (<= 2.0 m) become active immediately for safety.
        angles = yaw + _BIN_ANGLES
        ca = np.cos(angles)
        sa = np.sin(angles)
        for k in range(NB):
            if bins[k] == UNKNOWN_CM:
                continue
            d = float(clear[k])
            if not (0.15 < d < 7.85):
                continue
            cn, ce = float(ca[k]), float(sa[k])
            in_depth = bool(_DEPTH_CONE_MASK[k])
            c = (int(round((px + d * cn) / res)),
                 int(round((py + d * ce) / res)))
            prev = self.cells.get(c)
            depth_seen = in_depth or (prev[1] if prev is not None else False)
            prev_hits = prev[3] if (prev is not None and not prev[2]) else 0
            hits = max(2 if d <= 2.2 else 1, prev_hits + 1)
            self.cells[c] = [t, depth_seen, False, hits]
            if in_depth and 0.30 < d < 3.00 and hits >= 2:
                for extra in (0.20, 0.40, 0.60, 0.80, 1.00):
                    rs = d + extra
                    cs = (int(round((px + rs * cn) / res)),
                          int(round((py + rs * ce) / res)))
                    ps = self.cells.get(cs)
                    if ps is None or ps[2]:
                        self.cells[cs] = [t, True, True, 2]

    def merge_depth_memory(self, t, pos, yaw, bins, clear, max_age=15.0):
        """Merge recently observed forward-depth cells (e.g. low tables below
        lidar plane) into side/rear bins so neither direct_clear nor the safety
        shield forgets a low obstacle while the drone turns sideways to round it."""
        if not self.cells:
            return bins, clear
        px, py = float(pos[0]), float(pos[1])
        res = self.res
        out_bins = bins.copy()
        out_clear = clear.copy()
        rad_to_bin = 36.0 / math.pi
        cut = float(t) - float(max_age)
        for (ix, iy), info in self.cells.items():
            if not info[1] or info[3] < 2 or info[0] < cut:
                continue
            dx = ix * res - px
            dy = iy * res - py
            d2 = dx * dx + dy * dy
            if d2 > 16.0 or d2 < 0.04:  # within 0.2..4.0 m
                continue
            ang_rel = wrap(math.atan2(dy, dx) - yaw)
            # Inside forward depth cone, live depth is authoritative.
            if abs(ang_rel) <= math.radians(42.0):
                continue
            k = int(round((ang_rel % (2.0 * math.pi)) * rad_to_bin)) % NB
            d = math.sqrt(d2)
            cm = int(round(d * 100.0))
            if out_bins[k] == UNKNOWN_CM or d < out_clear[k]:
                out_bins[k] = cm
                out_clear[k] = d
        return out_bins, out_clear

    def segment_clear(self, p0, p1, standoff, max_dist=3.5):
        """Check whether any mapped cell lies within standoff of segment p0 -> p1."""
        if not self.cells:
            return True
        x0, y0 = float(p0[0]), float(p0[1])
        vx = float(p1[0]) - x0
        vy = float(p1[1]) - y0
        seg_len = math.hypot(vx, vy)
        if seg_len < 1e-6:
            return True
        use_len = min(seg_len, float(max_dist))
        ux, uy = vx / seg_len, vy / seg_len
        r2_lim = float(standoff) * float(standoff)
        res = self.res
        for (ix, iy), info in self.cells.items():
            if info[3] < 2:
                continue
            dx = ix * res - x0
            dy = iy * res - y0
            proj = dx * ux + dy * uy
            if proj < -0.25 or proj > use_len + 0.25:
                continue
            clamped = max(0.0, min(use_len, proj))
            ex = dx - clamped * ux
            ey = dy - clamped * uy
            if ex * ex + ey * ey < r2_lim:
                return False
        return True

    def _build_field(self, start, goal, soft_r, pad=4.0, max_cells=76):
        res = self.res
        min_x = min(start[0], goal[0]) - pad
        max_x = max(start[0], goal[0]) + pad
        min_y = min(start[1], goal[1]) - pad
        max_y = max(start[1], goal[1]) + pad
        ox = int(math.floor(min_x / res))
        oy = int(math.floor(min_y / res))
        rows = int(math.ceil(max_x / res)) - ox + 1
        cols = int(math.ceil(max_y / res)) - oy + 1
        if rows > max_cells:
            cx = int(round(0.5 * (start[0] + goal[0]) / res))
            ox = cx - max_cells // 2
            rows = max_cells
        if cols > max_cells:
            cy = int(round(0.5 * (start[1] + goal[1]) / res))
            oy = cy - max_cells // 2
            cols = max_cells

        dist = np.full((rows, cols), float(soft_r) + 1.0, dtype=np.float32)
        rk = self._rk
        kern = self._kern
        for (ix, iy), info in self.cells.items():
            if info[3] < 2:
                continue
            r = ix - ox
            c = iy - oy
            if r + rk < 0 or r - rk >= rows or c + rk < 0 or c - rk >= cols:
                continue
            r0 = max(0, r - rk)
            r1 = min(rows, r + rk + 1)
            c0 = max(0, c - rk)
            c1 = min(cols, c + rk + 1)
            kr0 = r0 - (r - rk)
            kc0 = c0 - (c - rk)
            sub = dist[r0:r1, c0:c1]
            np.minimum(sub, kern[kr0:kr0 + (r1 - r0), kc0:kc0 + (c1 - c0)], out=sub)
        return dist, ox, oy

    def _los_clear(self, dist, ox, oy, p0, p1, hard_r):
        seg = p1 - p0
        length = float(np.linalg.norm(seg))
        if length < 1e-6:
            return True
        n_steps = max(2, int(math.ceil(length / (0.65 * self.res))))
        rows, cols = dist.shape
        for i in range(1, n_steps + 1):
            frac = float(i) / n_steps
            x = p0[0] + frac * seg[0]
            y = p0[1] + frac * seg[1]
            r = int(round(x / self.res)) - ox
            c = int(round(y / self.res)) - oy
            if r < 0 or r >= rows or c < 0 or c >= cols:
                return False
            if float(dist[r, c]) < hard_r:
                return False
        return True

    def plan(self, start, goal, hard_r, soft_r, soft_weight=4.0,
             max_expansions=3500, horizon_m=10.0):
        """Plan an obstacle-free 2D path from start to goal (or horizon subgoal).

        Returns (waypoints_list_of_ndarray, status) where status is
        'ok' or 'dead_end'.
        """
        start = np.asarray(start, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        vec = goal - start
        total_d = float(np.linalg.norm(vec))
        if total_d < 0.15:
            return [goal], 'ok'
        if total_d > horizon_m:
            plan_goal = start + (horizon_m / total_d) * vec
        else:
            plan_goal = goal

        dist, ox, oy = self._build_field(start, plan_goal, soft_r)
        rows, cols = dist.shape
        sr = max(0, min(rows - 1, int(round(start[0] / self.res)) - ox))
        sc = max(0, min(cols - 1, int(round(start[1] / self.res)) - oy))
        gr = max(0, min(rows - 1, int(round(plan_goal[0] / self.res)) - ox))
        gc = max(0, min(cols - 1, int(round(plan_goal[1] / self.res)) - oy))

        # If EKF drift temporarily places distant goal slightly inside wall inflation,
        # project planning target to nearest clear cell within 1.5 m so the drone
        # approaches close enough for lidar-map / pad lock to correct drift.
        goal_shifted = False
        if float(dist[gr, gc]) < hard_r and total_d > 1.8:
            rad = int(round(1.5 / self.res))
            best_g = None
            best_d2 = 1e18
            for rr in range(max(0, gr - rad), min(rows, gr + rad + 1)):
                for cc in range(max(0, gc - rad), min(cols, gc + rad + 1)):
                    if float(dist[rr, cc]) >= hard_r:
                        d2 = (rr - gr) * (rr - gr) + (cc - gc) * (cc - gc)
                        if d2 <= rad * rad and d2 < best_d2:
                            best_d2 = d2
                            best_g = (rr, cc)
            if best_g is not None:
                gr, gc = best_g
                goal_shifted = True

        # Flat int indexing + Python list lookup is ~4-5x faster than numpy scalar
        # indexing inside the A* loop (important for Jetson Nano CPU budget).
        dist_list = dist.ravel().tolist()
        nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))

        inv_span = 1.0 / max(soft_r - hard_r, 0.05)
        start_idx = sr * cols + sc
        goal_idx = gr * cols + gc
        dr0 = abs(sr - gr)
        dc0 = abs(sc - gc)
        h0 = (dr0 if dr0 > dc0 else dc0) + 0.4142 * (dc0 if dr0 > dc0 else dr0)
        g_score = {start_idx: 0.0}
        came = {}
        pq = [(h0, 0.0, start_idx)]
        closed = set()
        found = None
        best_node = start_idx
        best_h = h0
        expansions = 0
        heappop = heapq.heappop
        heappush = heapq.heappush
        hard_near = hard_r - 0.12

        while pq and expansions < max_expansions:
            _, g_cur, idx = heappop(pq)
            if idx in closed:
                continue
            closed.add(idx)
            expansions += 1
            r = idx // cols
            c = idx - r * cols
            dr = r - gr
            if dr < 0:
                dr = -dr
            dc = c - gc
            if dc < 0:
                dc = -dc
            hc = (dr if dr > dc else dc) + 0.4142 * (dc if dr > dc else dr)
            if hc < best_h:
                best_h = hc
                best_node = idx
            d_cur = dist_list[idx]
            if idx == goal_idx or (dr <= 1 and dc <= 1 and d_cur >= hard_r):
                found = idx
                break
            for d_r, d_c, step in nbrs:
                nr = r + d_r
                nc = c + d_c
                if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                    continue
                nidx = nr * cols + nc
                if nidx in closed:
                    continue
                d_nxt = dist_list[nidx]
                if d_nxt < hard_r:
                    if d_cur < hard_r and d_nxt > d_cur + 0.015:
                        mult = 12.0
                    elif abs(nr - gr) <= 1 and abs(nc - gc) <= 1 and d_nxt >= hard_near:
                        mult = 8.0
                    else:
                        continue
                elif d_nxt < soft_r:
                    frac = (soft_r - d_nxt) * inv_span
                    mult = 1.0 + soft_weight * frac * frac
                else:
                    mult = 1.0
                ng = g_cur + step * mult
                if ng < g_score.get(nidx, 1e18):
                    g_score[nidx] = ng
                    came[nidx] = idx
                    ndr = nr - gr
                    if ndr < 0:
                        ndr = -ndr
                    ndc = nc - gc
                    if ndc < 0:
                        ndc = -ndc
                    nh = (ndr if ndr > ndc else ndc) + 0.4142 * (ndc if ndr > ndc else ndr)
                    heappush(pq, (ng + nh, ng, nidx))

        if found is None:
            if total_d > horizon_m and best_h < h0 - 3.0 and dist_list[best_node] >= hard_r:
                found = best_node
            else:
                return [], 'dead_end'

        # Reconstruct path in world coords.
        raw_pts = []
        cur_k = found
        while cur_k in came:
            rr = cur_k // cols
            cc = cur_k - rr * cols
            raw_pts.append(np.array([(rr + ox) * self.res,
                                     (cc + oy) * self.res], dtype=np.float64))
            cur_k = came[cur_k]
        raw_pts.reverse()
        if not raw_pts:
            return [plan_goal], 'ok'
        if total_d <= horizon_m and found == goal_idx and not goal_shifted:
            raw_pts[-1] = goal

        # String-pull smoothing on the distance field so detour legs are clean and straight.
        smooth = []
        anchor = start
        idx = 0
        n_pts = len(raw_pts)
        while idx < n_pts:
            far = idx
            for j in range(n_pts - 1, idx, -1):
                if self._los_clear(dist, ox, oy, anchor, raw_pts[j], hard_r):
                    far = j
                    break
            smooth.append(raw_pts[far])
            anchor = raw_pts[far]
            idx = far + 1
        return smooth, 'ok'


class Return(object):
    """Transport-free RTH & Precision Landing state machine."""

    def __init__(self, heading, height=1.05, breadcrumbs=None, params=None,
                 resume_after_recover=False):
        cfg = dict(RTH_DEFAULTS)
        if params:
            cfg.update(params)
        self.cfg = cfg
        self.heading = float(heading)
        self.height = float(height)
        self.target_height = float(height)
        self.resume_after_recover = bool(resume_after_recover)

        self.phase = 'face'
        self.reason = ''
        self.prev_h = None
        self.fallback = False
        self._ekf_home_fallback = False
        self._landing_tier = None
        self.block = None
        self.arrival = None
        self.lock = None
        self.lost = None
        self.map_lost = None
        self.events = []

        # Outbound breadcrumbs stored as home-relative offsets [(dn, de), ...]
        # with index 0 = home (0, 0) and index -1 = outbound start.
        self._rel_crumbs = []
        self._crumb_idx = -1
        if breadcrumbs:
            self.set_breadcrumbs(breadcrumbs)

        # Persistent local obstacle map & A* detour state.
        self._map = _ObstacleMap(
            res=cfg['grid_res_m'], ttl=cfg['grid_ttl_s'], soft_r=cfg['soft_standoff_m'])
        self._detour_wps = []
        self._last_plan_t = -1e9
        self._detour_announced = False
        self._dead_end_t = None
        self._best_goal_dist = None
        self._last_progress_t = None
        self._recover_verify_t = None
        self._climb_target = None

        # Telemetry snapshot for .offboard.json
        self.last_home_dist = None
        self.last_pad_locked = False
        self.last_pad_ids = []
        self._prev_vxy = np.zeros(2, dtype=np.float64)
        self._prev_t = None

    def set_breadcrumbs(self, breadcrumbs, home_ne=None):
        """Load outbound NED breadcrumbs [(n0, e0), ...]; index 0 is home."""
        if not breadcrumbs or len(breadcrumbs) < 2:
            self._rel_crumbs = []
            self._crumb_idx = -1
            return
        origin = np.asarray(home_ne if home_ne is not None else breadcrumbs[0], dtype=np.float64)[:2]
        if not np.isfinite(origin).all():
            return
        pts = []
        for p in breadcrumbs:
            arr = np.asarray(p, dtype=np.float64)[:2]
            if np.isfinite(arr).all():
                pts.append(arr - origin)
        if len(pts) >= 2:
            # Ensure index 0 is home (0, 0).
            if float(np.linalg.norm(pts[0])) > 0.20:
                pts.insert(0, np.zeros(2, dtype=np.float64))
            self._rel_crumbs = pts
            self._crumb_idx = len(pts) - 1

    def _emit(self, msg):
        if not self.events or self.events[-1] != msg:
            self.events.append(msg)

    def stop(self, reason):
        self.phase = 'hold'
        self.reason = str(reason)
        self._prev_vxy = np.zeros(2, dtype=np.float64)
        return np.zeros(4, dtype=np.float64)

    def status_dict(self):
        return {
            'phase': self.phase,
            'reason': self.reason,
            'fallback': bool(self.fallback),
            'landing_tier': self._landing_tier,
            'home_dist_m': None if self.last_home_dist is None else round(float(self.last_home_dist), 3),
            'pad_locked': bool(self.last_pad_locked),
            'pad_ids': list(self.last_pad_ids),
            'detour_active': self.phase in ('detour', 'climb_over'),
            'events': list(self.events),
        }

    def _select_breadcrumb_target(self, cur, goal_pos, dirs, bins, clear, standoff):
        """Return active waypoint from outbound breadcrumbs with safe shortcutting."""
        if not self._rel_crumbs or self._crumb_idx < 0:
            return None
        # Advance past already-reached breadcrumbs.
        reach = self.cfg['breadcrumb_reach_m']
        while self._crumb_idx > 0 and float(np.linalg.norm(self._rel_crumbs[self._crumb_idx] - cur)) < reach:
            self._crumb_idx -= 1
        # Try shortcutting to an earlier breadcrumb (closer to home) if directly clear.
        for j in range(0, self._crumb_idx):
            cand = goal_pos if j == 0 else self._rel_crumbs[j]
            vec = cand - cur
            dist = float(np.linalg.norm(vec))
            if dist < 0.05:
                self._crumb_idx = j
                return cand
            if dist <= 4.5:
                s_max, unk = corridor_clearance(dirs, bins, clear, vec / dist, standoff + 0.05)
                if not unk and s_max >= dist + 0.15:
                    self._crumb_idx = j
                    return cand
        return goal_pos if self._crumb_idx == 0 else self._rel_crumbs[self._crumb_idx]

    def _handle_dead_end(self, t, h, overhead, reason_detail):
        """Backtrack if possible, climb over ONLY if overhead=True, else hold."""
        if overhead and h + 0.15 < self.cfg['max_climb_over_h_m']:
            self._climb_target = min(h + self.cfg['climb_over_step_m'],
                                     self.cfg['max_climb_over_h_m'])
            self.target_height = self._climb_target
            self.phase = 'climb_over'
            self._detour_wps = []
            self._last_progress_t = t
            self._emit('climb-over detour to %.2f m' % self._climb_target)
            return np.array([0.0, 0.0, -self.cfg['climb_speed_ms'], 0.0], dtype=np.float64)
        return self.stop(reason_detail)

    def _apply_safety_shield(self, v, dirs, bins, clear, standoff):
        """20 Hz reactive swept-corridor safety shield (always runs last)."""
        known = bins != UNKNOWN_CM
        if np.any(known):
            known_clear = np.where(known, clear, np.inf)
            nearest = int(np.argmin(known_clear))
            if float(known_clear[nearest]) < standoff:
                # Repel smoothly from all obstacles inside standoff.
                inside = known & (clear < standoff)
                weights = (standoff - clear[inside])[:, None]
                push = -np.sum(dirs[inside] * weights, axis=0)
                pn = float(np.linalg.norm(push))
                if pn > 1e-6:
                    u_push = push / pn
                    # Only push if push direction does not move closer to another close bin.
                    s_push, unk_push = corridor_clearance(dirs, bins, clear, u_push, standoff * 0.85)
                    if not unk_push and s_push > -0.05:
                        v[:2] = u_push * min(0.14, max(0.06, 0.35 * (standoff - float(known_clear[nearest]))))
                    else:
                        v[:2] = 0.0
                else:
                    v[:2] = 0.0
                v[2] = 0.0
                return v, 0.0, False

        speed = float(np.linalg.norm(v[:2]))
        if speed > 1e-3:
            u = v[:2] / speed
            s_max, blocked_unk = corridor_clearance(dirs, bins, clear, u, standoff)
            v[:2] = limit(v[:2], max(0.0, s_max * 0.85))
            return v, s_max, blocked_unk
        return v, 8.0, False

    def step(self, t, home, yaw, h, bins, mapped=None, fix=None, fresh=True,
             pilot=False, overhead=False):
        """Compute 20 Hz NED velocity command [vn, ve, vd, yaw_rate].

        home and mapped point from current IMU to home in N,E metres.
        bins are 72 obstacle_px4 body-FRD centimetres (65535 = unknown).
        """
        cfg = self.cfg
        if pilot:
            self.phase = 'cancel'
            self.reason = 'pilot takeover'
        if self.phase in ('hold', 'land', 'cancel'):
            self._prev_vxy = np.zeros(2, dtype=np.float64)
            return np.zeros(4, dtype=np.float64)

        # Track pad telemetry snapshot.
        self.last_pad_locked = bool(fix and fix.get('locked'))
        self.last_pad_ids = list(fix.get('ids', [])) if fix else []

        if (not fresh or home is None or bins is None or len(bins) != NB
                or not np.isfinite([home[0], home[1], yaw, h]).all()
                or not np.isfinite(bins).all()
                or h < 0.12
                or (mapped is not None and not np.isfinite(mapped).all())):
            return self.stop('stale or invalid inputs')

        # Range-discontinuity recovery climb (ONLY when overhead clearance is verified).
        if self.phase == 'recover':
            if not overhead or t >= self.until:
                return self.stop('range edge')
            if h >= self.target:
                if self.resume_after_recover:
                    self.phase = 'recover_verify'
                    self._recover_verify_t = t
                    self.prev_h = h
                    return np.zeros(4, dtype=np.float64)
                return self.stop('range edge')
            self.prev_h = h
            return np.array([0.0, 0.0, -cfg['climb_speed_ms'], 0.0], dtype=np.float64)

        if self.phase == 'recover_verify':
            if self.prev_h is not None and abs(h - self.prev_h) > 0.04:
                return self.stop('range unstable after recovery')
            self.prev_h = h
            if t - self._recover_verify_t >= 1.0:
                if fix and fix.get('locked'):
                    self._emit('range stable and pad relocked, resuming acquire')
                    self.phase = 'acquire'
                    self.arrival = t
                else:
                    return self.stop('range edge, no central floor lock')
            return np.zeros(4, dtype=np.float64)

        if (self.phase == 'descend' and self.prev_h is not None
                and abs(h - self.prev_h) > cfg['range_jump_m']):
            if not overhead:
                return self.stop('range edge, overhead unknown')
            self.phase = 'recover'
            self.target = h + cfg['recover_climb_m']
            self.until = t + cfg['recover_timeout_s']
            self._emit('range jump %.2f m -> %.2f m, climbing %.2f m' % (
                self.prev_h, h, cfg['recover_climb_m']))
            self.prev_h = h
            return np.zeros(4, dtype=np.float64)

        if (self.phase == 'acquire' and self.prev_h is not None
                and abs(h - self.prev_h) > cfg['range_jump_m'] + 0.03):
            # Range discontinuity before descent: wait/reject rather than descending onto edge.
            self.prev_h = h
            return self.stop('range edge at acquire')

        self.prev_h = h
        v = np.zeros(4, dtype=np.float64)
        angles = yaw + _BIN_ANGLES
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))
        bins_arr = np.asarray(bins, dtype=np.int64)
        clear = np.where(bins_arr == UNKNOWN_CM, 0.0, bins_arr * 0.01)

        home_vec = np.asarray(home, dtype=np.float64)[:2]
        cur = -home_vec  # Current position in continuous EKF home frame.
        goal_vec = np.asarray(mapped if mapped is not None else home_vec, dtype=np.float64)[:2]
        goal_pos = cur + goal_vec  # Target home point in current EKF frame.
        distance = float(np.linalg.norm(goal_vec))
        self.last_home_dist = distance

        # Update persistent 2D obstacle map during transit phases, and project
        # remembered depth-only cells (low tables) onto side/rear bins.
        if self.phase in ('face', 'retrace', 'return', 'detour', 'climb_over'):
            self._map.update(t, cur, yaw, bins_arr, clear)
            bins_arr, clear = self._map.merge_depth_memory(t, cur, yaw, bins_arr, clear)

        # Controlled climb-over phase (only reachable when overhead=True).
        if self.phase == 'climb_over':
            if not overhead:
                return self.stop('climb-over aborted, overhead unknown')
            if h >= self._climb_target - 0.05:
                self.phase = 'return'
                self._detour_wps = []
                self._last_plan_t = -1e9
                self._last_progress_t = t
                return np.zeros(4, dtype=np.float64)
            v[2] = -cfg['climb_speed_ms']
            return v

        # Transit phases: face, retrace, return, detour.
        if self.phase in ('face', 'retrace', 'return', 'detour'):
            standoff = cfg['standoff_m']
            # Return smoothly to nominal cruise height once near home after a climb-over.
            if self.target_height > self.height and distance < 2.0:
                self.target_height = self.height
            v[2] = float(np.clip(h - self.target_height,
                                 -cfg['climb_speed_ms'], cfg['climb_speed_ms']))

            if distance < cfg['home_reach_m'] and abs(h - self.height) < cfg['height_reach_m']:
                self.phase = 'align'
                self._detour_wps = []
            else:
                # Track progress for stagnation / dead-end detection (ignore initial in-place face turn).
                if self.phase == 'face' or self._best_goal_dist is None or distance < self._best_goal_dist - 0.15:
                    if self._best_goal_dist is None or distance < self._best_goal_dist:
                        self._best_goal_dist = distance
                    self._last_progress_t = t
                elif t - self._last_progress_t > cfg['stagnation_timeout_s']:
                    return self._handle_dead_end(
                        t, h, overhead, 'route blocked (stagnation / dead end)')

                # Determine current high-level target (breadcrumb or home).
                crumb_wp = None
                if self._rel_crumbs and self._crumb_idx >= 0:
                    crumb_wp = self._select_breadcrumb_target(
                        cur, goal_pos, dirs, bins_arr, clear, standoff)
                nav_target = crumb_wp if crumb_wp is not None else goal_pos
                direct_vec = nav_target - cur
                direct_dist = float(np.linalg.norm(direct_vec))

                # Check whether the direct swept corridor to nav_target is clear
                # in BOTH live bins and the persistent obstacle map.
                direct_clear = True
                direct_unk = False
                if direct_dist > 0.10:
                    u_dir = direct_vec / direct_dist
                    s_dir, direct_unk = corridor_clearance(dirs, bins_arr, clear, u_dir, standoff)
                    if direct_unk:
                        direct_clear = False
                    elif s_dir < min(direct_dist - 0.05, 2.8):
                        direct_clear = False
                    elif not self._map.segment_clear(cur, nav_target, standoff - 0.05, max_dist=min(direct_dist, 3.2)):
                        direct_clear = False

                # Decide between direct return/retrace and A* detour.
                if direct_unk:
                    # Unknown forward sector: freeze forward motion, wait before holding.
                    self._detour_wps = []
                    if self.block is None:
                        self.block = t
                    elif t - self.block > cfg['block_hold_s']:
                        return self.stop('forward sector unknown')
                    step_target = nav_target
                elif direct_clear:
                    self.block = None
                    self._dead_end_t = None
                    self._detour_wps = []
                    step_target = nav_target
                    if self.phase == 'detour':
                        self.phase = 'retrace' if (crumb_wp is not None and self._crumb_idx > 0) else 'return'
                else:
                    # Obstacle blocks direct corridor -> plan A* detour!
                    self.block = None
                    # Drop reached detour waypoints.
                    while (self._detour_wps
                           and float(np.linalg.norm(self._detour_wps[0] - cur)) < cfg['detour_reach_m']):
                        self._detour_wps.pop(0)

                    # Check whether current detour leg is blocked (forces immediate replan).
                    leg_blocked = not self._detour_wps
                    if self._detour_wps:
                        d_wp = self._detour_wps[0] - cur
                        dw_n = float(np.linalg.norm(d_wp))
                        if dw_n > 0.10:
                            sw, sw_unk = corridor_clearance(dirs, bins_arr, clear, d_wp / dw_n, standoff)
                            if (sw_unk or sw < min(dw_n - 0.05, 0.35)
                                    or not self._map.segment_clear(cur, self._detour_wps[0], standoff - 0.04, max_dist=dw_n)):
                                leg_blocked = True

                    periodic = (t - self._last_plan_t >= cfg['replan_period_s'])
                    plan_stalled = False
                    if leg_blocked or periodic:
                        self._last_plan_t = t
                        # Plan with grid-quantization margin (+0.16 m) so waypoints stay
                        # strictly outside the 20 Hz reactive safety shield.
                        plan_r = standoff + cfg['plan_margin_m']
                        plan_tgt = goal_pos if crumb_wp is None else nav_target
                        wps, status = self._map.plan(
                            cur, plan_tgt, plan_r, cfg['soft_standoff_m'],
                            soft_weight=cfg['soft_weight'],
                            max_expansions=cfg['max_expansions'],
                            horizon_m=cfg['plan_horizon_m'])
                        if status != 'ok':
                            wps, status = self._map.plan(
                                cur, plan_tgt, standoff, cfg['soft_standoff_m'],
                                soft_weight=cfg['soft_weight'] * 1.5,
                                max_expansions=cfg['max_expansions'],
                                horizon_m=cfg['plan_horizon_m'])
                        if status != 'ok' and cfg['min_standoff_m'] < standoff:
                            wps, status = self._map.plan(
                                cur, plan_tgt, cfg['min_standoff_m'], cfg['soft_standoff_m'],
                                soft_weight=cfg['soft_weight'] * 2.0,
                                max_expansions=cfg['max_expansions'],
                                horizon_m=cfg['plan_horizon_m'])
                        if status != 'ok' and crumb_wp is not None:
                            # If breadcrumb target itself is blocked, try planning directly to home.
                            wps, status = self._map.plan(
                                cur, goal_pos, plan_r, cfg['soft_standoff_m'],
                                soft_weight=cfg['soft_weight'],
                                max_expansions=cfg['max_expansions'],
                                horizon_m=cfg['plan_horizon_m'])
                        if status != 'ok' or not wps:
                            # Debounce transient 1-frame noise/drift replan misses by
                            # block_hold_s (2.0 s) before declaring a true dead end.
                            if self._dead_end_t is None:
                                self._dead_end_t = t
                            if (t - self._dead_end_t) >= cfg['block_hold_s']:
                                return self._handle_dead_end(
                                    t, h, overhead, 'route blocked (no clear detour)')
                            if leg_blocked:
                                self._detour_wps = []
                                plan_stalled = True
                        else:
                            self._dead_end_t = None
                            # Hysteresis: on a periodic refresh while current leg is still clear,
                            # do not flip to the opposite side of a symmetric obstacle.
                            accept = leg_blocked or not self._detour_wps
                            if not accept:
                                old_v = self._detour_wps[0] - cur
                                new_v = wps[0] - cur
                                on, nn = float(np.linalg.norm(old_v)), float(np.linalg.norm(new_v))
                                if on < 0.10 or nn < 0.10 or float(np.dot(old_v, new_v)) / (on * nn) > 0.5:
                                    accept = True
                            if accept:
                                self._detour_wps = wps
                            if self.phase != 'detour':
                                self.phase = 'detour'
                                if not self._detour_announced:
                                    self._emit('obstacle detour active')
                                    self._detour_announced = True

                    step_target = (cur if (plan_stalled or not self._detour_wps)
                                   else self._detour_wps[0])

                step_vec = step_target - cur
                step_dist = float(np.linalg.norm(step_vec))
                if step_dist > 0.05:
                    # Near verified-clear home (<= 0.75 m, e.g. after lidar-map drift snap),
                    # creep gently onto home while pre-aligning to landing heading rather than
                    # burning 13 s on an in-place 180-deg turn. Still protected by direct_clear,
                    # persistent depth memory, and the 20 Hz swept-corridor safety shield.
                    near_home_creep = (
                        self.phase in ('return', 'retrace') and crumb_wp is None
                        and direct_clear and not direct_unk and distance <= 0.75
                    )
                    if near_home_creep:
                        err_h = wrap(self.heading - yaw)
                        v[3] = float(np.clip(err_h, -cfg['yaw_rate_max_rads'], cfg['yaw_rate_max_rads']))
                        if abs(v[2]) < 0.08:
                            v[:2] = limit(step_vec * 0.90, 0.24)
                    else:
                        wanted = math.atan2(step_vec[1], step_vec[0])
                        err = wrap(wanted - yaw)
                        v[3] = float(np.clip(err, -cfg['yaw_rate_max_rads'], cfg['yaw_rate_max_rads']))
                        # Turn to face travel direction so forward D430 depth cone leads motion.
                        yaw_gate = (cfg['face_yaw_tol_rad'] if self.phase == 'face'
                                    else cfg['move_yaw_tol_rad'])
                        if abs(err) < yaw_gate and abs(v[2]) < 0.08 and not direct_unk:
                            if self.phase == 'face':
                                self.phase = ('retrace' if (crumb_wp is not None and self._crumb_idx > 0)
                                              else 'return')
                            base_spd = (cfg['detour_speed_ms'] if self.phase == 'detour'
                                        else (cfg['retrace_speed_ms'] if self.phase == 'retrace'
                                              else cfg['cruise_speed_ms']))
                            # Gently taper speed during mild heading adjustments.
                            spd = base_spd * max(0.35, math.cos(err))
                            v[:2] = limit(step_vec * 0.90, spd)

        # Heading alignment over home before pad acquisition. Hold XY gently onto
        # goal_vec (360-deg lidar-map home when available) so flow bias during the
        # ~12 s 180-deg turn cannot walk the vehicle off-pad toward nearby obstacles.
        if self.phase == 'align':
            v[:2] = limit(goal_vec * 0.8, cfg['land_xy_speed_ms'])
            v[2] = float(np.clip(h - self.height, -cfg['climb_speed_ms'], cfg['climb_speed_ms']))
            err = wrap(self.heading - yaw)
            v[3] = float(np.clip(err, -cfg['yaw_rate_max_rads'], cfg['yaw_rate_max_rads']))
            if abs(err) < cfg['align_yaw_tol_rad'] and abs(h - self.height) < cfg['height_reach_m']:
                self.phase = 'acquire'
                self.arrival = t

        # Precision landing acquisition and descent (3-tier policy):
        #   Tier 1 (Pad locked): precision visual descent to land_handoff_h_m (0.30 m) -> AUTO_LAND.
        #   Tier 2 (Lidar-map fallback): center at >= 0.60 m (safe optical-flow height),
        #     commit straight to continuous AUTO_LAND at fallback_land_handoff_h_m (0.60 m)
        #     without hovering in ground effect (< 0.55 m).
        #   Tier 3 (No pad & no map, clear spot): if allow_clear_home_land, all 72 bins
        #     known & >= standoff_m, h >= 0.50 m, and |home_vec| <= 0.30 m -> center at
        #     >= 0.60 m and commit straight to continuous AUTO_LAND on EKF home.
        if self.phase in ('acquire', 'descend'):
            if np.any(clear < cfg['standoff_m']):
                return self.stop('descent clearance unknown or obstructed')
            if not self.fallback and fix and fix.get('locked'):
                land_goal = np.array([fix['n'], fix['e']], dtype=np.float64)
                max_pad_off = min(1.35, max(cfg['pad_max_offset_m'], 1.35 * h))
                if not np.isfinite(land_goal).all() or float(np.linalg.norm(land_goal)) > max_pad_off:
                    return self.stop('implausible pad fix')
                self.lost = None
                self._landing_tier = 'pad'
                if self.lock is None:
                    self.lock = t
            elif self.phase == 'acquire' and (t - self.arrival) < cfg['acquire_timeout_s']:
                self._prev_vxy = np.zeros(2, dtype=np.float64)
                return v
            elif self.lock is not None:
                # Losing an established pad lock freezes descent immediately; never
                # silently downgrade to map/EKF landing after losing an active pad lock.
                if self.lost is None:
                    self.lost = t
                if (t - self.lost) > cfg['pad_lost_timeout_s']:
                    return self.stop('pad lost')
                self._prev_vxy = np.zeros(2, dtype=np.float64)
                return v
            elif mapped is not None and not self._ekf_home_fallback:
                # Tier 2: Takeoff lidar-map fallback (no low-altitude hover < 0.60 m).
                self.map_lost = None
                if not self.fallback:
                    self._emit('No pad lock. Landing at lidar-map home.')
                self.fallback = True
                self._landing_tier = 'map'
                land_goal = np.asarray(mapped, dtype=np.float64)[:2]
            else:
                if self.fallback and not self._ekf_home_fallback:
                    # Transient ICP drop during established Tier-2 descent: freeze briefly first.
                    if self.map_lost is None:
                        self.map_lost = t
                    if (t - self.map_lost) <= cfg['map_lost_timeout_s']:
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return v
                all_clear = bool(np.all((bins_arr != UNKNOWN_CM) & (clear >= cfg['standoff_m'])))
                home_err = float(np.linalg.norm(home_vec))
                if (cfg['allow_clear_home_land'] and all_clear
                        and h >= cfg['clear_home_min_h_m']
                        and home_err <= cfg['clear_home_max_err_m']):
                    # Tier 3: No pad/map, verified clear 360-deg spot near EKF home ->
                    # center at safe height (>= 0.60 m) and commit straight to AUTO_LAND.
                    if not self._ekf_home_fallback:
                        self._emit('No pad/map — landing spot clear, committing AUTO_LAND on EKF home')
                    self.fallback = True
                    self._ekf_home_fallback = True
                    self._landing_tier = 'ekf_clear'
                    land_goal = home_vec
                else:
                    return self.stop('no pad or map')

            v[:2] = limit(land_goal * 0.9, cfg['land_xy_speed_ms'])
            land_err = float(np.linalg.norm(land_goal))
            if self._ekf_home_fallback:
                # Tier 3: center at safe height (>= 0.60 m) and commit directly to AUTO_LAND
                # without ever hovering at low altitude.
                v[2] = 0.0
                if land_err <= cfg['fallback_center_tol_m']:
                    self.phase = 'land'
                    self._prev_vxy = np.zeros(2, dtype=np.float64)
                    return np.zeros(4, dtype=np.float64)
            elif self.fallback:
                # Tier 2: lidar-map fallback — center at >= 0.60 m, descend smoothly down to
                # fallback_land_handoff_h_m (0.60 m), and commit directly to AUTO_LAND
                # (never pause/hover in ground effect < 0.55 m chasing ICP jitter).
                fb_h = cfg['fallback_land_handoff_h_m']
                fb_tol = cfg['fallback_center_tol_m']
                if self.phase == 'descend' and h <= fb_h and land_err <= 0.20:
                    self.phase = 'land'
                    self._prev_vxy = np.zeros(2, dtype=np.float64)
                    return np.zeros(4, dtype=np.float64)
                if land_err <= fb_tol:
                    if h <= fb_h:
                        self.phase = 'land'
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return np.zeros(4, dtype=np.float64)
                    self.phase = 'descend'
                    v[2] = cfg['descend_speed_ms']
                elif self.phase == 'descend':
                    v[2] = 0.0
            else:
                # Tier 1: precision AprilTag pad descent down to land_handoff_h_m (0.30 m).
                if self.phase == 'descend' and h <= cfg['land_handoff_h_m'] and land_err <= 0.20:
                    self.phase = 'land'
                    self._prev_vxy = np.zeros(2, dtype=np.float64)
                    return np.zeros(4, dtype=np.float64)
                if land_err < cfg['center_tol_m']:
                    self.phase = 'descend'
                    v[2] = cfg['descend_speed_ms']
                    if h <= cfg['land_handoff_h_m']:
                        self.phase = 'land'
                        self._prev_vxy = np.zeros(2, dtype=np.float64)
                        return np.zeros(4, dtype=np.float64)
                elif self.phase == 'descend':
                    # Centered drifted outside tolerance while descending -> freeze vd until re-centered.
                    v[2] = 0.0

        # Smooth acceleration slew limiter (<= MPC_ACC_HOR) to limit tilt & ESC
        # current transients; never delays deceleration or safety-shield braking.
        dt = 0.05 if self._prev_t is None else max(0.01, min(0.25, float(t) - self._prev_t))
        self._prev_t = float(t)
        if float(np.linalg.norm(v[:2])) > float(np.linalg.norm(self._prev_vxy)):
            dv = v[:2] - self._prev_vxy
            max_dv = cfg['max_accel_xy_ms2'] * dt
            dv_n = float(np.linalg.norm(dv))
            if dv_n > max_dv:
                v[:2] = self._prev_vxy + dv * (max_dv / dv_n)

        # Apply 20 Hz reactive swept-corridor safety shield on every non-terminal output.
        v, s_max, blocked_unk = self._apply_safety_shield(
            v, dirs, bins_arr, clear, cfg['standoff_m'])
        self._prev_vxy = v[:2].copy()
        if blocked_unk and self.phase in ('face', 'retrace', 'return', 'detour'):
            if self.block is None:
                self.block = t
            elif t - self.block > cfg['block_hold_s']:
                return self.stop('forward sector unknown')
        return v

    def step_exec(self, obs):
        """Shared Offboard Executive adapter matching contract #8.

        obs keys: t, pos_ned, yaw, h, bins, home (HomeRecord), mapped, fix,
                  fresh, bins_fresh, h_valid, pilot_override, overhead_clear,
                  breadcrumbs (optional).
        """
        home_rec = obs.get('home')
        pos_ned = obs.get('pos_ned')
        t = float(obs['t'])
        yaw = float(obs['yaw'])
        h = float(obs['h'])
        bins = obs.get('bins')
        fresh = bool(obs.get('fresh', True)) and bool(obs.get('bins_fresh', True)) and bool(obs.get('h_valid', True))
        pilot = bool(obs.get('pilot_override', False))
        overhead = bool(obs.get('overhead_clear', False))

        # Lazily ingest breadcrumbs on first executive tick if not pre-loaded.
        if not self._rel_crumbs and obs.get('breadcrumbs') and home_rec and home_rec.get('valid'):
            self.set_breadcrumbs(obs['breadcrumbs'], home_ne=(home_rec['n'], home_rec['e']))

        home_vec = None
        if home_rec and home_rec.get('valid') and pos_ned is not None and len(pos_ned) >= 2:
            if np.isfinite([home_rec['n'], home_rec['e'], pos_ned[0], pos_ned[1]]).all():
                home_vec = np.array([home_rec['n'] - pos_ned[0],
                                     home_rec['e'] - pos_ned[1]], dtype=np.float64)

        v = self.step(
            t, home_vec, yaw, h, bins,
            mapped=obs.get('mapped'),
            fix=obs.get('fix'),
            fresh=fresh,
            pilot=pilot,
            overhead=overhead,
        )

        if self.phase == 'cancel':
            mode = 'cancel'
        elif self.phase == 'land':
            mode = 'land'
        elif self.phase == 'hold':
            mode = 'hold'
        else:
            mode = 'vel_ned'

        return {
            'mode': mode,
            'vn': float(v[0]),
            've': float(v[1]),
            'vd': float(v[2]),
            'yaw_rate': float(v[3]),
            'pn': None,
            'pe': None,
            'pd': None,
            'yaw': None,
            'phase': self.phase,
            'reason': self.reason,
            'fallback': bool(self.fallback),
            'request_land': self.phase == 'land',
            'request_hold': self.phase == 'hold',
            'request_rth': False,
            'done': self.phase in ('land', 'cancel'),
            'events': list(self.events),
            'meta': self.status_dict(),
        }


class RthHandoverGate(object):
    """Pure-Python PX4 v1.18 Offboard Handover state machine for RTH verification.

    Enforces docs/rth-precision-land.md handover semantics:
    - Never arms the FC.
    - Entry allowed ONLY from airborne Position mode with SB middle, valid
      home/local position/sensors, and centered sticks.
    - Pre-streams 20 Hz OffboardControlMode + current-pose TrajectorySetpoint
      for 2.0 s before issuing VEHICLE_CMD_DO_SET_MODE (1, 6).
    - Requires command acceptance + nav_state == OFFBOARD before commanding RTH.
    - Immediately cancels and stops streaming on fast stick override
      (MAN_OVERRIDE_SPD), SB down (Land), SB up (Takeoff/Hold), or any
      unexpected mode change. Requires a fresh request after cancel.
    """

    NAV_POSCTL = 2
    NAV_AUTO_TAKEOFF = 17
    NAV_AUTO_LOITER = 4
    NAV_OFFBOARD = 14
    NAV_AUTO_LAND = 18

    def __init__(self, prestream_s=2.0, ack_timeout_s=2.0, man_override_spd=1.0,
                 stick_deadband=0.14, stick_override_thresh=0.25, sensor_timeout_s=0.5):
        self.prestream_s = float(prestream_s)
        self.ack_timeout_s = float(ack_timeout_s)
        self.man_override_spd = float(man_override_spd)
        self.stick_deadband = float(stick_deadband)
        self.stick_override_thresh = float(stick_override_thresh)
        self.sensor_timeout_s = float(sensor_timeout_s)
        self.state = 'IDLE'
        self.reason = ''
        self.stream_active = False
        self.prestream_t0 = None
        self.mode_req_t0 = None
        self.mode_cmd_sent = False
        self.ack_ok = False
        self.hold_pose = None
        self._prev_sticks = None
        self._prev_t = None
        self._request_latched = False
        self.nav = None

    def _stick_moving_fast(self, t, sticks):
        if sticks is None:
            return False
        s = np.asarray(sticks, dtype=np.float64)
        if not np.isfinite(s).all():
            return True
        if float(np.max(np.abs(s[:2]))) >= self.stick_override_thresh:
            return True
        if len(s) >= 4 and abs(s[3]) >= self.stick_override_thresh:
            return True
        if self._prev_sticks is not None and self._prev_t is not None:
            dt = float(t) - self._prev_t
            if 1e-4 < dt < 0.5:
                rate = float(np.max(np.abs(s[:2] - self._prev_sticks[:2]))) / dt
                if rate >= self.man_override_spd:
                    return True
        return False

    def _sticks_centered(self, sticks):
        if sticks is None:
            return False
        s = np.asarray(sticks, dtype=np.float64)
        if len(s) < 4 or not np.isfinite(s).all():
            return False
        # Roll, pitch, yaw centered around 0; throttle centered around 0 (or 0.5 if [0..1]).
        return (abs(s[0]) <= self.stick_deadband and abs(s[1]) <= self.stick_deadband
                and abs(s[3]) <= self.stick_deadband)

    def check_entry(self, armed, landed, nav_state, sb_pos, home_rec, pos_valid,
                    sensors_fresh, sticks, h):
        fails = []
        if not armed:
            fails.append('disarmed')
        if landed or not np.isfinite(h) or h < 0.35:
            fails.append('not_airborne')
        if nav_state != self.NAV_POSCTL:
            fails.append('not_posctl')
        if sb_pos != 'mid':
            fails.append('sb_not_mid')
        if not (home_rec and home_rec.get('valid')):
            fails.append('home_invalid')
        if not pos_valid:
            fails.append('local_pos_invalid')
        if not sensors_fresh:
            fails.append('sensors_stale')
        if not self._sticks_centered(sticks):
            fails.append('sticks_not_centered')
        return len(fails) == 0, fails

    def request_rth(self, t, armed, landed, nav_state, sb_pos, home_rec, pos_ned,
                    yaw, h, pos_valid, sensors_fresh, sticks,
                    cruise_height=1.05, breadcrumbs=None, params=None):
        """Request RTH entry. Never arms. Fails cleanly if preconditions unmet."""
        ok, fails = self.check_entry(
            armed, landed, nav_state, sb_pos, home_rec, pos_valid, sensors_fresh, sticks, h)
        if not ok:
            self.state = 'REJECTED'
            self.reason = ','.join(fails)
            self.stream_active = False
            return False, self.reason

        self.nav = Return(home_rec['yaw'], height=cruise_height,
                          breadcrumbs=breadcrumbs, params=params)
        self.hold_pose = (float(pos_ned[0]), float(pos_ned[1]),
                          float(pos_ned[2]) if len(pos_ned) >= 3 else -float(h),
                          float(yaw))
        self.state = 'PRESTREAM'
        self.reason = ''
        self.stream_active = True
        self.prestream_t0 = float(t)
        self.mode_req_t0 = None
        self.mode_cmd_sent = False
        self.ack_ok = False
        self._request_latched = True
        self._prev_sticks = np.asarray(sticks, dtype=np.float64).copy()
        self._prev_t = float(t)
        return True, 'prestream'

    def notify_mode_ack(self, accepted):
        if self.state == 'WAIT_OFFBOARD':
            if accepted:
                self.ack_ok = True
            else:
                self._abort('offboard_rejected')

    def _abort(self, reason, cancelled=False):
        self.state = 'CANCELLED' if cancelled else 'ABORTED'
        self.reason = str(reason)
        self.stream_active = False
        self._request_latched = False
        if self.nav is not None and cancelled:
            self.nav.phase = 'cancel'
            self.nav.reason = self.reason

    def step(self, t, armed, landed, nav_state, sb_pos, sticks, obs,
             fc_hb_age=0.0):
        """Advance handover gate one 20 Hz tick.

        Returns dict:
          state, stream_active, control_mode ('none'|'position'|'velocity'),
          setpoint (dict|None), send_cmd (tuple|None), rth_out (dict|None), reason
        """
        t = float(t)
        out = {
            'state': self.state,
            'stream_active': False,
            'control_mode': 'none',
            'setpoint': None,
            'send_cmd': None,
            'rth_out': None,
            'reason': self.reason,
        }
        if self.state in ('IDLE', 'REJECTED', 'ABORTED', 'CANCELLED', 'DONE'):
            self._prev_sticks = None if sticks is None else np.asarray(sticks, dtype=np.float64).copy()
            self._prev_t = t
            return out

        # Check heartbeat / arming / pilot takeover in all active/entering states.
        if not armed:
            self._abort('disarmed', cancelled=True)
            out['state'], out['reason'] = self.state, self.reason
            return out

        if sb_pos == 'down':
            self._abort('pilot_sb_land', cancelled=True)
            out['state'], out['reason'] = self.state, self.reason
            return out

        if sb_pos == 'up':
            self._abort('pilot_sb_takeoff_hold', cancelled=True)
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self._stick_moving_fast(t, sticks):
            self._abort('pilot_stick_override', cancelled=True)
            out['state'], out['reason'] = self.state, self.reason
            return out

        self._prev_sticks = None if sticks is None else np.asarray(sticks, dtype=np.float64).copy()
        self._prev_t = t

        if fc_hb_age > self.sensor_timeout_s:
            self._abort('fc_heartbeat_lost', cancelled=False)
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self.state == 'PRESTREAM':
            if nav_state != self.NAV_POSCTL:
                self._abort('mode_changed_during_prestream', cancelled=True)
                out['state'], out['reason'] = self.state, self.reason
                return out
            out['stream_active'] = True
            out['control_mode'] = 'position'
            out['setpoint'] = {
                'pn': self.hold_pose[0], 'pe': self.hold_pose[1],
                'pd': self.hold_pose[2], 'yaw': self.hold_pose[3],
                'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0,
            }
            if t - self.prestream_t0 >= self.prestream_s:
                self.state = 'WAIT_OFFBOARD'
                self.mode_req_t0 = t
                self.mode_cmd_sent = True
                # PX4 VEHICLE_CMD_DO_SET_MODE (176), param1=1 (custom), param2=6 (OFFBOARD)
                out['send_cmd'] = ('DO_SET_MODE', 1, 6, 0)
            out['state'] = self.state
            return out

        if self.state == 'WAIT_OFFBOARD':
            out['stream_active'] = True
            out['control_mode'] = 'position'
            out['setpoint'] = {
                'pn': self.hold_pose[0], 'pe': self.hold_pose[1],
                'pd': self.hold_pose[2], 'yaw': self.hold_pose[3],
                'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0,
            }
            if self.ack_ok and nav_state == self.NAV_OFFBOARD:
                self.state = 'ACTIVE'
            elif t - self.mode_req_t0 > self.ack_timeout_s:
                self._abort('offboard_timeout', cancelled=False)
                out['stream_active'] = False
                out['control_mode'] = 'none'
                out['setpoint'] = None
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self.state == 'ACTIVE':
            if nav_state != self.NAV_OFFBOARD:
                self._abort('pilot_or_fc_mode_change', cancelled=True)
                out['state'], out['reason'] = self.state, self.reason
                return out
            rth_out = self.nav.step_exec(obs)
            out['rth_out'] = rth_out
            if rth_out['mode'] == 'cancel':
                self._abort(rth_out['reason'] or 'cancelled', cancelled=True)
            elif rth_out['request_land']:
                self.state = 'LANDING'
                self.stream_active = True
                out['stream_active'] = True
                out['control_mode'] = 'velocity'
                out['setpoint'] = {'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0}
                # PX4 VEHICLE_CMD_DO_SET_MODE (176), param1=1, param2=4 (AUTO), param3=6 (LAND)
                out['send_cmd'] = ('DO_SET_MODE', 1, 4, 6)
            elif rth_out['request_hold']:
                self.state = 'HOLDING'
                self.reason = rth_out['reason']
                out['stream_active'] = True
                out['control_mode'] = 'velocity'
                out['setpoint'] = {'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0}
            else:
                out['stream_active'] = True
                out['control_mode'] = 'velocity'
                out['setpoint'] = {
                    'vn': rth_out['vn'], 've': rth_out['ve'],
                    'vd': rth_out['vd'], 'yaw_rate': rth_out['yaw_rate'],
                }
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self.state == 'HOLDING':
            if nav_state != self.NAV_OFFBOARD:
                self._abort('pilot_takeover_from_hold', cancelled=True)
                out['state'], out['reason'] = self.state, self.reason
                return out
            out['stream_active'] = True
            out['control_mode'] = 'velocity'
            out['setpoint'] = {'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0}
            out['state'], out['reason'] = self.state, self.reason
            return out

        if self.state == 'LANDING':
            if nav_state == self.NAV_AUTO_LAND:
                # Auto.Land active on FC -> stop Offboard streaming.
                self.stream_active = False
                if landed:
                    self.state = 'DONE'
            elif nav_state != self.NAV_OFFBOARD:
                self._abort('pilot_takeover_during_land', cancelled=True)
            else:
                # Keep zero velocity stream briefly while FC switches to AUTO_LAND.
                out['stream_active'] = True
                out['control_mode'] = 'velocity'
                out['setpoint'] = {'vn': 0.0, 've': 0.0, 'vd': 0.0, 'yaw_rate': 0.0}
            out['state'], out['reason'] = self.state, self.reason
            return out

        return out
