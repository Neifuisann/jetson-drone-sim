"""XY fusion estimators for pos_supervisor.py (Python 3.6.9 + NumPy only, zero pymavlink/scipy/torch).

Contains:
  1. ShadowXY: lightweight legacy offset tracker for --fusion-shadow CSV logging (100% backward compatible).
  2. FusionEKF: 5-state Student-t / Huber robust EKF with Pairwise Consistent Measurement (PCM) Reset:
       state x = [dx, dy, dyaw, s_cos, s_sin]
         - (dx, dy, dyaw): map <- EKF NED XY + yaw offset
         - (s_cos, s_sin): online causal belly-camera velocity scale + mount yaw calibration
             s_belly     = hypot(s_cos, s_sin) in [0.75, 1.25]
             theta_belly = atan2(s_sin, s_cos) in [-20 deg, +20 deg]
       Supports all 5 sensor modalities (FC predict + VIO, belly_vel cal/outage, lidar rank-3,
       exact 1D cross-track lidar rank-2, degraded lidar_odom, and XFeat visual relocalization)
       with Joseph-form 5x5 covariance updates, strict symmetry/PD clamping, NaN/Inf fail-safety,
       and backward clock-jump resilience (< 0.05 ms/step laptop).
"""
import collections
import math

import numpy as np


def limited(x, y, limit):
    scale = min(1.0, limit / max(math.hypot(x, y), 1e-12))
    return x * scale, y * scale


class ShadowXY:
    HEADER = "t,x,y,offset_x,offset_y,fc_age_s,vio_age_s,lidar_age_s,vio_steps,fixes,skipped\n"

    def __init__(self, stale_vio=0.5, stale_lidar=0.9, bridge=2.5, bridge_odom=25.0):
        self.stale_vio, self.stale_lidar, self.bridge = stale_vio, stale_lidar, bridge
        self.bridge_odom = max(float(bridge), float(bridge_odom))
        self.fc = collections.deque(maxlen=160)
        self.steps = collections.deque(maxlen=80)
        self.vio_steps = self.fixes = self.skipped = 0
        self.belly_steps = self.odom_fixes = 0
        self.reset()

    def reset(self):
        self.fc.clear()
        self.steps.clear()
        self.prev = None
        self.prev_belly = None
        self.tv = self.tl = self.tb = self.to = self.last_motion = self.last_odom_bridge = -math.inf
        self.dx = self.dy = 0.0

    def _is_expired(self, t_ref, require_motion=True):
        if not math.isfinite(self.last_motion):
            return bool(require_motion)
        age_primary = t_ref - self.last_motion
        if age_primary <= self.bridge:
            return False
        # Stay alive past `bridge` ONLY while actively bridged by belly_vel / local-submap lidar_odom
        if math.isfinite(self.last_odom_bridge) and (t_ref - self.last_odom_bridge) <= self.stale_lidar:
            return age_primary > self.bridge_odom
        return True

    def position(self, now, stamp, x, y, epoch):
        """Reject foreign clock domains and old messages. Epoch changes on FC resets."""
        if not all(map(math.isfinite, (now, stamp, x, y))) or not -0.025 <= now - stamp <= 0.15:
            self.skipped += 1
            return
        if self.fc:
            t, _, _, old = self.fc[-1]
            if stamp <= t:
                self.skipped += 1
                return
            expired = self._is_expired(stamp, require_motion=False)
            if epoch != old or stamp - t > 0.15 or expired:
                self.reset()
        self.fc.append((stamp, x, y, epoch))

    def at(self, t):
        if not self.fc or t < self.fc[0][0] or t > self.fc[-1][0]:
            return None
        b = self.fc[-1]
        for a in reversed(self.fc):
            if a[0] <= t:
                f = (t - a[0]) / max(1e-9, b[0] - a[0])
                return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])
            b = a

    def on_vio(self, now, stamp, supervisor):
        vs = supervisor.vio_state
        if vs and vs["stamp"] == stamp and vs["usable"]:
            self.vio(now, stamp, vs["p_L"], supervisor.vio_R_al, supervisor.vio_sessions, vs["q"])
        else:
            self.prev = None

    def vio(self, now, t, p, rotation, session, quality):
        """Use raw VIO increments so a translation re-anchor cannot move the estimate."""
        e = self.at(t)
        if (e is None or t <= self.tv or not 0 <= now - t <= self.stale_vio or
                not all(map(math.isfinite, (p[0], p[1], quality, rotation[0][0], rotation[1][0])))):
            self.skipped += 1
            return
        self.tv = t
        old = self.prev
        self.prev = (t, p[0], p[1], e, session) if quality >= 50 else None
        if self.prev is None or old is None or old[4] != session or t - old[0] > 0.30:
            return
        dt = t - old[0]
        x, y = p[0] - old[1], p[1] - old[2]
        c, s = rotation[0][0], rotation[1][0]
        rx = c*x - s*y - (e[0] - old[3][0])
        ry = s*x + c*y - (e[1] - old[3][1])
        if math.hypot(rx, ry) > max(0.08, 0.8 * dt):
            self.prev = None
            self.skipped += 1
            return
        # Clip disagreement to 0.35 m/s. Do not integrate motion already covered by a fix.
        if t <= self.tl:
            return
        weight = min(1.0, quality / 100.0) * min(1.0, (t - self.tl) / dt)
        u, v = limited(rx, ry, 0.35 * dt)
        self.dx += weight * u
        self.dy += weight * v
        self.steps.append((max(old[0], self.tl), t, weight*u, weight*v))
        self.vio_steps += 1
        self.last_motion = max(self.last_motion, t)

    def lidar(self, now, fix):
        """Once per supervisor-approved match, after its outlier and two-scan relock gates."""
        t = fix["t"]
        e = self.at(t)
        if (e is None or t <= self.tl or not 0 <= now - t <= self.stale_lidar or
                not all(map(math.isfinite, (fix["x"], fix["y"], fix["inl"]))) or
                fix["rank"] not in (2, 3) or not 0.5 <= fix["inl"] <= 1):
            self.skipped += 1
            return
        rx, ry = fix["x"] - e[0] - self.dx, fix["y"] - e[1] - self.dy
        # Rewind the VIO part to scan time. Older lidar corrections are already included.
        for start, end, u, v in reversed(self.steps):
            if end <= t:
                break
            fraction = min(1.0, (end - t) / (end - start))
            rx += fraction*u
            ry += fraction*v
        if fix["rank"] == 2:
            normal = fix.get("u_ned")
            if normal is None or not abs(math.hypot(*normal) - 1.0) < 1e-3:
                self.skipped += 1
                return
            nx, ny = normal
            cross = nx*rx + ny*ry
            rx, ry = nx*cross, ny*cross
        # Time-based gain, 0.35-0.70 s time constant. Bound even a confirmed distant relock.
        dt = min(0.25, t - self.tl)
        gain = 1.0 - math.exp(-dt * fix["inl"] / 0.35)
        u, v = limited(gain*rx, gain*ry, 0.30 * dt)
        self.dx += u
        self.dy += v
        self.tl = t
        self.last_motion = max(self.last_motion, t)
        self.fixes += 1

    def belly_vel(self, now, stamp, vf, vr, yaw, std_v=0.15):
        """Integrate downward-camera body-FRD velocity (vf, vr) during VIO+lidar outages.

        Never cold-starts an unanchored estimate (requires prior VIO/lidar anchor). Compares
        belly displacement over dt against EKF displacement and accumulates bounded correction."""
        e = self.at(stamp)
        if (e is None or not math.isfinite(self.last_motion) or stamp <= self.tb
                or not 0.0 <= now - stamp <= self.stale_vio
                or not all(map(math.isfinite, (vf, vr, yaw, std_v)))
                or not 0.0 < std_v <= 0.60):
            self.skipped += 1
            return
        self.tb = stamp
        # Only bridge during a genuine VIO+lidar outage (never double-integrate between healthy VIO/lidar ticks)
        vio_gap_thr = min(self.stale_vio, 0.8 * self.bridge)
        lid_gap_thr = min(self.stale_lidar, 0.8 * self.bridge)
        if (stamp - self.tv) <= vio_gap_thr or (stamp - self.tl) <= lid_gap_thr:
            self.prev_belly = None
            return
        old = self.prev_belly
        cy, sy = math.cos(yaw), math.sin(yaw)
        vn = cy * vf - sy * vr
        ve = sy * vf + cy * vr
        self.prev_belly = (stamp, vn, ve, e)
        if old is None or stamp - old[0] > 0.35 or stamp <= old[0]:
            return
        dt = stamp - old[0]
        bn = 0.5 * (old[1] + vn) * dt
        be = 0.5 * (old[2] + ve) * dt
        rx = bn - (e[0] - old[3][0])
        ry = be - (e[1] - old[3][1])
        if math.hypot(rx, ry) > max(0.10, 0.70 * dt):
            self.prev_belly = None
            self.skipped += 1
            return
        weight = min(1.0, 0.15 / max(std_v, 0.15))
        u, v = limited(rx, ry, 0.25 * dt)
        self.dx += weight * u
        self.dy += weight * v
        self.steps.append((old[0], stamp, weight * u, weight * v))
        self.belly_steps += 1
        self.last_odom_bridge = max(self.last_odom_bridge, stamp)

    def lidar_odom(self, now, fix):
        """Fuse a local-submap lidar odometry fix dict during out-of-map VIO blackouts."""
        t = fix["t"]
        e = self.at(t)
        if (e is None or not math.isfinite(self.last_motion) or t <= self.to or t <= self.tl
                or not 0.0 <= now - t <= self.stale_lidar
                or not all(map(math.isfinite, (fix["x"], fix["y"], fix["inl"])))
                or fix["rank"] not in (2, 3) or not 0.45 <= fix["inl"] <= 1.0):
            self.skipped += 1
            return
        rx, ry = fix["x"] - e[0] - self.dx, fix["y"] - e[1] - self.dy
        for start, end, u, v in reversed(self.steps):
            if end <= t:
                break
            fraction = min(1.0, (end - t) / (end - start))
            rx += fraction * u
            ry += fraction * v
        if fix["rank"] == 2:
            normal = fix.get("u_ned")
            if normal is None or not abs(math.hypot(*normal) - 1.0) < 1e-3:
                self.skipped += 1
                return
            nx, ny = normal
            cross = nx * rx + ny * ry
            rx, ry = nx * cross, ny * cross
        dt = min(0.25, t - self.to) if math.isfinite(self.to) else 0.17
        gain = 1.0 - math.exp(-dt * fix["inl"] / 0.65)
        u, v = limited(gain * rx, gain * ry, 0.25 * dt)
        self.dx += u
        self.dy += v
        self.to = t
        self.last_odom_bridge = max(self.last_odom_bridge, t)
        self.odom_fixes += 1

    def estimate(self, now):
        if not self.fc or not -0.025 <= now - self.fc[-1][0] <= 0.15 or self._is_expired(now):
            return None
        _, x, y, _ = self.fc[-1]
        return x + self.dx, y + self.dy

    def row(self, now):
        x, y = self.estimate(now) or (math.nan, math.nan)
        fc_age = now - self.fc[-1][0] if self.fc else math.nan
        return "%.6f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%d,%d,%d\n" % (
            now, x, y, self.dx, self.dy, fc_age, now - self.tv, now - self.tl,
            self.vio_steps, self.fixes, self.skipped)


# ---------------------------------------------------------------------------
# 5-State Student-t / Huber Robust EKF + PCM-Reset (Python 3.6.9 + NumPy)
# ---------------------------------------------------------------------------

def _wrap_pi(a):
    return math.atan2(math.sin(a), math.cos(a))


def _se2_compose(a, b):
    """Compose SE(2) poses a = (ax, ay, ayaw) and b = (bx, by, byaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (
        a[0] + c * b[0] - s * b[1],
        a[1] + s * b[0] + c * b[1],
        _wrap_pi(a[2] + b[2]),
    )


def _se2_inv(p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return (-(c * p[0] + s * p[1]), s * p[0] - c * p[1], _wrap_pi(-p[2]))


def _se2_between(p_ekf, p_world):
    """Return SE(2) T_me such that _se2_compose(T_me, p_ekf) == p_world."""
    return _se2_compose(p_world, _se2_inv(p_ekf))


def _circular_median(angles):
    vals = [float(a) for a in angles if math.isfinite(float(a))]
    if not vals:
        return 0.0
    cs = sum(math.cos(a) for a in vals)
    sn = sum(math.sin(a) for a in vals)
    ref = math.atan2(sn, cs) if math.hypot(cs, sn) > 1e-9 else vals[0]
    diffs = sorted(_wrap_pi(a - ref) for a in vals)
    m = len(diffs)
    med = diffs[m >> 1] if (m & 1) else 0.5 * (diffs[(m >> 1) - 1] + diffs[m >> 1])
    return _wrap_pi(ref + med)


def _inv_sym_small(S):
    """Fast closed-form inverse for 1x1, 2x2, or 3x3 SPD innovation matrices (returns None if singular)."""
    m = S.shape[0]
    if m == 1:
        v = float(S[0, 0])
        if not math.isfinite(v) or v <= 1e-12:
            return None
        return np.array([[1.0 / v]], dtype=np.float64)
    if m == 2:
        a = float(S[0, 0])
        b = float(S[0, 1])
        c = float(S[1, 0])
        d = float(S[1, 1])
        det = a * d - b * c
        if not math.isfinite(det) or det <= 1e-14:
            return None
        inv_d = 1.0 / det
        return np.array([[d * inv_d, -b * inv_d], [-c * inv_d, a * inv_d]], dtype=np.float64)
    if m == 3:
        a, b, c = float(S[0, 0]), float(S[0, 1]), float(S[0, 2])
        d, e, f = float(S[1, 0]), float(S[1, 1]), float(S[1, 2])
        g, h, k = float(S[2, 0]), float(S[2, 1]), float(S[2, 2])
        A = e * k - f * h
        B = -(d * k - f * g)
        C = d * h - e * g
        det = a * A + b * B + c * C
        if not math.isfinite(det) or det <= 1e-14:
            return None
        inv_d = 1.0 / det
        D = -(b * k - c * h)
        E = a * k - c * g
        F = -(a * h - b * g)
        G = b * f - c * e
        H = -(a * f - c * d)
        K = a * e - b * d
        return np.array([
            [A * inv_d, D * inv_d, G * inv_d],
            [B * inv_d, E * inv_d, H * inv_d],
            [C * inv_d, F * inv_d, K * inv_d],
        ], dtype=np.float64)
    try:
        inv = np.linalg.inv(S)
        return inv if np.all(np.isfinite(inv)) else None
    except np.linalg.LinAlgError:
        return None


class FusionEKF(object):
    """5-state Student-t/Huber EKF with PCM-Reset and online causal belly calibration.

    State x = [dx, dy, dyaw, s_cos, s_sin]:
      - (dx, dy, dyaw): map <- EKF NED XY + yaw offset (p_map = p_ekf + [dx, dy], yaw_map = yaw_ekf + dyaw)
      - (s_cos, s_sin): causal belly velocity scale/rotation calibration:
            v_cal = [[s_cos, -s_sin], [s_sin, s_cos]] @ v_belly_body
            s_belly = hypot(s_cos, s_sin) in [0.75, 1.25], theta_belly = atan2(s_sin, s_cos) in [-20, +20] deg

    Pure Python 3.6.9 + NumPy (< 0.05 ms/step laptop). Joseph-form covariance updates with strict
    symmetry and positive-definite clamping. Resilient to NaN/Inf inputs and backward clock jumps.
    """

    CHI2_HARD = {1: 10.83, 2: 13.82, 3: 16.27}  # chi-squared 99.9% thresholds by measurement dim
    MAX_ABS_VEL = 15.0        # m/s physical sanity ceiling (rejects overflow / 1e100 poison)
    MAX_ABS_POS = 1e4         # m physical sanity ceiling
    MAX_ABS_TIME = 1e12       # s physical sanity ceiling
    MAX_ABS_YAW = 1e6         # rad physical sanity ceiling
    MIN_STD = 1e-4            # m or rad lower std bound
    MAX_STD = 100.0           # m or rad upper std bound
    MAX_AGE_S = 1e5           # s upper age bound
    BELLY_MAX_REF_SPEED = 4.0 # m/s max ref speed for online belly cal
    BELLY_MIN_SPEED = 0.15    # m/s min belly speed for online belly cal
    BELLY_MAX_SPEED = 4.5     # m/s max belly speed for online belly cal
    BELLY_RATIO_MIN = 0.65    # min spd_ref / spd_b ratio for online belly cal
    BELLY_RATIO_MAX = 1.50    # max spd_ref / spd_b ratio for online belly cal
    BELLY_MAX_STEP = 0.04     # max single-tick |delta s_cos|, |delta s_sin|

    def __init__(
        self,
        kernel="student_t",
        nu=4.0,
        huber_k=2.0,
        q_xy=0.06,
        q_yaw_deg=1.2,
        q_belly=0.002,
        p0_xy=0.50,
        p0_yaw_deg=8.0,
        p0_belly=0.18,
        s_min=0.75,
        s_max=1.25,
        theta_max_deg=20.0,
        pcm_min_n=3,
        pcm_pos_tol=0.30,
        pcm_yaw_tol_deg=6.0,
        pcm_window_s=5.0,
        pcm_min_span_s=0.30,
        belly_min_ref_speed=0.25,
        belly_cal_chi2=9.21,
        hard_gate_scale=1.0,
    ):
        if kernel not in ("student_t", "huber", "none"):
            raise ValueError("FusionEKF kernel must be student_t|huber|none (got %r)" % (kernel,))
        self.kernel = str(kernel)
        self.nu = max(1.0, float(nu))
        self.huber_k = max(0.5, float(huber_k))
        self.q_xy = max(1e-4, float(q_xy))
        self.q_yaw = math.radians(max(0.05, float(q_yaw_deg)))
        self.q_belly = max(0.0, float(q_belly))
        self.p0_xy = max(0.05, float(p0_xy))
        self.p0_yaw = math.radians(max(0.5, float(p0_yaw_deg)))
        self.p0_belly = max(0.01, float(p0_belly))
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.theta_max = math.radians(float(theta_max_deg))
        self.pcm_min_n = max(2, int(pcm_min_n))
        self.pcm_pos_tol = max(0.05, float(pcm_pos_tol))
        self.pcm_yaw_tol = math.radians(max(1.0, float(pcm_yaw_tol_deg)))
        self.pcm_window_s = max(0.5, float(pcm_window_s))
        self.pcm_min_span_s = max(0.0, float(pcm_min_span_s))
        self.belly_min_ref_speed = max(0.05, float(belly_min_ref_speed))
        self.belly_cal_chi2 = max(1.0, float(belly_cal_chi2))
        self.hard_gate_scale = max(0.25, float(hard_gate_scale))
        self._I5 = np.eye(5, dtype=np.float64)
        self.reset()

    def reset(self, keep_belly_cal=False):
        s_cos = float(self.x[3]) if (keep_belly_cal and hasattr(self, "x")) else 1.0
        s_sin = float(self.x[4]) if (keep_belly_cal and hasattr(self, "x")) else 0.0
        pb = self.P[3:5, 3:5].copy() if (keep_belly_cal and hasattr(self, "P")) else np.diag([
            self.p0_belly ** 2, self.p0_belly ** 2
        ])
        self.x = np.array([0.0, 0.0, 0.0, s_cos, s_sin], dtype=np.float64)
        self.P = np.diag([
            self.p0_xy ** 2, self.p0_xy ** 2, self.p0_yaw ** 2,
            float(pb[0, 0]), float(pb[1, 1]),
        ])
        self.P[3:5, 3:5] = pb
        self._enforce_pd()
        self.t = None
        self._fc_pos = [0.0, 0.0]
        self._fc_vel = [0.0, 0.0]
        self._fc_yaw = 0.0
        self._fc_hist = collections.deque(maxlen=240)  # (t, x, y, vx, vy, yaw)
        self._prev_vio = None     # (t, px, py, yaw, fc_x, fc_y, fc_yaw)
        self._last_belly_t = None
        self._pcm_buf = collections.deque(maxlen=12)  # (t, z_dx, z_dy, z_dyaw)
        self.pcm_resets = 0
        self.n_visual_fixes = 0
        self.n_lidar_r3 = 0
        self.n_lidar_r2 = 0
        self.n_lidar_odom = 0
        self.n_belly_cal = 0
        self.n_belly_outage = 0
        self.n_vio = 0
        self.n_outliers = 0
        self.n_skipped = 0
        self.last_visual_t = None
        self.last_visual_source = ""

    @property
    def reset_count(self):
        return int(self.pcm_resets)

    def _clamp_state(self):
        self.x[2] = _wrap_pi(float(self.x[2]))
        sc, ss = float(self.x[3]), float(self.x[4])
        if not (math.isfinite(sc) and math.isfinite(ss)):
            sc, ss = 1.0, 0.0
        s = math.hypot(sc, ss)
        th = math.atan2(ss, sc)
        s = max(self.s_min, min(self.s_max, s))
        th = max(-self.theta_max, min(self.theta_max, th))
        self.x[3] = s * math.cos(th)
        self.x[4] = s * math.sin(th)

    def _enforce_pd(self):
        """Guarantee P is strictly finite, symmetric, and positive definite with bounded variances."""
        if not np.all(np.isfinite(self.P)):
            self.P = np.diag([
                self.p0_xy ** 2, self.p0_xy ** 2, self.p0_yaw ** 2,
                self.p0_belly ** 2, self.p0_belly ** 2,
            ])
            return
        P = 0.5 * (self.P + self.P.T)
        # Fast Cholesky PD check (~3 us for 5x5); only pay eigh repair cost if needed
        diag_min = float(min(P[0, 0], P[1, 1], P[2, 2], P[3, 3], P[4, 4]))
        diag_max = float(max(P[0, 0], P[1, 1], P[2, 2], P[3, 3], P[4, 4]))
        need_repair = (diag_min < 1e-8 or diag_max > 100.0)
        if not need_repair:
            try:
                np.linalg.cholesky(P)
            except np.linalg.LinAlgError:
                need_repair = True
        if need_repair:
            w, V = np.linalg.eigh(P)
            w = np.clip(w, 1e-8, 100.0)
            P = (V * w[None, :]).dot(V.T)
            P = 0.5 * (P + P.T)
        self.P = P

    def _robust_weight(self, d2, dim):
        """Compute Student-t (nu=4.0) or Huber M-estimator weight w in (0, 1]."""
        if not math.isfinite(d2) or d2 < 0.0:
            return 0.0
        if self.kernel == "student_t":
            # Student-t weight w = (nu + m) / (nu + d2), capped at 1.0 so R_eff = R / w >= R
            return min(1.0, (self.nu + float(dim)) / (self.nu + d2))
        if self.kernel == "huber":
            d = math.sqrt(d2)
            return 1.0 if d <= self.huber_k else (self.huber_k / d)
        return 1.0

    def _advance_time(self, t, speed_hint=0.0):
        """Propagate random-walk process noise forward to t; safely absorb backward clock jumps."""
        if not math.isfinite(t):
            return False
        if self.t is None:
            self.t = float(t)
            return True
        dt = float(t) - self.t
        if dt < -0.5:
            # Large backward clock jump (e.g. NTP/timesync step): re-sync time & histories without corrupting x/P
            self.t = float(t)
            self._fc_hist.clear()
            self._prev_vio = None
            self._last_belly_t = None
            self._pcm_buf.clear()
            return True
        if dt <= 0.0:
            # Small out-of-order timestamp: keep state monotonic, never propagate negative dt
            return True
        dt_eff = min(dt, 5.0)
        q_xy_eff = self.q_xy * (1.0 + 0.25 * min(abs(float(speed_hint)), 3.0))
        self.P[0, 0] += (q_xy_eff * q_xy_eff) * dt_eff
        self.P[1, 1] += (q_xy_eff * q_xy_eff) * dt_eff
        self.P[2, 2] += (self.q_yaw * self.q_yaw) * dt_eff
        if self.q_belly > 0.0:
            qb2 = (self.q_belly * self.q_belly) * dt_eff
            self.P[3, 3] = min(0.25, self.P[3, 3] + qb2)
            self.P[4, 4] = min(0.25, self.P[4, 4] + qb2)
        self.t = float(t)
        self._enforce_pd()
        return True

    def _fc_pose_at(self, t, ekf_xy=None, ekf_yaw=None):
        """Return (ex, ey, eyaw) at time t using explicit override, interpolated FC history, or latest FC."""
        if ekf_xy is not None and ekf_yaw is not None:
            try:
                ex, ey, eyaw_raw = float(ekf_xy[0]), float(ekf_xy[1]), float(ekf_yaw)
            except (TypeError, ValueError, IndexError):
                return None
            if (math.isfinite(ex) and math.isfinite(ey) and math.isfinite(eyaw_raw)
                    and abs(ex) <= self.MAX_ABS_POS and abs(ey) <= self.MAX_ABS_POS
                    and abs(eyaw_raw) <= self.MAX_ABS_YAW):
                return ex, ey, _wrap_pi(eyaw_raw)
            return None
        if not self._fc_hist:
            return float(self._fc_pos[0]), float(self._fc_pos[1]), float(self._fc_yaw)
        if t >= self._fc_hist[-1][0]:
            h = self._fc_hist[-1]
            return h[1], h[2], h[5]
        if t <= self._fc_hist[0][0]:
            h = self._fc_hist[0]
            return h[1], h[2], h[5]
        b = self._fc_hist[-1]
        for a in reversed(self._fc_hist):
            if a[0] <= t:
                span = max(1e-9, b[0] - a[0])
                f = (t - a[0]) / span
                ex = a[1] + f * (b[1] - a[1])
                ey = a[2] + f * (b[2] - a[2])
                eyaw = _wrap_pi(a[5] + f * _wrap_pi(b[5] - a[5]))
                return ex, ey, eyaw
            b = a
        return float(self._fc_pos[0]), float(self._fc_pos[1]), float(self._fc_yaw)

    def _try_pcm_reset(self, t, T_me, fc_now, modality):
        """Check SE(2) Pairwise Consistent Measurement (PCM) clique among recent rejected fixes.

        Stores SE(2) rigid transforms T_me (map <- EKF) and evaluates all candidate implied world
        poses at the CURRENT EKF pose fc_now so heading misalignment creates zero lever-arm error.
        Enforces:
          - Same source modality (never mixes lidar + visual outliers)
          - Strictly distinct timestamps (|ti - tj| > 1e-6 s) with span_t >= pcm_min_span_s (0.30 s)
          - >= pcm_min_n (3) mutually agreeing fixes within <= pcm_pos_tol (0.30 m) & <= pcm_yaw_tol (6 deg)
          - Newest rejected fix included in the winning clique.
        """
        t_f = float(t)
        mod = str(modality)
        # Drop duplicate timestamps from the same modality so burst replays cannot spoof PCM
        if any(it["modality"] == mod and abs(t_f - it["t"]) <= 1e-6 for it in self._pcm_buf):
            return False
        self._pcm_buf.append({"t": t_f, "T_me": T_me, "modality": mod})
        # Prune stale entries older than pcm_window_s
        while self._pcm_buf and (t_f - self._pcm_buf[0]["t"]) > self.pcm_window_s:
            self._pcm_buf.popleft()
        items = [it for it in self._pcm_buf
                 if it["modality"] == mod and 0.0 <= (t_f - it["t"]) <= self.pcm_window_s]
        m = len(items)
        if m < self.pcm_min_n:
            return False
        preds = [_se2_compose(it["T_me"], fc_now) for it in items]
        adj = [[False] * m for _ in range(m)]
        for i in range(m):
            adj[i][i] = True
            for j in range(i + 1, m):
                if abs(items[j]["t"] - items[i]["t"]) <= 1e-6:
                    continue
                dxy = math.hypot(preds[j][0] - preds[i][0], preds[j][1] - preds[i][1])
                da = abs(_wrap_pi(preds[j][2] - preds[i][2]))
                if dxy <= self.pcm_pos_tol and da <= self.pcm_yaw_tol:
                    adj[i][j] = adj[j][i] = True
        # Require the newest sample (index m - 1) to belong to the winning clique
        last_idx = m - 1
        cand = [j for j in range(last_idx) if adj[last_idx][j]]
        best = [last_idx]
        if len(cand) + 1 >= self.pcm_min_n:
            for seed in cand:
                nbrs = [j for j in cand if j != seed and adj[seed][j]]
                nbrs.sort(key=lambda j: -sum(1 for k in cand if adj[j][k]))
                cl = [last_idx, seed]
                for j in nbrs:
                    if all(adj[j][u] for u in cl):
                        cl.append(j)
                if len(cl) > len(best):
                    best = cl
        if len(best) < self.pcm_min_n:
            return False
        cl_items = [items[j] for j in best]
        ts = [it["t"] for it in cl_items]
        if len(set(round(v, 6) for v in ts)) < self.pcm_min_n:
            return False
        if (max(ts) - min(ts)) < self.pcm_min_span_s:
            return False
        cl_preds = [preds[j] for j in best]
        wx_med = float(np.median([p[0] for p in cl_preds]))
        wy_med = float(np.median([p[1] for p in cl_preds]))
        wyaw_med = _circular_median([p[2] for p in cl_preds])
        self.x[0] = wx_med - fc_now[0]
        self.x[1] = wy_med - fc_now[1]
        self.x[2] = _wrap_pi(wyaw_med - fc_now[2])
        # Re-initialize pose block covariance cleanly while preserving online belly calibration [3:5]
        self.P[0:3, :] = 0.0
        self.P[:, 0:3] = 0.0
        self.P[0, 0] = 0.25 ** 2
        self.P[1, 1] = 0.25 ** 2
        self.P[2, 2] = math.radians(4.0) ** 2
        self._enforce_pd()
        self._pcm_buf.clear()
        self.pcm_resets += 1
        return True

    def _joseph_update(self, y, H, R, hard_gate=None, pcm_info=None, t=None):
        """Robust Student-t/Huber + Joseph-form 5x5 covariance EKF update."""
        m = int(y.shape[0])
        HP = H.dot(self.P)
        S = HP.dot(H.T) + R
        S = 0.5 * (S + S.T)
        S_inv = _inv_sym_small(S)
        if S_inv is None:
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        d2 = float(y.dot(S_inv).dot(y))
        if not math.isfinite(d2) or d2 < 0.0:
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}

        gate = (self.CHI2_HARD.get(m, 18.47) * self.hard_gate_scale) if hard_gate is None else float(hard_gate)
        if d2 > gate:
            self.n_outliers += 1
            did_reset = False
            if pcm_info is not None and t is not None:
                T_me, fc_now, mod = pcm_info
                did_reset = self._try_pcm_reset(t, T_me, fc_now, mod)
            return {"accepted": False, "pcm_reset": did_reset, "d2": d2, "weight": 0.0}

        w = self._robust_weight(d2, m)
        if w <= 1e-6:
            self.n_outliers += 1
            return {"accepted": False, "pcm_reset": False, "d2": d2, "weight": 0.0}

        R_eff = R / w
        S_eff = HP.dot(H.T) + R_eff
        S_eff = 0.5 * (S_eff + S_eff.T)
        S_eff_inv = _inv_sym_small(S_eff)
        if S_eff_inv is None:
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": d2, "weight": 0.0}

        K = self.P.dot(H.T).dot(S_eff_inv)
        dx_step = K.dot(y)
        if not np.all(np.isfinite(dx_step)):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": d2, "weight": 0.0}

        self.x = self.x + dx_step
        self._clamp_state()
        I_KH = self._I5 - K.dot(H)
        self.P = I_KH.dot(self.P).dot(I_KH.T) + K.dot(R_eff).dot(K.T)
        self._enforce_pd()
        if pcm_info is not None:
            self._pcm_buf.clear()
        return {"accepted": True, "pcm_reset": False, "d2": d2, "weight": w}

    # ---- Modality (a): FC prediction & VIO relative increments ----

    def predict_fc(self, t, vx_ned, vy_ned, yaw, dt=None, pos_ned=None):
        """Advance EKF prediction with FC velocity/yaw (and optional FC NED position)."""
        try:
            t_f = float(t)
            vx_f = float(vx_ned)
            vy_f = float(vy_ned)
            yaw_raw = float(yaw)
            dt_f = (0.0 if self.t is None else (t_f - self.t)) if dt is None else float(dt)
        except (TypeError, ValueError):
            self.n_skipped += 1
            return False
        if not (math.isfinite(t_f) and math.isfinite(vx_f) and math.isfinite(vy_f)
                and math.isfinite(yaw_raw) and math.isfinite(dt_f)
                and abs(t_f) <= self.MAX_ABS_TIME
                and abs(vx_f) <= self.MAX_ABS_VEL and abs(vy_f) <= self.MAX_ABS_VEL
                and abs(yaw_raw) <= self.MAX_ABS_YAW
                and abs(dt_f) <= self.MAX_ABS_TIME):
            self.n_skipped += 1
            return False
        yaw_f = _wrap_pi(yaw_raw)
        if pos_ned is not None:
            try:
                px_f, py_f = float(pos_ned[0]), float(pos_ned[1])
            except (TypeError, ValueError, IndexError):
                self.n_skipped += 1
                return False
            if not (math.isfinite(px_f) and math.isfinite(py_f)
                    and abs(px_f) <= self.MAX_ABS_POS and abs(py_f) <= self.MAX_ABS_POS):
                self.n_skipped += 1
                return False
        if dt_f < 0.0:
            # Backward dt -> clamp safely without injecting negative variance
            self._advance_time(t_f, speed_hint=0.0)
            return True
        if pos_ned is not None:
            self._fc_pos = [px_f, py_f]
        else:
            dt_int = min(dt_f, 1.0)
            nx_p = self._fc_pos[0] + vx_f * dt_int
            ny_p = self._fc_pos[1] + vy_f * dt_int
            if not (abs(nx_p) <= self.MAX_ABS_POS and abs(ny_p) <= self.MAX_ABS_POS):
                self.n_skipped += 1
                return False
            self._fc_pos = [nx_p, ny_p]
        self._fc_vel = [vx_f, vy_f]
        self._fc_yaw = yaw_f
        spd = math.hypot(vx_f, vy_f)
        if self.t is None:
            self.t = t_f
            if dt_f > 0.0:
                dt_eff = min(dt_f, 5.0)
                q_xy_eff = self.q_xy * (1.0 + 0.25 * min(spd, 3.0))
                self.P[0, 0] += (q_xy_eff * q_xy_eff) * dt_eff
                self.P[1, 1] += (q_xy_eff * q_xy_eff) * dt_eff
                self.P[2, 2] += (self.q_yaw * self.q_yaw) * dt_eff
                self._enforce_pd()
        else:
            if t_f > self.t:
                self._advance_time(t_f, speed_hint=spd)
            elif dt_f > 0.0 and abs(t_f - self.t) < 1e-9:
                dt_eff = min(dt_f, 5.0)
                q_xy_eff = self.q_xy * (1.0 + 0.25 * min(spd, 3.0))
                self.P[0, 0] += (q_xy_eff * q_xy_eff) * dt_eff
                self.P[1, 1] += (q_xy_eff * q_xy_eff) * dt_eff
                self.P[2, 2] += (self.q_yaw * self.q_yaw) * dt_eff
                self._enforce_pd()
            else:
                self._advance_time(t_f, speed_hint=spd)
        if self._fc_hist and t_f < self._fc_hist[-1][0] - 0.5:
            self._fc_hist.clear()
        if not self._fc_hist or t_f >= self._fc_hist[-1][0]:
            self._fc_hist.append((t_f, self._fc_pos[0], self._fc_pos[1], vx_f, vy_f, yaw_f))
        return True

    def on_vio(self, t, pos_ned, yaw, q, rotation=None, session=None):
        """Fuse relative OpenVINS displacement/yaw increment against FC motion.

        When `rotation` (3x3 or 2x2 rot_z aligning raw VIO frame -> NED) and `session` are passed,
        differences are computed on raw un-reanchored VIO coordinates so supervisor translation
        re-anchors (`vio_off`) produce exact 0.0 m leakage into FusionEKF.
        """
        try:
            t_f = float(t)
            px, py = float(pos_ned[0]), float(pos_ned[1])
            yaw_raw = float(yaw)
            qf = 100.0 if isinstance(q, bool) and q else (0.0 if isinstance(q, bool) else float(q))
        except (TypeError, ValueError, IndexError):
            self.n_skipped += 1
            return False
        if not (math.isfinite(t_f) and math.isfinite(px) and math.isfinite(py)
                and math.isfinite(yaw_raw) and math.isfinite(qf)
                and abs(t_f) <= self.MAX_ABS_TIME
                and abs(px) <= self.MAX_ABS_POS and abs(py) <= self.MAX_ABS_POS
                and abs(yaw_raw) <= self.MAX_ABS_YAW and abs(qf) <= 1e4):
            self.n_skipped += 1
            return False
        c_rot = 1.0
        s_rot = 0.0
        if rotation is not None:
            try:
                c_rot = float(rotation[0][0])
                s_rot = float(rotation[1][0])
            except (TypeError, ValueError, IndexError):
                self.n_skipped += 1
                return False
            if not (math.isfinite(c_rot) and math.isfinite(s_rot) and abs(math.hypot(c_rot, s_rot) - 1.0) <= 0.05):
                self.n_skipped += 1
                return False
        yaw_f = _wrap_pi(yaw_raw)
        if qf < 50.0:
            self._prev_vio = None
            return False
        self._advance_time(t_f)
        fc = self._fc_pose_at(t_f)
        if fc is None:
            self.n_skipped += 1
            return False
        old = self._prev_vio
        self._prev_vio = (t_f, px, py, yaw_f, fc[0], fc[1], fc[2], session)
        if old is None or old[7] != session:
            return True
        dt = t_f - old[0]
        if dt <= 1e-4 or dt > 0.50:
            return False
        dx_raw = px - old[1]
        dy_raw = py - old[2]
        if rotation is not None:
            dvx = c_rot * dx_raw - s_rot * dy_raw
            dvy = s_rot * dx_raw + c_rot * dy_raw
        else:
            dvx = dx_raw
            dvy = dy_raw
        dyaw_v = _wrap_pi(yaw_f - old[3])
        dex = fc[0] - old[4]
        dey = fc[1] - old[5]
        dyaw_e = _wrap_pi(fc[2] - old[6])
        rx = dvx - dex
        ry = dvy - dey
        ryaw = _wrap_pi(dyaw_v - dyaw_e)
        if math.hypot(rx, ry) > max(0.12, 1.2 * dt) or abs(ryaw) > max(math.radians(5.0), math.radians(30.0) * dt):
            self._prev_vio = None
            self.n_outliers += 1
            return False
        w_q = max(0.25, min(1.0, qf / 100.0))
        u, v = limited(rx, ry, 0.40 * dt)
        self.x[0] += w_q * u
        self.x[1] += w_q * v
        self.x[2] = _wrap_pi(self.x[2] + w_q * ryaw)
        # Relative odometry adds small VIO drift variance rather than collapsing global uncertainty
        sig_v = (0.03 / w_q) * math.sqrt(dt)
        self.P[0, 0] += sig_v * sig_v
        self.P[1, 1] += sig_v * sig_v
        self.P[2, 2] += (math.radians(0.8) * math.sqrt(dt)) ** 2
        self._enforce_pd()
        self.n_vio += 1
        return True

    # ---- Modality (b): Online causal belly calibration + outage velocity integration ----

    def calibrated_belly_vel(self, v_body):
        """Apply current causal [s_cos, s_sin] calibration to body-FRD belly velocity (vf, vr)."""
        vf = float(v_body[0])
        vr = float(v_body[1])
        sc = float(self.x[3])
        ss = float(self.x[4])
        return sc * vf - ss * vr, ss * vf + sc * vr

    def on_belly_vel(self, t, v_belly_body, v_ref_body, yaw, q, outage=False):
        """Online causal belly calibration (when healthy ref) or calibrated outage integration.

        - When outage=False and 0.25 <= ||v_ref|| <= 4.0 m/s, 0.15 <= ||v_b|| <= 4.5 m/s,
          0.65 <= ||v_ref||/||v_b|| <= 1.50 with healthy q >= 50: decoupled chi-squared-gated
          [s_cos, s_sin] update (K[0:3, :] = 0 -> exact 0.000000 m change to dx/dy/dyaw even
          immediately after an outage, with single-step |delta s| <= 0.04).
        - When outage=True: integrates calibrated belly velocity (minus EKF velocity) into (dx, dy)
          with Jacobian propagation of calibration + yaw covariance and rate-independent variance.
        """
        try:
            t_f = float(t)
            vbf, vbr = float(v_belly_body[0]), float(v_belly_body[1])
            yaw_raw = float(yaw)
            qf = 100.0 if isinstance(q, bool) and q else (0.0 if isinstance(q, bool) else float(q))
        except (TypeError, ValueError, IndexError):
            self.n_skipped += 1
            return {"accepted": False, "mode": "invalid"}
        if not (math.isfinite(t_f) and math.isfinite(vbf) and math.isfinite(vbr)
                and math.isfinite(yaw_raw) and math.isfinite(qf)
                and abs(t_f) <= self.MAX_ABS_TIME
                and abs(vbf) <= self.MAX_ABS_VEL and abs(vbr) <= self.MAX_ABS_VEL
                and abs(yaw_raw) <= self.MAX_ABS_YAW and abs(qf) <= 1e4):
            self.n_skipped += 1
            return {"accepted": False, "mode": "invalid"}
        yaw_f = _wrap_pi(yaw_raw)
        if qf < 50.0:
            self._last_belly_t = None
            return {"accepted": False, "mode": "low_q"}

        spd_b = math.hypot(vbf, vbr)
        if spd_b > self.MAX_ABS_VEL:
            self.n_skipped += 1
            return {"accepted": False, "mode": "invalid"}

        if not outage:
            if v_ref_body is None:
                self._advance_time(t_f, speed_hint=spd_b)
                self._last_belly_t = t_f
                return {"accepted": False, "mode": "no_ref"}
            try:
                rf, rr = float(v_ref_body[0]), float(v_ref_body[1])
            except (TypeError, ValueError, IndexError):
                self.n_skipped += 1
                return {"accepted": False, "mode": "invalid_ref"}
            if not (math.isfinite(rf) and math.isfinite(rr)
                    and abs(rf) <= self.MAX_ABS_VEL and abs(rr) <= self.MAX_ABS_VEL):
                self.n_skipped += 1
                return {"accepted": False, "mode": "invalid_ref"}
            self._advance_time(t_f, speed_hint=spd_b)
            prev_t = self._last_belly_t
            self._last_belly_t = t_f
            spd_ref = math.hypot(rf, rr)
            if (spd_ref < self.belly_min_ref_speed or spd_ref > self.BELLY_MAX_REF_SPEED
                    or spd_b < self.BELLY_MIN_SPEED or spd_b > self.BELLY_MAX_SPEED):
                return {"accepted": False, "mode": "speed_bounds"}
            ratio = spd_ref / spd_b
            if ratio < self.BELLY_RATIO_MIN or ratio > self.BELLY_RATIO_MAX:
                self.n_outliers += 1
                return {"accepted": False, "mode": "ratio_gate"}

            # Decoupled 2-state observation on [s_cos, s_sin] with K[0:3, :] = 0 so healthy calibration
            # moves x[0:3] by exact 0.000000 m while preserving full 5x5 Joseph SPD covariance.
            H_b = np.array([[vbf, -vbr], [vbr, vbf]], dtype=np.float64)
            H = np.zeros((2, 5), dtype=np.float64)
            H[:, 3:5] = H_b
            v_pred_f, v_pred_r = self.calibrated_belly_vel((vbf, vbr))
            y = np.array([rf - v_pred_f, rr - v_pred_r], dtype=np.float64)
            std_v = 0.08 + 0.05 * spd_ref
            if prev_t is not None and 0.0 < (t_f - prev_t) < 0.05:
                std_v *= 1.4
            R = np.array([[std_v * std_v, 0.0], [0.0, std_v * std_v]], dtype=np.float64)
            P_bb = self.P[3:5, 3:5]
            S = H_b.dot(P_bb).dot(H_b.T) + R
            S = 0.5 * (S + S.T)
            S_inv = _inv_sym_small(S)
            if S_inv is None:
                self.n_skipped += 1
                return {"accepted": False, "mode": "calibrate", "d2": float("inf"), "weight": 0.0}
            d2 = float(y.dot(S_inv).dot(y))
            if not math.isfinite(d2) or d2 < 0.0:
                self.n_skipped += 1
                return {"accepted": False, "mode": "calibrate", "d2": float("inf"), "weight": 0.0}
            if d2 > self.belly_cal_chi2:
                self.n_outliers += 1
                return {"accepted": False, "mode": "calibrate", "d2": d2, "weight": 0.0}
            w = self._robust_weight(d2, 2)
            if w <= 1e-6:
                self.n_outliers += 1
                return {"accepted": False, "mode": "calibrate", "d2": d2, "weight": 0.0}
            R_eff = R / w
            S_eff = H_b.dot(P_bb).dot(H_b.T) + R_eff
            S_eff = 0.5 * (S_eff + S_eff.T)
            S_eff_inv = _inv_sym_small(S_eff)
            if S_eff_inv is None:
                self.n_skipped += 1
                return {"accepted": False, "mode": "calibrate", "d2": d2, "weight": 0.0}
            K_b = P_bb.dot(H_b.T).dot(S_eff_inv)
            step_b = K_b.dot(y)
            if not np.all(np.isfinite(step_b)):
                self.n_skipped += 1
                return {"accepted": False, "mode": "calibrate", "d2": d2, "weight": 0.0}
            max_st = max(abs(float(step_b[0])), abs(float(step_b[1])))
            if max_st > self.BELLY_MAX_STEP:
                alpha = self.BELLY_MAX_STEP / max_st
                K_b = K_b * alpha
                step_b = step_b * alpha
            self.x[3] += float(step_b[0])
            self.x[4] += float(step_b[1])
            self._clamp_state()
            K = np.zeros((5, 2), dtype=np.float64)
            K[3:5, :] = K_b
            I_KH = self._I5 - K.dot(H)
            self.P = I_KH.dot(self.P).dot(I_KH.T) + K.dot(R_eff).dot(K.T)
            self._enforce_pd()
            self.n_belly_cal += 1
            return {"accepted": True, "mode": "calibrate", "d2": d2, "weight": w}

        # Outage mode: validate v_ref_body BEFORE advancing/mutating state
        vn_ekf, ve_ekf = self._fc_vel[0], self._fc_vel[1]
        if v_ref_body is not None:
            try:
                rf, rr = float(v_ref_body[0]), float(v_ref_body[1])
            except (TypeError, ValueError, IndexError):
                self.n_skipped += 1
                return {"accepted": False, "mode": "invalid_ref"}
            if not (math.isfinite(rf) and math.isfinite(rr)
                    and abs(rf) <= self.MAX_ABS_VEL and abs(rr) <= self.MAX_ABS_VEL):
                self.n_skipped += 1
                return {"accepted": False, "mode": "invalid_ref"}
            cy0, sy0 = math.cos(yaw_f), math.sin(yaw_f)
            vn_ekf = cy0 * rf - sy0 * rr
            ve_ekf = sy0 * rf + cy0 * rr

        self._advance_time(t_f, speed_hint=spd_b)
        prev_t = self._last_belly_t
        self._last_belly_t = t_f
        if prev_t is None or t_f <= prev_t or (t_f - prev_t) > 0.50:
            return {"accepted": True, "mode": "outage_anchor"}
        dt_b = t_f - prev_t
        vcf, vcr = self.calibrated_belly_vel((vbf, vbr))
        yaw_map = _wrap_pi(yaw_f + float(self.x[2]))
        cm, sm = math.cos(yaw_map), math.sin(yaw_map)
        vn_cal = cm * vcf - sm * vcr
        ve_cal = sm * vcf + cm * vcr

        self.x[0] += (vn_cal - vn_ekf) * dt_b
        self.x[1] += (ve_cal - ve_ekf) * dt_b

        # Propagate yaw & belly-calibration uncertainty into (dx, dy) covariance via Jacobian F
        F = self._I5.copy()
        F[0, 2] = -ve_cal * dt_b
        F[1, 2] = vn_cal * dt_b
        # d(v_cal_ned)/d(s_cos, s_sin) = R(yaw_map) @ [[vbf, -vbr], [vbr, vbf]]
        F[0, 3] = (cm * vbf - sm * vbr) * dt_b
        F[0, 4] = (-cm * vbr - sm * vbf) * dt_b
        F[1, 3] = (sm * vbf + cm * vbr) * dt_b
        F[1, 4] = (-sm * vbr + cm * vbf) * dt_b
        std_b = 0.12 + 0.08 * math.hypot(vcf, vcr)
        # Rate-independent continuous random-walk position variance: sigma^2 * dt
        qb = (std_b ** 2) * dt_b
        self.P = F.dot(self.P).dot(F.T)
        self.P[0, 0] += qb
        self.P[1, 1] += qb
        self._enforce_pd()
        self.n_belly_outage += 1
        return {"accepted": True, "mode": "outage_integrate", "dt": dt_b}

    # ---- Modality (c): Lidar Rank-3 and Exact 1D Cross-Track Rank-2 ----

    def on_lidar_r3(self, t, fix_xy, fix_yaw, std_xy, std_yaw, cov=None, ekf_xy=None, ekf_yaw=None):
        """3-DoF map-aligned lidar scan fix (x, y, yaw) with Student-t/Huber + SE(2) PCM-Reset."""
        try:
            t_f = float(t)
            fx, fy = float(fix_xy[0]), float(fix_xy[1])
            fyaw_raw = float(fix_yaw)
            sxy = float(std_xy)
            syaw = float(std_yaw)
        except (TypeError, ValueError, IndexError):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        if not (math.isfinite(t_f) and math.isfinite(fx) and math.isfinite(fy)
                and math.isfinite(fyaw_raw) and math.isfinite(sxy) and math.isfinite(syaw)
                and abs(t_f) <= self.MAX_ABS_TIME
                and abs(fx) <= self.MAX_ABS_POS and abs(fy) <= self.MAX_ABS_POS
                and abs(fyaw_raw) <= self.MAX_ABS_YAW
                and self.MIN_STD < sxy <= self.MAX_STD and self.MIN_STD < syaw <= self.MAX_STD):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        fyaw = _wrap_pi(fyaw_raw)
        if cov is not None:
            try:
                R = np.asarray(cov, dtype=np.float64)
            except (TypeError, ValueError):
                self.n_skipped += 1
                return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
            max_var = self.MAX_STD * self.MAX_STD
            if (R.shape != (3, 3) or not np.all(np.isfinite(R))
                    or float(np.max(np.abs(R))) > max_var
                    or min(float(R[0, 0]), float(R[1, 1]), float(R[2, 2])) <= 1e-8):
                self.n_skipped += 1
                return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
            R = 0.5 * (R + R.T)
        else:
            R = np.diag([sxy * sxy, sxy * sxy, syaw * syaw])
        fc = self._fc_pose_at(t_f, ekf_xy=ekf_xy, ekf_yaw=ekf_yaw)
        if fc is None:
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        self._advance_time(t_f)
        z_dx = fx - fc[0]
        z_dy = fy - fc[1]
        z_dyaw = _wrap_pi(fyaw - fc[2])
        y = np.array([z_dx - self.x[0], z_dy - self.x[1], _wrap_pi(z_dyaw - self.x[2])], dtype=np.float64)
        H = np.zeros((3, 5), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0
        T_me = _se2_between(fc, (fx, fy, fyaw))
        res = self._joseph_update(y, H, R, pcm_info=(T_me, fc, "lidar_r3"), t=t_f)
        if res["accepted"] or res["pcm_reset"]:
            self.n_lidar_r3 += 1
        return res

    def on_lidar_r2(self, t, fix_xy, fix_yaw, u_perp, std_perp, std_yaw, ekf_xy=None, ekf_yaw=None):
        """Exact 1D cross-track projection along corridor wall normal u_perp + yaw."""
        try:
            t_f = float(t)
            fx, fy = float(fix_xy[0]), float(fix_xy[1])
            fyaw_raw = float(fix_yaw)
            ux, uy = float(u_perp[0]), float(u_perp[1])
            sp = float(std_perp)
            syaw = float(std_yaw)
        except (TypeError, ValueError, IndexError):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        if not (math.isfinite(t_f) and math.isfinite(fx) and math.isfinite(fy)
                and math.isfinite(fyaw_raw) and math.isfinite(ux) and math.isfinite(uy)
                and math.isfinite(sp) and math.isfinite(syaw)
                and abs(t_f) <= self.MAX_ABS_TIME
                and abs(fx) <= self.MAX_ABS_POS and abs(fy) <= self.MAX_ABS_POS
                and abs(fyaw_raw) <= self.MAX_ABS_YAW
                and abs(ux) <= self.MAX_ABS_POS and abs(uy) <= self.MAX_ABS_POS
                and self.MIN_STD < sp <= self.MAX_STD and self.MIN_STD < syaw <= self.MAX_STD):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        un = math.hypot(ux, uy)
        if not (math.isfinite(un) and un > 1e-6):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        fyaw = _wrap_pi(fyaw_raw)
        ux /= un
        uy /= un
        fc = self._fc_pose_at(t_f, ekf_xy=ekf_xy, ekf_yaw=ekf_yaw)
        if fc is None:
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        self._advance_time(t_f)
        z_perp = ux * (fx - fc[0]) + uy * (fy - fc[1])
        z_dyaw = _wrap_pi(fyaw - fc[2])
        h_perp = ux * float(self.x[0]) + uy * float(self.x[1])
        y = np.array([z_perp - h_perp, _wrap_pi(z_dyaw - float(self.x[2]))], dtype=np.float64)
        H = np.zeros((2, 5), dtype=np.float64)
        H[0, 0] = ux
        H[0, 1] = uy
        H[1, 2] = 1.0
        R = np.array([[sp * sp, 0.0], [0.0, syaw * syaw]], dtype=np.float64)
        res = self._joseph_update(y, H, R)
        if res["accepted"]:
            self.n_lidar_r2 += 1
        return res

    # ---- Modality (d): Degraded-usable local-submap lidar odometry bridge ----

    def on_lidar_odom(self, t, fix_xy, fix_yaw, std_xy, std_yaw, age_s, ekf_xy=None, ekf_yaw=None):
        """Degraded-usable local-submap lidar odometry fix (inflates std gently with bridge age)."""
        try:
            t_f = float(t)
            fx, fy = float(fix_xy[0]), float(fix_xy[1])
            fyaw_raw = float(fix_yaw)
            sxy = float(std_xy)
            syaw = float(std_yaw)
            age = float(age_s)
        except (TypeError, ValueError, IndexError):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        if not (math.isfinite(t_f) and math.isfinite(fx) and math.isfinite(fy)
                and math.isfinite(fyaw_raw) and math.isfinite(sxy) and math.isfinite(syaw)
                and math.isfinite(age)
                and abs(t_f) <= self.MAX_ABS_TIME
                and abs(fx) <= self.MAX_ABS_POS and abs(fy) <= self.MAX_ABS_POS
                and abs(fyaw_raw) <= self.MAX_ABS_YAW
                and 0.0 <= age <= self.MAX_AGE_S
                and self.MIN_STD < sxy <= self.MAX_STD and self.MIN_STD < syaw <= self.MAX_STD):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        fyaw = _wrap_pi(fyaw_raw)
        fc = self._fc_pose_at(t_f, ekf_xy=ekf_xy, ekf_yaw=ekf_yaw)
        if fc is None:
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        self._advance_time(t_f)
        sxy_eff = min(self.MAX_STD, max(0.35, math.hypot(sxy, 0.012 * age)))
        syaw_eff = min(self.MAX_STD, max(0.10, math.hypot(syaw, math.radians(0.25) * age)))
        z_dx = fx - fc[0]
        z_dy = fy - fc[1]
        z_dyaw = _wrap_pi(fyaw - fc[2])
        y = np.array([z_dx - self.x[0], z_dy - self.x[1], _wrap_pi(z_dyaw - self.x[2])], dtype=np.float64)
        H = np.zeros((3, 5), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0
        R = np.diag([sxy_eff * sxy_eff, sxy_eff * sxy_eff, syaw_eff * syaw_eff])
        res = self._joseph_update(y, H, R, pcm_info=None, t=t_f)
        if res["accepted"]:
            self.n_lidar_odom += 1
        return res

    # ---- Modality (e): XFeat Visual Relocalization (Forward IR / Belly Breadcrumb) ----

    def on_visual_reloc(self, t, fix_xy, fix_yaw, std_xy, std_yaw, n_inliers,
                        source="xfeat_ir", ekf_xy=None, ekf_yaw=None):
        """Verified metric XFeat visual relocalization fix with inlier-scaled R + SE(2) PCM-Reset."""
        try:
            t_f = float(t)
            fx, fy = float(fix_xy[0]), float(fix_xy[1])
            fyaw_raw = float(fix_yaw)
            sxy = float(std_xy)
            syaw = float(std_yaw)
            n_inl = int(n_inliers)
        except (TypeError, ValueError, IndexError):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        if not (math.isfinite(t_f) and math.isfinite(fx) and math.isfinite(fy)
                and math.isfinite(fyaw_raw) and math.isfinite(sxy) and math.isfinite(syaw)
                and abs(t_f) <= self.MAX_ABS_TIME
                and abs(fx) <= self.MAX_ABS_POS and abs(fy) <= self.MAX_ABS_POS
                and abs(fyaw_raw) <= self.MAX_ABS_YAW
                and self.MIN_STD < sxy <= self.MAX_STD and self.MIN_STD < syaw <= self.MAX_STD
                and n_inl >= 10):
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        fyaw = _wrap_pi(fyaw_raw)
        fc = self._fc_pose_at(t_f, ekf_xy=ekf_xy, ekf_yaw=ekf_yaw)
        if fc is None:
            self.n_skipped += 1
            return {"accepted": False, "pcm_reset": False, "d2": float("inf"), "weight": 0.0}
        self._advance_time(t_f)
        # Scale std softly by inlier support (saturated at >= 60 inliers)
        inl_scale = math.sqrt(60.0 / float(min(max(n_inl, 10), 60)))
        sxy_eff = min(1.20, sxy * inl_scale)
        syaw_eff = min(math.radians(15.0), syaw * inl_scale)
        z_dx = fx - fc[0]
        z_dy = fy - fc[1]
        z_dyaw = _wrap_pi(fyaw - fc[2])
        y = np.array([z_dx - self.x[0], z_dy - self.x[1], _wrap_pi(z_dyaw - self.x[2])], dtype=np.float64)
        H = np.zeros((3, 5), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0
        R = np.diag([sxy_eff * sxy_eff, sxy_eff * sxy_eff, syaw_eff * syaw_eff])
        T_me = _se2_between(fc, (fx, fy, fyaw))
        res = self._joseph_update(y, H, R, pcm_info=(T_me, fc, "visual:" + str(source)), t=t_f)
        if res["accepted"] or res["pcm_reset"]:
            self.n_visual_fixes += 1
            self.last_visual_t = t_f
            self.last_visual_source = str(source)
        return res

    def snapshot(self):
        """Return compact JSON-safe dict of current 5-state fusion diagnostics."""
        sc, ss = float(self.x[3]), float(self.x[4])
        s_belly = math.hypot(sc, ss)
        theta_deg = math.degrees(math.atan2(ss, sc))
        std_xy = math.sqrt(max(0.0, 0.5 * (float(self.P[0, 0]) + float(self.P[1, 1]))))
        std_yaw = math.sqrt(max(0.0, float(self.P[2, 2])))
        return {
            "t": self.t,
            "dx": float(self.x[0]),
            "dy": float(self.x[1]),
            "dyaw": float(self.x[2]),
            "std_xy": std_xy,
            "std_yaw": std_yaw,
            "s_cos": sc,
            "s_sin": ss,
            "s_belly": s_belly,
            "theta_belly_deg": theta_deg,
            "pcm_resets": int(self.pcm_resets),
            "reset_count": int(self.pcm_resets),
            "n_visual_fixes": int(self.n_visual_fixes),
            "n_lidar_r3": int(self.n_lidar_r3),
            "n_lidar_r2": int(self.n_lidar_r2),
            "n_lidar_odom": int(self.n_lidar_odom),
            "n_belly_cal": int(self.n_belly_cal),
            "n_belly_outage": int(self.n_belly_outage),
            "n_vio": int(self.n_vio),
            "n_outliers": int(self.n_outliers),
            "n_skipped": int(self.n_skipped),
            "last_visual_t": self.last_visual_t,
            "last_visual_source": self.last_visual_source,
        }
