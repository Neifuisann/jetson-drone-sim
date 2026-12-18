"""Floor matching and D430 11.5-deg depth Safe Landing Zone (SLZ) scoring (Python 3.6).

Two independent perception capabilities live here:
  1. Offline belly-camera floor matching (`floor`, `central`, `Matcher`, used by
     real/laptop/landing_eval.py on 320x180 grey images).
  2. RealSense D430 11.5-deg-pitched depth Safe Landing Zone scoring
     (`SafeLandingZoneScorer` single-frame < 1.0 ms + `MultiFrameSlzMap` multi-frame
     3.6 m x 3.6 m approach-memory map & O(1) safe-offset relocation < 1.4 ms),
     promoted from Wave-5 SOTA R&D (real/laptop/rd_sota_safe_landing_zone.py).
"""
import json
import math
import os

import cv2
import numpy as np

from belly_flow import mask_img

with open(os.path.join(os.path.dirname(__file__), 'belly_calib.json')) as f:
    CAL = json.load(f)


def floor(points, h, rotation):
    """Floor intersections in N,E relative to the IMU, flat floor assumed."""
    p = (points - [159.5, 89.5]) / (CAL['f150'] * CAL['k'] / 2)
    theta = np.linalg.norm(p, axis=1)[:, None]
    rays = np.column_stack((p.dot(CAL['Q']) * np.sinc(theta / np.pi),
                            np.cos(theta))).dot(rotation.T)
    # lever_wz is velocity per rad/s = (-right, forward).
    a, b = CAL['lever_wz']
    lever = rotation.dot([b, -a, 0.])
    down = h * rotation[2, 2] - lever[2]
    return lever[:2] + down * rays[:, :2] / np.maximum(rays[:, 2:], .1)


def central(p):
    # Require the matched area to cover the middle 20% in both axes.
    if len(p) < 3:
        return False
    hull = cv2.convexHull(np.float32(p))
    return all(cv2.pointPolygonTest(hull, (x, y), False) >= 0
               for x in (128, 192) for y in (72, 108))


class Matcher(object):
    def __init__(self, method):
        self.method = method
        self.mask = mask_img(320, 180)
        # Legs extend past the velocity mask. Leave space for descriptor patches.
        self.mask[103:, :118] = 0
        self.mask[85:, 218:] = 0
        self.mask[:6] = 0
        self.orb = cv2.ORB_create(450, fastThreshold=5, edgeThreshold=16)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def prepare(self, g):
        if self.method == 'klt':
            return g, cv2.goodFeaturesToTrack(g, 150, .005, 8, mask=self.mask)
        # Suppress broad lighting gradients on the glossy floor.
        im = cv2.addWeighted(g, 5, cv2.GaussianBlur(g, (0, 0), 2), -5, 128)
        kp, desc = self.orb.detectAndCompute(im, self.mask)
        return np.float32([pt.pt for pt in kp]), desc

    def pairs(self, key, g):
        a, d = key
        if d is None:
            return None
        if self.method == 'klt':
            opts = dict(winSize=(17, 17), maxLevel=3)
            b, s, _ = cv2.calcOpticalFlowPyrLK(a, g, d, None, **opts)
            back, t, _ = cv2.calcOpticalFlowPyrLK(g, a, b, None, **opts)
            fin = np.isfinite(b[:, 0]).all(axis=1) & np.isfinite(back[:, 0]).all(axis=1)
            b_safe = np.where(fin[:, None], b[:, 0], 0.0)
            x, y = np.rint(b_safe).astype(int).T
            ok = fin & (s.ravel() & t.ravel()).astype(bool)
            ok &= np.linalg.norm((d - np.where(fin[:, None, None], back, 0.0))[:, 0], axis=1) < 1.
            ok &= (x >= 0) & (x < 320) & (y >= 0) & (y < 180)
            ok &= self.mask[y.clip(0, 179), x.clip(0, 319)] > 0
            return d[ok, 0], b[ok, 0]
        b, e = self.prepare(g)
        if e is None or len(e) < 2:
            return None
        matches = [u for u, v in self.bf.knnMatch(d, e, k=2)
                   if u.distance < .85 * v.distance]
        # One vote per 8 px cell in each view, including across ORB scales.
        used = set()
        pairs = []
        for m in sorted(matches, key=lambda x: x.distance):
            p, q = a[m.queryIdx], b[m.trainIdx]
            cells = {(i, int(x//8), int(y//8)) for i, (x, y) in enumerate((p, q))}
            if not used.intersection(cells):
                used.update(cells)
                pairs.append((p, q))
        if pairs:
            return np.array(pairs).transpose(1, 0, 2)
        return None

    def measure(self, key, h0, r0, g, h, r):
        if (h0 is None or h is None or r0 is None or r is None
                or not np.isfinite([h0, h]).all() or h0 <= 0.0 or h <= 0.0
                or not np.isfinite(r0).all() or not np.isfinite(r).all()):
            return 0, False, None
        pair = self.pairs(key, g)
        if pair is None or len(pair[0]) == 0:
            return 0, False, None
        a, b = pair
        delta = floor(a, h0, r0) - floor(b, h, r)
        fin = np.isfinite(delta).all(axis=1)
        if not np.any(fin):
            return 0, False, None
        a, b, delta = a[fin], b[fin], delta[fin]
        # Attitude and range fix scale and rotation. Exhaust all one-point
        # translation hypotheses with a 3.5 cm radius (about 6 px at 1 m).
        ok = np.linalg.norm(delta[:, None] - delta, axis=2) <= .035
        keep = ok[ok.sum(axis=1).argmax()]
        if not np.any(keep):
            return 0, False, None
        offset = np.median(delta[keep], axis=0)
        keep = np.linalg.norm(delta - offset, axis=1) <= .035
        if not np.any(keep):
            return 0, False, None
        support = central(b[keep]) and central(a[keep])
        return int(keep.sum()), support, offset


# ---------------------------------------------------------------------------
# D430 11.5-deg-pitched Depth Safe Landing Zone (SLZ) Scorer (Wave-5 SOTA)
# ---------------------------------------------------------------------------
D430_FX = 385.0
D430_FY = 385.0
D430_CX = 320.0
D430_CY = 240.0
D430_W = 640
D430_H = 480
D430_BASELINE_M = 0.0499
D430_MOUNT_PITCH_DEG = 11.5
D430_CAM_DZ_M = 0.06
D430_CAM_DX_M = 0.14

SLZ_SAFE = "SAFE"
SLZ_UNSAFE = "UNSAFE"
SLZ_UNKNOWN = "UNKNOWN"


def _is_finite_num(val):
    return isinstance(val, (int, float, np.number)) and math.isfinite(float(val))


def d430_fov_ground_bounds(hagl, roll=0.0, pitch=0.0, mount_pitch_deg=D430_MOUNT_PITCH_DEG,
                           cam_dz=D430_CAM_DZ_M, cam_dx=D430_CAM_DX_M,
                           fy=D430_FY, cy=D430_CY, h_px=D430_H):
    """Return (h_cam, x_near_m, x_center_m) where D430 bottom/center rays hit flat floor z=0.

    Returns (None, None, None) if inputs are non-finite or hagl <= 0.
    """
    if not (_is_finite_num(hagl) and _is_finite_num(roll) and _is_finite_num(pitch)
            and _is_finite_num(mount_pitch_deg) and _is_finite_num(fy) and float(fy) > 0.0
            and float(hagl) > 0.0 and int(h_px) >= 2):
        return None, None, None
    hagl_f, roll_f, pitch_f = float(hagl), float(roll), float(pitch)
    mp = math.radians(float(mount_pitch_deg))
    cr, cp, sp = math.cos(roll_f), math.cos(pitch_f), math.sin(pitch_f)
    h_cam = hagl_f + sp * float(cam_dx) + cp * cr * float(cam_dz)
    if h_cam <= 0.0:
        return None, None, None
    half_vfov = math.atan((float(h_px) - 1.0 - float(cy)) / float(fy))
    dep_bottom = mp + half_vfov - pitch_f
    dep_center = mp - pitch_f
    x_cam = cp * float(cam_dx)
    x_near = (x_cam + h_cam / math.tan(dep_bottom)) if dep_bottom > 0.05 else None
    x_center = (x_cam + h_cam / math.tan(dep_center)) if dep_center > 0.05 else None
    return float(h_cam), (float(x_near) if x_near is not None else None), (
        float(x_center) if x_center is not None else None)


def d430_level_frame_basis(roll, pitch, mount_pitch_deg=D430_MOUNT_PITCH_DEG):
    """3x3 rotation mapping D430 optical (x_right, y_down, z_fwd) -> level (X_fwd, Y_right, Z_up).

    Matches real/jetson/depth_obstacle.py:193-216 bit-for-bit (with Z_up = -d_l).
    """
    mp = math.radians(float(mount_pitch_deg))
    cq, sq = math.cos(mp), math.sin(mp)
    cr, sr = math.cos(float(roll)), math.sin(float(roll))
    cp, sp = math.cos(float(pitch)), math.sin(float(pitch))
    R_bc = np.array([
        [0.0, -sq, cq],
        [1.0, 0.0, 0.0],
        [0.0, cq, sq],
    ], dtype=np.float64)
    R_lb = np.array([
        [cp, sp * sr, sp * cr],
        [0.0, cr, -sr],
        [sp, -cp * sr, -cp * cr],
    ], dtype=np.float64)
    return R_lb.dot(R_bc)


class _D430SlzProjector(object):
    """Cached separable D430 ray table + O(1) 8-corner landing-prism image ROI selector."""

    def __init__(self, w=D430_W, h=D430_H, fx=D430_FX, fy=D430_FY, cx=D430_CX, cy=D430_CY,
                 baseline_m=D430_BASELINE_M, mount_pitch_deg=D430_MOUNT_PITCH_DEG,
                 cam_dz=D430_CAM_DZ_M, cam_dx=D430_CAM_DX_M, step=2):
        self.valid_intrinsics = (
            _is_finite_num(w) and _is_finite_num(h) and int(w) >= 4 and int(h) >= 4
            and _is_finite_num(fx) and _is_finite_num(fy) and float(fx) > 0.0 and float(fy) > 0.0
            and _is_finite_num(cx) and _is_finite_num(cy)
            and _is_finite_num(baseline_m) and float(baseline_m) > 0.0
            and _is_finite_num(mount_pitch_deg) and _is_finite_num(cam_dz) and _is_finite_num(cam_dx)
            and abs(float(fx)) <= 1e6 and abs(float(fy)) <= 1e6
            and abs(float(cx)) <= 1e6 and abs(float(cy)) <= 1e6
        )
        self._w0 = int(w) if _is_finite_num(w) else 0
        self._h0 = int(h) if _is_finite_num(h) else 0
        self._fx0 = float(fx) if _is_finite_num(fx) else 0.0
        self._fy0 = float(fy) if _is_finite_num(fy) else 0.0
        self._cx0 = float(cx) if _is_finite_num(cx) else 0.0
        self._cy0 = float(cy) if _is_finite_num(cy) else 0.0
        self.baseline_m = float(baseline_m) if _is_finite_num(baseline_m) else 0.0
        self.mount_pitch_deg = float(mount_pitch_deg) if _is_finite_num(mount_pitch_deg) else 0.0
        self.mp = math.radians(self.mount_pitch_deg)
        self.cam_dz = float(cam_dz) if _is_finite_num(cam_dz) else 0.0
        self.cam_dx = float(cam_dx) if _is_finite_num(cam_dx) else 0.0
        self.step = max(1, int(step)) if _is_finite_num(step) else 2
        if self.valid_intrinsics:
            self._build_grid(self._w0, self._h0)
        else:
            self.w = 0
            self.h = 0
            self.fx = self.fy = self.cx = self.cy = 0.0
            self._fx_b = 1.0
            self._u = self._v = self._xn = self._yn = np.empty((0,), dtype=np.float32)
            self._fb_y = self._db_y = self._rb_x = np.empty((0,), dtype=np.float32)

    def _build_grid(self, w_in, h_in):
        if not self.valid_intrinsics:
            return
        w_in = int(w_in)
        h_in = int(h_in)
        if w_in < 4 or h_in < 4:
            return
        sx = float(w_in) / float(self._w0)
        sy = float(h_in) / float(self._h0)
        self.w = w_in
        self.h = h_in
        self.fx = self._fx0 * sx
        self.fy = self._fy0 * sy
        self.cx = self._cx0 * sx
        self.cy = self._cy0 * sy
        self._fx_b = max(1e-6, float(self.fx * self.baseline_m))
        u = np.arange(0, self.w, self.step, dtype=np.float32)
        v = np.arange(0, self.h, self.step, dtype=np.float32)
        self._u = u
        self._v = v
        self._xn = (u - self.cx) / self.fx
        self._yn = (v - self.cy) / self.fy
        cq, sq = math.cos(self.mp), math.sin(self.mp)
        self._fb_y = (cq - sq * self._yn).astype(np.float32)
        self._db_y = (sq + cq * self._yn).astype(np.float32)
        self._rb_x = self._xn.astype(np.float32)

    def ensure_shape(self, h_in, w_in):
        if self.valid_intrinsics and (int(h_in) != self.h or int(w_in) != self.w):
            self._build_grid(w_in, h_in)

    def prism_roi(self, x_c, y_c, half_m, hagl, roll, pitch, z_lo=-0.35, z_hi=0.85):
        """Project 8 corners of landing prism into subsampled (v0, v1, u0, u1) indices."""
        if not self.valid_intrinsics or abs(float(x_c)) > 1e6 or abs(float(y_c)) > 1e6:
            return 0, 0, 0, 0
        R = d430_level_frame_basis(roll, pitch, self.mount_pitch_deg)
        cr, cp, sp = math.cos(roll), math.cos(pitch), math.sin(pitch)
        h_cam = hagl + sp * self.cam_dx + cp * cr * self.cam_dz
        x_cam = cp * self.cam_dx
        xs = (x_c - half_m - x_cam, x_c + half_m - x_cam)
        ys = (y_c - half_m, y_c + half_m)
        zs = (z_lo - h_cam, z_hi - h_cam)
        umin, vmin = float(self.w), float(self.h)
        umax, vmax = -1.0, -1.0
        RT = R.T
        for xx in xs:
            for yy in ys:
                for zz in zs:
                    xc = RT[0, 0] * xx + RT[0, 1] * yy + RT[0, 2] * zz
                    yc = RT[1, 0] * xx + RT[1, 1] * yy + RT[1, 2] * zz
                    zc = RT[2, 0] * xx + RT[2, 1] * yy + RT[2, 2] * zz
                    if zc > 0.15:
                        u_p = self.fx * (xc / zc) + self.cx
                        v_p = self.fy * (yc / zc) + self.cy
                        if u_p < umin:
                            umin = u_p
                        if u_p > umax:
                            umax = u_p
                        if v_p < vmin:
                            vmin = v_p
                        if v_p > vmax:
                            vmax = v_p
        if umax < 0.0 or vmax < 0.0 or umin >= self.w or vmin >= self.h:
            return 0, 0, 0, 0
        s = self.step
        u0 = max(0, int(math.floor(umin / s)) - 1)
        u1 = min(len(self._u), int(math.ceil(umax / s)) + 2)
        v0 = max(0, int(math.floor(vmin / s)) - 1)
        v1 = min(len(self._v), int(math.ceil(vmax / s)) + 2)
        return v0, v1, u0, u1

    @staticmethod
    def _decode_depth_m(sub, r_min, r_max):
        """Convert 2D uint16 (mm) or float (m) depth slice into (z_c_m float32, valid bool)."""
        if sub.dtype == np.uint16:
            z_c = sub.astype(np.float32) * np.float32(0.001)
            valid = (sub > 0) & (z_c >= np.float32(r_min)) & (z_c <= np.float32(r_max))
            return z_c, valid
        if np.issubdtype(sub.dtype, np.floating):
            z_c = sub.astype(np.float32)
            valid = np.isfinite(z_c) & (z_c >= np.float32(r_min)) & (z_c <= np.float32(r_max))
            z_c = np.where(valid, z_c, np.float32(0.0))
            return z_c, valid
        if np.issubdtype(sub.dtype, np.integer):
            z_c = sub.astype(np.float32) * np.float32(0.001)
            valid = (sub > 0) & (z_c >= np.float32(r_min)) & (z_c <= np.float32(r_max))
            return z_c, valid
        return None, None

    def project_footprint_points(self, depth_img, hagl, roll, pitch, x_c, y_c, half_m=0.5,
                                 z_min=-0.60, z_max=1.10, r_min=0.30, r_max=6.5, pad_m=0.0,
                                 speckle_filter=True):
        """Fast separable projection of pixels inside [x_c +- (half+pad), y_c +- (half+pad)]."""
        if (not self.valid_intrinsics
                or depth_img is None or not hasattr(depth_img, "shape") or depth_img.ndim != 2
                or depth_img.size == 0
                or not (_is_finite_num(x_c) and _is_finite_num(y_c))
                or abs(float(x_c)) > 1e6 or abs(float(y_c)) > 1e6):
            return None
        h_in, w_in = depth_img.shape
        if h_in < 4 or w_in < 4:
            return None
        self.ensure_shape(h_in, w_in)
        v0, v1, u0, u1 = self.prism_roi(x_c, y_c, half_m + pad_m, hagl, roll, pitch)
        if v1 <= v0 or u1 <= u0:
            return None
        s = self.step
        sub = depth_img[v0 * s:v1 * s:s, u0 * s:u1 * s:s]
        if sub.size == 0:
            return None
        z_c, valid = self._decode_depth_m(sub, r_min, r_max)
        if z_c is None or not valid.any():
            return None
        if speckle_filter and z_c.shape[0] >= 3 and z_c.shape[1] >= 3:
            sig_r = np.maximum(np.float32(0.11), z_c * z_c * np.float32(0.25 * 2.8 / self._fx_b))
            agree = np.zeros(z_c.shape, dtype=np.uint8)
            agree[1:, :] += (valid[:-1, :] & (np.abs(z_c[1:, :] - z_c[:-1, :]) <= sig_r[1:, :]))
            agree[:-1, :] += (valid[1:, :] & (np.abs(z_c[:-1, :] - z_c[1:, :]) <= sig_r[:-1, :]))
            agree[:, 1:] += (valid[:, :-1] & (np.abs(z_c[:, 1:] - z_c[:, :-1]) <= sig_r[:, 1:]))
            agree[:, :-1] += (valid[:, 1:] & (np.abs(z_c[:, :-1] - z_c[:, 1:]) <= sig_r[:, :-1]))
            valid = valid & (agree >= 1)
            if not valid.any():
                return None

        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        h_cam = np.float32(hagl + sp * self.cam_dx + cp * cr * self.cam_dz)
        x_cam = np.float32(cp * self.cam_dx)

        fb = self._fb_y[v0:v1]
        db = self._db_y[v0:v1]
        rb = self._rb_x[u0:u1]

        ufl = (np.float32(cp) * fb + np.float32(sp * cr) * db)[:, None] + (np.float32(sp * sr) * rb)[None, :]
        url = (np.float32(-sr) * db)[:, None] + (np.float32(cr) * rb)[None, :]
        udl = (np.float32(-sp) * fb + np.float32(cp * cr) * db)[:, None] + (np.float32(cp * sr) * rb)[None, :]

        X = x_cam + z_c * ufl
        Y = z_c * url
        Z = h_cam - z_c * udl

        hp = np.float32(half_m + pad_m)
        in_fp = (valid &
                 (X >= np.float32(x_c) - hp) & (X < np.float32(x_c) + hp) &
                 (Y >= np.float32(y_c) - hp) & (Y < np.float32(y_c) + hp) &
                 (Z >= np.float32(z_min)) & (Z <= np.float32(z_max)))
        if not in_fp.any():
            return None
        return X[in_fp], Y[in_fp], Z[in_fp], z_c[in_fp], np.abs(udl[in_fp])


def _slz_unknown(reason, coverage=0.0):
    return dict(
        status=SLZ_UNKNOWN,
        reason=str(reason),
        coverage=float(coverage) if math.isfinite(coverage) else 0.0,
        slope_deg=None,
        max_abs_res=None,
        rms_res=None,
        elev_c=None,
        score=0.0,
    )


class SafeLandingZoneScorer(object):
    """Single-frame D430 11.5-deg heteroscedastic 2.5D grid + Huber-IRLS plane + matched-filter SLZ scorer.

    Evaluates a 1.0 m x 1.0 m landing footprint in < 1.0 ms (x86_64 1-thread; ~4-7 ms Nano) using:
      - Analytical Intel D400 z^2 vertical uncertainty + robust floor noise self-calibration
      - 4-neighbor speckle rejection + 2-pass intra-cell flying-pixel trimming
      - Pre-coverage occluding-obstacle check + 4-quadrant fail-closed UNKNOWN gate
      - Inverse-variance Huber-IRLS ground plane fit (decoupled slope & rangefinder elevation check)
      - Upper-envelope vertical-face recovery + multi-scale O(1) matched filters & Haar step detector
    """

    def __init__(self, cell_m=0.10, foot_m=1.0, max_slope_deg=10.0,
                 sigma_disp_px=0.25, corr_factor=2.5, sigma_att_m=0.010,
                 step_min_m=0.075, z_score_thr=3.6, excess_rough_thr=0.070,
                 elev_ref_thr=0.22, min_cell_pts=3, min_cov=0.70, min_quad_cov=0.50,
                 mount_pitch_deg=D430_MOUNT_PITCH_DEG, cam_dz=D430_CAM_DZ_M,
                 cam_dx=D430_CAM_DX_M, fx=D430_FX, fy=D430_FY, cx=D430_CX, cy=D430_CY,
                 baseline_m=D430_BASELINE_M, step=2):
        self.cell_m = max(0.02, float(cell_m))
        self.foot_m = max(0.20, float(foot_m))
        self.nc = max(4, int(round(self.foot_m / self.cell_m)))
        self.max_slope_deg = float(max_slope_deg)
        self.sigma_disp_px = max(0.01, float(sigma_disp_px))
        self.corr_factor = max(1.0, float(corr_factor))
        self.sigma_att_m = max(0.001, float(sigma_att_m))
        self.step_min_m = float(step_min_m)
        self.z_score_thr = float(z_score_thr)
        self.excess_rough_thr = float(excess_rough_thr)
        self.elev_ref_thr = float(elev_ref_thr)
        self.min_cell_pts = max(1, int(min_cell_pts))
        self.min_cov = float(min_cov)
        self.min_quad_cov = float(min_quad_cov)
        self.proj = _D430SlzProjector(
            fx=fx, fy=fy, cx=cx, cy=cy, baseline_m=baseline_m,
            mount_pitch_deg=mount_pitch_deg, cam_dz=cam_dz, cam_dx=cam_dx, step=step,
        )
        offs = (np.arange(self.nc, dtype=np.float64) + 0.5) * self.cell_m - self.foot_m * 0.5
        gx, gy = np.meshgrid(offs, offs)
        self._cx_rel = gx.ravel()
        self._cy_rel = gy.ravel()
        half_n = self.nc // 2
        self._quad_masks = []
        for qy in (slice(0, half_n), slice(half_n, self.nc)):
            for qx in (slice(0, half_n), slice(half_n, self.nc)):
                m = np.zeros((self.nc, self.nc), dtype=bool)
                m[qy, qx] = True
                self._quad_masks.append(m.ravel())

    @staticmethod
    def _fit_irls_plane(x, y, z, inv_var, iters=4, huber_k=0.035):
        """3x3 weighted Huber-IRLS plane z = a*x + b*y + c over <= 100 cells (~0.04 ms)."""
        w = inv_var.copy()
        a = b = c = 0.0
        for _ in range(iters):
            sw = float(w.sum())
            if sw < 1e-12 or not math.isfinite(sw):
                break
            wx = w * x
            wy = w * y
            wz = w * z
            A = np.array([
                [float((wx * x).sum()), float((wx * y).sum()), float(wx.sum())],
                [float((wx * y).sum()), float((wy * y).sum()), float(wy.sum())],
                [float(wx.sum()), float(wy.sum()), sw],
            ], dtype=np.float64)
            rhs = np.array([
                float((wx * z).sum()),
                float((wy * z).sum()),
                float(wz.sum()),
            ], dtype=np.float64)
            try:
                sol = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(sol).all():
                break
            a, b, c = float(sol[0]), float(sol[1]), float(sol[2])
            res = np.abs(z - (a * x + b * y + c))
            w = inv_var * np.where(res <= huber_k, 1.0, huber_k / np.maximum(res, 1e-6))
        return a, b, c

    @staticmethod
    def _matched_patch_hazard(res_f32, inv_v_f32, ok_f32, ksize, min_cells, min_h_m, z_thr):
        """O(1) inverse-variance weighted multi-cell matched filter on the nc x nc residual grid."""
        wr = cv2.boxFilter(res_f32 * inv_v_f32, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        wsum = cv2.boxFilter(inv_v_f32, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        csum = cv2.boxFilter(ok_f32, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        valid_p = (csum >= float(min_cells)) & (wsum > 1e-6)
        if not valid_p.any():
            return False, 0.0, 0.0
        mu = np.where(valid_p, wr / np.where(valid_p, wsum, 1.0), 0.0)
        sig = np.where(valid_p, 1.0 / np.sqrt(np.where(valid_p, wsum, 1.0)), 1.0)
        sig_eff = sig * 1.15
        z_sc = np.where(valid_p, np.abs(mu) / np.maximum(sig_eff, 1e-4), 0.0)
        hit = valid_p & (np.abs(mu) > float(min_h_m)) & (z_sc > float(z_thr))
        return bool(hit.any()), float(np.abs(mu).max()), float(z_sc.max())

    def evaluate_grid(self, z_grid, sig_grid, ok_grid, excess_grid=None):
        """Evaluate an (nc x nc) elevation grid + per-cell uncertainty -> RFC-8259 JSON-safe verdict."""
        nc = self.nc
        nb = nc * nc
        if (z_grid is None or sig_grid is None or ok_grid is None
                or z_grid.shape != (nc, nc) or sig_grid.shape != (nc, nc) or ok_grid.shape != (nc, nc)):
            return _slz_unknown("invalid_grid")
        ok_clean = np.asarray(ok_grid, dtype=bool) & np.isfinite(z_grid) & np.isfinite(sig_grid)
        ok = ok_clean.ravel()
        n_ok = int(ok.sum())
        cov = float(n_ok) / float(nb)
        if n_ok < 3:
            return _slz_unknown("low_coverage", coverage=cov)

        zv_all = z_grid.ravel()[ok].astype(np.float64)
        sv_all = np.maximum(sig_grid.ravel()[ok].astype(np.float64), 0.006)
        cov_complete = (cov >= self.min_cov) and (n_ok >= 12)
        if cov_complete:
            for qm in self._quad_masks:
                if float((ok & qm).sum()) / float(qm.sum()) < self.min_quad_cov:
                    cov_complete = False
                    break

        if not cov_complete:
            high_cells = int((np.abs(zv_all) > np.maximum(0.20, 4.0 * sv_all)).sum())
            z_span = float(np.percentile(zv_all, 95) - np.percentile(zv_all, 5)) if n_ok >= 6 else 0.0
            med_s = float(np.median(sv_all))
            if high_cells >= 3 or (n_ok >= 16 and z_span > max(0.24, 6.5 * med_s)):
                return dict(
                    status=SLZ_UNSAFE,
                    reason="occluding_obstacle(hi=%d,span=%.2fm)" % (high_cells, z_span),
                    coverage=cov,
                    slope_deg=None,
                    max_abs_res=float(z_span),
                    rms_res=None,
                    elev_c=float(np.median(zv_all)),
                    score=0.0,
                )
            return _slz_unknown("low_or_occluded_coverage", coverage=cov)

        xv = self._cx_rel[ok]
        yv = self._cy_rel[ok]
        inv_var = 1.0 / (sv_all * sv_all)

        # 1. Decoupled Huber-IRLS ground plane fit (immune to small boxes/cables tilting plane)
        a, b, c = self._fit_irls_plane(xv, yv, zv_all, inv_var)
        slope_deg = math.degrees(math.atan(math.hypot(a, b)))

        # 2. Residuals against IRLS ground plane + upper-envelope vertical-face recovery
        z_full = np.where(ok_clean, z_grid.astype(np.float64), 0.0)
        s_full = np.where(ok_clean, np.maximum(sig_grid.astype(np.float64), 0.006), 1.0)
        plane_full = (a * self._cx_rel + b * self._cy_rel + c).reshape(nc, nc)
        res_full = np.where(ok_clean, z_full - plane_full, 0.0)
        if excess_grid is not None and excess_grid.shape == (nc, nc):
            ex_f = np.where(ok_clean & np.isfinite(excess_grid), np.maximum(excess_grid.astype(np.float64), 0.0), 0.0)
            res_env = np.where(res_full >= 0.0, res_full + 0.85 * ex_f, res_full - 0.85 * ex_f)
        else:
            ex_f = None
            res_env = res_full
        abs_res = np.abs(res_env)

        res_f32 = res_env.astype(np.float32)
        ok_f32 = ok_clean.astype(np.float32)
        inv_v_f32 = np.where(ok_clean, (1.0 / (s_full * s_full)).astype(np.float32), np.float32(0.0))

        # 2a-2c. Multi-scale inverse-variance weighted matched filters (box, lump, cable/curb strips)
        hit_2x2, mu_2x2, z_2x2 = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (2, 2), min_cells=3, min_h_m=0.062, z_thr=3.7)
        hit_3x3, mu_3x3, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (3, 3), min_cells=5, min_h_m=0.052, z_thr=3.8)
        hit_1x5, mu_1x5, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (5, 1), min_cells=4, min_h_m=0.044, z_thr=3.6)
        hit_5x1, mu_5x1, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (1, 5), min_cells=4, min_h_m=0.044, z_thr=3.6)
        hit_2x5, mu_2x5, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (5, 2), min_cells=7, min_h_m=0.038, z_thr=3.7)
        hit_5x2, mu_5x2, _ = self._matched_patch_hazard(
            res_f32, inv_v_f32, ok_f32, (2, 5), min_cells=7, min_h_m=0.038, z_thr=3.7)
        hit_strip = hit_1x5 or hit_5x1 or hit_2x5 or hit_5x2
        mu_strip = max(mu_1x5, mu_5x1, mu_2x5, mu_5x2)

        # 2d. Extreme single-cell spike guard
        cell_thr = np.maximum(0.125, 4.6 * s_full)
        extreme_single = bool((ok_clean & (abs_res > cell_thr)).any())

        # 3. 2-sided Haar split-window step filter (catches curbs/steps even if plane tilts ~9 deg)
        wr_h = cv2.boxFilter(res_f32 * inv_v_f32, cv2.CV_32F, (2, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        ws_h = cv2.boxFilter(inv_v_f32, cv2.CV_32F, (2, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        cs_h = cv2.boxFilter(ok_f32, cv2.CV_32F, (2, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        ok_h = (cs_h >= 4.0) & (ws_h > 1e-6)
        mu_h = np.where(ok_h, wr_h / np.where(ok_h, ws_h, 1.0), 0.0)
        var_h = np.where(ok_h, 1.32 / np.where(ok_h, ws_h, 1.0), 1.0)
        pair_x = ok_h[:, 2:] & ok_h[:, :-2]
        diff_x = np.where(pair_x, np.abs(mu_h[:, 2:] - mu_h[:, :-2]), 0.0)
        sig_dx = np.sqrt(var_h[:, 2:] + var_h[:, :-2])
        hit_step_x = bool((pair_x & (diff_x > 0.085) & (diff_x > 3.9 * sig_dx)).any())

        wr_v = cv2.boxFilter(res_f32 * inv_v_f32, cv2.CV_32F, (3, 2), normalize=False, borderType=cv2.BORDER_CONSTANT)
        ws_v = cv2.boxFilter(inv_v_f32, cv2.CV_32F, (3, 2), normalize=False, borderType=cv2.BORDER_CONSTANT)
        cs_v = cv2.boxFilter(ok_f32, cv2.CV_32F, (3, 2), normalize=False, borderType=cv2.BORDER_CONSTANT)
        ok_v = (cs_v >= 4.0) & (ws_v > 1e-6)
        mu_v = np.where(ok_v, wr_v / np.where(ok_v, ws_v, 1.0), 0.0)
        var_v = np.where(ok_v, 1.32 / np.where(ok_v, ws_v, 1.0), 1.0)
        pair_y = ok_v[2:, :] & ok_v[:-2, :]
        diff_y = np.where(pair_y, np.abs(mu_v[2:, :] - mu_v[:-2, :]), 0.0)
        sig_dy = np.sqrt(var_v[2:, :] + var_v[:-2, :])
        hit_step_y = bool((pair_y & (diff_y > 0.085) & (diff_y > 3.9 * sig_dy)).any())
        max_step_diff = max(float(diff_x.max()) if diff_x.size else 0.0,
                            float(diff_y.max()) if diff_y.size else 0.0)

        # 4. Excess sub-cell roughness (narrow chair legs / vertical rims inside 10 cm cell)
        n_rough_cells = 0
        max_excess_rough = 0.0
        if ex_f is not None:
            max_excess_rough = float(ex_f.max())
            rough_u8 = (ok_clean & (ex_f > self.excess_rough_thr)).astype(np.uint8)
            nbr_r = cv2.boxFilter(rough_u8, cv2.CV_16S, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            n_rough_cells = int(((rough_u8 > 0) & (nbr_r >= 2)).sum())

        # 5. Rangefinder ground-plane elevation check (rejects landing on a huge flat elevated table)
        elev_err = abs(c)

        max_abs_res = float(abs_res[ok_clean].max()) if ok_clean.any() else 0.0
        rms_res = float(math.sqrt(float((res_full[ok_clean] ** 2).mean()))) if ok_clean.any() else 0.0

        reasons = []
        if slope_deg > self.max_slope_deg:
            reasons.append("slope=%.1fdeg" % slope_deg)
        if hit_2x2 or hit_3x3 or hit_strip or extreme_single:
            reasons.append("matched(2x2=%.3f/z%.1f,3x3=%.3f,str=%.3f)" % (
                mu_2x2, z_2x2, mu_3x3, mu_strip))
        if hit_step_x or hit_step_y:
            reasons.append("haar_step=%.3fm" % max_step_diff)
        if n_rough_cells >= 2:
            reasons.append("rough=%.3fm(%dc)" % (max_excess_rough, n_rough_cells))
        if elev_err > self.elev_ref_thr:
            reasons.append("elev_ref=%.2fm" % c)

        q_slope = max(0.0, 1.0 - slope_deg / max(self.max_slope_deg, 1.0))
        q_flat = max(0.0, 1.0 - max(mu_2x2, mu_3x3) / 0.10)
        q_cov = min(1.0, cov)
        quality = float(0.45 * q_flat + 0.35 * q_slope + 0.20 * q_cov)

        if reasons:
            return dict(
                status=SLZ_UNSAFE,
                reason=",".join(reasons),
                coverage=float(cov),
                slope_deg=float(slope_deg),
                max_abs_res=float(max_abs_res),
                rms_res=float(rms_res),
                elev_c=float(c),
                score=0.0,
            )
        return dict(
            status=SLZ_SAFE,
            reason="ok",
            coverage=float(cov),
            slope_deg=float(slope_deg),
            max_abs_res=float(max_abs_res),
            rms_res=float(rms_res),
            elev_c=float(c),
            score=float(quality),
        )

    def build_cell_grid(self, depth_img, hagl, roll, pitch, x_c, y_c):
        """Aggregate depth frame into (nc x nc) robust elevation, analytical sigma, ok, excess roughness."""
        nc = self.nc
        nb = nc * nc
        z0 = np.zeros((nc, nc), dtype=np.float32)
        if (not self.proj.valid_intrinsics
                or not (_is_finite_num(hagl) and _is_finite_num(roll) and _is_finite_num(pitch)
                        and _is_finite_num(x_c) and _is_finite_num(y_c)
                        and 0.15 <= float(hagl) <= 12.0
                        and abs(float(roll)) <= 1.25 and abs(float(pitch)) <= 1.25
                        and abs(float(x_c)) <= 1e6 and abs(float(y_c)) <= 1e6)):
            return z0, np.ones((nc, nc), dtype=np.float32), np.zeros((nc, nc), dtype=bool), z0
        hagl_f, roll_f, pitch_f = float(hagl), float(roll), float(pitch)
        x_cf, y_cf = float(x_c), float(y_c)
        half = self.foot_m * 0.5
        res = self.proj.project_footprint_points(
            depth_img, hagl_f, roll_f, pitch_f, x_cf, y_cf, half_m=half, speckle_filter=True)
        if res is None:
            return z0, np.ones((nc, nc), dtype=np.float32), np.zeros((nc, nc), dtype=bool), z0
        X, Y, Z, z_c, abs_udl = res
        sig_px = (z_c * z_c * np.float32(self.sigma_disp_px / self.proj._fx_b)) * np.maximum(abs_udl, np.float32(0.18))
        ix = np.clip(((X - np.float32(x_cf - half)) / np.float32(self.cell_m)).astype(np.int32), 0, nc - 1)
        iy = np.clip(((Y - np.float32(y_cf - half)) / np.float32(self.cell_m)).astype(np.int32), 0, nc - 1)
        cid = iy * nc + ix

        cnt1 = np.bincount(cid, minlength=nb)
        s_z1 = np.bincount(cid, weights=Z, minlength=nb)
        s_sp = np.bincount(cid, weights=sig_px, minlength=nb)
        c1_safe = np.maximum(cnt1, 1)
        mean1 = (s_z1 / c1_safe).astype(np.float32)
        sp_mean1 = (s_sp / c1_safe).astype(np.float32)

        trim_thr = np.maximum(np.float32(0.12), np.float32(2.6) * sp_mean1[cid])
        keep = np.abs(Z - mean1[cid]) <= trim_thr
        # Bimodal overhang guard (tables / chair seats where floor z=0 & top z=0.65 share a cell):
        # if trimming drops >40% of a populated cell (cnt1 >= 4), it is a physical multi-layer overhang
        # rather than a stray flying pixel -> keep the upper obstacle layer (Z >= mean1)!
        cnt_trim = np.bincount(cid[keep], minlength=nb) if keep.any() else np.zeros(nb, dtype=np.int64)
        bimodal = (cnt1 >= 4) & (cnt_trim < np.maximum(2, (cnt1 * 3) // 5))
        if bimodal.any():
            keep = np.where(bimodal[cid], Z >= mean1[cid], keep)
        if keep.any():
            cid_k = cid[keep]
            Z_k = Z[keep]
            sp_k = sig_px[keep]
        else:
            cid_k, Z_k, sp_k = cid, Z, sig_px

        cnt = np.bincount(cid_k, minlength=nb)
        ok = cnt >= self.min_cell_pts
        c_safe = np.maximum(cnt, 1)
        s_z = np.bincount(cid_k, weights=Z_k, minlength=nb)
        s_z2 = np.bincount(cid_k, weights=Z_k * Z_k, minlength=nb)
        s_sp2 = np.bincount(cid_k, weights=sp_k * sp_k, minlength=nb)

        z_mean = (s_z / c_safe).astype(np.float32)
        var_obs = np.maximum(s_z2 / c_safe - z_mean * z_mean, 0.0)
        var_noise = (s_sp2 / c_safe).astype(np.float64)

        cal_m = cnt >= 6
        if int(cal_m.sum()) >= 15:
            ratio = np.sqrt(var_obs[cal_m] / np.maximum(var_noise[cal_m], 1e-6))
            noise_scale = float(min(1.35, max(1.0, float(np.median(ratio)) / 0.85)))
        else:
            noise_scale = 1.0
        var_noise_cal = var_noise * (noise_scale * noise_scale)

        n_eff = np.maximum(1.0, cnt.astype(np.float64) / self.corr_factor)
        sig_cell = np.sqrt(var_noise_cal / n_eff + self.sigma_att_m * self.sigma_att_m).astype(np.float32)
        excess_r = np.sqrt(np.maximum(var_obs - 1.45 * var_noise_cal, 0.0)).astype(np.float32)

        return (z_mean.reshape(nc, nc), sig_cell.reshape(nc, nc),
                ok.reshape(nc, nc), excess_r.reshape(nc, nc))

    def score(self, depth_img, hagl, roll, pitch, x_c, y_c):
        """Score a 1.0 m x 1.0 m footprint centered at level (x_c, y_c) from one D430 depth frame."""
        if (not self.proj.valid_intrinsics
                or not (_is_finite_num(hagl) and _is_finite_num(roll) and _is_finite_num(pitch)
                        and _is_finite_num(x_c) and _is_finite_num(y_c)
                        and 0.15 <= float(hagl) <= 12.0
                        and abs(float(roll)) <= 1.25 and abs(float(pitch)) <= 1.25
                        and abs(float(x_c)) <= 1e6 and abs(float(y_c)) <= 1e6)):
            return _slz_unknown("invalid_input")
        z_g, s_g, ok_g, ex_g = self.build_cell_grid(depth_img, hagl, roll, pitch, x_c, y_c)
        return self.evaluate_grid(z_g, s_g, ok_g, ex_g)


class MultiFrameSlzMap(object):
    """Robot-centric 3.6 m x 3.6 m (36x36 @ 0.10 m) inverse-variance SLZ elevation map.

    Solves the 11.5-deg forward D430 overhead blind zone via Fankhauser (RA-L 2018) temporal
    fusion across approach frames (< 1.4 ms/frame) and finds the nearest obstacle-free 1.0 m x 1.0 m
    landing offset via O(1) integral + morphological pre-screening (~1.0 ms).
    """

    def __init__(self, map_m=3.6, cell_m=0.10, foot_m=1.0,
                 sigma_disp_px=0.25, corr_factor=3.0, sigma_att_m=0.010,
                 mount_pitch_deg=D430_MOUNT_PITCH_DEG, cam_dz=D430_CAM_DZ_M,
                 cam_dx=D430_CAM_DX_M, fx=D430_FX, fy=D430_FY, cx=D430_CX, cy=D430_CY,
                 baseline_m=D430_BASELINE_M, step=3):
        self.map_m = max(1.2, float(map_m))
        self.cell_m = max(0.02, float(cell_m))
        self.foot_m = max(0.20, float(foot_m))
        self.nm = max(12, int(round(self.map_m / self.cell_m)))
        self.half_map = 0.5 * self.nm * self.cell_m
        self.sigma_disp_px = max(0.01, float(sigma_disp_px))
        self.corr_factor = max(1.0, float(corr_factor))
        self.sigma_att_m = max(0.001, float(sigma_att_m))
        self.proj = _D430SlzProjector(
            fx=fx, fy=fy, cx=cx, cy=cy, baseline_m=baseline_m,
            mount_pitch_deg=mount_pitch_deg, cam_dz=cam_dz, cam_dx=cam_dx, step=step,
        )
        self.eval_slz = SafeLandingZoneScorer(
            cell_m=self.cell_m, foot_m=self.foot_m, sigma_disp_px=self.sigma_disp_px,
            corr_factor=self.corr_factor, sigma_att_m=self.sigma_att_m,
            mount_pitch_deg=mount_pitch_deg, cam_dz=cam_dz, cam_dx=cam_dx,
            fx=fx, fy=fy, cx=cx, cy=cy, baseline_m=baseline_m, step=step,
        )
        self.reset()

    def reset(self, origin_xy=(0.0, 0.0)):
        """Reset elevation map centered around world-level origin_xy."""
        ox = float(origin_xy[0]) if (origin_xy is not None and len(origin_xy) >= 2
                                     and _is_finite_num(origin_xy[0]) and abs(float(origin_xy[0])) <= 1e6) else 0.0
        oy = float(origin_xy[1]) if (origin_xy is not None and len(origin_xy) >= 2
                                     and _is_finite_num(origin_xy[1]) and abs(float(origin_xy[1])) <= 1e6) else 0.0
        self.origin_x = ox - self.half_map
        self.origin_y = oy - self.half_map
        nm = self.nm
        self.z_mean = np.zeros((nm, nm), dtype=np.float32)
        self.z_var = np.full((nm, nm), 1.0e4, dtype=np.float32)
        self.excess = np.zeros((nm, nm), dtype=np.float32)
        self.n_frames = np.zeros((nm, nm), dtype=np.int32)
        self.total_updates = 0

    def update(self, depth_img, hagl, roll, pitch, drone_xy=(0.0, 0.0), drift_var_add=1.0e-5):
        """Fuse one D430 depth frame at level pose (drone_xy, hagl, roll, pitch). Returns True if fused."""
        if (not self.proj.valid_intrinsics
                or depth_img is None or not hasattr(depth_img, "shape") or depth_img.ndim != 2
                or depth_img.size == 0 or depth_img.shape[0] < 4 or depth_img.shape[1] < 4
                or drone_xy is None or len(drone_xy) < 2
                or not (_is_finite_num(hagl) and _is_finite_num(roll) and _is_finite_num(pitch)
                        and _is_finite_num(drone_xy[0]) and _is_finite_num(drone_xy[1]))
                or not (0.15 <= float(hagl) <= 12.0)
                or abs(float(roll)) > 1.25 or abs(float(pitch)) > 1.25
                or abs(float(drone_xy[0])) > 1e6 or abs(float(drone_xy[1])) > 1e6):
            return False
        hagl_f, roll_f, pitch_f = float(hagl), float(roll), float(pitch)
        dx_f, dy_f = float(drone_xy[0]), float(drone_xy[1])
        d_add = float(drift_var_add) if (_is_finite_num(drift_var_add) and 0.0 <= float(drift_var_add) <= 1e6) else 0.0
        self.total_updates += 1
        if d_add > 0.0:
            obs = self.n_frames > 0
            self.z_var[obs] += np.float32(d_add)

        self.proj.ensure_shape(depth_img.shape[0], depth_img.shape[1])
        s = self.proj.step
        v0 = max(0, int(round(0.22 * self.proj.h / s)))
        sub = depth_img[v0 * s::s, ::s]
        if sub.size == 0:
            return False
        z_c, valid = self.proj._decode_depth_m(sub, 0.30, 5.0)
        if z_c is None or not valid.any():
            return False
        if z_c.shape[0] >= 3 and z_c.shape[1] >= 3:
            sig_r = np.maximum(np.float32(0.11), z_c * z_c * np.float32(0.25 * 2.8 / self.proj._fx_b))
            agree = np.zeros(z_c.shape, dtype=np.uint8)
            agree[1:, :] += (valid[:-1, :] & (np.abs(z_c[1:, :] - z_c[:-1, :]) <= sig_r[1:, :]))
            agree[:-1, :] += (valid[1:, :] & (np.abs(z_c[:-1, :] - z_c[1:, :]) <= sig_r[:-1, :]))
            agree[:, 1:] += (valid[:, :-1] & (np.abs(z_c[:, 1:] - z_c[:, :-1]) <= sig_r[:, 1:]))
            agree[:, :-1] += (valid[:, 1:] & (np.abs(z_c[:, :-1] - z_c[:, 1:]) <= sig_r[:, :-1]))
            valid = valid & (agree >= 1)
            if not valid.any():
                return False

        cr, sr = math.cos(roll_f), math.sin(roll_f)
        cp, sp = math.cos(pitch_f), math.sin(pitch_f)
        h_cam = np.float32(hagl_f + sp * self.proj.cam_dx + cp * cr * self.proj.cam_dz)
        x_cam = np.float32(dx_f + cp * self.proj.cam_dx)
        y_cam = np.float32(dy_f)

        fb = self.proj._fb_y[v0:]
        db = self.proj._db_y[v0:]
        rb = self.proj._rb_x
        ufl = (np.float32(cp) * fb + np.float32(sp * cr) * db)[:, None] + (np.float32(sp * sr) * rb)[None, :]
        url = (np.float32(-sr) * db)[:, None] + (np.float32(cr) * rb)[None, :]
        udl = (np.float32(-sp) * fb + np.float32(cp * cr) * db)[:, None] + (np.float32(cp * sr) * rb)[None, :]

        X = x_cam + z_c * ufl
        Y = y_cam + z_c * url
        Z = h_cam - z_c * udl

        nm = self.nm
        in_map = (valid &
                  (X >= np.float32(self.origin_x)) & (X < np.float32(self.origin_x + nm * self.cell_m)) &
                  (Y >= np.float32(self.origin_y)) & (Y < np.float32(self.origin_y + nm * self.cell_m)) &
                  (Z >= np.float32(-0.60)) & (Z <= np.float32(1.10)))
        if not in_map.any():
            return False
        Xm, Ym, Zm = X[in_map], Y[in_map], Z[in_map]
        zc_m = z_c[in_map]
        udl_m = np.abs(udl[in_map])
        sig_px = (zc_m * zc_m * np.float32(self.sigma_disp_px / self.proj._fx_b)) * np.maximum(udl_m, np.float32(0.18))

        ix = np.clip(((Xm - np.float32(self.origin_x)) / np.float32(self.cell_m)).astype(np.int32), 0, nm - 1)
        iy = np.clip(((Ym - np.float32(self.origin_y)) / np.float32(self.cell_m)).astype(np.int32), 0, nm - 1)
        cid = iy * nm + ix
        nb = nm * nm

        cnt1 = np.bincount(cid, minlength=nb)
        s_z1 = np.bincount(cid, weights=Zm, minlength=nb)
        s_sp = np.bincount(cid, weights=sig_px, minlength=nb)
        c1_s = np.maximum(cnt1, 1)
        m1 = (s_z1 / c1_s).astype(np.float32)
        sp1 = (s_sp / c1_s).astype(np.float32)
        keep = np.abs(Zm - m1[cid]) <= np.maximum(np.float32(0.14), np.float32(3.0) * sp1[cid])
        cnt_trim = np.bincount(cid[keep], minlength=nb) if keep.any() else np.zeros(nb, dtype=np.int64)
        bimodal = (cnt1 >= 4) & (cnt_trim < np.maximum(2, (cnt1 * 3) // 5))
        if bimodal.any():
            keep = np.where(bimodal[cid], Zm >= m1[cid], keep)
        if keep.any():
            cid, Zm, sig_px = cid[keep], Zm[keep], sig_px[keep]
        cnt = np.bincount(cid, minlength=nb)
        ok = cnt >= 2
        if not ok.any():
            return False
        c_s = np.maximum(cnt, 1)
        z_obs = (np.bincount(cid, weights=Zm, minlength=nb) / c_s).astype(np.float32)
        z2_obs = (np.bincount(cid, weights=Zm * Zm, minlength=nb) / c_s).astype(np.float32)
        sp2_obs = (np.bincount(cid, weights=sig_px * sig_px, minlength=nb) / c_s).astype(np.float32)
        var_obs = np.maximum(z2_obs - z_obs * z_obs, np.float32(0.0))
        n_eff = np.maximum(np.float32(1.0), cnt.astype(np.float32) / np.float32(self.corr_factor))
        r_var = (sp2_obs / n_eff + np.float32(self.sigma_att_m * self.sigma_att_m)).astype(np.float32)
        ex_obs = np.sqrt(np.maximum(var_obs - np.float32(1.35) * sp2_obs, np.float32(0.0)))

        ok2d = ok.reshape(nm, nm)
        z_o = z_obs.reshape(nm, nm)[ok2d]
        r_v = r_var.reshape(nm, nm)[ok2d]
        ex_o = ex_obs.reshape(nm, nm)[ok2d]
        prior_n = self.n_frames[ok2d]
        prior_z = self.z_mean[ok2d]
        prior_v = self.z_var[ok2d]

        init = prior_n == 0
        innov = np.abs(z_o - prior_z)
        gate = np.sqrt(prior_v + r_v)
        r_eff = np.where((~init) & (innov > np.float32(3.0) * gate),
                         r_v * (innov / np.maximum(gate, np.float32(1e-3))), r_v)
        k_gain = prior_v / (prior_v + r_eff)
        new_z = np.where(init, z_o, prior_z + k_gain * (z_o - prior_z))
        new_v = np.where(init, r_v, (np.float32(1.0) - k_gain) * prior_v)
        new_v = np.maximum(new_v, np.float32(0.004 * 0.004))
        new_ex = np.where(init, ex_o, np.float32(0.65) * self.excess[ok2d] + np.float32(0.35) * ex_o)

        self.z_mean[ok2d] = new_z
        self.z_var[ok2d] = new_v
        self.excess[ok2d] = new_ex
        self.n_frames[ok2d] = prior_n + 1
        return True

    def score_spot(self, x_c, y_c):
        """Evaluate the 1.0 m x 1.0 m footprint centered at world (x_c, y_c) from fused memory."""
        if not (_is_finite_num(x_c) and _is_finite_num(y_c)
                and abs(float(x_c)) <= 1e6 and abs(float(y_c)) <= 1e6):
            return _slz_unknown("invalid_coords")
        nc = self.eval_slz.nc
        ix0 = int(round((float(x_c) - self.foot_m * 0.5 - self.origin_x) / self.cell_m))
        iy0 = int(round((float(y_c) - self.foot_m * 0.5 - self.origin_y) / self.cell_m))
        if ix0 < 0 or iy0 < 0 or (ix0 + nc) > self.nm or (iy0 + nc) > self.nm:
            return _slz_unknown("out_of_map")
        min_obs = 2 if self.total_updates >= 3 else 1
        z_g = self.z_mean[iy0:iy0 + nc, ix0:ix0 + nc]
        s_g = np.sqrt(self.z_var[iy0:iy0 + nc, ix0:ix0 + nc])
        ok_g = self.n_frames[iy0:iy0 + nc, ix0:ix0 + nc] >= min_obs
        ex_g = self.excess[iy0:iy0 + nc, ix0:ix0 + nc]
        return self.eval_slz.evaluate_grid(z_g, s_g, ok_g, ex_g)

    def find_best_safe_spot(self, target_xy, search_radius_m=1.0, stride_cells=2):
        """O(1) integral + morphological max/min pre-filter + exact SafeLandingZoneScorer verification."""
        if (target_xy is None or len(target_xy) < 2
                or not (_is_finite_num(target_xy[0]) and _is_finite_num(target_xy[1])
                        and _is_finite_num(search_radius_m))
                or abs(float(target_xy[0])) > 1e6 or abs(float(target_xy[1])) > 1e6
                or float(search_radius_m) < 0.0 or float(search_radius_m) > 1e6):
            return None
        stride = max(1, int(stride_cells))
        nc = self.eval_slz.nc
        min_obs = 2 if self.total_updates >= 3 else 1
        ok_m = self.n_frames >= min_obs
        if int(ok_m.sum()) < int(self.eval_slz.min_cov * nc * nc):
            return None
        ok_f = ok_m.astype(np.float32)
        ic = cv2.integral(ok_f)
        cov_map = (ic[nc:, nc:] - ic[:-nc, nc:] - ic[nc:, :-nc] + ic[:-nc, :-nc]) / float(nc * nc)
        k_win = np.ones((nc, nc), dtype=np.uint8)
        z_hi = cv2.dilate(np.where(ok_m, self.z_mean, np.float32(-10.0)), k_win,
                          anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
        z_lo = cv2.erode(np.where(ok_m, self.z_mean, np.float32(10.0)), k_win,
                         anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
        h_ny, h_nx = cov_map.shape
        span_map = z_hi[:h_ny, :h_nx] - z_lo[:h_ny, :h_nx]
        abs_max_map = np.maximum(np.abs(z_hi[:h_ny, :h_nx]), np.abs(z_lo[:h_ny, :h_nx]))

        tx, ty = float(target_xy[0]), float(target_xy[1])
        sr_m = float(search_radius_m)
        cands = []
        for iy0 in range(0, h_ny, stride):
            cy = self.origin_y + (iy0 + 0.5 * nc) * self.cell_m
            for ix0 in range(0, h_nx, stride):
                if cov_map[iy0, ix0] < self.eval_slz.min_cov:
                    continue
                if span_map[iy0, ix0] > 0.14 or abs_max_map[iy0, ix0] > 0.24:
                    continue
                cx = self.origin_x + (ix0 + 0.5 * nc) * self.cell_m
                dist = math.hypot(cx - tx, cy - ty)
                if dist <= sr_m:
                    cands.append((dist, ix0, iy0, cx, cy))
        cands.sort(key=lambda item: item[0])
        for dist, ix0, iy0, cx, cy in cands:
            res = self.eval_slz.evaluate_grid(
                self.z_mean[iy0:iy0 + nc, ix0:ix0 + nc],
                np.sqrt(self.z_var[iy0:iy0 + nc, ix0:ix0 + nc]),
                ok_m[iy0:iy0 + nc, ix0:ix0 + nc],
                self.excess[iy0:iy0 + nc, ix0:ix0 + nc],
            )
            if res["status"] == SLZ_SAFE:
                return dict(x=float(cx), y=float(cy), dist_m=float(dist), verdict=res)
        return None
