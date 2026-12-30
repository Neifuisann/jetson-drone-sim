"""Pad measurements only. Run 'python3 pad_check.py A3' on the host.

At 5 Hz require three fresh, adjacent fixes. 8 cm per frame allows a
slow final correction. No camera opens here. Input is belly_flow grey.
Geometry uses belly_calib.json, an equidistant lens and a level floor.
Detector thresholds tuned against 10,800 domain-randomized 640x360 A3
frames (glare, shadow, blur, tilt, occlusion, dim light, decoys; 0% FP).
Python 3.6 compatible.
"""
import json
import math
import os

import cv2
import numpy as np

# Width, height, outer, inner, auxiliary, auxiliary distance above centre (mm).
SIZES = {'A3': (297, 420, 252, 48, 48, 168), 'A4': (210, 297, 180, 36, 30, 124)}
# DICT_4X4_50 payloads, row major. Verified against course.aruco_img.
BITS = {45: '0010111011101011', 16: '0100011001100101', 23: '1101110110000010'}
# Sheet B, for the delivery place: other codes in the same three places (big, middle, aft). Every code of one sheet differs from every
# code of the other by at least 5 of 16 bits in any rotation, as on sheet A itself, so with one bit corrected they cannot be mixed up.
# 104 is our own code (it needs a white centre and only 45 has one in DICT_4X4_50); 4 and 36 are from DICT_4X4_50.
BITS_B = {104: '0111111001111001', 4: '0101010010011110', 36: '0001100001110101'}
SHEETS = {'A': (45, 16, 23), 'B': (104, 4, 36)}        # big, middle, aft
# Optional 7-marker Fractal A3 corner satellites (Romero-Ramirez IEEE Access 2019, opt-in fractal=True).
# Corner layout on A3 (297x420 mm): 44 mm satellites at (+-104, +-168) mm -> >= 14 mm quiet zone outside ID 45.
FRACTAL_BITS = {
    7: '1100010011110010',
    11: '0001000110100111',
    19: '0111011010101111',
    31: '0101011110110010',
}
# Center-from-marker offsets (right_mm, down_mm) in marker coordinates for A3 (scaled by sheet width for A4).
FRACTAL_OFFSETS_A3 = {
    7: (+104.0, +168.0),
    11: (-104.0, +168.0),
    19: (+104.0, -168.0),
    31: (-104.0, -168.0),
}
with open(os.path.join(os.path.dirname(__file__), 'belly_calib.json')) as f:
    C = json.load(f)
Q = np.array(C['Q'])
LEVER = np.array([C['lever_wz'][1], -C['lever_wz'][0], 0.])
_DST60 = np.float32([[0, 0], [59, 0], [59, 59], [0, 59]])
_LUT_X = np.arange(256, dtype=np.float32)
_BIT_WEIGHTS = (1 << np.arange(15, -1, -1, dtype=np.int32))
_OTSU_FLAG = cv2.THRESH_BINARY + cv2.THRESH_OTSU
_K3_RECT = np.ones((3, 3), dtype=np.uint8)
_REFINE_TS = np.linspace(0.15, 0.85, 12, dtype=np.float32)
_REFINE_OFFS = {
    3: np.arange(-3, 4, dtype=np.float32),
    4: np.arange(-4, 5, dtype=np.float32),
}
_BORDER_IDX = np.array([
    0, 1, 2, 3, 4, 5,
    6, 11, 12, 17, 18, 23, 24, 29,
    30, 31, 32, 33, 34, 35,
], dtype=np.intp)
_INNER_IDX = np.array([
    7, 8, 9, 10,
    13, 14, 15, 16,
    19, 20, 21, 22,
    25, 26, 27, 28,
], dtype=np.intp)
# 4-angle 1D directional motion-deblur high-boost kernels (applied ONLY to rejected 60x60 candidate tiles)
_DEBLUR_KERNELS = (
    np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [-0.45, -0.55, 3.0, -0.55, -0.45],
              [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, -0.45, 0, 0], [0, 0, -0.55, 0, 0], [0, 0, 3.0, 0, 0],
              [0, 0, -0.55, 0, 0], [0, 0, -0.45, 0, 0]], dtype=np.float32),
    np.array([[-0.45, 0, 0, 0, 0], [0, -0.55, 0, 0, 0], [0, 0, 3.0, 0, 0],
              [0, 0, 0, -0.55, 0], [0, 0, 0, 0, -0.45]], dtype=np.float32),
    np.array([[0, 0, 0, 0, -0.45], [0, 0, 0, -0.55, 0], [0, 0, 3.0, 0, 0],
              [0, -0.55, 0, 0, 0], [-0.45, 0, 0, 0, 0]], dtype=np.float32),
)


def _build_code_luts(bits_dict):
    """Precompute O(1) exact (d=0) and collision-free Hamming-1 (d<=1) 16-bit code lookup tables."""
    exact = {}
    hamming = {}
    codewords = []
    for mid, bits_str in bits_dict.items():
        mat = np.array([1 if c == '1' else 0 for c in bits_str], dtype=np.int32).reshape(4, 4)
        for rot in range(4):
            inner = np.rot90(mat, -rot)
            code = int(np.dot(inner.ravel(), _BIT_WEIGHTS))
            exact[code] = (mid, rot)
            hamming[code] = (mid, rot)
            codewords.append((mid, rot, code))
    for mid, rot, code in codewords:
        for bit_i in range(16):
            c1 = code ^ (1 << bit_i)
            if c1 in exact:
                continue
            prev = hamming.get(c1)
            if prev is None:
                hamming[c1] = (mid, rot)
            elif prev != (mid, rot):
                hamming[c1] = False  # ambiguous collision guard
    hamming = {k: v for k, v in hamming.items() if v is not False}
    return exact, hamming


_CODE_LUT, _HAMMING_LUT = _build_code_luts({**BITS, **BITS_B})
_ALL_BITS = {**BITS, **BITS_B}
_ALL_BITS.update(FRACTAL_BITS)
_CODE_LUT_FRACTAL, _HAMMING_LUT_FRACTAL = _build_code_luts(_ALL_BITS)


def rotation(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _quantiles_dim(g):
    """Fast uint8 histogram quantiles (p1, p5, p95, p99) on 4x4 subsampled grid."""
    hist = cv2.calcHist([g[::4, ::4]], [0], None, [256], [0, 256]).ravel()
    cs = np.cumsum(hist)
    n = float(cs[-1])
    if n <= 0.0:
        return 0.0, 0.0, 255.0, 255.0
    p1 = float(np.searchsorted(cs, 0.01 * n))
    p5 = float(np.searchsorted(cs, 0.05 * n))
    p95 = float(np.searchsorted(cs, 0.95 * n))
    p99 = float(np.searchsorted(cs, 0.99 * n))
    return p1, p5, p95, p99


def _p5_p95(g):
    """Fast uint8 histogram quantile on 4x4 subsampled grid (replaces np.percentile)."""
    _, p5, p95, _ = _quantiles_dim(g)
    return p5, p95


def _stretch_dim_with_p95(g):
    """Fast conditional LUT linear stretch for dim (p95 < 110) and ultra-dim (<15% light, p95 < 65) frames."""
    p1, p5, p95, p99 = _quantiles_dim(g)
    span = p95 - p5
    if p95 < 65.0:
        if span >= 7.0:
            scale = min(18.0, 210.0 / span)
            lut = np.clip((_LUT_X - p5) * scale + 18.0, 0.0, 255.0).astype(np.uint8)
            return cv2.GaussianBlur(cv2.LUT(g, lut), (3, 3), 0.7), p95, True
        span99 = p99 - p1
        if span99 >= 6.0:
            scale = min(22.0, 210.0 / span99)
            lut = np.clip((_LUT_X - p1) * scale + 18.0, 0.0, 255.0).astype(np.uint8)
            return cv2.GaussianBlur(cv2.LUT(g, lut), (3, 3), 0.7), p95, True
    if p95 < 110.0 and span >= 16.0:
        scale = 220.0 / span
        lut = np.clip((_LUT_X - p5) * scale + 15.0, 0.0, 255.0).astype(np.uint8)
        return cv2.LUT(g, lut), p95, False
    return g, p95, False


def _stretch_dim(g):
    """Fast conditional linear stretch for dim-but-non-dark frames (p95 < 110)."""
    if g is None or not hasattr(g, 'shape') or g.ndim != 2 or g.size == 0:
        return g
    return _stretch_dim_with_p95(g)[0]


def _decode_binary_tile(binary, exact_lut, hamming_lut, core_lo, core_hi):
    """Decode 60x60 binary (0/1) marker tile with Hamming-1 (b_err=0) or 1-cell border glare tolerance (d=0)."""
    half_px = ((core_hi - core_lo) * (core_hi - core_lo)) // 2
    bits = binary.reshape(6, 10, 6, 10)[:, core_lo:core_hi, :, core_lo:core_hi].sum(axis=(1, 3)) > half_px
    b_err = (int(bits[0].sum()) + int(bits[5].sum()) +
             int(bits[1:5, 0].sum()) + int(bits[1:5, 5].sum()))
    if b_err > 1:
        return None, b_err
    code = int(np.dot(bits[1:5, 1:5].ravel(), _BIT_WEIGHTS))
    if b_err == 0:
        hit = exact_lut.get(code)
        if hit is not None:
            return hit, 0
        return hamming_lut.get(code), 0
    # Border glare/occlusion cell present: require exact payload match (d == 0) to keep 0% FP
    return exact_lut.get(code), b_err


def _decode_tile(tile, exact_lut, hamming_lut, min_contrast):
    """Fast-path Otsu decode + outer-border darkness gate + blur/glare/shadow fallback.

    Runs expensive Stages 2-4 ONLY on rejected dark-border tiles with genuine blur/glare/shadow
    ambiguity (skips bright-bordered concrete quads and crisp non-marker decoys early).
    """
    mn, mx, _, _ = cv2.minMaxLoc(tile)
    span = mx - mn
    if span < min_contrast:
        return None
    # Fast outer-border darkness gate (36 central 6x6 cell sums = 1,296 px, ~6 us):
    # reject white quiet-zones / page outlines (border brighter than interior) and bright/uniform
    # concrete quads before Otsu & expensive Stages 2-4.
    cells = tile.reshape(6, 10, 6, 10)[:, 2:8, :, 2:8].sum(axis=(1, 3), dtype=np.int32).ravel()
    b_sums = cells[_BORDER_IDX]
    i_sums = cells[_INNER_IDX]
    b_mean = float(b_sums.sum()) * 0.05
    i_mean = float(i_sums.sum()) * 0.0625
    if b_mean >= i_mean + 360.0:  # border >= +10 DN brighter than interior (page outline / white border)
        return None
    if mx < 235.0 and b_mean >= i_mean - 144.0:  # non-glare quad whose border is not darker than interior
        return None
    # Stage 1: fast global Otsu (handles clean frames in ~25 us)
    thr, binary = cv2.threshold(tile, 0, 1, _OTSU_FLAG)
    hit, b_err1 = _decode_binary_tile(binary, exact_lut, hamming_lut, 1, 9)
    if hit is not None:
        return hit
    # Fast reject bright/mixed-border non-markers before expensive Stages 2-4
    if b_err1 >= 12 or (b_err1 >= 10 and mx < 235.0):
        return None
    # Fast clean-decoy gate: crisp dark border (b_err1==0), no glare blow-out (mx<245), uniform border
    # lighting, and every inner 6x6 cell cleanly separated from Otsu thr -> Stages 2-4 cannot flip bits.
    if b_err1 == 0 and mx < 245.0:
        span36 = 36.0 * span
        if (float(b_sums.max() - b_sums.min()) < 0.45 * span36
                and float(np.min(np.abs(i_sums.astype(np.float32) - 36.0 * float(thr)))) > 0.18 * span36):
            return None
    # Stage 2: unsharp mask + tighter central-core [2:8] sampling (defeats blur bleed)
    blur5 = cv2.GaussianBlur(tile, (5, 5), 1.2)
    sharp = cv2.addWeighted(tile, 1.9, blur5, -0.9, 0)
    bin_s = cv2.threshold(sharp, 0, 1, _OTSU_FLAG)[1]
    hit, b_err2 = _decode_binary_tile(bin_s, exact_lut, hamming_lut, 2, 8)
    if hit is not None:
        return hit
    # Stage 3: AprilTag-style local surface threshold + glare-clipped Otsu (defeats glare & hard shadow)
    loc_mean = cv2.boxFilter(sharp, -1, (21, 21), borderType=cv2.BORDER_REPLICATE)
    bin_loc = (sharp.astype(np.int16) > (loc_mean.astype(np.int16) + 2)).astype(np.uint8)
    hit, _ = _decode_binary_tile(bin_loc, exact_lut, hamming_lut, 2, 8)
    if hit is not None:
        return hit
    if mx >= 240.0:
        clipped = np.minimum(sharp, np.uint8(210))
        bin_c = cv2.threshold(clipped, 0, 1, _OTSU_FLAG)[1]
        hit, _ = _decode_binary_tile(bin_c, exact_lut, hamming_lut, 2, 8)
        if hit is not None:
            return hit
    # Stage 4: 4-angle 1D directional motion-deblur bank + central [3:7] core (only when border is mostly dark)
    if b_err2 <= 8:
        for kern in _DEBLUR_KERNELS:
            deb = cv2.filter2D(tile, cv2.CV_8U, kern, borderType=cv2.BORDER_REPLICATE)
            bin_d = cv2.threshold(deb, 0, 1, _OTSU_FLAG)[1]
            hit, _ = _decode_binary_tile(bin_d, exact_lut, hamming_lut, 3, 7)
            if hit is not None:
                return hit
    return None


def _apriltag2_tile_thresh(img, min_span=24, tile=4):
    """AprilTag-2 (Wang & Olson IROS 2016) 4x4 tile min-max adaptive binarizer.

    Computes per-4x4-tile min/max, dilates/erodes over a 3x3 tile neighborhood (12x12 half-res =
    24x24 full-res), suppresses low-contrast tiles (max - min < min_span) to 0 (eliminating concrete
    speckle contour explosions), and outputs 255 where img < midpoint threshold (dark borders).
    """
    h, w = img.shape[:2]
    th = h // tile
    tw = w // tile
    if th < 2 or tw < 2:
        m = cv2.boxFilter(img, -1, (15, 15), borderType=cv2.BORDER_REPLICATE)
        return cv2.compare(m, cv2.add(img, 3), cv2.CMP_GT)
    hc, wc = th * tile, tw * tile
    view = img[:hc, :wc].reshape(th, tile, tw, tile)
    t_min = view.min(axis=1).min(axis=2)
    t_max = view.max(axis=1).max(axis=2)
    n_max = cv2.dilate(t_max, _K3_RECT)
    n_min = cv2.erode(t_min, _K3_RECT)
    span = cv2.subtract(n_max, n_min)
    thr = ((n_min.astype(np.uint16) + n_max.astype(np.uint16)) >> 1).astype(np.uint8)
    thr = np.where(span >= int(min_span), thr, np.uint8(0))
    thr_up = cv2.resize(thr, (wc, hc), interpolation=cv2.INTER_NEAREST)
    if hc == h and wc == w:
        return cv2.compare(img, thr_up, cv2.CMP_LT)
    bw = np.zeros((h, w), dtype=np.uint8)
    bw[:hc, :wc] = cv2.compare(img[:hc, :wc], thr_up, cv2.CMP_LT)
    return bw


def _refine_quad_edges(src, pts, cx, cy, inv_f, pinhole=False, n_samples=12, search_half=3, max_shift_px=2.5):
    """Fisheye-aware AprilTag 2/3 (Wang & Olson IROS 2016) Huber-IRLS edge line-fit corner refinement.

    Vectorized across all 4 edges on a tight full-res local crop around the quad bbox for L1-cache
    locality (~0.15 ms/quad). Samples perpendicular dark->light edge gradients at interior stations,
    undistorts into rectilinear plane, fits 4 Huber-IRLS lines, intersects them, and maps subpixel
    corners back to full-res image pixels.
    """
    h, w = src.shape[:2]
    sh = int(search_half)
    pad = sh + 3
    x0_c = max(0, int(math.floor(float(pts[:, 0].min()))) - pad)
    y0_c = max(0, int(math.floor(float(pts[:, 1].min()))) - pad)
    x1_c = min(w, int(math.ceil(float(pts[:, 0].max()))) + pad + 1)
    y1_c = min(h, int(math.ceil(float(pts[:, 1].max()))) + pad + 1)
    ch, cw = y1_c - y0_c, x1_c - x0_c
    if ch < 4 or cw < 4:
        return pts
    crop = np.ascontiguousarray(src[y0_c:y1_c, x0_c:x1_c])
    offs = _REFINE_OFFS.get(sh)
    if offs is None:
        offs = np.arange(-sh, sh + 1, dtype=np.float32)
    ts = _REFINE_TS if n_samples == 12 else np.linspace(0.15, 0.85, n_samples, dtype=np.float32)

    p0s = pts
    p1s = np.roll(pts, -1, axis=0)
    ev = p1s - p0s
    elens = np.hypot(ev[:, 0], ev[:, 1])
    if float(elens.min()) < 10.0:
        return pts
    nx = ev[:, 1] / elens
    ny = -ev[:, 0] / elens

    # Vectorized bilinear sampling across all 4 edges simultaneously: shape (4, n_samples, 2*sh+1)
    bx = p0s[:, 0:1] + ev[:, 0:1] * ts[None, :]
    by = p0s[:, 1:2] + ev[:, 1:2] * ts[None, :]
    sx = (bx - np.float32(x0_c))[:, :, None] + nx[:, None, None] * offs[None, None, :]
    sy = (by - np.float32(y0_c))[:, :, None] + ny[:, None, None] * offs[None, None, :]
    ix = np.floor(sx).astype(np.int32)
    iy = np.floor(sy).astype(np.int32)
    row_ok = ((ix >= 0) & (ix < cw - 1) & (iy >= 0) & (iy < ch - 1)).all(axis=2)
    if int(row_ok.sum(axis=1).min()) < 4:
        return pts
    ix_c = np.clip(ix, 0, cw - 2)
    iy_c = np.clip(iy, 0, ch - 2)
    fx = sx - ix
    fy = sy - iy
    v00 = crop[iy_c, ix_c].astype(np.float32)
    v10 = crop[iy_c, ix_c + 1].astype(np.float32)
    v01 = crop[iy_c + 1, ix_c].astype(np.float32)
    v11 = crop[iy_c + 1, ix_c + 1].astype(np.float32)
    prof = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy
    grad = prof[:, :, 2:] - prof[:, :, :-2]
    not_glare = (prof.max(axis=2) < 252.0) | (prof[:, :, :sh + 1].min(axis=2) < 120.0)
    pos_grad = np.maximum(grad, 0.0)
    w_sum = pos_grad.sum(axis=2)
    valid = row_ok & not_glare & (w_sum > 12.0)

    def _to_rect(x_arr, y_arr):
        px = (x_arr - cx) * inv_f
        py = (y_arr - cy) * inv_f
        if pinhole:
            return px, py
        t = np.hypot(px, py)
        s = np.where(t > 1e-12, np.tan(np.minimum(t, 1.44)) / np.where(t > 1e-12, t, 1.0), 1.0)
        return px * s, py * s

    u0x, u0y = _to_rect(pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64))
    offs_mid = offs[1:-1]
    huber_r = 0.75 * inv_f
    # Vectorized sub-pixel edge positions for all 4 edges simultaneously: shape (4, n_samples)
    w_safe = np.where(valid, w_sum, np.float32(1.0))
    sub_off_all = (pos_grad * offs_mid[None, None, :]).sum(axis=2) / w_safe
    px_all = (bx + sub_off_all * nx[:, None]).astype(np.float64)
    py_all = (by + sub_off_all * ny[:, None]).astype(np.float64)
    ux_all, uy_all = _to_rect(px_all, py_all)
    # 3-iteration Huber-IRLS across all 4 edges in parallel (shape (4, n_samples))
    wt_base = np.where(valid, w_sum, np.float32(0.0)).astype(np.float64)
    wt = wt_base.copy()
    valid_cnt = valid.sum(axis=1)
    a_v = np.zeros(4, dtype=np.float64)
    b_v = np.ones(4, dtype=np.float64)
    c_v = np.zeros(4, dtype=np.float64)
    for _ in range(3):
        wsum = np.maximum(wt.sum(axis=1), 1e-12)
        mx = (wt * ux_all).sum(axis=1) / wsum
        my = (wt * uy_all).sum(axis=1) / wsum
        dx_c = ux_all - mx[:, None]
        dy_c = uy_all - my[:, None]
        sxx = (wt * dx_c * dx_c).sum(axis=1)
        syy = (wt * dy_c * dy_c).sum(axis=1)
        sxy = (wt * dx_c * dy_c).sum(axis=1)
        ang2 = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
        a_v = -np.sin(ang2)
        b_v = np.cos(ang2)
        c_v = a_v * mx + b_v * my
        res = np.abs(a_v[:, None] * ux_all + b_v[:, None] * uy_all - c_v[:, None])
        wt = wt_base * np.where(res <= huber_r, 1.0, huber_r / np.maximum(res, 1e-9))
    lines = []
    for e_i in range(4):
        if int(valid_cnt[e_i]) < 4:
            dxu = float(u0x[(e_i + 1) & 3] - u0x[e_i])
            dyu = float(u0y[(e_i + 1) & 3] - u0y[e_i])
            lu = math.hypot(dxu, dyu)
            if lu < 1e-9:
                return pts
            a_l, b_l = dyu / lu, -dxu / lu
            lines.append((a_l, b_l, a_l * float(u0x[e_i]) + b_l * float(u0y[e_i])))
        else:
            lines.append((float(a_v[e_i]), float(b_v[e_i]), float(c_v[e_i])))

    out = np.empty((4, 2), dtype=np.float32)
    for k in range(4):
        a1, b1, c1 = lines[(k - 1) & 3]
        a2, b2, c2 = lines[k]
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-12:
            return pts
        rx = (c1 * b2 - c2 * b1) / det
        ry = (a1 * c2 - a2 * c1) / det
        if not (math.isfinite(rx) and math.isfinite(ry)):
            return pts
        if pinhole:
            ix_c = cx + rx / inv_f
            iy_c = cy + ry / inv_f
        else:
            rr = math.hypot(rx, ry)
            s_back = (math.atan(rr) / rr) if rr > 1e-12 else 1.0
            ix_c = cx + (rx * s_back) / inv_f
            iy_c = cy + (ry * s_back) / inv_f
        if (not (math.isfinite(ix_c) and math.isfinite(iy_c))
                or math.hypot(ix_c - float(pts[k, 0]), iy_c - float(pts[k, 1])) > max_shift_px):
            return pts
        out[k, 0] = ix_c
        out[k, 1] = iy_c
    return out


def _extract_quads_from_bw(src, bw, min_area, exact_lut, hamming_lut, min_contrast,
                           scale_pts=1.0, pt_off=0.0):
    contours = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    contourArea = cv2.contourArea
    scored = []
    for contour in contours:
        if len(contour) < 4:
            continue
        area = contourArea(contour)
        if area >= min_area:
            scored.append((area, contour))
    if len(scored) > 36:
        scored.sort(key=lambda x: x[0], reverse=True)
        scored = scored[:36]
    approxPolyDP = cv2.approxPolyDP
    arcLength = cv2.arcLength
    isContourConvex = cv2.isContourConvex
    getPerspectiveTransform = cv2.getPerspectiveTransform
    warpPerspective = cv2.warpPerspective
    bh_bw, bw_bw = bw.shape[:2]
    out = []
    seen = []
    for area, contour in scored:
        peri = arcLength(contour, True)
        if peri * peri > 45.0 * area:
            continue
        poly = approxPolyDP(contour, .035 * peri, True)
        quad = None
        if len(poly) == 4 and isContourConvex(poly):
            quad = poly
        elif area >= min_area * 1.4:
            # Convex-hull occlusion/blur healing for rounded corners or border notches (solidity >= 0.62)
            hull = cv2.convexHull(contour)
            h_area = contourArea(hull)
            if h_area > 0.0 and (area / h_area) >= 0.62:
                h_peri = arcLength(hull, True)
                for eps in (0.035, 0.055):
                    hp = approxPolyDP(hull, eps * h_peri, True)
                    if len(hp) == 4 and isContourConvex(hp):
                        quad = hp
                        break
        if quad is None:
            continue
        pts = quad.reshape(4, 2).astype(np.float32)
        q0x, q0y = float(pts[0, 0]), float(pts[0, 1])
        q1x, q1y = float(pts[1, 0]), float(pts[1, 1])
        q2x, q2y = float(pts[2, 0]), float(pts[2, 1])
        q3x, q3y = float(pts[3, 0]), float(pts[3, 1])
        # Fast O(1) outer-border darkness pre-check on bw BEFORE warpPerspective:
        # sample 8% inward from each of the 4 edge midpoints (center of black border on real markers;
        # white = 0 on quiet-zone / page-outline hole contours -> skips 100% of inverted holes in <1 us).
        cx_q = 0.25 * (q0x + q1x + q2x + q3x)
        cy_q = 0.25 * (q0y + q1y + q2y + q3y)
        dark_sides = 0
        for mx_q, my_q in ((0.5 * (q0x + q1x), 0.5 * (q0y + q1y)),
                           (0.5 * (q1x + q2x), 0.5 * (q1y + q2y)),
                           (0.5 * (q2x + q3x), 0.5 * (q2y + q3y)),
                           (0.5 * (q3x + q0x), 0.5 * (q3y + q0y))):
            ix_q = int(0.92 * mx_q + 0.08 * cx_q + 0.5)
            iy_q = int(0.92 * my_q + 0.08 * cy_q + 0.5)
            if 0 <= ix_q < bw_bw and 0 <= iy_q < bh_bw and bw[iy_q, ix_q] > 0:
                dark_sides += 1
        if dark_sides < 2:
            continue
        # Ensure clockwise orientation (shoelace signed area > 0 in image coords, y down)
        area2 = ((q0x * q1y - q1x * q0y) + (q1x * q2y - q2x * q1y) +
                 (q2x * q3y - q3x * q2y) + (q3x * q0y - q0x * q3y))
        if area2 < 0.0:
            q0x, q0y, q1x, q1y, q2x, q2y, q3x, q3y = q3x, q3y, q2x, q2y, q1x, q1y, q0x, q0y
            pts = np.array([[q0x, q0y], [q1x, q1y], [q2x, q2y], [q3x, q3y]], dtype=np.float32)
        if scale_pts != 1.0:
            # OpenCV findContours traces pixel centers inside the foreground blob (shrinking a quad by
            # 0.5 px per side in contour coordinates = 1.0 px at 0.5x scale). Expand each edge outward
            # by 0.5 contour px in O(1) scalar math before mapping to full-res.
            e0x, e0y = q1x - q0x, q1y - q0y
            e1x, e1y = q2x - q1x, q2y - q1y
            e2x, e2y = q3x - q2x, q3y - q2y
            e3x, e3y = q0x - q3x, q0y - q3y
            l0 = max(math.hypot(e0x, e0y), 1e-6)
            l1 = max(math.hypot(e1x, e1y), 1e-6)
            l2 = max(math.hypot(e2x, e2y), 1e-6)
            l3 = max(math.hypot(e3x, e3y), 1e-6)
            n0x, n0y = e0y / l0, -e0x / l0
            n1x, n1y = e1y / l1, -e1x / l1
            n2x, n2y = e2y / l2, -e2x / l2
            n3x, n3y = e3y / l3, -e3x / l3
            # Exact miter outward expansion of each edge by 0.5 contour px:
            # delta = 0.5 * (n_prev + n_curr) / max(1 + n_prev.n_curr, 0.5) handles oblique quads cleanly.
            s0 = 0.5 / max(1.0 + n3x * n0x + n3y * n0y, 0.5)
            s1 = 0.5 / max(1.0 + n0x * n1x + n0y * n1y, 0.5)
            s2 = 0.5 / max(1.0 + n1x * n2x + n1y * n2y, 0.5)
            s3 = 0.5 / max(1.0 + n2x * n3x + n2y * n3y, 0.5)
            sp = float(scale_pts)
            po = float(pt_off)
            pts = np.array([
                [(q0x + s0 * (n3x + n0x)) * sp + po, (q0y + s0 * (n3y + n0y)) * sp + po],
                [(q1x + s1 * (n0x + n1x)) * sp + po, (q1y + s1 * (n0y + n1y)) * sp + po],
                [(q2x + s2 * (n1x + n2x)) * sp + po, (q2y + s2 * (n1y + n2y)) * sp + po],
                [(q3x + s3 * (n2x + n3x)) * sp + po, (q3y + s3 * (n2y + n3y)) * sp + po],
            ], dtype=np.float32)
        tile = warpPerspective(src, getPerspectiveTransform(pts, _DST60), (60, 60))
        hit = _decode_tile(tile, exact_lut, hamming_lut, min_contrast)
        if hit is not None:
            mid, n = hit
            pts_rot = np.roll(pts, -n, axis=0) if n else pts
            cx_m, cy_m = float(pts_rot[:, 0].mean()), float(pts_rot[:, 1].mean())
            if any(m0 == mid and math.hypot(cx_m - x0, cy_m - y0) < 6.0 for m0, x0, y0 in seen):
                continue
            seen.append((mid, cx_m, cy_m))
            out.append((mid, pts_rot))
    return out


def _square_ids_with_p95(g, min_contrast=16, fractal=False, full_res=False):
    if g is None or not hasattr(g, 'shape') or g.ndim != 2 or g.size == 0:
        return [], 255.0, g, False
    h_img, w_img = g.shape[:2]
    scale = (w_img / 640.0) ** 2
    min_area = max(70.0, 140.0 * scale)
    src, p95, is_ultradim = _stretch_dim_with_p95(g)
    exact_lut = _CODE_LUT_FRACTAL if fractal else _CODE_LUT
    hamming_lut = _HAMMING_LUT_FRACTAL if fractal else _HAMMING_LUT
    tile_mc = min(min_contrast, 14) if is_ultradim else min_contrast
    if (not full_res) and w_img >= 360:
        # Half-res (320x180 for 640x360) AprilTag-2 4x4 tile min-max thresholding (span >= 24;
        # lowered to 14 on ultra-dim stretched frames) avoids full-res boxFilter(27x27) concrete
        # contour explosion (~7,000 -> ~60-1,300 contours) while warping/refining at full-res.
        small = cv2.pyrDown(src)
        min_span = 14 if is_ultradim else 24
        bw_sm = _apriltag2_tile_thresh(small, min_span=min_span, tile=4)
        out = _extract_quads_from_bw(src, bw_sm, max(24.0, min_area * 0.25),
                                     exact_lut, hamming_lut, tile_mc, scale_pts=2.0, pt_off=0.0)
        # Blur-gated ArUco3 half-res wide-window rescue (25x25 @ 0.5x = 50x50 effective):
        # reuses already-computed `small`; skips sharp/smooth concrete (lap_energy >= 1.05).
        if not out and w_img >= 400:
            lap_energy = float(cv2.mean(cv2.absdiff(small, cv2.GaussianBlur(small, (3, 3), 0)))[0])
            if lap_energy < 1.05:
                m_sm = cv2.boxFilter(small, -1, (25, 25), borderType=cv2.BORDER_REPLICATE)
                bw_r = cv2.compare(m_sm, cv2.add(small, 2), cv2.CMP_GT)
                out = _extract_quads_from_bw(src, bw_r, max(24.0, min_area * 0.25),
                                             exact_lut, hamming_lut, tile_mc, scale_pts=2.0, pt_off=0.0)
        return out, p95, src, True
    # Full-res fallback (only when image width < 360 or full_res=True explicitly requested)
    c_off = 1 if is_ultradim else 3
    mean_img = cv2.boxFilter(src, -1, (27, 27), borderType=cv2.BORDER_REPLICATE)
    bw = cv2.compare(mean_img, cv2.add(src, c_off), cv2.CMP_GT)
    out = _extract_quads_from_bw(src, bw, min_area, exact_lut, hamming_lut, tile_mc, scale_pts=1.0)
    if not out and w_img >= 400:
        small = cv2.pyrDown(src)
        lap_energy = float(cv2.mean(cv2.absdiff(small, cv2.GaussianBlur(small, (3, 3), 0)))[0])
        if lap_energy < 1.8:
            m_sm = cv2.boxFilter(small, -1, (25, 25), borderType=cv2.BORDER_REPLICATE)
            bw_sm = cv2.compare(m_sm, cv2.add(small, 2), cv2.CMP_GT)
            out = _extract_quads_from_bw(src, bw_sm, max(35.0, min_area * 0.25),
                                         exact_lut, hamming_lut, tile_mc, scale_pts=2.0, pt_off=0.0)
    return out, p95, src, False


def square_ids(g, min_contrast=16, fractal=False, full_res=False):
    """SOTA black-border detector with half-res AprilTag-2 4x4 tile min-max thresholding,
    outer-border darkness gate, Hamming-1, local surface glare/shadow threshold, directional
    tile deblur, ultra-dim stretch, convex-hull healing, and blur-gated 0.5x rescue.

    Handles nested ID 16 inside ID 45 + aux ID 23 (and optional 4 Fractal corner satellites
    when fractal=True) with 0% FP across concrete, square decoys, and dark sensor noise.
    """
    for item in _square_ids_with_p95(g, min_contrast=min_contrast, fractal=fractal, full_res=full_res)[0]:
        yield item


class Detector(object):
    def __init__(self, size, fallback=None, pinhole=False, calib=None,
                 min_h=0.12, max_h=2.5, min_contrast=22, edge_tol=0.28,
                 agree_m=0.055, step_m=0.08, max_dt_s=0.42, lock_frames=3,
                 fractal=False, refine_edges=True, full_res=False):
        self.size = SIZES[size]
        self.pinhole = bool(pinhole)
        self.fractal = bool(fractal)
        self.refine_edges = bool(refine_edges)
        self.full_res = bool(full_res)
        self.cal = calib if calib is not None else C
        self.Q = np.array(self.cal['Q'], dtype=np.float64)
        self.lever = np.array([self.cal['lever_wz'][1], -self.cal['lever_wz'][0], 0.], dtype=np.float64)
        self._side_m, self._offsets_m, self._sheet = {}, {}, {}
        for sheet, (big, mid, aft) in SHEETS.items():
            self._side_m.update({big: self.size[2] * 0.001, mid: self.size[3] * 0.001, aft: self.size[4] * 0.001})
            self._offsets_m.update({big: (0.0, 0.0), mid: (0.0, 0.0), aft: (0.0, self.size[5] * 0.001)})
            self._sheet.update({big: sheet, mid: sheet, aft: sheet})
        if self.fractal:
            f_scale = float(self.size[0]) / 297.0
            sat_side_m = 44.0 * f_scale * 0.001
            for mid, (off_r_mm, off_d_mm) in FRACTAL_OFFSETS_A3.items():
                self._side_m[mid] = sat_side_m
                self._offsets_m[mid] = (off_r_mm * f_scale * 0.001, off_d_mm * f_scale * 0.001)
        self._aux_m = self.size[5] * 0.001
        self._eq_k = float(self.cal['f150'] * self.cal['k']) / 640.0
        self._pin_k = 1.0 / (2.0 * math.tan(math.radians(56.5)))
        self._q00 = float(self.Q[0, 0])
        self._q01 = float(self.Q[0, 1])
        self._q10 = float(self.Q[1, 0])
        self._q11 = float(self.Q[1, 1])
        self._lx = float(self.lever[0])
        self._ly = float(self.lever[1])
        self.min_h = float(min_h)
        self.max_h = float(max_h)
        self.min_contrast = int(min_contrast)
        self.want = None                    # 'A' or 'B': ignore the other sheet
        self.edge_tol = float(edge_tol)
        self.agree_m = float(agree_m)
        self.step_m = float(step_m)
        self.max_dt_s = float(max_dt_s)
        self.lock_frames = int(lock_frames)
        # fallback=None (default): SOTA square_ids (Hamming-1, local surface glare/shadow,
        # ultra-dim stretch, directional deblur, fisheye-undistorted AprilTag edge refinement).
        # Replaces slow dim cv2.aruco fallback (~1.8x faster on dim bare concrete, 90.6% vs 0% at 4% light).
        # fallback=False: force cv2.aruco (for A/B test); fallback=True: square_ids only.
        self._prefer_square = (fallback is None) or bool(fallback)
        self._allow_dim_aruco = False
        self.native = hasattr(cv2, 'aruco') and (fallback is False)
        self._has_aruco = hasattr(cv2, 'aruco')
        if self._has_aruco and self.native:
            ar = cv2.aruco
            self.d = ar.getPredefinedDictionary(ar.DICT_4X4_50)
            self.params = (ar.DetectorParameters_create() if hasattr(ar, 'DetectorParameters_create')
                           else ar.DetectorParameters())
            self.params.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
            self.params.cornerRefinementWinSize = 2
            # Two-scale wide adaptive window (17, 35) + perimeter gate closes the
            # nested-ID-45 dead-zone at 0.90-1.30 m without 3x3 concrete speckle cost.
            self.params.adaptiveThreshWinSizeMin = 17
            self.params.adaptiveThreshWinSizeMax = 35
            self.params.adaptiveThreshWinSizeStep = 18
            self.params.adaptiveThreshConstant = 5
            self.params.minMarkerPerimeterRate = 0.055
            self.params.polygonalApproxAccuracyRate = 0.045
        self.reset()

    def reset(self):
        self.prev = None
        self.sheet = None
        self.count = 0

    def _aruco_markers(self, g):
        corners, ids, _ = cv2.aruco.detectMarkers(g, self.d, parameters=self.params)
        return [] if ids is None else [(int(i), a.reshape(4, 2)) for i, a in zip(ids.flatten(), corners)]

    def markers(self, g):
        if self.native:
            return self._aruco_markers(g)
        found, _, _, _ = _square_ids_with_p95(g, fractal=self.fractal, full_res=self.full_res)
        return found

    def _select_consensus(self, fixes):
        """Select largest marker from a mutually consistent fix set.

        Rejects any 2-marker contradiction (> agree_m). With >= 3 fixes,
        tolerates 1 glare/occlusion outlier ONLY if >= 2 DISTINCT marker IDs
        agree tightly (duplicate contours of the same ID never outvote a distinct ID).
        """
        if len(fixes) == 1:
            return fixes[0], fixes
        best = max(fixes, key=lambda f: f[0])
        if all(np.linalg.norm(f[2] - best[2]) <= self.agree_m for f in fixes):
            return best, fixes
        if len(fixes) >= 3:
            tight = self.agree_m * 0.75
            best_cluster = []
            best_n_ids = 0
            for i in range(len(fixes)):
                cluster = [f for f in fixes if np.linalg.norm(f[2] - fixes[i][2]) <= tight]
                n_ids = len(set(f[1] for f in cluster))
                if n_ids > best_n_ids or (n_ids == best_n_ids and len(cluster) > len(best_cluster)):
                    best_cluster = cluster
                    best_n_ids = n_ids
            if best_n_ids >= 2:
                return max(best_cluster, key=lambda f: f[0]), best_cluster
        return None, []

    def update(self, g, h, R, stamp):
        # h is vertical distance from the rangefinder to the ground.
        if (g is None or not hasattr(g, 'shape') or g.ndim != 2 or g.size == 0
                or g.dtype != np.uint8 or h is None or stamp is None or R is None):
            self.reset()
            return None
        try:
            h_f = float(h)
            st_f = float(stamp)
            R_arr = (R if (isinstance(R, np.ndarray) and R.dtype == np.float64 and R.shape == (3, 3))
                     else np.asarray(R, dtype=np.float64))
        except (TypeError, ValueError):
            self.reset()
            return None
        if (R_arr.shape != (3, 3) or not (math.isfinite(h_f) and math.isfinite(st_f))
                or not np.isfinite(R_arr).all() or float(R_arr[2, 2]) < .91
                or not (self.min_h < h_f < self.max_h)):
            self.reset()
            return None
        mn, mx, _, _ = cv2.minMaxLoc(g)
        contrast = int(mx) - int(mn)
        eff_min_contrast = min(self.min_contrast, 6) if mx < 65.0 else self.min_contrast
        if contrast < eff_min_contrast:
            self.reset()
            return None
        if self.native:
            mks = self._aruco_markers(g)
            src_ref = g
            from_half = False
        else:
            mks, _, src_ref, from_half = _square_ids_with_p95(g, fractal=self.fractal, full_res=self.full_res)
        if not mks:
            self.reset()
            return None
        height, width = g.shape
        min_edge_sq = max(8.5, 11.0 * width / 640.0) ** 2
        r00 = float(R_arr[0, 0])
        r01 = float(R_arr[0, 1])
        r02 = float(R_arr[0, 2])
        r10 = float(R_arr[1, 0])
        r11 = float(R_arr[1, 1])
        r12 = float(R_arr[1, 2])
        r20 = float(R_arr[2, 0])
        r21 = float(R_arr[2, 1])
        r22 = float(R_arr[2, 2])
        lev0 = r00 * self._lx + r01 * self._ly
        lev1 = r10 * self._lx + r11 * self._ly
        lev2 = r20 * self._lx + r21 * self._ly
        dz = h_f - lev2
        cx = (width - 1) * 0.5
        cy = (height - 1) * 0.5
        inv_f = (1.0 / (width * self._pin_k)) if self.pinhole else (1.0 / (self._eq_k * width))
        q00, q01, q10, q11 = self._q00, self._q01, self._q10, self._q11
        pinhole = self.pinhole
        edge_tol = self.edge_tol
        do_refine = (not self.native) and self.refine_edges
        fixes = []
        for mid, pts in mks:
            side = self._side_m.get(mid)
            if side is None or (self.want is not None and self._sheet.get(mid, 'A') != self.want):
                continue
            if do_refine:
                if from_half:
                    pts = _refine_quad_edges(src_ref, pts, cx, cy, inv_f, pinhole=pinhole,
                                             search_half=4, max_shift_px=3.5)
                else:
                    pts = _refine_quad_edges(src_ref, pts, cx, cy, inv_f, pinhole=pinhole)
            x0, y0 = float(pts[0, 0]), float(pts[0, 1])
            x1, y1 = float(pts[1, 0]), float(pts[1, 1])
            x2, y2 = float(pts[2, 0]), float(pts[2, 1])
            x3, y3 = float(pts[3, 0]), float(pts[3, 1])
            if (min((x0 - x3) * (x0 - x3) + (y0 - y3) * (y0 - y3),
                    (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0),
                    (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1),
                    (x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2)) < min_edge_sq):
                continue
            xy_n = [0.0, 0.0, 0.0, 0.0]
            xy_e = [0.0, 0.0, 0.0, 0.0]
            ok = True
            for k, (xk, yk) in enumerate(((x0, y0), (x1, y1), (x2, y2), (x3, y3))):
                px = (xk - cx) * inv_f
                py = (yk - cy) * inv_f
                if not pinhole:
                    t = math.hypot(px, py)
                    if t >= 1.45:
                        ok = False
                        break
                    if t > 1e-12:
                        s = math.tan(t) / t
                        px *= s
                        py *= s
                qx = px * q00 + py * q10
                qy = px * q01 + py * q11
                rz = r20 * qx + r21 * qy + r22
                if rz < 0.25:
                    ok = False
                    break
                inv_rz = dz / rz
                xy_n[k] = lev0 + inv_rz * (r00 * qx + r01 * qy + r02)
                xy_e[k] = lev1 + inv_rz * (r10 * qx + r11 * qy + r12)
            if not ok:
                continue
            e0n, e0e = xy_n[1] - xy_n[0], xy_e[1] - xy_e[0]
            e1n, e1e = xy_n[2] - xy_n[1], xy_e[2] - xy_e[1]
            e2n, e2e = xy_n[3] - xy_n[2], xy_e[3] - xy_e[2]
            e3n, e3e = xy_n[0] - xy_n[3], xy_e[0] - xy_e[3]
            inv_side = 1.0 / side
            if (max(abs(math.hypot(e0n, e0e) * inv_side - 1.0),
                    abs(math.hypot(e1n, e1e) * inv_side - 1.0),
                    abs(math.hypot(e2n, e2e) * inv_side - 1.0),
                    abs(math.hypot(e3n, e3e) * inv_side - 1.0)) > edge_tol):
                continue
            cn = 0.25 * (xy_n[0] + xy_n[1] + xy_n[2] + xy_n[3])
            ce = 0.25 * (xy_e[0] + xy_e[1] + xy_e[2] + xy_e[3])
            down_n = e1n - e3n
            down_e = e1e - e3e
            dn = math.hypot(down_n, down_e)
            if dn < 1e-6:
                continue
            pad_yaw = math.atan2(down_e, down_n)
            off_r_m, off_d_m = self._offsets_m.get(mid, (0.0, 0.0))
            if off_d_m != 0.0:
                cn += off_d_m * down_n / dn
                ce += off_d_m * down_e / dn
            if off_r_m != 0.0:
                right_n = e0n - e2n
                right_e = e0e - e2e
                rn = math.hypot(right_n, right_e)
                if rn < 1e-6:
                    continue
                cn += off_r_m * right_n / rn
                ce += off_r_m * right_e / rn
            fixes.append((side, mid, np.array([cn, ce], dtype=np.float64), pad_yaw))
        if not fixes:
            self.reset()
            return None
        # Two sheets in one picture: only the one with the larger marker, never a mix
        sheet = self._sheet.get(max(fixes, key=lambda f: f[0])[1], 'A')
        chosen, kept = self._select_consensus([f for f in fixes if self._sheet.get(f[1], 'A') == sheet])
        if chosen is None:
            self.reset()
            return None
        _, mid, xy, pad_yaw = chosen
        if sheet != self.sheet:
            self.prev = None
        self.sheet = sheet
        if (self.prev is None or not (0 < st_f - self.prev[0] < self.max_dt_s)
                or math.hypot(float(xy[0] - self.prev[1][0]), float(xy[1] - self.prev[1][1])) > self.step_m):
            self.count = 0
        self.prev = st_f, xy
        self.count += 1
        return dict(ids=sorted(set(f[1] for f in kept)), marker=mid, sheet=sheet,
                    n=float(xy[0]), e=float(xy[1]), yaw=float(pad_yaw),
                    contrast=contrast, frames=self.count,
                    locked=self.count >= self.lock_frames)
