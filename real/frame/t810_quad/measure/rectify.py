"""Rectify a photo of a plate lying on the printed 5 mm calibration grid.

Model: image px -> undistort (radial k1,k2 about image centre) -> homography -> grid mm.
Grid mm: x = 0..190 (38 cells), y = 0..270 (54 cells), origin at the grid's "0,0" corner,
x along the short side, y along the long side (as printed).
Fits on every grid intersection found on paper, reports residuals, writes a top-down image.
"""
import sys, json
import numpy as np, cv2
from scipy.optimize import least_squares

PX_MM = 10.0          # rectified image resolution
EXT = (-40, 230, -40, 310)  # rectified extent in grid mm: x0,x1,y0,y1 (plate may hang off the grid)


def undist(pts, k, c, f):
    p = (pts - c) / f
    r2 = (p ** 2).sum(1, keepdims=True)
    return p * (1 + k[0] * r2 + k[1] * r2 ** 2)


POLY = None  # (2, nterms) correction in mm, for paper that is not flat


def mono(m):
    x, y = (m[:, 0] - 95) / 100, (m[:, 1] - 135) / 100
    return np.stack([np.ones_like(x), x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3], 1)


def apply(params, pts, c, f, poly=True):
    H = np.append(params[:8], 1).reshape(3, 3)
    u = undist(pts, params[8:10], c, f)
    q = np.c_[u, np.ones(len(u))] @ H.T
    m = q[:, :2] / q[:, 2:]
    if poly and POLY is not None:
        m = m + mono(m) @ POLY.T
    return m


def fit(img_pts, mm_pts, c, f, p0=None, distort=True):
    u = undist(img_pts, (0, 0), c, f)
    if p0 is None:
        H, _ = cv2.findHomography(u, mm_pts, 0)
        H /= H[2, 2]
        p0 = np.r_[H.ravel()[:8], 0, 0]
    scale = np.r_[np.abs(p0[:8]) + 1e-6, 1, 1]

    def res(x):
        p = x * scale
        if not distort:
            p[8:] = 0
        return (apply(p, img_pts, c, f, poly=False) - mm_pts).ravel()
    r = least_squares(res, p0 / scale, loss='soft_l1', f_scale=0.3)
    p = r.x * scale
    if not distort:
        p[8:] = 0
    return p


def inverse_map(params, c, f, shape):
    """Build remap grids: for each rectified pixel, its source image pixel."""
    x0, x1, y0, y1 = EXT
    W, Hh = int((x1 - x0) * PX_MM), int((y1 - y0) * PX_MM)
    # forward map on a coarse image lattice, then invert by interpolation on mm lattice
    ys, xs = np.mgrid[0:shape[0]:8, 0:shape[1]:8]
    src = np.c_[xs.ravel(), ys.ravel()].astype(float)
    dst = apply(params, src, c, f)
    from scipy.interpolate import griddata
    gx, gy = np.meshgrid(x0 + (np.arange(W) + 0.5) / PX_MM, y1 - (np.arange(Hh) + 0.5) / PX_MM)
    # rectified image row 0 = top = largest y (so y is "up" like the printed labels)
    mx = griddata(dst, src[:, 0], (gx, gy), method='linear').astype(np.float32)
    my = griddata(dst, src[:, 1], (gx, gy), method='linear').astype(np.float32)
    return mx, my


def detect(gray_rect, approx_err_mm):
    """Find grid intersections in a rectified image (row 0 = y1)."""
    x0, x1, y0, y1 = EXT
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    bh = cv2.morphologyEx(gray_rect, cv2.MORPH_BLACKHAT, k).astype(float)
    found_rect, found_mm = [], []
    R = int(approx_err_mm * PX_MM)
    for i in range(39):
        for j in range(55):
            gx, gy = 5 * i, 5 * j
            cx = (gx - x0) * PX_MM
            cy = (y1 - gy) * PX_MM
            a, b = int(cy - R - 6), int(cx - R - 6)
            patch = gray_rect[a:int(cy + R + 7), b:int(cx + R + 7)]
            if patch.size == 0 or patch.shape[0] < 2 * R or patch.shape[1] < 2 * R:
                continue
            if np.percentile(patch, 10) < 90:   # plate, shadow or text in the way
                continue
            pb = bh[a:int(cy + R + 7), b:int(cx + R + 7)]
            colp = pb.sum(0); rowp = pb.sum(1)
            # vertical line -> column peak; horizontal line -> row peak
            ci = int(np.argmax(colp)); ri = int(np.argmax(rowp))
            if colp[ci] < 3 * np.median(colp) or rowp[ri] < 3 * np.median(rowp):
                continue

            def sub(p, i):
                if 0 < i < len(p) - 1:
                    d = p[i - 1] - 2 * p[i] + p[i + 1]
                    return i + (0.5 * (p[i - 1] - p[i + 1]) / d if d != 0 else 0)
                return i
            found_rect.append((b + sub(colp, ci), a + sub(rowp, ri)))
            found_mm.append((gx, gy))
    return np.array(found_rect), np.array(found_mm, float)


def rect_to_mm(pts):
    x0, x1, y0, y1 = EXT
    return np.c_[x0 + (pts[:, 0] + 0.5) / PX_MM, y1 - (pts[:, 1] + 0.5) / PX_MM]


def fit_poly(params, src, fm, c, f):
    global POLY
    m = apply(params, src, c, f, poly=False)
    A = mono(m); r = fm - m
    POLY = np.stack([np.linalg.lstsq(A, r[:, k], rcond=None)[0] for k in range(2)])


def main(img_path, corners_json, out_prefix, use_poly='0'):
    global POLY
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    c = np.array([w / 2, h / 2]); f = float(max(w, h))
    cj = json.loads(corners_json)  # {"0,0":[x,y], "38,0":..., "0,54":..., "38,54":...}
    ip = np.array([v for v in cj.values()], float)
    mp = np.array([[5 * float(a) for a in k.split(',')] for k in cj], float)
    params = fit(ip, mp, c, f, distort=False)
    for it, err in enumerate([2.0, 1.5, 1.2, 1.2]):
        mx, my = inverse_map(params, c, f, gray.shape)
        rect = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderValue=0)
        fr, fm = detect(rect, err)
        # rectified px -> source px via the remap tables (bilinear)
        sx = cv2.remap(mx, fr[:, 0:1].astype(np.float32) - 0.5 + 0.5, fr[:, 1:2].astype(np.float32), cv2.INTER_LINEAR)
        sy = cv2.remap(my, fr[:, 0:1].astype(np.float32), fr[:, 1:2].astype(np.float32), cv2.INTER_LINEAR)
        src = np.c_[sx.ravel(), sy.ravel()]
        ok = np.isfinite(src).all(1)
        src, fm = src[ok], fm[ok]
        params = fit(src, fm, c, f, p0=params, distort=it >= 1)
        r = apply(params, src, c, f) - fm
        d = np.hypot(*r.T)
        keep = d < max(0.5, 4 * np.median(d))
        POLY = None
        params = fit(src[keep], fm[keep], c, f, p0=params, distort=it >= 1)
        if use_poly == '1' and it >= 2:
            fit_poly(params, src[keep], fm[keep], c, f)
        r = apply(params, src[keep], c, f) - fm[keep]
        d = np.hypot(*r.T)
        print(f'iter {it}: {keep.sum()} pts, residual rms {np.sqrt((d**2).mean()):.3f} mm, '
              f'p95 {np.percentile(d,95):.3f}, max {d.max():.3f}, k={params[8:]}')
    mx, my = inverse_map(params, c, f, gray.shape)
    rect_c = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    cv2.imwrite(out_prefix + '_rect.png', rect_c)
    np.save(out_prefix + '_params.npy', np.r_[params, c, f]); np.save(out_prefix + '_poly.npy', POLY if POLY is not None else np.zeros((2,10)))
    # residual plot
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.quiver(fm[keep][:, 0], fm[keep][:, 1], r[:, 0], r[:, 1], d, angles='xy', scale_units='xy', scale=0.02)
    ax.set_aspect('equal'); ax.set_title(f'{out_prefix}: residuals x50, rms {np.sqrt((d**2).mean()):.3f} mm')
    plt.savefig(out_prefix + '_resid.png', dpi=70)


if __name__ == '__main__':
    main(*sys.argv[1:])
