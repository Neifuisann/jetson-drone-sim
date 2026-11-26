"""Put each photo's plate into a plate-centred frame and symmetrise.

For each photo: carbon mask (rectified, 10 px/mm) -> parallax-corrected mm -> find centre and
rotation that make the outline mirror-symmetric about both axes -> resample the mask on a
plate-frame raster. Averages photos + the 4 mirror copies -> symmetric mask.
Small holes: Hough candidates mapped into the plate frame, kept if mirror partners exist.
"""
import sys, pickle
import numpy as np, cv2
from scipy.optimize import minimize
import shapely.geometry as sg, shapely.affinity as sa

PX = 10.0; X0, Y1 = -40, 310
H_CAM, T = 370.0, 2.0
g = (H_CAM - T) / H_CAM
R = 120  # plate frame raster half-size mm
N = int(2 * R * PX)


def carbon_mask(prefix):
    im = cv2.imread(prefix + '_rect.png')
    v = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2], (0, 0), 3)
    dark = (v < 110).astype(np.uint8); dark[im.sum(2) == 0] = 0
    # gold/silver nuts are holes in the carbon: keep them as non-carbon (they are bright already)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    big = 1 + np.argmax(st[1:, 4])
    return (lab == big).astype(np.uint8), im


def outline_poly(mask, nadir):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    mm = np.c_[X0 + (c[:, 0] + 0.5) / PX, Y1 - (c[:, 1] + 0.5) / PX]
    mm = nadir + (mm - nadir) * g
    return sg.Polygon(mm).buffer(0)


def to_plate(poly, cx, cy, th):
    p = sa.translate(poly, -cx, -cy)
    return sa.rotate(p, -th, origin=(0, 0), use_radians=True)


def sym_cost(x, poly, rot90=False):
    p = to_plate(poly, *x)
    c = p.symmetric_difference(sa.scale(p, -1, 1, origin=(0, 0))).area
    c += p.symmetric_difference(sa.scale(p, 1, -1, origin=(0, 0))).area
    return c


def align(poly):
    c = poly.centroid
    best = None
    for th0 in np.radians([-3, 0, 3]):
        r = minimize(sym_cost, [c.x, c.y, th0], args=(poly,), method='Nelder-Mead',
                     options=dict(xatol=1e-3, fatol=1e-3, maxiter=600))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def resample(mask, nadir, cx, cy, th):
    """plate-frame raster (row 0 = +y) -> sample photo mask."""
    u = (np.arange(N) + 0.5) / PX - R
    px, py = np.meshgrid(u, -u)
    ct, st = np.cos(th), np.sin(th)
    wx = cx + ct * px - st * py; wy = cy + st * px + ct * py   # top-surface mm in grid frame
    # top surface appears magnified about nadir
    ix = nadir[0] + (wx - nadir[0]) / g; iy = nadir[1] + (wy - nadir[1]) / g
    mx = ((ix - X0) * PX - 0.5).astype(np.float32); my = ((Y1 - iy) * PX - 0.5).astype(np.float32)
    return cv2.remap(mask.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)


def small_to_plate(prefix, nadir, cx, cy, th):
    f = pickle.load(open(prefix + '_small.pkl', 'rb'))
    out = []
    for x, y, d, hsv in f:
        p = np.array([x, y]); p = nadir + (p - nadir) * (1 - 0.5 * (1 - g))
        q = p - [cx, cy]
        ct, st = np.cos(-th), np.sin(-th)
        out.append((ct * q[0] - st * q[1], st * q[0] + ct * q[1], d, hsv))
    return out


def main(out, *specs):
    acc = np.zeros((N, N), np.float32); smalls = []; n = 0
    for spec in specs:
        prefix, nx, ny = spec.split(':'); nadir = np.array([float(nx), float(ny)])
        mask, im = carbon_mask(prefix)
        poly = outline_poly(mask, nadir)
        (cx, cy, th), cost = align(poly)
        p = to_plate(poly, cx, cy, th)
        b = p.bounds
        print(f'{prefix}: centre ({cx:.2f},{cy:.2f}) mm, rot {np.degrees(th):.3f} deg, '
              f'asym area {cost:.0f} mm2, size {b[2]-b[0]:.2f} x {b[3]-b[1]:.2f} mm, area {p.area:.0f}')
        m = resample(mask, nadir, cx, cy, th)
        np.save(f'{prefix}_pf.npy', m)
        acc += m; n += 1
        smalls.append(small_to_plate(prefix, nadir, cx, cy, th))
    avg = acc / n
    sym = (avg + avg[:, ::-1] + avg[::-1, :] + avg[::-1, ::-1]) / 4
    np.save(out + '_avg.npy', avg); np.save(out + '_sym.npy', sym)
    pickle.dump(smalls, open(out + '_smallpf.pkl', 'wb'))
    # disagreement map: where the 4 mirror copies disagree
    dis = np.abs(avg - avg[:, ::-1]) + np.abs(avg - avg[::-1, :])
    print(out, 'asymmetric pixels (>0.5 disagreement):', int((dis > 0.5).sum() / PX**2), 'mm2')
    vis = np.dstack([(sym > 0.5) * 200, (avg > 0.5) * 200, (dis > 0.5) * 255]).astype(np.uint8)
    cv2.imwrite(out + '_symcheck.png', cv2.resize(vis, None, fx=0.4, fy=0.4))


if __name__ == '__main__':
    main(*sys.argv[1:])
