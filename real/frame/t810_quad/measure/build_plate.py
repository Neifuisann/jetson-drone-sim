"""Turn the symmetric plate masks + hole detections into a clean feature model (JSON).

Plate frame: origin at the plate centre, x to the right, y up as photographed (the plate's
long axis, 213 mm with tabs, is y). Units mm. All features mirrored about both axes.
"""
import json, pickle, sys
import numpy as np, cv2
import shapely.geometry as sg, shapely.ops as so
import plate_frame as P

PX, R = 10.0, 120


def quad_mirror(pts):
    pts = np.asarray(pts, float)
    out = []
    for sx in (1, -1):
        for sy in (1, -1):
            out.append(pts * [sx, sy])
    return out


def mask_contours(sym):
    m = (cv2.GaussianBlur(sym.astype(np.float32), (0, 0), 1.0) > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return cnts, hier[0]


def to_mm(c):
    c = c.reshape(-1, 2).astype(float)
    return np.c_[(c[:, 0] + 0.5) / PX - R, R - (c[:, 1] + 0.5) / PX]


def hole_diam(gs, x, y, lvl):
    """Equivalent diameter of the bright blob around (x,y) above level lvl in the mirrored grey image."""
    cx, cy = int((x + R) * PX), int((R - y) * PX)
    w = 60
    patch = gs[cy - w:cy + w, cx - w:cx + w]
    b = (patch > lvl).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return np.nan, x, y
    d = np.hypot(cen[1:, 0] - w, cen[1:, 1] - w)
    k = 1 + np.argmin(d)
    if d[k - 1] > 25:
        return np.nan, x, y
    a = st[k, 4] / PX ** 2
    return 2 * np.sqrt(a / np.pi), x + (cen[k, 0] - w) / PX, y - (cen[k, 1] - w) / PX


def main(name):
    sym = np.load(name + '_sym.npy'); gs = np.load(name + '_gsym.npy')
    vec = pickle.load(open(name + '_vec.pkl', 'rb'))
    carbon = np.median(gs[(gs > 10) & (gs < 90)]); paper = np.percentile(gs[gs > 150], 50)
    cnts, hier = mask_contours(sym)
    oi = int(np.argmax([cv2.contourArea(c) if hier[i][3] < 0 else 0 for i, c in enumerate(cnts)]))
    outline = sg.Polygon(to_mm(cnts[oi])).simplify(0.12)
    feats = []
    # round holes: from the detections, folded to the first quadrant, merged
    cand = []
    for f in vec['feats']:
        if f['kind'] == 'small' or (f['kind'] == 'cut' and f['area'] < 30 and f.get('circ', 0) > 0.6) \
                or (f['kind'] == 'cut' and f['area'] < 4 and f.get('circ', 0) > 0.2):
            cand.append((abs(f['x']), abs(f['y'])))
    cand = np.array(cand)
    merged = []
    used = np.zeros(len(cand), bool)
    for i in range(len(cand)):
        if used[i]:
            continue
        d = np.hypot(*(cand - cand[i]).T); g = (d < 1.6) & ~used; used |= g
        merged.append(cand[g].mean(0))
    round_holes = []
    for x, y in merged:
        if x < 0.8: x = 0.0
        if y < 0.8: y = 0.0
        d50, xx, yy = hole_diam(gs, x, y, carbon + 0.5 * (paper - carbon))
        d25, xx, yy = hole_diam(gs, x, y, carbon + 0.25 * (paper - carbon))
        if x == 0: xx = 0.0
        if y == 0: yy = 0.0
        round_holes.append(dict(x=round(float(xx), 2), y=round(float(yy), 2), d50=round(float(d50), 2), d25=round(float(d25), 2)))
    # big cutouts: mask holes that are not round small holes
    cutouts = []
    for i, c in enumerate(cnts):
        if hier[i][3] != oi:
            continue
        mm = to_mm(c); poly = sg.Polygon(mm)
        if poly.area < 12:
            continue
        cx, cy = poly.centroid.x, poly.centroid.y
        if cx < -0.5 or cy < -0.5:
            continue  # keep first quadrant (and axis) ones; mirrored at export
        near = [h for h in round_holes if np.hypot(h['x'] - abs(cx), h['y'] - abs(cy)) < 2.5]
        circ = poly.area / (np.pi * (poly.exterior.hausdorff_distance(poly.centroid)) ** 2)
        if near and poly.area < 30:
            continue  # it's a round hole/nut already listed
        if circ > 0.88 and np.hypot(cx, cy) > 5:
            rr = np.sqrt(poly.area / np.pi)
            round_holes.append(dict(x=round(cx, 2) if cx > 0.8 else 0.0, y=round(cy, 2) if cy > 0.8 else 0.0,
                                    d50=round(2 * rr, 2), d25=round(2 * rr, 2), big=True))
            continue
        cutouts.append(dict(cx=round(cx, 2), cy=round(cy, 2), area=round(poly.area, 1),
                            pts=np.round(np.asarray(poly.simplify(0.15).exterior.coords), 2).tolist()))
    model = dict(name=name, outline=np.round(np.asarray(outline.exterior.coords), 2).tolist(),
                 round_holes=round_holes, cutouts=cutouts,
                 note='first-quadrant features; mirror about x and y axes for the full plate')
    json.dump(model, open(name + '_model.json', 'w'), indent=1)
    b = outline.bounds
    print(f'{name}: outline {b[2]-b[0]:.2f} x {b[3]-b[1]:.2f} mm, area {outline.area:.0f} mm2, '
          f'{len(round_holes)} round holes (Q1), {len(cutouts)} cutouts (Q1)')
    for h in sorted(round_holes, key=lambda h: (-h['y'], h['x'])):
        print('   hole x %7.2f y %7.2f  d50 %5.2f d25 %5.2f %s' % (h['x'], h['y'], h['d50'], h['d25'], 'BIG' if h.get('big') else ''))
    for c in cutouts:
        print('   cutout centroid (%.1f, %.1f) area %.0f' % (c['cx'], c['cy'], c['area']))


if __name__ == '__main__':
    main(sys.argv[1])
