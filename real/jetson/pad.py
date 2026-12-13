"""Pad measurements only. Run 'python3 pad_check.py A3' on the host.

At 5 Hz require three fresh, adjacent fixes. 8 cm per frame allows a
slow final correction. No camera opens here. Input is belly_flow grey.
Geometry uses belly_calib.json, an equidistant lens and a level floor.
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
with open(os.path.join(os.path.dirname(__file__), 'belly_calib.json')) as f:
    C = json.load(f)
Q = np.array(C['Q'])
LEVER = np.array([C['lever_wz'][1], -C['lever_wz'][0], 0.])


def rotation(roll, pitch, yaw):
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def square_ids(g):
    """Fallback for OpenCV builds without contrib. Exact code, black border."""
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 21, 6)
    contours = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    dst = np.float32([[0, 0], [59, 0], [59, 59], [0, 59]])
    for contour in contours:
        if cv2.contourArea(contour) < 250:
            continue
        poly = cv2.approxPolyDP(contour, .035*cv2.arcLength(contour, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        pts = np.float32(poly.reshape(4, 2))
        if cv2.contourArea(pts, oriented=True) < 0:
            pts = pts[::-1].copy()
        tile = cv2.warpPerspective(g, cv2.getPerspectiveTransform(pts, dst), (60, 60))
        if int(tile.max()) - int(tile.min()) < 40:
            continue
        binary = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
        bits = binary.reshape(6, 10, 6, 10)[:, 1:9, :, 1:9].mean((1, 3)) > .5
        if bits[[0, -1]].any() or bits[:, [0, -1]].any():
            continue
        for n in range(4):
            code = ''.join('1' if x else '0' for x in np.rot90(bits[1:5, 1:5], n).flat)
            for mid, expected in BITS.items():
                if code == expected:
                    yield mid, np.roll(pts, -n, axis=0)


class Detector(object):
    def __init__(self, size, fallback=False, pinhole=False):
        self.size = SIZES[size]
        self.pinhole = pinhole
        self.native = hasattr(cv2, 'aruco') and not fallback
        if self.native:
            ar = cv2.aruco
            self.d = ar.getPredefinedDictionary(ar.DICT_4X4_50)
            self.params = (ar.DetectorParameters_create() if hasattr(ar, 'DetectorParameters_create')
                           else ar.DetectorParameters())
            self.params.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
            self.params.cornerRefinementWinSize = 2
        self.reset()

    def reset(self):
        self.prev = None
        self.count = 0

    def markers(self, g):
        if not self.native:
            return list(square_ids(g))
        corners, ids, _ = cv2.aruco.detectMarkers(g, self.d, parameters=self.params)
        return [] if ids is None else [(int(i), a.reshape(4, 2)) for i, a in zip(ids.flatten(), corners)]

    def update(self, g, h, R, stamp):
        # h is vertical distance from the rangefinder to the ground.
        if (not np.isfinite([h, stamp]).all() or not np.isfinite(R).all()
                or R[2, 2] < .91 or not .12 < h < 2.):
            self.reset()
            return None
        height, width = g.shape
        lever = R.dot(LEVER)
        fixes = []
        for mid, pts in self.markers(g):
            if mid not in BITS:
                continue
            side = self.size[{45: 2, 16: 3, 23: 4}[mid]] / 1000.
            if np.min(np.linalg.norm(pts-np.roll(pts, 1, 0), axis=1)) < 14:
                continue
            p = pts - [(width-1)/2., (height-1)/2.]
            if self.pinhole:
                p /= width/(2*math.tan(math.radians(56.5)))
            else:
                p /= C['f150'] * C['k'] * width / 640
                t = np.linalg.norm(p, axis=1)[:, None]
                p *= np.sinc(t/np.pi)/np.cos(t)
            rays = np.column_stack((p.dot(Q), np.ones(4))).dot(R.T)
            if min(rays[:, 2]) < .25:
                continue
            xy = lever[:2] + (h-lever[2])*rays[:, :2]/rays[:, 2:]
            edges = np.roll(xy, -1, 0)-xy
            if np.max(abs(np.linalg.norm(edges, axis=1)/side-1)) > .24:
                continue
            centre = xy.mean(0)
            if mid == 23:
                down = edges[1]-edges[3]
                centre += self.size[5]*.001*down/np.linalg.norm(down)
            fixes.append((side, mid, centre))
        if not fixes:
            self.reset()
            return None
        _, mid, xy = max(fixes, key=lambda f: f[0])
        if any(np.linalg.norm(p-xy) > .045 for _, _, p in fixes):
            self.reset()
            return None
        if self.prev is None or not 0 < stamp-self.prev[0] < .42 or np.linalg.norm(xy-self.prev[1]) > .08:
            self.count = 0
        self.prev = stamp, xy
        self.count += 1
        return dict(ids=sorted(set(f[1] for f in fixes)), marker=mid, n=float(xy[0]), e=float(xy[1]),
                    frames=self.count, locked=self.count >= 3)
