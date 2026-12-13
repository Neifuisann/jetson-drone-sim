"""Offline floor matching experiment, no flight commands.

Use via python3 real/laptop/landing_eval.py. Input is 320x180 grey to bound
CPU cost. Cache the ascent features. Compare ORB (wide displacement) with
KLT (small displacement). Never treat a single consensus as a landing lock.
"""
import json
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
            x, y = np.rint(b[:, 0]).astype(int).T
            ok = (s.ravel() & t.ravel()).astype(bool)
            ok &= np.linalg.norm((d-back)[:, 0], axis=1) < 1.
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
        pair = self.pairs(key, g)
        if pair is None or len(pair[0]) == 0:
            return 0, False, None
        a, b = pair
        delta = floor(a, h0, r0) - floor(b, h, r)
        # Attitude and range fix scale and rotation. Exhaust all one-point
        # translation hypotheses with a 3.5 cm radius (about 6 px at 1 m).
        ok = np.linalg.norm(delta[:, None] - delta, axis=2) <= .035
        keep = ok[ok.sum(axis=1).argmax()]
        offset = np.median(delta[keep], axis=0)
        keep = np.linalg.norm(delta - offset, axis=1) <= .035
        support = central(b[keep]) and central(a[keep])
        return int(keep.sum()), support, offset
