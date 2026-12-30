#!/usr/bin/env python3
"""pad_check.py: lean of the belly camera from the error of the sheet at several heights, on pictures read by the real
detector (pad.py). The camera model is ours, not the drone's: this checks signs and size, not the real mount."""
import math
import os
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "jetson"))
import pad  # noqa: E402
import pad_check  # noqa: E402

M = 4        # pixels per mm of the drawn sheet


def sheet():
    w, h, big, mid, aux, dist = pad.SIZES['A3']
    img = np.full((h * M, w * M), 255, np.uint8)
    for bits, size, cx, cy in ((pad.BITS[45], big, w / 2., h / 2.), (pad.BITS[16], mid, w / 2., h / 2.),
                               (pad.BITS[23], aux, w / 2., h / 2. - dist)):
        c = size * M / 6.
        for r in range(6):
            for k in range(6):
                on = 1 <= r <= 4 and 1 <= k <= 4 and bits[(r - 1) * 4 + k - 1] == '1'
                x, y = int(cx * M - size * M / 2. + k * c), int(cy * M - size * M / 2. + r * c)
                img[y:int(y + c + 1), x:int(x + c + 1)] = 255 if on else 0
    return img


IMG = sheet()


def look(h, fwd_deg, right_deg):
    """The sheet's middle straight under the drone's middle, the camera at its place, leaning; the lens as in belly_calib.json."""
    f = pad.C['f150'] * pad.C['k']
    u, v = np.meshgrid(np.arange(640) - 319.5, np.arange(360) - 179.5)
    r = np.hypot(u, v)
    th = r / f
    s = np.sin(th) / np.maximum(r, 1e-9)
    ray = np.stack([u * s, v * s, np.cos(th)], -1)
    q = np.eye(3)
    q[:2, :2] = pad.Q
    z = np.array([math.tan(math.radians(fwd_deg)), math.tan(math.radians(right_deg)), 1.])
    z /= np.linalg.norm(z)
    ax = np.cross([0, 0, 1.], z)
    rot = cv2.Rodrigues(ax / max(np.linalg.norm(ax), 1e-12) * math.asin(np.linalg.norm(ax)))[0]
    ray = ray.dot(q).dot(rot.T)
    d = np.maximum(ray[..., 2], .05)
    n, e = pad.LEVER[0] + ray[..., 0] / d * h, pad.LEVER[1] + ray[..., 1] / d * h
    g = cv2.remap(cv2.GaussianBlur(IMG, (0, 0), 3. * h), ((e * 1000 + 148.5) * M).astype(np.float32),
                  ((-n * 1000 + 210) * M).astype(np.float32), cv2.INTER_LINEAR, borderValue=150)
    return np.clip(g * .75 + 20, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("fwd,right", [(0, 0), (-5, 0), (4, -3)])
def test_lean_from_sheet(fwd, right):
    pts, det = [], pad.Detector('A3')
    for h in (1., .6):
        det.reset()
        g = look(h, fwd, right)
        for i in range(4):
            o = det.update(g, h, np.eye(3), i * .1)
        assert o is not None and o['locked'], h
        pts += [(h, o['n'], o['e'])] * 3
    k = pad_check.lean(pts)
    assert abs(k[0] - fwd) < .7 and abs(k[1] - right) < .7
    assert abs(k[2]) < .015 and abs(k[3]) < .015


def test_one_height_says_nothing():
    assert pad_check.lean([(1., .08, 0.)] * 20) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
