"""Global-translation Lucas-Kanade between two small frames (the flow sensor's own estimator).

lk_translation(prev, cur) -> (dx, dy, lam_min, resid): content shift prev -> cur in pixels
(+dx right, +dy down), the smaller eigenvalue of the gradient structure tensor per pixel (how much
texture there is to lock on to, like a PMW3901's SQUAL) and the RMS residual after alignment.
Two pyramid levels (up to ~4 px per frame), 6 Gauss-Newton steps per level, 4 px border ignored.
"""
import cv2
import numpy as np


def _shift(img, dx, dy):
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def _level(prev, cur, d, iters, b):
    gx = cv2.Sobel(prev, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(prev, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gx, gy = gx[b:-b, b:-b], gy[b:-b, b:-b]
    a11, a12, a22 = float((gx * gx).sum()), float((gx * gy).sum()), float((gy * gy).sum())
    det = a11 * a22 - a12 * a12
    tr = a11 + a22
    lam_min = 0.5 * (tr - np.sqrt(max(tr * tr - 4 * det, 0.0)))
    if det <= 1e-9:
        return d, lam_min, float("inf")
    inv = np.array([[a22, -a12], [-a12, a11]]) / det
    p = prev[b:-b, b:-b]
    for _ in range(iters):
        it = _shift(cur, d[0], d[1])[b:-b, b:-b] - p   # cur moved back by d, minus prev
        rhs = np.array([float((gx * it).sum()), float((gy * it).sum())])
        step = inv.dot(rhs)
        d = d - step
        if abs(step[0]) + abs(step[1]) < 0.01:
            break
    it = _shift(cur, d[0], d[1])[b:-b, b:-b] - p
    return d, lam_min, float(np.sqrt((it * it).mean()))


def lk_translation(prev, cur, iters=6, border=4, d0=(0.0, 0.0)):
    prev = prev.astype(np.float32)
    cur = cur.astype(np.float32)
    p1, c1 = cv2.pyrDown(prev), cv2.pyrDown(cur)
    d, _, _ = _level(p1, c1, np.array(d0, float) / 2.0, iters, 2)
    d, lam, res = _level(prev, cur, d * 2.0, iters, border)
    n = (prev.shape[0] - 2 * border) * (prev.shape[1] - 2 * border)
    return d[0], d[1], lam / n, res
