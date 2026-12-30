#!/usr/bin/env python3
"""python3 scripts/rth_pad.py [--test] generates exact-size pad artwork, sheet A (take-off) and B (delivery).

10 px/mm is 254 dpi. ID 45 has a white centre, leaving a quiet zone
around 16. ID 23 extends coverage towards the rear camera at touchdown.
Test two input sizes using projected frames, not the flat print alone.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'real/jetson'))
from pad import SIZES, SHEETS, BITS, BITS_B, Detector, LEVER, Q, C, rotation

OUT = ROOT/'sim/rth'


CODES = {**BITS, **BITS_B}


def marker(mid):
    """6 x 6 cells, 255 white, black border."""
    m = np.zeros((6, 6), np.uint8)
    m[1:5, 1:5] = np.array(list(CODES[mid]), int).reshape(4, 4)*255
    return m


def artwork(size, sheet='A'):
    import cairo
    w, h, big, small, aux, dist = SIZES[size]
    name = str(OUT/('pad_'+size+('' if sheet == 'A' else '_'+sheet)))
    ids = SHEETS[sheet]
    unit = 72/25.4
    pdf = cairo.PDFSurface(name+'.pdf', w*unit, h*unit)
    c = cairo.Context(pdf)
    c.scale(unit, unit)
    c.set_source_rgb(1, 1, 1)
    c.paint()
    c.set_source_rgb(0, 0, 0)
    img = np.full((h*10, w*10), 255, np.uint8)
    for mid, side, dy in [(ids[0], big, 0), (ids[1], small, 0), (ids[2], aux, -dist)]:
        m = marker(mid)
        x, y = (w-side)/2, (h-side)/2+dy
        img[int(y*10):int(y*10)+side*10, int(x*10):int(x*10)+side*10] = \
            cv2.resize(m, (side*10, side*10), interpolation=cv2.INTER_NEAREST)
        for r, col in zip(*np.where(m == 0)):
            c.rectangle(x+col*side/6, y+r*side/6, side/6, side/6)
        c.fill()
    if sheet != 'A':                    # for people: which sheet, and which edge points aft
        c.set_font_size(9*w/297.)
        c.move_to(12*w/297., h-7*w/297.)
        c.show_text('%s - put this sheet at %s - this edge to the front' % (sheet, sheet))
    pdf.finish()
    Image.fromarray(img).save(name+'.png', dpi=(254, 254))
    return img


def rays(width):
    y, x = np.indices((width*9//16, width), dtype=np.float32)
    p = np.stack([x-(width-1)/2, y-(len(y)-1)/2], -1)/(C['f150']*C['k']*width/640)
    t = np.linalg.norm(p, axis=2, keepdims=True)
    return np.dstack(((p*np.sinc(t/np.pi)).dot(Q), np.cos(t))).astype(np.float32)


def render(img, ray, h, R, offset, angle=0):
    d = ray.dot(R.T)
    lever = R.dot(LEVER)
    xy = lever[:2]-offset + (h-lever[2])*d[:, :, :2]/np.maximum(d[:, :, 2:], .05)
    # Page top points aft. Page right is body left at zero heading.
    uv = xy.dot(rotation(0, 0, angle)[:2, :2]).dot([[0., 1.], [-1., 0.]])
    uv = np.float32(uv*10000 + np.array(img.shape[::-1])/2 - .5)
    return cv2.GaussianBlur(cv2.remap(img, uv, None, cv2.INTER_LINEAR, borderValue=148), (3, 3), .65)


def test(img, size):
    for width in (320, 640):
        ray = rays(width)
        for fallback in (False, True):
            det = Detector(size, fallback)
            times = []
            for h in [1.2, 1., .8, .6, .5, .4, .3, .25, .196]:
                out = []
                for i, (n, e, yaw) in enumerate([(0, 0, 0), (.02, -.015, .08), (-.02, .015, -.08)]):
                    R = rotation(0, 0, yaw)
                    frame = render(img, ray, h, R, [n, e])
                    det.reset()
                    for k in range(3):
                        start = time.process_time()
                        fix = det.update(frame, h, R, .2*k)
                        times.append(1000*(time.process_time()-start))
                    out.append(('-'.join(map(str, fix['ids']))+'/%d' %
                                round(1000*np.hypot(fix['n']-n, fix['e']-e))) if fix and fix['locked'] else 'miss')
                print(size, width, 'cv' if det.native else 'sq', h, *out)
            print('CPU mean/p95', np.round([np.mean(times), np.percentile(times, 95)], 3))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--generate', action='store_true',
                    help='Regenerate sim/rth/pad_{A3,A4}.{pdf,png} even if present')
    args = ap.parse_args()
    cv2.setNumThreads(1)
    for size, sheet in [(s, k) for s in SIZES for k in SHEETS]:
        png = OUT / ('pad_' + size + ('' if sheet == 'A' else '_' + sheet) + '.png')
        if args.generate or not args.test or not png.exists():
            image = artwork(size, sheet)
        else:
            image = cv2.imread(str(png), 0)
        if args.test:
            test(image, size)
