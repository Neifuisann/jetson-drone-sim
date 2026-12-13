#!/usr/bin/env python3
"""python3 scripts/rth_world.py OUT writes six Harmonic world variants.

Reuse the course box UV convention. Top of A3 points south, toward the
tail when the model starts facing north. The pad has no collision volume.
"""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from rth_test import ROOT, CASES, boxes
from sim.ap.course import box_link


def write(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    floor = rng.normal(152, 7, (1024, 1024)).astype(np.uint8)
    floor[::83] = 132
    floor[:, ::83] = 132
    cv2.imwrite(str(out/'tile.png'), floor)
    cv2.imwrite(str(out/'plain.png'), np.full((32, 32), 152, np.uint8))
    for case in CASES:
        tree = ET.parse(ROOT/'sim/worlds/indoor.sdf')
        w = tree.find('world')
        w.set('name', 'rth_'+case)
        w.remove(w.find('include'))
        room = ET.SubElement(w, 'model', name='room')
        ET.SubElement(room, 'static').text = 'true'
        texture = out/('plain.png' if case == 'blank' else 'tile.png')
        room.append(ET.fromstring(box_link('floor', 0, 2.5, -.05, 10, 12, .1, texture)))
        for i, (n, e, a, b, h) in enumerate(boxes(case)):
            room.append(ET.fromstring(box_link('object%d' % i, e, n, h/2, b*2, a*2, h, out/'plain.png')))
        if case != 'blank':
            room.append(ET.fromstring(box_link('pad', 0, 0, .0005, .420, .297, .001,
                                               ROOT/'sim/rth/pad_A3.png', False, -np.pi/2)))
        if case == 'dark':
            w.find('scene/ambient').text = '0.001 0.001 0.001 1'
            w.find('light/intensity').text = '0.001'
        tree.write(out/('rth_'+case+'.sdf'))
    (out/'cases.txt').write_text(''.join('%s_%d rth_%s\n' % (c, j, c) for c in CASES for j in range(3)))


if __name__ == '__main__':
    write(Path(sys.argv[1]).resolve())
