#!/usr/bin/env python3
"""python3 scripts/rth_world.py OUT [--cases clear,blocked,...] [--reps 3]

Writes Gazebo Harmonic world variants for PX4 v1.18 RTH SITL verification.
Uses a multi-scale high-contrast concrete/tile floor texture (same spectrum as
sim/tools/make_textures.py) so Gazebo's 64x64 OpticalFlow sensor maintains
high tracking quality across 0.3-3.0 m AGL. Top of A3 pad points south, toward
the tail when the model starts facing north. The pad has no collision volume.
"""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from rth_test import ROOT, CORE_CASES, boxes
from sim.ap.course import box_link

GZ_WORLD_MAP = {
    'clear': 'clear',
    'blocked': 'blocked',
    'blocked_crumbs': 'blocked',
    'wall': 'wall',
    'blank': 'blank',
    'dark': 'dark',
    'table': 'table',
    'multi_obs': 'multi_obs',
    'table_path': 'table_path',
    'dead_end': 'dead_end',
    'takeover': 'clear',
    'hb_loss': 'clear',
}


def _smooth_noise(rng, shape, cell):
    h, w = shape
    small = rng.random((h // cell + 2, w // cell + 2))
    im = Image.fromarray((small * 255).astype(np.uint8)).resize(
        (w + 2 * cell, h + 2 * cell), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32)[cell:cell + h, cell:cell + w] / 255.0


def _make_floor_texture(rng, size=1024):
    """Multi-scale concrete + 0.5 m tile joints for reliable Gazebo OpticalFlow."""
    img = (0.45 * _smooth_noise(rng, (size, size), 64)
           + 0.35 * _smooth_noise(rng, (size, size), 16)
           + 0.20 * _smooth_noise(rng, (size, size), 4))
    img = (img - img.min()) / max(float(img.max() - img.min()), 1e-6)
    out = 65.0 + 145.0 * img
    out[::64, :] *= 0.60
    out[:, ::64] *= 0.60
    return out.clip(0, 255).astype(np.uint8)


def _make_wall_texture(rng, size=512):
    img = (0.50 * _smooth_noise(rng, (size, size), 32)
           + 0.30 * _smooth_noise(rng, (size, size), 8)
           + 0.20 * rng.random((size, size)).astype(np.float32))
    img = (img - img.min()) / max(float(img.max() - img.min()), 1e-6)
    return (95.0 + 120.0 * img).clip(0, 255).astype(np.uint8)


def write(out, cases=None, reps=3):
    out.mkdir(parents=True, exist_ok=True)
    if cases is None:
        cases = list(CORE_CASES)
    rng = np.random.default_rng(42)
    cv2.imwrite(str(out / 'tile.png'), _make_floor_texture(rng, 1024))
    cv2.imwrite(str(out / 'wall.png'), _make_wall_texture(rng, 512))

    worlds_needed = sorted({GZ_WORLD_MAP[c] for c in cases})
    for wcase in worlds_needed:
        tree = ET.parse(ROOT / 'sim/worlds/indoor.sdf')
        w = tree.find('world')
        w.set('name', 'rth_' + wcase)
        w.remove(w.find('include'))
        room = ET.SubElement(w, 'model', name='room')
        ET.SubElement(room, 'static').text = 'true'
        # Even 'blank' uses realistic bare concrete texture (no pad) so OpticalFlow
        # operates realistically while pad.Detector sees zero markers.
        room.append(ET.fromstring(box_link('floor', 0, 2.5, -.05, 10, 12, .1, out / 'tile.png')))
        for i, (n, e, a, b, h) in enumerate(boxes(wcase)):
            room.append(ET.fromstring(
                box_link('object%d' % i, e, n, h / 2, b * 2, a * 2, h, out / 'wall.png')))
        if wcase != 'blank':
            room.append(ET.fromstring(box_link('pad', 0, 0, .0005, .420, .297, .001,
                                               ROOT / 'sim/rth/pad_A3.png', False, -np.pi / 2)))
        if wcase == 'dark':
            # Keep room floor lit for Gazebo's simulated OpticalFlow while rth_gz.py
            # darkens the belly pad camera (g // 16 -> contrast < 16) to test dark-pad
            # lidar-map fallback without starving PX4's simulated flow estimator.
            w.find('scene/ambient').text = '0.55 0.55 0.55 1'
            w.find('light/intensity').text = '0.90'
        tree.write(out / ('rth_' + wcase + '.sdf'))

    lines = []
    for c in cases:
        wname = 'rth_' + GZ_WORLD_MAP[c]
        for j in range(reps):
            lines.append('%s_%d %s\n' % (c, j, wname))
    (out / 'cases.txt').write_text(''.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--cases', default=','.join(CORE_CASES),
                    help='Comma-separated list of cases (default: 6 core cases)')
    ap.add_argument('--reps', type=int, default=3)
    args = ap.parse_args()
    selected = [c.strip() for c in args.cases.split(',') if c.strip()]
    write(args.out.resolve(), selected, args.reps)
