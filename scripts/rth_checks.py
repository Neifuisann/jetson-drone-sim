#!/usr/bin/env python3
"""python3 scripts/rth_checks.py -- deterministic pad and fault regression.

No FC or network. Include off-axis, stale-frame and range discontinuity
cases since a clean centred image alone misses unsafe transitions.
"""
import numpy as np
import cv2

from rth_test import ROOT, Return, Detector, rotation, render, rays

cv2.setNumThreads(1)
ray = rays(640)
art = cv2.imread(str(ROOT/'sim/rth/pad_A3.png'), 0)
R = rotation(.035, -.02, .07)
for fallback in (True, False):
    d = Detector('A3', fallback)
    for h in [1., .6, .3]:
        d.reset()
        img = render(art, ray, h, R, [0, .05])
        for i in range(3):
            f = d.update(img, h, R, .2*i)
            assert f and f['locked'] == (i == 2), (h, f)
        assert np.hypot(f['n'], f['e']-.05) < .012
        assert not d.update(img, h, R, .4)['locked']
        assert not d.update(img, h, R, 1.4)['locked']
        assert d.update(np.full_like(img, 175), h, R, 1.6) is None
clear = np.full(72, 800)
nav = Return(0.)
nav.phase = 'descend'
nav.prev_h = .65
nav.step(0., [0, 0], 0., .39, clear, overhead=True)
assert nav.phase == 'recover'
assert nav.step(.1, [0, 0], 0., .41, clear, overhead=True)[2] < 0
nav.step(1.5, [0, 0], 0., .70, clear, overhead=True)
assert nav.phase == 'hold'
for pilot, fresh in [(True, True), (False, False)]:
    nav = Return(0.)
    nav.step(.1, [1, 0], 0., 1., clear, fresh=fresh, pilot=pilot)
    assert nav.phase == ('cancel' if pilot else 'hold')
    assert not nav.step(.2, [1, 0], 0., 1., clear).any()
unknown = clear.copy()
unknown[0] = 65535
assert Return(0.).step(0., [5, 0], 0., 1.05, unknown)[0] == 0
nav = Return(0.)
nav.phase, nav.arrival = 'acquire', 0.
nav.step(5., [0, 0], 0., 1., clear)
assert nav.phase == 'hold' and not nav.fallback
print('Pad, timing, range edge, pilot, stale data, unknown sector and lost map checks passed.')
