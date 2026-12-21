#!/usr/bin/env python3
"""python3 scripts/rth_checks.py -- deterministic RTH, pad, and PX4 v1.18 handover checks.

No FC or network. Exercises:
- A3 nested pad detection (aruco + square_ids) with tilt, offset, yaw, timing,
  contrast/dark rejection, and multi-marker consensus.
- Range discontinuity recovery climb (with and without overhead clearance) and
  optional stable-range + pad-lock resume.
- Losing an established pad lock freezes descent and holds without map fallback.
- HomeStore persistent arming-time home freeze across EKF glitches & mid-flight motion.
- BreadcrumbTrail clearance filtering, downsampling, and loop pruning.
- Dead-end detection (hold when overhead unknown; climb-over only when overhead=True).
- RthHandoverGate full PX4 v1.18 semantics: entry checks, 2.0 s pre-stream,
  DO_SET_MODE(1,6) + ACK + OFFBOARD check, stick/SB/mode/HB-loss immediate cancel,
  fresh-request requirement, and Auto.Land handoff (never arms).
- Shared Offboard Executive step_exec(obs) schema (contract #8).
"""
import os
import tempfile
import numpy as np
import cv2

from rth_test import ROOT, Return, Detector, rotation, render, rays
from rth import HomeStore, BreadcrumbTrail, RthHandoverGate, wrap

cv2.setNumThreads(1)
ray = rays(640)
art = cv2.imread(str(ROOT / 'sim/rth/pad_A3.png'), 0)
R = rotation(.035, -.02, .07)

# 1. Pad detector: offset, tilt, yaw, timing, contrast, invalid tilt/range.
for fallback in (True, False):
    d = Detector('A3', fallback)
    for h in [1., .6, .3]:
        d.reset()
        img = render(art, ray, h, R, [0, .05])
        for i in range(3):
            f = d.update(img, h, R, .2 * i)
            assert f and f['locked'] == (i == 2), (h, f)
        assert np.hypot(f['n'], f['e'] - .05) < .012
        assert abs(wrap(f['yaw'])) < .08, f
        # Duplicate timestamp and >0.42 s gap both break lock.
        assert not d.update(img, h, R, .4)['locked']
        assert not d.update(img, h, R, 1.4)['locked']
        # Blank and pitch-dark rejected cleanly.
        assert d.update(np.full_like(img, 175), h, R, 1.6) is None
        assert d.update((img // 128).astype(np.uint8), h, R, 1.8) is None
        # Steep tilt (>24.5 deg -> R[2,2] < 0.91) and out-of-range height rejected.
        assert d.update(img, h, rotation(.5, 0., 0.), 2.0) is None
        assert d.update(img, 0.08, R, 2.2) is None
        assert d.update(img, 2.8, R, 2.4) is None

# 2. Range discontinuity during descent: overhead=True climbs 0.30 m then holds;
#    overhead=False holds immediately (never climbs).
clear = np.full(72, 800)
nav = Return(0.)
nav.phase = 'descend'
nav.prev_h = .65
nav.step(0., [0, 0], 0., .39, clear, overhead=True)
assert nav.phase == 'recover'
assert nav.step(.1, [0, 0], 0., .41, clear, overhead=True)[2] < 0
nav.step(1.5, [0, 0], 0., .70, clear, overhead=True)
assert nav.phase == 'hold'

nav_no_oh = Return(0.)
nav_no_oh.phase = 'descend'
nav_no_oh.prev_h = .65
v_no_oh = nav_no_oh.step(0., [0, 0], 0., .39, clear, overhead=False)
assert nav_no_oh.phase == 'hold' and 'overhead unknown' in nav_no_oh.reason and not v_no_oh.any()

# Optional resume after recovery requires BOTH stable range (>=1.0 s) AND locked pad fix.
nav_res = Return(0., resume_after_recover=True)
nav_res.phase = 'descend'
nav_res.prev_h = .65
nav_res.step(0., [0, 0], 0., .39, clear, overhead=True)
assert nav_res.phase == 'recover'
nav_res.step(1.0, [0, 0], 0., .70, clear, overhead=True)
assert nav_res.phase == 'recover_verify'
locked_fix = {'ids': [45], 'marker': 45, 'n': 0.0, 'e': 0.0, 'frames': 3, 'locked': True}
nav_res.step(1.5, [0, 0], 0., .70, clear, fix=locked_fix, overhead=True)
assert nav_res.phase == 'recover_verify'
nav_res.step(2.1, [0, 0], 0., .70, clear, fix=locked_fix, overhead=True)
assert nav_res.phase == 'acquire'

# 3. Losing an established pad lock freezes descent immediately and holds after 2 s (no map fallback).
nav_lost = Return(0.)
nav_lost.phase, nav_lost.arrival, nav_lost.prev_h = 'acquire', 0.0, 1.05
v_desc = nav_lost.step(0.5, [0, 0], 0., 1.0, clear, mapped=[0.0, 0.0], fix=locked_fix)
assert nav_lost.phase == 'descend' and v_desc[2] > 0
v_freeze = nav_lost.step(1.0, [0, 0], 0., 0.9, clear, mapped=[0.0, 0.0], fix=None)
assert not v_freeze.any() and nav_lost.phase == 'descend' and not nav_lost.fallback
nav_lost.step(3.2, [0, 0], 0., 0.9, clear, mapped=[0.0, 0.0], fix=None)
assert nav_lost.phase == 'hold' and nav_lost.reason == 'pad lost' and not nav_lost.fallback

# 4. Pilot cancel, stale input, unknown forward sector, and 3-tier landing policy (#67).
for pilot, fresh in [(True, True), (False, False)]:
    nav = Return(0.)
    nav.step(.1, [1, 0], 0., 1., clear, fresh=fresh, pilot=pilot)
    assert nav.phase == ('cancel' if pilot else 'hold')
    assert not nav.step(.2, [1, 0], 0., 1., clear).any()
unknown = clear.copy()
unknown[0] = 65535
assert Return(0.).step(0., [5, 0], 0., 1.05, unknown)[0] == 0

# 4a. Tier 1 (Pad locked): descends through 0.55 m and hands off at 0.30 m.
nav_t1 = Return(0.)
nav_t1.phase, nav_t1.arrival, nav_t1.prev_h = 'acquire', 0.0, 0.55
v_t1 = nav_t1.step(0.5, [0, 0], 0., 0.55, clear, fix=locked_fix)
assert nav_t1.phase == 'descend' and v_t1[2] > 0 and nav_t1.status_dict()['landing_tier'] == 'pad'
for k, hk in enumerate((0.48, 0.40, 0.34, 0.30), start=1):
    nav_t1.step(0.5 + 0.1 * k, [0, 0], 0., hk, clear, fix=locked_fix)
assert nav_t1.phase == 'land'

# 4b. Tier 2 (Lidar-map fallback): centers & descends to 0.60 m, commits AUTO_LAND at 0.60 m.
nav_t2 = Return(0.)
nav_t2.phase, nav_t2.arrival, nav_t2.prev_h = 'acquire', 0.0, 0.90
v_t2 = nav_t2.step(5.0, [0, 0], 0., 0.90, clear, mapped=[0.10, 0.0])
assert nav_t2.phase == 'descend' and nav_t2.fallback and v_t2[2] > 0
assert nav_t2.status_dict()['landing_tier'] == 'map'
for k, hk in enumerate((0.80, 0.70, 0.60), start=1):
    nav_t2.step(5.0 + 0.1 * k, [0, 0], 0., hk, clear, mapped=[0.10, 0.0])
assert nav_t2.phase == 'land'

# 4c. Tier 3 (No pad & no map): allow_clear_home_land=False holds; True centers at >=0.60 m
#     and commits AUTO_LAND ONLY when all 72 bins clear >=1.20 m, h >=0.50 m, |home| <=0.30 m.
nav_strict = Return(0., params={'allow_clear_home_land': False})
nav_strict.phase, nav_strict.arrival = 'acquire', 0.0
nav_strict.step(5.0, [0, 0], 0., 1.0, clear)
assert nav_strict.phase == 'hold' and not nav_strict.fallback and nav_strict.reason == 'no pad or map'

nav_t3 = Return(0.)
nav_t3.phase, nav_t3.arrival, nav_t3.prev_h = 'acquire', 0.0, 1.05
v_t3_ctr = nav_t3.step(5.0, [0.22, 0.0], 0., 1.0, clear)
assert nav_t3.phase == 'acquire' and nav_t3.fallback and v_t3_ctr[0] > 0 and v_t3_ctr[2] == 0.0
assert any('committing AUTO_LAND on EKF home' in e for e in nav_t3.events)
assert nav_t3.status_dict()['landing_tier'] == 'ekf_clear'
nav_t3.step(5.1, [0.10, 0.0], 0., 1.0, clear)
assert nav_t3.phase == 'land'

# Tier 3 MUST hold on unknown bin, obstructed bin (<1.20 m), or low h (<0.50 m).
for label, h_t, hm_t, b_t in [
    ('unk_bin', 1.0, [0.0, 0.0], unknown),
    ('obs_bin', 1.0, [0.0, 0.0], np.where(np.arange(72) == 10, 100, 800)),
    ('low_h', 0.42, [0.0, 0.0], clear),
]:
    n_chk = Return(0.)
    n_chk.phase, n_chk.arrival, n_chk.prev_h = 'acquire', 0.0, h_t
    n_chk.step(5.0, hm_t, 0., h_t, b_t)
    assert n_chk.phase == 'hold' and not n_chk.fallback, (label, n_chk.phase, n_chk.reason)
# Far home (>0.30 m) in acquire: never land there; since 2026-12-21 (home_reshift_m 0.25, lidar home snapshot)
# it flies back over home in 'return' instead of holding 0.45 m off.
n_chk = Return(0.)
n_chk.phase, n_chk.arrival, n_chk.prev_h = 'acquire', 0.0, 1.0
v_far = n_chk.step(5.0, [0.45, 0.0], 0., 1.0, clear)
assert n_chk.phase == 'return' and not n_chk.fallback and n_chk.phase != 'land', (n_chk.phase, n_chk.reason)
assert any('flying back to it' in e for e in n_chk.events)

# 5. Dead-end enclosure: hold when overhead=False, climb_over only when overhead=True.
boxed = np.full(72, 150)  # 1.5 m walls on all 4 sides around drone
nav_de = Return(0.)
for i in range(60):
    nav_de.step(i * 0.05, [5.0, 0.0], 0.0, 1.05, boxed, overhead=False)
    if nav_de.phase == 'hold':
        break
assert nav_de.phase == 'hold' and 'blocked' in nav_de.reason

nav_co = Return(0.)
for i in range(60):
    v_co = nav_co.step(i * 0.05, [5.0, 0.0], 0.0, 1.05, boxed, overhead=True)
    if nav_co.phase == 'climb_over':
        assert v_co[2] < 0
        break
assert nav_co.phase == 'climb_over'

# 6. HomeStore persistent arming-time recording, glitch survival, no mid-flight overwrite, SHM round-trip.
hs = HomeStore()
hs.update(0.0, armed=False, landed=True, pos_ned=[1.0, 2.0, 0.0], yaw=0.3, h=0.20)
assert not hs.valid
# Brief EKF glitch right at arming -> recovers from pre_arm_ground on liftoff.
hs.update(0.5, armed=True, landed=True, pos_ned=[float('nan'), 0.0, 0.0], yaw=0.3, h=0.20, pos_valid=False)
assert not hs.valid
hs.update(1.0, armed=True, landed=False, pos_ned=[float('nan'), 0.0, 0.0], yaw=0.3, h=0.60, pos_valid=False)
assert hs.valid and hs.record()['source'] == 'pre_arm_ground'
assert np.allclose([hs.record()['n'], hs.record()['e']], [1.0, 2.0])
# Mid-flight motion MUST NOT overwrite home.
hs.update(5.0, armed=True, landed=False, pos_ned=[9.0, -4.0, -1.2], yaw=1.5, h=1.2, pos_valid=True)
assert np.allclose([hs.record()['n'], hs.record()['e']], [1.0, 2.0])
# Landed disarm keeps old home until next re-arming.
hs.update(10.0, armed=False, landed=True, pos_ned=[1.2, 2.1, 0.0], yaw=0.4, h=0.20)
assert np.allclose([hs.record()['n'], hs.record()['e']], [1.0, 2.0])
hs.update(12.0, armed=True, landed=True, pos_ned=[3.0, 4.0, 0.0], yaw=-0.5, h=0.19)
assert np.allclose([hs.record()['n'], hs.record()['e']], [3.0, 4.0]) and hs.record()['source'] == 'arming'
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, 'home.json')
    hs.save_shm(p)
    hs2 = HomeStore()
    assert hs2.load_shm(p) and np.allclose([hs2.record()['n'], hs2.record()['e']], [3.0, 4.0])

# 7. BreadcrumbTrail clearance filter, spacing, and loop pruning.
bt = BreadcrumbTrail(spacing_m=0.5, min_clearance_m=0.45, swept_radius_m=0.40)
bt.reset((0.0, 0.0))
assert not bt.record((0.6, 0.0), 0.30, clear)  # too low
assert not bt.record((0.6, 0.0), 1.0, np.full(72, 70))  # too close to obstacle (0.70 < 0.85)
assert bt.record((0.6, 0.0), 1.0, clear)
assert bt.record((1.2, 0.0), 1.0, clear)
assert bt.record((1.2, 0.6), 1.0, clear)
assert not bt.record((0.65, 0.05), 1.0, clear)  # closes loop back to (0.6, 0.0)
assert len(bt.points()) == 2  # pruned back to [(0,0), (0.6,0)]

# 8. PX4 v1.18 RthHandoverGate full handover + pilot takeover + HB loss + Land handoff.
home_rec = hs2.record()
gate = RthHandoverGate(prestream_s=2.0, ack_timeout_s=1.0, man_override_spd=1.0)
# Rejects disarmed, landed, wrong mode, SB!=mid, off-center sticks.
ok, why = gate.request_rth(0., False, False, gate.NAV_POSCTL, 'mid', home_rec, [5, 0, -1], 0., 1., True, True, [0, 0, 0, 0])
assert not ok and 'disarmed' in why
ok, why = gate.request_rth(0., True, True, gate.NAV_POSCTL, 'mid', home_rec, [5, 0, -1], 0., 0.2, True, True, [0, 0, 0, 0])
assert not ok and 'not_airborne' in why
ok, why = gate.request_rth(0., True, False, gate.NAV_AUTO_LOITER, 'mid', home_rec, [5, 0, -1], 0., 1., True, True, [0, 0, 0, 0])
assert not ok and 'not_posctl' in why
ok, why = gate.request_rth(0., True, False, gate.NAV_POSCTL, 'down', home_rec, [5, 0, -1], 0., 1., True, True, [0, 0, 0, 0])
assert not ok and 'sb_not_mid' in why
ok, why = gate.request_rth(0., True, False, gate.NAV_POSCTL, 'mid', home_rec, [5, 0, -1], 0., 1., True, True, [0.3, 0, 0, 0])
assert not ok and 'sticks_not_centered' in why

# Valid entry -> 2.0 s pre-stream -> DO_SET_MODE(1,6) -> ACK + OFFBOARD -> ACTIVE.
ok, _ = gate.request_rth(0., True, False, gate.NAV_POSCTL, 'mid', home_rec, [8, 4, -1.05], 0., 1.05, True, True, [0, 0, 0, 0])
assert ok and gate.state == 'PRESTREAM'
obs = {'t': 0.0, 'pos_ned': (8.0, 4.0, -1.05), 'vel_ned': (0., 0., 0.), 'yaw': 0.0,
       'h': 1.05, 'h_valid': True, 'bins': clear, 'bins_fresh': True, 'home': home_rec,
       'mapped': None, 'fix': None, 'fresh': True, 'pilot_override': False, 'overhead_clear': False}
cmd_sent = None
for i in range(1, 42):
    t = i * 0.05
    obs['t'] = t
    res = gate.step(t, True, False, gate.NAV_POSCTL, 'mid', [0, 0, 0, 0], obs)
    assert res['stream_active'] and res['control_mode'] == 'position'
    if res['send_cmd'] is not None:
        assert t >= 2.0 - 1e-6
        cmd_sent = res['send_cmd']
        break
assert cmd_sent == ('DO_SET_MODE', 1, 6, 0) and gate.state == 'WAIT_OFFBOARD'
# Must NOT enter ACTIVE until BOTH ACK and nav_state==OFFBOARD.
res = gate.step(2.05, True, False, gate.NAV_OFFBOARD, 'mid', [0, 0, 0, 0], obs)
assert gate.state == 'WAIT_OFFBOARD'
gate.notify_mode_ack(True)
res = gate.step(2.10, True, False, gate.NAV_OFFBOARD, 'mid', [0, 0, 0, 0], obs)
assert gate.state == 'ACTIVE'
res = gate.step(2.15, True, False, gate.NAV_OFFBOARD, 'mid', [0, 0, 0, 0], obs)
assert res['rth_out'] is not None and res['stream_active']
for k in ('mode', 'vn', 've', 'vd', 'yaw_rate', 'pn', 'pe', 'pd', 'yaw',
          'phase', 'reason', 'fallback', 'request_land', 'request_hold', 'request_rth', 'done', 'events', 'meta'):
    assert k in res['rth_out'], k
for k in ('phase', 'reason', 'fallback', 'home_dist_m', 'pad_locked', 'pad_ids', 'detour_active', 'events'):
    assert k in res['rth_out']['meta'], k

# Pilot takeover variants immediately cancel, stop streaming, and require fresh request.
for label, action in [
    ('stick_fast', lambda g: g.step(2.20, True, False, g.NAV_OFFBOARD, 'mid', [0.15, 0, 0, 0], obs)),
    ('sb_down', lambda g: g.step(2.20, True, False, g.NAV_OFFBOARD, 'down', [0, 0, 0, 0], obs)),
    ('sb_up', lambda g: g.step(2.20, True, False, g.NAV_OFFBOARD, 'up', [0, 0, 0, 0], obs)),
    ('mode_chg', lambda g: g.step(2.20, True, False, g.NAV_POSCTL, 'mid', [0, 0, 0, 0], obs)),
    ('hb_loss', lambda g: g.step(2.20, True, False, g.NAV_OFFBOARD, 'mid', [0, 0, 0, 0], obs, fc_hb_age=0.8)),
]:
    g = RthHandoverGate(prestream_s=0.1, ack_timeout_s=1.0, man_override_spd=1.0)
    g.request_rth(0., True, False, g.NAV_POSCTL, 'mid', home_rec, [8, 4, -1.05], 0., 1.05, True, True, [0, 0, 0, 0])
    g.step(0.15, True, False, g.NAV_POSCTL, 'mid', [0, 0, 0, 0], obs)
    g.notify_mode_ack(True)
    g.step(2.15, True, False, g.NAV_OFFBOARD, 'mid', [0, 0, 0, 0], obs)
    assert g.state == 'ACTIVE', label
    r_cancel = action(g)
    assert not r_cancel['stream_active'], (label, r_cancel)
    assert g.state in ('CANCELLED', 'ABORTED'), (label, g.state)
    # Subsequent tick stays stopped without a fresh request.
    r_after = g.step(2.25, True, False, g.NAV_OFFBOARD, 'mid', [0, 0, 0, 0], obs)
    assert not r_after['stream_active']

print('All RTH, pad, HomeStore, BreadcrumbTrail, dead-end, and PX4 v1.18 handover checks passed.')
