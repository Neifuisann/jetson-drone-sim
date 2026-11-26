#!/usr/bin/env python3
"""Check the altitude lock, ceiling and auto land of a PX4 Position/Altitude-mode flight.

  python3 -W ignore real/laptop/px4_alt_lock_check.py <log.ulg> [MAN_DEADZONE, default 0.14]

Finds stretches > 2 s with the throttle stick inside the deadzone (the lock band) in ALTCTL or
POSCTL and prints dist_bottom drift (slope) and spread there, the time above the 1.50 / 1.75 m
ceilings, the auto-land duration and touchdown speed, and EKF instance switches. Flight 6
(2026-11-25 sess113): 37 s hold at +0.002 m/s.
"""
import sys, numpy as np
from pyulog import ULog
u = ULog(sys.argv[1]); D = {(x.name, x.multi_id): x.data for x in u.data_list}
t = lambda d: d['timestamp'] / 1e6
t0 = u.start_timestamp / 1e6
mcs = D[('manual_control_setpoint', 0)]; lp = D[('vehicle_local_position', 0)]; st = D[('vehicle_status', 0)]
ld = D[('vehicle_land_detected', 0)]
tl = t(lp); thr = np.interp(tl, t(mcs), mcs['throttle'])
nav = np.interp(tl, t(st), st['nav_state']).round()
landed = np.interp(tl, t(ld), ld['landed'].astype(float)) > 0.5
db = lp['dist_bottom']; z = lp['z']
dz = float(sys.argv[2]) if len(sys.argv) > 2 else 0.14
lock = (np.abs(thr) < dz) & np.isin(nav, (1, 2)) & ~landed
# segments
segs = []; i = 0
while i < len(lock):
    if lock[i]:
        j = i
        while j + 1 < len(lock) and lock[j + 1]: j += 1
        if tl[j] - tl[i] > 2.0: segs.append((i, j))
        i = j + 1
    else: i += 1
tot = sum(tl[j] - tl[i] for i, j in segs)
airt = np.sum(np.diff(tl)[~landed[:-1]])
print("%s: in lock band %.1f s of %.1f s airborne (%.0f%%), %d segments >2 s" % (sys.argv[1][-22:], tot, airt, 100 * tot / airt, len(segs)))
for i, j in segs:
    d = db[i:j + 1]; zz = -z[i:j + 1]
    sl = np.polyfit(tl[i:j + 1], d, 1)[0]
    print("  t %5.1f-%5.1f s  dist_bottom %.2f->%.2f (pp %.2f, slope %+.3f m/s) | ekf alt pp %.2f | mode %d" % (
        tl[i] - t0, tl[j] - t0, d[0], d[-1], np.ptp(d), sl, np.ptp(zz), nav[i]))
print("  max dist_bottom %.2f m, time >1.50 %.1f s, >1.75 %.1f s" % (db[~landed].max(), np.sum(np.diff(tl)[(db[:-1] > 1.5) & ~landed[:-1]]), np.sum(np.diff(tl)[(db[:-1] > 1.75) & ~landed[:-1]])))
# land phase
la = np.isin(nav, (18,)) & ~landed
if la.any():
    k = np.where(la)[0]
    print("  auto land: %.1f s from %.2f m, final 1 s vz %.2f m/s" % (tl[k[-1]] - tl[k[0]], db[k[0]], np.median(lp['vz'][k[-1] - 19:k[-1] + 1])))
sel = D.get(('estimator_selector_status', 0))
if sel is not None:
    ch = np.where(np.diff(sel['primary_instance']) != 0)[0]
    for c in ch: print("  EKF primary %d->%d at %.1f s (landed=%s)" % (sel['primary_instance'][c], sel['primary_instance'][c + 1], t(sel)[c + 1] - t0, landed[np.searchsorted(tl, t(sel)[c + 1]) - 1]))
