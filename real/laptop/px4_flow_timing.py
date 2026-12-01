#!/usr/bin/env python3
"""Measure the optical-flow sensor's timing against the FC gyro, from a PX4 log.

  python3 real/laptop/px4_flow_timing.py <log.ulg>

Why: PX4 removes rotation from the flow with the gyro the flow message carries, or, when the sensor
sends none (the MTF-01P sends none), with the FC gyro over [arrival - dt, arrival]. If the image lags
that gyro, part of each rotation stays in the flow and the EKF reads it as speed or height
(docs/kakute-h7-improvements.md, item 1). Over the airborne time it reports, per axis:
- the lag of pixel_flow behind the FC gyro (vehicle_angular_velocity), by best correlation;
- the lag of the delta_angle PX4 compensated with behind the FC gyro (for the MTF-01P that is the
  FC gyro window itself, ~dt/2 behind; SENS_FLOW_GDLY moves it);
- how much rotation is left after PX4-style compensation: corr (0 = none left) and leak gain
  (rad/s left per rad/s of body rate; compare sim and real with this, it ignores flow noise).
Real MTF-01P, 2026-11-25 sess113: image 36 / 38 ms, compensation gyro 6 / 8 ms, leftover 0.37 / 0.20.
The leak gain also picks up real motion that goes with rotation (tilting to accelerate): on sim
logs it reads 0.37-0.53 where ground truth gives an in-phase leak near 0
(real/laptop/px4_flow_leak_score.py separates the two on sim logs).
"""
import sys
import numpy as np
from pyulog import ULog
u = ULog(sys.argv[1]); D = {(x.name, x.multi_id): x.data for x in u.data_list}
t = lambda d: d['timestamp'] / 1e6
I = np.interp
# flow timing using timestamp_sample
of = D[('vehicle_optical_flow', 0)]
ts = of['timestamp_sample'] / 1e6; dt = of['integration_timespan_us'] / 1e6
print("flow timestamp - timestamp_sample: median %.1f ms" % (1e3 * np.median(t(of) - ts)))
av = D[('vehicle_angular_velocity', 0)]
tav = av['timestamp_sample'] / 1e6
ld = D[('vehicle_land_detected', 0)]
air = ~(I(ts, t(ld), ld['landed'].astype(float)) > 0.5)
for ax in (0, 1):
    fl = of['pixel_flow[%d]' % ax] / dt; ga = of['delta_angle[%d]' % ax] / dt
    res = []
    for L in range(-50, 151, 2):
        g = I(ts[air] - L / 1e3, tav, av['xyz[%d]' % ax])
        res.append((L, np.corrcoef(fl[air], g)[0, 1], np.corrcoef(ga[air], g)[0, 1]))
    r = np.array(res)
    i1 = np.argmax(np.abs(r[:, 1])); i2 = np.argmax(np.abs(r[:, 2]))
    print("axis %d: pixel_flow lags FC gyro by %d ms (corr %.2f); compensation gyro lags FC gyro by %d ms (corr %.2f)" % (ax, r[i1, 0], r[i1, 1], r[i2, 0], r[i2, 2]))
    # residual rotation in compensated flow
    comp = fl - ga
    g0 = I(ts[air], tav, av['xyz[%d]' % ax])
    # leak gain: rad/s of body rate left in the compensated flow per rad/s of body rate (slope of a
    # least-squares fit; unlike the correlation it does not depend on how noisy the flow is)
    leak = np.cov(comp[air], g0)[0, 1] / np.var(g0)
    print("   compensated flow vs gyro corr %.2f (0 = rotation removed), leak gain %.2f; flow rms %.2f rad/s, rotation rms %.2f" % (np.corrcoef(comp[air], g0)[0, 1], leak, np.std(comp[air]), np.std(ga[air])))
