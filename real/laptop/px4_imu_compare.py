#!/usr/bin/env python3
"""Is the onboard ICM42688P as good as the external BMI088 once filtered? Per PX4 log.
  python3 -W ignore real/laptop/px4_imu_compare.py <log.ulg> [more.ulg ...]
Why: on the Kakute H7 the ICM42688P (instance 0, on the FC) shakes ~10x more than the BMI088
(instance 1, external, I2C). In sess138 (2026-11-28) the drone flew differently on each one
(docs/journal/2026-11_kakute-h7-px4.md). A filter only removes noise; it cannot remove a
bias. So the test is: low-pass both IMUs harder and harder and see whether the ICM - BMI088 gap
falls towards 0 (noise, a filter fixes it) or levels off (bias, it does not).
Uses vehicle_imu 0/1 (5 / 10 ms integrals of each IMU, logged at only 10 Hz), so the filters here
are block means of 0.2-10 s; fast noise and lag need raw topics, which these logs don't have.
Prints, for each log:
  1. Window test: rms of (ICM - BMI088) accel and gyro after block means of 0.2 ... 10 s, in the air.
     Pure noise falls ~1/sqrt(window); a bias stays flat.
  2. Flight-mean test: a flight starts and ends at rest, so the mean specific force over the
     airborne time, rotated to NED with vehicle_attitude, must be (0, 0, -g) for a perfect IMU
     (g from the same IMU on the ground before take-off). Prints each IMU's leftover. Vertical is
     the solid number: an IMU that reads light in flight (vibration rectification) biases EKF vz,
     and a 2-3 deg tilt changes it by < 0.1 %. Horizontal mixes tilt and bias against the EKF's
     attitude; it is clean only for the IMU the EKF ran on.
  3. Ground vs air mean (body frame) per IMU and the ICM - BMI088 difference: a difference that
     is the same on the ground is mounting angle or calibration; one that appears only in the
     air comes from vibration.
  4. ICM - BMI088 gyro mean on the ground and in the air (mrad/s): an air-only gap is a gyro bias
     from vibration (a 2.5 deg mount angle also leaks ~4 % of the yaw rate into x/y).
"""
import sys
import numpy as np
from pyulog import ULog


def q2R(q):
    w, x, y, z = q.T
    R = np.empty((len(w), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def analyse(path):
    u = ULog(path, ['vehicle_imu', 'vehicle_land_detected', 'vehicle_attitude', 'estimator_selector_status'])
    t0 = int(u.start_timestamp)
    D = {(x.name, x.multi_id): x.data for x in u.data_list}
    rt = lambda d, k='timestamp': (d[k].astype(np.int64) - t0) / 1e6
    ld = D[('vehicle_land_detected', 0)]
    tl = rt(ld); air_i = np.nonzero(ld['landed'] == 0)[0]
    if len(air_i) == 0:
        print('==', path.split('/')[-1], ': never airborne'); return
    t_to, t_ld = tl[air_i[0]], tl[air_i[-1]]
    sel = D.get(('estimator_selector_status', 0))
    prim = np.unique(sel['primary_instance']) if sel is not None else '?'
    print('== %s  airborne %.1f s (%.1f-%.1f), EKF primary %s' % (path.split('/')[-1], t_ld - t_to, t_to, t_ld, prim))

    # each IMU's samples: accel (m/s2) and gyro (rad/s) means over their integration window
    imu = {}
    for i in (0, 1):
        v = D.get(('vehicle_imu', i))
        if v is None:
            print('   vehicle_imu %d missing' % i); return
        ts = rt(v, 'timestamp_sample')
        acc = np.c_[[v['delta_velocity[%d]' % k] for k in range(3)]].T / (v['delta_velocity_dt'][:, None] / 1e6)
        gyr = np.c_[[v['delta_angle[%d]' % k] for k in range(3)]].T / (v['delta_angle_dt'][:, None] / 1e6)
        imu[i] = (ts, acc, gyr, int(v['accel_device_id'][0]))
    # common 10 Hz grid in the air (minus 2 s each end); each IMU's sample-and-hold value on it
    g = np.arange(t_to + 2, t_ld - 2, 0.1)
    gg = np.arange(max(0.5, t_to - 8), t_to - 0.5, 0.1)  # ground, before take-off

    def on(grid, i, which):
        ts, acc, gyr, _ = imu[i]
        x = acc if which == 'a' else gyr
        return np.c_[[np.interp(grid, ts, x[:, k]) for k in range(3)]].T

    A0, A1, G0, G1 = on(g, 0, 'a'), on(g, 1, 'a'), on(g, 0, 'g'), on(g, 1, 'g')
    print('   instance 0 = %d (ICM42688P), instance 1 = %d (BMI088)' % (imu[0][3], imu[1][3]))

    # 1. window test
    print('   1. rms of ICM - BMI088 after a block mean of W s (air). noise falls ~1/sqrt(W), bias stays')
    print('      W s     accel x / y / z m/s2         gyro x / y / z mrad/s')
    for W in (0.2, 0.5, 1, 2, 5, 10):
        n = int(round(W / 0.1)); m = (len(g) // n) * n
        if m < 2 * n:
            continue
        blk = lambda X: X[:m].reshape(-1, n, 3).mean(1)
        da = blk(A0) - blk(A1); dg = (blk(G0) - blk(G1)) * 1e3
        ra = np.sqrt((da ** 2).mean(0)); rg = np.sqrt((dg ** 2).mean(0))
        print('      %4.1f   %.3f / %.3f / %.3f   (mean %+.3f %+.3f %+.3f)   %5.1f / %5.1f / %5.1f'
              % (W, ra[0], ra[1], ra[2], *da.mean(0), rg[0], rg[1], rg[2]))

    # 2. flight-mean test in NED: mean(R * f) over the whole airborne time should be (0, 0, -g)
    at = D[('vehicle_attitude', 0)]; ta = rt(at)
    print('   2. mean specific force over the flight in NED (should be 0, 0, -g; g from the same IMU on the ground)')
    for i, name in ((0, 'ICM42688P'), (1, 'BMI088')):
        ts, acc, _, _ = imu[i]
        w = (ts >= t_to) & (ts <= t_ld)
        q = np.c_[[np.interp(ts[w], ta, at['q[%d]' % k]) for k in range(4)]].T
        q /= np.linalg.norm(q, axis=1)[:, None]
        fn = np.einsum('nij,nj->ni', q2R(q), acc[w]).mean(0)
        wg = (ts > gg[0]) & (ts < gg[-1])
        g_gnd = np.linalg.norm(acc[wg].mean(0)) if wg.sum() > 5 else 9.80
        e = fn - np.array([0, 0, -g_gnd])
        print('      %-9s N %+.3f E %+.3f D %+.3f m/s2 (horizontal %.3f = %.2f deg, tilt or bias; vertical %+.3f = %s)'
              % (name, e[0], e[1], e[2], np.hypot(e[0], e[1]), np.degrees(np.hypot(e[0], e[1]) / g_gnd), e[2],
                 'reads light' if e[2] > 0 else 'reads heavy'))

    # 3. ground vs air body-frame means
    print('   3. body-frame means           ground x / y / z              air x / y / z  (m/s2)')
    a0g, a1g = on(gg, 0, 'a').mean(0), on(gg, 1, 'a').mean(0)
    a0a, a1a = A0.mean(0), A1.mean(0)
    print('      ICM42688P        %+.3f %+.3f %+.3f        %+.3f %+.3f %+.3f' % (*a0g, *a0a))
    print('      BMI088           %+.3f %+.3f %+.3f        %+.3f %+.3f %+.3f' % (*a1g, *a1a))
    d_g, d_a = a0g - a1g, a0a - a1a
    print('      ICM - BMI088     %+.3f %+.3f %+.3f        %+.3f %+.3f %+.3f' % (*d_g, *d_a))
    print('      -> same on ground and in air = mount / calibration (x %.2f deg, y %.2f deg); air-only part z %+.3f m/s2'
          % (np.degrees(d_g[0] / 9.8), np.degrees(d_g[1] / 9.8), d_a[2] - d_g[2]))

    # 4. gyro gap between the chips, ground vs air
    dgg = (on(gg, 0, 'g') - on(gg, 1, 'g')).mean(0) * 1e3
    dga = (G0 - G1).mean(0) * 1e3
    print('   4. gyro ICM - BMI088 mean (mrad/s): ground %+.2f %+.2f %+.2f | air %+.2f %+.2f %+.2f'
          % (*dgg, *dga))


if __name__ == '__main__':
    for f in sys.argv[1:]:
        analyse(f)
