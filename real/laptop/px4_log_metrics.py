#!/usr/bin/env python3
"""Where a PX4 flight loses performance: per-log metrics for one .ulg (Kakute H7 analysis).

  python3 -W ignore real/laptop/px4_log_metrics.py <log.ulg>

Prints, over the airborne time: takeoff delay, per-IMU vibration / clipping / mean accel, gyro FFT
peaks, which EKF instance was primary, EKF vz against the rangefinder's rate, baro drift,
rangefinder steps, flow rate / quality / timing / fusion, rate and angle tracking, motor split and
torque trim, hover thrust, battery and CPU. Numbers for 2026-11-25 are in
docs/journal/2026-11_kakute-h7-px4.md. Lags here use logged rates (~100 Hz), so treat control lags
as +/-10 ms; px4_flow_timing.py is the finer flow measurement.
"""
import sys
import numpy as np
from pyulog import ULog

f = sys.argv[1]
u = ULog(f)
T = {}
for x in u.data_list:
    T[(x.name, x.multi_id)] = x.data

def g(name, i=0):
    return T.get((name, i))

def t(d):
    return d['timestamp'] / 1e6

st = g('vehicle_status')
land = g('vehicle_land_detected')
# airborne window: landed == False
lt = t(land); lv = land['landed'].astype(bool)
air = []
for k in range(len(lt)):
    if not lv[k]:
        t1 = lt[k + 1] if k + 1 < len(lt) else u.last_timestamp / 1e6
        if air and abs(air[-1][1] - lt[k]) < 1e-6:
            air[-1] = (air[-1][0], t1)
        else:
            air.append((lt[k], t1))
def inair(tt, margin=2.0):
    m = np.zeros(len(tt), bool)
    for a, b in air:
        m |= (tt > a + margin) & (tt < b - margin)
    return m
air_s = sum(b - a for a, b in air)
print("=== %s  airborne %.1f s" % (f.split('/')[-1], air_s))

# ---------- takeoff
arm = st['arming_state'] == 2
ta = t(st)[np.argmax(arm)] if arm.any() else None
mcs = g('manual_control_setpoint')
if air and ta is not None:
    tm = t(mcs); thr = mcs['throttle']
    k = (tm > ta) & (tm < air[0][0])
    up = tm[k & (thr > 0.15)]
    t_up = up[0] if len(up) else np.nan
    print("TAKEOFF: arm->takeoff %.1f s, first stick>+0.15 -> takeoff %.2f s, max stick before %.2f" % (
        air[0][0] - ta, air[0][0] - t_up, thr[k].max() if k.any() else np.nan))

# ---------- IMU vibration per instance
print("IMU:")
for i in (0, 1):
    s = g('vehicle_imu_status', i)
    if s is None:
        continue
    m = inair(t(s))
    vz = g('vehicle_imu', i)
    mz = inair(t(vz))
    dv = vz['delta_velocity[2]'] / (vz['delta_velocity_dt'] / 1e6)
    dvx = vz['delta_velocity[0]'] / (vz['delta_velocity_dt'] / 1e6)
    clip = [s['accel_clipping[%d]' % a][-1] for a in range(3)]
    print("  imu%d acc %d gyr %d raw %.0f/%.0f Hz | vib acc %.2f gyro %.4f coning %.5f | var_acc z %.2f | 200Hz az mean %.3f std %.3f ax std %.3f | clip %s | temp %.1f C" % (
        i, s['accel_device_id'][0], s['gyro_device_id'][0], np.median(s['accel_raw_rate_hz']), np.median(s['gyro_raw_rate_hz']),
        np.median(s['accel_vibration_metric'][m]), np.median(s['gyro_vibration_metric'][m]),
        np.median(s['delta_angle_coning_metric'][m]), np.median(s['var_accel[2]'][m]),
        dv[mz].mean(), dv[mz].std(), dvx[mz].std(), clip, np.median(s['temperature_accel'])))
ssi = g('sensors_status_imu')
if ssi is not None:
    m = inair(t(ssi))
    print("  inconsistency in air: acc0 %.3f acc1 %.3f m/s2 | gyro0 %.4f gyro1 %.4f rad/s (max %.4f / %.4f)" % (
        np.median(ssi['accel_inconsistency_m_s_s[0]'][m]), np.median(ssi['accel_inconsistency_m_s_s[1]'][m]),
        np.median(ssi['gyro_inconsistency_rad_s[0]'][m]), np.median(ssi['gyro_inconsistency_rad_s[1]'][m]),
        ssi['gyro_inconsistency_rad_s[0]'][m].max(), ssi['gyro_inconsistency_rad_s[1]'][m].max()))
fft = g('sensor_gyro_fft')
if fft is not None:
    m = inair(t(fft))
    for ax in 'xyz':
        pk = [np.nanmedian(np.where(fft['peak_frequencies_%s[%d]' % (ax, j)][m] > 0, fft['peak_frequencies_%s[%d]' % (ax, j)][m], np.nan)) for j in range(3)]
        print("  fft %s peaks %s Hz" % (ax, " ".join("%.0f" % p for p in pk)))

# ---------- EKF instances: vz bias vs rangefinder
print("EKF:")
sel = g('estimator_selector_status')
if sel is not None:
    print("  primary instance(s): %s, changes %d" % (sorted(set(sel['primary_instance'].tolist())), int(np.sum(np.diff(sel['primary_instance']) != 0))))
ds = g('distance_sensor')
tds = t(ds); dd = ds['current_distance']
lp = g('vehicle_local_position')
tl = t(lp); m = inair(tl)
# rangefinder derivative (smoothed 0.5 s) vs EKF vz
from numpy import interp
dr = interp(tl, tds, dd)
w = 25
k = np.ones(w) / w
drs = np.convolve(dr, k, mode='same')
vr = -np.gradient(drs, tl)  # NED: up = negative vz; rng increasing => vz negative
print("  primary EKF vz - (-d rng/dt): mean %.3f m/s, |vz| p95 %.3f, dist_bottom vs rng mean %.3f" % (
    np.mean((lp['vz'] - vr)[m]), np.percentile(np.abs(lp['vz'][m]), 95), np.mean((lp['dist_bottom'] - dr)[m])))
for i in (0, 1):
    b = g('estimator_sensor_bias', i)
    if b is None:
        continue
    mb = inair(t(b))
    print("  ekf%d accel dev %d bias [%.3f %.3f %.3f] gyro bias z %.4f" % (i, b['accel_device_id'][0],
          np.median(b['accel_bias[0]'][mb]), np.median(b['accel_bias[1]'][mb]), np.median(b['accel_bias[2]'][mb]),
          np.median(b['gyro_bias[2]'][mb])))
for i in (0, 1):
    e = g('estimator_status', i)
    if e is None:
        continue
    me = inair(t(e))
    print("  ekf%d test ratios med: vel %.2f hgt %.2f hagl %.2f flow? | pos_horiz_accuracy?" % (i,
          np.median(e['vel_test_ratio'][me]), np.median(e['hgt_test_ratio'][me]), np.median(e['hagl_test_ratio'][me])))
ad = g('vehicle_air_data')
ta_ = t(ad); m2 = inair(ta_)
alt = ad['baro_alt_meter']
rr = interp(ta_, tds, dd)
print("  baro - rng (in air): drift over flight %.2f m, std %.2f m" % (
    (alt[m2] - rr[m2])[-50:].mean() - (alt[m2] - rr[m2])[:50].mean(), np.std(alt[m2] - rr[m2])))

# ---------- rangefinder
m3 = inair(tds)
rate = 1 / np.median(np.diff(tds))
jump = np.abs(np.diff(dd[m3]))
print("RNG: %.0f Hz, quality med %d, jumps >0.10 m: %d, >0.25 m: %d, max %.2f m" % (
    rate, np.median(ds['signal_quality'][m3]), np.sum(jump > 0.10), np.sum(jump > 0.25), dd[m3].max()))

# ---------- optical flow
of = g('vehicle_optical_flow')
to = t(of); mo = inair(to)
dt_of = of['integration_timespan_us'] / 1e6
print("FLOW: %.1f Hz, integ %.1f ms, quality med %d, sensor delta_angle nonzero %.0f%%" % (
    1 / np.median(np.diff(to)), np.median(dt_of) * 1e3, np.median(of['quality'][mo]),
    100 * np.mean(np.abs(of['delta_angle[0]'][mo]) + np.abs(of['delta_angle[1]'][mo]) > 0)))
# lag between flow rotation part and gyro: raw pixel rate vs body rate
av = g('vehicle_angular_velocity')
tav = t(av)
fx = of['pixel_flow[0]'] / dt_of
fy = of['pixel_flow[1]'] / dt_of
gx = of['delta_angle[0]'] / dt_of
gy = of['delta_angle[1]'] / dt_of
def lag(a, ta_, b_fun, rng_ms=np.arange(-100, 301, 5)):
    best = None
    for L in rng_ms:
        bb = b_fun(ta_ - L / 1000.0)
        c = np.corrcoef(a, bb)[0, 1]
        if best is None or abs(c) > abs(best[1]):
            best = (L, c)
    return best
for name, fl, axis in (("flow_x vs gyro_x", fx, 0), ("flow_y vs gyro_y", fy, 1)):
    gyr = lambda tq, a=axis: interp(tq, tav, av['xyz[%d]' % a])
    L, c = lag(fl[mo], to[mo], gyr)
    print("  %s: best lag %+d ms (flow later), corr %.2f" % (name, L, c))
    gl = lag(gx[mo] if axis == 0 else gy[mo], to[mo], gyr)
    print("     flow-msg delta_angle vs FC gyro: lag %+d ms corr %.2f" % gl)
aof = g('estimator_aid_src_optical_flow')
if aof is not None:
    ma = inair(t(aof))
    print("  EKF flow fused %.1f%%, rejected %.1f%%, test ratio med %.2f / %.2f, innov std %.3f / %.3f rad/s" % (
        100 * aof['fused'][ma].mean(), 100 * aof['innovation_rejected'][ma].mean(),
        np.median(aof['test_ratio[0]'][ma]), np.median(aof['test_ratio[1]'][ma]),
        np.std(aof['innovation[0]'][ma]), np.std(aof['innovation[1]'][ma])))
    # what delay fits best: correlate innovation with acceleration? (skip)
fv = g('vehicle_optical_flow_vel')
if fv is not None:
    mv = inair(t(fv))
    vx = interp(t(fv), tl, lp['vx']); vy = interp(t(fv), tl, lp['vy'])
    # flow vel in NE frame vs EKF vel: lag
    fvn = fv['vel_ne[0]']; fve = fv['vel_ne[1]']
    Ln = lag(fvn[mv], t(fv)[mv], lambda tq: interp(tq, tl, lp['vx']), np.arange(-300, 301, 10))
    sc = np.polyfit(interp(t(fv)[mv] - Ln[0] / 1000.0, tl, lp['vx']), fvn[mv], 1)[0]
    print("  flow vel_ne N vs EKF vx: lag %+d ms corr %.2f, scale %.2f" % (Ln[0], Ln[1], sc))

# ---------- control loop
print("CONTROL:")
rs = g('vehicle_rates_setpoint'); trs = t(rs); mr = inair(trs)
for ax, nm in ((0, 'roll'), (1, 'pitch'), (2, 'yaw')):
    sp = rs[nm][mr]
    L, c = lag(sp, trs[mr], lambda tq, a=ax: interp(tq, tav, av['xyz[%d]' % a]), np.arange(-20, 151, 2))
    err = sp - interp(trs[mr], tav, av['xyz[%d]' % ax])
    print("  rate %s: track lag %d ms corr %.2f, err rms %.3f rad/s" % (nm, -L, c, np.sqrt(np.mean(err ** 2))))
att = g('vehicle_attitude'); asp = g('vehicle_attitude_setpoint')
def eul(q0, q1, q2, q3):
    r = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
    p = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
    return r, p
ra, pa = eul(*[att['q[%d]' % i] for i in range(4)])
rd, pd = eul(*[asp['q_d[%d]' % i] for i in range(4)])
tat = t(att); tsp = t(asp); ms = inair(tsp)
for nm, a, d in (("roll", ra, rd), ("pitch", pa, pd)):
    L, c = lag(d[ms], tsp[ms], lambda tq, a=a: interp(tq, tat, a), np.arange(-20, 401, 5))
    print("  angle %s: lag %d ms corr %.2f, actual std %.2f deg" % (nm, -L, c, np.degrees(np.std(interp(tsp[ms], tat, a)))))
mot = g('actuator_motors'); mm = inair(t(mot))
mvals = [mot['control[%d]' % i][mm] for i in range(4)]
print("  motors mean %s, p99 %s, max %s" % (np.round([v.mean() for v in mvals], 3), np.round([np.percentile(v, 99) for v in mvals], 3), np.round([v.max() for v in mvals], 3)))
ts = g('vehicle_torque_setpoint'); mt = inair(t(ts))
print("  torque sp mean xyz %s (trim the controller is holding)" % np.round([ts['xyz[%d]' % i][mt].mean() for i in range(3)], 4))
cas = g('control_allocator_status'); mc = inair(t(cas))
print("  torque not achieved %.1f%% of time" % (100 * (1 - cas['torque_setpoint_achieved'][mc].mean())))
ht = g('hover_thrust_estimate')
if ht is not None:
    mh = inair(t(ht))
    print("  hover thrust est %.3f -> %.3f (valid %.0f%%)" % (ht['hover_thrust'][mh][0], ht['hover_thrust'][mh][-1], 100 * ht['valid'][mh].mean()))
bat = g('battery_status')
mb = inair(t(bat))
print("  battery %.2f -> %.2f V, current med %.1f A" % (bat['voltage_v'][mb][0], bat['voltage_v'][mb][-1], np.median(bat['current_a'][mb])))
cpu = g('cpuload'); mcpu = inair(t(cpu))
print("CPU: load med %.1f%% max %.1f%%, ram %.0f%%" % (100 * np.median(cpu['load'][mcpu]), 100 * cpu['load'][mcpu].max(), 100 * np.median(cpu['ram_usage'][mcpu])))
et = g('ekf2_timestamps')
sc = g('sensor_combined')
print("  sensor_combined %.0f Hz, ang vel %.0f Hz, rates_sp %.0f Hz, local_pos %.0f Hz" % (
    1 / np.median(np.diff(t(sc))), 1 / np.median(np.diff(tav)), 1 / np.median(np.diff(trs)), 1 / np.median(np.diff(tl))))
