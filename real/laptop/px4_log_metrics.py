#!/usr/bin/env python3
"""Where a PX4 flight loses performance: per-log metrics for one .ulg (Kakute H7 analysis).

  python3 -W ignore real/laptop/px4_log_metrics.py <log.ulg>

Prints, over the airborne time (or whole log if never airborne): takeoff delay, per-IMU
vibration / clipping / mean accel, gyro FFT peaks, EKF instance / resets / vz vs rangefinder /
baro drift, EV / VIO rate, gaps, and aid_src fusion, obstacle_distance rate and gaps,
rangefinder steps, flow rate / quality / timing / fusion, rate and angle tracking, motor split
and torque trim, hover thrust, ESC telemetry with AM32 EDT voltage-vs-FC-voltage drift check,
battery, CPU (med/p95/max), and SD log dropouts. Numbers for 2026-11-25 are in
docs/journal/2026-11_kakute-h7-px4.md and 2026-12-14..15 in docs/journal/2026-12_kakute-h7-px4.md.
Lags here use logged rates (~100 Hz), so treat control lags as +/-10 ms; px4_flow_timing.py is
the finer flow measurement.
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
air = []
if land is not None:
    lt = t(land); lv = land['landed'].astype(bool)
    for k in range(len(lt)):
        if not lv[k]:
            t1 = lt[k + 1] if k + 1 < len(lt) else u.last_timestamp / 1e6
            if air and abs(air[-1][1] - lt[k]) < 1e-6:
                air[-1] = (air[-1][0], t1)
            else:
                air.append((lt[k], t1))

def inair(tt, margin=2.0):
    if not air:
        return np.ones(len(tt), bool)
    m = np.zeros(len(tt), bool)
    for a, b in air:
        if b - a > 2.0 * margin:
            m |= (tt > a + margin) & (tt < b - margin)
        else:
            m |= (tt >= a) & (tt <= b)
    return m

air_s = sum(b - a for a, b in air)
dur_s = (u.last_timestamp - u.start_timestamp) / 1e6
drop_n = len(u.dropouts)
drop_ms = sum(d.duration for d in u.dropouts)
print("=== %s  dur %.1f s  airborne %.1f s  dropouts %d (%d ms)" % (
    f.split('/')[-1], dur_s, air_s, drop_n, drop_ms))
if not air:
    print("NOTE: never airborne (disarmed/bench log); metrics below cover whole log.")

# ---------- takeoff
if st is not None:
    arm = st['arming_state'] == 2
    ta = t(st)[np.argmax(arm)] if arm.any() else None
else:
    ta = None
mcs = g('manual_control_setpoint')
if air and ta is not None and mcs is not None:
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
    if not m.any():
        continue
    vz = g('vehicle_imu', i)
    if vz is not None:
        mz = inair(t(vz))
        dt_v = np.where(vz['delta_velocity_dt'] > 0, vz['delta_velocity_dt'] / 1e6, np.nan)
        dv = vz['delta_velocity[2]'] / dt_v
        dvx = vz['delta_velocity[0]'] / dt_v
        az_mean = float(np.nanmean(dv[mz])) if mz.any() else np.nan
        az_std = float(np.nanstd(dv[mz])) if mz.any() else np.nan
        ax_std = float(np.nanstd(dvx[mz])) if mz.any() else np.nan
    else:
        az_mean = az_std = ax_std = np.nan
    clip = [int(s['accel_clipping[%d]' % a][-1]) for a in range(3)]
    print("  imu%d acc %d gyr %d raw %.0f/%.0f Hz | vib acc %.2f gyro %.4f coning %.5f | var_acc z %.2f | 200Hz az mean %.3f std %.3f ax std %.3f | clip %s | temp %.1f C" % (
        i, s['accel_device_id'][0], s['gyro_device_id'][0], np.median(s['accel_raw_rate_hz']), np.median(s['gyro_raw_rate_hz']),
        np.median(s['accel_vibration_metric'][m]), np.median(s['gyro_vibration_metric'][m]),
        np.median(s['delta_angle_coning_metric'][m]), np.median(s['var_accel[2]'][m]),
        az_mean, az_std, ax_std, clip, np.median(s['temperature_accel'])))
ssi = g('sensors_status_imu')
if ssi is not None:
    m = inair(t(ssi))
    if m.any():
        print("  inconsistency in air: acc0 %.3f acc1 %.3f m/s2 | gyro0 %.4f gyro1 %.4f rad/s (max %.4f / %.4f)" % (
            np.median(ssi['accel_inconsistency_m_s_s[0]'][m]), np.median(ssi['accel_inconsistency_m_s_s[1]'][m]),
            np.median(ssi['gyro_inconsistency_rad_s[0]'][m]), np.median(ssi['gyro_inconsistency_rad_s[1]'][m]),
            ssi['gyro_inconsistency_rad_s[0]'][m].max(), ssi['gyro_inconsistency_rad_s[1]'][m].max()))
fft = g('sensor_gyro_fft')
if fft is not None:
    m = inair(t(fft))
    if m.any():
        for ax in 'xyz':
            pk = [np.nanmedian(np.where(fft['peak_frequencies_%s[%d]' % (ax, j)][m] > 0, fft['peak_frequencies_%s[%d]' % (ax, j)][m], np.nan)) for j in range(3)]
            print("  fft %s peaks %s Hz" % (ax, " ".join("%.0f" % p if np.isfinite(p) else "-" for p in pk)))

# ---------- EKF instances: vz bias vs rangefinder + resets
print("EKF:")
sel = g('estimator_selector_status')
if sel is not None:
    print("  primary instance(s): %s, changes %d" % (sorted(set(sel['primary_instance'].tolist())), int(np.sum(np.diff(sel['primary_instance']) != 0))))
from numpy import interp
ds = g('distance_sensor')
lp = g('vehicle_local_position')
tl = t(lp) if lp is not None else np.array([])
m = inair(tl) if lp is not None else np.array([], bool)
if lp is not None and m.any():
    if ds is not None and len(ds['timestamp']) > 2:
        tds = t(ds); dd = ds['current_distance']
        dr = interp(tl, tds, dd)
        w = 25
        k = np.ones(w) / w
        drs = np.convolve(dr, k, mode='same')
        vr = -np.gradient(drs, tl)  # NED: up = negative vz; rng increasing => vz negative
        print("  primary EKF vz - (-d rng/dt): mean %.3f m/s, |vz| p95 %.3f, |dist_bottom-rng| med %.3f p95 %.3f m" % (
            np.mean((lp['vz'] - vr)[m]), np.percentile(np.abs(lp['vz'][m]), 95),
            np.median(np.abs((lp['dist_bottom'] - dr)[m])), np.percentile(np.abs((lp['dist_bottom'] - dr)[m]), 95)))
    # Airborne EKF resets (full airborne window without 2 s margin)
    m_full = inair(tl, margin=0.0)
    idx = np.where(m_full)[0]
    if len(idx) > 1:
        rst_parts = []
        rst_events = []
        for cnt_k, label, delta_fn in (
            ('xy_reset_counter', 'xy', lambda k: "%.2fm" % np.hypot(lp['delta_xy[0]'][k], lp['delta_xy[1]'][k])),
            ('vxy_reset_counter', 'vxy', lambda k: "%.2fm/s" % np.hypot(lp['delta_vxy[0]'][k], lp['delta_vxy[1]'][k])),
            ('z_reset_counter', 'z', lambda k: "%+.2fm" % lp['delta_z'][k]),
            ('vz_reset_counter', 'vz', lambda k: "%+.2fm/s" % lp['delta_vz'][k]),
            ('heading_reset_counter', 'hdg', lambda k: "%+.1fdeg" % np.degrees(lp['delta_heading'][k])),
        ):
            if cnt_k not in lp:
                continue
            c = lp[cnt_k][idx]
            steps = np.where(np.diff(c) != 0)[0]
            rst_parts.append("%s=%d" % (label, len(steps)))
            for s_i in steps[:6]:
                kk = idx[s_i + 1]
                rst_events.append("%s@%.1fs(%s)" % (label, tl[kk], delta_fn(kk)))
        print("  resets (%s): %s%s" % (
            "air" if air else "all", " ".join(rst_parts),
            (" | " + ", ".join(rst_events)) if rst_events else ""))
for i in (0, 1):
    b = g('estimator_sensor_bias', i)
    if b is None:
        continue
    mb = inair(t(b))
    if not mb.any():
        continue
    print("  ekf%d accel dev %d bias [%.3f %.3f %.3f] gyro bias z %.4f" % (i, b['accel_device_id'][0],
          np.median(b['accel_bias[0]'][mb]), np.median(b['accel_bias[1]'][mb]), np.median(b['accel_bias[2]'][mb]),
          np.median(b['gyro_bias[2]'][mb])))
for i in (0, 1):
    e = g('estimator_status', i)
    if e is None:
        continue
    me = inair(t(e))
    if not me.any():
        continue
    print("  ekf%d test ratios med: vel %.2f hgt %.2f hagl %.2f" % (i,
          np.median(e['vel_test_ratio'][me]), np.median(e['hgt_test_ratio'][me]), np.median(e['hagl_test_ratio'][me])))
ad = g('vehicle_air_data')
if ad is not None and ds is not None and len(ds['timestamp']) > 2:
    ta_ = t(ad); m2 = inair(ta_)
    if m2.sum() >= 10:
        alt = ad['baro_alt_meter']
        rr = interp(ta_, t(ds), ds['current_distance'])
        n_end = min(50, int(m2.sum()))
        print("  baro - rng (in air): drift over flight %.2f m, std %.2f m" % (
            (alt[m2] - rr[m2])[-n_end:].mean() - (alt[m2] - rr[m2])[:n_end].mean(), np.std(alt[m2] - rr[m2])))

# ---------- EV / VIO & Obstacles
ev = g('vehicle_visual_odometry')
if ev is not None:
    tev = t(ev); mev = inair(tev, margin=0.0)
    if mev.sum() > 2:
        t_sub = tev[mev]
        dt_ev = np.diff(t_sub)
        pos_nan = np.isnan(ev['position[0]'][mev]) | np.isnan(ev['position[1]'][mev])
        vel_nan = np.isnan(ev['velocity[0]'][mev]) | np.isnan(ev['velocity[1]'][mev])
        g200 = int(np.sum(dt_ev > 0.20))
        g400 = int(np.sum(dt_ev > 0.40))
        mi = int(np.argmax(dt_ev))
        print("EV/VIO: %.1f Hz, gaps >200ms: %d, >400ms: %d, max %.0f ms (@%.1fs), pos_NaN %.1f%%, vel_NaN %.1f%%" % (
            1.0 / max(np.median(dt_ev), 1e-6), g200, g400, 1e3 * dt_ev[mi], t_sub[mi],
            100.0 * pos_nan.mean(), 100.0 * vel_nan.mean()))
    for aid_name, short in (
        ('estimator_aid_src_ev_pos', 'ev_pos'),
        ('estimator_aid_src_ev_vel', 'ev_vel'),
        ('estimator_aid_src_ev_yaw', 'ev_yaw'),
    ):
        a = g(aid_name)
        if a is None:
            continue
        ma = inair(t(a), margin=0.0)
        if not ma.any():
            continue
        if 'innovation[0]' in a and 'innovation[1]' in a:
            inn = np.hypot(a['innovation[0]'][ma], a['innovation[1]'][ma])
            tr = np.maximum(a['test_ratio[0]'][ma], a['test_ratio[1]'][ma])
        elif 'innovation' in a:
            inn = np.abs(a['innovation'][ma])
            tr = a['test_ratio'][ma]
        else:
            continue
        fin = np.isfinite(inn)
        p95_i = float(np.percentile(inn[fin], 95)) if fin.any() else np.nan
        tr_fin = tr[np.isfinite(tr)]
        max_tr = float(np.max(tr_fin)) if len(tr_fin) else np.nan
        print("  %s: fused %.1f%%, rej %.1f%%, |innov| p95 %.3f, test_ratio max %.2f" % (
            short, 100.0 * a['fused'][ma].mean(), 100.0 * a['innovation_rejected'][ma].mean(),
            p95_i, max_tr))

obs = g('obstacle_distance')
if obs is not None:
    tobs = t(obs); mobs = inair(tobs, margin=0.0)
    if mobs.sum() > 2:
        t_o = tobs[mobs]
        dt_o = np.diff(t_o)
        # minimum valid distance across 72 sectors
        dcols = [obs['distances[%d]' % j][mobs] for j in range(72) if ('distances[%d]' % j) in obs]
        min_cm = np.nan
        if dcols:
            mat = np.vstack(dcols)
            max_d = obs['max_distance'][mobs]
            min_d = obs['min_distance'][mobs]
            valid = (mat >= min_d[None, :]) & (mat < max_d[None, :]) & (mat < 65535)
            if valid.any():
                min_cm = float(mat[valid].min())
        print("OBSTACLES: %.1f Hz, gaps >300ms: %d, max %.0f ms, min %.0f cm" % (
            1.0 / max(np.median(dt_o), 1e-6), int(np.sum(dt_o > 0.30)), 1e3 * float(dt_o.max()), min_cm))

# ---------- rangefinder
if ds is not None:
    tds = t(ds); dd = ds['current_distance']
    m3 = inair(tds)
    if m3.sum() > 2:
        rate = 1 / np.median(np.diff(tds))
        jump = np.abs(np.diff(dd[m3]))
        print("RNG: %.0f Hz, quality med %d, jumps >0.10 m: %d, >0.25 m: %d, max %.2f m" % (
            rate, np.median(ds['signal_quality'][m3]), np.sum(jump > 0.10), np.sum(jump > 0.25), dd[m3].max()))

# ---------- optical flow
av = g('vehicle_angular_velocity')
tav = t(av) if av is not None else np.array([])
def lag(a, ta_, b_fun, rng_ms=np.arange(-100, 301, 5)):
    best = None
    for L in rng_ms:
        bb = b_fun(ta_ - L / 1000.0)
        if np.std(a) < 1e-9 or np.std(bb) < 1e-9:
            c = 0.0
        else:
            c = np.corrcoef(a, bb)[0, 1]
        if best is None or abs(c) > abs(best[1]):
            best = (L, c)
    return best

of = g('vehicle_optical_flow')
if of is not None and av is not None:
    to = t(of); mo = inair(to)
    if mo.sum() > 5:
        dt_of = np.where(of['integration_timespan_us'] > 0, of['integration_timespan_us'] / 1e6, np.nan)
        print("FLOW: %.1f Hz, integ %.1f ms, quality med %d, sensor delta_angle nonzero %.0f%%" % (
            1 / np.median(np.diff(to)), np.nanmedian(dt_of) * 1e3, np.median(of['quality'][mo]),
            100 * np.mean(np.abs(of['delta_angle[0]'][mo]) + np.abs(of['delta_angle[1]'][mo]) > 0)))
        fx = of['pixel_flow[0]'] / dt_of
        fy = of['pixel_flow[1]'] / dt_of
        gx = of['delta_angle[0]'] / dt_of
        gy = of['delta_angle[1]'] / dt_of
        if air:
            for name, fl, axis in (("flow_x vs gyro_x", fx, 0), ("flow_y vs gyro_y", fy, 1)):
                gyr = lambda tq, a=axis: interp(tq, tav, av['xyz[%d]' % a])
                ok = mo & np.isfinite(fl)
                if ok.sum() > 10:
                    L, c = lag(fl[ok], to[ok], gyr)
                    print("  %s: best lag %+d ms (flow later), corr %.2f" % (name, L, c))
                    gv = gx if axis == 0 else gy
                    gl = lag(gv[ok], to[ok], gyr)
                    print("     flow-msg delta_angle vs FC gyro: lag %+d ms corr %.2f" % gl)
aof = g('estimator_aid_src_optical_flow')
if aof is not None:
    ma = inair(t(aof))
    if ma.any():
        print("  EKF flow fused %.1f%%, rejected %.1f%%, test ratio med %.2f / %.2f, innov std %.3f / %.3f rad/s" % (
            100 * aof['fused'][ma].mean(), 100 * aof['innovation_rejected'][ma].mean(),
            np.median(aof['test_ratio[0]'][ma]), np.median(aof['test_ratio[1]'][ma]),
            np.std(aof['innovation[0]'][ma]), np.std(aof['innovation[1]'][ma])))
fv = g('vehicle_optical_flow_vel')
if fv is not None and lp is not None and air:
    mv = inair(t(fv))
    if mv.sum() > 10:
        fvn = fv['vel_ne[0]']
        Ln = lag(fvn[mv], t(fv)[mv], lambda tq: interp(tq, tl, lp['vx']), np.arange(-300, 301, 10))
        vx_s = interp(t(fv)[mv] - Ln[0] / 1000.0, tl, lp['vx'])
        sc = np.polyfit(vx_s, fvn[mv], 1)[0] if np.std(vx_s) > 1e-4 else np.nan
        print("  flow vel_ne N vs EKF vx: lag %+d ms corr %.2f, scale %.2f" % (Ln[0], Ln[1], sc))

# ---------- control loop
print("CONTROL:")
rs = g('vehicle_rates_setpoint')
trs = t(rs) if rs is not None else np.array([])
if rs is not None and av is not None and air:
    mr = inair(trs)
    if mr.sum() > 10:
        for ax, nm in ((0, 'roll'), (1, 'pitch'), (2, 'yaw')):
            sp = rs[nm][mr]
            L, c = lag(sp, trs[mr], lambda tq, a=ax: interp(tq, tav, av['xyz[%d]' % a]), np.arange(-20, 151, 2))
            err = sp - interp(trs[mr], tav, av['xyz[%d]' % ax])
            print("  rate %s: track lag %d ms corr %.2f, err rms %.3f rad/s" % (nm, -L, c, np.sqrt(np.mean(err ** 2))))
att = g('vehicle_attitude'); asp = g('vehicle_attitude_setpoint')
if att is not None and asp is not None and air:
    def eul(q0, q1, q2, q3):
        r = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
        p = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
        return r, p
    ra, pa = eul(*[att['q[%d]' % i] for i in range(4)])
    rd, pd = eul(*[asp['q_d[%d]' % i] for i in range(4)])
    tat = t(att); tsp = t(asp); ms = inair(tsp)
    if ms.sum() > 10:
        for nm, a, d in (("roll", ra, rd), ("pitch", pa, pd)):
            L, c = lag(d[ms], tsp[ms], lambda tq, a=a: interp(tq, tat, a), np.arange(-20, 401, 5))
            print("  angle %s: lag %d ms corr %.2f, actual std %.2f deg" % (nm, -L, c, np.degrees(np.std(interp(tsp[ms], tat, a)))))
mot = g('actuator_motors')
if mot is not None:
    mm = inair(t(mot))
    if mm.any():
        mvals = [mot['control[%d]' % i][mm] for i in range(4)]
        print("  motors mean %s, p99 %s, max %s" % (
            np.round([np.nanmean(v) for v in mvals], 3),
            np.round([np.nanpercentile(v, 99) for v in mvals], 3),
            np.round([np.nanmax(v) for v in mvals], 3)))
ts = g('vehicle_torque_setpoint')
if ts is not None:
    mt = inair(t(ts))
    if mt.any():
        print("  torque sp mean xyz %s (trim the controller is holding)" % np.round([ts['xyz[%d]' % i][mt].mean() for i in range(3)], 4))
cas = g('control_allocator_status')
if cas is not None:
    mc = inair(t(cas))
    if mc.any():
        print("  torque not achieved %.1f%% of time" % (100 * (1 - cas['torque_setpoint_achieved'][mc].mean())))
ht = g('hover_thrust_estimate')
if ht is not None:
    mh = inair(t(ht))
    if mh.any():
        print("  hover thrust est %.3f -> %.3f (valid %.0f%%)" % (ht['hover_thrust'][mh][0], ht['hover_thrust'][mh][-1], 100 * ht['valid'][mh].mean()))

# ---------- battery & ESC telemetry (with AM32 EDT drift check)
bat = g('battery_status')
if bat is not None:
    mb = inair(t(bat))
    if mb.any():
        n_cells = int(u.initial_parameters.get('BAT1_N_CELLS', 4) or 4)
        a_per_v = float(u.initial_parameters.get('BAT1_A_PER_V', np.nan))
        vmin = float(np.nanmin(bat['voltage_v'][mb]))
        imed = float(np.nanmedian(bat['current_a'][mb]))
        mah = float(bat['discharged_mah'][mb][-1] - bat['discharged_mah'][mb][0]) if 'discharged_mah' in bat else np.nan
        note = " [CHECK BAT1_A_PER_V=%.1f: hover I low]" % a_per_v if (air and vmin > 10.0 and imed < 12.0) else ""
        print("  battery %.2f -> %.2f V (min %.2f V = %.2f V/cell), current med %.1f A, %.0f mAh%s" % (
            bat['voltage_v'][mb][0], bat['voltage_v'][mb][-1], vmin, vmin / max(n_cells, 1), imed, mah, note))

esc = g('esc_status')
if esc is not None:
    te = t(esc); me = inair(te, margin=0.0)
    if me.any():
        bat_at_e = interp(te[me], t(bat), bat['voltage_v']) if bat is not None else None
        temps = []
        rpms = []
        vratios = []
        for idx in range(4):
            tk = 'esc[%d].esc_temperature' % idx
            rk = 'esc[%d].esc_rpm' % idx
            vk = 'esc[%d].esc_voltage' % idx
            if tk in esc:
                temps.append(esc[tk][me])
            if rk in esc:
                rpms.append(esc[rk][me])
            if vk in esc and bat_at_e is not None:
                ok = (bat_at_e > 5.0) & (esc[vk][me] > 1.0)
                if ok.any():
                    vratios.append(esc[vk][me][ok] / bat_at_e[ok])
        if temps:
            tmax = [float(np.nanmax(x)) for x in temps]
            tmed = [float(np.nanmedian(x)) for x in temps]
            rmax = [int(np.nanmax(x)) for x in rpms] if rpms else []
            v_str = ""
            if vratios:
                vr_max = max(float(np.nanpercentile(r, 95)) for r in vratios)
                vr_min = min(float(np.nanpercentile(r, 5)) for r in vratios)
                drift = (vr_max > 1.10) or (vr_min < 0.90)
                v_str = " | esc_V/bat_V p5..p95 %.2f..%.2fx%s" % (
                    vr_min, vr_max, " [AM32 EDT ADC DRIFT SUSPECT]" if drift else "")
            print("ESC: temp med %s max %s C | rpm max %s%s" % (
                [round(x, 1) for x in tmed], [round(x, 1) for x in tmax], rmax, v_str))

cpu = g('cpuload')
if cpu is not None:
    mcpu = inair(t(cpu))
    if mcpu.any():
        ld = 100.0 * cpu['load'][mcpu]
        print("CPU: load med %.1f%% p95 %.1f%% max %.1f%%, ram %.0f%%" % (
            np.median(ld), np.percentile(ld, 95), ld.max(), 100 * np.median(cpu['ram_usage'][mcpu])))
sc = g('sensor_combined')
rates = []
for lbl, arr in (("sensor_combined", t(sc) if sc is not None else None),
                 ("ang vel", tav if av is not None else None),
                 ("rates_sp", trs if rs is not None else None),
                 ("local_pos", tl if lp is not None else None)):
    if arr is not None and len(arr) > 2:
        rates.append("%s %.0f Hz" % (lbl, 1 / np.median(np.diff(arr))))
if rates:
    print("  " + ", ".join(rates))
