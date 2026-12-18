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
import os
import sys
import numpy as np
from numpy import interp
from pyulog import ULog

_LAPTOP_DIR = os.path.dirname(os.path.abspath(__file__))
if _LAPTOP_DIR not in sys.path:
    sys.path.insert(0, _LAPTOP_DIR)
try:
    from flight_report import _run_bldc_prop_slip, _run_goertzel_resonance
except ImportError:
    _run_bldc_prop_slip = None
    _run_goertzel_resonance = None


def _fin(arr):
    a = np.asarray(arr, dtype=np.float64).ravel()
    return a[np.isfinite(a)]


def _fmed(arr):
    f = _fin(arr)
    return float(np.median(f)) if len(f) else float("nan")


def _fmean(arr):
    f = _fin(arr)
    return float(f.mean()) if len(f) else float("nan")


def _fstd(arr):
    f = _fin(arr)
    return float(f.std()) if len(f) else float("nan")


def _fmin(arr):
    f = _fin(arr)
    return float(f.min()) if len(f) else float("nan")


def _fmax(arr):
    f = _fin(arr)
    return float(f.max()) if len(f) else float("nan")


def _fpct(arr, q):
    f = _fin(arr)
    return float(np.percentile(f, q)) if len(f) else float("nan")


_IMU_DEVTYPES = {0x26: "ICM42688P", 0x6A: "BMI088", 0x66: "BMI088"}


def _imu_label(dev_id, idx):
    if isinstance(dev_id, (int, np.integer)) and int(dev_id) > 0:
        dt = (int(dev_id) >> 16) & 0xFF
        if dt in _IMU_DEVTYPES:
            return _IMU_DEVTYPES[dt]
    return "imu%d" % idx


def _safe_rate(ts):
    if ts is None or len(ts) < 2:
        return float("nan")
    d = np.diff(ts)
    d = d[np.isfinite(d) & (d >= 0.0)]
    if not len(d):
        return float("nan")
    return 1.0 / max(float(np.median(d)), 1e-6)


def analyze_ulog_obj(u, name=""):
    T = {}
    for x in u.data_list:
        T[(x.name, x.multi_id)] = x.data

    def g(topic_name, i=0):
        return T.get((topic_name, i))

    def t(d):
        return d['timestamp'] / 1e6

    st = g('vehicle_status')
    land = g('vehicle_land_detected')
    # airborne window: landed == False
    air = []
    if land is not None and 'timestamp' in land and 'landed' in land:
        lt = t(land); lv = land['landed'].astype(bool)
        for k in range(len(lt)):
            if not lv[k]:
                t1 = lt[k + 1] if k + 1 < len(lt) else u.last_timestamp / 1e6
                if air and abs(air[-1][1] - lt[k]) < 1e-6:
                    air[-1] = (air[-1][0], t1)
                else:
                    air.append((lt[k], t1))

    def win_masks(tt, margin=2.0):
        if not air:
            return [np.ones(len(tt), bool)]
        out = []
        for a, b in air:
            if b - a > 2.0 * margin:
                out.append((tt > a + margin) & (tt < b - margin))
            else:
                out.append((tt >= a) & (tt <= b))
        return out

    def inair(tt, margin=2.0):
        if not air:
            return np.ones(len(tt), bool)
        m = np.zeros(len(tt), bool)
        for wm in win_masks(tt, margin):
            m |= wm
        return m

    def win_diffs(tt, margin=0.0):
        dts, starts = [], []
        for wm in win_masks(tt, margin):
            sub = tt[wm]
            if len(sub) >= 2:
                d = np.diff(sub)
                ok = np.isfinite(d) & (d >= 0.0)
                if ok.any():
                    dts.append(d[ok])
                    starts.append(sub[:-1][ok])
        if not dts:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.concatenate(dts), np.concatenate(starts)

    air_s = sum(b - a for a, b in air)
    dur_s = max(0.0, (u.last_timestamp - u.start_timestamp) / 1e6)
    drop_n = len(u.dropouts)
    drop_ms = sum(d.duration for d in u.dropouts)
    print("=== %s  dur %.1f s  airborne %.1f s  dropouts %d (%d ms)" % (
        os.path.basename(name) if name else "ulog", dur_s, air_s, drop_n, drop_ms))
    if not air:
        print("NOTE: never airborne (disarmed/bench log); metrics below cover whole log.")

    # ---------- takeoff
    if st is not None and 'arming_state' in st and len(st['timestamp']):
        arm = st['arming_state'] == 2
        ta = t(st)[np.argmax(arm)] if arm.any() else None
    else:
        ta = None
    mcs = g('manual_control_setpoint')
    if air and ta is not None and mcs is not None and 'throttle' in mcs and len(mcs['timestamp']):
        tm = t(mcs); thr = mcs['throttle']
        k = (tm > ta) & (tm < air[0][0])
        up = tm[k & (thr > 0.15)]
        t_up = up[0] if len(up) else np.nan
        print("TAKEOFF: arm->takeoff %.1f s, first stick>+0.15 -> takeoff %.2f s, max stick before %.2f" % (
            air[0][0] - ta, air[0][0] - t_up, _fmax(thr[k]) if k.any() else np.nan))

    # ---------- IMU vibration per instance
    print("IMU:")
    imu_vibs = {}
    for i in (0, 1):
        s = g('vehicle_imu_status', i)
        if s is None or not len(s.get('timestamp', [])):
            continue
        m = inair(t(s))
        if not m.any():
            continue
        vz = g('vehicle_imu', i)
        if vz is not None and len(vz.get('timestamp', [])):
            mz = inair(t(vz))
            dt_v = np.where(vz['delta_velocity_dt'] > 0, vz['delta_velocity_dt'] / 1e6, np.nan)
            with np.errstate(invalid='ignore', divide='ignore'):
                dv = vz['delta_velocity[2]'] / dt_v
                dvx = vz['delta_velocity[0]'] / dt_v
            az_mean = _fmean(dv[mz]) if mz.any() else np.nan
            az_std = _fstd(dv[mz]) if mz.any() else np.nan
            ax_std = _fstd(dvx[mz]) if mz.any() else np.nan
        else:
            az_mean = az_std = ax_std = np.nan
        clip = [int(s['accel_clipping[%d]' % a][-1]) if ('accel_clipping[%d]' % a) in s else 0 for a in range(3)]
        acc_id = int(s['accel_device_id'][0]) if ('accel_device_id' in s and len(s['accel_device_id'])) else 0
        gyr_id = int(s['gyro_device_id'][0]) if ('gyro_device_id' in s and len(s['gyro_device_id'])) else 0
        avib = _fmed(s['accel_vibration_metric'][m]) if 'accel_vibration_metric' in s else np.nan
        gvib = _fmed(s['gyro_vibration_metric'][m]) if 'gyro_vibration_metric' in s else np.nan
        imu_vibs[i] = (_imu_label(acc_id or gyr_id, i), avib, gvib)
        print("  imu%d acc %d gyr %d raw %.0f/%.0f Hz | vib acc %.2f gyro %.4f coning %.5f | var_acc z %.2f | 200Hz az mean %.3f std %.3f ax std %.3f | clip %s | temp %.1f C" % (
            i,
            acc_id,
            gyr_id,
            _fmed(s['accel_raw_rate_hz']) if 'accel_raw_rate_hz' in s else np.nan,
            _fmed(s['gyro_raw_rate_hz']) if 'gyro_raw_rate_hz' in s else np.nan,
            avib,
            gvib,
            _fmed(s['delta_angle_coning_metric'][m]) if 'delta_angle_coning_metric' in s else np.nan,
            _fmed(s['var_accel[2]'][m]) if 'var_accel[2]' in s else np.nan,
            az_mean, az_std, ax_std, clip,
            _fmed(s['temperature_accel']) if 'temperature_accel' in s else np.nan))
    if 0 in imu_vibs and 1 in imu_vibs:
        l0, a0, g0 = imu_vibs[0]
        l1, a1, g1 = imu_vibs[1]
        a_rat = (a0 / a1) if (np.isfinite(a0) and np.isfinite(a1) and a1 > 1e-6) else np.nan
        g_rat = (g0 / g1) if (np.isfinite(g0) and np.isfinite(g1) and g1 > 1e-6) else np.nan
        hi_v = bool((np.isfinite(a0) and a0 >= 2.5) or (np.isfinite(g0) and g0 >= 0.15)
                    or (np.isfinite(g_rat) and g_rat >= 15.0 and np.isfinite(g0) and g0 >= 0.12))
        print("  dual-IMU ratio (%s/%s): acc %.2fx (%.2f/%.2f m/s2) | gyro %.2fx (%.4f/%.4f rad/s)%s" % (
            l0, l1, a_rat, a0, a1, g_rat, g0, g1, " [HIGH VIB — CHECK IMU_GYRO_FFT_EN=1]" if hi_v else ""))
    fft_en = u.initial_parameters.get('IMU_GYRO_FFT_EN')
    dnf_en = u.initial_parameters.get('IMU_GYRO_DNF_EN')
    if (isinstance(fft_en, (int, float)) and int(round(fft_en)) == 0) or (
            isinstance(dnf_en, (int, float)) and not (int(round(dnf_en)) & 2)):
        print("  WARNING: IMU_GYRO_FFT_EN=%s DNF=%s (FFT notch OFF excites T810 41-67 Hz modes; keep FFT=1, use SPI1 DMA for CPU)" % (
            fft_en, dnf_en))
    ssi = g('sensors_status_imu')
    if ssi is not None and len(ssi.get('timestamp', [])):
        m = inair(t(ssi))
        if m.any() and 'accel_inconsistency_m_s_s[0]' in ssi and 'gyro_inconsistency_rad_s[0]' in ssi:
            a1 = _fmed(ssi['accel_inconsistency_m_s_s[1]'][m]) if 'accel_inconsistency_m_s_s[1]' in ssi else np.nan
            g1 = _fmed(ssi['gyro_inconsistency_rad_s[1]'][m]) if 'gyro_inconsistency_rad_s[1]' in ssi else np.nan
            g1m = _fmax(ssi['gyro_inconsistency_rad_s[1]'][m]) if 'gyro_inconsistency_rad_s[1]' in ssi else np.nan
            print("  inconsistency in air: acc0 %.3f acc1 %.3f m/s2 | gyro0 %.4f gyro1 %.4f rad/s (max %.4f / %.4f)" % (
                _fmed(ssi['accel_inconsistency_m_s_s[0]'][m]), a1,
                _fmed(ssi['gyro_inconsistency_rad_s[0]'][m]), g1,
                _fmax(ssi['gyro_inconsistency_rad_s[0]'][m]), g1m))
    fft = g('sensor_gyro_fft')
    if fft is not None and len(fft.get('timestamp', [])):
        m = inair(t(fft))
        if m.any():
            for ax in 'xyz':
                pk = []
                for j in range(3):
                    fk = 'peak_frequencies_%s[%d]' % (ax, j)
                    if fk in fft:
                        vals = fft[fk][m]
                        pk.append(_fmed(vals[vals > 0]))
                    else:
                        pk.append(np.nan)
                print("  fft %s peaks %s Hz" % (ax, " ".join("%.0f" % p if np.isfinite(p) else "-" for p in pk)))
    if _run_goertzel_resonance is not None:
        g_res = _run_goertzel_resonance(g('vehicle_angular_velocity'), g('actuator_motors'), air)
        if g_res:
            tags = []
            if g_res.get("resonance_detected"):
                tags.append("RESONANCE %.1f Hz @ %.2f s (lat %.2f s)" % (
                    float(g_res.get("resonance_peak_hz", 0.0)),
                    float(g_res.get("resonance_t_s") or 0.0),
                    float(g_res.get("resonance_latency_s") or 0.0)))
            if g_res.get("shock_detected"):
                tags.append("SHOCK @ %.2f s (SK %.1f)" % (
                    float(g_res.get("shock_t_s") or 0.0), float(g_res.get("max_sk", 0.0))))
            tag_s = (" [" + "; ".join(tags) + "]") if tags else ""
            print("  goertzel resonance: %s | p95 %.4f max %.4f rad/s | max SK %.1f%s" % (
                g_res.get("status"), float(g_res.get("p95_rms_rads", 0.0)),
                float(g_res.get("max_rms_rads", 0.0)), float(g_res.get("max_sk", 0.0)), tag_s))

    # ---------- EKF instances: vz bias vs rangefinder + resets
    print("EKF:")
    sel = g('estimator_selector_status')
    if sel is not None and 'primary_instance' in sel and len(sel['primary_instance']):
        print("  primary instance(s): %s, changes %d" % (
            sorted(set(sel['primary_instance'].tolist())), int(np.sum(np.diff(sel['primary_instance']) != 0))))
    ds = g('distance_sensor')
    lp = g('vehicle_local_position')
    tl = t(lp) if (lp is not None and len(lp.get('timestamp', []))) else np.array([])
    m = inair(tl) if len(tl) else np.array([], bool)
    if lp is not None and len(tl) and m.any():
        if ds is not None and len(ds.get('timestamp', [])) > 2 and len(tl) >= 2 and 'vz' in lp and 'dist_bottom' in lp:
            tds = t(ds); dd = np.asarray(ds['current_distance'], dtype=np.float64)
            ok_ds = np.isfinite(tds) & np.isfinite(dd)
            if ok_ds.sum() > 2:
                dr = interp(tl, tds[ok_ds], dd[ok_ds])
                w = min(25, len(dr))
                k = np.ones(w) / w
                drs = np.convolve(dr, k, mode='same')
                dt_g = np.gradient(tl)
                with np.errstate(invalid='ignore', divide='ignore'):
                    vr = np.where(np.abs(dt_g) > 1e-9, -np.gradient(drs) / dt_g, np.nan)
                print("  primary EKF vz - (-d rng/dt): mean %.3f m/s, |vz| p95 %.3f, |dist_bottom-rng| med %.3f p95 %.3f m" % (
                    _fmean((lp['vz'] - vr)[m]), _fpct(np.abs(lp['vz'][m]), 95),
                    _fmed(np.abs((lp['dist_bottom'] - dr)[m])), _fpct(np.abs((lp['dist_bottom'] - dr)[m]), 95)))
        # Airborne EKF resets (full airborne window without 2 s margin, per window)
        win_idxs = [np.where(wm)[0] for wm in win_masks(tl, margin=0.0)]
        if any(len(idx) > 1 for idx in win_idxs):
            rst_parts = []
            rst_events = []

            def _fmt_xy(k):
                if 'delta_xy[0]' in lp and 'delta_xy[1]' in lp:
                    return "%.2fm" % np.hypot(lp['delta_xy[0]'][k], lp['delta_xy[1]'][k])
                return "?"

            def _fmt_vxy(k):
                if 'delta_vxy[0]' in lp and 'delta_vxy[1]' in lp:
                    return "%.2fm/s" % np.hypot(lp['delta_vxy[0]'][k], lp['delta_vxy[1]'][k])
                return "?"

            for cnt_k, label, delta_fn in (
                ('xy_reset_counter', 'xy', _fmt_xy),
                ('vxy_reset_counter', 'vxy', _fmt_vxy),
                ('z_reset_counter', 'z', lambda k: ("%+.2fm" % lp['delta_z'][k]) if 'delta_z' in lp else "?"),
                ('vz_reset_counter', 'vz', lambda k: ("%+.2fm/s" % lp['delta_vz'][k]) if 'delta_vz' in lp else "?"),
                ('heading_reset_counter', 'hdg', lambda k: ("%+.1fdeg" % np.degrees(lp['delta_heading'][k])) if 'delta_heading' in lp else "?"),
            ):
                if cnt_k not in lp:
                    continue
                tot = 0
                for idx in win_idxs:
                    if len(idx) <= 1:
                        continue
                    c = lp[cnt_k][idx]
                    steps = np.where(np.diff(c) != 0)[0]
                    tot += len(steps)
                    for s_i in steps:
                        if len(rst_events) < 24:
                            kk = idx[s_i + 1]
                            rst_events.append("%s@%.1fs(%s)" % (label, tl[kk], delta_fn(kk)))
                rst_parts.append("%s=%d" % (label, tot))
            print("  resets (%s): %s%s" % (
                "air" if air else "all", " ".join(rst_parts),
                (" | " + ", ".join(rst_events[:6])) if rst_events else ""))
    for i in (0, 1):
        b = g('estimator_sensor_bias', i)
        if b is None or not len(b.get('timestamp', [])):
            continue
        mb = inair(t(b))
        if not mb.any():
            continue
        print("  ekf%d accel dev %d bias [%.3f %.3f %.3f] gyro bias z %.4f" % (
            i, int(b['accel_device_id'][0]) if 'accel_device_id' in b else 0,
            _fmed(b['accel_bias[0]'][mb]), _fmed(b['accel_bias[1]'][mb]), _fmed(b['accel_bias[2]'][mb]),
            _fmed(b['gyro_bias[2]'][mb])))
    for i in (0, 1):
        e = g('estimator_status', i)
        if e is None or not len(e.get('timestamp', [])):
            continue
        me = inair(t(e))
        if not me.any():
            continue
        print("  ekf%d test ratios med: vel %.2f hgt %.2f hagl %.2f" % (
            i, _fmed(e['vel_test_ratio'][me]), _fmed(e['hgt_test_ratio'][me]), _fmed(e['hagl_test_ratio'][me])))
    ad = g('vehicle_air_data')
    if ad is not None and ds is not None and len(ds.get('timestamp', [])) > 2 and len(ad.get('timestamp', [])):
        ta_ = t(ad); m2 = inair(ta_)
        tds = t(ds); dd = np.asarray(ds['current_distance'], dtype=np.float64)
        ok_ds = np.isfinite(tds) & np.isfinite(dd)
        if m2.sum() >= 10 and ok_ds.sum() > 2:
            alt = ad['baro_alt_meter']
            rr = interp(ta_, tds[ok_ds], dd[ok_ds])
            diff = _fin(alt[m2] - rr[m2])
            if len(diff) >= 10:
                n_end = min(50, len(diff))
                print("  baro - rng (in air): drift over flight %.2f m, std %.2f m" % (
                    diff[-n_end:].mean() - diff[:n_end].mean(), float(diff.std())))

    # ---------- EV / VIO & Obstacles
    ev = g('vehicle_visual_odometry')
    if ev is not None and len(ev.get('timestamp', [])):
        tev = t(ev); mev = inair(tev, margin=0.0)
        dt_ev, t_sub = win_diffs(tev, margin=0.0)
        if mev.sum() > 2 and len(dt_ev) > 0:
            pos_nan = np.isnan(ev['position[0]'][mev]) | np.isnan(ev['position[1]'][mev])
            vel_nan = np.isnan(ev['velocity[0]'][mev]) | np.isnan(ev['velocity[1]'][mev])
            g200 = int(np.sum(dt_ev > 0.20))
            g400 = int(np.sum(dt_ev > 0.40))
            mi = int(np.argmax(dt_ev))
            print("EV/VIO: %.1f Hz, gaps >200ms: %d, >400ms: %d, max %.0f ms (@%.1fs), pos_NaN %.1f%%, vel_NaN %.1f%%" % (
                1.0 / max(float(np.median(dt_ev)), 1e-6), g200, g400, 1e3 * dt_ev[mi], t_sub[mi],
                100.0 * pos_nan.mean(), 100.0 * vel_nan.mean()))
        for aid_name, short in (
            ('estimator_aid_src_ev_pos', 'ev_pos'),
            ('estimator_aid_src_ev_vel', 'ev_vel'),
            ('estimator_aid_src_ev_yaw', 'ev_yaw'),
        ):
            a = g(aid_name)
            if a is None or not len(a.get('timestamp', [])):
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
            p95_i = _fpct(inn, 95)
            max_tr = _fmax(tr)
            print("  %s: fused %.1f%%, rej %.1f%%, |innov| p95 %.3f, test_ratio max %.2f" % (
                short,
                100.0 * _fmean(a['fused'][ma]) if 'fused' in a else 0.0,
                100.0 * _fmean(a['innovation_rejected'][ma]) if 'innovation_rejected' in a else 0.0,
                p95_i, max_tr))

    obs = g('obstacle_distance')
    if obs is not None and len(obs.get('timestamp', [])):
        tobs = t(obs); mobs = inair(tobs, margin=0.0)
        dt_o, _ = win_diffs(tobs, margin=0.0)
        if mobs.sum() > 2 and len(dt_o) > 0:
            # minimum valid distance across 72 sectors
            dcols = [obs['distances[%d]' % j][mobs] for j in range(72) if ('distances[%d]' % j) in obs]
            min_cm = np.nan
            if dcols and 'max_distance' in obs and 'min_distance' in obs:
                mat = np.vstack(dcols)
                max_d = obs['max_distance'][mobs]
                min_d = obs['min_distance'][mobs]
                valid = (mat >= min_d[None, :]) & (mat < max_d[None, :]) & (mat < 65535)
                if valid.any():
                    min_cm = float(mat[valid].min())
            print("OBSTACLES: %.1f Hz, gaps >300ms: %d, max %.0f ms, min %.0f cm" % (
                1.0 / max(float(np.median(dt_o)), 1e-6), int(np.sum(dt_o > 0.30)), 1e3 * float(dt_o.max()), min_cm))

    # ---------- rangefinder
    if ds is not None and len(ds.get('timestamp', [])):
        tds = t(ds); dd = ds['current_distance']
        m3 = inair(tds)
        if m3.sum() > 2:
            rate = _safe_rate(tds)
            jumps = []
            for wm in win_masks(tds):
                sub = _fin(dd[wm])
                if len(sub) >= 2:
                    jumps.append(np.abs(np.diff(sub)))
            jump = np.concatenate(jumps) if jumps else np.zeros(0)
            print("RNG: %.0f Hz, quality med %.0f, jumps >0.10 m: %d, >0.25 m: %d, max %.2f m" % (
                rate, _fmed(ds['signal_quality'][m3]) if 'signal_quality' in ds else np.nan,
                int(np.sum(jump > 0.10)), int(np.sum(jump > 0.25)), _fmax(dd[m3])))

    # ---------- optical flow
    av = g('vehicle_angular_velocity')
    tav = t(av) if (av is not None and len(av.get('timestamp', []))) else np.array([])

    def lag(a, ta_, b_fun, rng_ms=np.arange(-100, 301, 5)):
        best = None
        a_arr = np.asarray(a, dtype=np.float64)
        for L in rng_ms:
            bb = np.asarray(b_fun(ta_ - L / 1000.0), dtype=np.float64)
            ok = np.isfinite(a_arr) & np.isfinite(bb)
            if ok.sum() < 2 or np.std(a_arr[ok]) < 1e-9 or np.std(bb[ok]) < 1e-9:
                c = 0.0
            else:
                c = float(np.corrcoef(a_arr[ok], bb[ok])[0, 1])
                if not np.isfinite(c):
                    c = 0.0
            if best is None or abs(c) > abs(best[1]):
                best = (L, c)
        return best if best is not None else (0, 0.0)

    of = g('vehicle_optical_flow')
    if of is not None and av is not None and len(of.get('timestamp', [])) and len(tav):
        to = t(of); mo = inair(to)
        if mo.sum() > 5:
            dt_of = np.where(of['integration_timespan_us'] > 0, of['integration_timespan_us'] / 1e6, np.nan)
            print("FLOW: %.1f Hz, integ %.1f ms, quality med %.0f, sensor delta_angle nonzero %.0f%%" % (
                _safe_rate(to), _fmed(dt_of) * 1e3, _fmed(of['quality'][mo]),
                100 * np.mean(np.abs(of['delta_angle[0]'][mo]) + np.abs(of['delta_angle[1]'][mo]) > 0)))
            with np.errstate(invalid='ignore', divide='ignore'):
                fx = of['pixel_flow[0]'] / dt_of
                fy = of['pixel_flow[1]'] / dt_of
                gx = of['delta_angle[0]'] / dt_of
                gy = of['delta_angle[1]'] / dt_of
            if air:
                for label_f, fl, axis in (("flow_x vs gyro_x", fx, 0), ("flow_y vs gyro_y", fy, 1)):
                    gyr = lambda tq, a=axis: interp(tq, tav, av['xyz[%d]' % a])
                    ok = mo & np.isfinite(fl)
                    if ok.sum() > 10:
                        L, c = lag(fl[ok], to[ok], gyr)
                        print("  %s: best lag %+d ms (flow later), corr %.2f" % (label_f, L, c))
                        gv = gx if axis == 0 else gy
                        gl = lag(gv[ok], to[ok], gyr)
                        print("     flow-msg delta_angle vs FC gyro: lag %+d ms corr %.2f" % gl)
    aof = g('estimator_aid_src_optical_flow')
    if aof is not None and len(aof.get('timestamp', [])):
        ma = inair(t(aof))
        if ma.any():
            print("  EKF flow fused %.1f%%, rejected %.1f%%, test ratio med %.2f / %.2f, innov std %.3f / %.3f rad/s" % (
                100 * _fmean(aof['fused'][ma]), 100 * _fmean(aof['innovation_rejected'][ma]),
                _fmed(aof['test_ratio[0]'][ma]), _fmed(aof['test_ratio[1]'][ma]),
                _fstd(aof['innovation[0]'][ma]), _fstd(aof['innovation[1]'][ma])))
    fv = g('vehicle_optical_flow_vel')
    if fv is not None and lp is not None and len(fv.get('timestamp', [])) and len(tl) and air:
        mv = inair(t(fv))
        if mv.sum() > 10:
            fvn = fv['vel_ne[0]']
            Ln = lag(fvn[mv], t(fv)[mv], lambda tq: interp(tq, tl, lp['vx']), np.arange(-300, 301, 10))
            vx_s = interp(t(fv)[mv] - Ln[0] / 1000.0, tl, lp['vx'])
            ok_sc = np.isfinite(vx_s) & np.isfinite(fvn[mv])
            sc = np.polyfit(vx_s[ok_sc], fvn[mv][ok_sc], 1)[0] if (ok_sc.sum() > 2 and np.std(vx_s[ok_sc]) > 1e-4) else np.nan
            print("  flow vel_ne N vs EKF vx: lag %+d ms corr %.2f, scale %.2f" % (Ln[0], Ln[1], sc))

    # ---------- control loop
    print("CONTROL:")
    rs = g('vehicle_rates_setpoint')
    trs = t(rs) if (rs is not None and len(rs.get('timestamp', []))) else np.array([])
    if rs is not None and av is not None and len(trs) and len(tav) and air:
        mr = inair(trs)
        if mr.sum() > 10:
            for ax, nm in ((0, 'roll'), (1, 'pitch'), (2, 'yaw')):
                if nm not in rs:
                    continue
                sp = rs[nm][mr]
                L, c = lag(sp, trs[mr], lambda tq, a=ax: interp(tq, tav, av['xyz[%d]' % a]), np.arange(-20, 151, 2))
                err = _fin(sp - interp(trs[mr], tav, av['xyz[%d]' % ax]))
                rms = float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan
                print("  rate %s: track lag %d ms corr %.2f, err rms %.3f rad/s" % (nm, -L, c, rms))
    att = g('vehicle_attitude'); asp = g('vehicle_attitude_setpoint')
    if att is not None and asp is not None and len(att.get('timestamp', [])) and len(asp.get('timestamp', [])) and air:
        def eul(q0, q1, q2, q3):
            r = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
            p = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
            return r, p
        ra, pa = eul(*[att['q[%d]' % i] for i in range(4)])
        rd, pd = eul(*[asp['q_d[%d]' % i] for i in range(4)])
        tat = t(att); tsp = t(asp); ms = inair(tsp)
        if ms.sum() > 10:
            for nm, a_arr, d_arr in (("roll", ra, rd), ("pitch", pa, pd)):
                L, c = lag(d_arr[ms], tsp[ms], lambda tq, a=a_arr: interp(tq, tat, a), np.arange(-20, 401, 5))
                print("  angle %s: lag %d ms corr %.2f, actual std %.2f deg" % (
                    nm, -L, c, np.degrees(_fstd(interp(tsp[ms], tat, a_arr)))))
    mot = g('actuator_motors')
    if mot is not None and len(mot.get('timestamp', [])) and all(('control[%d]' % i) in mot for i in range(4)):
        mm = inair(t(mot))
        if mm.any():
            mvals = [mot['control[%d]' % i][mm] for i in range(4)]
            print("  motors mean %s, p99 %s, max %s" % (
                np.round([_fmean(v) for v in mvals], 3),
                np.round([_fpct(v, 99) for v in mvals], 3),
                np.round([_fmax(v) for v in mvals], 3)))
    ts_sp = g('vehicle_torque_setpoint')
    if ts_sp is not None and len(ts_sp.get('timestamp', [])):
        mt = inair(t(ts_sp))
        if mt.any():
            print("  torque sp mean xyz %s (trim the controller is holding)" % np.round(
                [_fmean(ts_sp['xyz[%d]' % i][mt]) for i in range(3)], 4))
    cas = g('control_allocator_status')
    if cas is not None and len(cas.get('timestamp', [])) and 'torque_setpoint_achieved' in cas:
        mc = inair(t(cas))
        if mc.any():
            print("  torque not achieved %.1f%% of time" % (100 * (1 - _fmean(cas['torque_setpoint_achieved'][mc]))))
    ht = g('hover_thrust_estimate')
    if ht is not None and len(ht.get('timestamp', [])):
        mh = inair(t(ht))
        if mh.any():
            hf = _fin(ht['hover_thrust'][mh])
            if len(hf):
                print("  hover thrust est %.3f -> %.3f (valid %.0f%%)" % (hf[0], hf[-1], 100 * _fmean(ht['valid'][mh])))

    # ---------- battery & ESC telemetry (with AM32 EDT drift & pack aging check)
    bat = g('battery_status')
    if bat is not None and len(bat.get('timestamp', [])):
        tb_b = t(bat)
        mb = inair(tb_b)
        if mb.any() and 'voltage_v' in bat:
            n_cells = int(u.initial_parameters.get('BAT1_N_CELLS', 4) or 4)
            a_per_v = float(u.initial_parameters.get('BAT1_A_PER_V', np.nan))
            vv_all = np.asarray(bat['voltage_v'], dtype=np.float64)
            vf = _fin(vv_all[mb])
            vmin = float(vf.min()) if len(vf) else np.nan
            v0 = float(vf[0]) if len(vf) else np.nan
            v1 = float(vf[-1]) if len(vf) else np.nan
            imed = _fmed(bat['current_a'][mb]) if 'current_a' in bat else np.nan
            mah_f = _fin(bat['discharged_mah'][mb]) if 'discharged_mah' in bat else np.zeros(0)
            mah = float(mah_f[-1] - mah_f[0]) if len(mah_f) else np.nan
            note = " [CHECK BAT1_A_PER_V=%.1f: hover I low]" % a_per_v if (
                air and np.isfinite(vmin) and vmin > 10.0 and np.isfinite(imed) and imed < 12.0) else ""
            print("  battery %.2f -> %.2f V (min %.2f V = %.2f V/cell), current med %.1f A, %.0f mAh%s" % (
                v0, v1, vmin, vmin / max(n_cells, 1), imed, mah, note))
            aging_parts = []
            if air:
                pre = (tb_b > air[0][0] - 15.0) & (tb_b < air[0][0] - 1.5)
                if not pre.any():
                    pre = tb_b < air[0][0] - 1.0
                early = (tb_b > air[0][0] + 3.0) & (tb_b < air[0][0] + 15.0)
                if pre.any() and early.any():
                    pv_f, ev_f = _fin(vv_all[pre]), _fin(vv_all[early])
                    if len(pv_f) and len(ev_f):
                        sag_v = float(np.median(pv_f)) - float(np.median(ev_f))
                        if np.isfinite(sag_v) and sag_v > 0.0:
                            r_str = ""
                            if 'current_a' in bat and sag_v > 0.05:
                                pi_f, ei_f = _fin(bat['current_a'][pre]), _fin(bat['current_a'][early])
                                if len(pi_f) and len(ei_f):
                                    ei_med = float(np.median(ei_f))
                                    di = ei_med - float(np.median(pi_f))
                                    if np.isfinite(di) and di >= 10.0 and ei_med >= 12.0:
                                        r_int = sag_v / di
                                        r_str = ", R_int %.4f ohm (%.1f mOhm/cell)" % (
                                            r_int, 1000.0 * r_int / max(n_cells, 1))
                            aging_parts.append("sag %.2f V%s" % (sag_v, r_str))
                w_a, w_b = max(air, key=lambda ab: ab[1] - ab[0])
                m0 = 15.0 if (w_b - w_a) >= 75.0 else 2.0
                ok_sl = (tb_b > w_a + m0) & (tb_b < w_b - 2.0) & np.isfinite(tb_b) & np.isfinite(vv_all)
                if ok_sl.sum() > 10 and (tb_b[ok_sl][-1] - tb_b[ok_sl][0]) > 30.0:
                    t_sl = tb_b[ok_sl]
                    t0 = float(t_sl[0])
                    span_s = float(t_sl[-1] - t0)
                    slope_s, v_fit0 = np.polyfit(t_sl - t0, vv_all[ok_sl], 1)
                    slope_min = float(slope_s) * 60.0
                    if np.isfinite(slope_min):
                        end_s = ""
                        if span_s >= 60.0 and slope_min < -0.02:
                            v_thr = 3.60 * max(n_cells, 1)
                            end_min = ((t0 - w_a) / 60.0) + max(0.0, (float(v_fit0) - v_thr) / (-slope_min))
                            end_s = ", est %.2f min to 3.60 V/cell" % end_min
                        aging_parts.append("slope %.3f V/min%s" % (slope_min, end_s))
            if aging_parts:
                print("  pack aging: " + " | ".join(aging_parts))

    esc = g('esc_status')
    if esc is not None and len(esc.get('timestamp', [])):
        te = t(esc); me = inair(te, margin=0.0)
        if me.any():
            bat_at_e = None
            if bat is not None and len(bat.get('timestamp', [])) and 'voltage_v' in bat:
                tb_e = t(bat)
                vb_e = np.asarray(bat['voltage_v'], dtype=np.float64)
                ok_b = np.isfinite(tb_e) & np.isfinite(vb_e)
                if ok_b.any():
                    bat_at_e = interp(te[me], tb_e[ok_b], vb_e[ok_b])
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
                    vv = np.asarray(esc[vk][me], dtype=np.float64)
                    ok = np.isfinite(bat_at_e) & np.isfinite(vv) & (bat_at_e > 5.0) & (vv > 1.0)
                    if ok.any():
                        vratios.append(vv[ok] / bat_at_e[ok])
            if temps:
                tmax = [_fmax(x) for x in temps]
                tmed = [_fmed(x) for x in temps]
                rmax = [int(round(_fmax(x))) if np.isfinite(_fmax(x)) else -1 for x in rpms] if rpms else []
                v_str = ""
                if vratios:
                    vr_max = max(float(np.percentile(r, 95)) for r in vratios)
                    vr_min = min(float(np.percentile(r, 5)) for r in vratios)
                    drift = (vr_max > 1.10) or (vr_min < 0.90)
                    v_str = " | esc_V/bat_V p5..p95 %.2f..%.2fx%s" % (
                        vr_min, vr_max, " [AM32 EDT ADC DRIFT SUSPECT]" if drift else "")
                print("ESC: temp med %s max %s C | rpm max %s%s" % (
                    [round(x, 1) if np.isfinite(x) else None for x in tmed],
                    [round(x, 1) if np.isfinite(x) else None for x in tmax], rmax, v_str))
    if _run_bldc_prop_slip is not None:
        b_res = _run_bldc_prop_slip(esc, mot, bat)
        if b_res:
            b_tag = ""
            if b_res.get("status") == "fault":
                b_tag = " [FAULT slip=%s desync=%s link_loss=%s]" % (
                    b_res.get("prop_slip_motors"), b_res.get("desync_motors"), b_res.get("link_loss_motors"))
            elif b_res.get("status") == "warn":
                b_tag = " [WARN]"
            print("  bldc prop-slip: %s | RMSE %.1f RPM | max_z +%.2f/-%.2f | max_err %.1f Hz%s" % (
                b_res.get("status"), float(b_res.get("rmse_rpm", 0.0)),
                float(b_res.get("max_z_pos", 0.0)), float(b_res.get("max_z_neg", 0.0)),
                float(b_res.get("max_err_rate_hz", 0.0)), b_tag))

    cpu = g('cpuload')
    if cpu is not None and len(cpu.get('timestamp', [])) and 'load' in cpu:
        mcpu = inair(t(cpu))
        if mcpu.any():
            ld = _fin(100.0 * cpu['load'][mcpu])
            ram = _fin(100.0 * cpu['ram_usage'][mcpu]) if 'ram_usage' in cpu else np.zeros(0)
            if len(ld):
                print("CPU: load med %.1f%% p95 %.1f%% max %.1f%%, ram %.0f%%" % (
                    float(np.median(ld)), float(np.percentile(ld, 95)), float(ld.max()),
                    float(np.median(ram)) if len(ram) else np.nan))
    sc = g('sensor_combined')
    rates = []
    for lbl, arr in (("sensor_combined", t(sc) if (sc is not None and len(sc.get('timestamp', []))) else None),
                     ("ang vel", tav if len(tav) else None),
                     ("rates_sp", trs if len(trs) else None),
                     ("local_pos", tl if len(tl) else None)):
        if arr is not None and len(arr) > 2:
            r_hz = _safe_rate(arr)
            if np.isfinite(r_hz):
                rates.append("%s %.0f Hz" % (lbl, r_hz))
    if rates:
        print("  " + ", ".join(rates))


def analyze(path):
    with open(path, "rb") as fh:
        u = ULog(fh)
    return analyze_ulog_obj(u, path)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        print("Usage: python3 real/laptop/px4_log_metrics.py <log.ulg>", file=sys.stderr)
        return 2
    analyze(args[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
