#!/usr/bin/env python3
"""Battery endurance and PX4 low-battery threshold check from a PX4 ULog.

Usage:
  python3 real/laptop/bat_endurance.py data_bench/fclog/log94_20000101_071050.ulg \
      [--a-scale 1.165] [--cap 4300] [--power 338]

What it does (why each default):
  1. Airborne window from vehicle_land_detected, mean electrical power from battery_status
     (current x --a-scale). --a-scale 1.165 converts a log flown with BAT1_A_PER_V 17.0 to the
     charger-calibrated 19.8 (2026-12-07). Use 1.0 for logs flown at 19.8 with a working sensor.
  2. Fits a constant-power LiPo model (rested OCV table x 4 cells, pack R 0.030 ohm effective,
     both fitted to log94) to the per-minute loaded voltage. Capacity and power trade off in that
     fit, so --power pins one of them: 338 W is the log94 hover power from the charger calibration.
  3. Replays PX4 v1.17 Battery::estimateStateOfCharge (src/lib/battery/battery.cpp) with the
     current params and the proposed sets in real/params/proposed/, and prints when each would
     raise LOW / CRITICAL / EMERGENCY. PX4 latches the worst warning while armed, so the first
     crossing is what counts, not the average.
  4. Prints hover endurance from a full pack to 35/25/20 % true state of charge.
Nothing here talks to the FC.
"""
import argparse
import numpy as np
from pyulog import ULog

# Rested LiPo cell voltage vs state of charge (common hobby table). The 2026-12-07 charger
# calibration used the same table, so capacity numbers here are consistent with it.
SOC = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]) / 100.0
OCV = np.array([3.27, 3.61, 3.69, 3.71, 3.73, 3.75, 3.77, 3.79, 3.80, 3.82, 3.84, 3.85, 3.87, 3.91,
                3.95, 3.98, 4.02, 4.08, 4.11, 4.15, 4.20])
R_PACK = 0.030  # ohm, effective (ohmic ~0.022 + slow polarisation), fitted to log94

# name: (V_EMPTY, V_CHARGED, R_INTERNAL per cell, CAPACITY, current mode, LOW, CRIT, EMERG)
CONFIGS = {
    'flown 2026-12-07 (log95 params)': (3.30, 4.20, 0.0153, 4500, 'log', 0.22, 0.05, 0.05),
    'proposed interim (A_PER_V 0)': (3.48, 3.88, 0.0, 4300, 'zero', 0.35, 0.22, 0.12),
    'proposed after current fix': (3.65, 4.05, 0.0075, 4300, 'model', 0.35, 0.22, 0.12),
}


def ocv(s):
    return np.interp(s, SOC, OCV)


def soc_of(v_cell):
    return np.interp(v_cell, OCV, SOC)


def sim(cap_mah, power_w, soc0, seconds, r=R_PACK, dt=1.0):
    """Constant-power discharge. Returns rows (t, soc, v_loaded, i)."""
    s, out = soc0, []
    for t in np.arange(0, seconds, dt):
        e = 4 * ocv(s)
        i = (e - np.sqrt(max(e * e - 4 * r * power_w, 0))) / (2 * r)
        out.append((t, s, e - i * r, i))
        s -= i * dt / 3.6 / cap_mah
    return np.array(out)


def px4_soc(t, v, i, v_empty, v_charged, r_cell, cap):
    """PX4 v1.17 battery SoC: 1 s filtered, load-compensated cell voltage mapped linearly
    V_EMPTY..V_CHARGED, fused at 100 Hz with weight 0.03*(1-soc_v), capped by coulomb count."""
    dt = np.diff(t, prepend=t[0])
    cf, s, dis, out = None, None, 0.0, []
    for k in range(len(t)):
        cv = v[k] / 4 + (r_cell * i[k] if i[k] > 0 else 0)
        cf = cv if cf is None else cf + (1 - np.exp(-dt[k])) * (cv - cf)
        sv = float(np.clip((cf - v_empty) / (v_charged - v_empty), 0, 1))
        s = sv if s is None else s
        dis += i[k] * dt[k] / 3.6
        n = int(round(dt[k] * 100))
        s = sv + (s - sv) * (1 - 0.03 * (1 - sv)) ** n
        s = max(s - i[k] * dt[k] / 3.6 / cap, 0)
        s = min(max(1 - dis / cap, 0), s)
        out.append(s)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ulog')
    ap.add_argument('--a-scale', type=float, default=1.0)
    ap.add_argument('--cap', type=float, default=4300)
    ap.add_argument('--power', type=float, default=0, help='W; 0 = from the (scaled) current sensor')
    a = ap.parse_args()
    d = {x.name: x.data for x in ULog(a.ulog, ['battery_status', 'vehicle_land_detected']).data_list}
    b, ld = d['battery_status'], d['vehicle_land_detected']
    t = b['timestamp'] / 1e6
    v = b['voltage_v'].astype(float)
    i = b['current_a'].astype(float) * a.a_scale
    air = np.interp(t, ld['timestamp'] / 1e6, ld['landed'].astype(float)) < 0.5
    ia = np.where(air)[0]
    t0, t1 = t[ia[0]], t[ia[-1]]
    pre = (~air) & (t < t0)
    v_pre = v[pre][-25:].mean()
    print('airborne %.0f s (%.1f min); disarmed before takeoff %.2f V %.2f A; last loaded %.2f V; '
          'first on ground after %.2f V' % (t1 - t0, (t1 - t0) / 60, v_pre, i[pre][-25:].mean(),
                                             v[ia[-6:]].mean(), v[~air & (t > t1)][:5].mean()))
    p_sensor = (v * i)[air].mean()
    power = a.power or p_sensor
    print('mean power from current sensor %.0f W (x%.3f); using %.0f W' % (p_sensor, a.a_scale, power))
    soc0 = soc_of(v_pre / 4)
    tr = sim(a.cap, power, soc0, t1 - t0 + 1)
    print('model: start SoC %.2f, end SoC %.2f (C %d mAh, %.0f W)' % (soc0, tr[-1, 1], a.cap, power))
    print('min  V_log  V_model  trueSoC_model')
    for m in range(int((t1 - t0) // 60)):
        sel = air & (t >= t0 + 60 * m) & (t < t0 + 60 * (m + 1))
        mm = (tr[:, 0] >= 60 * m) & (tr[:, 0] < 60 * (m + 1))
        print('%3d  %.2f  %.2f    %.2f' % (m + 1, v[sel].mean(), tr[mm, 2].mean(), tr[mm, 1][-1]))
    print('\nPX4 replay, first time (min after takeoff) each warning would latch:')
    for name, (ve, vc, r, cap, mode, lo, cr, em) in CONFIGS.items():
        ic = {'log': i, 'zero': np.zeros_like(i), 'model': np.where(air, power / v, 0.7)}[mode]
        s = px4_soc(t, v, ic, ve, vc, r, cap)
        sa, ta = s[air], t[air]

        def first(q):
            return '%.1f' % ((ta[np.argmax(sa < q)] - t0) / 60) if (sa < q).any() else '-'
        print('  %-34s LOW %.2f@%s  CRIT %.2f@%s  EMERG %.2f@%s  SoC at landing %.2f'
              % (name, lo, first(lo), cr, first(cr), em, first(em), sa[-1]))
    print('\nHover endurance from a full pack (model, %.0f W):' % power)
    for cap in (4000, a.cap, 4500):
        r = sim(cap, power, 1.0, 1200)
        print('  C %4d mAh: ' % cap + '  '.join(
            '%d%% at %.1f min (%.2f V loaded)' % (q * 100, r[np.argmax(r[:, 1] <= q), 0] / 60, r[np.argmax(r[:, 1] <= q), 2])
            for q in (0.35, 0.25, 0.20)))


if __name__ == '__main__':
    main()
