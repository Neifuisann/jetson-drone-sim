#!/usr/bin/env python3
"""Summarise flight logs (real or sim) side by side: hover thrust, battery, vibration, sensors,
rate tracking. Use it to compare the real drone against the simulation.

Usage: python3 scripts/flight_summary.py <log.ulg> [more.ulg ...]
"""
import sys, numpy as np
from pyulog import ULog


def topic(u, name, i=0):
    for d in u.data_list:
        if d.name == name and d.multi_id == i:
            return d.data
    return None


def at(t_src, v, t):
    return np.interp(t, t_src, v)


for f in sys.argv[1:]:
    u = ULog(f)
    print("\n##", f, "hw", u.msg_info_dict.get("ver_hw"))
    land = topic(u, "vehicle_land_detected")
    lp = topic(u, "vehicle_local_position")
    # airborne window: landed == False
    t_air = land["timestamp"][land["landed"] == 0]
    if len(t_air) == 0:
        print(" never airborne"); continue
    t0, t1 = t_air[0] + 3e6, t_air[-1] - 2e6
    if t1 <= t0:
        print(" too short"); continue
    print(" airborne %.0f s" % ((t1 - t0) / 1e6))

    def win(d):
        m = (d["timestamp"] > t0) & (d["timestamp"] < t1)
        return m

    # hover: low speed and low vertical speed
    m = win(lp)
    spd = np.hypot(lp["vx"], lp["vy"])
    hov = m & (spd < 0.3) & (np.abs(lp["vz"]) < 0.2)
    th = topic(u, "hover_thrust_estimate")
    if th is not None:
        mm = win(th) & (th["valid"] == 1)
        if mm.any():
            print(" hover thrust est %.3f (min %.3f max %.3f)" % (np.median(th["hover_thrust"][mm]), th["hover_thrust"][mm].min(), th["hover_thrust"][mm].max()))
    ts = topic(u, "vehicle_thrust_setpoint")
    if ts is not None:
        mm = win(ts)
        print(" thrust sp |z| median %.3f" % np.median(-ts["xyz[2]"][mm]))
    am = topic(u, "actuator_motors")
    if am is not None:
        mm = win(am)
        mot = np.vstack([am["control[%d]" % i][mm] for i in range(4)])
        print(" motors mean %s  max %.2f" % (np.round(mot.mean(axis=1), 3), mot.max()))
    bs = topic(u, "battery_status")
    if bs is not None:
        mm = win(bs)
        v, c = bs["voltage_v"][mm], bs["current_a"][mm]
        print(" battery %.2f->%.2f V, current median %.1f A (max %.1f), power %.0f W" % (v[0], v[-1], np.median(c), c.max(), np.median(v * c)))
    print(" alt range %.2f..%.2f m, max horiz speed %.2f m/s" % (-lp["z"][m].max(), -lp["z"][m].min(), spd[m].max()))
    if hov.any():
        print(" hover samples %.0f%%  pos std x %.3f y %.3f z %.3f" % (100 * hov[m].mean(), lp["x"][hov].std(), lp["y"][hov].std(), lp["z"][hov].std()))
    # vibration
    for i in range(2):
        a = topic(u, "sensor_accel", i)
        if a is None: continue
        mm = win(a)
        s = [a[k][mm].std() for k in ("x", "y", "z")]
        print(" accel%d std xyz %s m/s2  rate %.0f Hz" % (i, np.round(s, 2), 1e6 / np.median(np.diff(a["timestamp"]))))
    g = topic(u, "sensor_gyro", 0)
    if g is not None:
        mm = win(g)
        print(" gyro0 std xyz %s rad/s" % np.round([g[k][mm].std() for k in ("x", "y", "z")], 3))
    vs = topic(u, "vehicle_imu_status", 0)
    if vs is not None:
        mm = win(vs)
        print(" imu vib metric accel %.2f gyro %.3f" % (np.median(vs["accel_vibration_metric"][mm]), np.median(vs["gyro_vibration_metric"][mm])))
    # rangefinder
    ds = topic(u, "distance_sensor")
    if ds is not None:
        mm = win(ds)
        cd = ds["current_distance"][mm]
        print(" rangefinder %.0f Hz, %.2f..%.2f m, limits %.2f..%.2f, quality median %d, type %d orient %d" % (
            1e6 / np.median(np.diff(ds["timestamp"])), cd.min(), cd.max(), ds["min_distance"][0], ds["max_distance"][0], np.median(ds["signal_quality"][mm]), ds["type"][0], ds["orientation"][0]))
    of = topic(u, "sensor_optical_flow")
    if of is not None:
        mm = win(of)
        print(" flow %.0f Hz, quality median %d (min %d), max_flow_rate %.1f, int us median %d" % (
            1e6 / np.median(np.diff(of["timestamp"])), np.median(of["quality"][mm]), of["quality"][mm].min(), of["max_flow_rate"][0], np.median(of["integration_timespan_us"][mm])))
    gp = topic(u, "sensor_gps")
    if gp is not None:
        mm = win(gp)
        print(" gps fix median %d, sats median %d, eph median %.2f" % (np.median(gp["fix_type"][mm]), np.median(gp["satellites_used"][mm]), np.median(gp["eph"][mm])))
    # rate tracking
    r = topic(u, "vehicle_angular_velocity"); rs = topic(u, "vehicle_rates_setpoint")
    if r is not None and rs is not None:
        mm = win(rs)
        tt = rs["timestamp"][mm]
        for ax, k in enumerate(("roll", "pitch", "yaw")):
            meas = at(r["timestamp"], r["xyz[%d]" % ax], tt)
            sp = rs[k][mm]
            print(" rate %-5s err rms %.3f rad/s  sp rms %.3f" % (k, np.sqrt(np.mean((meas - sp) ** 2)), np.sqrt(np.mean(sp ** 2))))
    st = topic(u, "vehicle_status")
    modes = sorted(set(st["nav_state"].tolist()))
    print(" nav_states", modes)
