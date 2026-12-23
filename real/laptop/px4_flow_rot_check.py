#!/usr/bin/env python3
"""Find SENS_FLOW_ROT from a props-off hand-rock test, and/or dump all PX4 params.

  python3 real/laptop/px4_flow_rot_check.py flow [--secs 25] [--port PORT]
  python3 real/laptop/px4_flow_rot_check.py params OUT.params [--port PORT]

flow: hold the drone 0.3-1 m over a textured floor and rock it in roll, then pitch (~1 rad/s,
pivot about the flow sensor so it barely translates). PX4 streams vehicle_optical_flow as
OPTICAL_FLOW_RAD: pixel_flow is already rotated by the current SENS_FLOW_ROT and multiplied by
SENS_FLOW_SCALE (VehicleOpticalFlow), and delta_angle is the FC gyro over the same interval. For a
pure rotation over a still scene the right rotation gives pixel_flow == delta_angle on both axes
(same sign, gain ~1 if the scale is right; a hand pivot off the sensor biases it by ~r/h). The script
undoes the current rotation, tries every yaw rotation with and without a roll flip, and ranks
them by rms error. If the module's own gyro arrives as 0.0 (PB04, 2026-12-01), PX4 passes those
zeros on as delta_angle, so the script then averages the FC's ATTITUDE body rates over each flow
window instead (matched on FC boot time). Why a test and not the board arrow: on 2026-11-23 the arrow pointed to the
tail yet 0 was right (docs/journal/2026-11_kakute-h7-bring-up.md).

QGC must be closed (it holds the USB port). Read-only: sets no params.
"""
import argparse
import math
import struct
import sys
import time

from pymavlink import mavutil

PORT = "/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00"
# PX4 enum Rotation -> (roll, pitch, yaw) in deg; only those that keep the sensor facing down/up
ROTS = {0: (0, 0, 0), 2: (0, 0, 90), 4: (0, 0, 180), 6: (0, 0, 270),
        8: (180, 0, 0), 10: (180, 0, 90), 12: (180, 0, 180), 14: (180, 0, 270)}


def rot2(code):
    """Top-left 2x2 of PX4's get_rot_matrix (Rz*Ry*Rx); pixel_flow z is 0."""
    r, _, y = [math.radians(a) for a in ROTS[code]]
    cy, sy, cr = math.cos(y), math.sin(y), math.cos(r)
    return [[cy, -sy * cr], [sy, cy * cr]]


def mul(a, v):
    return (a[0][0] * v[0] + a[0][1] * v[1], a[1][0] * v[0] + a[1][1] * v[1])


def tr(a):
    return [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]


def connect(port):
    m = mavutil.mavlink_connection(port, baud=115200)
    hb = m.wait_heartbeat(timeout=10)
    if hb is None:
        sys.exit("no heartbeat on %s (is QGC still open?)" % port)
    if hb.autopilot != 12:
        sys.exit("autopilot %d is not PX4" % hb.autopilot)
    return m


def get_param(m, name):
    m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
    t0 = time.time()
    while time.time() - t0 < 3:
        p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
        if p is not None and p.param_id == name:
            if p.param_type == 6:
                return struct.unpack("<i", struct.pack("<f", p.param_value))[0]
            return p.param_value
    sys.exit("no reply for %s" % name)


def dump_params(m, out):
    m.mav.param_request_list_send(m.target_system, m.target_component)
    got, total, last = {}, None, time.time()
    while time.time() - last < 5:
        p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
        if p is None:
            continue
        last = time.time()
        total = p.param_count
        v = p.param_value
        if p.param_type == 6:
            v = struct.unpack("<i", struct.pack("<f", v))[0]
        got[p.param_id] = (v, p.param_type)
        if total and len(got) >= total:
            break
    with open(out, "w") as f:
        f.write("# Onboard parameters for Vehicle 1 (px4_flow_rot_check.py %s)\n#\n"
                "# Vehicle-Id Component-Id Name Value Type\n" % time.strftime("%Y-%m-%d %H:%M"))
        for k in sorted(got):
            v, t = got[k]
            f.write("1\t1\t%s\t%s\t%d\n" % (k, v if t == 6 else repr(float(v)), t))
    print("%d/%s params -> %s" % (len(got), total, out))


def flow_test(m, secs):
    cur = int(get_param(m, "SENS_FLOW_ROT"))
    scale = get_param(m, "SENS_FLOW_SCALE")
    print("current SENS_FLOW_ROT %d, SENS_FLOW_SCALE %.2f" % (cur, scale))
    if cur not in ROTS:
        sys.exit("current rotation %d not handled" % cur)
    m.mav.command_long_send(m.target_system, m.target_component, 511, 0,
                            106, 20000, 0, 0, 0, 0, 0)  # OPTICAL_FLOW_RAD at 50 Hz
    m.mav.command_long_send(m.target_system, m.target_component, 511, 0,
                            30, 5000, 0, 0, 0, 0, 0)  # ATTITUDE (FC body rates) at 200 Hz
    print("rock it now: roll, then pitch, %d s" % secs)
    flows, att, t0 = [], [], time.time()
    while time.time() - t0 < secs:
        f = m.recv_match(type=["OPTICAL_FLOW_RAD", "ATTITUDE"], blocking=True, timeout=1)
        if f is None:
            continue
        if f.get_type() == "ATTITUDE":
            att.append((f.time_boot_ms * 1000, f.rollspeed, f.pitchspeed))
        elif f.integration_time_us > 0:
            flows.append(f)
    # A flow module that sends its own gyro as 0.0 instead of NaN (PB04, 2026-12-01) makes PX4
    # pass those zeros through as delta_angle. Then use the FC rates (ATTITUDE) averaged over the
    # same integration window, matched on FC boot time.
    rows, fc_used = [], 0
    for f in flows:
        dt = f.integration_time_us * 1e-6
        g = (f.integrated_xgyro / dt, f.integrated_ygyro / dt)
        if not all(math.isfinite(v) for v in g) or (g[0] == 0.0 and g[1] == 0.0):
            w = [a for a in att if f.time_usec - f.integration_time_us <= a[0] <= f.time_usec]
            if not w:
                continue
            g = (sum(a[1] for a in w) / len(w), sum(a[2] for a in w) / len(w))
            fc_used += 1
        rows.append(((f.integrated_x / dt, f.integrated_y / dt), g, f.quality, f.distance))
    if fc_used:
        print("flow message gyro is zero/NaN: used FC ATTITUDE rates for %d of %d samples"
              % (fc_used, len(rows)))
    if not rows:
        sys.exit("no OPTICAL_FLOW_RAD (flow sensor not publishing?)")
    q = sorted(r[2] for r in rows)
    d = sorted(r[3] for r in rows)
    print("%d samples, quality med %d (min %d), distance med %.2f m" %
          (len(rows), q[len(q) // 2], q[0], d[len(d) // 2]))
    act = [r for r in rows if math.hypot(*r[1]) > 0.3 and r[2] > 0]
    if len(act) < 20:
        sys.exit("only %d samples above 0.3 rad/s: rock harder or longer" % len(act))
    undo = tr(rot2(cur))
    raw = [(mul(undo, r[0]), r[1]) for r in act]
    res = []
    for code in ROTS:
        rc = rot2(code)
        e2, sx, sy, gx2, gy2 = 0.0, 0.0, 0.0, 0.0, 0.0
        for fr, g in raw:
            fx, fy = mul(rc, fr)
            e2 += (fx - g[0]) ** 2 + (fy - g[1]) ** 2
            sx += fx * g[0]
            sy += fy * g[1]
            gx2 += g[0] ** 2
            gy2 += g[1] ** 2
        res.append((math.sqrt(e2 / len(raw)), code, sx / gx2, sy / gy2))
    res.sort()
    print("%d active samples (> 0.3 rad/s). gain = flow/gyro per axis, want ~+1" % len(act))
    for e, code, kx, ky in res:
        print("  ROT %2d %-14s rms %.3f rad/s  gain x %+.2f y %+.2f%s" %
              (code, str(ROTS[code]), e, kx, ky, "  <- current" if code == cur else ""))
    print("best: SENS_FLOW_ROT %d" % res[0][1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["flow", "params"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--secs", type=float, default=25)
    ap.add_argument("--port", default=PORT)
    a = ap.parse_args()
    m = connect(a.port)
    if a.what == "params":
        dump_params(m, a.out or "params_dump.params")
    else:
        flow_test(m, a.secs)


if __name__ == "__main__":
    main()
