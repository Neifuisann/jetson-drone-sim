#!/usr/bin/env python3
"""Props-off bench test of a flow + rangefinder module on the PX4 Kakute H7, with spoken cues.

  python3 real/laptop/flow_bench_test.py run OUT.json [--port PORT] [--scale 1.0] [--mute]
  python3 real/laptop/flow_bench_test.py analyse A.json [B.json ...]

run: streams OPTICAL_FLOW_RAD (vehicle_optical_flow, 50 Hz), DISTANCE_SENSOR (50 Hz) and ATTITUDE
(FC body rates, 200 Hz) through these phases, speaking each instruction (spd-say) and waiting
SETUP_S between phases so the person can change the scene:

  texture_still 10 s  on the bench over a textured sheet (same spot each module, ~0.9 m)
  texture_rock  30 s  held ~1 m over the texture, roll then pitch, ~1 rad/s
  dark_still    10 s  room lights off (~10 lux on 2026-12-01), still over the texture
  dark_rock     15 s  same, gentle rock
  white_still   10 s  lights on, a plain white sheet under the sensor
  far           10 s  sensor pointed at something > 6 m away (what does "no return" read?)
  back           6 s  back over the floor

analyse: per phase, flow quality spread, flow |rate| percentiles and still std, flow-vs-FC-gyro
gain / correlation / rms for samples rotating > 0.3 rad/s (FC rates averaged over each flow window
on FC time, so modules that send no gyro or a zero gyro compare the same way), range spread and how
many readings sit at the declared max_distance (PX4 accepts rng <= max as valid). Several files
side by side compare modules (PB04 vs MTF-01P, 2026-12-01).

Why the FC gyro and not the message gyro: the PB04 sends 0.0, the MTF-01P sends NaN. Why spoken
cues and fixed phases: the person holds the drone with both hands (CLAUDE.md, record_loop.sh).
QGC must be closed (it holds the USB port). Read-only: sets no params.
"""
import argparse
import json
import math
import subprocess
import sys
import time

PORT = "/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00"
SETUP_S = 12
PHASES = [
    ("texture_still", 10, "Put the drone on the bench over the textured sheet, same spot as before, and keep it still."),
    ("texture_rock", 30, "Pick it up and hold it about one meter over the texture. Roll first, then pitch."),
    ("dark_still", 10, "Put it back on the bench over the texture. Turn the room lights off. Keep still."),
    ("dark_rock", 15, "Lights still off. Hold it up and rock gently, roll and pitch."),
    ("white_still", 10, "Lights on. Put the plain white sheet under the sensor, drone on the bench, keep still."),
    ("far", 10, "Point the sensor at something far away, more than six meters."),
    ("back", 6, "Point it back at the floor."),
]


def say(text, mute, wait=True):
    print("[%s] %s" % (time.strftime("%T"), text), flush=True)
    if not mute:
        subprocess.call(["spd-say"] + (["-w"] if wait else []) + ["-r", "-10", text])


def run(a):
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(a.port, baud=115200)
    if m.wait_heartbeat(timeout=10) is None:
        sys.exit("no heartbeat on %s (is QGC open?)" % a.port)
    for msg, us in ((106, 20000), (132, 20000), (30, 5000)):
        m.mav.command_long_send(m.target_system, m.target_component, 511, 0, msg, us, 0, 0, 0, 0, 0)
    # make sure both sensors are there before asking anyone to hold the drone
    seen, t0 = set(), time.time()
    while time.time() - t0 < 5 and len(seen) < 2:
        f = m.recv_match(type=["OPTICAL_FLOW_RAD", "DISTANCE_SENSOR"], blocking=True, timeout=1)
        if f is not None:
            seen.add(f.get_type())
    if len(seen) < 2:
        sys.exit("only %s arriving: check the module is powered and in PX4 MAVLink mode" % sorted(seen))
    data = {"meta": {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "scale": a.scale}}
    phases = [p for p in PHASES if not a.phases or p[0] in a.phases.split(",")]
    for name, secs, text in phases:
        say(text + " Starting in %d seconds." % SETUP_S, a.mute)
        t_end = time.time() + SETUP_S * a.scale
        while time.time() < t_end:
            m.recv_match(blocking=True, timeout=0.2)
        say("Recording " + name.replace("_", " "), a.mute, wait=False)
        rec = {"flow": [], "rng": [], "att": [], "max_distance": None}
        t0 = time.time()
        while time.time() - t0 < secs * a.scale:
            f = m.recv_match(type=["OPTICAL_FLOW_RAD", "DISTANCE_SENSOR", "ATTITUDE"], blocking=True, timeout=1)
            if f is None:
                continue
            t = f.get_type()
            if t == "ATTITUDE":
                rec["att"].append((f.time_boot_ms * 1000, f.rollspeed, f.pitchspeed))
            elif t == "DISTANCE_SENSOR":
                rec["rng"].append((f.time_boot_ms * 1000, f.current_distance / 100.0, f.signal_quality))
                rec["max_distance"] = f.max_distance / 100.0
            elif f.integration_time_us > 0:
                rec["flow"].append((f.time_usec, f.integration_time_us, f.integrated_x, f.integrated_y,
                                    f.quality, f.distance))
        data[name] = rec
        json.dump(data, open(a.out, "w"))  # after every phase: a stopped run keeps what it has
        print("  %s: %d flow, %d range, %d att (saved)" % (name, len(rec["flow"]), len(rec["rng"]), len(rec["att"])), flush=True)
    say("Test done. Thank you.", a.mute)
    print("saved", a.out)


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100.0 * len(v)))] if v else float("nan")


STILL_RATE = 0.02  # rad/s: above this the drone is being handled, not still
STILL_PAD = 15     # flow samples (0.3 s) dropped either side of any handling


def phase_stats(r, still=False):
    """still=True keeps only settled samples (the person placing the drone shows up as FC rate)."""
    att = r["att"]
    out = {}
    fl = r["flow"]
    if not fl:
        return out
    fx, fy, gx, gy, q, ts = [], [], [], [], [], []
    j = 0
    for t, it, ix, iy, qual, _ in fl:
        dt = it * 1e-6
        while j < len(att) and att[j][0] < t - it:
            j += 1
        w = [a for a in att[j:j + 20] if t - it <= a[0] <= t]
        fx.append(ix / dt)
        fy.append(iy / dt)
        q.append(qual)
        ts.append(t)
        gx.append(sum(a[1] for a in w) / len(w) if w else float("nan"))
        gy.append(sum(a[2] for a in w) / len(w) if w else float("nan"))
    if still:
        moving = [not (math.isfinite(a) and math.hypot(a, b) < STILL_RATE) for a, b in zip(gx, gy)]
        keep = [not any(moving[max(0, i - STILL_PAD):i + STILL_PAD + 1]) for i in range(len(moving))]
        if not any(keep):
            return {"n": 0}
        t_keep = [t for t, k in zip(ts, keep) if k]
        fx, fy, gx, gy, q = ([v for v, k in zip(arr, keep) if k] for arr in (fx, fy, gx, gy, q))
        # range samples inside the kept flow time span only
        r = dict(r)
        r["rng"] = [x for x in r["rng"] if t_keep[0] <= x[0] <= t_keep[-1]] or r["rng"]
        out["kept_s"] = len(fx) * 0.02
    n = len(fx)
    out["n"] = n
    out["q"] = (min(q), pct(q, 50), max(q), sum(1 for v in q if v == 0))
    out["fx"] = (pct([abs(v) for v in fx], 50), pct([abs(v) for v in fx], 90), max(abs(v) for v in fx))
    out["fy"] = (pct([abs(v) for v in fy], 50), pct([abs(v) for v in fy], 90), max(abs(v) for v in fy))
    mx, my = sum(fx) / n, sum(fy) / n
    out["std"] = (math.sqrt(sum((v - mx) ** 2 for v in fx) / n), math.sqrt(sum((v - my) ** 2 for v in fy) / n))
    g = [math.hypot(a, b) for a, b in zip(gx, gy) if math.isfinite(a)]
    out["gyro"] = (pct(g, 50), pct(g, 90))
    act = [i for i in range(n) if math.isfinite(gx[i]) and math.hypot(gx[i], gy[i]) > 0.3]
    if len(act) > 20:
        def corr(a, b):
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
            sa = math.sqrt(sum((x - ma) ** 2 for x in a))
            sb = math.sqrt(sum((y - mb) ** 2 for y in b))
            return sab / (sa * sb) if sa > 0 and sb > 0 else float("nan")
        ax, ay = [fx[i] for i in act], [fy[i] for i in act]
        bx, by = [gx[i] for i in act], [gy[i] for i in act]
        out["act"] = len(act)
        out["gain"] = (sum(x * y for x, y in zip(ax, bx)) / sum(y * y for y in bx),
                       sum(x * y for x, y in zip(ay, by)) / sum(y * y for y in by))
        out["corr"] = (corr(ax, bx), corr(ay, by))
        out["rms"] = math.sqrt(sum((ax[k] - bx[k]) ** 2 + (ay[k] - by[k]) ** 2 for k in range(len(act))) / len(act))
    d = [x[1] for x in r["rng"]]
    sq = [x[2] for x in r["rng"] if len(x) > 2]
    if d:
        md = r.get("max_distance")
        out["rng"] = (min(d), pct(d, 50), max(d), math.sqrt(sum((v - sum(d) / len(d)) ** 2 for v in d) / len(d)),
                      sum(1 for v in d if md and v >= md - 0.005), len(d), md)
        if sq:
            # PX4 DISTANCE_SENSOR stream: uORB -1 (unknown) -> 0, uORB 0 (bad, rejected by EKF2) -> 1
            out["rng_q0_at_max"] = (sum(1 for v, qq in zip(d, sq) if md and v >= md - 0.005 and qq == 1),
                                    sorted(set(sq)))
    return out


def lag_fit(r, lags=range(0, 205, 5)):
    """Flow delay: shift the FC gyro window back by L ms; the L with the best flow/gyro correlation is
    how much older the image is than its MAVLink arrival stamp, i.e. what EKF2_OF_DELAY should be.
    Uses samples rotating > 0.3 rad/s; returns (best_ms, corr, gain_x, gain_y, curve)."""
    att = r["att"]
    if not r["flow"] or not att:
        return None
    ta = [a[0] for a in att]
    import bisect
    curve = []
    for L in lags:
        xs, ys, gxs, gys = [], [], [], []
        for t, it, ix, iy, _, _ in r["flow"]:
            lo, hi = t - it - L * 1000, t - L * 1000
            i0, i1 = bisect.bisect_left(ta, lo), bisect.bisect_right(ta, hi)
            if i1 <= i0:
                continue
            gx = sum(a[1] for a in att[i0:i1]) / (i1 - i0)
            gy = sum(a[2] for a in att[i0:i1]) / (i1 - i0)
            if math.hypot(gx, gy) < 0.3:
                continue
            dt = it * 1e-6
            xs.append(ix / dt); ys.append(iy / dt); gxs.append(gx); gys.append(gy)
        if len(xs) < 50:
            continue
        a = xs + ys
        b = gxs + gys
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        c = sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
        kx = sum(p * q for p, q in zip(xs, gxs)) / sum(q * q for q in gxs)
        ky = sum(p * q for p, q in zip(ys, gys)) / sum(q * q for q in gys)
        curve.append((L, c, kx, ky))
    if not curve:
        return None
    best = max(curve, key=lambda v: abs(v[1]))
    return best[0], best[1], best[2], best[3], curve


def analyse(files):
    D = [(f, json.load(open(f))) for f in files]
    names = [p[0] for p in PHASES]
    for name in names:
        print("== %s" % name)
        for f, d in D:
            if name not in d:
                continue
            s = phase_stats(d[name], still=name.endswith("_still"))
            if not s or not s.get("n"):
                print("  %-28s no (settled) flow" % f.split("/")[-1][-28:])
                continue
            if "kept_s" in s:
                print("  %-28s settled part only: %.1f s kept" % (f.split("/")[-1][-28:], s["kept_s"]))
            line = "  %-28s n %4d  q min/med/max %3d/%3d/%3d (q=0: %d)  |fx| p50/p90 %.3f/%.3f  |fy| %.3f/%.3f  std %.3f/%.3f" % (
                f.split("/")[-1][-28:], s["n"], s["q"][0], s["q"][1], s["q"][2], s["q"][3],
                s["fx"][0], s["fx"][1], s["fy"][0], s["fy"][1], s["std"][0], s["std"][1])
            print(line)
            extra = "      gyro p50/p90 %.3f/%.3f" % s["gyro"]
            if "act" in s:
                extra += "  vs gyro (%d > 0.3 rad/s): gain %+.2f/%+.2f corr %.2f/%.2f rms %.3f" % (
                    s["act"], s["gain"][0], s["gain"][1], s["corr"][0], s["corr"][1], s["rms"])
            if "rng" in s:
                r = s["rng"]
                extra += "  range %.2f/%.2f/%.2f m std %.3f, at max (%.2f m): %d of %d" % (r[0], r[1], r[2], r[3], r[6] or float("nan"), r[4], r[5])
            if "rng_q0_at_max" in s:
                print("      range readings at max marked bad (EKF2 ignores): %d; quality values seen %s" % (s["rng_q0_at_max"][0], s["rng_q0_at_max"][1]))
            print(extra)
            if name.endswith("_rock"):
                lf = lag_fit(d[name])
                if lf:
                    c0 = [v for v in lf[4] if v[0] == 0]
                    print("      delay fit: best %d ms (corr %.3f, gain at best %+.2f/%+.2f; at 0 ms corr %.3f)" % (
                        lf[0], lf[1], lf[2], lf[3], c0[0][1] if c0 else float("nan")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "analyse"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--scale", type=float, default=1.0, help="scale all phase/setup times (smoke test)")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--phases", default="", help="comma list, e.g. texture_rock,far,back (default all)")
    a = ap.parse_args()
    if a.what == "run":
        a.out = a.files[0]
        run(a)
    else:
        analyse(a.files)


if __name__ == "__main__":
    main()
