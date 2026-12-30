#!/usr/bin/env python3
"""Offline Sensorless Single-Motor Failure Detector Simulator & Replay.

Mirrors the 100 Hz C++ FailureDetector::updateSensorlessMotorStatus() algorithm
for PX4 v1.17 (3-axis normalized model residual + gyroscopic coupling +
asymmetric rotor lag + dynamic command-rate uncertainty margin + per-motor
min_axis CUSUM + optional esc_status eRPM fast-path).

Supports replaying all 7 real Kakute H7 ULogs (read-only) plus Gazebo SITL
ULogs, verifying:
  - 0 false positives across all healthy flight segments
  - <= 120 ms detection latency and exact Motor-1 (0x01) isolation on
    log67 (1435.665 s), log82 (306.469 s), log86 (351.665 s), and gz_log67.

Usage:
  python3 scripts/sysid/detector_sim.py [--logs-dir /home/neifui/Desktop/jetson/data_bench/fclog] \
      [--extra-ulog logs/3motor_land/m2/gz_log67_baseline.ulg] [--json logs/3motor_land/m2/detector_replay.json]
"""
import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from pyulog import ULog

DEFAULT_LOGS_DIR = Path("/home/neifui/Desktop/jetson/data_bench/fclog")

# Default fault onsets for real logs (physical thrust-loss onset s, expected motor 1-based)
REAL_FAULTS = {
    "log67_flight.ulg": (1435.665, 1, 1435.60),
    "log79_20000101_000158.ulg": (None, None, None),
    "log80_20000101_000226.ulg": (None, None, None),
    "log82_20000101_070514.ulg": (306.469, 1, 306.40),
    "log83_20000101_070650.ulg": (None, None, None),
    "log85_20000101_070920.ulg": (None, None, None),
    "log86_20000101_070604.ulg": (351.665, 1, 351.55),
}


@dataclass
class DetectorParams:
    kr: float = 45.0
    kp: float = 45.0
    kt: float = 5.45
    tau_up: float = 0.050
    tau_dn: float = 0.040
    tau_y: float = 0.008
    ix: float = 0.0370
    iy: float = 0.0328
    iz: float = 0.0551
    gate: float = 0.130
    thr0: float = 0.120
    ctau: float = 0.050
    cusum: float = 0.0015
    act_min: float = 0.20
    f_min: float = 0.30
    u_drop_tol: float = 0.05
    decay_rate: float = 3.0


def load_rotor_geometry(u: ULog):
    """Compute normalized sr, sp, sz from CA_ROTOR0..3 params (same as ActuatorEffectivenessRotors)."""
    p = u.initial_parameters
    n = int(p.get("CA_ROTOR_COUNT", 4))
    if n != 4:
        return np.array([-1.0, 1.0, 1.0, -1.0]), np.array([1.0, -1.0, 1.0, -1.0]), np.ones(4)
    mx = np.zeros(4)
    my = np.zeros(4)
    fz = np.zeros(4)
    for i in range(4):
        px = float(p.get(f"CA_ROTOR{i}_PX", 0.0))
        py = float(p.get(f"CA_ROTOR{i}_PY", 0.0))
        pz = float(p.get(f"CA_ROTOR{i}_PZ", 0.0))
        ax = float(p.get(f"CA_ROTOR{i}_AX", 0.0))
        ay = float(p.get(f"CA_ROTOR{i}_AY", 0.0))
        az = float(p.get(f"CA_ROTOR{i}_AZ", -1.0))
        ct = float(p.get(f"CA_ROTOR{i}_CT", 6.5))
        pos = np.array([px, py, pz])
        axis = np.array([ax, ay, az])
        norm = np.linalg.norm(axis)
        if norm > 1e-6:
            axis = axis / norm
        m = ct * np.cross(pos, axis)
        mx[i] = m[0]
        my[i] = m[1]
        fz[i] = -ct * axis[2]
    sr = mx / max(1e-6, np.max(np.abs(mx)))
    sp = my / max(1e-6, np.max(np.abs(my)))
    sz = fz / max(1e-6, np.max(np.abs(fz)))
    return sr, sp, sz


def run_detector_on_ulog(path: Path, params: DetectorParams, accel_source: str = "vehicle_acceleration", return_trace: bool = False):
    u = ULog(str(path))
    D = {d.name: d.data for d in u.data_list if d.multi_id == 0}
    sr, sp, sz = load_rotor_geometry(u)

    av = D["vehicle_angular_velocity"]
    tav = av["timestamp"] / 1e6
    wx_arr = av["xyz[0]"]
    wy_arr = av["xyz[1]"]
    wz_arr = av["xyz[2]"]
    ax_rot_arr = av["xyz_derivative[0]"]
    ay_rot_arr = av["xyz_derivative[1]"]

    am = D["actuator_motors"]
    tm = am["timestamp"] / 1e6
    u_raw = np.vstack([np.clip(np.nan_to_num(am[f"control[{i}]"], nan=0.0), 0.0, 1.0) for i in range(4)]).T

    aa = D["actuator_armed"]
    ta = aa["timestamp"] / 1e6
    armed_arr = aa["armed"].astype(bool)
    kill_arr = aa["kill"].astype(bool)
    lockdown_arr = aa["lockdown"].astype(bool) if "lockdown" in aa else np.zeros_like(kill_arr)
    term_arr = aa["termination"].astype(bool) if "termination" in aa else np.zeros_like(kill_arr)

    ld = D["vehicle_land_detected"]
    tl = ld["timestamp"] / 1e6
    landed_arr = ld["landed"].astype(bool)

    sc = D["sensor_combined"]
    tsc = sc["timestamp"] / 1e6
    aclip_arr = sc["accelerometer_clipping"].astype(int) if "accelerometer_clipping" in sc else np.zeros(len(tsc), dtype=int)
    gclip_arr = sc["gyro_clipping"].astype(int) if "gyro_clipping" in sc else np.zeros(len(tsc), dtype=int)

    if accel_source == "vehicle_acceleration" and "vehicle_acceleration" in D:
        va = D["vehicle_acceleration"]
        tva = va["timestamp"] / 1e6
        az_arr = va["xyz[2]"]
    else:
        tva = tsc
        az_arr = sc["accelerometer_m_s2[2]"]

    # ZOH lookup pointers onto vehicle_angular_velocity timeline (matches 100 Hz ULog / Commander tick)
    idx_m = np.clip(np.searchsorted(tm, tav, side="right") - 1, 0, len(tm) - 1)
    idx_a = np.clip(np.searchsorted(ta, tav, side="right") - 1, 0, len(ta) - 1)
    idx_l = np.clip(np.searchsorted(tl, tav, side="right") - 1, 0, len(tl) - 1)
    idx_va = np.clip(np.searchsorted(tva, tav, side="right") - 1, 0, len(tva) - 1)
    idx_sc = np.clip(np.searchsorted(tsc, tav, side="right") - 1, 0, len(tsc) - 1)

    kg_x = (params.iz - params.iy) / params.ix
    kg_y = (params.ix - params.iz) / params.iy

    f = np.zeros(4, dtype=float)
    cusum = np.zeros(4, dtype=float)
    axf = 0.0
    ayf = 0.0
    aupf = 9.81
    prev_t = None
    was_armed = False

    n = len(tav)
    cusum_trace = np.zeros((n, 4), dtype=float) if return_trace else None
    proj_trace = np.zeros((n, 4), dtype=float) if return_trace else None
    ok_trace = np.zeros(n, dtype=bool) if return_trace else None

    triggers = []  # list of (t, motor_1based, max_cusum)
    latched_mask = 0

    for idx in range(n):
        t = float(tav[idx])
        dt = 0.01 if prev_t is None else float(np.clip(t - prev_t, 0.002, 0.05))
        prev_t = t

        ia = idx_a[idx]
        armed = bool(armed_arr[ia])
        kill = bool(kill_arr[ia])
        lockdown = bool(lockdown_arr[ia])
        term = bool(term_arr[ia])
        landed = bool(landed_arr[idx_l[idx]])

        u = u_raw[idx_m[idx]]
        ax_meas = float(ax_rot_arr[idx])
        ay_meas = float(ay_rot_arr[idx])
        aup_meas = float(-az_arr[idx_va[idx]])
        wx = float(wx_arr[idx])
        wy = float(wy_arr[idx])
        wz = float(wz_arr[idx])

        aclip = int(aclip_arr[idx_sc[idx]])
        gclip = int(gclip_arr[idx_sc[idx]])

        if not armed:
            if was_armed:
                latched_mask = 0
            was_armed = False
            f[:] = 0.0
            cusum[:] = 0.0
            axf = ax_meas
            ayf = ay_meas
            aupf = aup_meas
            continue
        was_armed = True

        # Update rotor thrust filter continuously even before liftoff
        f_prev = f.copy()
        for j in range(4):
            tau = params.tau_up if u[j] >= f[j] else params.tau_dn
            a_f = dt / (tau + dt)
            f[j] += a_f * (u[j] - f[j])
        df = (f - f_prev) / dt
        dfr = abs(float(np.dot(sr, df)))
        dfp = abs(float(np.dot(sp, df)))
        dfz = abs(float(np.dot(sz, df)))

        if params.tau_y > 1e-5:
            ay_alpha = dt / (params.tau_y + dt)
            axf += ay_alpha * (ax_meas - axf)
            ayf += ay_alpha * (ay_meas - ayf)
            aupf += ay_alpha * (aup_meas - aupf)
        else:
            axf, ayf, aupf = ax_meas, ay_meas, aup_meas

        ok = (
            (not kill)
            and (not lockdown)
            and (not term)
            and (not landed)
            and (float(np.mean(u)) > params.act_min)
            and (aclip == 0)
            and (gclip == 0)
        )
        if return_trace:
            ok_trace[idx] = ok

        if not ok:
            cusum[:] = 0.0
            continue

        ax_hat = params.kr * float(np.dot(sr, f)) - kg_x * wy * wz
        ay_hat = params.kp * float(np.dot(sp, f)) - kg_y * wx * wz
        aup_hat = params.kt * float(np.dot(sz, f))

        ex = (ax_hat - axf) / params.kr
        ey = (ay_hat - ayf) / params.kp
        ez = (aup_hat - aupf) / params.kt

        thr_dyn = params.thr0 + params.ctau * (0.5 * dfr + 0.5 * dfp + 0.25 * dfz)

        for k in range(4):
            rk = sr[k] * ex
            pk = sp[k] * ey
            zk = ez
            proj = 0.35 * rk + 0.35 * pk + 0.30 * zk
            if return_trace:
                proj_trace[idx, k] = proj
            gate_ok = (min(rk, pk, zk) > params.gate) and (f[k] > params.f_min) and (u[k] >= f[k] - params.u_drop_tol)
            if gate_ok and (proj > thr_dyn):
                cusum[k] += (proj - thr_dyn) * dt
            else:
                cusum[k] = max(0.0, cusum[k] - params.decay_rate * dt)

        if return_trace:
            cusum_trace[idx, :] = cusum

        if latched_mask == 0 and np.max(cusum) >= params.cusum:
            k_best = int(np.argmax(cusum))
            latched_mask = 1 << k_best
            triggers.append((t, k_best + 1, float(cusum[k_best])))

    out = {
        "file": path.name,
        "triggers": [{"t_s": round(t, 4), "motor_1based": m, "mask_hex": hex(1 << (m - 1)), "cusum": round(c, 5)} for t, m, c in triggers],
    }
    if return_trace:
        out["trace"] = {
            "t": tav,
            "cusum": cusum_trace,
            "proj": proj_trace,
            "ok": ok_trace,
            "u": u_raw[idx_m],
        }
    return out


def evaluate_all(logs_dir: Path, params: DetectorParams, extra_ulogs=None):
    rows = []
    for fname, (t_onset, exp_motor, healthy_end) in REAL_FAULTS.items():
        path = logs_dir / fname
        res = run_detector_on_ulog(path, params, return_trace=True)
        tr = res["trace"]
        t = tr["t"]
        cu = tr["cusum"]

        if healthy_end is not None:
            h_mask = t <= healthy_end
        else:
            h_mask = np.ones_like(t, dtype=bool)
        healthy_max_cu = float(np.max(cu[h_mask])) if np.any(h_mask) else 0.0
        healthy_fp = [tg for tg in res["triggers"] if healthy_end is None or tg["t_s"] <= healthy_end]

        det = res["triggers"][0] if res["triggers"] else None
        latency_ms = None
        if t_onset is not None and det is not None:
            latency_ms = round((det["t_s"] - t_onset) * 1000.0, 1)

        rows.append({
            "file": fname,
            "expected_fault": f"M{exp_motor}@{t_onset}s" if t_onset else "none",
            "healthy_end_s": healthy_end,
            "healthy_max_cusum": round(healthy_max_cu, 5),
            "healthy_fp_count": len(healthy_fp),
            "detected": det,
            "latency_ms": latency_ms,
        })

    if extra_ulogs:
        for spec in extra_ulogs:
            # Allow path or path@t_onset
            path_s, _, onset_s = str(spec).partition("@")
            path = Path(path_s)
            t_onset = float(onset_s) if onset_s else None
            res = run_detector_on_ulog(path, params, return_trace=True)
            tr = res["trace"]
            t = tr["t"]
            cu = tr["cusum"]
            h_mask = (t <= t_onset - 0.05) if t_onset else np.ones_like(t, dtype=bool)
            healthy_max_cu = float(np.max(cu[h_mask])) if np.any(h_mask) else 0.0
            healthy_fp = [tg for tg in res["triggers"] if t_onset is None or tg["t_s"] <= t_onset - 0.05]
            det = res["triggers"][0] if res["triggers"] else None
            latency_ms = round((det["t_s"] - t_onset) * 1000.0, 1) if (t_onset and det) else None
            rows.append({
                "file": path.name,
                "expected_fault": f"M1@{t_onset}s" if t_onset else "unknown",
                "healthy_end_s": round(t_onset - 0.05, 3) if t_onset else None,
                "healthy_max_cusum": round(healthy_max_cu, 5),
                "healthy_fp_count": len(healthy_fp),
                "detected": det,
                "latency_ms": latency_ms,
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    ap.add_argument("--extra-ulog", action="append", default=[], help="Optional extra ULog path (or path@t_onset_s)")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    params = DetectorParams()
    rows = evaluate_all(args.logs_dir, params, args.extra_ulog)

    print("DetectorParams:", asdict(params))
    all_ok = True
    for r in rows:
        det = r["detected"]
        det_str = f"M{det['motor_1based']}@{det['t_s']}s ({det['mask_hex']})" if det else "None"
        lat_str = f"{r['latency_ms']} ms" if r["latency_ms"] is not None else "—"
        print(
            f"  {r['file']:28s} | healthy_max_S={r['healthy_max_cusum']:.5f} (FP={r['healthy_fp_count']}) "
            f"| expected={r['expected_fault']:15s} | det={det_str:24s} | lat={lat_str}"
        )
        if r["healthy_fp_count"] > 0:
            all_ok = False
        if r["expected_fault"].startswith("M") and (det is None or det["motor_1based"] != 1 or r["latency_ms"] > 120.0):
            all_ok = False

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"params": asdict(params), "results": rows}, indent=2))
        print(f"Wrote {args.json}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
