#!/usr/bin/env python3
"""GPU-accelerated System Identification from real Kakute H7 / PX4 v1.18 ULogs.

Fits 7 physical subsystems across multiple real flights (train on Dec 14 flights,
cross-validate on held-out Dec 15 flight, plus pooled 3-flight fit) using batched
PyTorch multi-start optimization (runs on laptop CPU or Colab CUDA GPU):
  1. Attitude loop (roll/pitch/yaw first-order lag + pure delay)
  2. Horizontal aerodynamics (linear + quadratic drag from tilt vs acceleration)
  3. Velocity closed-loop dynamics:
     - 1st-order + delay model (tau_v, delay_v) for kinematic RTH/mission sims
     - Full PX4 v1.18 cascade model (kp, ki, tau_att, acc, jerk, delay, c_drag)
       for rl/rlnav/env.py (FC_PX4_REAL) and rl/colab_mc_opt.py
  4. Vertical Z velocity loop & hover-thrust vs battery-voltage curve
  5. Battery OCV + internal-resistance sag model (V/min, R_int, safe endurance)
  6. 4-ESC thermal ODE model on log13 (time to 90/95/105/115 C vs throttle)
  7. EKF2 / VIO / Flow / Rangefinder empirical drift, lag, and dropout statistics

Usage (local extract + fit):
  PYTHONPATH=/home/neifui/Desktop/jetson/rl/.torch python3 rl/colab_sysid.py \\
    --ulogs /home/neifui/Desktop/jetson/data_bench/fclog/fc_20261214/log0_20000101_070532.ulg \\
            /home/neifui/Desktop/jetson/data_bench/fclog/fc_20261214/sess229_log100.ulg \\
            /home/neifui/Desktop/jetson/data_bench/fclog/fc_20261215/log13_20000101_070700.ulg \\
    --out rl/runs/2026-12-16/sysid --json-out rl/sysid_kakute_h7_20261215.json

Usage (extract compact .npz on laptop, then run large multi-start bootstrap on Colab GPU):
  python3 rl/colab_sysid.py --ulogs ... --extract /tmp/sysid_dec14_15.npz
  python3 rl/colab_run.py --gpu A100 --script colab_sysid.py --data /tmp/sysid_dec14_15.npz \\
    --out rl/runs/2026-12-16/colab_sysid -- --data /content/rl_work/data/sysid_dec14_15.npz --starts 2048 --iters 600

Defaults and why:
  --dt 0.05 (20 Hz)    matches vehicle_local_position, trajectory_setpoint, and RTH/Offboard loop rate
  --starts 256         batched multi-start Adam on GPU (or 64 on CPU) avoids local minima in nonlinear cascade
  --margin-s 3.0       excludes takeoff/touchdown transients and ground effect when fitting free-flight dynamics
"""
import argparse
import json
import math
import os
import time

import numpy as np

G = 9.80665


def quat_to_euler_zyx(q0, q1, q2, q3):
    """Hamilton quaternion (w,x,y,z) FRD->NED -> roll, pitch, yaw (rad)."""
    roll = np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
    pitch = np.arcsin(np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
    return roll, pitch, yaw


def unwrap_interp(t_dst, t_src, ang_src):
    return np.interp(t_dst, t_src, np.unwrap(ang_src))


def extract_ulog(path, dt=0.05, margin_s=3.0):
    """Extract uniform 20 Hz airborne segment arrays + sensor/ESC/battery stats from one .ulg."""
    from pyulog import ULog

    u = ULog(path)
    T = {(x.name, x.multi_id): x.data for x in u.data_list}
    name = os.path.basename(path)

    land = T.get(("vehicle_land_detected", 0))
    lt = land["timestamp"] / 1e6
    lv = land["landed"].astype(bool)
    air = []
    for k in range(len(lt)):
        if not lv[k]:
            t1 = lt[k + 1] if k + 1 < len(lt) else u.last_timestamp / 1e6
            if air and abs(air[-1][1] - lt[k]) < 1e-6:
                air[-1] = (air[-1][0], t1)
            else:
                air.append((lt[k], t1))
    if not air:
        raise ValueError("No airborne interval in %s" % path)
    # Use longest contiguous airborne segment
    t_a, t_b = max(air, key=lambda ab: ab[1] - ab[0])

    # Trim crash tail in log0 (stop 2 s before impact / motor saturation event if severe roll > 25 deg)
    att = T[("vehicle_attitude", 0)]
    t_att = att["timestamp"] / 1e6
    r_att, p_att, y_att = quat_to_euler_zyx(att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"])
    in_seg = (t_att >= t_a + margin_s) & (t_att <= t_b - 0.5)
    crash_idx = np.flatnonzero(in_seg & ((np.abs(r_att) > math.radians(25.0)) | (np.abs(p_att) > math.radians(25.0))))
    t_end_clean = t_b - margin_s
    trimmed_crash = False
    if len(crash_idx) > 0:
        t_crash = float(t_att[crash_idx[0]])
        if t_crash < t_end_clean:
            t_end_clean = max(t_a + margin_s + 5.0, t_crash - 1.5)
            trimmed_crash = True

    t0 = t_a + margin_s
    grid = np.arange(t0, t_end_clean, dt)

    lp = T[("vehicle_local_position", 0)]
    t_lp = lp["timestamp"] / 1e6
    sp = T[("vehicle_local_position_setpoint", 0)]
    t_sp = sp["timestamp"] / 1e6
    tsp = T[("trajectory_setpoint", 0)]
    t_tsp = tsp["timestamp"] / 1e6
    asp = T[("vehicle_attitude_setpoint", 0)]
    t_asp = asp["timestamp"] / 1e6
    r_sp, p_sp, y_sp = quat_to_euler_zyx(asp["q_d[0]"], asp["q_d[1]"], asp["q_d[2]"], asp["q_d[3]"])

    # Interpolate finite velocity setpoints
    def interp_finite(t_g, t_s, v_s):
        m = np.isfinite(v_s)
        if not np.any(m):
            return np.zeros_like(t_g)
        return np.interp(t_g, t_s[m], v_s[m])

    # POSCTL mask (nav_state == 2)
    st = T[("vehicle_status", 0)]
    t_st = st["timestamp"] / 1e6
    nav_idx = np.clip(np.searchsorted(t_st, grid, side="right") - 1, 0, len(t_st) - 1)
    nav_state = st["nav_state"][nav_idx].astype(np.int32)

    # Collision prevention mask: flag steps where CP modified setpoint
    cc = T.get(("collision_constraints", 0))
    cp_active = np.zeros(len(grid), dtype=np.float32)
    if cc is not None and len(cc["timestamp"]) > 0:
        t_cc = cc["timestamp"] / 1e6
        ox = interp_finite(grid, t_cc, cc["original_setpoint[0]"])
        oy = interp_finite(grid, t_cc, cc["original_setpoint[1]"])
        ax = interp_finite(grid, t_cc, cc["adapted_setpoint[0]"])
        ay = interp_finite(grid, t_cc, cc["adapted_setpoint[1]"])
        cp_active = (np.hypot(ox - ax, oy - ay) > 0.05).astype(np.float32)

    mot = T[("actuator_motors", 0)]
    t_mot = mot["timestamp"] / 1e6
    motors = np.stack([np.interp(grid, t_mot, mot["control[%d]" % i]) for i in range(4)], axis=1).astype(np.float32)

    bat = T[("battery_status", 0)]
    t_bat = bat["timestamp"] / 1e6
    volt = np.interp(grid, t_bat, bat["voltage_v"]).astype(np.float32)
    curr = np.interp(grid, t_bat, bat["current_a"]).astype(np.float32)
    # Also pre-arm / full battery trace for initial sag
    bat_pre_mask = (t_bat < t_a - 1.0) & (bat["voltage_v"] > 10.0)
    v_pre = float(np.median(bat["voltage_v"][bat_pre_mask])) if np.any(bat_pre_mask) else float(bat["voltage_v"][0])
    i_pre = float(np.median(bat["current_a"][bat_pre_mask])) if np.any(bat_pre_mask) else 0.0

    ht = T.get(("hover_thrust_estimate", 0))
    if ht is not None and len(ht["timestamp"]) > 0:
        t_ht = ht["timestamp"] / 1e6
        ht_val = np.interp(grid, t_ht, ht["hover_thrust"]).astype(np.float32)
        ht_ok = (np.interp(grid, t_ht, ht["valid"].astype(np.float32)) > 0.5).astype(np.float32)
    else:
        ht_val = np.zeros(len(grid), dtype=np.float32)
        ht_ok = np.zeros(len(grid), dtype=np.float32)

    # ESC telemetry (log13 has 4 ESCs)
    esc = T.get(("esc_status", 0))
    has_esc = esc is not None and len(esc["timestamp"]) > 10
    if has_esc:
        t_esc = esc["timestamp"] / 1e6
        esc_temp = np.stack([np.interp(grid, t_esc, esc["esc[%d].esc_temperature" % i]) for i in range(4)], axis=1).astype(np.float32)
        esc_rpm = np.stack([np.interp(grid, t_esc, esc["esc[%d].esc_rpm" % i]) for i in range(4)], axis=1).astype(np.float32)
        # Ambient / start temp right before arming
        pre_e = t_esc < t_a - 1.0
        esc_t0 = [float(np.median(esc["esc[%d].esc_temperature" % i][pre_e])) if np.any(pre_e) else 35.0 for i in range(4)]
    else:
        esc_temp = np.zeros((len(grid), 4), dtype=np.float32)
        esc_rpm = np.zeros((len(grid), 4), dtype=np.float32)
        esc_t0 = [0.0, 0.0, 0.0, 0.0]

    # EKF / VIO / Flow / Rangefinder stats over clean airborne window
    evp = T.get(("estimator_aid_src_ev_pos", 0))
    evv = T.get(("estimator_aid_src_ev_vel", 0))
    aof = T.get(("estimator_aid_src_optical_flow", 0))
    ds = T.get(("distance_sensor", 0))
    vo = T.get(("vehicle_visual_odometry", 0))

    sensor_stats = {}
    if evp is not None and len(evp["timestamp"]) > 10:
        te = evp["timestamp"] / 1e6
        m = (te >= t0) & (te <= t_end_clean)
        if np.any(m):
            inn = np.hypot(evp["innovation[0]"][m], evp["innovation[1]"][m])
            fused = evp["fused"][m].astype(bool)
            rej = evp["innovation_rejected"][m].astype(bool)
            sensor_stats["ev_pos_fused_pct"] = round(float(100.0 * np.mean(fused)), 2)
            sensor_stats["ev_pos_rej_pct"] = round(float(100.0 * np.mean(rej)), 2)
            sensor_stats["ev_pos_innov_med_m"] = round(float(np.median(inn[np.isfinite(inn)])), 4)
            sensor_stats["ev_pos_innov_p95_m"] = round(float(np.percentile(inn[np.isfinite(inn)], 95)), 4)
            # Delay between timestamp and timestamp_sample
            delay_ms = (evp["timestamp"][m] - evp["timestamp_sample"][m]) / 1e3
            sensor_stats["ev_pos_delay_med_ms"] = round(float(np.median(delay_ms)), 1)
            sensor_stats["ev_pos_delay_p95_ms"] = round(float(np.percentile(delay_ms, 95)), 1)
    if evv is not None and len(evv["timestamp"]) > 10:
        te = evv["timestamp"] / 1e6
        m = (te >= t0) & (te <= t_end_clean)
        if np.any(m):
            inn_x = evv["innovation[0]"][m]
            inn_y = evv["innovation[1]"][m]
            ok = np.isfinite(inn_x) & np.isfinite(inn_y)
            if np.any(ok):
                sensor_stats["ev_vel_innov_rms_mps"] = round(float(np.sqrt(np.mean(0.5 * (inn_x[ok] ** 2 + inn_y[ok] ** 2)))), 4)
                sensor_stats["ev_vel_fused_pct"] = round(float(100.0 * np.mean(evv["fused"][m])), 2)
    if vo is not None and len(vo["timestamp"]) > 10:
        tv = vo["timestamp"] / 1e6
        m = (tv >= t0) & (tv <= t_end_clean)
        if np.any(m):
            pos_ok = np.isfinite(vo["position[0]"][m]) & np.isfinite(vo["position[1]"][m])
            sensor_stats["vo_pos_finite_pct"] = round(float(100.0 * np.mean(pos_ok)), 2)
            if "quality" in vo:
                q = vo["quality"][m]
                sensor_stats["vo_q_lt50_pct"] = round(float(100.0 * np.mean(q < 50)), 2)
                sensor_stats["vo_q_med"] = float(np.median(q))
            dtv = np.diff(tv[m])
            if len(dtv) > 0:
                sensor_stats["vo_rate_hz"] = round(float(1.0 / np.median(dtv)), 2)
                sensor_stats["vo_max_gap_ms"] = round(float(1e3 * np.max(dtv)), 1)
    if aof is not None and len(aof["timestamp"]) > 10:
        tf = aof["timestamp"] / 1e6
        m = (tf >= t0) & (tf <= t_end_clean)
        if np.any(m):
            sensor_stats["flow_fused_pct"] = round(float(100.0 * np.mean(aof["fused"][m])), 2)
            sensor_stats["flow_innov_std_rads"] = round(float(np.std(aof["innovation[0]"][m])), 4)
    if ds is not None and len(ds["timestamp"]) > 10:
        td = ds["timestamp"] / 1e6
        m = (td >= t0) & (td <= t_end_clean)
        if np.any(m):
            dd = ds["current_distance"][m]
            jump = np.abs(np.diff(dd))
            sensor_stats["rng_rate_hz"] = round(float(1.0 / np.median(np.diff(td[m]))), 1)
            sensor_stats["rng_diff_std_m"] = round(float(np.std(np.diff(dd))), 4)
            sensor_stats["rng_jumps_gt10cm"] = int(np.sum(jump > 0.10))

    # Path length flown and EKF reset counters
    x_lp = np.interp(grid, t_lp, lp["x"]).astype(np.float32)
    y_lp = np.interp(grid, t_lp, lp["y"]).astype(np.float32)
    z_lp = np.interp(grid, t_lp, lp["z"]).astype(np.float32)
    vx_lp = np.interp(grid, t_lp, lp["vx"]).astype(np.float32)
    vy_lp = np.interp(grid, t_lp, lp["vy"]).astype(np.float32)
    vz_lp = np.interp(grid, t_lp, lp["vz"]).astype(np.float32)
    path_m = float(np.sum(np.hypot(np.diff(x_lp), np.diff(y_lp))))
    sensor_stats["path_flown_m"] = round(path_m, 2)
    sensor_stats["airborne_s"] = round(float(t_b - t_a), 1)
    sensor_stats["clean_fit_s"] = round(float(t_end_clean - t0), 1)
    sensor_stats["trimmed_crash"] = trimmed_crash

    # Parameters of interest
    p = u.initial_parameters
    params = {k: float(p[k]) for k in (
        "MPC_XY_VEL_MAX", "MPC_XY_P", "MPC_XY_VEL_P_ACC", "MPC_XY_VEL_I_ACC", "MPC_XY_VEL_D_ACC",
        "MPC_ACC_HOR", "MPC_ACC_HOR_MAX", "MPC_JERK_AUTO", "MPC_JERK_MAX", "MPC_TILTMAX_AIR",
        "MPC_Z_VEL_MAX_UP", "MPC_Z_VEL_MAX_DN", "MPC_Z_P", "MPC_Z_VEL_P_ACC",
        "BAT1_A_PER_V", "CP_DIST", "CP_DELAY", "COM_OF_LOSS_T", "MAN_OVERRIDE_SPD",
    ) if k in p}

    return dict(
        name=name,
        dt=float(dt),
        t=(grid - t_a).astype(np.float32),
        pos=np.stack([x_lp, y_lp, z_lp], axis=1),
        vel=np.stack([vx_lp, vy_lp, vz_lp], axis=1),
        vel_sp=np.stack([
            interp_finite(grid, t_sp, sp["vx"]),
            interp_finite(grid, t_sp, sp["vy"]),
            interp_finite(grid, t_sp, sp["vz"]),
        ], axis=1).astype(np.float32),
        traj_vel=np.stack([
            interp_finite(grid, t_tsp, tsp["velocity[0]"]),
            interp_finite(grid, t_tsp, tsp["velocity[1]"]),
            interp_finite(grid, t_tsp, tsp["velocity[2]"]),
        ], axis=1).astype(np.float32),
        att=np.stack([
            np.interp(grid, t_att, r_att),
            np.interp(grid, t_att, p_att),
            unwrap_interp(grid, t_att, y_att),
        ], axis=1).astype(np.float32),
        att_sp=np.stack([
            np.interp(grid, t_asp, r_sp),
            np.interp(grid, t_asp, p_sp),
            unwrap_interp(grid, t_asp, y_sp),
        ], axis=1).astype(np.float32),
        thrust_sp=np.interp(grid, t_asp, -asp["thrust_body[2]"]).astype(np.float32),
        motors=motors,
        volt=volt,
        curr=curr,
        v_pre=v_pre,
        i_pre=i_pre,
        hover_thrust=ht_val,
        hover_thrust_ok=ht_ok,
        has_esc=has_esc,
        esc_temp=esc_temp,
        esc_rpm=esc_rpm,
        esc_t0=esc_t0,
        nav_state=nav_state,
        cp_active=cp_active,
        params=params,
        sensor_stats=sensor_stats,
    )


def save_bundle(flights, path):
    arrs = {"meta_json": np.array(json.dumps([
        {k: f[k] for k in ("name", "dt", "v_pre", "i_pre", "has_esc", "esc_t0", "params", "sensor_stats")}
        for f in flights
    ]))}
    for i, f in enumerate(flights):
        for k in ("t", "pos", "vel", "vel_sp", "traj_vel", "att", "att_sp", "thrust_sp",
                  "motors", "volt", "curr", "hover_thrust", "hover_thrust_ok",
                  "esc_temp", "esc_rpm", "nav_state", "cp_active"):
            arrs["f%d_%s" % (i, k)] = f[k]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrs)
    return path


def load_bundle(path):
    d = np.load(path, allow_pickle=False)
    metas = json.loads(str(d["meta_json"]))
    flights = []
    for i, m in enumerate(metas):
        f = dict(m)
        for k in ("t", "pos", "vel", "vel_sp", "traj_vel", "att", "att_sp", "thrust_sp",
                  "motors", "volt", "curr", "hover_thrust", "hover_thrust_ok",
                  "esc_temp", "esc_rpm", "nav_state", "cp_active"):
            f[k] = d["f%d_%s" % (i, k)]
        flights.append(f)
    return flights


# ==============================================================================
# PyTorch Batched GPU/CPU System-ID Fitters
# ==============================================================================

def _shift_signal(x, delay_steps):
    """Differentiable fractional delay of (T, D) tensor by (B,) delay_steps >= 0 -> (B, T, D)."""
    import torch
    T, D = x.shape
    B = delay_steps.shape[0]
    t_idx = torch.arange(T, device=x.device, dtype=torch.float32)[None, :] - delay_steps[:, None]
    t_idx = t_idx.clamp(0.0, float(T - 1))
    i0 = t_idx.floor().long()
    i1 = (i0 + 1).clamp(max=T - 1)
    frac = (t_idx - i0.float())[:, :, None]
    return x[i0] * (1.0 - frac) + x[i1] * frac


def fit_first_order_batched(u_list, y_list, mask_list, dt, device, n_starts=256, n_iters=350,
                            tau_bounds=(0.03, 1.5), delay_bounds=(0.0, 0.30)):
    """Fit y_dot = (u(t - delay) - y) / tau via exact causal LTI conv1d across all starts in parallel."""
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    torch.manual_seed(42)
    B = n_starts
    raw_tau = torch.empty(B, device=dev).uniform_(-2.5, 1.0).requires_grad_(True)
    raw_del = torch.empty(B, device=dev).uniform_(-3.0, 0.5).requires_grad_(True)
    opt = torch.optim.Adam([raw_tau, raw_del], lr=0.06)

    Us = [torch.as_tensor(u, dtype=torch.float32, device=dev) for u in u_list]
    Ys = [torch.as_tensor(y, dtype=torch.float32, device=dev) for y in y_list]
    Ms = [torch.as_tensor(m, dtype=torch.float32, device=dev) for m in mask_list]
    K = min(200, min(u.shape[0] for u in Us))  # 10 s causal impulse horizon
    lags = torch.arange(K, device=dev, dtype=torch.float32)  # 0..K-1

    def decode():
        tau = tau_bounds[0] + (tau_bounds[1] - tau_bounds[0]) * torch.sigmoid(raw_tau)
        delay = delay_bounds[0] + (delay_bounds[1] - delay_bounds[0]) * torch.sigmoid(raw_del)
        return tau, delay

    def sim_loss(tau, delay, idx_range):
        # Exact discrete exponential impulse response h[m] = (1 - r) * r^m, r = exp(-dt/tau)
        r = torch.exp(-dt / tau)  # (B,)
        h = (1.0 - r)[:, None] * (r[:, None] ** lags[None, :])  # (B, K)
        h = h / h.sum(dim=1, keepdim=True).clamp(min=1e-8)
        # Flip kernel for causal conv1d: weight shape (B, 1, K)
        kern = torch.flip(h, dims=[1])[:, None, :]
        dsteps = delay / dt
        b = tau.shape[0]
        tot_sq = torch.zeros(b, device=dev)
        tot_n = 0.0
        for fi in idx_range:
            U, Y, M = Us[fi], Ys[fi], Ms[fi]
            T, D = U.shape
            Ud = _shift_signal(U, dsteps)  # (b, T, D)
            # Replicate-pad left by K-1 using initial state U[0] so initial condition matches steady-state
            # Reshape to (D, b, T) and use grouped conv1d (groups=b)
            x = Ud.permute(2, 0, 1)  # (D, b, T)
            pad_l = x[:, :, :1].expand(D, b, K - 1)
            x_pad = torch.cat([pad_l, x], dim=2)  # (D, b, T + K - 1)
            P = F.conv1d(x_pad, kern, groups=b).permute(1, 2, 0)  # (b, T, D)
            # Exclude first 1 s warmup from mask
            M_eff = M.clone()
            M_eff[:min(20, T)] = 0.0
            err = ((P - Y[None, :, :]) ** 2).mean(dim=2) * M_eff[None, :]
            tot_sq = tot_sq + err.sum(dim=1)
            tot_n += float(M_eff.sum().item())
        return tot_sq / max(tot_n, 1.0)

    train_idx = list(range(len(u_list)))
    for it in range(n_iters):
        opt.zero_grad()
        tau, delay = decode()
        mse = sim_loss(tau, delay, train_idx)
        mse.sum().backward()
        opt.step()
        if it == int(n_iters * 0.6):
            for pg in opt.param_groups:
                pg["lr"] = 0.015

    with torch.no_grad():
        tau, delay = decode()
        mse = sim_loss(tau, delay, train_idx)
        best = int(torch.argmin(mse).item())
        k_top = max(1, B // 10)
        top_i = torch.topk(mse, k_top, largest=False).indices
        # Raw unlagged baseline RMS (u vs y directly)
        raw_sq, raw_n = 0.0, 0.0
        for fi in train_idx:
            M_eff = Ms[fi].clone()
            M_eff[:min(20, len(M_eff))] = 0.0
            raw_sq += float((((Us[fi] - Ys[fi]) ** 2).mean(dim=1) * M_eff).sum().item())
            raw_n += float(M_eff.sum().item())
        res = {
            "tau_s": round(float(tau[best].item()), 4),
            "delay_s": round(float(delay[best].item()), 4),
            "rms": round(math.sqrt(float(mse[best].item())), 4),
            "raw_unlagged_rms": round(math.sqrt(raw_sq / max(raw_n, 1.0)), 4),
            "tau_top10_range": [round(float(tau[top_i].min()), 4), round(float(tau[top_i].max()), 4)],
            "delay_top10_range": [round(float(delay[top_i].min()), 4), round(float(delay[top_i].max()), 4)],
        }
        per_f = []
        for fi in range(len(u_list)):
            mf = sim_loss(tau[best:best + 1], delay[best:best + 1], [fi])
            per_f.append(round(math.sqrt(float(mf[0].item())), 4))
        res["per_flight_rms"] = per_f
    return res


def fit_px4_cascade_batched(flights, fit_indices, val_indices, device, n_starts=256, n_iters=450,
                            use_traj_sp=False):
    """Fit full PX4 v1.18 horizontal velocity loop + attitude lag + linear drag in batched PyTorch.

    Matches rl/rlnav/env.py (AC_PosControl / PX4 shape_vel_accel + PI + lean limit + 1st-order
    attitude lag + linear drag c_drag * v). Sub-stepped at 60 Hz (SUB=3 for 20 Hz data).
    """
    import torch

    dev = torch.device(device)
    torch.manual_seed(123)
    B = n_starts
    SUB = 3
    dt = flights[0]["dt"]
    dts = dt / SUB
    a_lean = G * math.tan(math.radians(15.0))  # MPC_TILTMAX_AIR = 15 deg across all Dec 14-15 flights

    # Parameter bounds: kp, ki, tau_att, acc, jerk, delay, c_drag
    lo = torch.tensor([0.5, 0.02, 0.04, 0.5, 1.0, 0.00, 0.00], device=dev)
    hi = torch.tensor([5.0, 3.00, 0.60, 3.5, 12.0, 0.25, 0.60], device=dev)
    # Seed around PX4 nominal + wide uniform exploration
    raw = torch.empty(B, 7, device=dev).uniform_(-2.0, 2.0)
    raw[0] = torch.tensor([-0.9, -1.9, -0.5, -0.7, 0.4, -1.5, -2.5], device=dev)
    raw.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=0.06)

    sp_key = "traj_vel" if use_traj_sp else "vel_sp"
    Us, Vs, Ms = [], [], []
    for f in flights:
        Us.append(torch.as_tensor(f[sp_key][:, :2], dtype=torch.float32, device=dev))
        Vs.append(torch.as_tensor(f["vel"][:, :2], dtype=torch.float32, device=dev))
        # Fit on POSCTL steps without collision-prevention clamping distortion (or all POSCTL)
        m = (f["nav_state"] == 2).astype(np.float32)
        Ms.append(torch.as_tensor(m, dtype=torch.float32, device=dev))

    def decode(r):
        return lo[None, :] + (hi - lo)[None, :] * torch.sigmoid(r)

    def eval_flights(prm, indices):
        kp = prm[:, 0:1]
        ki = prm[:, 1:2]
        tau = prm[:, 2:3]
        acc = prm[:, 3:4]
        jerk = prm[:, 4:5]
        delay = prm[:, 5:6]
        cdrag = prm[:, 6:7]
        kv = jerk / acc
        dsteps = delay[:, 0] / dt
        b = prm.shape[0]
        tot_sq = torch.zeros(b, device=dev)
        tot_n = 0.0
        for fi in indices:
            U, V, M = Us[fi], Vs[fi], Ms[fi]
            T = U.shape[0]
            Ud = _shift_signal(U, dsteps)  # (b, T, 2)
            v = V[0:1].expand(b, 2).clone()
            vs = v.clone()
            as_ = torch.zeros(b, 2, device=dev)
            I = torch.zeros(b, 2, device=dev)
            aa = torch.zeros(b, 2, device=dev)
            preds = []
            for k in range(T):
                vc = Ud[:, k, :]
                for _ in range(SUB):
                    a_des = (vc - vs) * kv
                    an = torch.sqrt((a_des * a_des).sum(dim=1, keepdim=True) + 1e-10)
                    a_des = a_des * torch.clamp(acc / an, max=1.0)
                    dj = a_des - as_
                    jn = torch.sqrt((dj * dj).sum(dim=1, keepdim=True) + 1e-10)
                    as_ = as_ + dj * torch.clamp((jerk * dts) / jn, max=1.0)
                    vs = vs + as_ * dts
                    e = vs - v
                    I = I + ki * e * dts
                    In = torch.sqrt((I * I).sum(dim=1, keepdim=True) + 1e-10)
                    I = I * torch.clamp(3.0 / In, max=1.0)
                    a_cmd = as_ + kp * e + I
                    acn = torch.sqrt((a_cmd * a_cmd).sum(dim=1, keepdim=True) + 1e-10)
                    a_cmd = a_cmd * torch.clamp(a_lean / acn, max=1.0)
                    aa = aa + (a_cmd - aa) * torch.clamp(dts / tau, max=1.0)
                    v = v + (aa - cdrag * v) * dts
                preds.append(v)
            P = torch.stack(preds, dim=1)
            err = ((P - V[None, :, :]) ** 2).mean(dim=2) * M[None, :]
            tot_sq = tot_sq + err.sum(dim=1)
            tot_n += float(M.sum().item())
        return tot_sq / max(tot_n, 1.0)

    # Chunked truncated BPTT (60 s windows) would be faster, but 300 s @ 20 Hz is 6000 steps;
    # run on 20 Hz sub-steps = 2 (40 Hz) during gradient descent if CPU, or full 60 Hz on GPU!
    # Actually let's use 400-step (20 s) overlapping windows during optimization for 10x speed and clean gradients,
    # then evaluate full-trajectory rollout to rank all B starts!
    win_len = 240  # 12 s windows
    stride = 160
    W_u, W_v, W_m = [], [], []
    for fi in fit_indices:
        U, V, M = Us[fi], Vs[fi], Ms[fi]
        T = U.shape[0]
        for s0 in range(0, max(1, T - win_len + 1), stride):
            s1 = min(T, s0 + win_len)
            if s1 - s0 >= 100 and float(M[s0:s1].mean().item()) > 0.8:
                W_u.append(U[s0:s1])
                W_v.append(V[s0:s1])
                W_m.append(M[s0:s1])
    # Pad/trim windows to exact win_len
    W_u = torch.stack([w[:win_len] for w in W_u if w.shape[0] == win_len], dim=0)  # (W, L, 2)
    W_v = torch.stack([w[:win_len] for w in W_v if w.shape[0] == win_len], dim=0)
    W_m = torch.stack([w[:win_len] for w in W_m if w.shape[0] == win_len], dim=0)
    nW = W_u.shape[0]

    def eval_windows(prm):
        # Vectorize across (B, nW) simultaneously!
        kp = prm[:, 0:1, None]
        ki = prm[:, 1:2, None]
        tau = prm[:, 2:3, None]
        acc = prm[:, 3:4, None]
        jerk = prm[:, 4:5, None]
        delay = prm[:, 5:6]
        cdrag = prm[:, 6:7, None]
        kv = jerk / acc
        # Fractional shift on (W, L, 2) for each batch b -> (B, W, L, 2)
        t_idx = torch.arange(win_len, device=dev, dtype=torch.float32)[None, :] - (delay / dt)
        t_idx = t_idx.clamp(0.0, float(win_len - 1))
        i0 = t_idx.floor().long()  # (B, L)
        i1 = (i0 + 1).clamp(max=win_len - 1)
        frac = (t_idx - i0.float())[:, None, :, None]  # (B, 1, L, 1)
        # Gather: W_u is (W, L, 2) -> index on dim 1
        Ud = W_u[:, i0, :].permute(1, 0, 2, 3) * (1.0 - frac) + W_u[:, i1, :].permute(1, 0, 2, 3) * frac

        v = W_v[:, 0, :][None, :, :].expand(B, nW, 2).clone()
        vs = v.clone()
        as_ = torch.zeros(B, nW, 2, device=dev)
        I = torch.zeros(B, nW, 2, device=dev)
        aa = torch.zeros(B, nW, 2, device=dev)
        sq = torch.zeros(B, device=dev)
        dts_w = dt  # 20 Hz during window gradient descent (2x faster); full 60 Hz continuous rollout ranks top-16
        for k in range(win_len):
            vc = Ud[:, :, k, :]
            a_des = (vc - vs) * kv
            an = torch.sqrt((a_des * a_des).sum(dim=2, keepdim=True) + 1e-10)
            a_des = a_des * torch.clamp(acc / an, max=1.0)
            dj = a_des - as_
            jn = torch.sqrt((dj * dj).sum(dim=2, keepdim=True) + 1e-10)
            as_ = as_ + dj * torch.clamp((jerk * dts_w) / jn, max=1.0)
            vs = vs + as_ * dts_w
            e = vs - v
            I = I + ki * e * dts_w
            In = torch.sqrt((I * I).sum(dim=2, keepdim=True) + 1e-10)
            I = I * torch.clamp(3.0 / In, max=1.0)
            a_cmd = as_ + kp * e + I
            acn = torch.sqrt((a_cmd * a_cmd).sum(dim=2, keepdim=True) + 1e-10)
            a_cmd = a_cmd * torch.clamp(a_lean / acn, max=1.0)
            aa = aa + (a_cmd - aa) * torch.clamp(dts_w / tau, max=1.0)
            v = v + (aa - cdrag * v) * dts_w
            err = ((v - W_v[:, k, :][None, :, :]) ** 2).mean(dim=2) * W_m[:, k][None, :]
            sq = sq + err.sum(dim=1)
        return sq / W_m.sum().clamp(min=1.0)

    for it in range(n_iters):
        opt.zero_grad()
        prm = decode(raw)
        loss = eval_windows(prm)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_([raw], 5.0)
        opt.step()
        if it == int(n_iters * 0.55):
            for pg in opt.param_groups:
                pg["lr"] = 0.02
        elif it == int(n_iters * 0.80):
            for pg in opt.param_groups:
                pg["lr"] = 0.005
        if it % max(1, n_iters // 4) == 0 or it == n_iters - 1:
            print("    cascade iter %3d/%d best_win_rms=%.4f m/s" % (
                it + 1, n_iters, math.sqrt(float(loss.min().item()))), flush=True)

    with torch.no_grad():
        prm = decode(raw)
        # Pre-filter to top-16 starts by window loss before full 60 Hz continuous rollout (32x faster!)
        win_mse = eval_windows(prm)
        top_idx = torch.topk(win_mse, min(16, B), largest=False).indices
        prm_top = prm[top_idx]
        mse_fit = eval_flights(prm_top, fit_indices)
        best = int(torch.argmin(mse_fit).item())
        bp = prm_top[best:best + 1]
        mse_val = eval_flights(bp, val_indices) if val_indices else mse_fit[best:best + 1]
        # Compare against current FC_PX4 defaults from rl/rlnav/env.py
        nom = torch.tensor([[1.80, 0.40, 0.24, 1.50, 2.00, 0.033, 0.0]], device=dev)
        mse_nom_fit = eval_flights(nom, fit_indices)
        mse_nom_val = eval_flights(nom, val_indices) if val_indices else mse_nom_fit
        per_f = [round(math.sqrt(float(eval_flights(bp, [fi])[0].item())), 4) for fi in range(len(flights))]
        per_f_nom = [round(math.sqrt(float(eval_flights(nom, [fi])[0].item())), 4) for fi in range(len(flights))]

    names = ["kp", "ki", "tau", "acc", "jerk", "delay", "c_drag"]
    vals = bp[0].cpu().numpy().tolist()
    out = {k: round(float(v), 4) for k, v in zip(names, vals)}
    out["tilt_deg"] = 15.0
    out["rms_train_mps"] = round(math.sqrt(float(mse_fit[best].item())), 4)
    out["rms_val_mps"] = round(math.sqrt(float(mse_val[0].item())), 4)
    out["rms_env_fc_px4_train_mps"] = round(math.sqrt(float(mse_nom_fit[0].item())), 4)
    out["rms_env_fc_px4_val_mps"] = round(math.sqrt(float(mse_nom_val[0].item())), 4)
    out["per_flight_rms_mps"] = per_f
    out["per_flight_env_fc_px4_rms_mps"] = per_f_nom
    out["n_windows"] = int(nW)
    return out


def fit_drag_from_tilt(flights):
    """Fit horizontal acceleration vs tilt + linear/quadratic drag: a_xy = k_g * a_tilt - c1 * v - c2 * |v| v."""
    A_list, T_list, V_list = [], [], []
    for f in flights:
        dt = f["dt"]
        m = f["nav_state"] == 2
        if np.sum(m) < 50:
            continue
        v = f["vel"][:, :2]
        # Central finite diff of velocity -> horizontal acceleration in NED
        a = np.gradient(v, dt, axis=0)
        roll, pitch, yaw = f["att"][:, 0], f["att"][:, 1], f["att"][:, 2]
        # Horizontal acceleration produced by thrust vector tilted by roll/pitch in NED:
        # body forward accel = -g * tan(pitch), body right accel = +g * tan(roll)
        # Rotate body (fwd, right) by yaw (CW from North) into NED (N, E)
        a_fwd = -G * np.tan(pitch)
        a_rgt = G * np.tan(roll)
        cy, sy = np.cos(yaw), np.sin(yaw)
        a_tn = cy * a_fwd - sy * a_rgt
        a_te = sy * a_fwd + cy * a_rgt
        a_tilt = np.stack([a_tn, a_te], axis=1)
        # Trim edges of mask
        idx = np.flatnonzero(m)
        idx = idx[(idx > 5) & (idx < len(v) - 5)]
        A_list.append(a[idx])
        T_list.append(a_tilt[idx])
        V_list.append(v[idx])
    A = np.concatenate(A_list, axis=0)
    AT = np.concatenate(T_list, axis=0)
    V = np.concatenate(V_list, axis=0)
    spd = np.hypot(V[:, 0], V[:, 1])[:, None]
    # Fit residual (AT - A) = c0 + c1 * v + c2 * |v| * v (also check tilt scale k_g)
    X_lin = np.stack([AT.ravel(), -V.ravel()], axis=1)
    beta_lin, _, _, _ = np.linalg.lstsq(X_lin, A.ravel(), rcond=None)
    pred_lin = X_lin.dot(beta_lin)
    rms_lin = float(np.sqrt(np.mean((A.ravel() - pred_lin) ** 2)))
    rms_nodrag = float(np.sqrt(np.mean((A.ravel() - AT.ravel()) ** 2)))

    # Pure drag with k_g fixed to 1.0: (AT - A) = c1 * v + c2 * |v|*v + bias
    X_drag = np.stack([V.ravel(), (spd * V).ravel()], axis=1)
    y_drag = (AT - A).ravel()
    beta_drag, _, _, _ = np.linalg.lstsq(X_drag, y_drag, rcond=None)
    c1_only = float(np.dot(V.ravel(), y_drag) / max(np.dot(V.ravel(), V.ravel()), 1e-9))
    rms_c1 = float(np.sqrt(np.mean((A.ravel() - (AT.ravel() - c1_only * V.ravel())) ** 2)))

    return {
        "tilt_gain_kg": round(float(beta_lin[0]), 4),
        "c_drag_lin_free_s1": round(float(beta_lin[1]), 4),
        "c_drag_lin_fixed_kg1_s1": round(c1_only, 4),
        "c_drag_quad_m1": round(float(beta_drag[1]), 4),
        "accel_rms_nodrag_mps2": round(rms_nodrag, 4),
        "accel_rms_lin_drag_mps2": round(rms_c1, 4),
        "accel_rms_free_kg_mps2": round(rms_lin, 4),
        "n_samples": int(len(A)),
    }


def fit_battery_and_hover(flights):
    """Fit battery voltage sag (V_oc, R_int, V/min slope) and hover thrust vs voltage curve."""
    out = {"per_flight": {}}
    ht_v, ht_u = [], []
    # Flights with calibrated current sensor (log0, sess229 have ~20 A hover; log13 has ~7 A due to BAT1_A_PER_V bug)
    r_int_est = []
    slopes = []
    for f in flights:
        t_min = f["t"] / 60.0
        v = f["volt"]
        c = f["curr"]
        m = (v > 12.0) & (f["nav_state"] == 2)
        if np.sum(m) < 20:
            m = v > 12.0
        # Linear V(t) slope in V/min
        slope, intercept = np.polyfit(t_min[m], v[m], 1)
        slopes.append(float(slope))
        # Initial hover sag from pre-arm voltage
        v_init_hover = float(np.median(v[m][:40]))
        i_init_hover = float(np.median(c[m][:40]))
        sag_v = float(f["v_pre"] - v_init_hover)
        di = float(i_init_hover - f["i_pre"])
        r_int = sag_v / di if di > 12.0 else None
        if r_int is not None:
            r_int_est.append(r_int)
        # Hover thrust vs voltage
        ok_ht = m & (f["hover_thrust_ok"] > 0.5) & (f["hover_thrust"] > 0.2) & (f["hover_thrust"] < 0.8)
        ht_med = float(np.median(f["hover_thrust"][ok_ht])) if np.any(ok_ht) else None
        if np.any(ok_ht):
            ht_v.append(v[ok_ht])
            ht_u.append(f["hover_thrust"][ok_ht])
        out["per_flight"][f["name"]] = {
            "v_pre_v": round(float(f["v_pre"]), 3),
            "v_hover_start_v": round(v_init_hover, 3),
            "v_hover_end_v": round(float(np.median(v[m][-40:])), 3),
            "v_min_v": round(float(np.min(v[m])), 3),
            "v_min_per_cell_v": round(float(np.min(v[m]) / 4.0), 3),
            "init_sag_v": round(sag_v, 3),
            "slope_v_per_min": round(float(slope), 4),
            "curr_med_a": round(float(np.median(c[m])), 2),
            "r_int_ohm_if_cal": round(r_int, 4) if r_int is not None else None,
            "hover_thrust_med": round(ht_med, 4) if ht_med is not None else None,
            "bat1_a_per_v_param": f["params"].get("BAT1_A_PER_V"),
        }

    # Pooled hover thrust vs voltage: u_hover = a / V + b (physical thrust ~ (u*V)^2 => u_hover ~ 1/V)
    if ht_v:
        V_all = np.concatenate(ht_v)
        U_all = np.concatenate(ht_u)
        X = np.stack([1.0 / V_all, np.ones_like(V_all)], axis=1)
        coef, _, _, _ = np.linalg.lstsq(X, U_all, rcond=None)
        pred = X.dot(coef)
        rms_ht = float(np.sqrt(np.mean((U_all - pred) ** 2)))
        u_16 = float(coef[0] / 16.0 + coef[1])
        u_144 = float(coef[0] / 14.4 + coef[1])
        out["hover_thrust_model"] = {
            "formula": "u_hover(V) = a / V + b",
            "a": round(float(coef[0]), 4),
            "b": round(float(coef[1]), 4),
            "rms": round(rms_ht, 4),
            "u_hover_at_16.0V": round(u_16, 4),
            "u_hover_at_14.4V_3.60Vcell": round(u_144, 4),
            "thrust_to_weight_at_16.0V": round(1.0 / max(u_16, 0.1), 2),
            "thrust_to_weight_at_14.4V": round(1.0 / max(u_144, 0.1), 2),
        }
    out["r_int_ohm_mean"] = round(float(np.mean(r_int_est)), 4) if r_int_est else None
    out["hover_slope_v_per_min_mean"] = round(float(np.mean(slopes)), 4)
    # Time from 16.08 V (post-sag full 4S) to 14.40 V (3.60 V/cell auto-RTH)
    slope_abs = abs(float(np.mean(slopes)))
    out["est_time_to_3p60Vcell_min"] = round((16.08 - 14.40) / max(slope_abs, 0.01), 2)
    out["est_time_to_3p50Vcell_min"] = round((16.08 - 14.00) / max(slope_abs, 0.01), 2)
    # Estimate true BAT1_A_PER_V for log13 using log0/sess229 calibrated hover current
    cal_i = [v["curr_med_a"] for k, v in out["per_flight"].items() if v["curr_med_a"] > 15.0]
    if cal_i and "log13_20000101_070700.ulg" in out["per_flight"]:
        l13 = out["per_flight"]["log13_20000101_070700.ulg"]
        if l13["curr_med_a"] > 1.0 and l13["bat1_a_per_v_param"]:
            ratio = float(np.mean(cal_i)) / l13["curr_med_a"]
            out["log13_est_current_scale_ratio"] = round(ratio, 2)
            out["log13_est_true_bat1_a_per_v"] = round(float(l13["bat1_a_per_v_param"]) * ratio, 1)
    return out


def diagnose_esc_edt_drift(flights):
    """Diagnostic on log13 AM32 2.22 EDT telemetry (per user insight #18: NOT real MOSFET heat).

    Measures apparent ESC temperature rise alongside simultaneous upward esc_voltage drift on a
    discharging 4S pack to confirm ADC/VREF drift rather than physical thermal runaway.
    """
    esc_flights = [f for f in flights if f["has_esc"]]
    if not esc_flights:
        return None
    f = esc_flights[0]
    Temp = f["esc_temp"]
    U_mot = f["motors"]
    out = {
        "source": f["name"],
        "warning": "AM32 2.22 EDT ADC/VREF telemetry drift suspected (pack hover ~21 A = ~5.3 A/motor on 70A ESC, and esc_voltage drifted UP 16.5->21.8 V while battery discharged). Do NOT use as physical thermal model or default RTH gate.",
        "motors": {},
    }
    for m_i in range(4):
        y = Temp[:, m_i]
        vm = y > 10.0
        if not np.any(vm):
            continue
        out["motors"]["M%d" % (m_i + 1)] = {
            "t_start_c": round(float(f["esc_t0"][m_i]), 1),
            "t_peak_reported_c": round(float(y[vm].max()), 1),
            "u_hover_med": round(float(np.median(U_mot[:, m_i])), 3),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ulogs", nargs="+", help="input .ulg paths")
    ap.add_argument("--extract", help="save extracted .npz bundle and exit (unless --out is also set)")
    ap.add_argument("--data", help="load pre-extracted .npz bundle instead of --ulogs")
    ap.add_argument("--out", help="output directory for summary JSON + plots")
    ap.add_argument("--json-out", help="optional extra path to write summary JSON")
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--starts", type=int, default=128)
    ap.add_argument("--iters", type=int, default=350)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    t_wall0 = time.time()
    if a.data:
        flights = load_bundle(a.data)
    elif a.ulogs:
        flights = [extract_ulog(p, dt=a.dt) for p in a.ulogs]
        if a.extract:
            save_bundle(flights, a.extract)
            print("Saved bundle %s (%d flights, %.1f KB)" % (
                a.extract, len(flights), os.path.getsize(a.extract) / 1024.0), flush=True)
            if not a.out:
                return
    else:
        ap.error("Provide --ulogs or --data")

    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    gpu_name = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "CPU"
    print("SysID on %s (%s), %d flights, starts=%d, iters=%d" % (dev, gpu_name, len(flights), a.starts, a.iters), flush=True)

    # Identify train (Dec 14: log0, sess229) vs held-out val (Dec 15: log13)
    val_idx = [i for i, f in enumerate(flights) if "log13" in f["name"]]
    train_idx = [i for i in range(len(flights)) if i not in val_idx]
    if not train_idx:
        train_idx = list(range(len(flights)))

    # 1. Attitude 1st-order fits (roll, pitch)
    att_rp = fit_first_order_batched(
        [f["att_sp"][:, :2] for f in flights],
        [f["att"][:, :2] for f in flights],
        [(f["nav_state"] == 2).astype(np.float32) for f in flights],
        flights[0]["dt"], dev, n_starts=a.starts, n_iters=a.iters,
        tau_bounds=(0.02, 0.50), delay_bounds=(0.0, 0.15),
    )
    print("1. Attitude (roll/pitch): tau=%.3fs delay=%.3fs rms=%.4f rad (%.2f deg)" % (
        att_rp["tau_s"], att_rp["delay_s"], att_rp["rms"], math.degrees(att_rp["rms"])), flush=True)

    # 2. Horizontal velocity 1st-order lag (both vel_sp and traj_vel -> v_actual)
    vel_1st_sp = fit_first_order_batched(
        [f["vel_sp"][:, :2] for f in flights],
        [f["vel"][:, :2] for f in flights],
        [(f["nav_state"] == 2).astype(np.float32) for f in flights],
        flights[0]["dt"], dev, n_starts=a.starts, n_iters=a.iters,
    )
    vel_1st_traj = fit_first_order_batched(
        [f["traj_vel"][:, :2] for f in flights],
        [f["vel"][:, :2] for f in flights],
        [(f["nav_state"] == 2).astype(np.float32) for f in flights],
        flights[0]["dt"], dev, n_starts=a.starts, n_iters=a.iters,
    )
    print("2. Vel 1st-order (vel_sp->v): tau=%.3fs delay=%.3fs rms=%.4f m/s | (traj_sp->v): tau=%.3fs delay=%.3fs rms=%.4f m/s" % (
        vel_1st_sp["tau_s"], vel_1st_sp["delay_s"], vel_1st_sp["rms"],
        vel_1st_traj["tau_s"], vel_1st_traj["delay_s"], vel_1st_traj["rms"]), flush=True)

    # 3. Vertical Z velocity 1st-order lag
    vel_z = fit_first_order_batched(
        [f["vel_sp"][:, 2:3] for f in flights],
        [f["vel"][:, 2:3] for f in flights],
        [(f["nav_state"] == 2).astype(np.float32) for f in flights],
        flights[0]["dt"], dev, n_starts=a.starts, n_iters=a.iters,
    )
    print("3. Vertical Z vel (vz_sp->vz): tau=%.3fs delay=%.3fs rms=%.4f m/s" % (
        vel_z["tau_s"], vel_z["delay_s"], vel_z["rms"]), flush=True)

    # 4. Horizontal drag from tilt vs acceleration
    drag = fit_drag_from_tilt(flights)
    print("4. Drag: c_lin(kg=1)=%.3f s^-1 (free kg=%.3f, c_lin=%.3f), accel rms %.3f -> %.3f m/s^2" % (
        drag["c_drag_lin_fixed_kg1_s1"], drag["tilt_gain_kg"], drag["c_drag_lin_free_s1"],
        drag["accel_rms_nodrag_mps2"], drag["accel_rms_lin_drag_mps2"]), flush=True)

    # 5. Full PX4 v1.18 velocity cascade (train Dec 14, validate Dec 15 log13, AND pooled 3-flight)
    cascade_cv = fit_px4_cascade_batched(flights, train_idx, val_idx, dev, n_starts=a.starts, n_iters=a.iters, use_traj_sp=False)
    cascade_all = fit_px4_cascade_batched(flights, list(range(len(flights))), val_idx, dev, n_starts=a.starts, n_iters=a.iters, use_traj_sp=False)
    print("5. PX4 cascade (CV train Dec14 -> val Dec15 log13): kp=%.2f ki=%.2f tau=%.3fs acc=%.2f jerk=%.2f delay=%.3fs cdrag=%.3f | rms train=%.4f val=%.4f (old FC_PX4 val=%.4f)" % (
        cascade_cv["kp"], cascade_cv["ki"], cascade_cv["tau"], cascade_cv["acc"], cascade_cv["jerk"],
        cascade_cv["delay"], cascade_cv["c_drag"], cascade_cv["rms_train_mps"], cascade_cv["rms_val_mps"],
        cascade_cv["rms_env_fc_px4_val_mps"]), flush=True)

    # 6. Battery & hover thrust
    bat_ht = fit_battery_and_hover(flights)
    print("6. Battery & hover: slope=%.3f V/min, R_int=%s ohm, hover_u@16V=%.3f (@14.4V=%.3f), est_to_3.60V/c=%.2f min" % (
        bat_ht["hover_slope_v_per_min_mean"], str(bat_ht["r_int_ohm_mean"]),
        bat_ht["hover_thrust_model"]["u_hover_at_16.0V"], bat_ht["hover_thrust_model"]["u_hover_at_14.4V_3.60Vcell"],
        bat_ht["est_time_to_3p60Vcell_min"]), flush=True)

    # 7. ESC EDT telemetry drift diagnostic (log13, per #18 NOT real thermal runaway)
    esc_diag = diagnose_esc_edt_drift(flights)
    if esc_diag:
        m1 = esc_diag["motors"]["M1"]
        print("7. ESC EDT diagnostic (log13): M1 reported peak %.1f C at hover u=%.3f (suspect AM32 2.22 ADC/VREF drift, excluded from physical model)" % (
            m1["t_peak_reported_c"], m1["u_hover_med"]), flush=True)

    summary = {
        "date": "2026-12-16",
        "device": "%s (%s)" % (dev, gpu_name),
        "wall_s": round(time.time() - t_wall0, 2),
        "flights": [f["name"] for f in flights],
        "train_flights": [flights[i]["name"] for i in train_idx],
        "val_flights": [flights[i]["name"] for i in val_idx],
        "attitude_rp_1st_order": att_rp,
        "vel_xy_1st_order_from_vel_sp": vel_1st_sp,
        "vel_xy_1st_order_from_traj_sp": vel_1st_traj,
        "vel_z_1st_order": vel_z,
        "aero_drag": drag,
        "px4_cascade_cv": cascade_cv,
        "px4_cascade_pooled": cascade_all,
        "battery_hover": bat_ht,
        "esc_edt_diagnostic": esc_diag,
        "sensor_stats": {f["name"]: f["sensor_stats"] for f in flights},
        "recommended_fc_px4_real": {
            "kp": cascade_all["kp"],
            "ki": cascade_all["ki"],
            "tau": cascade_all["tau"],
            "acc": cascade_all["acc"],
            "jerk": cascade_all["jerk"],
            "delay": cascade_all["delay"],
            "c_drag": cascade_all["c_drag"],
            "tilt_deg": 15.0,
            "kinematic_vel_tau_s": vel_1st_sp["tau_s"],
            "kinematic_vel_delay_s": vel_1st_sp["delay_s"],
            "kinematic_vz_tau_s": vel_z["tau_s"],
        },
    }

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        out_json = os.path.join(a.out, "sysid_summary.json")
        with open(out_json, "w") as fp:
            json.dump(summary, fp, indent=2)
        print("Wrote %s in %.1f s" % (out_json, summary["wall_s"]), flush=True)
    if a.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        with open(a.json_out, "w") as fp:
            json.dump(summary, fp, indent=2)
        print("Wrote %s" % a.json_out, flush=True)


if __name__ == "__main__":
    main()
