#!/usr/bin/env python3
"""First-principles electro-thermal physics model & AM32 PWM-frequency thermal fix validator.

Models a 4-in-1 AM32 BLDC ESC (MicoAir 70A or 55A, AT32F421 + FD6288Q, DEAD_TIME=75 = 625 ns
from AM32 Inc/targets.h:889) driving four 3115 900KV / 10" motors on 4S LiPo, and validates
time-domain temperature rise directly against real PX4 ULogs (log17, log19, log20).

Why a 70A-rated ESC hits 84-90 C EDT at only ~5 A/motor DC hover:
  - Back-EMF at 6,050 RPM on 900 KV is 6.72 V -> electrical duty D = 0.49 -> real motor phase
    current I_ph = I_dc / D = 10.4 A (2x higher than DC bus current).
  - Live EEPROM readback on this drone (2026-12-16) showed all 4 ESCs are ALREADY at 24 kHz fixed
    (not 48 kHz!), with advance_level=34 (22.5 deg fixed, auto_advance=0) and DEAD_TIME=75 (625 ns).
  - At 24 kHz fixed, 4-channel active dissipation is 3.32 W (FFT=1) / 3.58 W (FFT=0):
    31.8% I^2*R conduction, 31.8% 625 ns dead-time body diode, 29.6% switching+Qrr+Coss, 5.7% gate.
  - The primary thermal bottleneck is stagnant-stack R_th = 12.10 K/W (matching 6 mm still-air gap
    under the FC + 14 insulated Cu wires ~ 12.8 K/W), so 3.32 W produces +40.2 C rise (T_pcb ~ 78.7 C,
    plus +5.5 C uncalibrated AT32F421 sensor offset on M1 -> 84.2 C).
  - Dropping AM32 EEPROM pwm_frequency from 24 -> 16 kHz (fixed) + auto_advance=1 (15 deg base) cuts
    active ESC heat by -25% (-10.2 C) while adding only 0.34 W/motor PWM ripple (4.9% of DC Cu loss);
    improving airflow/heatsinking (-40% R_th) drops another -16 C (combined -26.8 C).
  - Also decodes AM32 EEPROM bytes (pwm_frequency=byte 24, variable_pwm=byte 21, comp_pwm=byte 20,
    advance_level=byte 23, motor_poles=byte 27, auto_advance=byte 47) and can safely inspect/apply
    settings via PX4 esc_4way.py (PROPS OFF required).

Usage:
  python3 real/laptop/esc_thermal_model.py                      # validate on log17/19/20 + 70A/55A sweep
  python3 real/laptop/esc_thermal_model.py --read-esc           # read live AM32 PWM/timing over Kakute H7 USB (PROPS OFF)
  python3 real/laptop/esc_thermal_model.py --set-pwm 16 --variable-pwm 0 --set-advance 26 --set-auto-advance 1
"""
import argparse
import glob
import math
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_ESC_4WAY = os.path.expanduser("~/src/px4_v118_test/Tools/esc_4way.py")

# AM32 EEPROM byte offsets (from AM32 v2.22 Inc/eeprom.h)
OFF_DIR = 17
OFF_COMP_PWM = 20
OFF_VARIABLE_PWM = 21
OFF_ADVANCE_LEVEL = 23
OFF_PWM_FREQ = 24
OFF_MOTOR_KV = 26
OFF_MOTOR_POLES = 27
OFF_TEMP_LIMIT = 43
OFF_AUTO_ADVANCE = 47

# Calibrated stagnant-stack MicoAir 70A 4-in-1 PCB thermal network at TRUE live 24 kHz fixed PWM
# (jointly fitted on log17/19/20, 0 per-flight params: RMSE 0.80-1.48 C, R^2 0.977-0.995;
# matches first-principles 6 mm still-air gap + 14 insulated Cu wire fins: R_th ~ 12.8 K/W).
R_TH_70A_STAGNANT = 12.10  # K/W (36x36 mm 4-in-1 sandwiched under Kakute H7, stagnant indoor air)
C_TH_70A_CORE = 3.20       # J/K (inner FET/MCU core; tau = R_th * C_th = 38.7 s)
P_IDLE_4CH_W = 0.95        # W (4x AT32F421 + FD6288Q ~62 mA @ 15.3 V via linear LDO -> +11.5 C idle)
T_AMB_DEFAULT = 27.0       # C indoor ambient


def channel_loss(V_bus, I_dc_ch, D_elec, f_pwm_hz, R_ds_mohm=0.95, Q_g_nc=65.0,
                 t_sw_ns=110.0, t_dead_ns=625.0, V_f=0.85, comp_pwm=True,
                 chatter=0.026, L_pp_uh=30.0, R_mot_ohm=0.065):
    """Per-channel BLDC inverter + motor ripple loss model (Watts)."""
    vals = (V_bus, I_dc_ch, D_elec, f_pwm_hz, R_ds_mohm, Q_g_nc,
            t_sw_ns, t_dead_ns, V_f, chatter, L_pp_uh, R_mot_ohm)
    if not all(math.isfinite(float(v)) for v in vals):
        raise ValueError("channel_loss requires finite numeric inputs")
    if float(f_pwm_hz) <= 0.0:
        raise ValueError("f_pwm_hz must be > 0 (got %s)" % f_pwm_hz)
    if float(L_pp_uh) <= 0.0:
        raise ValueError("L_pp_uh must be > 0 (got %s)" % L_pp_uh)
    V_bus = max(0.0, float(V_bus))
    I_dc_ch = max(0.0, float(I_dc_ch))
    D_elec = max(0.0, min(1.0, float(D_elec)))
    f_pwm_hz = float(f_pwm_hz)
    chatter = max(0.0, float(chatter))

    I_ph = I_dc_ch / max(D_elec, 0.15)
    dI_pp = V_bus * D_elec * (1.0 - D_elec) / (f_pwm_hz * float(L_pp_uh) * 1e-6)
    I_rip_rms = dI_pp / math.sqrt(12.0)
    I_chat_rms = chatter * 45.0
    I_ph_rms = math.sqrt(I_ph ** 2 + I_rip_rms ** 2 + I_chat_rms ** 2)

    R_hot = (max(0.0, float(R_ds_mohm)) * 1e-3) * 1.25  # +25% silicon R_ds(on) at ~75 C
    P_cond = 2.0 * (I_ph_rms ** 2) * R_hot
    P_sw = (0.5 * V_bus * I_ph * (max(0.0, float(t_sw_ns)) * 1e-9) + V_bus * 80e-9 + 1.2e-9 * V_bus ** 2) * f_pwm_hz
    P_dead = (2.0 * f_pwm_hz * (max(0.0, float(t_dead_ns)) * 1e-9) * max(0.0, float(V_f)) * I_ph) if comp_pwm else (
        (1.0 - D_elec) * max(0.0, float(V_f)) * I_ph)
    P_gate = V_bus * (2.0 * max(0.0, float(Q_g_nc)) * 1e-9 * f_pwm_hz)
    P_chat = 0.5 * (I_chat_rms ** 2) * (R_hot + 0.012)
    P_idle = V_bus * 0.027  # AT32F421 (25 mA) + FD6288Q (2 mA) via linear LDO from V_bus

    P_mot_rip = (I_rip_rms ** 2) * max(0.0, float(R_mot_ohm))
    P_mot_dc = (I_ph ** 2) * max(0.0, float(R_mot_ohm))
    P_act = P_cond + P_sw + P_dead + P_gate + P_chat
    return {
        "I_ph": I_ph, "dI_pp": dI_pp, "I_rip_rms": I_rip_rms,
        "P_cond": P_cond, "P_sw": P_sw, "P_dead": P_dead, "P_gate": P_gate, "P_chat": P_chat,
        "P_act": P_act, "P_idle": P_idle, "P_tot": P_act + P_idle,
        "P_mot_rip": P_mot_rip, "P_mot_dc": P_mot_dc,
    }


def decode_am32_settings(block):
    """Decode key thermal/PWM fields from a 192-byte AM32 EEPROM settings block."""
    if len(block) <= OFF_AUTO_ADVANCE:
        raise ValueError("AM32 settings block too short (%d bytes, need >= %d)" % (len(block), OFF_AUTO_ADVANCE + 1))
    adv = int(block[OFF_ADVANCE_LEVEL])
    deg = (adv - 10) * 0.9375 if 10 <= adv <= 42 else (adv * 7.5 if adv < 4 else float("nan"))
    vpwm_map = {0: "fixed", 1: "range", 2: "by_rpm"}
    return {
        "dir_reversed": int(block[OFF_DIR]),
        "comp_pwm": int(block[OFF_COMP_PWM]),
        "variable_pwm": int(block[OFF_VARIABLE_PWM]),
        "variable_pwm_str": vpwm_map.get(int(block[OFF_VARIABLE_PWM]), str(block[OFF_VARIABLE_PWM])),
        "pwm_frequency_khz": int(block[OFF_PWM_FREQ]),
        "advance_level": adv,
        "advance_deg": round(deg, 2) if math.isfinite(deg) else None,
        "auto_advance": int(block[OFF_AUTO_ADVANCE]),
        "motor_poles": int(block[OFF_MOTOR_POLES]),
        "temp_limit_c": int(block[OFF_TEMP_LIMIT]),
    }


def patch_am32_pwm_settings(block, pwm_khz=None, variable_pwm=None, comp_pwm=1,
                            advance_level=None, auto_advance=None):
    """Return a new 192-byte AM32 EEPROM block with updated PWM frequency / timing."""
    if len(block) <= OFF_AUTO_ADVANCE:
        raise ValueError("AM32 settings block too short (%d bytes, need >= %d)" % (len(block), OFF_AUTO_ADVANCE + 1))
    out = bytearray(block)
    if pwm_khz is not None:
        if not (8 <= int(pwm_khz) <= 144):
            raise ValueError("pwm_khz must be in [8, 144]")
        out[OFF_PWM_FREQ] = int(pwm_khz)
    if variable_pwm is not None:
        if int(variable_pwm) not in (0, 1, 2):
            raise ValueError("variable_pwm must be 0 (fixed), 1 (range), or 2 (by_rpm)")
        out[OFF_VARIABLE_PWM] = int(variable_pwm)
    if comp_pwm is not None:
        if int(comp_pwm) not in (0, 1):
            raise ValueError("comp_pwm must be 0 or 1")
        out[OFF_COMP_PWM] = int(comp_pwm)
    if advance_level is not None:
        if not (10 <= int(advance_level) <= 42):
            raise ValueError("advance_level must be in [10, 42] (0..30 deg)")
        out[OFF_ADVANCE_LEVEL] = int(advance_level)
    if auto_advance is not None:
        out[OFF_AUTO_ADVANCE] = 1 if auto_advance else 0
    return bytes(out)


def integrate_thermal_ode(t, V_t, I_t, rpm_t, f_pwm_hz=24000.0,
                          r_th=R_TH_70A_STAGNANT, c_th=C_TH_70A_CORE, chatter=0.026):
    """Unconditionally stable 1st-order thermal RC ODE integration (exact exponential step).
    Immune to backward dt <= 0, huge SD dropout gaps (> 2*tau), and NaN sensor samples."""
    if not (math.isfinite(r_th) and r_th > 0.0 and math.isfinite(c_th) and c_th > 0.0):
        raise ValueError("r_th and c_th must be finite and > 0")
    t = np.asarray(t, dtype=np.float64)
    V_t = np.asarray(V_t, dtype=np.float64)
    I_t = np.asarray(I_t, dtype=np.float64)
    rpm_t = np.asarray(rpm_t, dtype=np.float64)
    sim = np.zeros(len(t), dtype=np.float64)
    tau = float(r_th) * float(c_th)
    chat_f = float(chatter) if math.isfinite(float(chatter)) else 0.026
    for i in range(1, len(t)):
        dt = float(t[i] - t[i - 1])
        if not math.isfinite(dt) or dt <= 0.0:
            sim[i] = sim[i - 1]
            continue
        vi, ii, ri = float(V_t[i]), float(I_t[i]), float(rpm_t[i])
        if not (math.isfinite(vi) and math.isfinite(ii) and math.isfinite(ri)):
            sim[i] = sim[i - 1]
            continue
        D_e = max(0.18, min(0.95, (max(0.0, ri) / 900.0 + 0.7) / max(vi, 10.0)))
        L = channel_loss(vi, max(0.0, ii) / 4.0, D_e, f_pwm_hz, chatter=chat_f)
        alpha = 1.0 - math.exp(-dt / tau)
        sim[i] = sim[i - 1] + alpha * (4.0 * L["P_act"] * float(r_th) - sim[i - 1])
    return sim


def simulate_flight_thermal(path, f_pwm_hz=24000, r_th=R_TH_70A_STAGNANT, c_th=C_TH_70A_CORE):
    """Validate electro-thermal ODE against a real PX4 ULog; returns metrics dict or None if ESC absent."""
    from pyulog import ULog
    with open(path, "rb") as fh:
        u = ULog(fh)
    try:
        esc = u.get_dataset("esc_status").data
        bat = u.get_dataset("battery_status").data
        am = u.get_dataset("actuator_motors").data
    except (KeyError, IndexError):
        return None
    if not len(esc.get("timestamp", [])) or "esc[0].esc_rpm" not in esc:
        return None
    te = esc["timestamp"] * 1e-6
    spin = np.where(esc["esc[0].esc_rpm"] > 3500)[0]
    if len(spin) < 2:
        return None
    t0, t1 = float(te[spin[0]]), float(te[spin[-1]])
    mk = (te >= t0) & (te <= t1)
    t = te[mk]
    if len(t) < 2:
        return None
    m_pre = (te >= t0 - 8.0) & (te < t0 - 1.0)
    T0s = []
    for k in range(4):
        tk = f"esc[{k}].esc_temperature"
        if tk not in esc:
            return None
        pre_vals = esc[tk][m_pre] if m_pre.any() else esc[tk][te <= t0]
        pre_fin = pre_vals[np.isfinite(pre_vals)]
        if len(pre_fin):
            T0s.append(float(np.median(pre_fin)))
        else:
            mk_fin = esc[tk][mk][np.isfinite(esc[tk][mk])]
            if not len(mk_fin):
                return None
            T0s.append(float(mk_fin[0]))
    dT_real = np.mean([esc[f"esc[{k}].esc_temperature"][mk] - T0s[k] for k in range(4)], axis=0)

    tb = bat["timestamp"] * 1e-6
    if not len(tb):
        return None
    V_t = np.interp(t, tb, bat["voltage_v"])
    I_t = np.clip(np.interp(t, tb, bat["current_a"]), 0.0, 80.0)
    rpm_t = np.mean([esc[f"esc[{k}].esc_rpm"][mk] for k in range(4)], axis=0)
    tm = am["timestamp"] * 1e-6
    mm = (tm >= t0 + 5) & (tm <= t1 - 5)
    if mm.sum() < 2:
        mm = (tm >= t0) & (tm <= t1)
    if mm.sum() >= 2 and all(f"control[{k}]" in am for k in range(4)):
        stds = []
        for k in range(4):
            d_k = np.diff(am[f"control[{k}]"][mm])
            d_k = d_k[np.isfinite(d_k)]
            if len(d_k):
                stds.append(float(np.std(d_k)))
        chat = float(np.mean(stds)) if stds else 0.026
    else:
        chat = 0.026

    sim = integrate_thermal_ode(t, V_t, I_t, rpm_t, f_pwm_hz=f_pwm_hz, r_th=r_th, c_th=c_th, chatter=chat)
    fin = np.isfinite(dT_real) & np.isfinite(sim)
    if not fin.any():
        return None
    err = dT_real[fin] - sim[fin]
    rmse = math.sqrt(float(np.mean(err ** 2)))
    sst = float(np.sum((dT_real[fin] - np.mean(dT_real[fin])) ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / max(sst, 1e-9)
    return {
        "dur_s": t1 - t0,
        "real_end_c": float(dT_real[fin][-1]),
        "model_end_c": float(sim[fin][-1]),
        "rmse_c": rmse,
        "r2": r2,
        "chatter": chat,
    }


def validate_flights(f_pwm_hz=24000, r_th=R_TH_70A_STAGNANT, c_th=C_TH_70A_CORE):
    flights = [
        ("log17 (FFT=1, DNF=3)", os.path.join(REPO, "data_bench/fclog/fc_20261216/log17_20000101_070604.ulg")),
        ("log19 (FFT=0, DNF=1)", os.path.join(REPO, "data_bench/fclog/fc_20261216_2/log19_20000101_070430.ulg")),
        ("log20 (NF0=41Hz)    ", os.path.join(REPO, "data_bench/fclog/fc_20261216_3/log20_20000101_070404.ulg")),
    ]
    print(f"=== Electro-Thermal ODE Validation (R_th={r_th:.2f} K/W, C_th={c_th:.2f} J/K, tau={r_th*c_th:.1f} s, f_pwm={f_pwm_hz/1000:.0f} kHz) ===")
    for nm, path in flights:
        if not os.path.isfile(path):
            print(f"  {nm}: missing {path}")
            continue
        res = simulate_flight_thermal(path, f_pwm_hz=f_pwm_hz, r_th=r_th, c_th=c_th)
        if res is None:
            print(f"  {nm}: insufficient ESC/battery data")
            continue
        print(f"  {nm}: dur={res['dur_s']:5.1f}s | REAL end=+{res['real_end_c']:4.1f}C vs MODEL=+{res['model_end_c']:4.1f}C | RMSE={res['rmse_c']:.2f}C | R^2={res['r2']:.4f}")

    print("\n=== Counterfactual Thermal Fix Trade Space from TRUE 24 kHz Baseline (4S 15.3 V, 20.3 A hover, I_ph=10.4 A) ===")
    print(f"{'Configuration':42s} | {'P_act4':>6s} | {'dT_flt':>7s} | {'T_pcb':>6s} | {'M1_EDT':>6s} | {'dI_pp':>5s} | {'MotRip':>6s}")
    for lbl, rds, qg, fpwm, rmul, chat, imul in [
        ("70A 24 kHz 22.5deg, FFT=0 (log19)",        0.95, 65.0, 24000, 1.00, 0.0647, 1.00),
        ("70A 24 kHz 22.5deg, FFT=1 (CURRENT)",      0.95, 65.0, 24000, 1.00, 0.0260, 1.00),
        ("70A 16 kHz + auto/15deg + FFT=1",          0.95, 65.0, 16000, 1.00, 0.0260, 0.96),
        ("70A 24 kHz + airflow/heatsink (-40%)",     0.95, 65.0, 24000, 0.60, 0.0260, 1.00),
        ("70A 16 kHz + auto timing + airflow",       0.95, 65.0, 16000, 0.60, 0.0260, 0.96),
        ("55A 24 kHz stagnant (+15% Rth)",           0.75, 55.0, 24000, 1.15, 0.0260, 1.00),
        ("55A 16 kHz + auto timing (stagnant)",      0.75, 55.0, 16000, 1.15, 0.0260, 0.96),
        ("55A 24 kHz + airflow/heatsink (-40%)",     0.75, 55.0, 24000, 1.15 * 0.60, 0.0260, 1.00),
    ]:
        L = channel_loss(15.3, 5.08 * imul, 0.49, fpwm, R_ds_mohm=rds, Q_g_nc=qg, chatter=chat)
        R = r_th * rmul
        p4a = 4.0 * L["P_act"]
        dT = p4a * R
        T_pcb = T_AMB_DEFAULT + (P_IDLE_4CH_W + p4a) * R
        print(f"{lbl:42s} | {p4a:5.2f}W | {dT:+6.1f}C | {T_pcb:5.1f}C | {T_pcb+5.5:5.1f}C | {L['dI_pp']:4.1f}A | {L['P_mot_rip']:5.3f}W")


def _select_esc_channel(e4, esc0, ch):
    """Reuse an active 4way session to switch target channel (0..3) and refresh flash layout."""
    if ch == 0:
        return esc0
    data = e4.init_flash(esc0.fd, ch, e4.time.monotonic())
    esc0.signature, esc0.pin, esc0.mode = data[0] | data[1] << 8, data[2], data[3]
    esc0.name, esc0.flash_size, esc0.base, esc0.app, esc0.settings = e4.AM32_MCUS.get(
        esc0.signature, ("unknown", 0, 0, 0, 0))
    esc0.shift, esc0.v3 = 0, False
    try:
        d = e4.fourway(esc0.fd, e4.DEVICE_READ, e4.DEVINFO_ADDR, bytes([64])) if esc0.mode == 4 else b""
    except e4.CheckFailed:
        d = b""
    if d[:8] == e4.DEVINFO_MAGIC and 27 <= d[17] <= 64 and d[18] <= 8:
        esc0.shift, esc0.v3 = d[18], True
        esc0.app, esc0.name_addr, esc0.settings = (
            int.from_bytes(d[o:o + 2], "little") << esc0.shift for o in (19, 21, 23))
    else:
        esc0.name_addr = esc0.settings - 32
    return esc0


def run_esc_4way_action(device, action, pwm_khz=None, variable_pwm=None, advance_level=None,
                        auto_advance=None, no_exit=False, backup_path="", esc_4way_path=DEFAULT_ESC_4WAY):
    """Read or update AM32 PWM frequency / timing across ESC 0..3 over Kakute H7 4way passthrough (PROPS OFF)."""
    if not os.path.isfile(esc_4way_path):
        raise SystemExit(f"esc_4way.py not found at {esc_4way_path}")
    sys.path.insert(0, os.path.dirname(esc_4way_path))
    import esc_4way as e4
    import json

    if not device:
        ports = sorted(glob.glob("/dev/serial/by-id/usb-Holybro_PX4_KakuteH7*"))
        if not ports:
            raise SystemExit("Kakute H7 USB port not found")
        device = ports[0]

    fd, seen = e4.open_serial(device, keep_dtr=no_exit)
    if e4.mavlink_heartbeat_seen(seen):
        os.close(fd)
        device = e4.mavlink_esc_mode(device)
        fd = e4.open_serial(device, keep_dtr=no_exit)[0]
    backup = {}
    try:
        esc0 = e4.Esc(fd, 0)
        print("ESC 1:", esc0.describe())
        for ch in range(4):
            esc = _select_esc_channel(e4, esc0, ch)
            fw_name = e4.firmware_name(esc.read(esc.name_addr, 32, quiet=True))
            blk = esc.read(esc.settings, e4.AM32_SETTINGS_LEN, quiet=True)
            info = decode_am32_settings(blk)
            info["fw_name"] = fw_name
            backup[f"esc_{ch+1}"] = {"hex": blk.hex(), "decoded": info}
            print(f"ESC {ch+1} BEFORE: {info}")
            if action == "set":
                new_blk = patch_am32_pwm_settings(
                    blk, pwm_khz=pwm_khz, variable_pwm=variable_pwm, comp_pwm=1,
                    advance_level=advance_level, auto_advance=auto_advance,
                )
                again = esc.write_settings(new_blk)
                print(f"ESC {ch+1} AFTER : {decode_am32_settings(again)}")
        if backup_path:
            bdir = os.path.dirname(backup_path)
            if bdir:
                os.makedirs(bdir, exist_ok=True)
            with open(backup_path, "w") as fh:
                json.dump(backup, fh, indent=2)
            print(f"Saved ESC EEPROM backup -> {backup_path}")
        if not no_exit:
            e4.fourway(fd, e4.EXIT)
            print("InterfaceExit: FC rebooting back to normal MAVLink mode")
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser(description="ESC electro-thermal physics model & AM32 PWM/timing config tool")
    ap.add_argument("--read-esc", action="store_true", help="Read live AM32 EEPROM PWM/timing settings over FC USB (PROPS OFF)")
    ap.add_argument("--set-pwm", type=int, default=None, help="Set PWM frequency (kHz, e.g. 16 or 24) on all 4 ESCs (PROPS OFF)")
    ap.add_argument("--variable-pwm", type=int, default=None, choices=[0, 1, 2], help="AM32 variable_pwm mode (0=fixed, 1=range, 2=by_rpm)")
    ap.add_argument("--set-advance", type=int, default=None, help="Set AM32 advance_level byte (26=15.0 deg, 34=22.5 deg)")
    ap.add_argument("--set-auto-advance", type=int, default=None, choices=[0, 1], help="Enable (1) or disable (0) AM32 auto_advance")
    ap.add_argument("--no-exit", action="store_true", help="Keep 4way passthrough session open after command")
    ap.add_argument("--backup", default="", help="Optional JSON path to save raw 192-byte EEPROM backups")
    ap.add_argument("-d", "--device", default="", help="Kakute H7 serial port (auto-detected if omitted)")
    args = ap.parse_args()

    want_set = any(v is not None for v in (args.set_pwm, args.variable_pwm, args.set_advance, args.set_auto_advance))
    if args.read_esc and not want_set:
        run_esc_4way_action(args.device, "read", no_exit=args.no_exit, backup_path=args.backup)
    elif want_set:
        run_esc_4way_action(
            args.device, "set", pwm_khz=args.set_pwm, variable_pwm=args.variable_pwm,
            advance_level=args.set_advance, auto_advance=args.set_auto_advance,
            no_exit=args.no_exit, backup_path=args.backup,
        )
    else:
        validate_flights()


if __name__ == "__main__":
    main()
