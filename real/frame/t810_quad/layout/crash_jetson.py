"""What a crash does to the Jetson Nano: shock pulse at the tray for each crash case, passed through the
Jetson's 4 rubber grommets, against the module's rating.

  cd real/frame/t810_quad && python3 layout/crash_jetson.py        # ~1 min, prints the table
  -> results/crash_jetson.json

Model (2026-11-30). Each case gives the frame's deceleration pulse at the tray as a half sine (peak A,
length T), from a lumped spring-mass model with the same frame numbers as leg_pad_drop.py:
  * legs: 109 N/mm per foot (x0.4-1.2), break ~300 N per foot (x0.8-1.65 incl. plastic reserve);
    when they break they absorb their elastic energy x1-1.5, then the drone falls the last 150 mm onto
    the battery (pack + FR4 tray in series, 300-1500 N/mm). The Jetson sits on the tray right above it.
  * arms: sideways spring at the motor 41 N/mm (x0.7-1.3); the arm clamp gives way at ~23 N m.
  * front of the cage (a post between the front props, or a wall after both front arms fold): D430
    cradle 300-3000 N/mm, gives way at ~300-450 N; then the cage's fore-aft stiffness (264 Hz mode with
    1.37 kg on it: 3760 N/mm) stops the rest.
  * EVA pads: leg_pad_drop.peak_force (30 x 30 x 30 mm, 80 kg/m3).
Mount: 330 g Jetson (dev kit with heatsink + fan). First design: 4 FC-stack grommets, 20-80 N/mm together
(40-80 Hz), damping 10 %, 0.7-1.5 mm of free travel, then the squashed rubber stiffens to 400-1200 N/mm
over 0.5 mm. Compared with a hard mount (standoffs, 1000-3000 N/mm) and a long-travel isolator (5-10 N/mm,
6-8 mm travel, 20 % damping). The Jetson's peak acceleration comes from integrating the mount under the
pulse. As built (user, 2026-11-30): 4 PE feet 13/10 x 7 mm on M3 bolts, E 20-300 MPa -> 1100-16000 N/mm,
which is a hard mount.
Rating: Jetson Nano module, 140 G half-sine 2 ms, non-operating (data sheet DA-09366-001). Our pulses
are 3-15 ms; for the same peak a longer pulse is harsher on the heavy heatsink sitting on the SO-DIMM
latches. The dev-kit carrier, connectors and the microSD have no rating.
Bands used: < 30 g fine; 30-70 g check (re-seat the module, plugs, SD card); 70-140 g risk (module
can pop out of its latches, plugs tear, solder joints under the heatsink); > 140 g over the rating.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import leg_pad_drop as P

g = 9.81
N = 1500
rng = np.random.default_rng(7)
M = 3.13
IZZ = 0.0551
K_FOOT, K_CAGE, F_BREAK = P.K_FOOT, P.K_CAGE, P.F_BREAK
CLEAR_BATT = 0.150
M_J = 0.33
G_RATING = 140.0


def S(lo, hi, log=False):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), N)) if log else rng.uniform(lo, hi, N)


def pulse_spring(v, k, m):
    w = np.sqrt(k / m)
    return v * w, np.pi / w                       # peak accel, duration


def battery_hit(v, E_absorbed, travel=CLEAR_BATT):
    """After the legs give way: fall the last `travel`, losing E_absorbed, then land on the battery."""
    v2 = np.sqrt(np.maximum(v**2 + 2 * g * travel - 2 * E_absorbed / M, 0.0))
    k = S(3e5, 1.5e6, True)
    return pulse_spring(v2, k, M) + (v2,)


def case_landing_bare(v):
    kf = K_FOOT * S(0.4, 1.2, True)
    s = S(0.8, 1.1) * S(1.0, 1.5)
    k = 1 / (1 / (4 * kf) + 1 / K_CAGE)
    A, T = pulse_spring(v, k, M)
    F = A * M / 4
    brk = F > F_BREAK * s
    Ab, Tb, _ = battery_hit(v, 4 * (F_BREAK * s)**2 / (2 * kf) * S(1.0, 1.5))
    return np.where(brk, Ab, A), np.where(brk, Tb, T), brk


def case_drop_bare(h):
    return case_landing_bare(np.sqrt(2 * g * h))


def case_drop_pads(h):
    A = np.empty(N); T = np.empty(N); brk = np.zeros(N, bool)
    v = np.sqrt(2 * g * h)
    rate = S(1.2, 1.8); kf = K_FOOT * S(0.4, 1.2, True); s = S(0.8, 1.1) * S(1.0, 1.5); sc = S(0.85, 1.15)
    for i in range(N):
        F, e = P.peak_force(h, 900, 30, 80, sc[i], rate[i], kf[i])
        x = e * 0.030 + F / kf[i]
        if F > F_BREAK * s[i]:
            brk[i] = True
            # foam bottomed / legs gave way: foam work ~ F * x / 2 per foot, legs elastic as above
            E = 4 * (0.5 * F_BREAK * s[i] * x + (F_BREAK * s[i])**2 / (2 * kf[i]))
            a, t, _ = battery_hit(np.array([v]), E)
            A[i], T[i] = a[0], t[0]
        else:
            A[i] = 4 * F / M
            T[i] = 2.6 * x / v                     # between a spring (pi x / v) and a constant force (2 x / v)
    return A, T, brk


def case_soft_lawn(h):
    v = np.sqrt(2 * g * h)
    q = S(0.5e6, 1.0e6, True)
    Fs = q * np.pi * 0.010**2 * S(1.0, 1.5)
    stroke = M * g * h / np.maximum(4 * Fs - M * g, 1)
    A = 4 * Fs / M
    T = 2 * stroke / v
    bottom = stroke > CLEAR_BATT
    Ab, Tb, _ = battery_hit(v, 4 * Fs * CLEAR_BATT, travel=0.0)
    return np.where(bottom, Ab, A), np.where(bottom, Tb, T), bottom


def front_of_cage(v):
    """Hit on the D430 / front wall head-on: cradle spring until it gives way, then the cage stops the rest."""
    kc = S(3e5, 3e6, True)
    Fc = S(300, 450)
    A1, T1 = pulse_spring(v, kc, M)
    gives = A1 * M > Fc
    xc = Fc / kc
    v2 = np.sqrt(np.maximum(v**2 - Fc * xc / M - 2 * Fc * 0.015 / M, 0))   # + ~15 mm crushing the cradle and D430
    A2, T2 = pulse_spring(v2, 3.76e6 * S(0.5, 1.0), M)
    return np.where(gives, np.maximum(A2, Fc / M), A1), np.where(gives, T2, T1), gives


def case_post(v, bumper_mm=0):
    if bumper_mm:
        Fp = S(200, 300)
        stroke = 0.5 * M * v**2 / Fp
        ok = stroke < 0.8 * bumper_mm / 1000
        A = Fp / M; T = 2 * stroke / v
        Ab, Tb, br = front_of_cage(np.sqrt(np.maximum(v**2 - 2 * Fp * 0.8 * bumper_mm / 1000 / M, 0)))
        return np.where(ok, A, Ab), np.where(ok, T, Tb), ~ok
    return front_of_cage(v)


def case_wall(v):
    """Flat wall, one front motor first. The arm bends sideways; the Jetson (55 mm behind the CG) also
    feels the yaw kick. If the speed folds both front arms, the cage front reaches the wall."""
    r = 0.285 / np.sqrt(2)
    m_eff = 1 / (1 / M + r**2 / IZZ)
    k_eff = 2 * 3 * 93.2 / 0.19**3 * S(0.7, 1.3, True)
    Fcap = 23.4 * S(0.8, 1.1) * S(1.0, 1.5) / (0.707 * 0.164)
    Fn = np.minimum(v * np.sqrt(k_eff * m_eff), Fcap)
    A1 = Fn / M + Fn * r * 0.055 / IZZ
    T1 = np.pi * np.sqrt(m_eff / k_eff)
    E_arm = Fcap**2 / (2 * k_eff) * S(1.0, 2.0)   # elastic + plastic folding of one arm
    folds = v * np.sqrt(k_eff * m_eff) > Fcap
    v_rem = np.sqrt(np.maximum(v**2 - 2 * 2 * E_arm / M, 0))
    Ab, Tb, _ = front_of_cage(v_rem)
    hit_cage = folds & (v_rem > 0.05)
    return np.where(hit_cage, np.maximum(A1, Ab), A1), np.where(hit_cage, Tb, T1), folds


def case_tipover():
    """Tips over the two side feet onto a motor: the motor force is capped by the clamp, the rotation is
    stopped about the foot line; the Jetson is ~0.21 m from that line."""
    I_p = 0.0328 + M * (0.1357**2 + 0.195**2)
    Fm = np.minimum(S(300, 450), 23.4 * S(0.8, 1.1) * S(1.0, 1.5) / 0.164)
    A = Fm * 0.267 / I_p * 0.21
    T = np.full(N, 0.006)
    return A, T, Fm > 23.4 / 0.164


MOUNTS = {
    # name: (soft k N/m range, free travel m range, final k N/m range, damping)
    'grommet': ((20e3, 80e3), (0.7e-3, 1.5e-3), (400e3, 1200e3), 0.10),   # as designed: 4 FC-stack grommets
    'hard': ((1e6, 3e6), (0.0, 0.0), (1e6, 3e6), 0.05),                    # nylon/brass standoffs, no rubber
    'iso': ((5e3, 10e3), (6e-3, 8e-3), (400e3, 1200e3), 0.20),             # long-travel isolator (20-28 Hz), 8 mm sway room
    'pe_feet': ((1.1e6, 16e6), (0.0, 0.0), (1.1e6, 16e6), 0.08),           # as built: 4 PE feet 13/10 x 7 mm, M3 through-bolt, E 20-300 MPa
}


def mount_response(A, T, mount='grommet'):
    """Peak Jetson acceleration (m/s2) under a half-sine base pulse. Soft spring over the free travel, then
    the rubber stiffens progressively (tangent stiffness rises linearly to the final value over 0.5 mm)."""
    (k0, k1), (g0, g1), (h0, h1), zeta = MOUNTS[mount]
    kg = S(k0, k1, True)
    gap = S(g0, g1) if g1 > 0 else np.zeros(N)
    kh = S(h0, h1, True)
    ramp = 0.5e-3
    c = 2 * zeta * np.sqrt(kg * M_J)
    dt = 2e-6
    tend = T.max() + 0.03
    z = np.zeros(N); zd = np.zeros(N); peak = np.zeros(N)
    t = 0.0
    while t < tend:
        ab = np.where(t < T, A * np.sin(np.pi * t / T), 0.0)
        u = np.maximum(np.abs(z) - gap, 0.0)
        extra = np.where(u < ramp, 0.5 * (kh - kg) / ramp * u**2, 0.5 * (kh - kg) * ramp + (kh - kg) * (u - ramp))
        f = kg * z + np.sign(z) * extra
        acc_abs = -(f + c * zd) / M_J
        zd += (acc_abs - ab) * dt; z += zd * dt
        peak = np.maximum(peak, np.abs(acc_abs))
        t += dt
    return peak


def band(x):
    return np.mean(x < 30), np.mean((x >= 30) & (x < 70)), np.mean((x >= 70) & (x < 140)), np.mean(x >= 140)


CASES = [
    ('landing, 0.7 m/s (normal autoland)', lambda: case_landing_bare(0.7)),
    ('landing, 1.0 m/s', lambda: case_landing_bare(1.0)),
    ('landing, 1.5 m/s', lambda: case_landing_bare(1.5)),
    ('drop 0.2 m, bare legs, concrete', lambda: case_drop_bare(0.2)),
    ('drop 0.5 m, bare legs, concrete', lambda: case_drop_bare(0.5)),
    ('drop 1 m, bare legs, concrete', lambda: case_drop_bare(1.0)),
    ('drop 2 m, bare legs, concrete', lambda: case_drop_bare(2.0)),
    ('drop 5 m, bare legs, concrete', lambda: case_drop_bare(5.0)),
    ('drop 0.3 m, EVA pads 30 mm', lambda: case_drop_pads(0.3)),
    ('drop 0.5 m, EVA pads 30 mm', lambda: case_drop_pads(0.5)),
    ('drop 1 m, EVA pads 30 mm', lambda: case_drop_pads(1.0)),
    ('drop 2 m, EVA pads 30 mm', lambda: case_drop_pads(2.0)),
    ('drop 1 m, soft wet lawn', lambda: case_soft_lawn(1.0)),
    ('drop 2 m, soft wet lawn', lambda: case_soft_lawn(2.0)),
    ('drop 5 m, soft wet lawn', lambda: case_soft_lawn(5.0)),
    ('wall, motor first, 0.5 m/s', lambda: case_wall(0.5)),
    ('wall, motor first, 1 m/s', lambda: case_wall(1.0)),
    ('wall, motor first, 2 m/s', lambda: case_wall(2.0)),
    ('wall, motor first, 4 m/s', lambda: case_wall(4.0)),
    ('post into the D430, 0.5 m/s', lambda: case_post(0.5)),
    ('post into the D430, 1 m/s', lambda: case_post(1.0)),
    ('post into the D430, 2 m/s', lambda: case_post(2.0)),
    ('post, 40 mm foam bumper, 2 m/s', lambda: case_post(2.0, 40)),
    ('tip-over after landing', case_tipover),
]

if __name__ == '__main__':
    rows = []
    print('Jetson peak g: median (90th percentile). Bands for the grommet mount as designed.')
    print('%-36s %8s %7s %6s | %-13s %-13s %-13s | %5s %6s %6s %5s' % (
        'case', 'tray g', 'pulse', 'frame', 'grommets', 'PE feet', '8mm isolator', '<30', '30-70', '70-140', '>140'))
    for name, fn in CASES:
        A, T, brk = fn()
        res = {m: mount_response(A, T, m) / g for m in MOUNTS}
        J = res['grommet']
        b = band(J)
        row = dict(case=name, tray_g_median=float(np.median(A) / g), pulse_ms_median=float(np.median(T) * 1e3),
                   frame_part_breaks=float(np.mean(brk)), bands_grommet=[float(x) for x in b],
                   jetson_g={m: [float(np.median(v)), float(np.percentile(v, 90))] for m, v in res.items()},
                   heatsink_module_load_N_median=float(np.median(J) * g * 0.10))
        rows.append(row)
        cell = lambda m: '%4.0f (%4.0f)  ' % tuple(row['jetson_g'][m])
        print('%-36s %6.0f g %5.1fms %5.0f%% | %s %s %s | %4.0f%% %5.0f%% %5.0f%% %4.0f%%' % (
            name, row['tray_g_median'], row['pulse_ms_median'], 100 * row['frame_part_breaks'],
            cell('grommet'), cell('pe_feet'), cell('iso'), *(100 * x for x in b)))
    with open(os.path.join(ROOT, 'results', 'crash_jetson.json'), 'w') as f:
        json.dump(rows, f, indent=1)
