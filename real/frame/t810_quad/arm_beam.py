"""Arm beam model: 16 x 14 mm CF tube held in a printed clamp, motor at the tip.

Euler-Bernoulli beam FE (Hermite elements), Winkler foundation where the clamp holds the tube,
point mass + rotary inertia for motor/prop. Gives static tip deflection and root stress at max
thrust, and the first bending frequencies, versus motor radius (= how much arm sticks out).
Compares clamp v2 (this design) with batoc1 (the existing holder) placed at the same spot.
All inputs marked ASSUMED are guesses until the real parts are weighed/measured.
"""
import json, os
import numpy as np
from scipy.linalg import eigh
import design as D

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

E_TUBE = 70e9          # Pa, roll-wrapped CF tube (ASSUMED; 55-90 GPa typical)
OD, ID = 0.016, 0.014  # m, Tarot 650 arm (16 x 14 from its CAD: 1 mm wall)
RHO = 1550.0
I_TUBE = np.pi / 64 * (OD ** 4 - ID ** 4)
A_TUBE = np.pi / 4 * (OD ** 2 - ID ** 2)
E_CLAMP = 2.0e9        # Pa, PETG (PLA 3.5, PA-CF ~4-6)
M_TIP = 0.117          # kg, XRotor 3115 90 g (make_frame.py) + 10" prop 12 g + motor mount 15 g (ASSUMED)
J_TIP = 5.0e-5         # kg m^2, 3115 motor + averaged 10" prop diametral inertia (ASSUMED)
T_MAX = 16.0           # N, 3115 900KV + 10" on 4S, from the real hover throttle (docs/competition-p2p.md)
TUBE_LEN = 0.250       # m, user: the arm on the drone now is ~25 cm (2026-11-26)
MOTOR_INSET = 0.020    # m, motor centre to tube end


def clamp_regions(kind):
    """Returns list of (s_from, s_to, k [N/m per m]) in metres for the clamp holding the tube."""
    b = OD                                  # contact width
    t_p = (D.HALF_H + D.CLAMP_GAP - 8.0) / 1000  # plastic between groove bottom and plate
    k_block = 2 * E_CLAMP * b / t_p         # both halves (preloaded)
    k_collar = 0.1 * k_block                # half-shell collar, much softer (ASSUMED 10 %)
    if kind == 'v2':
        return [(D.TUBE_STOP / 1000, D.BLOCK_END / 1000, k_block), (D.BLOCK_END / 1000, D.COLLAR_END / 1000, k_collar)]
    if kind == 'batoc1':
        s0 = D.TUBE_STOP / 1000 - 0.0046     # same tube start, batoc1 stop wall at 4.6 mm
        return [(s0 + 0.0046, s0 + 0.0378, k_block), (s0 + 0.0378, s0 + 0.0604, k_collar)]
    raise ValueError(kind)


def model(kind, motor_r, e_tube=E_TUBE, k_scale=1.0, n_el=120, thrust=None, full=False):
    s_start = D.TUBE_STOP / 1000
    s_end = motor_r + MOTOR_INSET
    nodes = np.linspace(s_start, s_end, n_el + 1)
    # make sure the motor and clamp boundaries are nodes
    extra = [motor_r] + [x for r in clamp_regions(kind) for x in r[:2]]
    nodes = np.sort(np.r_[nodes, [x for x in extra if s_start <= x <= s_end]])
    keep = np.r_[True, np.diff(nodes) > 1e-5]
    nodes = nodes[keep]; n = len(nodes)
    K = np.zeros((2 * n, 2 * n)); M = np.zeros_like(K)
    EI = e_tube * I_TUBE; rA = RHO * A_TUBE
    regs = clamp_regions(kind)
    for i in range(n - 1):
        L = nodes[i + 1] - nodes[i]
        ke = EI / L ** 3 * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                                     [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
        me = rA * L / 420 * np.array([[156, 22 * L, 54, -13 * L], [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                                      [54, 13 * L, 156, -22 * L], [-13 * L, -3 * L * L, -22 * L, 4 * L * L]])
        mid = 0.5 * (nodes[i] + nodes[i + 1])
        kf = sum(k for a, b, k in regs if a - 1e-9 <= mid <= b + 1e-9) * k_scale
        if kf:
            ke = ke + kf * L / 420 * np.array([[156, 22 * L, 54, -13 * L], [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                                               [54, 13 * L, 156, -22 * L], [-13 * L, -3 * L * L, -22 * L, 4 * L * L]])
        idx = [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3]
        K[np.ix_(idx, idx)] += ke; M[np.ix_(idx, idx)] += me
    im = int(np.argmin(np.abs(nodes - motor_r)))
    M[2 * im, 2 * im] += M_TIP; M[2 * im + 1, 2 * im + 1] += J_TIP
    # the tube's inner end butts the stop wall: no extra constraint; foundation holds it
    T = T_MAX if thrust is None else thrust
    F = np.zeros(2 * n); F[2 * im] = T
    u = np.linalg.solve(K, F)
    w, V = eigh(K, M)
    f = np.sqrt(np.abs(w[:3])) / (2 * np.pi)
    # root moment where the tube leaves the clamp
    s_exit = regs[-1][1]
    M_exit = T * (motor_r - s_exit)
    sigma = M_exit * (OD / 2) / I_TUBE / 1e6
    out = dict(f1=f[0], f2=f[1], tip_mm=u[2 * im] * 1000, sigma_MPa=sigma, free_mm=(motor_r - s_exit) * 1000)
    if full:
        # clamp line load on the tube (N/m, + = tube pushed up by... i.e. tube presses the upper half)
        kf = np.array([sum(k for a, b, k in regs if a - 1e-9 <= x <= b + 1e-9) * k_scale for x in nodes])
        out.update(nodes=nodes, w=u[0::2], q=kf * u[0::2])
    return out


def rpm_bands(prop_in, hover_N, max_N, ct=0.11):
    D_ = prop_in * 0.0254
    k = ct * 1.225 * D_ ** 4
    n_h, n_m = np.sqrt(hover_N / k), np.sqrt(max_N / k)
    return n_h, n_m   # rev/s


if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    radii = np.arange(0.200, 0.3551, 0.005)
    res = {}
    for kind in ('v2', 'batoc1'):
        res[kind] = [model(kind, r) for r in radii]
    r_default = D.TUBE_STOP / 1000 + TUBE_LEN - MOTOR_INSET   # uncut arm (TUBE_LEN)
    out = {}
    for kind in ('v2', 'batoc1'):
        m = model(kind, r_default)
        lo = model(kind, r_default, e_tube=55e9, k_scale=0.5); hi = model(kind, r_default, e_tube=90e9, k_scale=1.5)
        out[kind] = dict(motor_r_mm=round(r_default * 1000), wheelbase_mm=round(2 * r_default * 1000),
                         f1_Hz=round(m['f1'], 1), f1_range_Hz=[round(lo['f1'], 1), round(hi['f1'], 1)],
                         f2_Hz=round(m['f2'], 1), tip_deflection_mm=round(m['tip_mm'], 2),
                         root_stress_MPa=round(m['sigma_MPa'], 1), free_length_mm=round(m['free_mm']))
        print(kind, out[kind])
    # rotor bands
    bands = {
        '15x5 (Tarot 650 class), hover 7.8 N -> max 25 N': rpm_bands(15, 7.8, 25.0),
        '10" (current 3115 900KV), hover 6.9 N -> max 16 N': rpm_bands(10, 6.9, 16.0),
    }
    for k, (a, b) in bands.items():
        print('%-50s 1P %.0f-%.0f Hz (%.0f-%.0f rpm), 2P %.0f-%.0f Hz' % (k, a, b, a * 60, b * 60, 2 * a, 2 * b))
    # required motor radius for 15" props: tip gap >= 0.1 R between neighbours (X: spacing = r*sqrt2)
    for p in (10, 13, 15):
        R = p * 0.0254 / 2
        print('%d" props: neighbour tip gap 10%% R needs motor r >= %.0f mm (wheelbase %.0f)' % (p, (2 * R * 1.1) / np.sqrt(2) * 1000, 2 * (2 * R * 1.1) / np.sqrt(2) * 1000))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for kind, st in (('v2', '-'), ('batoc1', '--')):
        ax.plot(radii * 1000, [x['f1'] for x in res[kind]], st, color='C0' if kind == 'v2' else 'C7', lw=2,
                label=f'arm 1st bending, clamp {kind}')
    lo = [model('v2', r, e_tube=55e9, k_scale=0.5)['f1'] for r in radii]
    hi = [model('v2', r, e_tube=90e9, k_scale=1.5)['f1'] for r in radii]
    ax.fill_between(radii * 1000, lo, hi, color='C0', alpha=0.15, label='v2, E 55-90 GPa, clamp 0.5-1.5x')
    a, b = bands['15x5 (Tarot 650 class), hover 7.8 N -> max 25 N']
    ax.axhspan(a, b, color='C3', alpha=0.15, label=f'15" prop 1P (hover {a:.0f} Hz -> max {b:.0f} Hz)')
    ax.axhline(a, color='C3', lw=1)
    a2, b2 = bands['10" (current 3115 900KV), hover 6.9 N -> max 16 N']
    ax.axhspan(a2, b2, color='C2', alpha=0.12, label=f'10" prop 1P ({a2:.0f}-{b2:.0f} Hz)')
    ax.axvline(r_default * 1000, color='k', lw=1, ls=':')
    ax.text(r_default * 1000 + 2, 40, 'uncut 250 mm arm', rotation=90, fontsize=8)
    ax.axvline(299, color='C3', lw=1, ls=':')
    ax.text(301, 40, '15" min (10% tip gap)', rotation=90, fontsize=8, color='C3')
    ax.set_xlabel('motor radius from frame centre, mm'); ax.set_ylabel('frequency, Hz'); ax.set_ylim(0, 260)
    ax.set_title('Arm first bending mode vs motor radius (16x14 CF tube, 120 g motor+prop)', fontsize=10)
    ax.legend(fontsize=7, loc='upper right'); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(RES, 'arm_modes.png'), dpi=120)
    out['bands'] = {k: [round(v[0], 1), round(v[1], 1)] for k, v in bands.items()}
    out['sweep'] = dict(radius_mm=(radii * 1000).round().tolist(), v2_f1=[round(x['f1'], 1) for x in res['v2']],
                        batoc1_f1=[round(x['f1'], 1) for x in res['batoc1']])
    json.dump(out, open(os.path.join(RES, 'arm_results.json'), 'w'), indent=1)
