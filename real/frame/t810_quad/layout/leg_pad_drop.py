"""Drop survival with an EVA foam pad on each foot (leg_pad.py), on concrete.

  cd real/frame/t810_quad && python3 layout/leg_pad_drop.py            # table for the candidate pads
  python3 layout/leg_pad_drop.py --f50 22 --side 50 --t 30             # YOUR foam: scale reading (kg) when
                                                                       # a side x side x t block is pressed to half height

Model (2026-11-29). One foot carries a quarter of the drone (a one-foot-first landing gives about the
same peak per foot: the drone rotates, effective mass 0.73 kg vs 0.78 kg). Foam and frame are springs
in series; the drop energy m g (h + travel) goes into the foam work plus the frame's elastic energy.
  * Foam: closed-cell EVA, quasi-static curves fitted by Chen et al., Polymers 16 (2024) 34 (Rusch fit
    sigma = A e^m + B e^n, MPa, densities 80-180 kg/m3). Impact stiffens the foam: x1.2-1.8 on stress
    (the paper's rate law only covers up to 0.4 /s; a landing is ~50-100 /s).
  * Frame: 109 N/mm per foot (arm, leg, T-joint, cap; x0.4-1.2 for bolted printed joints), the cage
    in series. Same numbers as the bare-leg crash estimate.
  * Break: ~300 N per foot (T-joint 25 MPa at 150 N, PETG ~50 MPa; arm clamp ~330 N), x0.8-1.1 for
    PETG strength and x1.0-1.5 plastic reserve. First lasting marks (whitening at the hot spots) ~140 N.
Survival = share of 20000 samples over those ranges whose peak foot force stays under the break.
"""
import argparse
import numpy as np

g = 9.81
M = 3.13 + 4 * 0.010          # AUW with pads (each ~13 g instead of the 4 g rubber cap)
K_FOOT = 109e3                # N/m per foot, rigid floor
K_CAGE = 1.94e6               # N/m, cage vertical (cage_fea), whole drone
F_BREAK = 300.0
F_MARK = 140.0
RUSCH = {80: (3.095, 7.669, 0.281, 0.557), 95: (3.186, 6.981, 0.307, 0.357),
         106: (3.349, 6.493, 0.354, 0.323), 124: (4.406, 6.363, 0.452, 0.349),
         180: (5.386, 5.532, 0.567, 0.314)}
NS = 20000
rng = np.random.default_rng(3)


def sigma(e, rho=80, scale=1.0):
    A, m, B, n = RUSCH[rho]
    e = np.minimum(e, 0.92)
    return scale * (A * e**m + B * e**n)          # MPa


def peak_force(h, area_mm2, t_mm, rho=80, scale=1.0, rate=1.0, kf=K_FOOT):
    """Peak foot force (N) for a drop of h metres; foam + frame in series, quarter mass per foot."""
    m = M / 4
    k = 1 / (1 / kf + 4 / K_CAGE)
    e = np.linspace(0, 0.92, 4001)
    F = sigma(e, rho, scale) * rate * area_mm2                 # N
    x = e * t_mm / 1000                                       # foam travel, m
    W = np.concatenate([[0], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(x))])
    U = W + F**2 / (2 * k)
    need = m * g * (h + x + F / k)
    i = np.argmax(U >= need)
    if U[i] < need[i]:
        return np.inf, 1.0
    return F[i], e[i]


def survival(h, area, t, rho=80, scale=1.0, n=NS // 20):
    rate = rng.uniform(1.2, 1.8, n)
    kf = K_FOOT * np.exp(rng.uniform(np.log(0.4), np.log(1.2), n))
    s = rng.uniform(0.8, 1.1, n) * rng.uniform(1.0, 1.5, n)
    sc = scale * rng.uniform(0.85, 1.15, n)                    # batch-to-batch foam
    out = np.array([peak_force(h, area, t, rho, sc[i], rate[i], kf[i]) for i in range(n)])
    F, e = out[:, 0], out[:, 1]
    return np.mean(F < F_BREAK * s), np.mean(F < F_MARK), np.median(F), np.median(e)


def bare(h, n=NS):
    kf = K_FOOT * np.exp(rng.uniform(np.log(0.4), np.log(1.2), n))
    s = rng.uniform(0.8, 1.1, n) * rng.uniform(1.0, 1.5, n)
    k = 1 / (1 / (4 * kf) + 1 / K_CAGE)
    W = M * g
    F = (W + np.sqrt(W**2 + 2 * k * W * h)) / 4
    return np.mean(F < F_BREAK * s)


def table(cands, heights):
    print('Drop on concrete, motors off. Each cell: survive % / median peak N per foot / median foam strain')
    print('%-34s' % 'pad' + ''.join('%17s' % ('%.2f m' % h) for h in heights))
    print('%-34s' % 'bare leg (3 mm rubber cap)' + ''.join('%17s' % ('%3.0f%%' % (100 * bare(h))) for h in heights))
    for name, area, t, rho, sc in cands:
        row = []
        for h in heights:
            p, pm, F, e = survival(h, area, t, rho, sc)
            row.append('%3.0f%% %4.0fN %3.0f%%' % (100 * p, F, 100 * e))
        print('%-34s' % name + ''.join('%17s' % c for c in row))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--f50', type=float, help='kitchen/bathroom scale reading (kg) with the block pressed to half height')
    ap.add_argument('--side', type=float, default=50.0, help='side of the tested square block, mm')
    ap.add_argument('--t', type=float, default=30.0, help='thickness of the tested block, mm')
    a = ap.parse_args()
    H = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    if a.f50:
        # stress at 50 % of the user's foam vs the 80 kg/m3 fit -> scale, then size the footprint
        s50 = a.f50 * g / a.side**2
        sc = s50 / sigma(0.5)
        print('your foam: %.0f kPa at 50 %% (80 kg/m3 EVA: %.0f kPa) -> curve x%.2f' % (s50 * 1e3, sigma(0.5) * 1e3, sc))
        c = [('%g x %g x %g mm (tested block)' % (a.side, a.side, a.t), a.side**2, a.t, 80, sc)]
        for side in (45, 40, 35, 30, 25):
            if side < a.side:
                c.append(('%g x %g x %g mm' % (side, side, a.t), side**2, a.t, 80, sc))
        c.append(('%g x %g x %g mm (2 layers)' % (min(35, a.side), min(35, a.side), 2 * a.t), min(35, a.side)**2, 2 * a.t, 80, sc))
        table(c, H)
    else:
        c = [('50x50x30 EVA 80 kg/m3 (your idea)', 2500, 30, 80, 1.0),
             ('50x50x30 EVA 124 kg/m3', 2500, 30, 124, 1.0),
             ('40x40x30 EVA 80', 1600, 30, 80, 1.0),
             ('30x30x30 EVA 80', 900, 30, 80, 1.0),
             ('25x25x30 EVA 80', 625, 30, 80, 1.0),
             ('30x30x50 EVA 80', 900, 50, 80, 1.0),
             ('30x30x60 EVA 80 (2 x 30)', 900, 60, 80, 1.0),
             ('50x50x30 soft foam, 1/3 of EVA 80', 2500, 30, 80, 1 / 3)]
        table(c, H)
        print('\nHard landing with motors on, touchdown speed v (= drop of v^2/2g): first marks %', '(peak < %d N)' % F_MARK)
        for name, area, t, rho, sc in c:
            r = []
            for v in (0.7, 1.0, 1.5, 2.0):
                p, pm, F, e = survival(v * v / 2 / g, area, t, rho, sc)
                r.append('%.1f m/s %3.0f%%/%3.0f%%' % (v, 100 * pm, 100 * p))
            print('%-34s' % name + '   '.join(r) + '   (no marks / survive)')
