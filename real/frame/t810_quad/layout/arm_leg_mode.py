"""Arm first bending mode with the landing leg hanging off it (arm_beam.py model + leg mass).

  python3 layout/arm_leg_mode.py

The leg (joint + tube + foot, ~49 g) is a point mass on the arm plus a rotary inertia about the
arm's bending axis: when the arm tilts, the leg's centre (~120 mm below) swings sideways.
Rotor once-per-rev on 10" props: 70 Hz descent, 111 Hz hover, 169 Hz full thrust.
"""
import os, sys, json
import numpy as np
from scipy.linalg import eigh
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import arm_beam as A
import design as D
import layout as L


def f_arm(leg_s=None, leg_m=0.049, splay=12.0, motor_r=0.285, n_el=160):
    s0 = D.TUBE_STOP / 1000; s1 = motor_r + A.MOTOR_INSET
    nodes = np.linspace(s0, s1, n_el + 1)
    extra = [motor_r] + [x for r in A.clamp_regions('v2') for x in r[:2]] + ([leg_s] if leg_s else [])
    nodes = np.unique(np.round(np.sort(np.r_[nodes, [x for x in extra if s0 <= x <= s1]]), 7)); n = len(nodes)
    K = np.zeros((2 * n, 2 * n)); M = np.zeros_like(K)
    EI = A.E_TUBE * A.I_TUBE; rA = A.RHO * A.A_TUBE; regs = A.clamp_regions('v2')
    for i in range(n - 1):
        Ls = nodes[i + 1] - nodes[i]
        H = np.array([[156, 22 * Ls, 54, -13 * Ls], [22 * Ls, 4 * Ls * Ls, 13 * Ls, -3 * Ls * Ls],
                      [54, 13 * Ls, 156, -22 * Ls], [-13 * Ls, -3 * Ls * Ls, -22 * Ls, 4 * Ls * Ls]]) * Ls / 420
        ke = EI / Ls ** 3 * np.array([[12, 6 * Ls, -12, 6 * Ls], [6 * Ls, 4 * Ls * Ls, -6 * Ls, 2 * Ls * Ls],
                                      [-12, -6 * Ls, 12, -6 * Ls], [6 * Ls, 2 * Ls * Ls, -6 * Ls, 4 * Ls * Ls]])
        mid = 0.5 * (nodes[i] + nodes[i + 1])
        kf = sum(k for a, b, k in regs if a - 1e-9 <= mid <= b + 1e-9)
        idx = [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3]
        K[np.ix_(idx, idx)] += ke + kf * H; M[np.ix_(idx, idx)] += rA * H
    im = int(np.argmin(np.abs(nodes - motor_r)))
    M[2 * im, 2 * im] += A.M_TIP; M[2 * im + 1, 2 * im + 1] += A.J_TIP
    if leg_s:
        il = int(np.argmin(np.abs(nodes - leg_s)))
        # leg CG: tube 18.3 g centred 133 mm down the leg, joint 26.8 g at the arm, foot 4 g at the end
        a = np.radians(splay); Lg = L.LEG_L / 1000
        parts = [(0.0268, 0.0, 0.0), (0.0183, Lg / 2, 0.0), (0.004, Lg, 0.0)]
        m = sum(p[0] for p in parts)
        # offsets of each part from the arm node: down d*cos(a), outward along the arm d*sin(a)
        J = 0.0; cross = 0.0; mx = 0.0
        for mp, d, _ in parts:
            dz, ds = d * np.cos(a), d * np.sin(a)
            J += mp * (dz ** 2 + ds ** 2)        # rotation about the lateral axis through the node
            mx += mp * dz                        # couples arm slope with ... (vertical motion unaffected)
        J += 0.0183 * Lg ** 2 / 12
        M[2 * il, 2 * il] += m
        M[2 * il + 1, 2 * il + 1] += J
        # vertical translation of the node moves the leg vertically; slope swings it about the node;
        # the splay couples them: an outward offset ds makes vertical motion = w + ds*theta
        cpl = sum(mp * d * np.sin(a) for mp, d, _ in parts)
        M[2 * il, 2 * il + 1] += cpl; M[2 * il + 1, 2 * il] += cpl
    w, _ = eigh(K, M)
    return np.sqrt(np.abs(w[:2])) / (2 * np.pi)


if __name__ == '__main__':
    R = {}
    R['no_leg'] = f_arm(None).round(1).tolist()
    for s, sp in ((0.140, 12.0), (0.140, 0.0), (0.180, 0.0), (0.200, 0.0), (0.120, 12.0)):
        R['leg_s%.0f_splay%.0f' % (s * 1000, sp)] = f_arm(s, splay=sp).round(1).tolist()
    for k, v in R.items():
        print('%-22s arm modes %s Hz' % (k, v))
    json.dump(R, open(os.path.join(ROOT, 'results', 'arm_leg_mode.json'), 'w'), indent=1)
