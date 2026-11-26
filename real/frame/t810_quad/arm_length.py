"""How long should the arms be for 10" props on the 3115 900KV motors?

For each motor radius r (distance motor centre -> frame centre, arm on the 45 deg line):
  f1         arm first bending mode (arm_beam.py model, clamp v2)
  1P band    rotor speed from descent (0.4 x hover thrust) to max thrust; f1 inside it = resonance
             crossed in flight. Hover 6.9 N/motor = 2.8 kg all-up (the drone today).
  tip gap    clearance between neighbouring prop tips (X: motor spacing r*sqrt2)
  blockage   share of each prop disc above the top plate or a clamp (downwash hitting the frame)
  tube       tube length to cut: from the clamp's tube stop (55 mm) to 20 mm past the motor
Writes results/arm_length.png and prints a table.
"""
import os
import numpy as np
import shapely.geometry as sg, shapely.ops as so
import arm_beam as A
import design as D
import plates
from fea_plate import footprints

PROP_IN = 10.0
HOVER_N = 2.8 * 9.81 / 4
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def rpm_hz(thrust):
    return np.sqrt(thrust / (0.11 * 1.225 * (PROP_IN * 0.0254) ** 4))


def main():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    R_p = PROP_IN * 25.4 / 2
    frame = so.unary_union([plates.load('top')['outline'], plates.load('bot')['outline']] + footprints())
    lo1, hov1, hi1 = rpm_hz(0.4 * HOVER_N), rpm_hz(HOVER_N), rpm_hz(A.T_MAX)
    rows = []
    for r in np.arange(190, 291, 5.0):
        m = A.model('v2', r / 1000)
        mlo = A.model('v2', r / 1000, e_tube=55e9, k_scale=0.5)
        c = D.sl_to_xy(r, 0)
        disc = sg.Point(*c).buffer(R_p, 128)
        block = disc.intersection(frame).area / disc.area
        gap = r * np.sqrt(2) - 2 * R_p
        tube = r + A.MOTOR_INSET * 1000 - D.TUBE_STOP
        rows.append((r, m['f1'], mlo['f1'], gap, 100 * block, tube, m['tip_mm'], 2 * r))
    print('1P rotor band (10" prop): descent %.0f Hz, hover %.0f Hz, max %.0f Hz; 2P = double' % (lo1, hov1, hi1))
    print(' motor r  wheelbase  tube cut  f1 (low E)   tip gap   disc over frame  tip defl @%.0f N' % A.T_MAX)
    for r, f1, f1lo, gap, bl, tube, tip, wb in rows:
        flag = 'above 1P max' if f1lo > hi1 else ('in 1P band' if f1lo > lo1 else 'below descent')
        print('  %3.0f mm   %3.0f mm    %3.0f mm   %5.1f (%5.1f) Hz  %4.0f mm   %4.1f %%   %.2f mm   %s' % (r, wb, tube, f1, f1lo, gap, bl, tip, flag))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    rr = [x[0] for x in rows]
    ax[0].plot(rr, [x[1] for x in rows], 'C0', lw=2, label='arm 1st bending (nominal)')
    ax[0].plot(rr, [x[2] for x in rows], 'C0--', lw=1, label='arm 1st bending (E 55 GPa, soft clamp)')
    ax[0].axhspan(lo1, hi1, color='C3', alpha=0.15, label=f'10" rotor 1P: descent {lo1:.0f} - max {hi1:.0f} Hz')
    ax[0].axhline(hov1, color='C3', lw=1, label=f'hover {hov1:.0f} Hz')
    ax[0].axvline(212, color='k', ls=':', lw=1); ax[0].text(214, 40, 'today: 30x30 cm', rotation=90, fontsize=8)
    ax[0].axvline(285, color='0.5', ls=':', lw=1); ax[0].text(287, 40, '250 mm tube', rotation=90, fontsize=8)
    ax[0].set_xlabel('motor radius, mm'); ax[0].set_ylabel('Hz'); ax[0].set_ylim(0, 260); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
    ax[1].plot(rr, [x[4] for x in rows], 'C1', lw=2, label='prop disc over plate/clamp, %')
    ax2 = ax[1].twinx(); ax2.plot(rr, [x[3] for x in rows], 'C2', lw=2, label='neighbour tip gap, mm')
    ax[1].set_xlabel('motor radius, mm'); ax[1].set_ylabel('% of disc', color='C1'); ax2.set_ylabel('mm', color='C2')
    ax[1].grid(alpha=0.3); ax[1].set_title('10" props', fontsize=9); ax[0].set_title('arm mode vs rotor speed (3115 + 10")', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(RES, 'arm_length.png'), dpi=120)


if __name__ == '__main__':
    main()
