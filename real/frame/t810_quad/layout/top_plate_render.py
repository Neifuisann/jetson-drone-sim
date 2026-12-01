"""How the top carbon plate goes on, after the FC stack (fc_stack_render.py): one picture per step.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/top_plate_render.py
  -> results/top_plate_steps/stepNN.png + results/top_plate_steps.png (all steps on one sheet)

Order follows docs/drone-layout.md "Build order" step 3: the 8 outer standoffs go onto the top plate
first (loosely), the plate goes down on the arm clamps, the 16 clamp bolts set the gap, the standoff
bolts are tightened last. The 4 centre standoffs (already on the bottom plate under the FC base) take
the lidar mast's 4 x M3 x 10 from above (top_mounts.py since 2026-11-29).
Needs out/layout/asm_*.stl (build_layout.py) and out/holes.json (build_cad.py). The model's plate gap
is 25 mm; the built frame is 26.0 mm, made up by 2 x 0.5 mm washers per standoff (not drawn).
"""
import json, os, sys
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import fc_mount as F
import fc_stack_render as S
import layout as L

OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')
ZB, ZT = F.Z_PLATE_TOP, F.Z_TOP_UNDER          # -12.5, 12.5
ZT_TOP = ZT + 2.0
C_TUBE = (0.15, 0.15, 0.17)
C_CLAMP_LO = (0.95, 0.55, 0.10)
C_CLAMP_UP = (1.00, 0.72, 0.30)
C_MAST = (0.30, 0.55, 0.85)
C_GPS = (0.35, 0.70, 0.45)
CENTRE = [p for p in L.PLATE_SPACERS if abs(p[0]) < 20 and abs(p[1]) < 40]
OUTER = [p for p in L.PLATE_SPACERS if p not in CENTRE]
CLAMP_BOLTS = [(h['x'], h['y']) for h in json.load(open(os.path.join(ROOT, 'out', 'holes.json')))['holes']]


def load(n):
    return trimesh.load(os.path.join(OUT, n + '.stl'))


def tubes(s0=55.0, s1=135.0):
    ms = []
    for sx in (1, -1):
        for sy in (1, -1):
            u = np.array([sx, sy, 0.0]) / np.sqrt(2)
            c = trimesh.creation.cylinder(radius=8.0, height=s1 - s0, sections=40)
            c.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], u))
            c.apply_translation(u * (s0 + s1) / 2)
            ms.append(c)
    return trimesh.util.concatenate(ms)


def groups():
    G = {}
    G['plate_bot'] = [(S.C_PLATE, load('asm_plate_bot'))]
    cl = load('asm_arm_clamps').split(only_watertight=False)
    G['clamp_lo'] = [(C_CLAMP_LO, trimesh.util.concatenate([c for c in cl if c.centroid[2] < 0]))]
    G['clamp_up'] = [(C_CLAMP_UP, trimesh.util.concatenate([c for c in cl if c.centroid[2] > 0]))]
    G['tubes'] = [(C_TUBE, tubes())]
    stack = []
    for g, _, rgb, m, op in S.parts():
        if g != 'plate':
            stack.append((rgb, m))
    G['stack'] = stack
    G['so_centre'] = [(S.C_BRASS, trimesh.util.concatenate([S.hex_standoff(p, ZB, ZT) for p in CENTRE]))]
    G['so_outer'] = [(S.C_BRASS, trimesh.util.concatenate([S.hex_standoff(p, ZB, ZT) for p in OUTER]))]
    G['plate_top'] = [(S.C_PLATE, load('asm_plate_top'))]
    # M3 x 8 from above into the 8 outer standoffs (head on the top plate)
    G['so_bolts'] = [(S.C_STEEL, trimesh.util.concatenate([S.socket_bolt(ZT_TOP, 8 - 2, p, up=False) for p in OUTER]))]
    # 16 clamp bolts M3 x 40: OD 7 washer + head on top, OD 9 washer + nyloc under the bottom plate
    zb_under = ZB - 2.0
    top = [S.tube(3.5, 1.6, ZT_TOP, ZT_TOP + 0.5, p) for p in CLAMP_BOLTS]
    top += [S.socket_bolt(ZT_TOP + 0.5, 40, p, up=False) for p in CLAMP_BOLTS]
    G['clamp_bolts'] = [(S.C_STEEL, trimesh.util.concatenate(top))]
    bot = [S.tube(4.5, 1.6, zb_under - 0.5, zb_under, p) for p in CLAMP_BOLTS]
    bot += [S.hexnut(5.5, 4.0, zb_under - 4.5, p) for p in CLAMP_BOLTS]
    G['nylocs'] = [(S.C_STEEL, trimesh.util.concatenate(bot[:16])), ((0.9, 0.3, 0.2), trimesh.util.concatenate(bot[16:]))]
    G['mast'] = [(C_MAST, load('asm_lidar_mast'))]
    G['mast_bolts'] = [(S.C_STEEL, trimesh.util.concatenate([S.socket_bolt(ZT_TOP + 3.5, 10, p, up=False)
                                                              for p in CENTRE]))]
    G['gps'] = [(C_GPS, load('asm_gps_pedestal'))]
    G['lidar'] = [((0.15, 0.15, 0.2), load('asm_lidar_model'))]
    G['gps_unit'] = [((0.2, 0.35, 0.8), load('asm_gps_model'))]
    return G


BASE = ['plate_bot', 'clamp_lo', 'tubes', 'stack', 'so_centre']
STEPS = [
    # (have, new, lift, guide points, guide z, title, note)
    (BASE, [], 0, [], 0,
     'Step 1: start here. Arms in their lower clamp halves, FC stack done',
     'Plug every FC cable NOW (RX, telemetry to the Jetson, GPS lead out at the rear, ESC 8-pin): the FC is boxed in after this'),
    (BASE, ['clamp_up'], 18, CLAMP_BOLTS, 0,
     'Step 2: upper clamp halves on the tubes',
     'Each arm = one A + one B (mirror halves). Tube end against the stop at 55 mm, motor wires through the stop hole'),
    (BASE + ['clamp_up'], ['plate_top', 'so_outer', 'so_bolts'], 45, OUTER, ZB,
     'Step 3 (bench): 8 outer standoffs onto the top plate, then lower it',
     'M3 x 8 from above, FINGER TIGHT, 2 x 0.5 mm washers between plate and standoff. Plate front = arrow on the bottom plate'),
    (BASE + ['clamp_up', 'plate_top', 'so_outer', 'so_bolts'], ['clamp_bolts', 'nylocs'], 30, CLAMP_BOLTS, ZT_TOP,
     'Step 4: 16 clamp bolts M3 x 40, washer OD 7 on top, OD 9 + nyloc below',
     'Tighten crosswise, arm by arm: until the halves stop moving on the tube, then 1/4 turn (~0.25 N m). Not more: PETG creeps'),
    (BASE + ['clamp_up', 'plate_top', 'so_outer', 'so_bolts', 'clamp_bolts', 'nylocs'], ['mast', 'mast_bolts'], 30, CENTRE, ZT_TOP,
     'Step 5: tighten the 8 standoff bolts, then the lidar mast: 4 x M3 x 10 into the centre standoffs',
     'Each standoff snug: turns by hand with drag. Rattles -> add a washer. Clamp halves gap opens -> take one out'),
    (BASE + ['clamp_up', 'plate_top', 'so_outer', 'so_bolts', 'clamp_bolts', 'nylocs', 'mast', 'mast_bolts'], ['gps', 'lidar', 'gps_unit'], 25, [], 0,
     'Step 6: GPS frame at the rear, lidar on the mast',
     'GPS frame: 4 x M3 x 6 up from between the plates into its pressed-in nuts; GPS on VHB, arrow forward. Lidar: nut into each pad, bolt down through each ear'),
]


def guide_lines(points, z, lift):
    return [S.line_actor((x, y, z), (x, y, z + lift)) for x, y in points]


def main():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    Gs = groups()
    size = (1200, 950)
    od = os.path.join(RES, 'top_plate_steps'); os.makedirs(od, exist_ok=True)
    files = []
    for k, (have, new, lift, gpts, gz, title, note) in enumerate(STEPS, 1):
        acts = []
        for g in have:
            for rgb, m in Gs[g]:
                acts.append(S.tm_actor(m, rgb))
        for g in new:
            dz = -lift if g == 'nylocs' else lift
            for rgb, m in Gs[g]:
                mm = m.copy(); mm.apply_translation((0, 0, dz)); acts.append(S.tm_actor(mm, rgb))
        acts += guide_lines(gpts, gz, lift)
        if 'nylocs' in new:
            acts += guide_lines(CLAMP_BOLTS, ZB - 2.0, -lift)
        acts.append(S.tm_actor(S.arrow(ZB + 0.05, 30, at_y=60, w=14) if 'plate_top' not in have else
                               S.arrow(ZT_TOP + 0.05, 30, at_y=60, w=14), (1, 0.85, 0.2)))
        img = S.render_fixed(acts, size, scale=105, focal=(0, 0, 10))
        fig = plt.figure(figsize=(size[0] / 100, size[1] / 100 + 1.1), dpi=100)
        ax = fig.add_axes([0, 0, 1, size[1] / (size[1] + 110)]); ax.imshow(img); ax.axis('off')
        fig.text(0.02, 0.975, title, fontsize=15, weight='bold', va='top')
        fig.text(0.02, 0.935, note, fontsize=11.5, color='0.3', va='top')
        p = os.path.join(od, 'step%02d.png' % k); fig.savefig(p, dpi=100); plt.close(fig); files.append(p)
    ims = [plt.imread(f) for f in files]
    h, w = ims[0].shape[:2]; cols = 2; rows = (len(ims) + 1) // 2
    fig = plt.figure(figsize=(cols * w / 100, rows * h / 100), dpi=60)
    for i, im in enumerate(ims):
        ax = fig.add_axes([(i % cols) / cols, 1 - (i // cols + 1) / rows, 1 / cols, 1 / rows]); ax.imshow(im); ax.axis('off')
    sheet = os.path.join(RES, 'top_plate_steps.png'); fig.savefig(sheet, dpi=60); plt.close(fig)
    print(sheet); print('\n'.join(files))


if __name__ == '__main__':
    main()
