"""Top-view map of the 12 plate standoffs: where each one goes, which hole it uses in each plate and
which bolt holds each end. -> results/standoff_map.png

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/standoff_map.py

Positions from layout.PLATE_SPACERS, holes from plates.HOLES, bolts from the hardware table in
docs/drone-layout.md. Also marks the look-alike holes that get NO standoff, so nobody fills them by mistake.
"""
import os, sys
import numpy as np
import trimesh
import shapely.geometry as sg

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import plates
import layout as L
import fc_mount as F

OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')

GROUPS = [  # (key, colour, points, bottom hole, from below, top hole, from above)
    ('A', '#d62728', [(-15.9, 34.55), (15.9, 34.55), (-15.9, -34.55), (15.9, -34.55)],
     'gold nut (threaded)', 'M3 x 8 through the gold nut', 'Ø3.2', 'lidar mast: M3 x 10'),
    ('B', '#1f77b4', [(-57.27, 0.0), (57.27, 0.0)],
     'Ø5.8 plain hole', 'middle wall flange: M3 x 10', 'Ø3.2', 'M3 x 8'),
    ('C', '#2ca02c', [(84.6, 25.25), (84.6, -25.25), (-84.6, 25.25), (-84.6, -25.25)],
     'Ø3.2 lobe hole', 'side wall flange: M3 x 10', 'Ø3.2 lobe', 'M3 x 8'),
    ('D', '#9467bd', [(-15.9, 98.5), (15.9, 98.5)],
     'gold nut (threaded)', 'front wall flange: M3 x 10', 'Ø3.2', 'M3 x 8'),
]
UNUSED = [(15.9, -98.5), (-15.9, -98.5), (15.9, 71.45), (-15.9, 71.45), (15.9, -71.45), (-15.9, -71.45)]


def draw_poly(ax, g, **kw):
    gs = g.geoms if hasattr(g, 'geoms') else [g]
    for p in gs:
        x, y = p.exterior.xy; ax.fill(x, y, **kw)
        for i in p.interiors:
            xi, yi = i.xy; ax.fill(xi, yi, color='white', zorder=kw.get('zorder', 1) + 0.01)


def footprint(name, zmax=None):
    m = trimesh.load(os.path.join(OUT, name + '.stl'))
    parts = m.split(only_watertight=False)
    polys = []
    for p in parts:
        if zmax is not None and p.centroid[2] > zmax:
            continue
        polys.append(sg.MultiPoint([tuple(v) for v in p.vertices[:, :2]]).convex_hull)
    import shapely.ops as so
    return so.unary_union([q for q in polys if q is not None])


def main():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import RegularPolygon, Circle, FancyArrow
    fig = plt.figure(figsize=(15, 11))
    ax = fig.add_axes([0.05, 0.05, 0.52, 0.88])
    bot = plates.solid('bot')
    draw_poly(ax, bot, color='0.80', zorder=1)
    top = plates.load('top')['outline']
    x, y = top.exterior.xy; ax.plot(x, y, color='0.35', lw=1.2, ls='--', zorder=2)
    draw_poly(ax, footprint('asm_arm_clamps', zmax=0), color='#f2a65a', alpha=0.55, zorder=3)
    import json
    fcm = trimesh.load(os.path.join(OUT, 'asm_fc_mount.stl'))
    draw_poly(ax, trimesh.path.polygons.projected(fcm, normal=[0, 0, 1]), color='#ff8c1a', alpha=0.8, zorder=4)
    for h in json.load(open(os.path.join(ROOT, 'out', 'holes.json')))['holes']:
        ax.add_patch(Circle((h['x'], h['y']), 1.8, fc='k', ec='k', zorder=6))
    ax.text(0, 0, 'FC base\n+ stack', ha='center', va='center', fontsize=10, zorder=9)
    # FC base hold-down bolts (silver nuts) so they are not confused with standoffs
    for sx in (1, -1):
        for sy in (1, -1):
            ax.add_patch(Circle((sx * F.SILVER[0], sy * F.SILVER[1]), 2.2, fc='0.6', ec='k', lw=0.6, zorder=6))
    # unused look-alike holes
    for p in UNUSED:
        ax.add_patch(Circle(p, 3.0, fc='white', ec='k', lw=1.0, zorder=6))
        ax.plot([p[0] - 3, p[0] + 3], [p[1] - 3, p[1] + 3], 'k', lw=1, zorder=7)
        ax.plot([p[0] - 3, p[0] + 3], [p[1] + 3, p[1] - 3], 'k', lw=1, zorder=7)
    for key, col, pts, *_ in GROUPS:
        for i, (px, py) in enumerate(pts, 1):
            ax.add_patch(RegularPolygon((px, py), 6, radius=5.5, fc=col, ec='k', lw=1.0, zorder=8))
            lab = '%s%d' % (key, i)
            dx = 9 if px >= 0 else -9
            dy = 9 if py >= 0 else -9
            ax.text(px + dx, py + dy, '%s\n(%+.1f, %+.1f)' % (lab, px, py), ha='center', va='center',
                    fontsize=8.5, weight='bold', color=col, zorder=10,
                    bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.5))
    ax.add_patch(FancyArrow(0, 108, 0, 14, width=5, head_width=14, head_length=8, color='#e0b000', zorder=9))
    ax.text(12, 120, 'FRONT (+y)', fontsize=12, weight='bold', color='#a07800')
    ax.set_xlim(-118, 118); ax.set_ylim(-118, 132); ax.set_aspect('equal')
    ax.set_xlabel('x, mm (right +)'); ax.set_ylabel('y, mm (front +)')
    ax.grid(True, color='0.9', lw=0.5); ax.set_axisbelow(True)
    ax.set_title('12 standoffs between the plates, seen from above (origin = plate centre)', fontsize=13, weight='bold')

    # right panel: the table + notes
    tx = fig.add_axes([0.58, 0.03, 0.41, 0.9]); tx.axis('off')
    yy = 0.98
    tx.text(0, yy, 'What holds each standoff', fontsize=13, weight='bold', va='top'); yy -= 0.05
    for key, col, pts, bh, fb, th, fa in GROUPS:
        tx.add_patch(RegularPolygon((0.02, yy - 0.012), 6, radius=0.014, fc=col, ec='k', transform=tx.transAxes))
        tx.text(0.05, yy, '%s  x%d' % (key, len(pts)), fontsize=12, weight='bold', color=col, va='top')
        tx.text(0.05, yy - 0.035, 'bottom plate: %s\n  from below: %s\ntop plate: %s\n  from above: %s' % (bh, fb, th, fa),
                fontsize=10, va='top', family='monospace')
        yy -= 0.15
    notes = [
        'All 12: brass M3 x 25 F-F hex (5.5 A/F)',
        '+ 2 x 0.5 mm washers at ONE end -> 26.0 mm gap.',
        'Snug = turns by hand with drag. Rattles: +1 washer.',
        'Clamp halves gap opens: -1 washer.',
        '',
        'Walls not on yet? Bottom ends for now:',
        '  A, D: M3 x 8 straight into the gold nut',
        '  C:    M3 x 8 + washer through the lobe hole',
        '  B:    M3 x 8 + OD 9 washer (Ø5.8 hole)',
        '',
        'A goes in AFTER the FC base (its feet wrap A).',
        'Grey dots (+-25.7, +-40.45) = FC base bolts,',
        '  not standoffs. Crossed circles = gold nuts',
        '  that get NO standoff (rear y -98.5, y +-71.45).',
        'Dashed line = top plate outline;',
        'light orange = lower arm clamp halves,',
        '  small black dots = their 16 M3 x 40 bolts.',
    ]
    tx.text(0, yy, '\n'.join(notes), fontsize=10.5, va='top')
    out = os.path.join(RES, 'standoff_map.png'); fig.savefig(out, dpi=110); print(out)


if __name__ == '__main__':
    main()
