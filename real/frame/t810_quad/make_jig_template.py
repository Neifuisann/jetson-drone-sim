"""Drill aids for the 12 new holes per plate.

drill_jig.stl/.step  printed 4 mm plate. Locate it with two M3 bolts through the lobe holes
                     (84.6, 25.25) and (95.15, 40.85), which are 3.2 mm in BOTH plates, then drill
                     3.2 mm through the three guide holes. A fourth hole sits on the existing
                     (28.6, 49.8) hole as a check (a bolt must drop through). The jig has no
                     bosses, so turning it over gives the mirror image: one jig does all 4
                     corners of both plates.
template_<plate>.pdf 1:1 paper template, A4 landscape, two pages per plate (front and rear
                     half). Check the 100 mm bar with a ruler after printing (print at 100 %).
"""
import os
import numpy as np
import shapely.geometry as sg
import design as D
import plates

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
REFS = [(84.6, 25.25), (95.15, 40.85)]
CHECK = (28.6, 49.8)
GUIDE_D = 3.1   # printed under size on purpose: ream every jig hole with the 3.2 mm bit
                # -> exact 3.2 holes, no play from the +-0.15 mm printer error
PIN_D = 3.1
RELIEFS = [(25.7, 40.45, 7.0), (25.7, 91.8, 7.0), (15.9, 34.55, 7.5), (15.9, 71.45, 7.5),
           (40.46, 23.81, 7.0), (80.8, 34.2, 7.0)]  # silver/gold nuts, top-plate marks


def jig():
    import cadquery as cq
    new = [(h['x'], h['y']) for h in D.new_holes_xy() if h['new'] and h['x'] > 0 and h['y'] > 0]
    pts = new + REFS + [CHECK]
    hull = sg.MultiPoint(pts).convex_hull.buffer(7.5, join_style=1).simplify(0.2)
    c = list(hull.exterior.coords)[:-1]
    J = cq.Workplane('XY').polyline(c).close().extrude(4.0)
    for x, y in new:
        J = J.cut(cq.Workplane('XY').center(x, y).circle(GUIDE_D / 2).extrude(5))
    for x, y in REFS + [CHECK]:
        J = J.cut(cq.Workplane('XY').center(x, y).circle(PIN_D / 2).extrude(5))
    # clearance through-holes over anything that may stand proud of the plate under the jig
    # (bottom plate nut flanges, top plate marks), so the jig lies flat on either face
    foot = sg.Polygon(c)
    for x, y, d in RELIEFS:
        if foot.buffer(d / 2).contains(sg.Point(x, y)) or foot.distance(sg.Point(x, y)) < d / 2:
            J = J.cut(cq.Workplane('XY').center(x, y).circle(d / 2).extrude(5))
            print('jig relief at (%.2f, %.2f) d %.1f' % (x, y, d))
    return J


def template_pdf(name):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    P = plates.load(name)
    W, H = 297.0, 210.0  # mm, A4 landscape
    path = os.path.join(OUT, f'template_{name}.pdf')
    with PdfPages(path) as pdf:
        for half, (y0, y1) in (('front half (+y)', (-12, 112)), ('rear half (-y)', (-112, 12))):
            fig = plt.figure(figsize=(W / 25.4, H / 25.4))
            # axes: 1 mm data = 1 mm paper. x range -140..140 (280 mm), y range 124 mm
            ax = fig.add_axes([8.5 / W, 30 / H, 280 / W, 124 / H])
            ax.set_xlim(-140, 140); ax.set_ylim(y0, y1); ax.set_aspect('equal'); ax.axis('off')
            ax.plot(*P['outline'].exterior.xy, color='k', lw=0.6)
            cuts = P['cutouts'].geoms if hasattr(P['cutouts'], 'geoms') else [P['cutouts']]
            for g in cuts:
                ax.fill(*g.exterior.xy, color='0.85', ec='0.4', lw=0.4)
            for h in P['holes']:
                ax.add_patch(plt.Circle((h['x'], h['y']), h['d'] / 2, fill=True, fc='0.85', ec='0.3', lw=0.4))
            for h in D.new_holes_xy():
                if not h['new']:
                    ax.add_patch(plt.Circle((h['x'], h['y']), 1.6, fill=False, ec='b', lw=0.6))
                    continue
                x, y = h['x'], h['y']
                ax.add_patch(plt.Circle((x, y), 1.6, fill=False, ec='r', lw=0.6))
                ax.plot([x - 5, x + 5], [y, y], color='r', lw=0.3); ax.plot([x, x], [y - 5, y + 5], color='r', lw=0.3)
                ax.text(x + 2.2, y + 2.2, f'({x:.1f}, {y:.1f})', fontsize=4.5, color='r', clip_on=True)
            for nm, sx, sy in D.arm_frames():
                a = D.sl_to_xy(45, 0) * [sx, sy]; b = D.sl_to_xy(135, 0) * [sx, sy]
                ax.plot([a[0], b[0]], [a[1], b[1]], color='0.5', lw=0.4, ls=(0, (4, 3)))
            ax.plot([-140, 140], [0, 0], color='0.6', lw=0.3, ls=':'); ax.plot([0, 0], [y0, y1], color='0.6', lw=0.3, ls=':')
            # 100 mm check bar, in data mm on the same axes (below the plate area)
            fig.text(8.5 / W, 24 / H, f'Tarot TL9604 {name.upper()} plate - {half} - 1:1. Red = drill 3.2 mm (12 per plate). '
                     'Blue = existing hole reused. Grey = existing. Origin = plate centre, +y = 212 mm axis.',
                     fontsize=7)
            bx = fig.add_axes([8.5 / W, 8 / H, 100 / W, 10 / H]); bx.set_xlim(0, 100); bx.set_ylim(0, 10); bx.axis('off')
            bx.plot([0, 100], [3, 3], 'k', lw=1.2); bx.plot([0, 0], [1, 5], 'k', lw=1); bx.plot([100, 100], [1, 5], 'k', lw=1)
            bx.text(50, 5.5, 'this bar must measure 100.0 mm', ha='center', fontsize=6)
            pdf.savefig(fig); plt.close(fig)
    return path


if __name__ == '__main__':
    import cadquery as cq
    J = jig()
    cq.exporters.export(J, os.path.join(OUT, 'drill_jig.step'))
    cq.exporters.export(J, os.path.join(OUT, 'drill_jig.stl'), tolerance=0.02, angularTolerance=0.1)
    bb = J.val().BoundingBox(); print('jig %.1f x %.1f x %.1f mm' % (bb.xlen, bb.ylen, bb.zlen))
    for n in ('top', 'bot'):
        print(template_pdf(n))
