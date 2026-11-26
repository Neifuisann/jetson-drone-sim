"""Measured Tarot TL9604 (T810/T960) main plates as clean 2D geometry.

Plate frame: origin at the plate centre, y along the 212 mm length (the axis with the flat
ends and the slotted cutouts), x across (207 mm). Both plates are mirror-symmetric about x and y.
Measured from three photos on a printed 5 mm grid (grid fit 0.09-0.10 mm rms), 2 mm plate
parallax corrected, 4 mirror copies averaged. Expected error: outline and cutouts +-0.3 mm,
hole centres +-0.3 mm.
"""
import json, os
import numpy as np
import shapely.geometry as sg, shapely.ops as so, shapely.affinity as sa

HERE = os.path.dirname(os.path.abspath(__file__))
THICK = 2.0


def mirror4(x, y):
    pts = {(x, y), (-x, y), (x, -y), (-x, -y)}
    return sorted(pts)


# Round holes, first quadrant (x, y, diameter, kind). Mirrored to all 4 quadrants.
# Centres averaged over both plates where both have the hole.
HOLES = {
    'top': [
        (15.9, 98.5, 3.2, 'M3'), (15.9, 71.45, 3.2, 'M3'), (15.9, 34.55, 3.2, 'M3'),
        (28.6, 49.8, 3.2, 'M3'), (57.27, 0.0, 3.2, 'M3'),
        (79.6, 84.33, 3.2, 'M3 tab'), (79.6, 70.38, 3.2, 'M3 tab'),
        (40.46, 23.81, 3.2, 'M3 (ring seen, maybe a nut)'),
        (95.15, 40.85, 3.2, 'M3 lobe'), (100.0, 34.05, 3.2, 'M3 lobe'), (84.6, 25.25, 3.2, 'M3 lobe'),
        (91.9, 29.45, 9.1, 'round 9'),
    ],
    'bot': [
        (15.9, 98.5, 4.2, 'gold nut'), (15.9, 71.45, 4.2, 'gold nut'), (15.9, 34.55, 4.2, 'gold nut'),
        (25.7, 91.8, 4.2, 'silver nut'), (25.7, 40.45, 4.2, 'silver nut'),
        (28.6, 49.8, 5.7, 'hole 5.7'), (57.27, 0.0, 5.8, 'hole 5.8'),
        (95.15, 40.85, 3.2, 'M3 lobe'), (100.0, 34.05, 3.2, 'M3 lobe'), (84.6, 25.25, 3.2, 'M3 lobe'),
        (91.9, 29.45, 9.1, 'round 9'),
    ],
}
# nut flange OD (for clearance checks: a holder must not sit on a flange)
NUT_FLANGE = {'gold nut': 6.0, 'silver nut': 5.0}


def load(name):
    m = json.load(open(os.path.join(HERE, f'{name}_model.json')))
    outline = sg.Polygon(m['outline']).buffer(0)
    # force exact mirror symmetry: intersect the outline with its mirrors' union/average
    q = outline
    for sx, sy in ((-1, 1), (1, -1), (-1, -1)):
        q = q.intersection(sa.scale(outline, sx, sy, origin=(0, 0)))
    outline = q.buffer(0)
    cuts = []
    for c in m['cutouts']:
        p = sg.Polygon(c['pts']).buffer(0)
        for sx in (1, -1):
            for sy in (1, -1):
                cuts.append(sa.scale(p, sx, sy, origin=(0, 0)))
    cut_union = so.unary_union(cuts)
    # the central round/octagon opening of the top plate was logged as a round hole; use mask shape
    holes = []
    for x, y, d, kind in HOLES[name]:
        for px, py in mirror4(x, y):
            holes.append(dict(x=px, y=py, d=d, kind=kind))
    return dict(outline=outline, cutouts=cut_union, holes=holes, model=m)


def center_opening(name):
    """The central opening as a polygon (top plate: octagon ~26 mm; bottom: ~56 x 52 mm octagon)."""
    m = json.load(open(os.path.join(HERE, f'{name}_model.json')))
    return None


def solid(name, extra_holes=()):
    P = load(name)
    s = P['outline'].difference(P['cutouts'])
    for h in list(P['holes']) + list(extra_holes):
        s = s.difference(sg.Point(h['x'], h['y']).buffer(h['d'] / 2, 64))
    return s


if __name__ == '__main__':
    for n in ('top', 'bot'):
        P = load(n); b = P['outline'].bounds
        s = solid(n)
        print(n, 'outline %.2f x %.2f mm' % (b[2] - b[0], b[3] - b[1]), 'carbon area %.0f mm2' % s.area,
              'mass %.0f g (1.55 g/cm3)' % (s.area * THICK / 1000 * 1.55), 'holes', len(P['holes']),
              'cutouts', len(P['cutouts'].geoms) if hasattr(P['cutouts'], 'geoms') else 1)
