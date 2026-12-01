"""Fit check before printing: run after build_cad.py and make_jig_template.py.

Checks the printed parts (valid STL, printable without supports, holes where they should be),
the assembly (no part runs into another, every bolt has a clear path, washers and nuts sit on
carbon, clamps clear of the nut flanges) and the drill jig (holes on the plate's holes).
Prints PASS/FAIL per check.
Usage: python3 verify.py [parts dir]   (clamp STLs + assembly.stl from there; default out/, e.g.
       out/topo_7 from build_topo.py)
"""
import os, sys
import numpy as np
import trimesh
import shapely.geometry as sg
import design as D
import plates
from fea_plate import footprints

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
PARTS = sys.argv[1] if len(sys.argv) > 1 else OUT
S0 = D.CLAMP_INNER[0][0]
fails = []


def check(ok, msg):
    print(('PASS  ' if ok else 'FAIL  ') + msg)
    if not ok:
        fails.append(msg)


def ray_clear(m, x, y, z_top=60.0):
    return len(m.ray.intersects_location(np.array([[x, y, z_top]]), np.array([[0, 0, -1.0]]))[0]) == 0


def ring_hits(m, x, y, r, n=12):
    o = np.array([[x + r * np.cos(a), y + r * np.sin(a), 60.0] for a in np.linspace(0, 2 * np.pi, n, endpoint=False)])
    return int(m.ray.intersects_any(o, np.tile([0, 0, -1.0], (n, 1))).sum())


# ---------- printed parts ----------
def bridges(m, sel):
    """Connected patches of near-horizontal downward faces: (area, span) per patch, span = the
    shorter side of the patch's bounding box in plan (what the slicer has to bridge)."""
    idx = np.where(sel)[0]
    if not len(idx):
        return []
    import networkx as nx
    adj = m.face_adjacency
    keep = np.isin(adj, idx).all(1)
    g = nx.Graph(); g.add_nodes_from(idx); g.add_edges_from(adj[keep])
    out = []
    for comp in nx.connected_components(g):
        c = np.fromiter(comp, int)
        p = m.triangles[c].reshape(-1, 3)
        ext = p.max(0) - p.min(0)
        out.append((m.area_faces[c].sum(), min(ext[0], ext[1])))
    return out


for nm in ('arm_clamp_A', 'arm_clamp_B', 'drill_jig'):
    m = trimesh.load(os.path.join(OUT if nm == 'drill_jig' else PARTS, nm + '.stl'))
    n = m.face_normals; z = m.triangles_center[:, 2]
    bed = m.area_faces[(n[:, 2] < -0.99) & (z < 0.05)].sum()
    check(m.is_watertight and m.is_winding_consistent, f'{nm}: closed solid, {m.volume / 1000:.1f} cm3, {np.round(m.extents, 1)} mm')
    # overhang: faces more than 50 deg from vertical (45 deg design limit + smoothing facets), not
    # counting flat ceilings, which the slicer bridges; those are checked for span instead
    # every patch of faces more than 50 deg from vertical (45 deg design limit + smoothing facets),
    # flat ceilings included, must be narrow enough for the slicer to bridge: a roof over a
    # tunnel a few mm wide prints whatever its angle; a wide one needs supports
    steep = (n[:, 2] < -0.766) & (z > 0.3)
    br = bridges(m, steep)
    span = max([s for a_, s in br], default=0.0); area = sum(a_ for a_, s in br)
    check(span <= 8.0, f'{nm}: {area:.0f} mm2 steeper than 50 deg in {len(br)} patch(es), widest {span:.1f} mm '
          f'(bridged; PETG bridges <= 8 mm clean), bed contact {bed:.0f} mm2: no supports needed')

for nm, sgn in (('arm_clamp_A', 1), ('arm_clamp_B', -1)):
    m = trimesh.load(os.path.join(PARTS, nm + '.stl'))
    ok = all(ray_clear(m, b['s'] - S0, sgn * b['l']) and ring_hits(m, b['s'] - S0, sgn * b['l'], 2.6) == 12 for b in D.BOLTS)
    check(ok, f'{nm}: 4 bolt holes open at the design positions, >=0.9 mm plastic all round')
    # tube groove: cross-section at the clamp middle
    sec = m.section(plane_origin=[(D.TUBE_STOP + D.BLOCK_END) / 2 - S0, 0, 0], plane_normal=[1, 0, 0])
    pts = sec.vertices[:, 1:]
    zc = D.HALF_H + D.CLAMP_GAP
    # groove surface only (r < 8.5): an organic part has its outer wall within 2 mm of the groove
    rr = np.hypot(pts[:, 0], pts[:, 1] - zc); arc = rr[(np.abs(pts[:, 0]) < 7.5) & (pts[:, 1] < D.HALF_H - 0.05) & (rr < 8.5)]
    check(abs(arc.max() - 8.0) < 0.05 and arc.min() > 7.9, f'{nm}: groove radius {arc.min():.3f}-{arc.max():.3f} mm (tube 16.0), axis {D.CLAMP_GAP} mm above parting face '
          f'-> halves {2 * D.CLAMP_GAP:.1f} mm apart on the tube, bolts squeeze it')
    wall = D.HALF_H + D.CLAMP_GAP - 8.0
    check(wall >= 4.0, f'{nm}: plastic under the tube {wall:.1f} mm')
    # printer error +-0.15 mm on the groove radius: squeeze left between the halves
    for e in (-0.15, 0.15):
        sq = 2 * D.CLAMP_GAP - 2 * e
        check(sq >= 0.3, f'{nm}: groove printed {e:+.2f} mm in radius -> halves {sq:.2f} mm apart on the tube (still squeezes)')

# ---------- assembly ----------
sc = trimesh.load(os.path.join(PARTS, 'assembly.stl'))
asm = sc if isinstance(sc, trimesh.Trimesh) else sc.dump(concatenate=True)
bodies = asm.split(only_watertight=False)
check(len(bodies) == 14, f'assembly: {len(bodies)} bodies (2 plates + 8 clamp halves + 4 tubes)')


def kind(b):
    e = b.extents
    if e[2] < 2.5 and e[0] > 150: return 'plate'
    if e.max() > 150: return 'tube'
    return 'clamp'


worst = {}
for i in range(len(bodies)):
    for j in range(i + 1, len(bodies)):
        a, b = bodies[i], bodies[j]
        lo = np.maximum(a.bounds[0], b.bounds[0]); hi = np.minimum(a.bounds[1], b.bounds[1])
        if np.any(hi - lo <= 0.01):
            continue
        try:
            v = trimesh.boolean.intersection([a, b], engine='manifold').volume
        except Exception:
            v = float('nan')
        key = '-'.join(sorted((kind(a), kind(b))))
        worst[key] = max(worst.get(key, 0), v)
for k, v in sorted(worst.items()):
    # tube vs groove: both are faceted circles of the same radius -> facet slivers only
    lim = 15.0 if k == 'clamp-tube' else 1.0
    check(v < lim, f'interference {k}: max {v:.2f} mm3 (limit {lim}: touching faces / facet slivers only)')

holes = [h for h in D.new_holes_xy()]
clear = [ray_clear(asm, h['x'], h['y']) for h in holes]
check(all(clear), f'bolt paths: {sum(clear)}/16 straight and clear through both plates and both clamp halves')

grip = 2 * plates.THICK + D.PLATE_GAP
grip_max = grip + 2 * 0.15 * 2   # groove printed 0.15 mm small on both halves
left = 40 - grip_max - 2 * 0.8 - 4.0
check(left >= 1.0, f'bolt grip {grip:.1f} mm ({grip_max:.1f} with an undersize groove): M3 x 40 + 2 washers 0.8 mm + nyloc 4 mm leaves {left:.1f} mm past the nut')

for name in ('top', 'bot'):
    P = plates.load(name)
    solid = P['outline'].difference(P['cutouts'])
    others = [h for h in P['holes']]
    bad = []
    for h in holes:
        d_hole = D.DRILL_PLATE if h['new'] else next(o['d'] for o in others if abs(o['x'] - h['x']) < 0.5 and abs(o['y'] - h['y']) < 0.5)
        seat = 4.5 if d_hole > 5 else 3.5     # washer OD 9 on the 5.7 mm hole, OD 7 elsewhere (nyloc corners 3.2)
        ann = sg.Point(h['x'], h['y']).buffer(seat).difference(sg.Point(h['x'], h['y']).buffer(d_hole / 2))
        for o in others:
            if abs(o['x'] - h['x']) > 0.5 or abs(o['y'] - h['y']) > 0.5:
                ann_ok = True
        missing = ann.difference(solid)
        for o in others:
            if not (abs(o['x'] - h['x']) < 0.5 and abs(o['y'] - h['y']) < 0.5):
                missing = missing.union(ann.intersection(sg.Point(o['x'], o['y']).buffer(o['d'] / 2)))
        if missing.area > 0.05:
            bad.append((h['x'], h['y'], round(missing.area, 2)))
    check(not bad, f'{name} plate: every washer/nut seat (OD 7, OD 9 on the 5.7 mm hole) fully on carbon {bad if bad else ""}')
    fp = [f.intersection(solid).area / f.area for f in footprints()]
    check(min(fp) > 0.6, f'{name} plate: clamp block footprint on carbon {100 * min(fp):.0f} %')

nuts = [h for h in plates.load('bot')['holes'] if 'nut' in h['kind']]
dmin = min(f.distance(sg.Point(n['x'], n['y'])) - plates.NUT_FLANGE[n['kind']] / 2 for f in footprints() for n in nuts)
check(dmin > 0.3, f'clamps clear of the bottom plate nut flanges by >= {dmin:.2f} mm (flange OD 5-6 mm, either face)')

fps = footprints()
dd = min(fps[i].distance(fps[j]) for i in range(4) for j in range(i + 1, 4))
check(dd > 5, f'neighbouring clamps {dd:.0f} mm apart')
r_m = D.TUBE_STOP + 250 - 20; R_p = 5 * 25.4
check(r_m - R_p > 121, f'10" prop disc starts at r {r_m - R_p:.0f} mm, outside plates (121 mm) and clamps (117 mm)')

# ---------- drill jig ----------
import make_jig_template as J
jig = trimesh.load(os.path.join(OUT, 'drill_jig.stl'))
new_q1 = [(h['x'], h['y']) for h in holes if h['new'] and h['x'] > 0 and h['y'] > 0]
ok = all(ray_clear(jig, x, y, 10) for x, y in new_q1 + J.REFS + [J.CHECK])
check(ok, 'jig: 3 guide holes + 2 locating holes + 1 check hole open at the design positions')
for name in ('top', 'bot'):
    ph = plates.load(name)['holes']
    for (x, y) in J.REFS:
        h = min(ph, key=lambda o: np.hypot(o['x'] - x, o['y'] - y))
        check(np.hypot(h['x'] - x, h['y'] - y) < 0.05 and h['d'] <= 3.3,
              f'jig locating hole ({x}, {y}) lands on a {h["d"]} mm hole in the {name} plate (M3 bolt as pin)')
    # mirrored corners: flipping the jig maps (x,y)->(-x,y) etc.; the plate holes are mirrored too
    ok = all(min(np.hypot(o['x'] - sx * x, o['y'] - sy * y) for o in ph) < 0.05
             for sx, sy in ((-1, 1), (1, -1), (-1, -1)) for x, y in J.REFS)
    check(ok, f'jig flipped/rotated: locating holes exist at all 4 corners of the {name} plate')

print('\n%d FAIL' % len(fails) if fails else '\nALL PASS')
