"""Leg T-joint: two mirror halves that clamp the 16 mm arm tube AND the 16 mm leg tube.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/leg_joint.py
  -> out/layout/print/leg_joint_A.stl/.step (screw head side), leg_joint_B.stl/.step (nut trap side)
     (print orientation, split face on the bed)
     out/layout/leg_joint_T_asm.stl (all 4 pairs in the drone frame), out/layout/leg_joint_pair_local.step,
     results/leg_joint_checks.json
  (build_layout.py still draws the older leg_joint_splay12 in asm_leg_joints.stl / the viewer.)

Why it looks like this (2026-11-27, replaces leg_joint_splay12 + the user's chuT cap, 26.8 g):
  * Split plane = the vertical plane through the arm axis. The leg axis (12 deg splay outward along
    the arm, s 140 where it crosses the arm axis) lies in that plane too, so ONE set of 4 M3 bolts
    squeezes both tubes. The old joint split horizontally: the arm was clamped, the leg sat loose in a
    17.5 mm socket and could turn and slide.
  * Fit = the arm clamps' fit, which the user checked on the real tube (2026-11-27: snug, < 1 mm gap
    when bolted, the arm does not turn): bore 16.0 mm with its axis GAP 0.35 mm outside each half's
    split face, so the halves stay 0.7 mm apart on the tube and the bolts squeeze it. With the
    printer's +-0.15 mm the gap is 0.4-1.0 mm; it never closes, so the tube is always gripped.
  * Teardrop bores: each half prints split face down, so both bores are arches over the bed. The top
    of a 16 mm arch sags in PETG and would print undersize right where the clamp squeezes. Above 45 deg
    the bore becomes 45 deg flats and a 5.4 mm bridge 0.6 mm clear of the tube: the tube is held on the
    two 45 deg flanks, like a V-block (more grip per bolt, and the sag cannot touch the tube).
  * Layers lie in the split plane = the plane the landing load bends the leg in, so the landing
    stress runs along the filaments, not across layers (the old joint took it across the layers).
  * The leg top butts on the arm tube (the leg bore opens into the arm bore): landing push goes
    straight into the arm, not through clamp friction.
  * 4 bolts: 2 over the arm, 2 beside the lower socket. M3 x 20 + OD 7 washers both sides + nyloc.
    Bosses are 6 mm thick per half: grip 12.7 mm.
  * Leg retaining screw (2026-11-28, user's request: the leg must not slide out of the socket even
    if the clamp loosens in flight). One M3 x 25 goes across the leg, perpendicular to the split face,
    through both halves and a 3.2 mm hole the user drills through the carbon tube. Half A has a flat
    head seat, half B a hex M3 nut trap (pocket open on top when printing, so no overhang). The pin
    sits on the leg axis PIN_T 20 mm down from the arm axis = 10 mm below the leg tube's top end
    (8 mm of carbon between hole and tube end, so the end cannot tear out), clear of the bolt washers.
  * Wall W (bore to outside) and the boss sizes were set by leg_joint_fea.py (lightest that keeps the
    steady bolt stress under PETG's ~10 MPa creep limit and the landing stress under ~1/2 of yield).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

PETG = 1.27e-3                 # g/mm3
TUBE_R = 8.0                   # bore radius = tube OD 16.0 / 2 (same as the arm clamps)
GAP = 0.35                     # bore axis this far outside each half's split face (design.CLAMP_GAP)
BRIDGE = 0.0                   # flat roof of the bore: tangent to the tube (see the docstring)
SPLAY = 12.0                   # deg, leg tilted outward along the arm (layout.LEG_SPLAY)
LEG_S = 140.0                  # leg axis crosses the arm axis here (mm from the plate centre)
HOLE = 3.4                     # M3 clearance (design.DRILL_CLAMP)
WASHER_R = 3.5                 # OD 7 washer
PRINT_ERR = 0.15

# leg retaining screw (M3 x 25 across the leg, head on A, nut in B)
PIN_T = 20.0                   # along the leg axis from the arm axis (tube top end at leg_top_t() 9.9)
PIN_R = 4.5                    # boss radius around the screw (M3 socket head 5.5 sits fully on it)
PIN_Y_HEAD = 10.0              # half A: head seat this far from the split face (2.35 mm over the tube)
PIN_Y_NUT = 12.0               # half B: boss face; nut pocket below it
NUT_AF = 5.8                   # pocket across flats: M3 nut 5.5 + 0.3 (printed pockets come out small)
NUT_DEPTH = 2.6                # M3 nut 2.4 thick + 0.2: floor under the nut 1.75 mm over the tube

P = dict(
    W=1.6,                     # shell wall outside the bore
    H_BOSS=6.0,                # boss thickness per half (y)
    R_BOSS=4.0,                # boss radius (washer OD 7 sits fully on it)
    ARM_X=(-13.0, 15.0),       # arm sleeve along the arm, local x (0 = leg crossing, + = towards the motor)
    SOCKET=22.0,               # leg grip length below the tube's top end
    H_FL=6.0,                  # split-face flange thickness per half (y); 0 = no flange
    R_FL=14.0,                 # flange reaches this far from the arm / leg axis in the split plane
    FIL=5.0,                   # radius of the flange's inside corners (arm band to leg band)
    TOP_Z=12.0,                # top bolts' height over the arm axis
    TOP_X=(-9.0, 11.0),
    BOT_U=12.0,                # bottom bolts: offset from the leg axis (either side, in the split plane)
    BOT_DT=4.5,                # ... and this far up from the socket's lower end
)


def leg_dirs():
    a = np.radians(SPLAY)
    d = np.array([np.sin(a), 0.0, -np.cos(a)])     # down the leg
    e = np.array([np.cos(a), 0.0, np.sin(a)])      # in-plane, perpendicular to the leg (outward/up)
    return d, e


def leg_top_t():
    """Distance along the leg axis from the arm axis to the centre of the leg tube's square-cut top
    end when its highest rim point touches the arm tube's underside."""
    a = np.radians(SPLAY)
    return (TUBE_R + TUBE_R * np.sin(a)) / np.cos(a)


def bolts(p=P):
    d, e = leg_dirs()
    tb = leg_top_t() + p['SOCKET'] - p['BOT_DT']
    top = [(x, p['TOP_Z']) for x in p['TOP_X']]
    bot = []
    for su in (1, -1):
        q = tb * d + su * p['BOT_U'] * e
        bot.append((float(q[0]), float(q[2])))
    return top, bot


def pin_xz():
    d, _ = leg_dirs()
    q = PIN_T * d
    return float(q[0]), float(q[2])


def build_half(p=P, pin=None):
    """Half A in the local frame: x along the arm (+ = motor), z up, y away from the split face (y >= 0).
    pin: None (clamp only, as used by leg_joint_fea.py), 'head' (half A: screw head seat) or
    'nut' (half B before mirroring: M3 nut trap)."""
    import cadquery as cq
    import shapely.geometry as sg
    V = cq.Vector
    d, e = leg_dirs()
    Ro = TUBE_R + p['W']
    t_end = leg_top_t() + p['SOCKET']
    x0, x1 = p['ARM_X']
    ax0 = V(0, -GAP, 0)

    def cyl(r, p0, dirv, h):
        return cq.Workplane(obj=cq.Solid.makeCylinder(r, h, V(*p0), V(*dirv)))

    arm_shell = cyl(Ro, (x0, -GAP, 0), (1, 0, 0), x1 - x0)
    leg_shell = cyl(Ro, (0, -GAP, 0), d, t_end)
    body = arm_shell.union(leg_shell)

    # bolt pads in the x-z plane, extruded in +y (plane: x -> x, local y -> -z, normal +y)
    pl = cq.Plane(origin=(0, 0, 0), xDir=(1, 0, 0), normal=(0, 1, 0))
    top, bot = bolts(p)
    pads = []
    for (x, z) in top:
        pads.append(sg.Point(x, z).buffer(p['R_BOSS'], 32).union(
            sg.box(x - p['R_BOSS'], 5.0, x + p['R_BOSS'], z)).convex_hull)
    tb = leg_top_t() + p['SOCKET'] - p['BOT_DT']
    for (x, z), su in zip(bot, (1, -1)):
        c = []
        for tt in (tb - 4.0, tb + 3.5):
            for uu in (0.0, su * 6.0):
                q = tt * d + uu * e
                c.append((q[0], q[2]))
        pads.append(sg.Point(x, z).buffer(p['R_BOSS'], 32).union(sg.MultiPoint(c).convex_hull).convex_hull)
    if p['H_FL'] > 0:
        legseg = sg.LineString([(0.0, 0.0), (t_end * d[0], t_end * d[2])])
        armseg = sg.LineString([(x0 + p['R_FL'] * 0.0, 0.0), (x1, 0.0)])
        fl = legseg.buffer(p['R_FL'], cap_style=2).union(armseg.buffer(p['R_FL'], cap_style=2))
        fl = fl.intersection(sg.box(x0, -200, x1 + 30, 200))      # no flange past the sleeve ends
        fl = fl.union(sg.Point(0, 0).buffer(1)).buffer(p['FIL']).buffer(-p['FIL'])   # round the inside corners
        fls = [fl] if fl.geom_type == 'Polygon' else list(fl.geoms)
        for g in fls:
            pts = [(float(a), float(-b)) for a, b in np.asarray(g.exterior.coords)[:-1]]
            body = body.union(cq.Workplane(pl).polyline(pts).close().extrude(p['H_FL']))
    for poly in pads:
        pts = [(float(a), float(-b)) for a, b in np.asarray(poly.exterior.coords)[:-1]]
        body = body.union(cq.Workplane(pl).polyline(pts).close().extrude(p['H_BOSS']))

    if pin:
        px, pz = pin_xz()
        hb = PIN_Y_HEAD if pin == 'head' else PIN_Y_NUT
        body = body.union(cyl(PIN_R, (px, 0, pz), (0, 1, 0), hb))

    # keep y >= 0 (the split face)
    body = body.intersect(cq.Workplane('XY').box(200, 50, 200, centered=(True, False, True)))

    # bores: circle + 45 deg teardrop roof (towards +y = up when printing)
    s45 = TUBE_R * np.sqrt(0.5)
    top_v = TUBE_R + BRIDGE
    roof = [(s45, s45), (s45 - (top_v - s45), top_v), (-(s45 - (top_v - s45)), top_v), (-s45, s45), (0.0, 0.0)]

    def bore(p0, dirv, xdir, h):
        b = cyl(TUBE_R, p0, dirv, h)
        plane = cq.Plane(origin=V(*p0), xDir=V(*xdir), normal=V(*dirv))
        return b.union(cq.Workplane(plane).polyline(roof).close().extrude(h))

    body = body.cut(bore((x0 - 5, -GAP, 0), (1, 0, 0), (0, 0, -1), x1 - x0 + 10))
    body = body.cut(bore((0, -GAP, 0), tuple(d), tuple(-e), t_end + 5))
    # bolt holes
    for (x, z) in top + bot:
        body = body.cut(cyl(HOLE / 2, (x, -1, z), (0, 1, 0), 40))
    if pin:
        px, pz = pin_xz()
        body = body.cut(cyl(HOLE / 2, (px, -1, pz), (0, 1, 0), 40))
        if pin == 'nut':
            # hex pocket, one pair of flats parallel to the leg axis
            pl = cq.Plane(origin=V(px, PIN_Y_NUT - NUT_DEPTH, pz), xDir=V(*(-leg_dirs()[1])), normal=V(0, 1, 0))
            body = body.cut(cq.Workplane(pl).polygon(6, NUT_AF / np.cos(np.radians(30))).extrude(NUT_DEPTH + 1))
    return body


def to_print(half, which):
    """Split face on the bed (z = 0), part grows +z. half: build_half(pin='head') for A,
    build_half(pin='nut') for B (or the same pin-less half for both)."""
    if which == 'A':
        return half.rotate((0, 0, 0), (1, 0, 0), 90)
    return half.mirror('XZ').rotate((0, 0, 0), (1, 0, 0), -90)


def assembled(half, half_b=None):
    """Both halves in the local frame (arm along x, z up)."""
    return half.union((half if half_b is None else half_b).mirror('XZ'))


def place(tm, sx, sy):
    """Local joint frame -> drone frame on arm (sx, sy)."""
    import trimesh
    t = tm.copy()
    t.apply_translation([LEG_S, 0, 0])
    t.apply_transform(trimesh.transformations.rotation_matrix(np.radians(45), [0, 0, 1]))
    if sx < 0:
        t.apply_transform(np.diag([-1, 1, 1, 1.0]))
    if sy < 0:
        t.apply_transform(np.diag([1, -1, 1, 1.0]))
    if (sx < 0) != (sy < 0):
        t.invert()
    return t


def to_trimesh(wp, tol=0.02):
    import trimesh, tempfile
    f = tempfile.NamedTemporaryFile(suffix='.stl', delete=False).name
    import cadquery as cq
    cq.exporters.export(wp, f, tolerance=tol, angularTolerance=0.1)
    m = trimesh.load(f); os.unlink(f)
    return m


def checks(half, p=P, half_b=None):
    """Fit checks at both ends of the printer error, overhang, clearances to the other drone parts."""
    import trimesh
    R = {}
    hb = half if half_b is None else half_b
    va, vb = half.val().Volume(), hb.val().Volume()
    R['volume_cm3_half'] = round(va / 1000, 3)
    R['mass_g_A_B_pair'] = [round(va * PETG, 2), round(vb * PETG, 2), round((va + vb) * PETG, 1)]
    if half_b is not None:
        d, e = leg_dirs()
        R['pin'] = dict(
            t_mm_from_arm_axis=PIN_T, mm_below_tube_top_end=round(PIN_T - leg_top_t(), 2),
            carbon_hole_edge_to_tube_end_mm=round(PIN_T - leg_top_t() - HOLE / 2, 2),
            head_seat_to_nut_face_mm=round(PIN_Y_HEAD + 2 * GAP + PIN_Y_NUT, 2),
            screw='M3 x 25 socket head + M3 nut (2.4): tip %.1f mm past the nut, %.1f mm past B face' % (
                25 - (PIN_Y_HEAD + 2 * GAP + PIN_Y_NUT - 0.2), 25 - (PIN_Y_HEAD + 2 * GAP + PIN_Y_NUT)),
            head_wall_over_tube_mm=round(PIN_Y_HEAD - (TUBE_R - GAP), 2),
            nut_floor_over_tube_mm=round(PIN_Y_NUT - NUT_DEPTH - (TUBE_R - GAP), 2),
            nut_pocket_af_depth_mm=[NUT_AF, NUT_DEPTH])
    # gap between the halves on the tube: nominal 2*GAP; bore printed r +- err moves each half by -+err
    R['gap_mm_nominal_min_max'] = [round(2 * GAP, 2), round(2 * (GAP - PRINT_ERR), 2), round(2 * (GAP + PRINT_ERR), 2)]
    R['roof_clearance_mm_min'] = round(BRIDGE - PRINT_ERR, 2)
    R['grip_mm'] = round(2 * p['H_BOSS'] + 2 * GAP, 2)
    R['bolt'] = 'M3 x 20, 2 x OD7 washer (0.5) + nyloc (4): needs >= %.1f mm' % (2 * p['H_BOSS'] + 2 * GAP + 1 + 4)
    top, bot = bolts(p)
    R['bolts_xz_local'] = [[round(a, 2), round(b, 2)] for a, b in top + bot]
    # washer seat: the OD 7 washer + nyloc (6.35 across corners) on the boss face must clear the shells
    Ro = TUBE_R + p['W']
    yf = p['H_BOSS'] + GAP                       # boss face, measured from the bore axis plane
    r_shell = np.sqrt(max(Ro ** 2 - yf ** 2, 0))  # shell half-width at the boss face height
    d, e = leg_dirs()
    seat = []
    for (x, z) in top:
        seat.append(z - WASHER_R - r_shell)       # distance from the washer edge down to the arm shell
    for (x, z) in bot:
        q = np.array([x, 0, z])
        u = abs(np.dot(q, e))
        seat.append(u - WASHER_R - r_shell)
    R['washer_to_shell_mm'] = [round(s, 2) for s in seat]
    # hole wall to the bore (thinnest)
    R['hole_wall_to_bore_mm'] = [round(p['TOP_Z'] - HOLE / 2 - TUBE_R, 2)] + [round(p['BOT_U'] - HOLE / 2 - TUBE_R, 2)] * 2
    R['leg_top_t_mm'] = round(leg_top_t(), 2)
    R['socket_grip_mm'] = p['SOCKET']
    R['leg_tube_top_z_mm'] = round(-leg_top_t() * np.cos(np.radians(SPLAY)), 2)
    # overhang: in print orientation (split face down) faces pointing down steeper than 45 deg, above the bed
    for w, h in (('A', half), ('B', hb)):
        pa = to_trimesh(to_print(h, w))
        n = pa.face_normals; c = pa.triangles_center
        bad = (n[:, 2] < -np.cos(np.radians(45)) - 1e-3) & (c[:, 2] > 0.05)
        flat_roof = bad & (n[:, 2] < -0.999)
        R['overhang_area_mm2_total_' + w] = round(float(pa.area_faces[bad].sum()), 1)
        R['overhang_flat_roof_mm2_' + w] = round(float(pa.area_faces[flat_roof].sum()), 1)
        R['print_bbox_mm_' + w] = (pa.bounds[1] - pa.bounds[0]).round(1).tolist()
    return R, pa


def clearances(asm_tm):
    """Intersections of the placed joints with the other layout parts (asm_*.stl), arm + leg tubes excluded."""
    import trimesh
    from manifold3d import Manifold, Mesh
    def mf(t):
        return Manifold(Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
    J = mf(asm_tm)
    out = {}
    for f in sorted(os.listdir(OUT)):
        if not (f.startswith('asm_') and f.endswith('.stl')) or f in ('asm_leg_joints.stl', 'asm_fc_stack.stl'):
            continue
        t = trimesh.load(os.path.join(OUT, f))
        try:
            v = (J ^ mf(t)).volume()
        except Exception:
            v = float('nan')
        out[f] = round(float(v), 3)
    return out


def main(p=P, write=True):
    import cadquery as cq, trimesh
    half = build_half(p, pin='head')
    half_b = build_half(p, pin='nut')
    R, pa = checks(half, p, half_b)
    if not write:
        return half, R
    os.makedirs(os.path.join(OUT, 'print'), exist_ok=True)
    for w, h in (('A', half), ('B', half_b)):
        part = to_print(h, w)
        cq.exporters.export(part, os.path.join(OUT, 'print', 'leg_joint_%s.step' % w))
        cq.exporters.export(part, os.path.join(OUT, 'print', 'leg_joint_%s.stl' % w), tolerance=0.01, angularTolerance=0.05)
    cq.exporters.export(assembled(half, half_b), os.path.join(OUT, 'leg_joint_pair_local.step'))
    pair = to_trimesh(assembled(half, half_b))
    asm = trimesh.util.concatenate([place(pair, sx, sy) for sx in (1, -1) for sy in (1, -1)])
    asm.export(os.path.join(OUT, 'leg_joint_T_asm.stl'))
    R['intersect_mm3_with'] = clearances(asm)
    R['params'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}
    json.dump(R, open(os.path.join(RES, 'leg_joint_checks.json'), 'w'), indent=1)
    print(json.dumps(R, indent=1))
    return half, R


if __name__ == '__main__':
    main()
