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

v3 (2026-12-11/12). The PETG joints broke in most drops over ~0.5 m, into 2-4 pieces through the
thin round shells, plus some cracks from the shell into the bolt bosses (user, 2026-12-12).
  * TPU 95A was considered and rejected by FEA (leg_joint_fea.py, E scaled 2000 -> 30 MPa): the
    socket tilts ~65x more than in PETG: the foot swings ~25 mm under the drone's own weight, a
    150 N landing is far past where the linear model holds, and the 400 N bolt preload (~29 MPa)
    crushes TPU. It would be a hinge. Stay with a stiff material (PETG; nylon/PC are tougher).
  * The old FEA stats left out a 0.8 mm skin on the bores (half of a 1.6 mm shell) and capped the
    sideways load at the arm slip torque (~19 N at the foot). Since 2026-12-12 it reports "shell"
    stats and pushes the foot sideways with 40 N (the arm screw stops the slip). Old joint, 40 N
    sideways: 61 MPa in the shell over the arm/leg junction, 20 MPa across the layers = the
    breaks seen. Sweeps: results/leg_joint_sweep_20261211.json, _20261212.json, _20261212b/c.json.
  * Chosen (18.2 g per pair, user's limit < 20 g): shells W 3.5, flange H_FL 7 reaching R_FL 15,
    inside corners FIL 6, bolt bosses H_BOSS 7 = flush with the flange (bosses 1 mm proud of the
    flange doubled the preload stress at the boss-to-shell corner, where the user saw cracks).
    Old -> v3: sideways 40 N, shell 61 -> 23 MPa (across layers 20 -> 7.4); landing 150 N, shell
    23 -> 12 MPa; socket tilt 1.26 -> 0.64 deg. W 4.0 = 19.8 g for ~10 % less: not worth it.
    Clamp bolts M3 x 22 (grip 14.7 mm), retaining screws M3 x 30.
  * Arm anti-slip screw (user's request): a second retaining screw across the ARM tube as well as the
    leg, perpendicular to the split face, head on A, nut in B. On the arm axis at ARM_PIN_X -6.5 mm
    (inboard of the leg). The hole goes through the tube's sides, the neutral axis for thrust and
    landing bending, so a 3.2 mm hole there takes the least strength out of the tube. It also stops
    the joint slipping round the arm in a sideways hit, which used to cap that load: the shells
    are sized for it (above).
  * Stop wall between the leg's top end and the arm (PAD, LJ_PAD env): left at 0. In a stiff joint
    a wall does not cushion anything (the leg is held by the clamp and the screw), a 2 mm one
    costs 1.8 g per pair and moves the leg down, which raised the landing stress.
  * Pin seats follow the thicker shell: head seat 0.5 mm over the shell crown, nut face 1.3 mm
    higher.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

PETG = 1.27e-3                 # g/mm3
TPU = 1.21e-3                  # g/mm3, TPU 95A
MATERIAL = os.environ.get('LJ_MATERIAL', 'PETG')    # only sets the density for the mass report
DENS = TPU if MATERIAL == 'TPU' else PETG
PAD = float(os.environ.get('LJ_PAD', 0.0))          # wall between the leg's top end and the arm tube (0 = butt)
TUBE_R = 8.0                  # bore radius = tube OD 16.0 / 2 (same as the arm clamps)
GAP = 0.35                     # bore axis this far outside each half's split face (design.CLAMP_GAP)
BRIDGE = 0.0                   # flat roof of the bore: tangent to the tube (see the docstring)
SPLAY = 12.0                   # deg, leg tilted outward along the arm (layout.LEG_SPLAY)
LEG_S = 140.0                  # leg axis crosses the arm axis here (mm from the plate centre)
HOLE = 3.4                     # M3 clearance (design.DRILL_CLAMP)
WASHER_R = 3.5                 # OD 7 washer
PRINT_ERR = 0.15

# retaining screws (M3 x 25 across the tube, perpendicular to the split face, head on A, nut in B)
PIN_BELOW_END = 10.12          # leg screw: this far down the leg axis from the tube's top end
ARM_PIN_X = -6.5               # arm screw on the arm axis, inboard of the leg (None = no arm screw)
PIN_R = 4.5                    # boss radius around the screw (M3 socket head 5.5 sits fully on it)
NUT_AF = 5.8                   # pocket across flats: M3 nut 5.5 + 0.3 (printed pockets come out small)
NUT_DEPTH = 2.6                # M3 nut 2.4 thick + 0.2

P = dict(
    W=3.5,                     # shell wall outside the bore (2026-11-28: 1.6, the shells shattered in drops)
    H_BOSS=7.0,                # boss thickness per half (y); = H_FL: a boss standing above the flange
                               # puts a step at the boss-to-shell corner (preload stress there x2)
    R_BOSS=4.0,                # boss radius (washer OD 7 sits fully on it)
    ARM_X=(-13.0, 18.0),       # arm sleeve along the arm, local x (0 = leg crossing, + = towards the motor).
                               # Inboard end -13 = the inboard top bolt's pad edge (-9 - R_BOSS 4); -12 left a
                               # 1 mm ledge of pad past the shell, notched by the arm bore (seen 2026-12-12).
                               # Motor end 18 (was 15): the leg band's flange reaches x 17.8 at the arm
                               # shell's bottom; a shorter sleeve leaves that flange sticking out past the
                               # shell, notched by the arm bore (user saw the step 2026-12-12)
    SOCKET=22.0,               # leg grip length below the tube's top end
    H_FL=7.0,                  # split-face flange thickness per half (y); 0 = no flange (2026-11-28: 6)
    R_FL=15.0,                 # flange reaches this far from the arm / leg axis in the split plane (was 14)
    FIL=6.0,                   # radius of the flange's inside corners (arm band to leg band) (was 5)
    TOP_Z=13.5,                # top bolts' height over the arm axis (washer clears the 3.5 mm shell by 1.2 mm)
    TOP_X=(-9.0, 11.0),
    BOT_U=13.5,                # bottom bolts: offset from the leg axis (either side, in the split plane)
    BOT_DT=4.5,                # ... and this far up from the socket's lower end
)
# 2026-11-28 PETG joint (cracked in drops > 0.5 m): W 1.6, H_BOSS 6, H_FL 6, R_FL 14, FIL 5, no arm screw


def pin_seats(p=P):
    """(head seat on A, nut face on B), mm from each half's split face. PETG 2026-11-28: 10 / 12.
    Thicker shells: the seat sits 0.5 mm over the shell crown (TUBE_R + W - GAP)."""
    if p['W'] <= 1.6:
        return 10.0, 12.0
    h = TUBE_R + p['W'] - GAP + 0.5
    return h, h + 1.3


def leg_dirs():
    a = np.radians(SPLAY)
    d = np.array([np.sin(a), 0.0, -np.cos(a)])     # down the leg
    e = np.array([np.cos(a), 0.0, np.sin(a)])      # in-plane, perpendicular to the leg (outward/up)
    return d, e


def leg_top_t():
    """Distance along the leg axis from the arm axis to the centre of the leg tube's square-cut top
    end when its highest rim point is PAD below the arm tube's underside (PETG: touches it)."""
    a = np.radians(SPLAY)
    return (TUBE_R + PAD + TUBE_R * np.sin(a)) / np.cos(a)


def bolts(p=P):
    d, e = leg_dirs()
    tb = leg_top_t() + p['SOCKET'] - p['BOT_DT']
    top = [(x, p['TOP_Z']) for x in p['TOP_X']]
    bot = []
    for su in (1, -1):
        q = tb * d + su * p['BOT_U'] * e
        bot.append((float(q[0]), float(q[2])))
    return top, bot


def pin_t():
    return leg_top_t() + PIN_BELOW_END


def pins():
    """Retaining screws in the local x-z plane: [(name, x, z, flat direction of the nut pocket)]."""
    d, e = leg_dirs()
    q = pin_t() * d
    out = [('leg', float(q[0]), float(q[2]), tuple(-e))]
    if ARM_PIN_X is not None:
        out.append(('arm', float(ARM_PIN_X), 0.0, (1.0, 0.0, 0.0)))
    return out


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

    y_head, y_nut = pin_seats(p)
    if pin:
        hb = y_head if pin == 'head' else y_nut
        for _, px, pz, _f in pins():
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
    t0 = leg_top_t()                     # the leg bore stops at the tube's top end; PAD of wall above it
    body = body.cut(bore(tuple(t0 * d + np.array([0, -GAP, 0])) if PAD > 0 else (0, -GAP, 0),
                         tuple(d), tuple(-e), (t_end - t0 if PAD > 0 else t_end) + 5))
    # bolt holes
    for (x, z) in top + bot:
        body = body.cut(cyl(HOLE / 2, (x, -1, z), (0, 1, 0), 40))
    if pin:
        for _, px, pz, fdir in pins():
            body = body.cut(cyl(HOLE / 2, (px, -1, pz), (0, 1, 0), 40))
            if pin == 'nut':
                # hex pocket, one pair of flats parallel to the tube axis
                pl = cq.Plane(origin=V(px, y_nut - NUT_DEPTH, pz), xDir=V(*fdir), normal=V(0, 1, 0))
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
    R['material'] = MATERIAL
    R['mass_g_A_B_pair'] = [round(va * DENS, 2), round(vb * DENS, 2), round((va + vb) * DENS, 1)]
    R['mass_g_pair_if_PETG'] = round((va + vb) * PETG, 1)
    R['pad_mm_leg_end_to_arm'] = PAD
    if half_b is not None:
        y_head, y_nut = pin_seats(p)
        L = y_head + 2 * GAP + y_nut
        SL = min(l for l in (25, 30, 35) if l >= L + 0.5)       # screw length: at least 0.5 mm past B's face
        R['pins'] = dict(
            xz_local={n: [round(x, 2), round(z, 2)] for n, x, z, _ in pins()},
            leg_t_mm_from_arm_axis=round(pin_t(), 2), leg_mm_below_tube_top_end=PIN_BELOW_END,
            leg_carbon_hole_edge_to_tube_end_mm=round(PIN_BELOW_END - HOLE / 2, 2),
            arm_hole_edge_to_sleeve_inner_end_mm=(round(ARM_PIN_X - p['ARM_X'][0] - HOLE / 2, 2) if ARM_PIN_X is not None else None),
            head_seat_to_nut_face_mm=round(L, 2),
            screw='M3 x %d socket head + M3 nut (2.4): tip %.1f mm past the nut, %.1f mm past B face' % (
                SL, SL - (L - (NUT_DEPTH - 2.4)), SL - L),
            head_wall_over_tube_mm=round(y_head - (TUBE_R - GAP), 2),
            nut_floor_over_tube_mm=round(y_nut - NUT_DEPTH - (TUBE_R - GAP), 2),
            nut_pocket_af_depth_mm=[NUT_AF, NUT_DEPTH])
        # arm screw head / nut boss vs the top bolts' washers (both on the same face side)
        if ARM_PIN_X is not None:
            R['pins']['arm_boss_to_top_washer_mm'] = [round(float(np.hypot(x - ARM_PIN_X, z)) - PIN_R - WASHER_R, 2)
                                                     for x, z in bolts(p)[0]]
    # gap between the halves on the tube: nominal 2*GAP; bore printed r +- err moves each half by -+err
    R['gap_mm_nominal_min_max'] = [round(2 * GAP, 2), round(2 * (GAP - PRINT_ERR), 2), round(2 * (GAP + PRINT_ERR), 2)]
    R['roof_clearance_mm_min'] = round(BRIDGE - PRINT_ERR, 2)
    R['grip_mm'] = round(2 * p['H_BOSS'] + 2 * GAP, 2)
    need = 2 * p['H_BOSS'] + 2 * GAP + 1 + 4 + 1          # grip + 2 washers + nyloc + 1 mm out (docs nyloc rule)
    R['bolt'] = 'M3 x %d, 2 x OD7 washer (0.5) + nyloc (4): needs >= %.1f mm' % (min(l for l in (16, 20, 22, 25, 30) if l >= need), need)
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
    # top bolt pads must not stick out past the arm sleeve ends (the arm bore would notch them into a ledge)
    R['top_pad_past_sleeve_mm'] = [round(max(p['ARM_X'][0] - (min(p['TOP_X']) - p['R_BOSS']), 0), 2),
                                   round(max(max(p['TOP_X']) + p['R_BOSS'] - p['ARM_X'][1], 0), 2)]
    assert max(R['top_pad_past_sleeve_mm']) == 0, R['top_pad_past_sleeve_mm']
    # hole wall to the bore (thinnest)
    R['hole_wall_to_bore_mm'] = [round(p['TOP_Z'] - HOLE / 2 - TUBE_R, 2)] + [round(p['BOT_U'] - HOLE / 2 - TUBE_R, 2)] * 2
    R['leg_top_t_mm'] = round(leg_top_t(), 2)
    R['socket_grip_mm'] = p['SOCKET']
    R['leg_tube_top_z_mm'] = round(-leg_top_t() * np.cos(np.radians(SPLAY)), 2)
    R['leg_lower_than_petg_mm'] = round(PAD / np.cos(np.radians(SPLAY)), 2)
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
