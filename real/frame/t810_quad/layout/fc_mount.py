"""Soft-mounted base for the Kakute H7 v1.5 + 4-in-1 ESC stack between the T810 plates.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/fc_mount.py
  -> out/layout/print/fc_mount.stl + .step (print orientation), out/layout/asm_fc_mount.stl (plate frame),
     out/layout/asm_fc_stack.stl (ESC/FC/grommet envelopes), results/fc_mount_checks.json

Why it looks like this (2026-11-27):
  * The bottom plate has a ~50 x 55 mm octagon hole right under the stack: there is no carbon to bolt a
    30.5 mm pattern to. The base is a ladder that bridges it: two rails along y at x +-15.6, two cross
    beams at y +-15.25, a post at each 30.5 mm hole.
  * It bolts down with 4 x M3 into the bottom plate's silver nuts at (+-25.7, +-40.45). The layout uses
    no other part there. The rail ends wrap round the 4 centre M3 x 25 standoffs at (+-15.9, +-34.55) with
    clearance holes, so the standoffs keep carrying the plate-to-plate preload and no plastic sits in that
    bolt joint (PETG creeps under preload, see the clamp notes in docs/frame-t810-quad.md).
  * Soft mount for the WHOLE stack: each post ends in a 1.6 mm lip with a 4.0 mm hole, the same as the
    Kakute's own board hole, so a standard M3 FC grommet (Holybro ships these) sits in the base. An M3 x 20
    bolt comes up from below through that grommet and is the stack's column: nylon nut, ESC, nylon spacer,
    FC (on its own grommets), nylon nut. ESC and FC float together; the base never touches a board.
    Without grommets the same lip takes a plain M3 bolt + nut (hard mount) -- nothing to reprint.
  * Stack removable from above: the 4 bolts stay in the base like studs.
  * Lip top at z -8.5 (4.0 mm above the plate): ESC bottom at -4.6 leaves 3.9 mm over the base for
    under-side parts; FC nuts end at +8.5, 4 mm under the top plate (12.5) with a 6 mm ESC-FC gap.
  * Keel: the rails and beams hang a 3 mm web 6 mm below the plate top (to -18.5), except where the
    middle wall's flange crosses the opening (y +-4, up to the plate underside): the rail keels stop there
    (|y| < 5.5). Fixed 2026-11-30; the old check read mesh vertices and missed the flange, which has none there. FEA (fc_mount_fea.py, hard mount, 50 g stack): first mode
    230 Hz with only the bolted pads held, 540 Hz with the rails resting on carbon (keels stopped at the wall); 1P at full thrust is 169 Hz.
  * Prints top face down (lips, rails and feet all end at one plane), keels up: no supports.
  * Print tolerance: the user's printer is +-0.15 mm and the plate holes were measured to +-0.3 mm. Every fit
    is sized so it still works at both ends (TOL table below, checked in tolerance_checks()).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

Z_PLATE_TOP = -12.5          # bottom plate's top face (layout frame, z 0 = arm axis)
Z_TOP_UNDER = 12.5           # top plate's underside
PRINT_ERR = 0.15             # user's printer, +- mm on any printed dimension
PLATE_ERR = 0.30             # plate hole centres, +- mm (measured from photos)

# --- interfaces (plate frame, mm)
STACK = 30.5 / 2             # Kakute H7 v1.5 / ESC hole pattern 30.5 x 30.5
SILVER = (25.7, 40.45)       # bottom-plate M3 silver nuts used for the hold-down (x4, mirrored)
STANDOFF = (15.9, 34.55)     # centre M3 x 25 hex standoffs (5.5 A/F, corners 6.35)

# --- part sizes (base-local z: 0 = plate top)
H_LIP_TOP = 4.0              # lip top above the plate: z -8.5
LIP_T = 1.6                  # same as the FC board, so FC grommets fit
GROMMET_HOLE = 4.0           # Kakute board hole; rubber waist takes 3.85-4.15
POST_OD = 12.0
POCKET_D = 9.0               # under the lip: grommet bottom flange (OD ~6.5) + M3 head (5.5) moving +-1.5
RAIL_X = 15.6                # rail centre (between the stack holes 15.25 and the standoffs 15.9)
RAIL_W = 6.0
RAIL_H = H_LIP_TOP           # rails and beams 4 mm tall
BEAM_W = 5.0
FOOT_H = 4.0                 # M3 x 8 + washer into the silver nut
FOOT_R_STANDOFF = 6.3        # boss round the standoff
FOOT_R_SILVER = 4.6          # boss round the silver nut: 1.7 mm from the nearest arm clamp
STANDOFF_HOLE = 7.6          # hex corner 6.35 + slack for print + plate error
BOLT_HOLE = 4.2              # M3 hold-down: >= 0.5 mm radial play at -0.15 print takes the +-0.3 plate error; washer OD 7
NUT_RECESS_D, NUT_RECESS_H = 6.4, 1.2   # silver-nut flange (OD ~5) if it is on the top face
KEEL_D = 6.0                 # keel below the plate top where the rails/beams cross the opening: z -18.5.
                             # Rails alone (4 mm) put the hard-mount mode near 200 Hz
KEEL_W = 3.0                 # web under the rail/beam centre (T section: stiffness for little mass)
KEEL_Y = 21.5                # rails stay 1 mm inside the opening for |y| < 21.5 (plate error 0.3 + print 0.15 + margin)
KEEL_BEAM_X = RAIL_X - RAIL_W / 2   # beam keel between the rails
MW_NOTCH_Y = 5.5             # rail keels stop for |y| < 5.5: the middle wall's flange (y +-4) runs under the
MW_NOTCH_TOP = 1.5           # opening flush with the plate underside (-2); keel ends 0.5 mm above it there.
                             # Until 2026-11-30 the keels ran through it and held the wall 4 mm off the plate

# --- stack envelopes, for the clearance checks (plate frame z)
GROMMET = dict(flange_od=6.5, flange_t=1.5)
ESC_MAX = 46.0               # largest 30.5 mm 4-in-1 ESC board this fits (most are 36-45 mm)
ESC_T = 1.6
ESC_UNDER = 1.5              # parts on the ESC underside
NYLON_NUT = 2.4
ESC_FC_GAP = 6.0             # ESC top to FC bottom (set by the user's connector / spacer)
FC = dict(L=35.0, T=1.6)
SOFT_TRAVEL = 1.5            # stack motion on rubber, each way


def z_levels(gap=ESC_FC_GAP):
    z = {}
    z['lip_top'] = Z_PLATE_TOP + H_LIP_TOP
    z['lip_bot'] = z['lip_top'] - LIP_T
    z['bolt_head_bot'] = z['lip_bot'] - GROMMET['flange_t'] - 3.0          # M3 socket head
    z['esc_bot'] = z['lip_top'] + GROMMET['flange_t'] + NYLON_NUT
    z['esc_top'] = z['esc_bot'] + ESC_T
    z['fc_bot'] = z['esc_top'] + gap
    z['fc_top'] = z['fc_bot'] + FC['T']
    z['nut_top'] = z['fc_top'] + GROMMET['flange_t'] + NYLON_NUT
    z['bolt_len'] = z['nut_top'] - (z['lip_bot'] - GROMMET['flange_t'])
    return z


def mirror4(x, y):
    return [(sx * x, sy * y) for sx in (1, -1) for sy in (1, -1)]


def build():
    import cadquery as cq
    wp = cq.Workplane('XY')
    body = None

    def add(s):
        nonlocal body
        body = s if body is None else body.union(s)

    # rails (y between the standoff bosses) and cross beams
    for sx in (1, -1):
        add(wp.box(RAIL_W, 2 * STANDOFF[1], RAIL_H, centered=(True, True, False)).translate((sx * RAIL_X, 0, 0)))
    for sy in (1, -1):
        add(wp.box(2 * STACK, BEAM_W, RAIL_H, centered=(True, True, False)).translate((0, sy * STACK, 0)))
    # keels (hang into the plate opening)
    for sx in (1, -1):
        add(wp.box(KEEL_W, 2 * KEEL_Y, KEEL_D, centered=(True, True, False)).translate((sx * RAIL_X, 0, -KEEL_D)))
    # notch where the middle wall's 8 mm flange crosses the opening (y -4..4, flange top = plate underside)
    for sx in (1, -1):
        body = body.cut(wp.box(KEEL_W + 2, 2 * MW_NOTCH_Y, KEEL_D - MW_NOTCH_TOP + 1, centered=(True, True, False))
                        .translate((sx * RAIL_X, 0, -KEEL_D - 1)))
    for sy in (1, -1):
        add(wp.box(2 * KEEL_BEAM_X, KEEL_W, KEEL_D, centered=(True, True, False)).translate((0, sy * STACK, -KEEL_D)))
    # posts: a tube down to the keel bottom so the M3 head and grommet flange stay reachable from below
    for x, y in mirror4(STACK, STACK):
        add(wp.circle(POST_OD / 2).extrude(H_LIP_TOP + KEEL_D).translate((x, y, -KEEL_D)))
    # feet: hull of the standoff boss and the silver-nut boss
    for sx in (1, -1):
        for sy in (1, -1):
            a = np.array([sx * STANDOFF[0], sy * STANDOFF[1]]); b = np.array([sx * SILVER[0], sy * SILVER[1]])
            d = b - a; L = np.linalg.norm(d); u = d / L; n = np.array([-u[1], u[0]])
            ra, rb = FOOT_R_STANDOFF, FOOT_R_SILVER
            # tangent-ish quad between the circles (good enough: both circles are unioned too)
            pts = [a + n * ra, b + n * rb, b - n * rb, a - n * ra]
            add(wp.polyline([tuple(p) for p in pts]).close().extrude(FOOT_H))
            add(wp.circle(ra).extrude(FOOT_H).translate((a[0], a[1], 0)))
            add(wp.circle(rb).extrude(FOOT_H).translate((b[0], b[1], 0)))
    # cuts
    for x, y in mirror4(STACK, STACK):
        body = body.cut(wp.circle(POCKET_D / 2).extrude(H_LIP_TOP - LIP_T + KEEL_D + 1).translate((x, y, -KEEL_D - 1)))
        body = body.cut(wp.circle(GROMMET_HOLE / 2).extrude(H_LIP_TOP + 1).translate((x, y, -0.5)))
    for x, y in mirror4(*STANDOFF):
        body = body.cut(wp.circle(STANDOFF_HOLE / 2).extrude(FOOT_H + 2).translate((x, y, -1)))
    for x, y in mirror4(*SILVER):
        body = body.cut(wp.circle(BOLT_HOLE / 2).extrude(FOOT_H + 2).translate((x, y, -1)))
        body = body.cut(wp.circle(NUT_RECESS_D / 2).extrude(NUT_RECESS_H).translate((x, y, 0)))
    return body


def stack_envelopes(z):
    """ESC (largest), FC, grommets, bolts as trimesh boxes/cylinders in the plate frame."""
    import trimesh
    parts = []
    e = trimesh.creation.box((ESC_MAX, ESC_MAX, ESC_T + ESC_UNDER))
    e.apply_translation((0, 0, z['esc_bot'] - ESC_UNDER + (ESC_T + ESC_UNDER) / 2)); parts.append(('esc', e))
    f = trimesh.creation.box((FC['L'], FC['L'], FC['T'] + 2.5))
    f.apply_translation((0, 0, z['fc_bot'] + (FC['T'] + 2.5) / 2)); parts.append(('fc', f))
    for x, y in mirror4(STACK, STACK):
        c = trimesh.creation.cylinder(radius=3.0, height=z['nut_top'] - z['bolt_head_bot'], sections=24)
        c.apply_translation((x, y, (z['nut_top'] + z['bolt_head_bot']) / 2)); parts.append(('column', c))
    return parts


def tolerance_checks():
    """Each fit at nominal and at printed -0.15 / +0.15 (holes) with plate error where it applies."""
    rows = []
    def row(name, nominal, lo, hi, need, ok):
        rows.append(dict(fit=name, nominal=nominal, printed_range=[round(lo, 2), round(hi, 2)], need=need, ok=bool(ok)))
    # grommet waist in the lip hole: rubber, waist 4.0 nominal; works from -0.2 squeeze to +0.2 loose
    lo, hi = GROMMET_HOLE - PRINT_ERR, GROMMET_HOLE + PRINT_ERR
    row('grommet waist in lip hole', GROMMET_HOLE, lo, hi, 'rubber 4.0: squeeze <= 0.3, gap <= 0.3 (flanges hold it)', lo >= 3.7 and hi <= 4.3)
    lo, hi = LIP_T - PRINT_ERR, LIP_T + PRINT_ERR
    row('lip thickness in grommet groove', LIP_T, lo, hi, 'groove 1.6 +- 0.3 (rubber)', lo >= 1.3 and hi <= 1.9)
    # standoff clearance: hex corner 6.35, plate error moves the standoff +-0.3 relative to the silver nut
    lo = STANDOFF_HOLE - PRINT_ERR
    row('standoff through foot hole', STANDOFF_HOLE, lo, STANDOFF_HOLE + PRINT_ERR,
        'radial slack > plate error 0.3 + print position 0.15', (lo - 6.35) / 2 > PLATE_ERR + PRINT_ERR)
    lo = BOLT_HOLE - PRINT_ERR
    row('M3 hold-down bolt hole', BOLT_HOLE, lo, BOLT_HOLE + PRINT_ERR,
        'radial play > plate 0.3 + print 0.15; washer OD 7 still covers at +0.15', (lo - 3.0) / 2 >= PLATE_ERR + PRINT_ERR and BOLT_HOLE + PRINT_ERR < 7.0 - 1.0)
    lo = NUT_RECESS_D - PRINT_ERR
    row('silver-nut flange recess', NUT_RECESS_D, lo, NUT_RECESS_D + PRINT_ERR, 'flange OD ~5.0 + plate error', (lo - 5.0) / 2 >= PLATE_ERR)
    lo = POCKET_D - PRINT_ERR
    row('pocket round bolt head / flange', POCKET_D, lo, POCKET_D + PRINT_ERR, 'head 5.5 + 2 x travel 1.5 = 8.5', lo >= 5.5 + 2 * SOFT_TRAVEL - 0.15)
    return rows


def main():
    import trimesh, shapely.geometry as sg, shapely.ops as so
    import cadquery as cq
    import plates
    body = build()
    os.makedirs(os.path.join(OUT, 'print'), exist_ok=True)
    # print orientation: top face (lips, rails, feet all end at z = H_LIP_TOP) on the bed, keels up
    pr = body.rotate((0, 0, 0), (1, 0, 0), 180).translate((0, 0, H_LIP_TOP))
    cq.exporters.export(pr, os.path.join(OUT, 'print', 'fc_mount.step'))
    cq.exporters.export(pr, os.path.join(OUT, 'print', 'fc_mount.stl'), tolerance=0.02, angularTolerance=0.1)
    cq.exporters.export(body.translate((0, 0, Z_PLATE_TOP)), os.path.join(OUT, 'fc_mount_asm.step'))
    cq.exporters.export(body, os.path.join(OUT, 'asm_fc_mount.stl'), tolerance=0.02, angularTolerance=0.1)
    m = trimesh.load(os.path.join(OUT, 'asm_fc_mount.stl'))      # base-local (z 0 = plate top)
    asm = m.copy(); asm.apply_translation((0, 0, Z_PLATE_TOP)); asm.export(os.path.join(OUT, 'asm_fc_mount.stl'))
    mp = trimesh.load(os.path.join(OUT, 'print', 'fc_mount.stl'))
    down = (mp.face_normals[:, 2] < -0.99) & (mp.triangles_center[:, 2] < 0.01)
    chk_print = dict(z_min=round(float(mp.bounds[0, 2]), 3), height_mm=round(float(mp.extents[2]), 2),
                     bed_area_mm2=round(float(mp.area_faces[down].sum()), 0))
    z = z_levels()
    stk = trimesh.util.concatenate([p for _, p in stack_envelopes(z)])
    stk.export(os.path.join(OUT, 'asm_fc_stack.stl'))

    chk = dict(volume_cm3=round(m.volume / 1000, 2), mass_g_solid_petg=round(m.volume / 1000 * 1.27, 1),
               watertight=bool(m.is_watertight), bbox_mm=np.round(m.extents, 1).tolist(), z_levels=z, print=chk_print)
    # footprint vs arm clamps / spacers (all z inside the base height)
    fp = trimesh.path.polygons.projected(m, normal=[0, 0, 1])   # base footprint (plate frame x, y)
    clamps = trimesh.load(os.path.join(OUT, 'asm_arm_clamps.stl'))
    v = clamps.vertices[(clamps.vertices[:, 2] < Z_PLATE_TOP + FOOT_H + 3.5)]   # incl. the M3 head on the foot
    d_clamp = fp.distance(sg.MultiPoint([tuple(p[:2]) for p in v]))      # 0 = overlap
    chk['min_gap_base_to_arm_clamp_mm'] = round(d_clamp, 2)
    # foot contact on carbon (bottom plate solid)
    bot = plates.solid('bot')
    feet = so.unary_union([sg.Point(sx * SILVER[0], sy * SILVER[1]).buffer(FOOT_R_SILVER).union(
        sg.Point(sx * STANDOFF[0], sy * STANDOFF[1]).buffer(FOOT_R_STANDOFF)).convex_hull
        for sx in (1, -1) for sy in (1, -1)])
    chk['foot_area_on_carbon_pct'] = round(100 * feet.intersection(bot).area / feet.area, 1)
    # posts must sit over the opening (bolt head hangs below the plate top)
    chk['posts_over_plate_opening'] = all(not bot.contains(sg.Point(x, y)) and bot.distance(sg.Point(x, y)) > 4.5
                                          for x, y in mirror4(STACK, STACK))
    # FC nut top vs top plate (carbon above the bolt columns?)
    top = plates.solid('top')
    chk['top_plate_over_columns'] = [bool(top.intersects(sg.Point(x, y).buffer(3.0))) for x, y in mirror4(STACK, STACK)]
    chk['nut_to_top_plate_mm'] = {g: round(Z_TOP_UNDER - z_levels(g)['nut_top'], 2) for g in (5.0, 6.0, 8.0, 10.0)}
    chk['bolt_len_needed_mm'] = {g: round(z_levels(g)['bolt_len'], 1) for g in (5.0, 6.0, 8.0, 10.0)}
    chk['esc_bottom_to_base_mm'] = round(z['esc_bot'] - ESC_UNDER - z['lip_top'], 2)
    # ESC edge to the centre standoffs (hex corner)
    chk['esc46_to_standoff_mm'] = round(STANDOFF[1] - 6.35 / 2 - ESC_MAX / 2 - SOFT_TRAVEL, 2)
    # keel vs the middle wall / cage under the opening
    # (solid overlap + distance, not vertex heights: the flange spans the opening with no vertices there)
    mwp = os.path.join(OUT, 'asm_mid_wall.stl')      # gone with the standoff cage (nothing under the opening)
    chk['keel_bottom_z'] = Z_PLATE_TOP - KEEL_D
    if os.path.exists(mwp):
        mwm = trimesh.load(mwp)
        ov = trimesh.boolean.intersection([asm, mwm], engine='manifold')
        chk['base_mid_wall_overlap_mm3'] = round(float(ov.volume), 2) if ov is not None and len(ov.faces) else 0.0
        pts = asm.sample(20000)
        d = np.abs(trimesh.proximity.signed_distance(mwm, pts))
        chk['base_to_mid_wall_mm'] = round(float(d.min()), 2)
    chk['tolerance'] = tolerance_checks()
    os.makedirs(RES, exist_ok=True)
    json.dump(chk, open(os.path.join(RES, 'fc_mount_checks.json'), 'w'), indent=1)
    print(json.dumps(chk, indent=1))


if __name__ == '__main__':
    main()
