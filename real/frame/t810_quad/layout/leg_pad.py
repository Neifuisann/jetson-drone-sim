"""Leg foot pad: a printed plug that pushes into the 16 x 14 mm leg tube, with a foot plate tilted 12 deg
so it sits flat on the ground under the splayed leg, and an EVA foam block glued under the plate.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/leg_pad.py
  -> out/layout/print/leg_pad_40.stl/.step (40 x 40 mm plate, default), leg_pad_50.stl/.step (50 x 50 mm plate),
     results/leg_pad_checks.json,
     out/layout/leg_pad_asm_*.stl (40 mm pad on a leg stub + 30 mm foam, leg frame: x toward the motor)
  python3 layout/leg_pad_render.py       # system python (vtk) -> results/leg_pad.png
  python3 layout/leg_pad_drop.py         # which foam size survives which drop (concrete)

Why it looks like this (2026-11-29):
  * Foam, not a harder foot: the legs, T-joints and clamps are stiff (~110 N/mm per foot), so on concrete
    a 10 cm drop already reaches the ~300 N per foot that cracks a T-joint or an arm clamp. The foam
    stroke makes the stop longer and softer.
  * Foam size: closed-cell EVA is stiff. 80 kg/m3 EVA (the softest in Chen et al. 2024) pushes back
    ~130 kPa at 25 % compression, i.e. 325 N on a 50 x 50 mm block: over the break load before the foam
    has done any work. A 30 x 30 x 30 mm block of the same foam stays under it to a ~0.3 m drop,
    30 x 30 x 50 to ~0.5 m (leg_pad_drop.py). A 50 x 50 block only works if the foam is about 3x softer
    than that (press test: leg_pad_drop.py --f50). So the 40 mm plate is the default: it takes any block
    from 30 to 40 mm; the 50 mm plate is for soft foam.
  * Plug: core 13.4 mm with 8 crush ribs to 14.5 mm, 25 mm long: a press fit in the 14.0 mm bore with
    the printer's +-0.15 mm per surface (0.10-0.40 mm squeeze on the ribs, which crush; the core always
    clears by 0.15 mm or more). Tap it home with a mallet. Collar
    20 mm across: the tube end sits on it, so the landing load goes through the carbon wall end, not the
    rib friction. 1.5 mm lead-in chamfer.
  * One M3 x 25 screw up the plug's axis into a pilot hole printed at 2.2 mm and drilled to 2.5 mm (printed
    as-is it would be 2.2-2.8 mm: at 2.8 the M3 thread barely bites), head in a counterbore under the plate
    (the foam covers it). The plug prints standing, so its layers lie across it; a sideways scrape on
    landing bends it across the layers, PETG's weak direction. The screw crosses every layer: if one
    cracks, the pad still cannot fall off.
  * Tilt: the plate is 12 deg off the plug's axis, toward the motor. The leg splays 12 deg outward along
    the arm, so the plate is level when the arrow on the plate points along the arm to the motor. To set
    it, push the pads on half-way, stand the drone on a flat table (each pad turns flat), then push them
    home.
  * Print: plate down on the bed, no supports, PETG. Plug and collar solid (100 % or 6 walls); the plate
    is 2.4 mm, so it is walls anyway.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')

PETG = 1.27e-3                 # g/mm3
SPLAY = 12.0                   # deg (layout.LEG_SPLAY)
TUBE_OD, TUBE_ID = 16.0, 14.0  # leg tube, same as the arms (layout.MASS 'leg_tube' 16x14 CF). Measure the ID.
PLUG_L = 25.0
CORE_R = 6.7                   # 13.4 mm core
RIB_R = 7.25                   # 14.5 mm over the ribs: 0.10-0.40 mm radial squeeze with +-0.15 per surface
RIB_W = 1.2
N_RIB = 8
CHAMFER = 1.5
COLLAR_R = 10.0
COLLAR_MIN = 2.0               # collar height at its thinnest side (the 12 deg tilt makes it uneven)
PLATE_T = 2.4
CONE_R = 15.0                  # fillet cone from the collar onto the plate
SCREW_PILOT = 2.2              # printed undersize; drill it to 2.5 mm (M3 self-tapping) so the +-0.15 mm error is gone
SCREW_L = 25.0
HEAD_D, HEAD_H = 6.0, 3.0      # counterbore for an M3 socket head (5.5 x 3)
PRINT_ERR = 0.15


def frames():
    """Local frame: z = plug axis (up into the tube), tube end at z = 0, x = outward (toward the motor).
    World up in this frame is n = (sin a, 0, cos a): the plate's normal."""
    a = np.radians(SPLAY)
    n = np.array([np.sin(a), 0, np.cos(a)])
    px = np.array([np.cos(a), 0, -np.sin(a)])      # plate's in-plane x (horizontal, toward the motor)
    h0 = COLLAR_MIN + COLLAR_R * np.tan(a)         # plate top crosses the axis this far below the tube end
    c_top = np.array([0, 0, -h0])
    return a, n, px, h0, c_top


def build(plate=40.0):
    import cadquery as cq
    V = cq.Vector
    a, n, px, h0, c_top = frames()
    # plate top plane through c_top; push the plate's centre along n so that the plate is centred on the axis
    def tilt(w):                                    # local XY part -> plate frame (rotate z onto n), at c_top
        return w.rotate((0, 0, 0), (0, 1, 0), SPLAY).translate(tuple(c_top))
    plate_s = tilt(cq.Workplane('XY').rect(plate, plate).extrude(-PLATE_T).edges('|Z').fillet(4.0))
    # collar + cone (from the tube end down to below the plate top)
    collar = cq.Workplane(obj=cq.Solid.makeCylinder(COLLAR_R, h0 + 8, V(0, 0, -(h0 + 8)), V(0, 0, 1)))
    cone = cq.Workplane(obj=cq.Solid.makeCone(CONE_R, COLLAR_R, 5.0, V(*(c_top - 1.0 * n)), V(*n)))
    # plug: core + ribs + chamfered top
    core = cq.Workplane('XY').circle(CORE_R).extrude(PLUG_L - CHAMFER)
    tip = cq.Workplane(obj=cq.Solid.makeCone(CORE_R, CORE_R - CHAMFER, CHAMFER, V(0, 0, PLUG_L - CHAMFER), V(0, 0, 1)))
    plug = core.union(tip)
    rib_len = PLUG_L - CHAMFER - 3.0               # ribs stop below the chamfer: lead-in
    for i in range(N_RIB):
        t = 2 * np.pi * i / N_RIB
        r_mid = (CORE_R - 0.3 + RIB_R) / 2
        rib = (cq.Workplane('XY').center(r_mid * np.cos(t), r_mid * np.sin(t))
               .rect(RIB_R - CORE_R + 0.3, RIB_W).extrude(rib_len)
               .rotate((r_mid * np.cos(t), r_mid * np.sin(t), 0), (r_mid * np.cos(t), r_mid * np.sin(t), 1), np.degrees(t)))
        # taper the rib's top 3 mm so it starts thin
        ramp = cq.Workplane(obj=cq.Solid.makeCone(RIB_R, CORE_R, 3.0, V(0, 0, rib_len - 3.0), V(0, 0, 1)))
        keep = cq.Workplane('XY').circle(RIB_R + 1).extrude(rib_len - 3.0).union(ramp)
        plug = plug.union(rib.intersect(keep))
    body = plug.union(collar).union(cone).union(plate_s)
    # cut everything under the plate's bottom plane
    below = tilt(cq.Workplane('XY').workplane(offset=-PLATE_T).rect(4 * plate, 4 * plate).extrude(-40))
    body = body.cut(below)
    # arrow on the plate top, toward the motor (+px)
    x1, x0 = plate / 2 - 0.8, CONE_R + 0.3          # arrow between the cone foot and the plate edge
    arr = tilt(cq.Workplane('XY').polyline([(x1, 0), (x0, 3.5), (x0, -3.5)])
               .close().extrude(0.8))
    body = body.union(arr)
    # screw: counterbore + pilot along the plug axis, from the plate bottom
    z_bot = -(h0 + PLATE_T / np.cos(a))
    seat = z_bot + HEAD_H + HEAD_D / 2 * np.tan(a) + 0.5
    cb = cq.Workplane(obj=cq.Solid.makeCylinder(HEAD_D / 2, seat - z_bot + 5, V(0, 0, z_bot - 5), V(0, 0, 1)))
    pilot = cq.Workplane(obj=cq.Solid.makeCylinder(SCREW_PILOT / 2, SCREW_L + 1.5, V(0, 0, seat), V(0, 0, 1)))
    body = body.cut(cb).cut(pilot)
    info = dict(h0=h0, z_plate_bottom_on_axis=z_bot, screw_seat_z=seat, screw_top_z=seat + SCREW_L,
                plug_top_wall=PLUG_L - (seat + SCREW_L + 1.5))
    return body, info


def to_print(body):
    """Plate bottom on the bed (z = 0)."""
    import cadquery as cq
    a, n, px, h0, c_top = frames()
    b = body.rotate((0, 0, 0), (0, 1, 0), -SPLAY)       # n -> +z
    bb = b.val().BoundingBox()
    return b.translate((0, 0, -bb.zmin))


def to_trimesh(wp, tol=0.02):
    import trimesh, tempfile, cadquery as cq
    f = tempfile.NamedTemporaryFile(suffix='.stl', delete=False).name
    cq.exporters.export(wp, f, tolerance=tol, angularTolerance=0.1)
    m = trimesh.load(f); os.unlink(f)
    return m


def checks(body, info, plate):
    import trimesh
    tm = to_trimesh(to_print(body))
    a, n, px, h0, c_top = frames()
    # bottom flat on the bed: area of faces at z ~ 0 facing down
    fz = tm.face_normals[:, 2]
    zc = tm.triangles_center[:, 2]
    bed = tm.area_faces[(fz < -0.99) & (zc < 0.05)].sum()
    # steepest unsupported overhang: downward faces above the bed
    down = (fz < -np.cos(np.radians(45))) & (zc > 0.3)
    over = tm.area_faces[down].sum()
    # foot geometry in the drone: rise vs the 3 mm rubber cap, for foam thickness t
    return dict(
        plate_mm=plate, watertight=bool(tm.is_watertight), volume_cm3=round(tm.volume / 1e3, 2),
        mass_g_solid=round(tm.volume * PETG, 1), bed_area_mm2=round(bed, 0),
        overhang_area_mm2_steeper_than_45=round(over, 1),
        bbox_print_mm=[round(v, 1) for v in tm.extents],
        rib_interference_mm=[round(RIB_R - PRINT_ERR - TUBE_ID / 2, 3), round(RIB_R + PRINT_ERR - TUBE_ID / 2, 3)],
        core_clearance_mm=round(TUBE_ID / 2 - CORE_R - PRINT_ERR, 3),
        collar_overhang_on_tube_wall_mm=round(COLLAR_R - TUBE_OD / 2, 2),
        collar_height_min_max_mm=[round(COLLAR_MIN, 2), round(COLLAR_MIN + 2 * COLLAR_R * np.tan(a), 2)],
        screw=('M3 x %d socket head, self-tapping; pilot printed %.1f mm, drill to 2.5; seat %.1f mm under the tube end, '
               'tip %.1f mm into the plug, %.1f mm of PETG over the pilot' %
               (SCREW_L, SCREW_PILOT, -info['screw_seat_z'], info['screw_top_z'], info['plug_top_wall'])),
        ground_drop_below_tube_end_mm_plate_bottom=round((h0 + PLATE_T / np.cos(a)) * np.cos(a), 2),
    )


def main():
    import cadquery as cq, trimesh
    os.makedirs(os.path.join(OUT, 'print'), exist_ok=True)
    res = {}
    a, n, px, h0, c_top = frames()
    for plate in (40.0, 50.0):
        body, info = build(plate)
        pr = to_print(body)
        name = 'leg_pad_%d' % plate
        cq.exporters.export(pr, os.path.join(OUT, 'print', name + '.step'))
        cq.exporters.export(pr, os.path.join(OUT, 'print', name + '.stl'), tolerance=0.01, angularTolerance=0.05)
        res[name] = checks(body, info, plate)
        if plate == 40.0:
            # mounted view: leg frame -> world (leg tilted 12 deg), with a 30 mm tube stub and a 30 x 30 x 30 foam
            tm = to_trimesh(body)
            tube = trimesh.creation.annulus(TUBE_ID / 2, TUBE_OD / 2, height=40, sections=48)
            tube.apply_translation([0, 0, 20])
            R = trimesh.transformations.rotation_matrix(-np.radians(SPLAY), [0, 1, 0])
            for m in (tm, tube):
                m.apply_transform(R)
            z_bot = tm.bounds[0][2]
            foam = trimesh.creation.box((30, 30, 30))
            ctr = R[:3, :3] @ (c_top - PLATE_T * n)
            foam.apply_translation([ctr[0], 0, z_bot - 15])
            tm.export(os.path.join(OUT, 'leg_pad_asm_pad.stl'))
            tube.export(os.path.join(OUT, 'leg_pad_asm_tube.stl'))
            foam.export(os.path.join(OUT, 'leg_pad_asm_foam.stl'))
            res['mounted'] = dict(
                foam_30_rise_vs_rubber_cap_mm=round(res[name]['ground_drop_below_tube_end_mm_plate_bottom'] + 30 - 3.0, 1),
                note='the drone stands this much taller: battery clearance 150 -> ~184 mm, CG 224 -> ~258 mm')
    # tip-over with the taller stance (side, over two feet), CG from layout_checks 224 mm with the 3 mm cap
    rise = res['mounted']['foam_30_rise_vs_rubber_cap_mm']
    for half in (15.0, 20.0):
        res['mounted']['tip_side_deg_foam_half_width_%d' % half] = round(np.degrees(np.arctan((135.7 + half) / (223.7 + rise))), 1)
    res['mounted']['tip_side_deg_old'] = 30.6
    with open(os.path.join(RES, 'leg_pad_checks.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
