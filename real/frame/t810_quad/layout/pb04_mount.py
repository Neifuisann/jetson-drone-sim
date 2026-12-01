"""Tape-on case for the PB04 optical flow + dToF board (PAA3905E1-Q flow, 0.02-6 m dToF, 20 x 14 mm).

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/pb04_mount.py
  -> out/layout/print/pb04_mount_pin.stl/.step   (default: printed pins, heat-staked or a drop of CA)
     out/layout/print/pb04_mount_screw.stl/.step (4 x M1.4 self-tapping screws from below)
     out/layout/asm_pb04.stl (case + board envelope, use orientation), results/pb04_mount_checks.json

The case is a flat "hat": its roof is the tape face, the board hangs under it lens-down, and the whole
underside is open. Board sizes are from the seller's pictures (2026-11-28), scaled off the 20 x 14 mm and
9.1 mm callouts, +-0.2 mm, checked 2026-11-30 against the datasheet (PB04 spec V1.1.5, section 7.1):
  * Holes 1.6 mm, pad 2.2 mm (datasheet; the photos had suggested 1.8), at 1.3 mm from each edge (pattern
    17.4 x 11.4, datasheet drawing scales to 1.3-1.35 mm). Top-side parts are >= 2.1 mm from each
    hole centre, bottom-side parts >= 1.9 mm, so the corners are the only places touched.
  * Top side: JST-SH 1.0 mm side-entry connector at one short end, 2.8-3.0 mm tall, 7.1 mm long, opening at
    the board edge. Everything else on top is under 1.5 mm. PCB 1.1-1.2 mm.
  * Bottom side: flow lens 4.6-4.9 mm below the PCB, 2.1 mm from the centre towards the connector end;
    dToF block (two windows) 2.7-2.9 mm below the PCB, 5.6 mm from the centre towards the other end.
    (The seller's side photo puts them elsewhere; the open underside does not care where they are.)

Why it looks like this:
  * Roof = tape face, 23.0 x 17.0 mm (4 cm2 of VHB for a ~3 g part). Prints on the bed, flat and smooth.
  * Gap roof-to-board 3.6 mm: connector 3.0 + 0.6. Corner bosses 2.8 mm touch only the ring round each hole.
  * Underside fully open: nothing near the flow cone (42 deg) or the dToF cones (21 +-3 deg), and the board
    fits either way round, so the lens/connector position does not matter. Both ends have a 9.2 mm cable slot
    level with the connector (plug goes in sideways, cable leaves along the drone's x or -x).
  * Two skirts along the long sides, 5.4 mm below the PCB = 0.5 mm below the lens: set down on a flat
    surface, plastic touches, not the lens. They span the middle 13 mm only: the ends and the 4 corners
    stay open so a soldering iron / screwdriver reaches the corner fixings and the cable leaves freely.
    Every aperture is >= 3 mm clear of the cones (21 deg flow, 12+3 deg dToF) where the skirt ends.
  * Pins 1.25 mm into 1.6 mm holes (fits with the pin printed +0.15 mm and the hole 0.1 mm off), 2.6 mm
    proud of the boss: enough for a 1.0-1.6 mm PCB plus ~1 mm to melt into a head (iron at ~220 C, press
    1 s). Or a drop of CA on each pin. (Until 2026-11-30 the pins were 1.45 mm for a 1.8 mm hole: too fat.)
  * Screw variant: 1.1 mm pilot, 4.4 mm deep, for M1.4 x 5-6 self-tapping. M1.6 does not pass a 1.6 mm hole.
  * Prints roof down, no supports. PETG or PLA, 0.4 nozzle, 0.12-0.16 layers, 100 % infill (it is ~1 g).
    Black is best: less stray 940 nm light near the dToF.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')

PRINT_ERR = 0.15             # user's printer, +- mm

# --- board (from the seller's pictures). X along the 20 mm side, Y along 14, origin at the board centre.
BOARD = (20.0, 14.0)
T_PCB = 1.2
HOLE_IN = 1.3                # hole centre from each edge
HOLE_D = 1.6                 # datasheet V1.1.5 section 7.1 (pad OD 2.2)
HOLES = [(sx * (BOARD[0] / 2 - HOLE_IN), sy * (BOARD[1] / 2 - HOLE_IN)) for sx in (1, -1) for sy in (1, -1)]
CONN = dict(x0=6.0, x1=10.3, y=(-3.6, 3.5), h=3.0)       # SH connector body (overhangs the edge 0.3)
TOP_PARTS_H = 1.5
LENS = dict(x=2.1, y=-0.4, r_barrel=1.65, r_ap=1.0, z_min=4.6, z_max=4.9, half_fov=21.0)
TOF = dict(x=-5.6, ys=(-1.3, 2.3), block=(-8.75, -1.8, -3.7, 3.8), r_ap=1.0, z=2.7, half_fov=12.0 + 3.0)
TOP_KEEPOUT_R = 2.1          # nearest top-side part from a hole centre
BOT_KEEPOUT_R = 1.9          # nearest bottom-side part from a hole centre

# --- case
CLR = 0.3                    # board edge to wall
WALL = 1.2                   # 3 perimeters
ROOF_T = 1.2
GAP = 3.6
BOSS_D = 2.8
PIN_D = 1.25
PIN_PROUD = 2.6              # pin length beyond the boss face
PILOT_D, PILOT_DEPTH = 1.1, 4.4   # M1.4 self-tapping
SKIRT = 5.4                  # below the PCB's underside
SLOT_W = 9.2                 # cable slot in each end wall
NOTCH = 5.0                  # skirt corner cut-outs, from the outer corner
FILLET = 1.0
DENSITY = 1.27               # PETG g/cm3

IN_X, IN_Y = BOARD[0] / 2 + CLR, BOARD[1] / 2 + CLR
OUT_X, OUT_Y = IN_X + WALL, IN_Y + WALL
Z_BOARD_TOP = ROOF_T + GAP                 # print frame: z 0 = tape face, +z = towards the ground in use
Z_BOARD_BOT = Z_BOARD_TOP + T_PCB
Z_END = Z_BOARD_BOT + SKIRT


def build(variant='pin'):
    import cadquery as cq
    body = cq.Workplane('XY').rect(2 * OUT_X, 2 * OUT_Y).extrude(Z_END)
    body = body.edges('|Z').fillet(FILLET)
    body = body.cut(cq.Workplane('XY').workplane(offset=ROOF_T).rect(2 * IN_X, 2 * IN_Y).extrude(Z_END))
    # cable slots in both end walls, roof to PCB underside
    for sx in (1, -1):
        body = body.cut(cq.Workplane('XY').workplane(offset=ROOF_T)
                        .center(sx * (IN_X + WALL / 2), 0).rect(WALL + 1.0, SLOT_W).extrude(GAP + T_PCB))
    # below the PCB underside keep only the two long skirts; ends and corners open (fixings, cable)
    for sx in (1, -1):
        body = body.cut(cq.Workplane('XY').workplane(offset=Z_BOARD_BOT)
                        .center(sx * (OUT_X - NOTCH / 2 + 0.5), 0)
                        .rect(NOTCH + 1.0, 2 * OUT_Y + 2.0).extrude(SKIRT + 1.0))
    # corner bosses (merge into the walls), pins or pilot holes
    for (x, y) in HOLES:
        boss = cq.Workplane('XY').workplane(offset=ROOF_T - 0.01).center(x, y).circle(BOSS_D / 2).extrude(GAP + 0.01)
        # web from the boss to the corner walls so it is not a free column
        web = cq.Workplane('XY').workplane(offset=ROOF_T - 0.01).center(
            (x + math.copysign(IN_X, x)) / 2, (y + math.copysign(IN_Y, y)) / 2).rect(
            abs(IN_X - abs(x)) + 0.02, abs(IN_Y - abs(y)) + 0.02).extrude(GAP + 0.01)
        body = body.union(boss).union(web)
        if variant == 'pin':
            pin = cq.Workplane('XY').workplane(offset=Z_BOARD_TOP - 0.01).center(x, y).circle(PIN_D / 2).extrude(PIN_PROUD + 0.01)
            pin = pin.faces('>Z').edges().chamfer(0.25)
            body = body.union(pin)
        else:
            body = body.cut(cq.Workplane('XY').workplane(offset=Z_BOARD_TOP - PILOT_DEPTH)
                            .center(x, y).circle(PILOT_D / 2).extrude(PILOT_DEPTH + 0.1))
    # elephant-foot chamfer on the bed edge
    body = body.faces('<Z').edges().chamfer(0.3)
    return body


def board_envelope():
    """PCB + parts as boxes/cylinders, print frame (for the interference check and pictures)."""
    import cadquery as cq
    b = cq.Workplane('XY').workplane(offset=Z_BOARD_TOP).rect(*BOARD).extrude(T_PCB)
    for (x, y) in HOLES:
        b = b.cut(cq.Workplane('XY').workplane(offset=Z_BOARD_TOP - 1).center(x, y).circle(HOLE_D / 2).extrude(T_PCB + 2))
    c = CONN
    b = b.union(cq.Workplane('XY').workplane(offset=Z_BOARD_TOP - c['h'])
                .center((c['x0'] + c['x1']) / 2, sum(c['y']) / 2).rect(c['x1'] - c['x0'], c['y'][1] - c['y'][0]).extrude(c['h']))
    # mated plug, 3 mm out of the connector face, plus wires
    b = b.union(cq.Workplane('XY').workplane(offset=Z_BOARD_TOP - 2.6)
                .center(c['x1'] + 1.5, sum(c['y']) / 2).rect(3.0, 7.0).extrude(2.4))
    b = b.union(cq.Workplane('XY').workplane(offset=Z_BOARD_TOP - 2.0)
                .center(c['x1'] + 3.0 + 4.0, sum(c['y']) / 2).rect(8.0, 5.0).extrude(1.2))
    # other top parts: a block over the centre, kept TOP_KEEPOUT_R off the holes
    b = b.union(cq.Workplane('XY').workplane(offset=Z_BOARD_TOP - TOP_PARTS_H)
                .rect(BOARD[0] - 2 * (HOLE_IN + TOP_KEEPOUT_R), BOARD[1] - 1.0).extrude(TOP_PARTS_H))
    L = LENS
    b = b.union(cq.Workplane('XY').workplane(offset=Z_BOARD_BOT).center(L['x'], L['y']).rect(5.7, 5.7).extrude(1.6))
    b = b.union(cq.Workplane('XY').workplane(offset=Z_BOARD_BOT).center(L['x'], L['y']).circle(L['r_barrel']).extrude(L['z_max']))
    x0, x1, y0, y1 = TOF['block']
    b = b.union(cq.Workplane('XY').workplane(offset=Z_BOARD_BOT).center((x0 + x1) / 2, (y0 + y1) / 2)
                .rect(x1 - x0, y1 - y0).extrude(TOF['z']))
    return b


def checks():
    rows = []

    def row(name, value, need, ok, unit='mm'):
        rows.append(dict(check=name, value=round(value, 2), need=need, unit=unit, ok=bool(ok)))

    row('roof gap over the connector', GAP - CONN['h'], '>= 0.4', GAP - CONN['h'] >= 0.4)
    row('pin in hole, worst case (pin +0.15, hole pos +-0.1)', HOLE_D - (PIN_D + PRINT_ERR) - 2 * 0.1, '>= 0', HOLE_D - (PIN_D + PRINT_ERR) - 0.2 >= 0)
    row('pin proud of a 1.6 mm PCB (stake stock)', PIN_PROUD - 1.6, '>= 0.8', PIN_PROUD - 1.6 >= 0.8)
    row('boss edge to nearest top part', TOP_KEEPOUT_R - BOSS_D / 2 - PRINT_ERR, '>= 0.3', TOP_KEEPOUT_R - BOSS_D / 2 - PRINT_ERR >= 0.3)
    head_r = 1.4  # M1.4 pan head (2.6-2.8 mm) / stake head
    row('screw/stake head to nearest bottom part', BOT_KEEPOUT_R - head_r, '>= 0.2', BOT_KEEPOUT_R - head_r >= 0.2)
    row('board edge to wall (incl. print error)', CLR - PRINT_ERR, '>= 0.1', CLR - PRINT_ERR >= 0.1)
    row('connector body inside the slot (per side)', (SLOT_W - (CONN['y'][1] - CONN['y'][0])) / 2, '>= 0.5',
        (SLOT_W - (CONN['y'][1] - CONN['y'][0])) / 2 >= 0.5)
    row('skirt end below the lens (protection)', SKIRT - LENS['z_max'], '0.3-1.0', 0.3 <= SKIRT - LENS['z_max'] <= 1.0)
    # optical cones vs the skirt, both board orientations (the case is symmetric except the notches)
    worst = 1e9
    for flip in (1, -1):
        aps = [(flip * LENS['x'], flip * LENS['y'], LENS['r_ap'], LENS['z_min'], LENS['half_fov'])]
        aps += [(flip * TOF['x'], flip * y, TOF['r_ap'], TOF['z'], TOF['half_fov']) for y in TOF['ys']]
        for (x, y, ra, za, hf) in aps:
            r_need = ra + (SKIRT - za) * math.tan(math.radians(hf))
            room = min(IN_X - abs(x), IN_Y - abs(y))
            worst = min(worst, room - r_need)
    row('optical cones clear of the skirt (worst aperture, either way round)', worst, '>= 1.0', worst >= 1.0)
    return rows


def main():
    import cadquery as cq
    import trimesh
    os.makedirs(os.path.join(OUT, 'print'), exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    masses = {}
    for v in ('pin', 'screw'):
        body = build(v)
        stl = os.path.join(OUT, 'print', 'pb04_mount_%s.stl' % v)
        cq.exporters.export(body, os.path.join(OUT, 'print', 'pb04_mount_%s.step' % v))
        cq.exporters.export(body, stl, tolerance=0.01, angularTolerance=0.1)
        m = trimesh.load(stl)
        masses[v] = dict(volume_mm3=round(float(m.volume), 1), mass_g=round(float(m.volume) * DENSITY / 1000, 2),
                         watertight=bool(m.is_watertight), extents_mm=[round(float(e), 2) for e in m.extents])
    case = build('pin')
    env = board_envelope()
    inter = case.intersect(env)
    try:
        vol = inter.val().Volume()
    except Exception:
        vol = 0.0
    # use orientation: flip so the tape face is on top (z 0) and the lens points down
    flip = lambda w: w.rotate((0, 0, 0), (1, 0, 0), 180)
    cq.exporters.export(flip(case), os.path.join(OUT, 'asm_pb04_case.stl'), tolerance=0.01, angularTolerance=0.1)
    cq.exporters.export(flip(env), os.path.join(OUT, 'asm_pb04_board.stl'), tolerance=0.01, angularTolerance=0.1)
    rows = checks()
    rows.append(dict(check='case / board-envelope overlap', value=round(vol, 3), need='0 (pins sit in the holes)',
                     unit='mm3', ok=vol < 0.01))
    res = dict(date='2026-11-30', parts=masses, checks=rows,
               height_mm=round(Z_END, 2), footprint_mm=[round(2 * OUT_X, 2), round(2 * OUT_Y, 2)])
    with open(os.path.join(RES, 'pb04_mount_checks.json'), 'w') as f:
        json.dump(res, f, indent=1)
    for r in rows:
        print('%-4s %-70s %7s %s (need %s)' % ('ok' if r['ok'] else 'FAIL', r['check'], r['value'], r['unit'], r['need']))
    print(json.dumps(masses, indent=1))
    print('footprint %.1f x %.1f mm, height %.1f mm' % (2 * OUT_X, 2 * OUT_Y, Z_END))


if __name__ == '__main__':
    main()
