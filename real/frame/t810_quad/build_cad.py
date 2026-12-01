"""Build CAD: clamp halves A/B, both plates with the new holes, and a full assembly.

Outputs (out/): STEP + STL for each part, DXF of each plate (layers: OUTLINE, CUTOUTS,
HOLES_EXISTING, HOLES_NEW, NOTES), assembly STEP and STL.
"""
import os, json
import numpy as np
import cadquery as cq
import shapely.geometry as sg
import design as D
import plates

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)
S0 = D.CLAMP_INNER[0][0]   # part X origin = s 47.5


def clamp_half(mirror=False):
    """One clamp half, plate face at z=0, tube along +X. Part frame X = s - 47.5, Y = l."""
    sgn = -1 if mirror else 1
    (s_a, l_a), (s_b, l_b) = D.CLAMP_INNER
    # plan outline: slanted inner end, taper to the block end
    def w(s):  # half width along the block
        t = (s - S0) / (D.BLOCK_END - S0)
        return D.HALF_W_IN + (D.HALF_W_OUT - D.HALF_W_IN) * t
    pts = [(s_a, -w(s_a)), (D.BLOCK_END, -D.HALF_W_OUT), (D.BLOCK_END, D.HALF_W_OUT), (s_b, w(s_b))]
    pts = [(s - S0, sgn * l) for s, l in pts]
    if mirror:
        pts = pts[::-1]
    block = cq.Workplane('XY').polyline(pts).close().extrude(D.HALF_H)
    block = block.edges('|Z').fillet(2.0)
    if getattr(D, 'WAIST', None):
        # cut the bulk beside the tube between the bolt bosses (both sides), rounded ends
        W = D.WAIST
        for side in (1, -1):
            r = W['r']
            box = sg.box(W['s0'] - S0, side * W['half_w'], W['s1'] - S0, side * 30.0) if side > 0 else \
                sg.box(W['s0'] - S0, -30.0, W['s1'] - S0, -W['half_w'])
            cut = box.buffer(-r).buffer(r, quad_segs=16)
            block = block.cut(cq.Workplane('XY').workplane(offset=-1)
                              .polyline(list(cut.exterior.coords)[:-1]).close().extrude(D.HALF_H + 2))
    zc = D.HALF_H + D.CLAMP_GAP   # tube axis height
    L = D.COLLAR_END - S0
    # collar: half shell around the tube beyond the block
    collar = (cq.Workplane('YZ').workplane(offset=D.BLOCK_END - S0 - 1.0)
              .center(0, zc).circle(D.COLLAR_R).extrude(D.COLLAR_END - D.BLOCK_END + 1.0))
    collar = collar.intersect(cq.Workplane('XY').box(200, 60, D.HALF_H, centered=(True, True, False)))
    # flat bottom (D shape) so the collar sits on the print bed and on the plates: a round
    # underside 0.2 mm above the bed is an unprintable overhang. Sides of the D meet the
    # cylinder at 47 deg, printable without supports.
    flat = (cq.Workplane('XY').center((D.BLOCK_END - 1.0 + D.COLLAR_END) / 2 - S0, 0)
            .rect(D.COLLAR_END - D.BLOCK_END + 1.0, 2 * D.COLLAR_FLAT_HW).extrude(D.HALF_H))
    collar = collar.union(flat)
    part = block.union(collar)
    # tube groove from the stop face outwards, wire hole through the stop wall
    groove = (cq.Workplane('YZ').workplane(offset=D.TUBE_STOP - S0).center(0, zc)
              .circle(D.TUBE_D / 2).extrude(L))
    wire = cq.Workplane('YZ').workplane(offset=-1).center(0, zc).circle(D.WIRE_D / 2).extrude(D.TUBE_STOP - S0 + 2)
    part = part.cut(groove).cut(wire)
    # chamfer the groove mouth at the collar end lightly (tube entry) - skip if it fails
    for b in D.BOLTS:
        x, y = b['s'] - S0, sgn * b['l']
        part = part.cut(cq.Workplane('XY').center(x, y).circle(D.DRILL_CLAMP / 2).extrude(D.HALF_H + 1))
    # letter A/B engraved 0.6 mm into the parting face beside the groove (faces the other half)
    letter = 'B' if mirror else 'A'
    txt = (cq.Workplane('XY').workplane(offset=D.HALF_H - 0.6).center(26.0, sgn * 12.8)
           .text(letter, 6.0, 1.0, combine=False, halign='center', valign='center'))
    part = part.cut(txt)
    return part


def envelope(collar_r=12.3):
    """The v2 clamp's outer shape (block with filleted corners + collar), no groove, holes or
    waist: the design space for the topology-optimised clamp (top_clamp.py / build_topo.py)."""
    (s_a, l_a), (s_b, l_b) = D.CLAMP_INNER
    w = lambda s: D.HALF_W_IN + (D.HALF_W_OUT - D.HALF_W_IN) * (s - S0) / (D.BLOCK_END - S0)
    pts = [(s - S0, l) for s, l in [(s_a, -w(s_a)), (D.BLOCK_END, -D.HALF_W_OUT), (D.BLOCK_END, D.HALF_W_OUT), (s_b, w(s_b))]]
    block = cq.Workplane('XY').polyline(pts).close().extrude(D.HALF_H).edges('|Z').fillet(2.0)
    zc = D.HALF_H + D.CLAMP_GAP
    collar = (cq.Workplane('YZ').workplane(offset=D.BLOCK_END - S0 - 1.0).center(0, zc).circle(collar_r)
              .extrude(D.COLLAR_END - D.BLOCK_END + 1.0))
    collar = collar.intersect(cq.Workplane('XY').box(200, 60, D.HALF_H, centered=(True, True, False)))
    flat = (cq.Workplane('XY').center((D.BLOCK_END - 1.0 + D.COLLAR_END) / 2 - S0, 0)
            .rect(D.COLLAR_END - D.BLOCK_END + 1.0, 2 * D.COLLAR_FLAT_HW).extrude(D.HALF_H))
    return block.union(collar).union(flat)


def _clean(coords, tol=0.02):
    pts = []
    for p in coords:
        if not pts or np.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > tol:
            pts.append((float(p[0]), float(p[1])))
    if np.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= tol:
        pts.pop()
    return pts


def plate_solid(name):
    """Plate from the measured outline, cutouts as polylines, holes as true circles."""
    P = plates.load(name)
    plate = cq.Workplane('XY').polyline(_clean(P['outline'].exterior.coords)).close().extrude(plates.THICK)
    cuts = P['cutouts'].geoms if hasattr(P['cutouts'], 'geoms') else [P['cutouts']]
    tools = []
    for c in cuts:
        tools.append(cq.Workplane('XY').workplane(offset=-0.5)
                     .polyline(_clean(c.exterior.coords)).close().extrude(plates.THICK + 1).val())
    holes = [(h['x'], h['y'], h['d']) for h in P['holes']]
    holes += [(h['x'], h['y'], D.DRILL_PLATE) for h in D.new_holes_xy() if h['new']]
    for x, y, d in holes:
        tools.append(cq.Workplane('XY').workplane(offset=-0.5).center(x, y).circle(d / 2).extrude(plates.THICK + 1).val())
    return plate.cut(cq.Workplane('XY').add(cq.Compound.makeCompound(tools)))


def write_dxf(name, path):
    import ezdxf
    P = plates.load(name)
    doc = ezdxf.new('R2010'); doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    for lay, col in (('OUTLINE', 7), ('CUTOUTS', 3), ('HOLES_EXISTING', 5), ('HOLES_NEW', 1), ('NOTES', 2), ('ARMS', 8)):
        doc.layers.add(lay, color=col)
    msp.add_lwpolyline(list(P['outline'].exterior.coords), close=True, dxfattribs=dict(layer='OUTLINE'))
    cuts = P['cutouts'].geoms if hasattr(P['cutouts'], 'geoms') else [P['cutouts']]
    for c in cuts:
        msp.add_lwpolyline(list(c.exterior.coords), close=True, dxfattribs=dict(layer='CUTOUTS'))
    for h in P['holes']:
        msp.add_circle((h['x'], h['y']), h['d'] / 2, dxfattribs=dict(layer='HOLES_EXISTING'))
    for h in D.new_holes_xy():
        if h['new']:
            msp.add_circle((h['x'], h['y']), D.DRILL_PLATE / 2, dxfattribs=dict(layer='HOLES_NEW'))
            for dx, dy in ((4, 0), (0, 4)):
                msp.add_line((h['x'] - dx, h['y'] - dy), (h['x'] + dx, h['y'] + dy), dxfattribs=dict(layer='HOLES_NEW'))
            msp.add_text(f"({h['x']:.2f}, {h['y']:.2f})", height=1.6,
                         dxfattribs=dict(layer='NOTES')).set_placement((h['x'] + 2.5, h['y'] + 2.5))
    for name_, sx, sy in D.arm_frames():
        a = D.sl_to_xy(50, 0); b = D.sl_to_xy(140, 0)
        msp.add_line((sx * a[0], sy * a[1]), (sx * b[0], sy * b[1]), dxfattribs=dict(layer='ARMS', linetype='DASHED'))
    msp.add_text(f'Tarot TL9604 {name} plate, measured 2026-11-26. Origin = plate centre, +y = 212 mm axis. '
                 f'New holes (layer HOLES_NEW): {D.DRILL_PLATE} mm.', height=2.5,
                 dxfattribs=dict(layer='NOTES')).set_placement((-100, -118))
    doc.saveas(path)


def arm_tube(length=250.0):
    return (cq.Workplane('YZ').circle(D.TUBE_D / 2).circle(D.TUBE_D / 2 - 1.0).extrude(length))


def placed(shape, s_off, z, flip, sx, sy):
    """Place a part (built in arm frame X=s-offset) onto arm (sx, sy)."""
    sh = shape
    if flip:
        sh = sh.rotate((0, 0, 0), (1, 0, 0), 180)
    sh = sh.translate((s_off, 0, z))
    sh = sh.rotate((0, 0, 0), (0, 0, 1), D.THETA)
    if sx < 0:
        sh = sh.mirror('YZ')
    if sy < 0:
        sh = sh.mirror('XZ')
    return sh


if __name__ == '__main__':
    A = clamp_half(False); B = clamp_half(True)
    for nm, part in (('arm_clamp_A', A), ('arm_clamp_B', B)):
        cq.exporters.export(part, os.path.join(OUT, nm + '.step'))
        cq.exporters.export(part, os.path.join(OUT, nm + '.stl'), tolerance=0.02, angularTolerance=0.1)
        bb = part.val().BoundingBox()
        print(nm, 'size %.1f x %.1f x %.1f mm, volume %.1f cm3' % (bb.xlen, bb.ylen, bb.zlen, part.val().Volume() / 1000))
    plates_cq = {}
    for n in ('top', 'bot'):
        p = plate_solid(n); plates_cq[n] = p
        cq.exporters.export(p, os.path.join(OUT, f'plate_{n}_quad.step'))
        cq.exporters.export(p, os.path.join(OUT, f'plate_{n}_quad.stl'), tolerance=0.02, angularTolerance=0.1)
        write_dxf(n, os.path.join(OUT, f'plate_{n}_quad.dxf'))
        print('plate', n, 'volume %.1f cm3 -> %.0f g at 1.55 g/cm3' % (p.val().Volume() / 1000, p.val().Volume() / 1000 * 1.55))
    # assembly: bottom plate at z=0..2, clamps, top plate above
    asm = cq.Assembly(name='t810_quad_core')
    zb = plates.THICK
    asm.add(plates_cq['bot'], name='plate_bottom', color=cq.Color(0.15, 0.15, 0.15))
    asm.add(plates_cq['top'].translate((0, 0, zb + D.PLATE_GAP)), name='plate_top', color=cq.Color(0.2, 0.2, 0.2))
    zc = zb + D.HALF_H + D.CLAMP_GAP
    for name_, sx, sy in D.arm_frames():
        # A below / B above on the first-quadrant arm; the mirror ops in placed() turn them
        # into the physical B/A parts on the mirrored arms (each arm uses one A and one B)
        lower, upper = A, B
        asm.add(placed(lower, S0, zb, False, sx, sy), name=f'clamp_low_{name_}', color=cq.Color(0.9, 0.5, 0.1))
        asm.add(placed(upper, S0, zb + D.PLATE_GAP, True, sx, sy), name=f'clamp_up_{name_}', color=cq.Color(0.95, 0.6, 0.2))
        tube = arm_tube().translate((D.TUBE_STOP, 0, 0))
        tube = tube.rotate((0, 0, 0), (0, 0, 1), D.THETA).translate((0, 0, zc))
        if sx < 0: tube = tube.mirror('YZ')
        if sy < 0: tube = tube.mirror('XZ')
        asm.add(tube, name=f'arm_{name_}', color=cq.Color(0.3, 0.3, 0.35))
    asm.save(os.path.join(OUT, 'assembly.step'))
    cq.exporters.export(asm.toCompound(), os.path.join(OUT, 'assembly.stl'), tolerance=0.05, angularTolerance=0.2)
    json.dump(dict(theta=D.THETA, plate_gap=D.PLATE_GAP, holes=D.new_holes_xy()), open(os.path.join(OUT, 'holes.json'), 'w'), indent=1)
    print('done')
