"""Build the payload mounts and a full model of the drone (mesh CSG with manifold3d).

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadpy:. python3 layout/build_layout.py

Outputs in out/layout/:
  print/*.stl          printable parts, already in print orientation (flat face on the bed)
  asm_*.stl            the same parts in drone coordinates (used by layout_checks.py)
  drone_layout.glb     whole drone, coloured (open in layout/viewer.html, Blender, or any glTF viewer)
  tray_fr4.dxf         FR4 tray: outline, holes, slots, windows (layers)
  tray_template.pdf    1:1 A4 stick-on cutting guide: the 200 x 200 FR4 sheet square, the tray, holes
                       (check the 100 mm / 30 mm bars before cutting)
  --template           rewrite only tray_template.pdf + tray_fr4.dxf (seconds, no CAD build)
  parts.json           volume, mass, count, print notes per part

Every mount uses holes the plates already have: no new holes in the carbon.
Frame: see layout.py (origin plate centre, +y front, z 0 = arm axis).
"""
import os, sys, json
import numpy as np
import shapely.geometry as sg
import shapely.ops as so
from shapely.geometry.polygon import orient
import trimesh
from manifold3d import Manifold as Mf, CrossSection as CS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import layout as L
import design as D
import plates

OUT = os.path.join(ROOT, 'out', 'layout')
PRINT = os.path.join(OUT, 'print')
os.makedirs(PRINT, exist_ok=True)
PETG = 1.27e-3   # g/mm3
FR4 = 1.85e-3
SEG = 48

# ------------------------------------------------------------------ helpers


def box(x0, x1, y0, y1, z0, z1):
    return Mf.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(x, y, z0, z1, r, seg=SEG):
    return Mf.cylinder(z1 - z0, r, r, seg).translate([x, y, z0])


def cyl_dir(p0, p1, r, seg=SEG):
    """Cylinder from p0 to p1."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    v = p1 - p0; h = np.linalg.norm(v); v /= h
    c = Mf.cylinder(h, r, r, seg)
    # rotate z axis onto v
    z = np.array([0, 0, 1.0]); ax = np.cross(z, v); s = np.linalg.norm(ax)
    if s > 1e-9:
        ang = np.arctan2(s, np.dot(z, v)); ax /= s
        R = trimesh.transformations.rotation_matrix(ang, ax)[:3, :3]
    else:
        R = np.eye(3) if v[2] > 0 else np.diag([1, -1, -1.0])
    M = np.hstack([R, p0[:, None]])
    return c.transform(M)


def poly_cs(poly):
    polys = poly.geoms if hasattr(poly, 'geoms') else [poly]
    contours = []
    for p in polys:
        p = orient(p, 1.0)
        contours.append(np.array(p.exterior.coords)[:-1])
        for i in p.interiors:
            contours.append(np.array(i.coords)[:-1])
    return CS(contours)


def extrude(poly, z0, z1):
    return poly_cs(poly).extrude(z1 - z0).translate([0, 0, z0])


def rrect(x0, y0, x1, y1, r):
    return sg.box(x0, y0, x1, y1).buffer(-r, quad_segs=8).buffer(r, quad_segs=8)


def holes_z(pts, d, z0, z1):
    return Mf.batch_boolean([cyl_z(x, y, z0, z1, d / 2, 32) for x, y in pts], OpType_add()) if pts else None


def OpType_add():
    from manifold3d import OpType
    return OpType.Add


def union(parts):
    parts = [p for p in parts if p is not None]
    return Mf.batch_boolean(parts, OpType_add())


def to_tm(m):
    mm = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts), process=True)


def from_tm(t):
    from manifold3d import Mesh
    return Mf(Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def rot_x(m, deg):
    return m.rotate([deg, 0, 0])


BOT = plates.load('bot')
TOP = plates.load('top')
M3 = 3.4
PRINT_ERR = 0.15     # user's printer, +- mm on any printed size
PLATE_ERR = 0.30     # plate hole centres, measured from photos, +- mm
TRAY_ERR = 0.30      # tray holes, hand-drilled from the paper template, +- mm
WALL_HOLE = 4.2      # wall bolt holes (plate flanges and tray feet): radial play at -0.15 printed (0.53) > hole
                     # position error 0.3 + 0.15. 3.4 left 0.13: a 6-bolt side wall could jam. Washer OD 7 covers it

def bar_lattice(segments, bosses, width, boss_r):
    """Union of bars (segments buffered) and round bosses, as a shapely polygon."""
    g = [sg.LineString(s).buffer(width / 2, quad_segs=6) for s in segments]
    g += [sg.Point(p).buffer(boss_r, quad_segs=12) for p in bosses]
    return so.unary_union(g)


def web_windows_xz(x_ranges, z0, z1, y0, y1, r=5):
    """Windows through a web in the x-z plane (web thickness along y)."""
    out = []
    for xa, xb in x_ranges:
        out.append(poly_cs(rrect(xa, z0, xb, z1, r)).extrude(y1 - y0 + 2).rotate([90, 0, 0]).translate([0, y1 + 1, 0]))
    return union(out)


def web_windows_yz(y_ranges, z0, z1, x0, x1, r=5):
    out = []
    for ya, yb in y_ranges:
        out.append(poly_cs(rrect(ya, z0, yb, z1, r)).extrude(x1 - x0 + 2).rotate([90, 0, 90]).translate([x0 - 1, 0, 0]))
    return union(out)


def truss_windows(u0, u1, zb, ztop, verts, w=4.0, r=1.5, min_area=30.0):
    """Windows of a diagonal-braced web, in (u, z) web coordinates.

    The band zb..ztop is what is left between the chords; verts = [(u_centre, width)] are the solid
    verticals (feet, bolt lines, slots). Each bay between verticals gets an X of struts `w` wide. The
    walls print flange-down, so a window's drone-bottom edge is its ceiling on the printer: every window
    is cut back to the 45 deg cone above its lowest point, so no window has a flat ceiling (the bay's
    tray-side triangle becomes a diamond)."""
    vs = sorted(verts)
    edges = [u0] + [e for c, wd in vs for e in (c - wd / 2, c + wd / 2)] + [u1]
    out = []
    for ua, ub in zip(edges[0::2], edges[1::2]):
        if ub - ua < 8.0:
            continue
        bay = sg.box(ua, zb, ub, ztop)
        st = so.unary_union([sg.LineString([(ua, zb), (ub, ztop)]).buffer(w / 2, cap_style=2),
                             sg.LineString([(ua, ztop), (ub, zb)]).buffer(w / 2, cap_style=2)])
        win = bay.difference(st)
        for g in (win.geoms if hasattr(win, 'geoms') else [win]):
            if g.area < min_area:
                continue
            xs, zs = np.array(g.exterior.coords).T
            zmin = zs.min(); low = xs[np.abs(zs - zmin) < 0.5]
            uc = 0.5 * (low.min() + low.max())
            cone = sg.Polygon([(uc, zmin), (uc + 200, zmin + 200), (uc - 200, zmin + 200)])
            g = g.intersection(cone)
            g = g.buffer(-r, join_style=1).buffer(r, join_style=1)
            for h in (g.geoms if hasattr(g, 'geoms') else [g]):
                if h.area >= min_area:
                    out.append(h)
    return out


def cut_xz(polys, y0, y1):
    """Through-cuts of (x, z) polygons in a web lying in the x-z plane (thickness y0..y1)."""
    return union([poly_cs(p).extrude(y1 - y0 + 2).rotate([90, 0, 0]).translate([0, y1 + 1, 0]) for p in polys]) if polys else None


def cut_yz(polys, x0, x1):
    """Through-cuts of (y, z) polygons in a web lying in the y-z plane (thickness x0..x1)."""
    return union([poly_cs(p).extrude(x1 - x0 + 2).rotate([90, 0, 90]).translate([x0 - 1, 0, 0]) for p in polys]) if polys else None


TRUSS = getattr(L, 'WALL_STYLE', 'windows') == 'truss'


# ------------------------------------------------------------------ front wall + D430 cradle


def d430_frame():
    """4x4 transform: camera frame (x right, y optical axis, z up) -> drone frame."""
    p = np.radians(-L.D430_PITCH)
    R = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = L.D430_C
    return T


def front_wall():
    z_pl = L.Z_BOT; t = L.FLANGE_T; zf = z_pl - t; zt = L.Z_TRAY_TOP
    y0, y1 = L.FW_Y
    W = 44.0
    web = box(-W, W, y0, y1, zt, z_pl)
    # top flange: bars joining the 4 plate bolts to the web top
    bolts = L.FW_PLATE_BOLTS
    segs = [((-W + 4, y0 + 2), (W - 4, y0 + 2))]
    segs += [((x, y0 + 2), (x, y)) for x, y in bolts]
    segs += [((-15.9, 98.5), (15.9, 98.5)), ((-25.7, 91.8), (-15.9, 98.5)), ((25.7, 91.8), (15.9, 98.5))]
    fl = bar_lattice(segs, bolts, 7.0, 5.0).intersection(BOT['outline'].buffer(-1.0))
    fl = fl.intersection(sg.box(-60, y0, 60, 120))
    top_fl = extrude(fl, zf, z_pl)
    gus = []
    for x in (-38.0, 38.0):
        tri = poly_cs(sg.Polygon([(y1, zf), (y1 + 9, zf), (y1, zf - 9)]))
        gus.append(tri.extrude(3).rotate([90, 0, 90]).translate([x - 1.5, 0, 0]))
    bot_fl = box(-W, W, y0, 96, zt, zt + t)
    # D430 cradle (camera frame), held off the web by 4 ribs
    hx, hy, hz = L.D430['L'] / 2, L.D430['D'] / 2, L.D430['H'] / 2
    c, tw = 0.3, 2.5
    yb0, yb1 = -hy - c - tw, -hy - c            # back wall
    zlo, zhi = -hz - c - tw, hz + c + tw
    T = d430_frame()
    if TRUSS:   # back wall + 6 mm lips that locate the camera; it is held by its 2 M3 screws (or 2 zip ties
                # through the end slots). The full shelves and lens-guard lips were 11 g
        cr = union([box(-40, 40, yb0, yb1 + 6, zlo, -hz - c), box(-40, 40, yb0, yb1 + 6, hz + c, zhi),
                    box(-40, 40, yb0, yb1, zlo, zhi)])
        for x in (-37.0, 37.0):
            for zz in (-hz + 1.5, hz - 1.5):          # inside the lips: the tie wraps the camera body
                cr = cr - box(x - 1.8, x + 1.8, yb0 - 1, yb1 + 1, zz - 0.9, zz + 0.9)
    else:
        cr = union([
            box(-40, 40, yb0, hy + 3, zlo, -hz - c),                 # bottom shelf + lip
            box(-40, 40, yb0, hy + 3, hz + c, zhi),                  # top shelf + lip
            box(-40, 40, yb0, yb1, zlo, zhi),                        # back wall
            box(-40, 40, hy + 0.5, hy + 3, -hz - c, -hz - c + 2.0),  # front lips (lens guard)
            box(-40, 40, hy + 0.5, hy + 3, hz + c - 2.0, hz + c),
        ])
    cr = cr - union([cyl_dir([x, yb0 - 1, 0], [x, yb1 + 1, 0], (WALL_HOLE if TRUSS else M3) / 2) for x in (-22.5, 22.5)])
    if not TRUSS:
        cr = cr - union([box(-30, 30, yb0 - 1, yb1 + 1, -5, 5)])      # lighten the back wall between the screws
    cr = cr.transform(T[:3, :])
    ribs = []
    for xa in (-34.0, -14.0, 10.0, 30.0):
        pts = []
        for yy in ((yb0 + 1.2,) if TRUSS else (yb0,)):     # truss: 1.2 mm into the back wall (no coplanar seam)
            for zz in (zlo, zhi):
                for xx in (xa, xa + 4.0):
                    pts.append((T @ np.array([xx, yy, zz, 1.0]))[:3])
        pts = np.array(pts)
        zmin, zmax = pts[:, 2].min(), pts[:, 2].max()
        web_pts = np.array([[xx, y1 - 0.5, zz] for xx in (xa, xa + 4.0) for zz in (zmin, zmax)])
        ribs.append(Mf.hull_points(np.vstack([pts, web_pts]).tolist()))
    part = union([web, top_fl, bot_fl, cr] + gus + ribs)
    # screwdriver access to the camera screws, through the web. Stops at the cradle's back face: until
    # 2026-11-30 it ran on through the back wall (yb1 + 1), leaving an 8 mm hole there that the screw head
    # (5.5) and the OD 7 washer fell through. The back wall keeps its 4.2 mm screw hole (WALL_HOLE).
    for x in (-22.5, 22.5):
        a = (T @ np.array([x, yb0 + 0.01, 0, 1.0]))[:3]; b = (T @ np.array([x, yb0 - 40, 0, 1.0]))[:3]
        part = part - cyl_dir(b, a, 4.0)
    part = part - holes_z(bolts, WALL_HOLE, zf - 30, z_pl + 1)
    part = part - holes_z(bolts, 7.0, z_pl - 0.8, z_pl + 1)   # room for a nut flange
    part = part - holes_z(L.FW_TRAY_BOLTS, WALL_HOLE, zt - 1, zt + 5)
    part = part ^ box(-200, 200, y0, 300, -300, z_pl)
    return part


def d430_hanger():
    """Standoff cage: the front wall cut down to what the D430 needs. The 10 standoffs carry the tray, so
    no web down to the tray and no bottom flange: the same 4-bolt flange on the plate, a back plate the
    camera screws to (2 x M3 through the gaps between the ribs, or 2 zip ties through the end slots) and
    4 ribs from the flange down the back plate. Camera pose unchanged (D430_C, D430_PITCH). Print
    flange-down: the back plate then stands D430_PITCH (12 deg) off vertical, ribs vertical, nothing to support."""
    z_pl = L.Z_BOT; t = L.FLANGE_T; zf = z_pl - t
    y0 = L.FW_Y[0]
    bolts = L.FW_PLATE_BOLTS
    segs = [((-36.0, y0 + 2), (36.0, y0 + 2))]
    segs += [((x, y0 + 2), (x, y)) for x, y in bolts]
    segs += [((-15.9, 98.5), (15.9, 98.5)), ((-25.7, 91.8), (-15.9, 98.5)), ((25.7, 91.8), (15.9, 98.5))]
    fl = bar_lattice(segs, bolts, 7.0, 5.0).intersection(BOT['outline'].buffer(-1.0))
    fl = fl.intersection(sg.box(-60, y0 - 2, 60, 120))
    top_fl = extrude(fl, zf, z_pl)
    hx, hy, hz = L.D430['L'] / 2, L.D430['D'] / 2, L.D430['H'] / 2
    c, tw = 0.3, 2.5
    yb0, yb1 = -hy - c - tw, -hy - c
    zlo, zhi = -hz - c - tw, hz + c + tw
    T = d430_frame()
    bp = box(-40, 40, yb0, yb1, zlo, zhi)
    bp = bp - union([cyl_dir([x, yb0 - 1, 0], [x, yb1 + 1, 0], M3 / 2) for x in (-22.5, 22.5)])
    for x in (-37.0, 37.0):                                                    # zip-tie slots above / below the camera
        for zz in (zlo + 1.2, zhi - 1.2):
            bp = bp - box(x - 1.8, x + 1.8, yb0 - 1, yb1 + 1, zz - 0.9, zz + 0.9)
    bp = bp.transform(T[:3, :])
    ribs = []
    for xa in (-34.0, -8.0, 4.0, 30.0):           # clear of the bolt channels at x +-15.9 / +-25.7
        pts = [(T @ np.array([xx, yb0 + 1.2, zz, 1.0]))[:3] for zz in (zlo, zhi) for xx in (xa, xa + 4.0)]   # 1.2 mm into the plate
        pts += [np.array([xx, yy, zf + 0.5]) for xx in (xa, xa + 4.0) for yy in (y0, y0 + 5.0)]
        ribs.append(Mf.hull_points(np.array(pts).tolist()))
    # web from the back plate's top edge straight up to the bottom plate (the 12 deg nose-down tilt leans
    # that edge forward): closes the box (stiffer) and lets the back plate grow from the bed
    # when printed flange-down (no 16-20 mm bridges between the ribs, no slope under 45 deg)
    wp = [(T @ np.array([xx, yy, zz, 1.0]))[:3] for xx in (-40.0, 40.0) for yy in (yb0, yb1) for zz in (zhi - 2.5, zhi)]
    ytop = min(p_[1] for p_ in wp)
    wp += [np.array([xx, yy, z_pl]) for xx in (-40.0, 40.0) for yy in (ytop - 2.5, ytop)]
    web = Mf.hull_points(np.array(wp).tolist())
    part = union([top_fl, bp, web] + ribs)
    part = part - holes_z(bolts, 7.0, zf - 60, zf)            # driver + bolt-head channel from below (fit the hanger
                                                              # first, then the camera)
    part = part - holes_z(bolts, WALL_HOLE, zf - 30, z_pl + 1)
    part = part - holes_z(bolts, 7.0, z_pl - 0.8, z_pl + 1)   # room for a nut flange
    return part ^ box(-200, 200, y0 - 3, 300, -300, z_pl)


# ------------------------------------------------------------------ middle wall


def wedge_foot_y(x, half_len, zt, half_w=7.5, block_h=4.5, web_half=1.5):
    """Foot under a web in the x-z plane: block + 45 deg chamfer up to the web (printable flipped)."""
    blk = box(x - half_len, x + half_len, -half_w, half_w, zt, zt + block_h)
    ch = CS([np.array([[-half_w, 0], [half_w, 0], [web_half, half_w - web_half], [-web_half, half_w - web_half]])])
    ch = ch.extrude(2 * half_len).rotate([90, 0, 90]).translate([x - half_len, 0, zt + block_h])
    return blk + ch


def rib_foot_y(x, half_len, zt, half_w=7.0, block_h=4.5, web_half=1.5, rib=2.4):
    """Light foot under an x-z web: block + one 45 deg rib each end (instead of a solid chamfer)."""
    blk = box(x - half_len, x + half_len, -half_w, half_w, zt, zt + block_h)
    ch = CS([np.array([[-half_w, 0], [half_w, 0], [web_half, half_w - web_half], [-web_half, half_w - web_half]])])
    ribs = [ch.extrude(rib).rotate([90, 0, 90]).translate([xx, 0, zt + block_h])
            for xx in (x - half_len, x + half_len - rib)]
    return union([blk] + ribs)


def rib_foot_x(y, half_len, zt, x_in, x_web, block_h=4.5, rib=2.4):
    """Light foot inboard of a y-z web: block + one 45 deg rib each end."""
    w = x_web - x_in
    blk = box(x_in, x_web, y - half_len, y + half_len, zt, zt + block_h)
    ch = CS([np.array([[x_in, 0], [x_web, 0], [x_web, w]])])
    ribs = [ch.extrude(rib).rotate([90, 0, 0]).translate([0, yy + rib, zt + block_h])
            for yy in (y - half_len, y + half_len - rib)]
    return union([blk] + ribs)


def nut_slot(x, y, z, dir_xy, length=14.0):
    """Side-entry slot for an M3 nut at (x, y, z), open towards dir_xy."""
    d = np.array(dir_xy, float); d /= np.linalg.norm(d)
    s = box(-2.95, 2.95, 0, length, -1.4, 1.4)
    ang = np.degrees(np.arctan2(-d[0], d[1]))
    return s.rotate([0, 0, ang]).translate([x, y, z])


def mid_wall():
    z_pl = L.Z_BOT; t = L.FLANGE_T; zf = z_pl - t; zt = L.Z_TRAY_TOP
    y0, y1 = L.MW_Y
    web = box(-62, 62, y0, y1, zt, z_pl)
    if TRUSS:   # verticals over the 4 feet, the centre zip-tie slots and both ends
        verts = [(x, 12.0) for x, _ in L.MW_TRAY_BOLTS] + [(0.0, 8.0)]
        web = web - cut_xz(truss_windows(-62 + 4, 62 - 4, zt + 5, zf - 5, verts, w=3.6), y0, y1)
    else:
        web = web - web_windows_xz([(-55, -36), (-29, -8), (8, 29), (36, 55)], zt + 11, zf - 6, y0, y1, 5)
    for xt in (-32.5, 0.0, 32.5):        # zip-tie slot pairs
        for zz in (-46.0, -36.0):
            web = web - box(xt - 1.6, xt + 1.6, y0 - 1, y1 + 1, zz - 1.0, zz + 1.0)
    a, b = (57.27, 0.0), (15.9, 34.55)
    segs = [((-a[0], 0), (a[0], 0))]
    for sx in (1, -1):
        for sy in (1, -1):
            segs.append(((sx * a[0], 0), (sx * b[0], sy * b[1])))
    for sy in (1, -1):
        segs.append(((-b[0], sy * b[1]), (b[0], sy * b[1])))
    mw_bolts = L.MW_PLATE_BOLTS
    if TRUSS:   # bolted at its two ends only (the 5.8 mm holes + spacers): the X arms to the centre gold nuts
                # were 8 g; those 4 spacers then take M3 x 8 from below straight through the plate
        mw_bolts = [p for p in L.MW_PLATE_BOLTS if abs(p[0]) > 50]
        segs = [((-a[0], 0), (a[0], 0))]
    fl = bar_lattice(segs, mw_bolts, 8.0, 6.0)
    fl = fl.difference(so.unary_union([sg.Point(p).buffer(7.5) for p in L.CLAMP_NUTS]))
    top_fl = extrude(fl, zf, z_pl)
    feet = [(rib_foot_y if TRUSS else wedge_foot_y)(x, 6.0, zt) for x, _ in L.MW_TRAY_BOLTS]
    part = union([web, top_fl] + feet)
    part = part - holes_z(mw_bolts, WALL_HOLE, zf - 1, z_pl + 1)
    if any(abs(p[0]) < 20 for p in mw_bolts):
        part = part - holes_z([p for p in mw_bolts if abs(p[0]) < 20], 7.0, z_pl - 0.8, z_pl + 1)
    part = part - holes_z(L.MW_TRAY_BOLTS, WALL_HOLE, zt - 1, zt + 12)
    for x, y in L.MW_TRAY_BOLTS:
        part = part - nut_slot(x, y, zt + 3.0, (0, 1))
    return part ^ box(-200, 200, -200, 200, -300, z_pl)


# ------------------------------------------------------------------ side walls


def wedge_foot_x(y, half_len, zt, x_in, x_web, block_h=4.5):
    """Foot inboard of a y-z web (right wall): block from x_in to the web + 45 deg chamfer."""
    w = x_web - x_in
    blk = box(x_in, x_web, y - half_len, y + half_len, zt, zt + block_h)
    ch = CS([np.array([[x_in, 0], [x_web, 0], [x_web, w]])])     # (x, z)
    ch = ch.extrude(2 * half_len).rotate([90, 0, 0]).translate([0, y + half_len, zt + block_h])
    return blk + ch


def side_wall(right=True):
    z_pl = L.Z_BOT; t = L.FLANGE_T; zf = z_pl - t; zt = L.Z_TRAY_TOP
    x0, x1 = L.SW_X
    yr, yf = -92.0, 46.0
    web = box(x0, x1, yr, yf, zt, z_pl)
    if TRUSS:   # verticals over the 4 feet; top chord 9 mm (the rear clamp-nut notch takes 4 of it)
        verts = [(y, 12.0) for _, y in L.SW_TRAY_BOLTS] + [(-56.0, 18.0)]   # + solid under the clamp-nut notch
        web = web - cut_yz(truss_windows(yr + 3.0, yf - 3.0, zt + 5, zf - 5, verts, w=3.6), x0, x1)
    else:
        web = web - web_windows_yz([(-77, -45), (-29, -9), (9, 29)], zt + 11, zf - 6, x0, x1, 5)
    web = web - box(x0 - 1, x1 + 1, -64, -48, zf - 4, z_pl + 1)      # rear clamp-bolt nut (73.19, -56.21)
    for yt in (-37.0, 0.0, 38.0):        # zip-tie slot pairs for cables along the wall
        for zz in (-46.0, -36.0):
            web = web - box(x0 - 1, x1 + 1, yt - 1.6, yt + 1.6, zz - 1.0, zz + 1.0)
    xm = (x0 + x1) / 2
    segs = [((xm, -45), (xm, 45))]
    segs += [((xm, y), (x, y)) for x, y in L.SW_PLATE_BOLTS]
    segs += [((84.6, 25.25), (95.15, 40.85)), ((84.6, -25.25), (95.15, -40.85)),
             ((95.15, 40.85), (100.0, 34.05)), ((95.15, -40.85), (100.0, -34.05))]
    fl = bar_lattice(segs, L.SW_PLATE_BOLTS, 7.0, 5.0).intersection(BOT['outline'].buffer(-0.8))
    side_cut = [c for c in BOT['cutouts'].geoms if c.bounds[0] > 60]
    fl = fl.difference(so.unary_union([c.buffer(0.5) for c in side_cut]).difference(sg.box(x0 - 1, -60, x1 + 1, 60)))
    fl = fl.difference(so.unary_union([sg.Point(p).buffer(7.5) for p in L.CLAMP_NUTS]))
    top_fl = extrude(fl, zf, z_pl)
    gus = []
    for yg in (-25.25, 25.25):
        tri = poly_cs(sg.Polygon([(x1 - 0.6, zf), (x1 + 6, zf), (x1 - 0.6, zf - 8)]))   # 0.6 into the web: no coplanar seam
        gus.append(tri.extrude(3).rotate([90, 0, 0]).translate([0, yg + 1.5 + 5, 0]))
    feet = [rib_foot_x(y, 6.0, zt, x0 - 13.0, x0) if TRUSS else wedge_foot_x(y, 6.0, zt, x0 - 13.0, x0)
            for x, y in L.SW_TRAY_BOLTS]
    if getattr(L, 'SW_REAR_GUSSET', False):
        # wall in the x-z plane at the rear end, x 52 .. web, full height, with a window; clear of the
        # Jetson's rear plugs (x +-50) and of the rear foot's nut slot
        g = box(52.0, x0, yr, yr + 3.0, zt, z_pl)
        g = g - poly_cs(rrect(57.0, zt + 12, x0 - 5.0, zf - 8, 4)).extrude(5).rotate([90, 0, 0]).translate([0, yr + 4, 0])
        feet.append(g)
    part = union([web, top_fl] + gus + feet)
    part = part - holes_z(L.SW_PLATE_BOLTS, WALL_HOLE, zf - 1, z_pl + 1)
    part = part - holes_z(L.SW_TRAY_BOLTS, WALL_HOLE, zt - 1, zt + 14)
    for x, y in L.SW_TRAY_BOLTS:
        part = part - nut_slot(x, y, zt + 3.0, (-1, 0))
    part = part ^ box(-300, 300, -300, 300, -300, z_pl)
    if not right:
        part = part.mirror([1, 0, 0])
    return part


# ------------------------------------------------------------------ tray (FR4)


def tray_geometry(batt_y):
    x0, x1 = L.TRAY_X; y0, y1 = L.TRAY_Y; ch = L.TRAY_CHAMFER
    outline = sg.Polygon([(x0 + ch, y0), (x1 - ch, y0), (x1, y0 + ch), (x1, y1 - ch), (x1 - ch, y1),
                          (x0 + ch, y1), (x0, y1 - ch), (x0, y0 + ch)])
    SO = L.CAGE_MOUNT == 'standoffs'
    if SO:      # ears out to the lobe standoffs, rounded at the tip, filleted into the edge
        E = L.TRAY_EAR; ears = []
        for ex, ey in L.TRAY_EARS:
            sx = np.sign(ex); xo = abs(ex) + E['past']
            e = rrect(x1 - 6, ey - E['half_w'], xo, ey + E['half_w'], E['r'])
            ears.append(sg.Polygon([(sx * x_, y_) for x_, y_ in e.exterior.coords]) if sx < 0 else e)
        outline = so.unary_union([outline] + ears).buffer(3, quad_segs=8).buffer(-3, quad_segs=8)
        outline = sg.Polygon(outline.exterior)
        bolts = [] if L.D430_HANGER else [('wall', p) for p in L.FW_TRAY_BOLTS]
        bolts += [('standoff', p) for p, _ in L.CAGE_STANDOFFS]
    else:
        bolts = [('wall', p) for p in L.FW_TRAY_BOLTS + L.MW_TRAY_BOLTS]
        bolts += [('wall', (sx * x, y)) for x, y in L.SW_TRAY_BOLTS for sx in (1, -1)]
    jx, jy = L.JET_HOLES; jc = L.JET_C
    jet = [(sx * jx / 2, jc[1] + sy * jy / 2) for sx in (1, -1) for sy in (1, -1)]
    bolts += [('jetson', p) for p in jet]
    bolts += [('ups_frame', p) for p in L.UPS_FRAME_TABS]
    if L.TRAY_STIFFENER == 'angle':
        bolts += [('angle', p) for p in L.ANGLE_BOLTS if SO or abs(p[0]) < 60]   # walls: outer two = side-wall feet
    slots = []
    for sx in (1, -1):
        slots.append(('ups_strap', rrect(sx * L.UPS_STRAP_X - 1.5, L.UPS_C[1] - 11, sx * L.UPS_STRAP_X + 1.5,
                                         L.UPS_C[1] + 11, 1.4)))
        for dy in (-L.BATT_STRAP_DY, L.BATT_STRAP_DY):
            xc = sx * L.BATT_SLOT_X
            slots.append(('batt_strap', rrect(xc - 1.5, batt_y + dy - 11, xc + 1.5, batt_y + dy + 11, 1.4)))
    # hand-placed windows (dremel), each checked below to keep >= 4 mm of FR4 round every hole,
    # slot and wall foot
    W = [(-22, -80, 22, -14), (34, -72, 58, -28), (-58, -72, -34, -28),        # under the Jetson
         (-22, 14, 22, 80), (34, 14, 46, 80), (-46, 14, -34, 80)]            # under the UPS
    W += ([(61, 38, 70, 62), (-70, 38, -61, 62), (56, -72, 65, -48), (-65, -72, -56, -48)] if SO else
          [(59, 48, 69, 78), (-69, 48, -59, 78), (59, -72, 69, -48), (-69, -72, -59, -48)])
    feats = [sg.Point(p).buffer(M3 / 2) for _, p in bolts] + [s_ for _, s_ in slots]
    if SO:      # the standoff's hex face and the washer under the bolt head (OD 7) need solid FR4
        feats += [sg.Point(p).buffer(3.5) for p, _ in L.CAGE_STANDOFFS]
    else:
        feats += [sg.box(x - 8, -10, x + 8, 10) for x, _ in L.MW_TRAY_BOLTS]
        feats += [sg.box(sx * 63 if sx > 0 else -80, y - 7, 80 if sx > 0 else sx * 63, y + 7) for _, y in L.SW_TRAY_BOLTS for sx in (1, -1)]
    feats += [sg.box(-60, 84, 60, 300)]
    feats = so.unary_union(feats)
    wins = []
    for x0_, y0_, x1_, y1_ in W:
        w = rrect(x0_, y0_, x1_, y1_, 4)
        gap = w.distance(feats); edge = w.distance(outline.exterior)
        assert gap >= 3.9 and edge >= 6.9 and outline.contains(w), (x0_, y0_, gap, edge)
        wins.append(w)
    return outline, bolts, slots, wins


def rear_angle():
    """Aluminium angle 15 x 15 x 1.5 under the tray's free rear edge (bought, cut to length)."""
    A = L.ANGLE; zb = L.Z_TRAY_BOT; y0 = A['y_edge']; h = A['L'] / 2
    m = box(-h, h, y0, y0 + A['leg'], zb - A['t'], zb) + box(-h, h, y0, y0 + A['t'], zb - A['leg'], zb)
    return m - holes_z(L.ANGLE_BOLTS, M3, zb - 5, zb + 1)


def tray(batt_y):
    outline, bolts, slots, wins = tray_geometry(batt_y)
    poly = outline
    for _, p in bolts:
        poly = poly.difference(sg.Point(p).buffer(M3 / 2, quad_segs=16))
    for _, s in slots:
        poly = poly.difference(s)
    for w in wins:
        poly = poly.difference(w)
    return extrude(poly, L.Z_TRAY_BOT, L.Z_TRAY_TOP), (outline, bolts, slots, wins, poly)


def write_tray_dxf(geo, path, batt_y):
    import ezdxf
    outline, bolts, slots, wins, poly = geo
    doc = ezdxf.new('R2010'); doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    for lay, col in (('OUTLINE', 7), ('HOLES_M3', 1), ('SLOTS', 3), ('WINDOWS', 5), ('NOTES', 2)):
        doc.layers.add(lay, color=col)
    msp.add_lwpolyline(list(outline.exterior.coords), close=True, dxfattribs=dict(layer='OUTLINE'))
    for _, p in bolts:
        msp.add_circle(p, M3 / 2, dxfattribs=dict(layer='HOLES_M3'))
    for _, s in slots:
        msp.add_lwpolyline(list(s.exterior.coords), close=True, dxfattribs=dict(layer='SLOTS'))
    for w in wins:
        msp.add_lwpolyline(list(w.exterior.coords), close=True, dxfattribs=dict(layer='WINDOWS'))
    msp.add_text(('Tray (standoff cage): ' if L.CAGE_MOUNT == 'standoffs' else '') + 'Tray: 2 x FR4 2 mm glued, drone frame: +y = front. Battery centre y %.0f' % batt_y, height=3,
                 dxfattribs=dict(layer='NOTES')).set_placement((L.TRAY_X[0], L.TRAY_Y[0] - 8))
    doc.saveas(path)


SHEET = 200.0      # the FR4 sheets on hand are 200 x 200 mm


def write_tray_pdf(geo, path, batt_y):
    """1:1 A4 cutting guide: glue the page to one 200 x 200 FR4 sheet, cut and drill through the paper.

    The page shows the 200 mm sheet square so the paper lines up with the sheet edges: the tray
    (183 x 196 mm) leaves only 2 mm to the front and rear sheet edges. The tray and every hole are
    mirror-symmetric in x, so the page works face up or face down. Two scale bars (x and y) because
    printers can scale the two axes differently.
    """
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outline, bolts, slots, wins, poly = geo
    W, H = 210.0, 297.0
    cx = W / 2; sy0 = 55.0; cy = sy0 + SHEET / 2               # sheet square x 5..205, y 55..255 on the page
    ty = (L.TRAY_Y[0] + L.TRAY_Y[1]) / 2                       # tray centred on the sheet
    tp = lambda x, y: (cx + x, cy + y - ty)
    def xy(g):
        x, y = g.exterior.xy
        return [cx + v for v in x], [cy + v - ty for v in y]
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off'); ax.set_aspect('equal')
    # sheet square + corner marks
    s0x, s1x, s0y, s1y = cx - SHEET / 2, cx + SHEET / 2, sy0, sy0 + SHEET
    ax.add_patch(plt.Rectangle((s0x, s0y), SHEET, SHEET, fill=False, ls=(0, (4, 2)), lw=0.5, color='0.45'))
    for x, dx in ((s0x, 1), (s1x, -1)):
        for y, dy in ((s0y, 1), (s1y, -1)):
            ax.plot([x, x + dx * 12], [y, y], 'k-', lw=1.2); ax.plot([x, x], [y, y + dy * 12], 'k-', lw=1.2)
    ax.text(cx, s1y + 1.2, 'FR4 sheet edge (200 x 200 mm): put the paper on the sheet with this grey square on the sheet edges',
            ha='center', va='bottom', fontsize=5.5, color='0.35')
    # tray outline: the cut line
    x, y = xy(outline); ax.plot(x, y, 'k-', lw=0.9)
    # optional windows
    for w in wins:
        x, y = xy(w)
        ax.fill(x, y, facecolor='none', edgecolor='#3060c0', hatch='///', lw=0.5, ls=(0, (3, 1.5)))
    # strap slots: drill 3 mm at each end, cut between
    for nm, sl in slots:
        x, y = xy(sl); ax.fill(x, y, facecolor='0.88', edgecolor='#108020', lw=0.6)
        bx0, by0, bx1, by1 = sl.bounds; mx = (bx0 + bx1) / 2
        for yy in (by0 + 1.5, by1 - 1.5):
            px, py = tp(mx, yy); ax.plot([px - 2.5, px + 2.5], [py, py], color='#108020', lw=0.3)
    # holes: circle 3.2 + long crosshair + centre dot for the punch
    colors = {'wall': '#d01010', 'standoff': '#1030d0', 'jetson': '#b000b0', 'ups_frame': '#008c9c', 'angle': 'k'}
    for nm, (bx, by) in bolts:
        px, py = tp(bx, by); c = colors[nm]
        ax.add_patch(plt.Circle((px, py), M3 / 2, fill=False, color=c, lw=0.6))
        ax.plot([px - 4.5, px + 4.5], [py, py], color=c, lw=0.3); ax.plot([px, px], [py - 4.5, py + 4.5], color=c, lw=0.3)
        ax.add_patch(plt.Circle((px, py), 0.25, color=c, lw=0))
    # orientation, faint component outlines
    bw, bl = L.BATT['W'], L.BATT['L']
    ax.add_patch(plt.Rectangle(tp(-L.JET['L'] / 2, L.JET_C[1] - L.JET['W'] / 2), L.JET['L'], L.JET['W'], fill=False, ls=':', lw=0.3, color='#b000b0'))
    ax.add_patch(plt.Rectangle(tp(-L.UPS['L'] / 2, L.UPS_C[1] - L.UPS['W'] / 2), L.UPS['L'], L.UPS['W'], fill=False, ls=':', lw=0.3, color='#008c9c'))
    for fx in (-18, 18):     # between the front-wall bolts, the only clear strip near the front edge
        ax.text(*tp(fx, 92), u'\u25b2 FRONT', ha='center', va='center', fontsize=5.5)
    ax.text(*tp(0, L.JET_C[1] + 3), 'Jetson', ha='center', fontsize=6, color='#b000b0')
    ax.text(*tp(0, L.UPS_C[1] + 3), 'UPS', ha='center', fontsize=6, color='#008c9c')
    # header
    head = ('FR4 TRAY - 2 sheets taped together, cut as one, then epoxied (4 mm)' if L.TRAY_STIFFENER == 'laminate'
            else 'FR4 TRAY - one 2 mm sheet, 200 x 200 mm')
    ax.text(8, H - 8, head + '   |   1:1, print at 100 % ("actual size", no "fit to page")', fontsize=8, weight='bold', va='top')
    ax.text(8, H - 14, '\n'.join([
        '1. Check scale: the bars below are 100 mm and 30 mm, the grey square 200 mm each way. Off by more than 1 mm: reprint.',
        '2. Trim the paper on the grey square, glue it to the sheet (glue stick or spray), edges on the sheet edges. Clear tape on top stops tearing.',
        '3. Centre-punch every hole dot, drill 3.2 mm (pilot 1.5 mm first). Slots: drill 3 mm at both ends (green ticks), cut between, file.',
        '4. Cut just outside the thick black line (dremel cut-off wheel or hacksaw), then file/sand to the line.',
        '5. Windows (hatched) are optional, saves 42 g: drill 8 mm in each round corner, cut the straight sides between.',
        'Symmetric left/right: the page works face up or face down. FR4 dust is glass fibre - cut wet or outdoors, wear a mask.']),
        fontsize=5.6, va='top', linespacing=1.45)
    # legend + scale bars below the sheet
    ly = sy0 - 7
    nw = sum(1 for k, _ in bolts if k == 'wall'); ns = sum(1 for k, _ in bolts if k == 'standoff')
    items = ([('wall', 'front wall M3 x10 + nyloc (%d)' % nw)] if nw else []) + \
            ([('standoff', 'standoffs M3 x8 + washer (%d)' % ns)] if ns else []) + [
             ('jetson', 'Jetson (4)'), ('ups_frame', 'UPS frame (4)')] + \
            ([('angle', 'aluminium angle, under the rear edge (4)')] if L.TRAY_STIFFENER == 'angle' else [])
    for i, (k, t) in enumerate(items):
        x0 = 10 + (i % 3) * 66; y0 = ly - (i // 3) * 5
        ax.add_patch(plt.Circle((x0, y0), M3 / 2, fill=False, color=colors[k], lw=0.6))
        ax.text(x0 + 3.5, y0, t, fontsize=5.5, va='center', color=colors[k])
    ax.text(10 + 2 * 66 - 1.6, ly - 5, 'all holes 3.2 mm', fontsize=5.5, va='center', weight='bold')
    yb = 18.0
    ax.plot([20, 120], [yb, yb], 'k-', lw=1.0)
    for xx in (20, 120): ax.plot([xx, xx], [yb - 2.5, yb + 2.5], 'k-', lw=1.0)
    for xx in range(30, 120, 10): ax.plot([xx, xx], [yb, yb + 1.2], 'k-', lw=0.4)
    ax.text(70, yb - 3, '100 mm', ha='center', va='top', fontsize=7)
    xb = 150.0
    ax.plot([xb, xb], [6, 36], 'k-', lw=1.0)
    for yy in (6, 36): ax.plot([xb - 2.5, xb + 2.5], [yy, yy], 'k-', lw=1.0)
    ax.text(xb + 3, 21, '30 mm', va='center', fontsize=7)
    ax.text(W - 8, 6, 'real/frame/t810_quad/layout/build_layout.py, battery centre y %.0f' % batt_y, ha='right', fontsize=4.5, color='0.5')
    fig.savefig(path); plt.close(fig)


def cage_standoffs():
    """The bought aluminium hex standoffs + their plate-side washers (model only)."""
    S = L.CAGE_STANDOFF; zt = L.Z_TRAY_TOP; zp = L.Z_BOT
    out = []
    for (x, y), kind in L.CAGE_STANDOFFS:
        hx = Mf.cylinder(S['L'], S['af'] / np.sqrt(3), S['af'] / np.sqrt(3), 6).rotate([0, 0, 30]).translate([x, y, zt])
        wsh = cyl_z(x, y, zp - S['washer'], zp, 3.5, 24)
        out.append(hx + wsh)
    return union(out)


# ------------------------------------------------------------------ top: lidar mast, GPS pedestal
# Since 2026-11-29 in top_mounts.py (the user's measured lidar + the BLITZ M10 GPS); imported in main().


# ------------------------------------------------------------------ UPS frame


def ups_frame():
    zt = L.Z_TRAY_TOP
    cx, cy = L.UPS_C
    ox, oy = L.UPS['L'] / 2 + 1.0, L.UPS['W'] / 2 + 1.0
    ring = rrect(cx - ox - 2, cy - oy - 2, cx + ox + 2, cy + oy + 2, 2).difference(rrect(cx - ox, cy - oy, cx + ox, cy + oy, 1))
    tabs = so.unary_union([rrect(x - 6 if x > 0 else x - 6, y - 5, x + 6, y + 5, 2) for x, y in L.UPS_FRAME_TABS])
    part = extrude(ring, zt, zt + 10.0) + extrude(tabs.difference(rrect(cx - ox, cy - oy, cx + ox, cy + oy, 1)), zt, zt + 3.0)
    part = part - holes_z(L.UPS_FRAME_TABS, M3, zt - 1, zt + 5)
    # strap passes over the UPS: notch the ring where the strap runs
    part = part - box(cx - 60, cx + 60, cy - 11.5, cy + 11.5, zt + 3, zt + 11)
    return part


# ------------------------------------------------------------------ splayed leg joint (lower half)


def leg_joint_splay(splay=L.LEG_SPLAY):
    """Lower half of the leg clamp, same bolt pattern and groove as the user's khopnoichan, socket
    tilted `splay` deg towards +x (= outward along the arm). Print frame = the user's STL frame:
    parting face at z 0.25, groove axis along x at z 0 (opening to the bed), socket up."""
    a = np.radians(splay)
    fl = box(-21, 21, -16.2, 16.2, 0.25, 8.5)
    fl = fl - union([box(sx * 21 - 4, sx * 21 + 4, -9, 9, 4.5, 9) for sx in (1, -1)])   # thin the flange ends between bolts
    groove_top = 8.1
    ax_ = np.array([np.sin(a), 0, np.cos(a)])
    p0 = np.array([0, 0, groove_top])
    floor_t, depth, r_in, r_out = 3.0, 25.0, 8.75, 12.5   # OD 25: landing moment (foot 52 mm out) across the layers
    L_total = floor_t + depth
    boss = cyl_dir(p0 - 6 * ax_, p0 + L_total * ax_, r_out, 64)
    gus = []
    for ang in (0, 90, 180, 270):       # 4 ribs from the boss to the flange
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0.0])
        n = np.array([-d[1], d[0], 0.0]) * 1.5
        base_out = d * (16.0 if ang in (90, 270) else 18.0)
        top = p0 + 12 * ax_ + d * r_out * 0.9
        pts = [p + q for p in (np.array([0, 0, 8.5]) + d * 8, np.array([0, 0, 8.5]) + base_out, top) for q in (n, -n)]
        gus.append(Mf.hull_points([list(p) for p in pts]))
    part = union([fl, boss] + gus)
    part = part - cyl_dir(p0 + floor_t * ax_, p0 + (L_total + 1) * ax_, r_in, 64)
    part = part - cyl_dir([-30, 0, 0], [30, 0, 0], 8.1, 96)                  # arm groove (tube 16 mm)
    part = part - holes_z([(sx * 14.8, sy * 12.2) for sx in (1, -1) for sy in (1, -1)], M3, -1, 40)
    part = part - holes_z([(sx * 14.8, sy * 12.2) for sx in (1, -1) for sy in (1, -1)], 7.0, 8.5, 40)   # washer / nut room
    arr = CS([np.array([[15.5, -3.0], [20.0, 0.0], [15.5, 3.0]])]).extrude(1.0).translate([0, 0, 7.6])
    part = part - arr
    part = part ^ box(-100, 100, -100, 100, 0.25, 100)
    return part


# ------------------------------------------------------------------ frame pieces for the model


def place_clamp(tm, flip, s_off, z, sx, sy):
    t = tm.copy()
    if flip:
        t.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    t.apply_translation([s_off, 0, z])
    t.apply_transform(trimesh.transformations.rotation_matrix(np.radians(D.THETA), [0, 0, 1]))
    if sx < 0:
        t.apply_transform(np.diag([-1, 1, 1, 1.0]))
    if sy < 0:
        t.apply_transform(np.diag([1, -1, 1, 1.0]))
    if (sx < 0) != (sy < 0):
        t.invert()
    return t


def place_leg_joint(tm, sx, sy):
    """Joint part (user frame: groove along x at z 0) -> arm (sx, sy) at s = LEG_S, flipped so the
    socket points down."""
    t = tm.copy()
    t.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    t.apply_translation([L.LEG_S, 0, 0])
    t.apply_transform(trimesh.transformations.rotation_matrix(np.radians(45), [0, 0, 1]))
    if sx < 0:
        t.apply_transform(np.diag([-1, 1, 1, 1.0]))
    if sy < 0:
        t.apply_transform(np.diag([1, -1, 1, 1.0]))
    if (sx < 0) != (sy < 0):
        t.invert()
    return t


COL = {
    'carbon': (40, 40, 44, 255), 'petg': (214, 168, 110, 255), 'petg_dark': (150, 110, 70, 255),
    'fr4': (205, 190, 120, 255), 'jetson': (60, 120, 60, 255), 'ups': (40, 90, 170, 255),
    'battery': (220, 200, 40, 255), 'd430': (150, 150, 155, 255), 'lidar': (30, 30, 30, 255),
    'gps': (30, 60, 120, 255), 'motor': (170, 40, 40, 255), 'prop': (220, 220, 220, 90), 'pcb': (20, 90, 40, 255),
    'alu': (190, 190, 195, 255), 'rubber': (20, 20, 20, 255), 'clamp': (214, 168, 110, 255), 'cap': (190, 140, 90, 255),
}


def colored(tm, col):
    tm = tm.copy(); tm.visual = trimesh.visual.ColorVisuals(tm, face_colors=np.tile(np.array(COL[col], np.uint8), (len(tm.faces), 1)))
    return tm


def main():
    batt_y = L.BATT_Y
    chk = os.path.join(ROOT, 'results', 'layout_checks.json')
    if os.path.exists(chk):
        batt_y = json.load(open(chk)).get('batt_y_mm', batt_y)
    parts = {}
    # (name, manifold in drone coords, print transform, count, material, notes)
    SO = L.CAGE_MOUNT == 'standoffs'
    HANG = SO and L.D430_HANGER
    fw = d430_hanger() if HANG else front_wall()
    if not SO:
        mw = mid_wall(); swr = side_wall(True); swl = side_wall(False)
    tr, tgeo = tray(batt_y)
    import top_mounts as TM
    mast = TM.lidar_mast(); gpsp = TM.gps_pedestal(); upsf = ups_frame(); lj = leg_joint_splay()
    defs = [
        ('d430_hanger', fw, 'flip', 1, 'PETG', 'flange on the bed (upside down): ribs and back plate grow up, no supports. '
                                               '4 walls, 40 % gyroid') if HANG else
        ('front_wall', fw, 'y_up', 1, 'PETG', 'web face (y=86) on the bed; D430 cradle and flanges grow up. 4 walls, 30 % gyroid'),
        ('lidar_mast', mast, 'none', 1, 'PETG', 'base on the bed, no supports; 4 walls, 30 %. 4 x M3 x 10 into the centre '
                                                'spacers; ears: M3 bolt + nut slid into each pad (top_mounts.py)'),
        ('gps_pedestal', gpsp, 'none', 1, 'PETG', 'base on the bed, no supports; 4 walls, 30 %. 2 x M3 x 8 from below into '
                                                  'nuts pressed into the base'),
        ('ups_frame', upsf, 'none', 1, 'PETG', 'flat'),
        ('leg_joint_splay12', lj, 'none', 4, 'PETG', 'same orientation as your khopnoichan (groove arch on the bed); '
                                                     '6 walls / solid; arrow points to the motor'),
        ('tray', tr, 'none', 1, 'FR4 2 x 2 mm' if L.TRAY_STIFFENER == 'laminate' else 'FR4 2 mm',
         'both 200 x 200 sheets, stacked and cut together with tray_template.pdf, then glued' if L.TRAY_STIFFENER == 'laminate'
         else 'one 200 x 200 sheet, tray_template.pdf'),
    ]
    if not SO:
        defs[1:1] = [('mid_wall', mw, 'flip', 1, 'PETG', 'top flange on the bed (upside down); 4 walls, 30 % gyroid'),
                     ('side_wall_R', swr, 'flip', 1, 'PETG', 'top flange on the bed; right side (+x)'),
                     ('side_wall_L', swl, 'flip', 1, 'PETG', 'top flange on the bed; left side (-x), mirror of R')]
    else:       # drop the walls' stale outputs so the checks and the viewer don't pick them up
        for nm in ('mid_wall', 'side_wall_R', 'side_wall_L') + (('front_wall',) if HANG else ()):
            for f in (os.path.join(OUT, 'asm_' + nm + '.stl'), os.path.join(PRINT, nm + '.stl')):
                if os.path.exists(f):
                    os.remove(f)
    # outputs of the other cage option, so the checks and the viewer don't pick them up
    stale = ('mid_wall', 'side_wall_R', 'side_wall_L') + (('front_wall',) if HANG else ()) if SO else ('cage_standoffs', 'd430_hanger')
    for nm in stale:
        for f in (os.path.join(OUT, 'asm_' + nm + '.stl'), os.path.join(PRINT, nm + '.stl')):
            if os.path.exists(f):
                os.remove(f)
    if L.TRAY_STIFFENER == 'angle':
        defs.append(('rear_angle', rear_angle(), 'none', 1, 'aluminium', '15 x 15 x 1.5 angle, cut to %.0f mm, 4 holes' % L.ANGLE['L']))
    if SO:
        defs.append(('cage_standoffs', cage_standoffs(), 'none', 1, 'aluminium',
                     '%d x M3 hex standoff 50 mm, bought' % len(L.CAGE_STANDOFFS)))
    info = {}
    asm = {}
    for name, m, how, n, mat, note in defs:
        tm = TM.to_tm(m) if name in ('lidar_mast', 'gps_pedestal') else to_tm(m)   # no vertex merge: keeps them watertight
        dens = FR4 if mat.startswith('FR4') else (2.7e-3 if mat == 'aluminium' else PETG)
        vol = m.volume() / 1000.0
        if name == 'cage_standoffs':     # model hexes are solid; the real ones have a 2.5 mm bore
            vol = len(L.CAGE_STANDOFFS) * L.CAGE_STANDOFF['mass_g'] / 2.7
        info[name] = dict(volume_cm3=round(vol, 1), mass_g=round(vol * 1000 * dens * n, 1), count=n, material=mat, print=note,
                          watertight=bool(tm.is_watertight), size_mm=np.round(tm.extents, 1).tolist())
        if name != 'leg_joint_splay12':
            tm.export(os.path.join(OUT, 'asm_' + name + '.stl')); asm[name] = tm
        if name in ('tray', 'rear_angle', 'cage_standoffs'):
            continue
        pt = tm.copy()
        if how == 'y_up':
            pt.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        elif how == 'flip':
            pt.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
        pt.apply_translation([-pt.bounds[0][0], -pt.bounds[0][1], -pt.bounds[0][2]])
        pt.export(os.path.join(PRINT, name + '.stl'))
    write_tray_dxf(tgeo, os.path.join(OUT, 'tray_fr4.dxf'), batt_y)
    write_tray_pdf(tgeo, os.path.join(OUT, 'tray_template.pdf'), batt_y)
    to_tm(tr).export(os.path.join(PRINT, 'tray_fr4_reference.stl'))
    # masses for layout.py
    pm = dict(front_wall=info['d430_hanger' if HANG else 'front_wall']['mass_g'], mid_wall=info.get('mid_wall', {}).get('mass_g', 0.0),
              side_wall=round((info.get('side_wall_R', {}).get('mass_g', 0) + info.get('side_wall_L', {}).get('mass_g', 0)) / 2, 1),
              tray=info['tray']['mass_g'], lidar_mast=info['lidar_mast']['mass_g'],
              gps_pedestal=info['gps_pedestal']['mass_g'], ups_stops=info['ups_frame']['mass_g'],
              rear_angle=info.get('rear_angle', {}).get('mass_g', 0.0))
    info['_part_mass_for_layout'] = pm
    json.dump(info, open(os.path.join(OUT, 'parts.json'), 'w'), indent=1)
    for k, v in info.items():
        if not k.startswith('_'):
            print('%-20s %6.1f cm3  %6.1f g  x%d  %s  watertight %s' % (k, v['volume_cm3'], v['mass_g'], v['count'], v['size_mm'], v['watertight']))
    build_model(asm, lj, batt_y)
    package(info)


def package(info):
    """out/layout/drone_layout_print.zip: printable STLs, tray template + DXF, README."""
    import zipfile
    lines = ['T810 quad payload layout - print package (generated by layout/build_layout.py)', '',
             'Full instructions: docs/drone-layout.md in the repo. PETG, 0.2 mm layers.', '',
             'Part                  qty  mass   how to print']
    for k, v in info.items():
        if k.startswith('_') or k in ('tray', 'cage_standoffs'):
            continue
        lines.append('%-21s %3d  %4.0f g  %s' % (k, v['count'], v['mass_g'] / v['count'], v['print']))
    if L.TRAY_STIFFENER == 'laminate':
        lines += ['', 'Tray: both FR4 2 mm sheets, taped together, cut and drilled as one with tray_template.pdf (100 %%, check the',
                  '100 mm bar) or tray_fr4.dxf, then glued with epoxy (clamp flat, 24 h). %.0f g for the pair.' % info['tray']['mass_g']]
    elif L.TRAY_STIFFENER == 'none':
        lines += ['', 'Tray: one FR4 2 mm sheet, tray_template.pdf (100 %%, check the 100 mm bar) or tray_fr4.dxf. %.0f g.'
                  % info['tray']['mass_g'],
                  'Nothing under the rear edge: the truss walls + plate spacers keep the cage above 189 Hz (cage_fea.py).']
    else:
        lines += ['', 'Tray: one FR4 2 mm sheet, tray_template.pdf (100 %%, check the 100 mm bar) or tray_fr4.dxf. %.0f g.'
                  % info['tray']['mass_g'],
                  'Rear angle: aluminium 15 x 15 x 1.5 mm, cut to %.0f mm, 4 x 3.2 mm holes in the flat leg: x +-70 mm at %.1f mm'
                  % (L.ANGLE['L'], L.ANGLE_BOLTS[0][1] - L.ANGLE['y_edge']),
                  'and x +-25 mm at %.1f mm from the corner, each with an M3 x 10 + nyloc. Without it the'
                  % (L.ANGLE_BOLTS[2][1] - L.ANGLE['y_edge']),
                  'tray\'s free rear edge lets the cage bounce at ~99 Hz, close to hover once-per-rev (~115 Hz).']
    lines += ['Plate spacers: 12 x M3 F-F hex aluminium 25 mm between the plates (positions in docs/drone-layout.md),',
              'shim with washers to the real plate gap.']
    if L.CAGE_MOUNT == 'standoffs':
        lines += ['Cage standoffs: 10 x M3 hex aluminium 50 mm, one M3 washer between each and the bottom plate (cage 50.5 mm):',
                  '  6 x male-female 50+6 at (+-57.27, 0) and (+-84.6, +-25.25): male end up through the plate into the spacer;',
                  '  4 x female-female 50 on arm-clamp bolts (+-73.19, -56.21) and (+-56.21, 73.19) (M3 x 35 instead of x 40, no nyloc).',
                  '  Tray to each standoff: M3 x 8 button head + washer from below, blue threadlocker.']
    lines += [
              'Holes 3.2 mm; slots 3 x 22 mm; windows optional (FR4 dust: cut wet, wear a mask).', '',
              'Measure first (guesses in layout/layout.py): Jetson hole pattern 86 x 58, UPS size, D430 housing',
              '90 x 25 x 25 + 2 x M3 45 mm apart, lidar ear pattern (print lidar_fit_ring first) + scan height above',
              'the ears (7 mm est.), prop plane (47 mm',
              'above the arm axis), pod on the rods (from 105 mm behind the centre, down to 30 mm below the plate).']
    zp = os.path.join(OUT, 'drone_layout_print.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt', '\n'.join(lines) + '\n')
        for f in sorted(os.listdir(PRINT)):
            if f.endswith('.stl') and not f.startswith('tray'):
                z.write(os.path.join(PRINT, f), 'stl/' + f)
        for f in ('tray_template.pdf', 'tray_fr4.dxf'):
            z.write(os.path.join(OUT, f), f)
    print('package ->', zp)


def build_model(asm, lj, batt_y):
    sc = trimesh.Scene()
    zsh = L.Z_BOT
    pb = trimesh.load(os.path.join(ROOT, 'out', 'plate_bot_quad.stl')); pb.apply_translation([0, 0, zsh])
    pt = trimesh.load(os.path.join(ROOT, 'out', 'plate_top_quad.stl')); pt.apply_translation([0, 0, L.Z_TOP - 2.0])
    pb.export(os.path.join(OUT, 'asm_plate_bot.stl')); pt.export(os.path.join(OUT, 'asm_plate_top.stl'))
    sc.add_geometry(colored(pb, 'carbon'), 'plate_bot'); sc.add_geometry(colored(pt, 'carbon'), 'plate_top')
    A = trimesh.load(os.path.join(ROOT, 'out', 'arm_clamp_A_topo.stl'))
    B = trimesh.load(os.path.join(ROOT, 'out', 'arm_clamp_B_topo.stl'))
    A = A.simplify_quadric_decimation(face_count=6000); B = B.simplify_quadric_decimation(face_count=6000)   # model only
    S0 = D.CLAMP_INNER[0][0]
    clamps = []
    khop_cap = trimesh.load('/home/neifui/Downloads/chuT_D16_PETG_in(2).STL') if os.path.exists(
        '/home/neifui/Downloads/chuT_D16_PETG_in(2).STL') else None
    ljt = to_tm(lj)
    legj = []
    for name_, sx, sy in D.arm_frames():
        clamps.append(place_clamp(A, False, S0, zsh + 2.0, sx, sy))
        clamps.append(place_clamp(B, True, S0, zsh + 2.0 + D.PLATE_GAP, sx, sy))
        dx, dy = sx * np.cos(np.radians(45)), sy * np.sin(np.radians(45))
        arm = trimesh.creation.annulus(r_min=7.0, r_max=8.0, segment=[[55 * dx, 55 * dy, 0], [305 * dx, 305 * dy, 0]], sections=32)
        sc.add_geometry(colored(arm, 'carbon'), 'arm_' + name_)
        mx, my = L.MOTOR_S * dx, L.MOTOR_S * dy
        mot = trimesh.creation.cylinder(radius=L.MOTOR_D / 2, height=L.MOTOR_Z1 - L.MOTOR_Z0, sections=48)
        mot.apply_translation([mx, my, (L.MOTOR_Z0 + L.MOTOR_Z1) / 2]); sc.add_geometry(colored(mot, 'motor'), 'motor_' + name_)
        mnt = trimesh.creation.box(extents=[40, 30, 12]); mnt.apply_transform(trimesh.transformations.rotation_matrix(np.radians(45 * sx * sy), [0, 0, 1]))
        mnt.apply_translation([mx, my, 4]); sc.add_geometry(colored(mnt, 'carbon'), 'motor_mount_' + name_)
        prop = trimesh.creation.cylinder(radius=L.PROP_D / 2, height=1.0, sections=96); prop.apply_translation([mx, my, L.PROP_Z])
        sc.add_geometry(colored(prop, 'prop'), 'prop_disc_' + name_)
        legj.append(place_leg_joint(ljt, sx, sy))
        if khop_cap is not None:
            cap = place_leg_joint(khop_cap, sx, sy)   # cap is modelled in the same frame, below z 0 -> flips on top
            sc.add_geometry(colored(cap, 'cap'), 'leg_cap_' + name_)
        top, foot = L.leg_ends()
        sg_ = np.array([sx, sy, 1.0])
        leg = trimesh.creation.annulus(r_min=7.0, r_max=8.0, segment=[top * sg_, foot * sg_], sections=32)
        sc.add_geometry(colored(leg, 'carbon'), 'leg_' + name_)
        ft = trimesh.creation.cylinder(radius=10, height=L.FOOT_H + 12, segment=[foot * sg_ + [0, 0, 10], foot * sg_ - [0, 0, L.FOOT_H]])
        sc.add_geometry(colored(ft, 'rubber'), 'foot_' + name_)
    if L.USE_SPACERS:
        sp = []
        for x, y in L.PLATE_SPACERS:
            c = trimesh.creation.cylinder(radius=2.75, height=2 * (L.Z_TOP - 2.0) - 0.02, sections=6)
            c.apply_translation([x, y, 0.0]); sp.append(c)
        spm = trimesh.util.concatenate(sp); spm.export(os.path.join(OUT, 'asm_plate_spacers.stl'))
        sc.add_geometry(colored(spm, 'alu'), 'plate_spacers')
    cl = trimesh.util.concatenate(clamps); cl.export(os.path.join(OUT, 'asm_arm_clamps.stl'))
    sc.add_geometry(colored(cl, 'clamp'), 'arm_clamps')
    lg = trimesh.util.concatenate(legj); lg.export(os.path.join(OUT, 'asm_leg_joints.stl'))
    sc.add_geometry(colored(lg, 'petg'), 'leg_joints_splay')
    # printed / cut parts
    for nm, tm in asm.items():
        sc.add_geometry(colored(tm, 'fr4' if nm == 'tray' else ('alu' if nm in ('rear_angle', 'cage_standoffs') else 'petg')), nm)
    # components
    for c in L.components(batt_y=batt_y):
        if c['name'].startswith(('plate_', 'arm_', 'motor_', 'prop_', 'leg_', 'foot_', 'tray')) or c['kind'] in ('point',):
            continue
        if c['kind'] == 'box':
            m = trimesh.creation.box(extents=c['s'])
            if c.get('rot_x'):
                m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(c['rot_x']), [1, 0, 0]))
            m.apply_translation(c['c'])
        elif c['kind'] == 'cyl':
            m = trimesh.creation.cylinder(radius=c['d'] / 2, height=c['h'], sections=48); m.apply_translation(c['c'])
        else:
            continue
        col = c['color'] if c['color'] in COL else 'pcb'
        if c['name'] == 'rods_pod':
            col = 'petg_dark'
        sc.add_geometry(colored(m, col), c['name'])
    # RX/telemetry placeholders (lidar + GPS: components 'lidar', 'lidar_motor', 'gps')
    # (no pod rods since 2026-11-28: the pod hangs under the tray's front edge)
    for nm, ctr, ext in (('rx', (30, -40, 0), (25, 15, 6)), ('telemetry', (-40, 60, 0), (40, 25, 10))):
        b = trimesh.creation.box(extents=ext); b.apply_translation(ctr); sc.add_geometry(colored(b, 'pcb'), nm)
    sc.export(os.path.join(OUT, 'drone_layout.glb'))
    print('model ->', os.path.join(OUT, 'drone_layout.glb'))


def template_only():
    """--template: rewrite tray_template.pdf and tray_fr4.dxf only (seconds, no CAD build)."""
    batt_y = L.BATT_Y
    chk = os.path.join(ROOT, 'results', 'layout_checks.json')
    if os.path.exists(chk):
        batt_y = json.load(open(chk)).get('batt_y_mm', batt_y)
    outline, bolts, slots, wins = tray_geometry(batt_y)
    poly = outline
    for _, p in bolts:
        poly = poly.difference(sg.Point(p).buffer(M3 / 2, quad_segs=16))
    for _, s_ in slots:
        poly = poly.difference(s_)
    for w in wins:
        poly = poly.difference(w)
    geo = (outline, bolts, slots, wins, poly)
    write_tray_dxf(geo, os.path.join(OUT, 'tray_fr4.dxf'), batt_y)
    write_tray_pdf(geo, os.path.join(OUT, 'tray_template.pdf'), batt_y)
    print('wrote', os.path.join(OUT, 'tray_template.pdf'))


if __name__ == '__main__':
    template_only() if '--template' in sys.argv else main()
