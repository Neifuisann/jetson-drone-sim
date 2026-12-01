"""Lidar mast and GPS mount on the top plate (2026-11-29): the user's measured lidar + iFlight BLITZ M10 GPS V2.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadpy:. python3 layout/top_mounts.py
  -> out/layout/print/lidar_mast.stl      truss: 4 struts + 2 webs + 3 slotted ear pads, one piece (replaces mast + plate)
     out/layout/print/lidar_fit_ring.stl  3 mm test ring: print it first, lay the lidar on it, check ears and motor
     out/layout/print/gps_pedestal.stl    open strut frame + ledge ring for the 25 x 25 x 11 GPS
     out/layout/asm_lidar_mast.stl, asm_gps_pedestal.stl, asm_lidar_model.stl, asm_gps_model.stl (drone coords)
     results/top_mounts_checks.json
  build_layout.py takes lidar_mast() / gps_pedestal() from here, so the full model and layout_checks.py
  (lidar ring, GPS sky, collisions, mass) use the same parts.

Sizes: layout.py (LIDAR*, GPS*). The lidar's ear pattern is scaled off the user's top-down photo (disc 71.6 mm),
cross-checked with the caliper readings: +-2.5 mm, so every pad has a slot that long and the nut slides under it.

Why the lidar mast looks like this (2026-11-29, third version: the first, a 34 mm tube + 3 fins, was 26 g; the second,
with 4 / 3.5 mm struts and plain webs, 12 g, came out at 163 Hz sideways in FEA):
  * Scan plane 60 mm above the top plate (user: what the props need). The ears sit 7 mm under the scan plane (est.),
    so the pads' tops are 53 mm above the plate. The motor can hangs ~10 mm under the ears, under the tab.
  * Lidar axis 10 mm behind the plate centre, tab (motor) forward. Forward keeps the motor's magnet 132 mm from the
    GPS compass (sideways: 109 mm, 2x the field). 10 mm back puts the front ears beside the front mast bolts, not on
    top of them: every mast bolt takes a vertical hex key from above.
  * A truss, because the loads are tiny (70 g lidar: 7 N at 10 g) and stiffness is what sets the size. The lidar
    bolted across the 3 pads is the top chord, so the members only need to hold 3 points: rear pad on an A-frame of
    2 struts from the rear bolts; each front pad on a side web (a 5 mm rod as its front leg + fore-aft diagonal); 2 crossed struts
    between the front bolts and the opposite front pads for sideways/yaw. A plain 6-strut hexapod was tried first:
    fore-aft mode 26-44 Hz (every strut leans the same way in y) -> the side diagonals. Those run 54 deg from
    vertical, too flat to print as a round strut, so they are vertical 1.2 mm webs with 45-deg-roofed windows.
  * Sizes from top_mounts_fea.py (P2 tets, lidar as a stiff 70 g dummy): the lightest set with the first mode
    >= 230 Hz and <= 10 MPa at 10 g; numbers in results/top_mounts_fea.json and docs/drone-layout.md.
    The weak mode is the lidar rocking sideways: its ears are only 40 mm apart at the front and the third sits on
    the axis, so rocking is held by the two front pads' vertical stiffness alone. Hence the front leg rods; thicker
    struts elsewhere give little (truss model: rear + crossed struts 4 -> 6 mm buy +22 %, front legs x3 area +25 %).
  * Pads: 10 mm wide, 7 mm tall, slot 3.4 x 8.4 (+-2.5 mm radial: the scale error of a photo moves holes radially).
    An M3 nut slides in from the pad's outer end along a 5.9 x 2.8 mm channel and can't turn. Bolt M3 x (ear height
    + 5..7) from above through the ear. Inside r 36 (under the disc) the pad top is 1 mm lower: only the ears touch.
  * Prints base-down, no supports: struts lean <= 35 deg, the cones under the pads ~43 deg, the only bridge is the
    5.9 mm nut-channel roof. Thin members: 100 % infill / 3 walls, slow (min layer time), PETG.
Why the GPS mount looks like this:
  * Open frame of 3-3.5 mm struts: 4 corner legs + one diagonal per face (a V front and back) on a rectangle of
    bars, a 2.5 mm ledge ring with 7 mm corner walls on top. The ring's spans between strut tops are <= 13 mm bridges.
  * The module sits on the ledge on VHB tape; a zip tie round the ring holds it if the tape lets go. The ring is open
    at the front centre: the 6-pin plug sits under the PCB at the arrow edge and its cable drops through the frame
    into the plate's rear slot (x +-7.3, y -102.7..-92.5).
  * Top 8.5 mm under the lidar's scan plane, 86 mm behind its axis (6.6 deg below the beam). As high as that allows:
    the compass gets away from the ESC / battery leads between the plates.
  * 4 bolts (the plate's free holes at (+-15.9, -98.5) and (+-15.9, -71.45)): with 2 on one line the frame rocked
    fore-aft at 129 Hz (FEA); on 4 it is a wide pyramid. M3 x 6 from BELOW (heads in the plate sandwich, L-key from
    the open rear) into nuts pressed into the bosses: the ring sits over the rear holes, a key from above can't reach.
"""
import os, sys, json
import numpy as np
import shapely.geometry as sg
import shapely.ops as so
import trimesh
from manifold3d import Manifold as Mf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import layout as L
from build_layout import box, cyl_z, cyl_dir, extrude, rrect, union, poly_cs, TOP, OUT, PRINT, PETG


def to_tm(m):
    """Manifold -> trimesh as is (trimesh's vertex merging can break a few sliver edges)."""
    mm = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=False)

RES = os.path.join(ROOT, 'results')
Z0 = L.Z_TOP                     # top face of the top plate
ZE = L.LIDAR_EAR_Z               # pad tops = ears' underside
C = np.array(L.LIDAR_C, float)

# lidar truss (sizes from layout/top_mounts_fea.py: lightest set that keeps the first mode >= 230 Hz)
STRUT_REAR, STRUT_X = 5.0, 4.5   # rear A-frame struts, crossed front struts (diameter)
FRONT_LEG = 5.0                  # round rod along each web's front edge: the front pads' vertical support
WEB_T = 1.2                      # side webs: 3 lines of a 0.4 nozzle
WEB_X0 = 23.0                    # webs' base line, outboard of the bolts (a hex key reaches every bolt from above)
WEB_Y = (-36.5, 37.0)
WEB_DIAG_W, WEB_LEG_W = 3.0, 2.5   # half-widths of the bands kept along the diagonal and the front leg
WEB_RIB = 2.4                    # ribs between the web's windows
BAR_W, BAR_H = 4.0, 3.0          # base frame bars
BOSS_R, BOSS_H = 5.5, 3.5        # bolt bosses (washer OD 7 seat)
FOOT_OFF = 7.5                   # strut feet this far from the bolt axis: head + washer + hex key stay clear
FLANGE_T = BOSS_H
PAD_R, PAD_H = 5.0, 7.0          # pad half-width, height
SLOT = 2.5                       # +- radial travel of each ear bolt
ROOF = 2.2                       # plastic between the ear and the nut channel
NUT_W, NUT_H = 5.9, 2.8          # M3 nut channel (AF 5.5, 2.4 thick): slides in at -0.15, can't turn at +0.15
MAST_BOLTS = [(sx * 15.9, sy * 34.55) for sx in (1, -1) for sy in (1, -1)]   # into the 4 centre plate spacers
MAST_HOLE = 3.8                  # 4 bolts into fixed spacers: 0.2 mm play each side + the 0.3 mm plate error
UNDER_DISC = L.LIDAR['D'] / 2 + 0.4
_PADS = None


def ears_xy():
    return [C + np.array(e) for e in L.LIDAR_EARS]


STRUTS = [((-15.9, -34.55), 2, STRUT_REAR), ((15.9, -34.55), 2, STRUT_REAR),     # rear A-frame
           ((-15.9, 34.55), 1, STRUT_X), ((15.9, 34.55), 0, STRUT_X)]             # crossed front struts


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def stadium(p0, p1, r):
    return sg.LineString([tuple(p0), tuple(p1)]).buffer(r, quad_segs=12)


def radial_plate(poly_rz, t, ang_deg, centre):
    """Polygon in (r, z) -> vertical plate of thickness t along the direction ang_deg from centre."""
    m = poly_cs(poly_rz).extrude(t).translate([0, 0, -t / 2]).rotate([90, 0, 0])
    return m.rotate([0, 0, ang_deg]).translate([centre[0], centre[1], 0])


def pointed_window(w, z0, z1):
    """(s, z) window with a 45 deg pointed top: no bridge."""
    return sg.Polygon([(-w / 2, z0), (w / 2, z0), (w / 2, z1 - w / 2), (0, z1), (-w / 2, z1 - w / 2)])


def pointed_windows(avail, rib, strip=12.0, min_area=15.0):
    """Windows in a (s, z) region whose ceilings are 45 deg roofs (prints without supports). The region is cut into
    vertical strips `strip` wide; each strip's window is what lies under the 45 deg roof from the strip's highest point,
    shrunk by rib/2: the web becomes a truss of `rib`-wide members (verticals + 45 deg diagonals + the outer bands)."""
    out = []
    x0, z0, x1, z1 = avail.bounds
    n = max(1, int(round((x1 - x0) / strip)))
    for i in range(n):
        sb = sg.box(x0 + i * (x1 - x0) / n, z0 - 1, x0 + (i + 1) * (x1 - x0) / n, z1 + 1)
        g0 = avail.intersection(sb)
        for g in (g0.geoms if hasattr(g0, 'geoms') else [g0]):
            if g.is_empty or g.area < min_area or g.geom_type != 'Polygon':
                continue
            xs, zs = np.array(g.exterior.coords).T
            top = (xs[np.argmax(zs)], zs.max())
            cone = sg.Polygon([top, (top[0] + 300, top[1] - 300), (top[0] - 300, top[1] - 300)])
            w = g.intersection(cone).buffer(-rib / 2, join_style=2).buffer(-1.0, join_style=1).buffer(1.0, join_style=1)
            for h in (w.geoms if hasattr(w, 'geoms') else [w]):
                if h.area >= min_area:
                    out.append(h)
    return out


# ------------------------------------------------------------------ lidar


def pad_geometry(P):
    u = unit(P - C); r_p = np.linalg.norm(P - C)
    a, b = P - SLOT * u, P + SLOT * u
    return u, r_p, a, b


def lidar_mast():
    """Truss: 2 side webs (front leg + fore-aft diagonal), 2 rear struts (A-frame to the rear pad), 2 crossed front
    struts (sideways + yaw), 3 slotted pads, a thin base frame on the 4 centre plate spacers."""
    pb = ZE - PAD_H                                  # pad bottoms
    parts = []
    # base: bolt bosses + bars (bed adhesion, and they tie the strut feet to the bolts)
    fl = [sg.Point(B).buffer(BOSS_R - 0.7, quad_segs=16) for B in MAST_BOLTS]   # inside the boss cylinders: no shared edges
    for sy in (1, -1):
        fl.append(sg.LineString([(-15.9, sy * 34.55), (15.9, sy * 34.55)]).buffer(BAR_W / 2))
    for sx in (1, -1):
        fl.append(sg.box(sx * WEB_X0 - BAR_W / 2 - 0.5, WEB_Y[0] - 1.3, sx * WEB_X0 + BAR_W / 2 + 0.5, WEB_Y[1] + 1.3))
        for sy in (1, -1):
            fl.append(sg.LineString([(sx * 15.9, sy * 34.55), (sx * WEB_X0, sy * 34.55)]).buffer(BAR_W / 2))
    parts.append(extrude(so.unary_union(fl), Z0, Z0 + BAR_H))
    parts.append(union([cyl_z(x, y, Z0, Z0 + BOSS_H, BOSS_R) for x, y in MAST_BOLTS]))
    pads = ears_xy()
    # struts: (bolt, pad index, diameter)
    for bolt, pi, d in STRUTS:
        P = pads[pi]; B = np.array(bolt)
        f = B + FOOT_OFF * unit(P - B)
        parts.append(cyl_z(f[0], f[1], Z0, Z0 + BOSS_H - 0.3, d / 2 + 1.2))               # foot, below the washer
        parts.append(cyl_dir((f[0], f[1], Z0 - 1.0), (P[0], P[1], pb + 0.6), d / 2, 24))   # bottom trimmed at the bed
    # side webs, sheared from the base line x = +-WEB_X0 up to the front pad's centre
    for sx, pi in ((1, 1), (-1, 0)):
        P = pads[pi]
        A = (P[1], pb + 0.8)
        tri = sg.Polygon([(WEB_Y[0], Z0), (WEB_Y[1], Z0), A])
        diag = sg.LineString([(WEB_Y[0], Z0), A]); leg = sg.LineString([(WEB_Y[1], Z0), A])
        win = tri.difference(diag.buffer(WEB_DIAG_W)).difference(leg.buffer(WEB_LEG_W)).difference(
            sg.box(-200, Z0 - 10, 200, Z0 + BAR_H + 2.0))
        # one big window under the 45 deg roof from the top, then strip windows in the wedge left under the diagonal
        xs, zs = np.array(win.exterior.coords).T
        top = (xs[np.argmax(zs)], zs.max())
        big = win.intersection(sg.Polygon([top, (top[0] + 300, top[1] - 300), (top[0] - 300, top[1] - 300)]))
        big = big.buffer(-1.5, join_style=1).buffer(1.5, join_style=1)
        cut = [big] + pointed_windows(win.difference(big.buffer(WEB_RIB, join_style=2)), WEB_RIB, strip=10.0)
        web = tri.difference(so.unary_union(cut)) if cut else tri
        k = (P[0] - sx * WEB_X0) / (A[1] - Z0)
        M = np.array([[0.0, k, 1.0, sx * WEB_X0 - WEB_T / 2 - k * Z0],
                      [1.0, 0.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0, 0.0]])
        parts.append(poly_cs(web).extrude(WEB_T).transform(M))
        y_leg = WEB_Y[1] - FRONT_LEG / 2                  # front leg rod, in the web's plane
        parts.append(cyl_dir((sx * WEB_X0 - WEB_T / 2 + WEB_T / 2, y_leg, Z0 - 1.0), (P[0], P[1], pb + 0.6), FRONT_LEG / 2, 24))
    # pads, each with a cone under it onto the members
    for P in pads:
        u, r_p, a, b = pad_geometry(P)
        foot = stadium(a, b, PAD_R)
        parts.append(extrude(foot, pb, ZE))
        parts.append(Mf.batch_hull([extrude(foot, pb, pb + 0.01), cyl_z(P[0], P[1], pb - 7.0, pb - 6.99, 1.0, 24)]))
    part = union(parts) ^ box(-300, 300, -300, 300, Z0, 300)     # flat bed face, no slivers at the strut feet
    for P in pads:
        u, r_p, a, b = pad_geometry(P)
        part = part - extrude(stadium(a, b, 1.7), pb - 0.3, ZE + 1)                         # bolt slot
        n0, n1 = P - (SLOT + 3.3) * u, P + (SLOT + PAD_R + 2.0) * u                          # nut channel, open outwards
        nut = sg.LineString([tuple(n0), tuple(n1)]).buffer(NUT_W / 2, cap_style=2)
        part = part - extrude(nut, ZE - ROOF - NUT_H, ZE - ROOF)
    part = part - cyl_z(C[0], C[1], ZE - 1.0, ZE + 1, UNDER_DISC, 96)    # only the ears touch, not the disc
    holes = union([cyl_z(x, y, Z0 - 1, Z0 + 40, MAST_HOLE / 2, 32) for x, y in MAST_BOLTS])
    return part - holes


def lidar_fit_ring():
    """Flat 3 mm test piece in the lidar frame: 3 slotted pads + bars, a 1 mm rim on the disc's outline and one on the
    motor's estimated outline. Lay the lidar on it: every ear hole should sit inside its slot, the motor can on its ring."""
    ears = [np.array(e) for e in L.LIDAR_EARS]
    o = np.zeros(2)
    g = []
    for E in ears:
        u = unit(E - o); g.append(stadium(E - SLOT * u, E + SLOT * u, PAD_R))
    for i in range(3):
        g.append(sg.LineString([tuple(ears[i]), tuple(ears[(i + 1) % 3])]).buffer(2.5))
    base = extrude(so.unary_union(g), 0, 3.0)
    rim = extrude(sg.Point(0, 0).buffer(UNDER_DISC + 1.2, quad_segs=48).difference(sg.Point(0, 0).buffer(UNDER_DISC, quad_segs=48)), 0, 1.0)
    mot = sg.Point(*L.LIDAR_MOTOR).buffer(L.LIDAR['motor_d'] / 2 + 1.2, quad_segs=32).difference(
        sg.Point(*L.LIDAR_MOTOR).buffer(L.LIDAR['motor_d'] / 2, quad_segs=32))
    arrow = sg.Polygon([(-4, UNDER_DISC + 1), (4, UNDER_DISC + 1), (0, UNDER_DISC + 7)])   # points at the tab
    part = union([base, rim, extrude(mot, 0, 1.0), extrude(arrow, 0, 1.0)])
    for E in ears:
        u = unit(E - o)
        part = part - extrude(stadium(E - SLOT * u, E + SLOT * u, 1.7), -1, 4)
        part = part - extrude(sg.Point(*E).buffer(0.6).union(stadium(E - 0.01 * u, E + 0.01 * u, 0.6)), 2.4, 4)  # centre dimple
    return part


def lidar_model():
    """Envelope of the lidar for pictures and clearance checks (drone coords)."""
    zt = ZE + L.LIDAR['top_h']; zm = zt - L.LIDAR['H']
    m = [cyl_z(C[0], C[1], ZE, zt, L.LIDAR['D'] / 2, 96)]
    v = C + np.array([0, 1.0])
    tab = stadium(C, C + np.array([0, L.LIDAR['tab_r'] - L.LIDAR['tab_w'] / 2]), L.LIDAR['tab_w'] / 2)
    m.append(extrude(tab, ZE + 2, ZE + 6))
    mc = C + np.array(L.LIDAR_MOTOR)
    m.append(cyl_z(mc[0], mc[1], zm, ZE + 2, L.LIDAR['motor_d'] / 2, 48))
    for P in ears_xy():
        m.append(cyl_z(P[0], P[1], ZE, ZE + 10, L.LIDAR['ear_d'] / 2, 32) - cyl_z(P[0], P[1], ZE - 1, ZE + 11, 1.65, 16))
    return union(m)


# ------------------------------------------------------------------ GPS

G = np.array(L.GPS_C, float)
POCKET = L.GPS['L'] + 0.6
G_WALL, GLEDGE, RING_T, WALL_H, CW_L = 1.2, 2.5, 1.6, 4.5, 7.0   # corner walls 7 mm along each edge
G_LEG, G_DIAG = 3.0, 2.6         # GPS legs / diagonals (diameter): 3.5 / 3.0 gave 517 Hz, 0.75 MPa (FEA): far over
GPS_BOLTS = [(15.9, -98.5), (-15.9, -98.5), (15.9, -71.45), (-15.9, -71.45)]   # top plate's free plain holes (no spacers)
G_BOSS_H, G_BOSS_R = 5.0, 4.3    # nut trap 2.6 + the M3 x 6's tip (ends 4 mm up) + roof; 1 mm wall round the nut


def xybox(x0, x1, y0, y1):
    return sg.box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def sq(c, h, r):
    return rrect(c[0] - h, c[1] - h, c[0] + h, c[1] + h, r)


def gps_pedestal():
    """Open frame on 4 bolts: legs straight up from the bosses to the ledge ring's corners, one diagonal per side,
    an X at the front (beside the plug notch), a V at the back, a 2.5 mm ledge ring with corner walls on top."""
    zF = L.GPS_TOP_Z - L.GPS['H']          # module bottom = ledge top
    zr = zF - RING_T
    hi = POCKET / 2                         # pocket half-size
    ho = hi + G_WALL
    gx, gy = G
    parts = []
    # base: bosses (nut traps from below) + side bars + front bar. No rear bar: the cable drops through the
    # plate's rear slot (x +-7.3, y -102.7..-92.5), which a bar along y -98.5 would cover.
    (xr, yr), (xf, yf) = GPS_BOLTS[0], GPS_BOLTS[2]
    bars = [sg.LineString([(sx * 15.9, yr), (sx * 15.9, yf)]).buffer(BAR_W / 2) for sx in (1, -1)]
    bars.append(sg.LineString([(-15.9, yf), (15.9, yf)]).buffer(BAR_W / 2))
    parts.append(extrude(so.unary_union(bars), Z0, Z0 + BAR_H))
    parts.append(union([cyl_z(x, y, Z0, Z0 + G_BOSS_H, G_BOSS_R) for x, y in GPS_BOLTS]))
    # ledge ring (open at the front for the plug) + corner walls
    ring = sq(G, ho, 2.5).difference(sq(G, hi - GLEDGE, 1.0)).difference(sg.box(gx - 7, gy + hi - 10, gx + 7, gy + ho + 1))
    parts.append(extrude(ring, zr, zF))
    cw = []
    for sx in (1, -1):
        for sy in (1, -1):
            cx, cy = gx + sx * hi, gy + sy * hi
            cw.append(xybox(cx, cx - sx * CW_L, cy, cy + sy * G_WALL))        # wall along x
            cw.append(xybox(cx, cx + sx * G_WALL, cy, cy - sy * CW_L))        # wall along y
            cw.append(xybox(cx, cx + sx * G_WALL, cy, cy + sy * G_WALL))      # corner square
    parts.append(extrude(so.unary_union(cw), zF - 0.01, zF + WALL_H))
    # members: (base xy, top xy, diameter)
    rc = hi + G_WALL / 2 - 1.0               # strut tops under the ring's middle
    members = []
    for sx in (1, -1):
        members.append(((sx * 15.9, yr), (gx + sx * rc, gy - rc), G_LEG))           # rear legs
        members.append(((sx * 15.9, yf), (gx + sx * rc, gy + rc), G_LEG))           # front legs
        members.append(((sx * 15.9, yr), (gx + sx * rc, gy + rc), G_DIAG))          # side diagonals
        members.append(((sx * 15.9, yf), (gx - sx * 9.0, gy + rc), G_DIAG))         # front X
        members.append(((sx * 15.9, yr), (gx, gy - rc), G_DIAG))                    # back V
    for (bx, by), (tx, ty), d in members:
        parts.append(cyl_dir((bx, by, Z0 - 1.0), (tx, ty, zr + 0.6), d / 2, 20))
        parts.append(Mf.batch_hull([cyl_z(tx, ty, zr - 0.01, zr, d / 2 + 1.0, 20), cyl_z(tx, ty, zr - 1.5, zr - 1.49, d / 2, 20)]))
    part = union(parts) ^ box(-300, 300, -300, 300, Z0, 300)
    for x, y in GPS_BOLTS:      # nut traps from the bed side + blind bolt holes (M3 x 6 from below ends at Z0 + 4)
        part = part - Mf.cylinder(2.6 + 0.01, 5.7 / np.sqrt(3), 5.7 / np.sqrt(3), 6).rotate([0, 0, 30]).translate([x, y, Z0 - 0.01])
        part = part - cyl_z(x, y, Z0 - 1, Z0 + 4.4, 3.6 / 2, 24)
    return part


def gps_model():
    zF = L.GPS_TOP_Z - L.GPS['H']
    body = extrude(sq(G, L.GPS['L'] / 2, 2.5), zF, L.GPS_TOP_Z)
    plug = box(-5, 5, G[1] + L.GPS['L'] / 2 - 7.2, G[1] + L.GPS['L'] / 2 + 2, zF - 4.5, zF)
    return union([body, plug])


# ------------------------------------------------------------------ checks


def overhang_report(tm, z_bed, max_deg=50.0, ignore=()):
    """Downward faces steeper than max_deg from vertical, not on the bed. ignore: (z0, z1) bands that are known bridges."""
    n = tm.face_normals; c = tm.triangles_center
    down = n[:, 2] < -np.sin(np.radians(max_deg))
    off_bed = c[:, 2] > z_bed + 0.05
    mask = down & off_bed
    for z0, z1 in ignore:
        mask &= ~((c[:, 2] > z0 - 0.05) & (c[:, 2] < z1 + 0.05))
    area = float(tm.area_faces[mask].sum())
    zs = sorted(set(np.round(c[mask, 2], 1).tolist()))
    return round(area, 1), zs[:12]


def main():
    os.makedirs(PRINT, exist_ok=True)
    mast = lidar_mast(); ring = lidar_fit_ring(); gps = gps_pedestal()
    lid = lidar_model(); gpm = gps_model()
    R = {}
    for name, m in (('lidar_mast', mast), ('lidar_fit_ring', ring), ('gps_pedestal', gps)):
        tm = to_tm(m)
        R[name] = dict(volume_cm3=round(m.volume() / 1000, 2), mass_g_solid=round(m.volume() * PETG, 1),
                       watertight=bool(tm.is_watertight), bodies=len(tm.split(only_watertight=False)),
                       size_mm=np.round(tm.extents, 1).tolist())
        if name != 'lidar_fit_ring':
            tm.export(os.path.join(OUT, 'asm_' + name + '.stl'))
        pt = tm.copy(); pt.apply_translation(-pt.bounds[0]); pt.export(os.path.join(PRINT, name + '.stl'))
    to_tm(lid).export(os.path.join(OUT, 'asm_lidar_model.stl')); to_tm(gpm).export(os.path.join(OUT, 'asm_gps_model.stl'))
    for f in (os.path.join(OUT, 'asm_lidar_plate.stl'), os.path.join(PRINT, 'lidar_plate.stl')):
        if os.path.exists(f):
            os.remove(f)
    # clearances (volumes in mm3; 0 = no overlap)
    zt_lidar = ZE + L.LIDAR['top_h']
    mc = C + np.array(L.LIDAR_MOTOR); zm = zt_lidar - L.LIDAR['H']
    motor_keepout = cyl_z(mc[0], mc[1], zm - 2, ZE + 1, L.LIDAR['motor_d'] / 2 + 2, 48)
    R['overlap_mm3'] = {
        'lidar_vs_mast': round((lid ^ mast).volume(), 2),
        'motor+2mm_vs_mast': round((motor_keepout ^ mast).volume(), 2),
        'gps_vs_cradle': round((gpm ^ gps).volume(), 2),
    }
    # hex key (r 1.3) straight down onto each mast bolt head, from 120 mm
    keys = union([cyl_z(x, y, Z0 + FLANGE_T + 3.0, 130, 1.3, 16) for x, y in MAST_BOLTS])
    R['overlap_mm3']['hex_key_vs_mast'] = round((keys ^ mast).volume(), 2)
    heads = union([cyl_z(x, y, Z0 + BOSS_H + 0.01, Z0 + BOSS_H + 3.5, 3.6, 24) for x, y in MAST_BOLTS])   # OD 7 washer + head
    R['overlap_mm3']['washer_head_vs_mast'] = round((heads ^ mast).volume(), 2)
    # pad clearance from each bolt's vertical axis
    dmin = []
    for B in MAST_BOLTS:
        for P in ears_xy():
            u, r_p, a, b = pad_geometry(P)
            dmin.append(stadium(a, b, PAD_R).distance(sg.Point(B)))
    R['bolt_axis_to_nearest_pad_mm'] = round(min(dmin), 2)
    # printability
    tmm = to_tm(mast)
    nut_band = (ZE - ROOF - 0.1, ZE - ROOF + 0.1)
    R['mast_overhang_gt50deg'] = overhang_report(tmm, Z0, ignore=[nut_band])
    tmg = to_tm(gps)
    R['gps_overhang_gt50deg'] = overhang_report(tmg, Z0)
    # geometry facts
    zF = L.GPS_TOP_Z - L.GPS['H']
    dist = float(np.linalg.norm(G - C))
    R['scan_z'] = L.LIDAR_SCAN_Z; R['ear_z'] = ZE; R['mast_height_above_plate'] = round(ZE - Z0, 1)
    R['gps_top_below_scan_mm'] = round(L.LIDAR_SCAN_Z - L.GPS_TOP_Z, 1)
    R['gps_below_beam_deg'] = round(float(np.degrees(np.arctan2(L.LIDAR_SCAN_Z - L.GPS_TOP_Z, dist - L.GPS['L'] / 2))), 1)
    R['motor_to_gps_mm'] = round(float(np.linalg.norm(mc - G)), 1)
    R['lidar_disc_top_elev_from_gps_deg'] = round(float(np.degrees(np.arctan2(zt_lidar - (L.GPS_TOP_Z - 1),
                                                                              dist - L.LIDAR['D'] / 2))), 1)
    json.dump(R, open(os.path.join(RES, 'top_mounts_checks.json'), 'w'), indent=1)
    for k_, v in R.items():
        print('%-34s %s' % (k_, v))


if __name__ == '__main__':
    main()
