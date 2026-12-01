"""How the ESC + Kakute H7 stack goes on the printed base (fc_mount.stl): two pictures.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/fc_stack_render.py
  -> results/fc_stack_exploded.png  (3D, parts pulled apart along z, numbered in assembly order)
     results/fc_stack_section.png   (one bolt column cut through, to scale, z in the plate frame)
     results/fc_stack_steps/stepNN.png + results/fc_stack_steps.png (one picture per step, Vietnamese captions;
       `... fc_stack_render.py steps` makes only these)

Needs out/layout/asm_fc_mount.stl + asm_plate_bot.stl (run layout/fc_mount.py and build_layout.py first).
All heights come from fc_mount.z_levels() so the pictures follow the design if a size changes.
Hardware shapes (grommet, nuts, boards) are generic stand-ins: the ESC is drawn 40 x 40 mm, red
(the user's BLHeli_S board, model unknown); the Kakute H7 v1.5 is 35 x 35 mm.
"""
import os, sys
import numpy as np
import trimesh
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import fc_mount as F

OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')
Z = F.z_levels()
G = F.GROMMET
HOLES = F.mirror4(F.STACK, F.STACK)
ESC_W = 40.0
FC_W = F.FC['L']
SPACER_H = F.ESC_FC_GAP - G['flange_t']     # nylon spacer + the FC grommet's lower flange fill the ESC-FC gap

# colours
C_BASE = (0.95, 0.55, 0.10)
C_PLATE = (0.22, 0.22, 0.24)
C_BRASS = (0.80, 0.63, 0.28)
C_STEEL = (0.62, 0.64, 0.68)
C_RUBBER = (0.42, 0.25, 0.62)
C_NYLON = (0.96, 0.96, 0.92)
C_ESC = (0.70, 0.10, 0.10)
C_FC = (0.12, 0.12, 0.13)
C_CHIP = (0.30, 0.30, 0.32)
C_PAD = (0.85, 0.72, 0.35)


# ---------- hardware meshes (plate frame, assembled position) ----------
def cyl(r, z0, z1, xy=(0, 0), sections=40):
    c = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=sections)
    c.apply_translation((xy[0], xy[1], (z0 + z1) / 2)); return c


def tube(ro, ri, z0, z1, xy=(0, 0)):
    a = trimesh.creation.annulus(r_min=ri, r_max=ro, height=z1 - z0, sections=40)
    a.apply_translation((xy[0], xy[1], (z0 + z1) / 2)); return a


def hexnut(af, h, z0, xy, hole=3.0):
    r = af / np.sqrt(3)                         # across corners / 2
    a = trimesh.creation.annulus(r_min=hole / 2, r_max=r, height=h, sections=6)
    a.apply_translation((xy[0], xy[1], z0 + h / 2)); return a


def grommet(z_waist_bot, t_board, xy):
    """FC grommet: flange / waist (in the 4 mm hole) / flange, 3.2 mm bore."""
    f = G['flange_t']
    return trimesh.util.concatenate([
        tube(G['flange_od'] / 2, 1.6, z_waist_bot - f, z_waist_bot, xy),
        tube(2.0, 1.6, z_waist_bot, z_waist_bot + t_board, xy),
        tube(G['flange_od'] / 2, 1.6, z_waist_bot + t_board, z_waist_bot + t_board + f, xy)])


def socket_bolt(z_head_bot, length, xy, up=True):
    """Head 5.5 x 3 mm; shank 3 mm. up=True: head at the bottom, shank pointing up."""
    if up:
        return trimesh.util.concatenate([cyl(2.75, z_head_bot, z_head_bot + 3, xy),
                                         cyl(1.5, z_head_bot + 3, z_head_bot + 3 + length, xy, 20)])
    return trimesh.util.concatenate([cyl(2.75, z_head_bot, z_head_bot + 3, xy),
                                     cyl(1.5, z_head_bot - length, z_head_bot, xy, 20)])


def hex_standoff(xy, z0, z1, af=5.5):
    return hexnut(af, z1 - z0, z0, xy, hole=0.1)


def board(w, t, z0, hole_d=4.0):
    import shapely.geometry as sg
    sq = sg.box(-w / 2, -w / 2, w / 2, w / 2).buffer(-2).buffer(2)          # rounded corners
    for x, y in HOLES:
        sq = sq.difference(sg.Point(x, y).buffer(hole_d / 2, 24))
    m = trimesh.creation.extrude_polygon(sq, t); m.apply_translation((0, 0, z0)); return m


def arrow(z, length, at_y=0.0, w=6.0):
    import shapely.geometry as sg
    p = sg.Polygon([(-w / 4, -length / 2), (w / 4, -length / 2), (w / 4, length / 2 - w),
                    (w / 2, length / 2 - w), (0, length / 2), (-w / 2, length / 2 - w), (-w / 4, length / 2 - w)])
    m = trimesh.creation.extrude_polygon(p, 0.15); m.apply_translation((0, at_y, z)); return m


def boxm(ext, ctr):
    b = trimesh.creation.box(ext); b.apply_translation(ctr); return b


def crop_box(m, hx, hy):
    for o, n in (((hx, 0, 0), (-1, 0, 0)), ((-hx, 0, 0), (1, 0, 0)), ((0, hy, 0), (0, -1, 0)), ((0, -hy, 0), (0, 1, 0))):
        m = m.slice_plane(plane_origin=o, plane_normal=n, cap=True)
    return m


def parts():
    """(group, label, colour, mesh, opacity) in assembled position."""
    P = []
    plate = trimesh.load(os.path.join(OUT, 'asm_plate_bot.stl'))
    P.append(('plate', None, C_PLATE, crop_box(plate, 62, 62), 1.0))
    P.append(('plate', None, C_BRASS, trimesh.util.concatenate(
        [hex_standoff(xy, F.Z_PLATE_TOP, F.Z_TOP_UNDER) for xy in F.mirror4(*F.STANDOFF)]), 1.0))
    P.append(('base', None, C_BASE, trimesh.load(os.path.join(OUT, 'asm_fc_mount.stl')), 1.0))
    ztop_base = Z['lip_top']
    # hold-down: washer + M3 x 8 head on the foot (shank into the silver nut)
    hd = []
    for xy in F.mirror4(*F.SILVER):
        hd += [tube(3.5, 1.6, ztop_base, ztop_base + 0.5, xy), socket_bolt(ztop_base + 0.5, 8, xy, up=False)]
    P.append(('hold', None, C_STEEL, trimesh.util.concatenate(hd), 1.0))
    P.append(('bolts', None, C_STEEL, trimesh.util.concatenate(
        [socket_bolt(Z['bolt_head_bot'], 20, xy) for xy in HOLES]), 1.0))
    P.append(('grom', None, C_RUBBER, trimesh.util.concatenate(
        [grommet(Z['lip_bot'], F.LIP_T, xy) for xy in HOLES]), 1.0))
    P.append(('nut1', None, C_NYLON, trimesh.util.concatenate(
        [hexnut(5.5, F.NYLON_NUT, Z['lip_top'] + G['flange_t'], xy) for xy in HOLES]), 1.0))
    esc = [board(ESC_W, F.ESC_T, Z['esc_bot'])]
    esc += [boxm((7, 7, 1.0), (sx * 9, sy * 9, Z['esc_top'] + 0.5)) for sx in (1, -1) for sy in (1, -1)]    # FETs
    P.append(('esc', None, C_ESC, esc[0], 1.0))
    P.append(('esc', None, C_CHIP, trimesh.util.concatenate(esc[1:] + [boxm((8, 8, 1.0), (0, 0, Z['esc_top'] + 0.5))]), 1.0))
    pads = [boxm((3, 5, 0.2), (sx * (ESC_W / 2 - 2), sy * 15.25 + d, Z['esc_top'] + 0.1))
            for sx in (1, -1) for sy in (1, -1) for d in (-4, 0, 4) if abs(sy * 15.25 + d) < ESC_W / 2 - 2]
    pads += [boxm((9, 4, 0.2), (xx, -ESC_W / 2 + 2.5, Z['esc_top'] + 0.1)) for xx in (-6, 6)]                # battery pads, rear
    P.append(('esc', None, C_PAD, trimesh.util.concatenate(pads), 1.0))
    P.append(('esc', None, (1, 1, 1), arrow(Z['esc_top'] + 1.0, 10, at_y=0), 1.0))
    P.append(('spacer', None, C_NYLON, trimesh.util.concatenate(
        [tube(2.6, 1.6, Z['esc_top'], Z['esc_top'] + SPACER_H, xy) for xy in HOLES]), 1.0))
    P.append(('fc', None, C_FC, board(FC_W, F.FC['T'], Z['fc_bot']), 1.0))
    P.append(('fc', None, C_CHIP, trimesh.util.concatenate(
        [boxm((10, 10, 1.2), (0, 0, Z['fc_top'] + 0.6)), boxm((4, 4, 1.0), (8, -8, Z['fc_top'] + 0.5)),
         boxm((6, 3, 1.5), (-10, 12, Z['fc_top'] + 0.75))]), 1.0))
    P.append(('fc', None, (1, 1, 1), arrow(Z['fc_top'] + 1.25, 12, at_y=0, w=5), 1.0))
    P.append(('fc', None, C_RUBBER, trimesh.util.concatenate(
        [grommet(Z['fc_bot'], F.FC['T'], xy) for xy in HOLES]), 1.0))
    P.append(('nut2', None, C_NYLON, trimesh.util.concatenate(
        [hexnut(5.5, F.NYLON_NUT, Z['fc_top'] + G['flange_t'], xy) for xy in HOLES]), 1.0))
    return P


# ---------- VTK ----------
def tm_actor(m, rgb, opacity=1.0):
    pts = vtk.vtkPoints(); pts.SetData(numpy_to_vtk(np.ascontiguousarray(m.vertices, dtype=np.float64), deep=True))
    f = np.hstack([np.full((len(m.faces), 1), 3), m.faces]).astype(np.int64).ravel()
    cells = vtk.vtkCellArray(); cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(f, deep=True))
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
    n = vtk.vtkPolyDataNormals(); n.SetInputData(pd); n.SetFeatureAngle(35); n.SplittingOn()
    mp = vtk.vtkPolyDataMapper(); mp.SetInputConnection(n.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(mp)
    pr = a.GetProperty(); pr.SetColor(*rgb); pr.SetOpacity(opacity); pr.SetSpecular(0.25); pr.SetSpecularPower(20)
    return a


def line_actor(p0, p1, rgb=(0.35, 0.35, 0.35)):
    s = vtk.vtkLineSource(); s.SetPoint1(*p0); s.SetPoint2(*p1)
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(s.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(*rgb); a.GetProperty().SetLineWidth(1.5)
    a.GetProperty().SetLineStipplePattern(0xF0F0)
    return a


def render(actors, pos, focal, size, zoom, label_pts):
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1)
    for a in actors:
        ren.AddActor(a)
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.AddRenderer(ren); w.SetSize(*size); w.SetMultiSamples(8)
    c = ren.GetActiveCamera(); c.SetPosition(*pos); c.SetFocalPoint(*focal); c.SetViewUp(0, 0, 1)
    ren.ResetCamera(); c.Zoom(zoom); ren.ResetCameraClippingRange()
    w.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(w); f.ReadFrontBufferOff(); f.Update()
    img = vtk_to_numpy(f.GetOutput().GetPointData().GetScalars()).reshape(size[1], size[0], -1)[::-1]
    disp = []
    for p in label_pts:
        ren.SetWorldPoint(*p, 1.0); ren.WorldToDisplay(); d = ren.GetDisplayPoint()
        disp.append((d[0], size[1] - d[1]))
    return img, disp


EXPLODE = dict(bolts=-24, plate=-50, base=0, hold=14, grom=8, nut1=18, esc=30, spacer=40, fc=52, nut2=64)

STEPS = [  # (group, label point picker, text)
    ('bolts', '1  4 x M3 x 20 socket bolt, up from below\n   (head sits in the base pocket)'),
    ('plate', 'Bottom plate + 4 centre standoffs\n(base goes on BEFORE these standoffs)'),
    ('base', '2  Printed base fc_mount.stl\n   feet over the standoffs'),
    ('hold', '3  4 x M3 x 8 + washer OD 7\n   into the silver nuts'),
    ('grom', '1  4 x M3 FC grommet, pushed into the lips'),
    ('nut1', '1  Nylon nut on each grommet: snug,\n   rubber must not bulge (bolts = studs)'),
    ('esc', '4  4-in-1 ESC, arrow FORWARD,\n   battery pads to the rear'),
    ('spacer', '5  Nylon spacer %.1f mm on each bolt' % SPACER_H),
    ('fc', '6  Kakute H7, arrow FORWARD,\n   on its own 4 grommets\n   (ESC 8-pin cable plugged first)'),
    ('nut2', '7  Nylon nut on top: snug only'),
]


def exploded():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = parts()
    actors, anchors = [], {}
    for g, _, rgb, m, op in P:
        m = m.copy(); m.apply_translation((0, 0, EXPLODE[g])); actors.append(tm_actor(m, rgb, op))
    # anchor points for labels: right-front column for stack parts
    hx, hy = F.STACK, F.STACK
    anchors['bolts'] = (hx, -hy, Z['bolt_head_bot'] + 1.5 + EXPLODE['bolts'])
    anchors['plate'] = (50, -45, F.Z_PLATE_TOP + EXPLODE['plate'])
    anchors['base'] = (F.SILVER[0] + 3, -F.SILVER[1], F.Z_PLATE_TOP + 2 + EXPLODE['base'])
    anchors['hold'] = (F.SILVER[0], -F.SILVER[1], Z['lip_top'] + 2 + EXPLODE['hold'])
    anchors['grom'] = (hx + 3, -hy, Z['lip_top'] + 0.7 + EXPLODE['grom'])
    anchors['nut1'] = (hx + 2.7, -hy, Z['lip_top'] + 2.7 + EXPLODE['nut1'])
    anchors['esc'] = (ESC_W / 2, 0, Z['esc_bot'] + EXPLODE['esc'])
    anchors['spacer'] = (hx + 2.6, -hy, Z['esc_top'] + 2 + EXPLODE['spacer'])
    anchors['fc'] = (FC_W / 2, 0, Z['fc_bot'] + EXPLODE['fc'])
    anchors['nut2'] = (hx + 2.7, -hy, Z['nut_top'] - 1 + EXPLODE['nut2'])
    # dashed bolt axes through the 4 columns
    for x, y in HOLES:
        actors.append(line_actor((x, y, Z['bolt_head_bot'] + EXPLODE['bolts']), (x, y, Z['nut_top'] + EXPLODE['nut2'] + 4)))
    # front arrow on the plate
    fa = arrow(F.Z_PLATE_TOP + 0.05 + EXPLODE['plate'], 24, at_y=50, w=10)
    actors.append(tm_actor(fa, (1, 0.85, 0.2)))
    size = (1500, 1700)
    keys = [s[0] for s in STEPS]
    img, disp = render(actors, pos=(230, -160, 120), focal=(0, 0, 5), size=size, zoom=1.55,
                       label_pts=[anchors[k] for k in keys] + [(0, 58, F.Z_PLATE_TOP + EXPLODE['plate'])])
    # crop the render to its content, then put the labels in a column on the right
    ink = np.where((img[..., :3] < 245).any(axis=2))
    y0, y1 = max(ink[0].min() - 20, 0), ink[0].max() + 20
    x0, x1 = max(ink[1].min() - 20, 0), ink[1].max() + 20
    img = img[y0:y1, x0:x1]; disp = [(d[0] - x0, d[1] - y0 + 130) for d in disp]
    h, wimg = img.shape[0] + 130, img.shape[1]
    W = wimg + 620
    fig = plt.figure(figsize=(W / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img, extent=(0, wimg, h, 130)); ax.axis('off')
    ax.set_xlim(0, W); ax.set_ylim(h, 0)
    order = np.argsort([d[1] for d in disp[:-1]])
    ys = np.linspace(170, h - 50, len(order))
    for slot, i in zip(ys, order):
        dx, dy = disp[i]
        ax.annotate(STEPS[i][1], xy=(dx, dy), xytext=(wimg + 40, slot), fontsize=13, va='center',
                    arrowprops=dict(arrowstyle='-', color='0.3', lw=0.9, shrinkA=2, shrinkB=0))
        ax.plot([dx], [dy], 'o', ms=4, color='k')
    fx, fy = disp[-1]
    ax.text(fx + 130, fy - 40, 'FRONT (+y)', ha='center', fontsize=14, weight='bold', color='0.2')
    ax.text(30, 50, 'FC + ESC stack on fc_mount.stl (exploded, numbers = assembly order)',
            fontsize=17, weight='bold')
    ax.text(30, 95, 'Steps 1 on the bench; 2-3 before the 4 centre standoffs and the top plate go on',
            fontsize=13, color='0.25')
    out = os.path.join(RES, 'fc_stack_exploded.png'); fig.savefig(out, dpi=100); plt.close(fig); print(out)


def section():
    """One column cut in the x = 15.25 plane, drawn to scale (y across, z up)."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(11, 12))
    zp = F.Z_PLATE_TOP
    def R(y0, y1, z0, z1, c, ec='k', lw=0.8, hatch=None, alpha=1):
        ax.add_patch(Rectangle((y0, z0), y1 - y0, z1 - z0, fc=c, ec=ec, lw=lw, hatch=hatch, alpha=alpha))
    def sym(r0, r1, z0, z1, c, **k):        # a ring at the column axis (y = 0 here), both sides
        R(-r1, -r0, z0, z1, c, **k); R(r0, r1, z0, z1, c, **k)
    # plates (opening under the column)
    R(-14, -9, zp - 2, zp, C_PLATE); ax.text(-14, zp - 2.6, 'bottom plate\n(edge of the\ncentre opening)', fontsize=8, color='0.2', va='top')
    R(-14, 14, F.Z_TOP_UNDER, F.Z_TOP_UNDER + 2, C_PLATE); ax.text(0, F.Z_TOP_UNDER + 1, 'top plate (underside z +12.5)', color='w', ha='center', va='center', fontsize=9)
    # base post: lip + pocket + keel (cut)
    pr, kd = F.POST_OD / 2, F.KEEL_D
    sym(F.GROMMET_HOLE / 2, pr, Z['lip_bot'], Z['lip_top'], C_BASE, hatch='///')         # lip
    sym(F.POCKET_D / 2, pr, zp - kd, Z['lip_bot'], C_BASE, hatch='///')                  # post wall down to keel bottom
    # grommet
    f = G['flange_t']
    sym(1.6, G['flange_od'] / 2, Z['lip_bot'] - f, Z['lip_bot'], C_RUBBER)
    sym(1.6, 2.0, Z['lip_bot'], Z['lip_top'], C_RUBBER)
    sym(1.6, G['flange_od'] / 2, Z['lip_top'], Z['lip_top'] + f, C_RUBBER)
    # bolt
    R(-2.75, 2.75, Z['bolt_head_bot'], Z['bolt_head_bot'] + 3, C_STEEL)
    R(-1.5, 1.5, Z['bolt_head_bot'] + 3, Z['bolt_head_bot'] + 23, C_STEEL)
    # nut 1, ESC, spacer, FC grommet, FC, nut 2
    sym(1.5, 2.75, Z['lip_top'] + f, Z['esc_bot'], C_NYLON)
    R(-11, -2.0, Z['esc_bot'], Z['esc_top'], C_ESC); R(2.0, 11, Z['esc_bot'], Z['esc_top'], C_ESC)
    sym(1.6, 2.6, Z['esc_top'], Z['esc_top'] + SPACER_H, C_NYLON)
    sym(1.6, G['flange_od'] / 2, Z['fc_bot'] - f, Z['fc_bot'], C_RUBBER)
    sym(1.6, 2.0, Z['fc_bot'], Z['fc_top'], C_RUBBER)
    sym(1.6, G['flange_od'] / 2, Z['fc_top'], Z['fc_top'] + f, C_RUBBER)
    R(-11, -2.0, Z['fc_bot'], Z['fc_top'], C_FC); R(2.0, 11, Z['fc_bot'], Z['fc_top'], C_FC)
    sym(1.5, 2.75, Z['fc_top'] + f, Z['nut_top'], C_NYLON)
    ax.axvline(0, color='0.5', lw=0.6, ls='-.')
    # labels on the right with z
    lab = [
        (Z['nut_top'] - 1.2, 'nylon nut (snug only)'),
        (Z['fc_top'] + f / 2, 'FC grommet, top flange'),
        ((Z['fc_bot'] + Z['fc_top']) / 2, 'Kakute H7 (1.6 mm), arrow forward'),
        (Z['fc_bot'] - f / 2, 'FC grommet, bottom flange'),
        (Z['esc_top'] + SPACER_H / 2, 'nylon spacer %.1f mm' % SPACER_H),
        ((Z['esc_bot'] + Z['esc_top']) / 2, '4-in-1 ESC (1.6 mm), arrow forward'),
        (Z['lip_top'] + f + F.NYLON_NUT / 2, 'nylon nut: clamps the base grommet'),
        (Z['lip_top'] + f / 2, 'base grommet, top flange'),
        ((Z['lip_bot'] + Z['lip_top']) / 2, 'printed lip 1.6 mm, hole 4.0 (in the grommet groove)'),
        (Z['lip_bot'] - f / 2, 'base grommet, bottom flange'),
        (Z['bolt_head_bot'] + 1.5, 'M3 x 20 socket head, in the 9 mm pocket'),
        (zp - kd + 0.5, 'printed post / keel, open below'),
    ]
    ys = np.linspace(F.Z_TOP_UNDER - 1, zp - kd, len(lab))
    for yl, (z, t) in zip(ys, lab):
        ax.annotate(t, xy=(7.5 if 'keel' in t or 'lip' in t else 4.0, z), xytext=(16, yl),
                    va='center', fontsize=10, arrowprops=dict(arrowstyle='-', color='0.4', lw=0.7))
    ax.text(-13.5, zp - kd - 3.2, 'Rubber is the only path from the base to the boards: '
            'base -> grommet -> bolt/nut -> ESC -> spacer -> FC grommet -> FC.\n'
            'Hard-mount option: drop the base grommets, plain M3 nut on the lip. Nothing to reprint.',
            fontsize=9.5, color='0.25', va='top')
    ax.set_xlim(-15, 52); ax.set_ylim(zp - kd - 6, F.Z_TOP_UNDER + 3)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_ylabel('z, mm (plate frame, 0 = arm axis)')
    ax.set_title('One stack column, cut through the bolt axis (to scale, 6 mm ESC-FC gap)', fontsize=12, weight='bold')
    for s in ('top', 'right', 'bottom'):
        ax.spines[s].set_visible(False)
    out = os.path.join(RES, 'fc_stack_section.png'); fig.savefig(out, dpi=130, bbox_inches='tight'); plt.close(fig); print(out)

# ---------- one picture per step (assembled, the new part lifted above its place) ----------
STEP_LIST = [
    # (groups already in place, new groups, lift mm (negative = from below), show plate, title, note)
    (['base'], ['grom'], 12, False, 'Bước 1 (trên bàn): ấn 4 grommet cao su vào 4 lỗ tròn của đế in',
     'Lỗ Ø4 mm, gờ dày 1,6 mm nằm trong rãnh của grommet. Chặt quá: khoét lại bằng mũi khoan 4,0 mm'),
    (['base', 'grom'], ['bolts'], -22, False, 'Bước 2: luồn 4 bu-lông M3 x 20 từ DƯỚI lên qua grommet',
     'Đầu bu-lông nằm trong hốc Ø9 mm dưới gờ, không chạm nhựa'),
    (['base', 'grom', 'bolts'], ['nut1'], 14, False, 'Bước 3: vặn 4 đai ốc nylon lên grommet',
     'Vừa chặt, cao su không được phồng ra. 4 bu-lông giờ đứng như 4 cọc'),
    (['plate_bare'], ['base', 'grom', 'bolts', 'nut1'], 22, True, 'Bước 4: đặt đế lên tấm carbon dưới (CHƯA lắp 4 trụ đồng giữa)',
     'Mũi tên vàng = phía trước. 4 cọc nằm trên lỗ lớn giữa tấm'),
    (['plate_bare', 'base', 'grom', 'bolts', 'nut1'], ['hold'], 14, True, 'Bước 5: 4 bu-lông M3 x 8 + long đen OD 7 vào 4 đai ốc bạc',
     'Bắt chéo, vừa chặt (nhựa PETG bị rão nếu siết quá)'),
    (['plate_bare', 'base', 'grom', 'bolts', 'nut1', 'hold'], ['standoffs'], 18, True, 'Bước 6: lắp lại 4 trụ đồng giữa qua 4 lỗ lớn ở chân đế',
     'Trụ không chạm đế (hở 0,55 mm): lực ép giữa 2 tấm không đi qua nhựa'),
    (['plate', 'base', 'grom', 'bolts', 'nut1', 'hold'], ['esc'], 16, True, 'Bước 7: ESC 4-in-1 vào 4 cọc, mũi tên về TRƯỚC',
     'Pad pin ra phía sau. ESC nằm trên 4 đai ốc nylon'),
    (['plate', 'base', 'grom', 'bolts', 'nut1', 'hold', 'esc'], ['spacer'], 14, True, 'Bước 8: 4 ống nylon 4,5 mm vào 4 cọc',
     'Khe ESC-FC 6 mm = ống 4,5 + mép dưới grommet FC 1,5'),
    (['plate', 'base', 'grom', 'bolts', 'nut1', 'hold', 'esc', 'spacer'], ['fc'], 16, True, 'Bước 9: cắm dây 8 pin ESC-FC trước, rồi hạ Kakute H7 xuống',
     'FC có 4 grommet riêng của nó. Mũi tên về TRƯỚC'),
    (['plate', 'base', 'grom', 'bolts', 'nut1', 'hold', 'esc', 'spacer', 'fc'], ['nut2'], 14, True, 'Bước 10: 4 đai ốc nylon trên cùng, vừa chặt',
     'Xong. Để dây pin + dây motor có vòng chùng: dây căng sẽ "nối tắt" cao su'),
]


def step_parts():
    P = parts()
    out = {}
    for g, _, rgb, m, op in P:
        if g == 'plate':
            key = 'plate_bare' if rgb == C_PLATE else 'standoffs'
            out.setdefault(key, []).append((rgb, m))
        else:
            out.setdefault(g, []).append((rgb, m))
    out['plate'] = out['plate_bare'] + out['standoffs']
    return out


def render_fixed(actors, size, scale=46.0, focal=(0, 0, -2)):
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1)
    for a in actors:
        ren.AddActor(a)
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.AddRenderer(ren); w.SetSize(*size); w.SetMultiSamples(8)
    c = ren.GetActiveCamera(); d = np.array([230, -160, 120.0]); d = d / np.linalg.norm(d) * 500
    c.SetFocalPoint(*focal); c.SetPosition(*(np.array(focal) + d)); c.SetViewUp(0, 0, 1)
    c.ParallelProjectionOn(); c.SetParallelScale(scale); ren.ResetCameraClippingRange()
    w.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(w); f.ReadFrontBufferOff(); f.Update()
    return vtk_to_numpy(f.GetOutput().GetPointData().GetScalars()).reshape(size[1], size[0], -1)[::-1]


def steps():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SP = step_parts()
    size = (1000, 900)
    out_dir = os.path.join(RES, 'fc_stack_steps'); os.makedirs(out_dir, exist_ok=True)
    files = []
    for k, (have, new, lift, plate, title, note) in enumerate(STEP_LIST, 1):
        actors = []
        for g in have:
            for rgb, m in SP[g]:
                actors.append(tm_actor(m, rgb))
        for g in new:
            for rgb, m in SP[g]:
                mm = m.copy(); mm.apply_translation((0, 0, lift)); actors.append(tm_actor(mm, rgb))
        # dashed guides from the lifted part to its place
        guide = HOLES if not any(g in ('hold', 'standoffs') for g in new) else (
            F.mirror4(*F.SILVER) if 'hold' in new else F.mirror4(*F.STANDOFF))
        zr = {'base': Z['lip_top'], 'grom': Z['lip_top'], 'bolts': Z['bolt_head_bot'], 'nut1': Z['esc_bot'],
              'hold': Z['lip_top'], 'standoffs': F.Z_PLATE_TOP, 'esc': Z['esc_bot'], 'spacer': Z['esc_top'],
              'fc': Z['fc_bot'], 'nut2': Z['nut_top']}[new[-1] if new[0] != 'base' else 'base']
        if new[0] == 'base':
            zr = F.Z_PLATE_TOP
        for x, y in guide:
            actors.append(line_actor((x, y, zr), (x, y, zr + lift)))
        if plate:
            actors.append(tm_actor(arrow(F.Z_PLATE_TOP + 0.05, 24, at_y=50, w=10), (1, 0.85, 0.2)))
        late = 'esc' in have + new
        foc = (0, 0, 2) if late else ((0, 0, -2) if plate else (0, 0, -6))
        img = render_fixed(actors, size, scale=(44 if late else 52) if plate else 47, focal=foc)
        fig = plt.figure(figsize=(size[0] / 100, size[1] / 100 + 1.1), dpi=100)
        ax = fig.add_axes([0, 0, 1, size[1] / (size[1] + 110)]); ax.imshow(img); ax.axis('off')
        fig.text(0.02, 0.975, title, fontsize=15, weight='bold', va='top')
        fig.text(0.02, 0.935, note, fontsize=12, color='0.3', va='top')
        p = os.path.join(out_dir, 'step%02d.png' % k); fig.savefig(p, dpi=100); plt.close(fig); files.append(p)
    # final: assembled between the plates, side view, with the free height
    sheet(files)
    print('\n'.join(files))


def sheet(files):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ims = [plt.imread(f) for f in files]
    cols = 2; rows = (len(ims) + 1) // 2
    h, w = ims[0].shape[:2]
    fig = plt.figure(figsize=(cols * w / 100, rows * h / 100), dpi=60)
    for i, im in enumerate(ims):
        ax = fig.add_axes([(i % cols) / cols, 1 - (i // cols + 1) / rows, 1 / cols, 1 / rows]); ax.imshow(im); ax.axis('off')
    p = os.path.join(RES, 'fc_stack_steps.png'); fig.savefig(p, dpi=60); plt.close(fig); print(p)



if __name__ == '__main__':
    if 'steps' in sys.argv[1:]:
        steps()
    else:
        exploded()
        section()
        steps()
