"""Step-by-step pictures for mounting the cage walls and tray (VTK, offscreen): results/wall_guide/step_*.png.

  python3 layout/wall_guide_render.py      # system python (python3-vtk9), after build_layout.py

Reads out/layout/drone_layout.glb and the bolt points in layout/layout.py, so the pictures follow
the model when either changes. Bolts are drawn pulled out of their holes along their axis, with a
thin line to the hole, colour-coded by type (the guide page has the legend):
  red     M3 x 10        wall flange -> plate spacer, from below
  blue    M3 x 8         from below into a gold/silver nut or spacer, and the top plate bolts from above
  orange  M3 x 12 + nyloc side-wall lobe holes, head inside the plate sandwich, nyloc under the flange
  purple  M3 x 10 button tray -> wall feet, from below; grey nuts in the feet's slots
The frame is drawn upside down (as it sits on the bench) for the wall steps.
"""
import os, sys
import numpy as np
import vtk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser('~/.local/lib/cadpy'))
import layout as L                       # noqa: E402
from render_layout import load_actors    # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results', 'wall_guide')
os.makedirs(RES, exist_ok=True)

Z_BOT = -14.5            # bottom plate underside
Z_BOT_TOP = -12.5        # bottom plate top
Z_TOP = 14.5             # top plate top
Z_FL = Z_BOT - 3.0       # wall flange underside
Z_TRAY_BOT = -68.5
Z_TRAY_TOP = -66.5

RED = (0.85, 0.18, 0.15)
BLUE = (0.15, 0.42, 0.85)
ORANGE = (0.95, 0.55, 0.05)
PURPLE = (0.55, 0.25, 0.75)
NUTC = (0.05, 0.70, 0.62)      # teal so the nuts stand out from the grey walls
NEW = (0.98, 0.62, 0.20)
DONE = (0.80, 0.78, 0.74)
BG = (0.96, 0.95, 0.93)

HIDE = ('prop_disc', 'leg', 'foot', 'motor_', 'arm_front', 'arm_rear', 'rods_pod', 'battery', 'telemetry', 'rx', 'buck', 'wfb', 'gps', 'lidar')
PAIRS = load_actors(os.path.join(OUT, 'drone_layout.glb'))


def _actor(src_or_pd, color, T=None, opacity=1.0):
    m = vtk.vtkPolyDataMapper()
    if isinstance(src_or_pd, vtk.vtkPolyData):
        m.SetInputData(src_or_pd)
    else:
        m.SetInputConnection(src_or_pd.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m)
    a.GetProperty().SetColor(*color); a.GetProperty().SetOpacity(opacity)
    a.GetProperty().SetSpecular(0.3); a.GetProperty().SetAmbient(0.2)
    if T is not None:
        a.SetUserTransform(T)
    return a


def cyl_z(x, y, z0, z1, r, color, res=24):
    """Cylinder along z from z0 to z1 (vtkCylinderSource is along y)."""
    c = vtk.vtkCylinderSource(); c.SetRadius(r); c.SetHeight(abs(z1 - z0)); c.SetResolution(res); c.CappingOn()
    T = vtk.vtkTransform(); T.Translate(x, y, (z0 + z1) / 2); T.RotateX(90)
    return _actor(c, color, T)


def line(p0, p1, color):
    s = vtk.vtkLineSource(); s.SetPoint1(*p0); s.SetPoint2(*p1)
    a = _actor(s, color); a.GetProperty().SetLineWidth(2.5); a.GetProperty().SetLineStipplePattern(0xF0F0)
    return a


def bolt(x, y, z_surf, L_mm, up, color, gap=9.0, button=False):
    """Bolt going INTO a surface at z_surf, travelling +z (up=True, inserted from below) or -z.
    Drawn pulled back `gap` mm from the surface with a guide line."""
    s = 1 if up else -1
    tip = z_surf - s * gap
    head0 = tip - s * L_mm
    hh = 1.7 if button else 3.0
    hr = 2.85 if button else 2.75
    acts = [cyl_z(x, y, min(tip, head0), max(tip, head0), 1.5, color),
            cyl_z(x, y, min(head0, head0 - s * hh), max(head0, head0 - s * hh), hr, color),
            line((x, y, tip), (x, y, z_surf + s * 1.0), color)]
    return acts


def nut(x, y, z, color=NUTC, h=2.4):
    return cyl_z(x, y, z - h / 2, z + h / 2, 3.18, color, res=6)


def nyloc(x, y, z_surf, gap=9.0):
    """Nyloc under a flange (z_surf = flange underside), pulled down by gap."""
    z = z_surf - gap
    return [nut(x, y, z - 1.2, ORANGE, 2.4), cyl_z(x, y, z - 4.0, z - 2.4, 2.6, (0.95, 0.95, 0.9)),
            line((x, y, z), (x, y, z_surf - 0.5), ORANGE)]


class label:
    """Text drawn on top of everything at the screen position of a world point."""
    def __init__(self, text, pos, color=(0.1, 0.1, 0.1), size=26):
        self.text, self.pos, self.color, self.size = text, pos, color, size

    def actor(self):
        t = vtk.vtkTextActor(); t.SetInput(self.text)
        c = t.GetPositionCoordinate(); c.SetCoordinateSystemToWorld(); c.SetValue(*self.pos)
        tp = t.GetTextProperty(); tp.SetFontSize(self.size); tp.SetColor(*self.color); tp.SetBold(True)
        tp.SetBackgroundColor(1, 1, 1); tp.SetBackgroundOpacity(0.85); tp.SetJustificationToCentered()
        tp.SetVerticalJustificationToCentered(); tp.SetFrame(True); tp.SetFrameColor(*self.color)
        return t


def front_arrow(z):
    a = vtk.vtkArrowSource(); a.SetTipLength(0.3); a.SetShaftRadius(0.04); a.SetTipRadius(0.1)
    T = vtk.vtkTransform(); T.Translate(0, 112, z); T.RotateZ(90); T.Scale(45, 45, 45)
    return [_actor(a, (0.75, 0.1, 0.1), T), label('FRONT', (0, 170, z), (0.75, 0.1, 0.1))]


def scene(new=(), done=(), hide_extra=(), ghost=(), extra=(), offsets=None):
    """Model actors: `new` parts in orange, `done` in light grey, `ghost` see-through, frame dark.
    Wall/tray/payload parts not in new/done are hidden."""
    cage_parts = ('front_wall', 'mid_wall', 'side_wall_L', 'side_wall_R', 'tray', 'jetson', 'ups', 'ups_frame',
                  'd430', 'plate_spacers')
    acts = []
    for nm, a in PAIRS:
        if nm.startswith(HIDE) or nm.startswith(tuple(hide_extra)):
            continue
        is_new = nm.startswith(tuple(new)) if new else False
        is_done = nm.startswith(tuple(done)) if done else False
        if nm.startswith(cage_parts) and not (is_new or is_done):
            continue
        a2 = vtk.vtkActor(); a2.ShallowCopy(a); a2.SetProperty(vtk.vtkProperty()); a2.GetProperty().DeepCopy(a.GetProperty())
        if is_new:
            a2.GetProperty().SetColor(*NEW)
        elif is_done and nm.startswith(('front_wall', 'mid_wall', 'side_wall', 'tray')):
            a2.GetProperty().SetColor(*DONE)
        if nm.startswith(tuple(ghost)):
            a2.GetProperty().SetOpacity(0.22)
        if offsets:
            for pre, d in offsets.items():
                if nm.startswith(pre):
                    a2.SetPosition(*d)
        acts.append(a2)
    return acts + list(extra)


def shoot(name, acts, cam_pos, focal, up, view_angle=26.0, size=(1400, 1000), dist=None):
    rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(*size)
    ren = vtk.vtkRenderer(); ren.SetBackground(*BG); ren.SetUseFXAA(True); rw.AddRenderer(ren)
    for a in acts:
        if isinstance(a, label):
            ren.AddActor2D(a.actor())
        else:
            ren.AddActor(a)
    d = np.asarray(cam_pos, float); d = d / np.linalg.norm(d) * (dist or 620.0)
    cam = ren.GetActiveCamera(); cam.SetFocalPoint(*focal); cam.SetPosition(*(np.asarray(focal) + d)); cam.SetViewUp(*up)
    cam.SetViewAngle(view_angle)
    ren.ResetCameraClippingRange()
    light = vtk.vtkLight(); light.SetLightTypeToCameraLight(); light.SetIntensity(0.55); ren.AddLight(light)
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(os.path.join(RES, name + '.png'))
    wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()
    print('-> results/wall_guide/%s.png' % name)


# camera presets: upside down (frame on its top plate, looking down at the bottom plate)
F_DOWN = (0, 10, -40)
C_DOWN = (520, 640, -560)       # front-right, from below the drone (= above the bench)
UP_DOWN = (0, 0, -1)
F_UP = (0, 10, -25)
C_UP = (560, -640, 420)          # rear-right, from above
UP_UP = (0, 0, 1)

mirror = lambda pts: [(sx * x, y) for x, y in pts for sx in (1, -1)]
SW_PLATE = mirror(L.SW_PLATE_BOLTS)
SW_STANDOFF = [p for p in SW_PLATE if abs(abs(p[0]) - 84.6) < 0.1]
SW_LOBE = [p for p in SW_PLATE if p not in SW_STANDOFF]
FW_STANDOFF = [p for p in L.FW_PLATE_BOLTS if abs(p[1] - 98.5) < 0.1]
FW_SILVER = [p for p in L.FW_PLATE_BOLTS if p not in FW_STANDOFF]
MW_STANDOFF = [p for p in L.MW_PLATE_BOLTS if abs(p[0]) > 50]
CENTRE = [p for p in L.PLATE_SPACERS if abs(p[0]) < 20 and abs(abs(p[1]) - 34.55) < 0.1]
TOP_BOLTS = [p for p in L.PLATE_SPACERS if p not in CENTRE]   # the 4 centre ones take the lidar mast later
SW_TRAY = mirror(L.SW_TRAY_BOLTS)
ALL_TRAY = list(L.FW_TRAY_BOLTS) + list(L.MW_TRAY_BOLTS) + SW_TRAY


def step1_overview():
    off = {'front_wall': (0, 0, -60), 'mid_wall': (0, 0, -60), 'side_wall': (0, 0, -60), 'tray': (0, 0, -130),
           'jetson': (0, 0, -130), 'ups': (0, 0, -130), 'd430': (0, 0, -60)}
    acts = scene(new=('front_wall', 'mid_wall', 'side_wall', 'tray', 'plate_spacers'), done=('jetson', 'ups', 'd430'),
                 offsets=off)
    acts += [label('front wall', (0, 130, -120)), label('middle wall', (0, -10, -110)),
             label('side wall R (+x)', (125, -40, -110)), label('side wall L', (-125, -40, -110)),
             label('tray (Jetson + UPS on it)', (0, -110, -215)), label('12 spacers between the plates', (0, -125, 30))]
    acts += front_arrow(20)
    shoot('step_0_overview', acts, (620, -760, 260), (0, 0, -80), UP_UP, view_angle=30, dist=820)


def step1_spacers():
    acts = scene(new=('plate_spacers',), ghost=('plate_top',))
    for x, y in TOP_BOLTS:
        acts += bolt(x, y, Z_TOP, 8, up=False, color=BLUE)
    for x, y in CENTRE:
        acts.append(label('lidar', (x, y, 40), (0.4, 0.4, 0.4), 18))
    acts += front_arrow(Z_TOP)
    shoot('step_1_spacers', acts, C_UP, F_UP, UP_UP)


def step2_front():
    acts = scene(new=('front_wall',), done=('plate_spacers',))
    for x, y in FW_STANDOFF:
        acts += bolt(x, y, Z_FL, 10, up=True, color=RED)
    for x, y in FW_SILVER:
        acts += bolt(x, y, Z_FL, 8, up=True, color=BLUE)
    acts += front_arrow(Z_BOT)
    shoot('step_2_front_wall', acts, C_DOWN, (0, 60, -40), UP_DOWN)


def step3_mid():
    acts = scene(new=('mid_wall',), done=('plate_spacers', 'front_wall'))
    for x, y in MW_STANDOFF:
        acts += bolt(x, y, Z_FL, 10, up=True, color=RED)
    acts += front_arrow(Z_BOT)
    shoot('step_3_mid_wall', acts, C_DOWN, F_DOWN, UP_DOWN)


def step4_sides():
    acts = scene(new=('side_wall',), done=('plate_spacers', 'front_wall', 'mid_wall'))
    for x, y in SW_STANDOFF:
        acts += bolt(x, y, Z_FL, 10, up=True, color=RED)
    for x, y in SW_LOBE:
        acts += bolt(x, y, Z_BOT_TOP, 12, up=False, color=ORANGE, gap=6.0)   # head inside the sandwich
        acts += nyloc(x, y, Z_FL)
    acts += front_arrow(Z_BOT)
    shoot('step_4_side_walls', acts, C_DOWN, F_DOWN, UP_DOWN)
    # close-up of the right wall's flange
    acts2 = scene(new=('side_wall_R',), done=('plate_spacers', 'front_wall', 'mid_wall', 'side_wall_L'),
                  ghost=('plate_top',))
    for x, y in [p for p in SW_STANDOFF if p[0] > 0]:
        acts2 += bolt(x, y, Z_FL, 10, up=True, color=RED)
    for x, y in [p for p in SW_LOBE if p[0] > 0]:
        acts2 += bolt(x, y, Z_BOT_TOP, 12, up=False, color=ORANGE, gap=6.0)
        acts2 += nyloc(x, y, Z_FL)
    shoot('step_4b_side_wall_closeup', acts2, (330, 160, -150), (88, 0, -20), UP_DOWN, view_angle=30, dist=300)


def step5_centre():
    acts = scene(done=('plate_spacers', 'front_wall', 'mid_wall', 'side_wall'))
    for x, y in CENTRE:
        acts += bolt(x, y, Z_BOT, 8, up=True, color=BLUE)
    acts += front_arrow(Z_BOT)
    shoot('step_5_centre_bolts', acts, C_DOWN, F_DOWN, UP_DOWN)


def step6_nuts():
    acts = scene(done=('plate_spacers', 'front_wall', 'mid_wall', 'side_wall'))
    zn = Z_TRAY_TOP + 3.0 + 1.2
    for x, y in SW_TRAY:
        sx = 1 if x > 0 else -1
        p0 = (x - sx * 16, y, zn)
        acts += [nut(*p0), line(p0, (x, y, zn), (0.3, 0.3, 0.3))]
    for x, y in L.MW_TRAY_BOLTS:
        p0 = (x, y + 16, zn)
        acts += [nut(*p0), line(p0, (x, y, zn), (0.3, 0.3, 0.3))]
    for x, y in L.FW_TRAY_BOLTS:
        p0 = (x, y, Z_TRAY_TOP + 3.0 + 14)
        acts += [nut(*p0), line(p0, (x, y, Z_TRAY_TOP + 3.0 + 1.2), (0.3, 0.3, 0.3))]
    acts += front_arrow(Z_BOT)
    shoot('step_6_nuts', acts, (300, -420, -620), (0, 20, -55), UP_DOWN, view_angle=30, dist=500)


def step7_tray():
    acts = scene(new=('tray',), done=('plate_spacers', 'front_wall', 'mid_wall', 'side_wall', 'jetson', 'ups'))
    for x, y in ALL_TRAY:
        acts += bolt(x, y, Z_TRAY_BOT, 10, up=True, color=PURPLE, gap=14.0, button=True)
    acts += front_arrow(Z_BOT)
    shoot('step_7_tray', acts, C_DOWN, (0, 10, -55), UP_DOWN)


def step8_done():
    acts = scene(done=('plate_spacers', 'front_wall', 'mid_wall', 'side_wall', 'tray', 'jetson', 'ups', 'd430'))
    acts += front_arrow(Z_TOP)
    shoot('step_8_done', acts, (560, 700, 200), (0, 10, -40), UP_UP)


if __name__ == '__main__' and len(sys.argv) == 1:
    step1_overview(); step1_spacers(); step2_front(); step3_mid(); step4_sides(); step5_centre()
    step6_nuts(); step7_tray(); step8_done()


def d430_screws(gap=10.0):
    """2 x M3 x 6 into the D430's back threads (45 mm apart), drawn pulled back along the camera's axis."""
    acts = []
    for x in (-22.5, 22.5):
        for y0, y1, r in ((-12.5 - gap - 6.0, -12.5 - gap, 1.5), (-12.5 - gap - 9.0, -12.5 - gap - 6.0, 2.75)):
            c = vtk.vtkCylinderSource(); c.SetRadius(r); c.SetHeight(y1 - y0); c.SetResolution(24)
            T = vtk.vtkTransform(); T.Translate(*L.D430_C); T.RotateX(-L.D430_PITCH); T.Translate(x, (y0 + y1) / 2, 0)
            acts.append(_actor(c, BLUE, T))
        s = vtk.vtkLineSource(); s.SetPoint1(x, -12.5 - gap, 0); s.SetPoint2(x, -12.5, 0)
        T = vtk.vtkTransform(); T.Translate(*L.D430_C); T.RotateX(-L.D430_PITCH)
        a = _actor(s, BLUE, T); a.GetProperty().SetLineWidth(2.5); a.GetProperty().SetLineStipplePattern(0xF0F0)
        acts.append(a)
    return acts


def step9_d430():
    # camera pulled forward out of the cradle, right side up, from the front-right
    off = {'d430': (0, 45, 0)}
    acts = scene(new=('d430',), done=('front_wall', 'mid_wall', 'side_wall', 'plate_spacers'), offsets=off)
    acts += [label('D430 (lenses forward)', (0, 160, -10)), label('cradle: back wall + 6 mm lips', (-70, 90, -75), size=20)]
    acts += front_arrow(Z_TOP)
    shoot('step_9a_d430_in', acts, (380, 560, 200), (0, 110, -40), UP_UP, view_angle=30, dist=300)
    # seated, seen from inside the cage (behind the front wall): the 2 screws through the access holes
    acts2 = scene(new=('d430',), done=('front_wall',), hide_extra=('plate_top', 'arm_clamps', 'fc_esc'))
    acts2 += d430_screws()
    acts2 += [label('2 x M3 x 6 + washer, from inside the cage', (0, 80, -75), BLUE, 22)]
    shoot('step_9b_d430_screws', acts2, (-260, -420, 30), (0, 92, -42), UP_UP, view_angle=30, dist=250)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'd430':
    step9_d430()
