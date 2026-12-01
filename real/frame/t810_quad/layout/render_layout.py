"""Pictures of the drone model (VTK, offscreen): results/layout_*.png.

  python3 layout/render_layout.py            # system python (needs python3-vtk9), after build_layout.py
"""
import os, sys
import numpy as np
import vtk
from vtk.util import numpy_support as ns
sys.path.insert(0, os.path.expanduser('~/.local/lib/cadpy'))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')

HIDE_SETS = {
    'all': (),
    'no_props': ('prop_disc',),
    'cage': ('prop_disc', 'battery', 'tray', 'plate_bot'),
}


def load_actors(glb):
    """(name, vtkActor) per geometry of the trimesh-written GLB, coloured from its face colours."""
    import trimesh
    sc = trimesh.load(glb)
    out = []
    for nm in sc.graph.nodes_geometry:
        T, gname = sc.graph[nm]
        g = sc.geometry[gname].copy(); g.apply_transform(T)
        pts = vtk.vtkPoints(); pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(g.vertices, dtype=np.float64), deep=1))
        f = np.hstack([np.full((len(g.faces), 1), 3), g.faces]).astype(np.int64).ravel()
        cells = vtk.vtkCellArray(); cells.SetCells(len(g.faces), ns.numpy_to_vtkIdTypeArray(f, deep=1))
        pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
        nrm = vtk.vtkPolyDataNormals(); nrm.SetInputData(pd); nrm.SetFeatureAngle(35); nrm.Update()
        m = vtk.vtkPolyDataMapper(); m.SetInputConnection(nrm.GetOutputPort())
        a = vtk.vtkActor(); a.SetMapper(m)
        try:
            c = np.asarray(g.visual.face_colors[0], float) / 255.0
        except Exception:
            c = np.array([0.6, 0.6, 0.6, 1.0])
        a.GetProperty().SetColor(*c[:3]); a.GetProperty().SetOpacity(c[3])
        a.GetProperty().SetSpecular(0.15); a.GetProperty().SetDiffuse(0.85); a.GetProperty().SetAmbient(0.15)
        out.append((nm, a))
    return out


def render(views, hide=(), size=(1400, 1000), tag='all', xray=()):
    glb = os.path.join(OUT, 'drone_layout.glb')
    pairs = load_actors(glb)
    for v in views:
        rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(*size)
        ren = vtk.vtkRenderer(); ren.SetBackground(0.96, 0.95, 0.93); rw.AddRenderer(ren)
        ren.SetUseFXAA(True)
        for nm, a in pairs:
            if any(nm.startswith(h) for h in hide):
                continue
            a2 = vtk.vtkActor(); a2.ShallowCopy(a); a2.SetProperty(vtk.vtkProperty()); a2.GetProperty().DeepCopy(a.GetProperty())
            if nm.startswith('prop_disc'):
                a2.GetProperty().SetOpacity(0.18)
            if any(nm.startswith(h) for h in xray):
                a2.GetProperty().SetOpacity(0.25)
            ren.AddActor(a2)
        cam = ren.GetActiveCamera()
        name, pos, up, zoom = v
        cam.SetFocalPoint(0, 0, -90); cam.SetPosition(*pos); cam.SetViewUp(*up)
        if pos[0] == 0 and pos[1] == 0 or name in ('front', 'side', 'top', 'under', 'rear'):
            cam.ParallelProjectionOn()
        ren.ResetCamera(); cam.Zoom(zoom)
        light = vtk.vtkLight(); light.SetLightTypeToCameraLight(); light.SetIntensity(0.6); ren.AddLight(light)
        rw.Render()
        w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.Update()
        wr = vtk.vtkPNGWriter(); wr.SetFileName(os.path.join(RES, 'layout_%s_%s.png' % (tag, name)))
        wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()
        print('->', 'results/layout_%s_%s.png' % (tag, name))


if __name__ == '__main__' and len(sys.argv) == 1:
    V = [('iso', (900, -1100, 500), (0, 0, 1), 1.25),
         ('iso_front', (900, 1100, 350), (0, 0, 1), 1.25),
         ('front', (0, 3000, -90), (0, 0, 1), 1.3),
         ('side', (3000, 0, -90), (0, 0, 1), 1.3),
         ('top', (0, 0, 3000), (0, 1, 0), 1.3),
         ('under', (0, 0, -3000), (0, 1, 0), 1.3)]
    render(V, hide=(), tag='all')
    render([('iso', (700, -800, 250), (0, 0, 1), 2.2), ('iso_front', (650, 800, 150), (0, 0, 1), 2.2),
            ('side', (3000, 0, -60), (0, 0, 1), 2.4)],
           hide=('prop_disc', 'leg', 'foot', 'motor', 'arm_'), tag='core', xray=('plate_bot', 'plate_top'))
    render([('iso', (700, -800, -250), (0, 0, 1), 2.4), ('under', (0, 0, -3000), (0, 1, 0), 2.6)],
           hide=('prop_disc', 'leg', 'foot', 'motor', 'arm_', 'battery', 'tray'), tag='cage')


def parts_sheet():
    """One picture per printable part (print orientation) -> results/layout_parts.png."""
    import trimesh
    from PIL import Image
    names = ['front_wall', 'd430_hanger', 'mid_wall', 'side_wall_R', 'side_wall_L', 'lidar_mast', 'lidar_fit_ring', 'gps_pedestal', 'ups_frame',
             'leg_joint_splay12', 'tray_fr4_reference']
    names = [n for n in names if os.path.exists(os.path.join(OUT, 'print', n + '.stl'))]
    tiles = []
    for nm in names:
        t = trimesh.load(os.path.join(OUT, 'print', nm + '.stl'))
        pts = vtk.vtkPoints(); pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(t.vertices, dtype=np.float64), deep=1))
        f = np.hstack([np.full((len(t.faces), 1), 3), t.faces]).astype(np.int64).ravel()
        cells = vtk.vtkCellArray(); cells.SetCells(len(t.faces), ns.numpy_to_vtkIdTypeArray(f, deep=1))
        pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
        nrm = vtk.vtkPolyDataNormals(); nrm.SetInputData(pd); nrm.SetFeatureAngle(35)
        mp = vtk.vtkPolyDataMapper(); mp.SetInputConnection(nrm.GetOutputPort())
        a = vtk.vtkActor(); a.SetMapper(mp)
        col = (0.80, 0.75, 0.47) if nm.startswith('tray') else (0.84, 0.66, 0.43)
        a.GetProperty().SetColor(*col); a.GetProperty().SetSpecular(0.2)
        rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(600, 500)
        ren = vtk.vtkRenderer(); ren.SetBackground(0.96, 0.95, 0.93); rw.AddRenderer(ren); ren.AddActor(a)
        c = t.bounds.mean(0); cam = ren.GetActiveCamera(); cam.SetFocalPoint(*c)
        cam.SetPosition(c[0] + 300, c[1] - 380, c[2] + 320); cam.SetViewUp(0, 0, 1)
        ren.ResetCamera(); cam.Zoom(1.3)
        txt = vtk.vtkTextActor(); txt.SetInput('%s  %.0f x %.0f x %.0f mm' % (nm, *t.extents))
        txt.GetTextProperty().SetFontSize(16); txt.GetTextProperty().SetColor(0.1, 0.1, 0.1); txt.SetPosition(8, 8)
        ren.AddActor2D(txt)
        rw.Render()
        w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.Update()
        img = ns.vtk_to_numpy(w2i.GetOutput().GetPointData().GetScalars()).reshape(500, 600, -1)[::-1, :, :3]
        tiles.append(img)
    tiles += [np.full_like(tiles[0], 245)] * (-len(tiles) % 4)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    Image.fromarray(np.vstack(rows).astype(np.uint8)).save(os.path.join(RES, 'layout_parts.png'))
    print('-> results/layout_parts.png')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'parts':
    parts_sheet()


def exploded():
    """Exploded view of the centre stack -> results/layout_exploded.png."""
    glb = os.path.join(OUT, 'drone_layout.glb')
    pairs = load_actors(glb)
    off = [('lidar', 110), ('lidar_mast', 70), ('gps', 70), ('plate_top', 40), ('telemetry', 0), ('rx', 0),
           ('fc_esc', 0), ('plate_bot', 0), ('arm_clamps', 20), ('front_wall', -50), ('d430_hanger', -50), ('mid_wall', -50), ('side_wall', -50), ('cage_standoffs', -50),
           ('d430', -50), ('wfb', -50), ('buck', -50), ('jetson', -110), ('ups', -110), ('ups_frame', -110),
           ('tray', -150), ('battery', -200)]
    hide = ('prop_disc', 'leg', 'foot', 'motor', 'arm_', 'rod_', 'rods_pod', 'usb')
    rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(1300, 1500)
    ren = vtk.vtkRenderer(); ren.SetBackground(0.96, 0.95, 0.93); rw.AddRenderer(ren)
    for nm, a in pairs:
        if nm.startswith(hide):
            continue
        dz = None
        for pre, d in sorted(off, key=lambda t: -len(t[0])):
            if nm.startswith(pre):
                dz = d; break
        if dz is None:
            continue
        a2 = vtk.vtkActor(); a2.ShallowCopy(a); a2.SetPosition(0, 0, dz)
        ren.AddActor(a2)
    cam = ren.GetActiveCamera(); cam.SetFocalPoint(0, 0, -60); cam.SetPosition(700, -900, 300); cam.SetViewUp(0, 0, 1)
    ren.ResetCamera(); cam.Zoom(1.35)
    light = vtk.vtkLight(); light.SetLightTypeToCameraLight(); light.SetIntensity(0.6); ren.AddLight(light)
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(os.path.join(RES, 'layout_exploded.png'))
    wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()
    print('-> results/layout_exploded.png')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'exploded':
    exploded()


def leg_closeup():
    glb = os.path.join(OUT, 'drone_layout.glb')
    pairs = load_actors(glb)
    keep = ('arm_front-right', 'leg_cap_front-right', 'leg_joints_splay', 'leg_front-right', 'arm_clamps', 'plate_',
            'motor_front-right', 'motor_mount_front-right', 'foot_front-right')
    rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(1200, 900)
    ren = vtk.vtkRenderer(); ren.SetBackground(0.96, 0.95, 0.93); rw.AddRenderer(ren)
    for nm, a in pairs:
        if nm.startswith(keep):
            a2 = vtk.vtkActor(); a2.ShallowCopy(a); ren.AddActor(a2)
    cam = ren.GetActiveCamera(); cam.SetFocalPoint(110, 110, -60); cam.SetPosition(380, -120, 60); cam.SetViewUp(0, 0, 1)
    cam.SetViewAngle(30); cam.SetDistance(330)
    light = vtk.vtkLight(); light.SetLightTypeToCameraLight(); light.SetIntensity(0.6); ren.AddLight(light)
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(os.path.join(RES, 'layout_leg_joint.png'))
    wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()
    print('-> results/layout_leg_joint.png')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'leg':
    leg_closeup()


def rear_view():
    glb = os.path.join(OUT, 'drone_layout.glb')
    pairs = load_actors(glb)
    hide = ('prop_disc', 'leg', 'foot', 'motor', 'arm_', 'rods_pod', 'rod_', 'plate_top', 'lidar', 'gps')
    rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(1300, 900)
    ren = vtk.vtkRenderer(); ren.SetBackground(0.96, 0.95, 0.93); rw.AddRenderer(ren)
    for nm, a in pairs:
        if not nm.startswith(hide):
            a2 = vtk.vtkActor(); a2.ShallowCopy(a); ren.AddActor(a2)
    cam = ren.GetActiveCamera(); cam.SetFocalPoint(0, -60, -55); cam.SetPosition(250, -420, -150); cam.SetViewUp(0, 0, 1)
    cam.SetViewAngle(30); ren.ResetCamera(); cam.Zoom(1.9)
    light = vtk.vtkLight(); light.SetLightTypeToCameraLight(); light.SetIntensity(0.6); ren.AddLight(light)
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(os.path.join(RES, 'layout_rear.png')); wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()
    print('-> results/layout_rear.png')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'rear':
    rear_view()
