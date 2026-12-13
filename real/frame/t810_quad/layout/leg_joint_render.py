"""Pictures of the leg T-joint: results/leg_joint_v3.png (on the tubes with both retaining screws,
the split face of half B, both halves as printed).

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/leg_joint_render.py
"""
import os, sys, tempfile
import numpy as np
import vtk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import leg_joint as J

TMP = tempfile.mkdtemp(prefix='ljr_')


def stl(wp, name):
    import cadquery as cq
    f = os.path.join(TMP, name + '.stl')
    cq.exporters.export(wp, f, tolerance=0.02, angularTolerance=0.1)
    return f


def actor(path, rgb, opacity=1.0):
    r = vtk.vtkSTLReader(); r.SetFileName(path)
    n = vtk.vtkPolyDataNormals(); n.SetInputConnection(r.GetOutputPort()); n.SetFeatureAngle(35)
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(n.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(*rgb); a.GetProperty().SetOpacity(opacity)
    return a


def view(actors, pos, up, viewport, w, title, focal=(0, 0, -10), zoom=1.25):
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1); ren.SetViewport(*viewport)
    for a in actors:
        ren.AddActor(a)
    t = vtk.vtkTextActor(); t.SetInput(title); t.GetTextProperty().SetColor(0, 0, 0); t.GetTextProperty().SetFontSize(20)
    t.SetPosition(12, 12); ren.AddViewProp(t)
    c = ren.GetActiveCamera(); c.SetFocalPoint(*focal); c.SetPosition(*pos); c.SetViewUp(*up)
    ren.ResetCamera(); c.Zoom(zoom)
    w.AddRenderer(ren)


def main():
    import cadquery as cq
    V = cq.Vector
    d, e = J.leg_dirs()
    a = J.build_half(J.P, pin='head')
    b = J.build_half(J.P, pin='nut')
    fa = stl(a, 'A'); fb = stl(b.mirror('XZ'), 'B'); fb_face = stl(b, 'B_face')
    t0 = J.leg_top_t()
    cyl = lambda r, p0, dv, h: cq.Workplane(obj=cq.Solid.makeCylinder(r, h, V(*p0), V(*dv)))
    arm = cyl(J.TUBE_R, (-45, 0, 0), (1, 0, 0), 90)
    leg = cyl(J.TUBE_R, tuple(t0 * d), tuple(d), 70)
    fa_t, fl_t = stl(arm, 'arm'), stl(leg, 'leg')
    y_head, y_nut = J.pin_seats(J.P)
    scr = None
    for _, x, z, _f in J.pins():
        s = cyl(1.5, (x, -(y_nut + J.GAP + 1.7), z), (0, 1, 0), 25).union(
            cyl(2.75, (x, y_head + J.GAP, z), (0, 1, 0), 3))
        scr = s if scr is None else scr.union(s)
    fs = stl(scr, 'screws')
    petg, petg2, carbon, steel = (0.95, 0.55, 0.15), (0.85, 0.42, 0.1), (0.2, 0.2, 0.2), (0.25, 0.45, 0.85)
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetSize(2400, 760)
    view([actor(fa, petg), actor(fb, petg2), actor(fa_t, carbon), actor(fl_t, carbon), actor(fs, steel)],
         (60, 180, 40), (0, 0, 1), (0, 0, 1 / 3, 1), w, 'A side: arm + leg screws (blue), <- motor')
    view([actor(fb_face, petg), actor(fl_t, carbon, 0.35), actor(fa_t, carbon, 0.35)], (0, -200, 0), (0, 0, 1),
         (1 / 3, 0, 2 / 3, 1), w, 'B split face: arm + leg screw holes, leg end butts on the arm')
    pa = stl(J.to_print(a, 'A').translate((-25, 0, 0)), 'pA'); pb = stl(J.to_print(b, 'B').translate((25, 0, 0)), 'pB')
    view([actor(pa, petg), actor(pb, petg2)], (40, -120, 140), (0, 0, 1), (2 / 3, 0, 1, 1), w,
         'print: split face on the bed (A head seats, B nut traps)', focal=(0, 0, 5))
    w.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(w); f.Update()
    out = os.path.join(J.RES, 'leg_joint_v3.png')
    wr = vtk.vtkPNGWriter(); wr.SetFileName(out); wr.SetInputConnection(f.GetOutputPort()); wr.Write()
    print(out)


if __name__ == '__main__':
    main()
