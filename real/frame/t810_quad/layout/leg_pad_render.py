"""Pictures of the leg foot pad: results/leg_pad.png (mounted on a leg stub with foam, print orientation).

  python3 layout/leg_pad_render.py      # system python (python3-vtk9), after leg_pad.py
"""
import os
import vtk

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')


def actor(path, rgb, opacity=1.0):
    r = vtk.vtkSTLReader(); r.SetFileName(path)
    n = vtk.vtkPolyDataNormals(); n.SetInputConnection(r.GetOutputPort()); n.SetFeatureAngle(35)
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(n.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(*rgb); a.GetProperty().SetOpacity(opacity)
    return a


def view(actors, pos, up, viewport, w, title, focal=(0, 0, 0)):
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1); ren.SetViewport(*viewport)
    for a in actors:
        ren.AddActor(a)
    t = vtk.vtkTextActor(); t.SetInput(title); t.GetTextProperty().SetColor(0, 0, 0); t.GetTextProperty().SetFontSize(22)
    t.SetPosition(12, 12); ren.AddActor2D(t)
    c = ren.GetActiveCamera(); c.SetPosition(*pos); c.SetFocalPoint(*focal); c.SetViewUp(*up)
    ren.ResetCamera(); c.Zoom(1.2)
    w.AddRenderer(ren)


def main():
    petg, carbon, foam = (0.95, 0.55, 0.15), (0.15, 0.15, 0.15), (0.3, 0.5, 0.9)
    p = lambda n: os.path.join(OUT, n)
    asm = [actor(p('leg_pad_asm_pad.stl'), petg), actor(p('leg_pad_asm_tube.stl'), carbon),
           actor(p('leg_pad_asm_foam.stl'), foam, 0.45)]
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetSize(2100, 800)
    view(asm, (0, -200, 0), (0, 0, 1), (0, 0, 1 / 3, 1), w, 'side: leg 12 deg, plate level (motor ->)')
    view([actor(p('leg_pad_asm_pad.stl'), petg), actor(p('leg_pad_asm_tube.stl'), carbon)] + [actor(p('leg_pad_asm_foam.stl'), foam, 0.45)],
         (120, -150, 90), (0, 0, 1), (1 / 3, 0, 2 / 3, 1), w, 'mounted, 30 x 30 x 30 EVA')
    view([actor(p('print/leg_pad_40.stl'), petg)], (60, -90, 70), (0, 0, 1), (2 / 3, 0, 1, 1), w,
         'print: plate on the bed, no supports', focal=(0, 0, 10))
    w.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(w); f.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(os.path.join(RES, 'leg_pad.png')); wr.SetInputConnection(f.GetOutputPort()); wr.Write()


if __name__ == '__main__':
    main()
