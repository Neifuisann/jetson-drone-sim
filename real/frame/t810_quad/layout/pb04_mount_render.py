"""Pictures of the PB04 case: results/pb04_mount.png (print part from above, case + board from below and side).

  python3 layout/pb04_mount_render.py      # system python (python3-vtk9), after pb04_mount.py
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


def view(actors, pos, up, viewport, w, title):
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1); ren.SetViewport(*viewport)
    for a in actors:
        ren.AddActor(a)
    t = vtk.vtkTextActor(); t.SetInput(title); t.GetTextProperty().SetColor(0, 0, 0); t.GetTextProperty().SetFontSize(22)
    t.SetPosition(12, 12); ren.AddActor2D(t)
    c = ren.GetActiveCamera(); c.SetPosition(*pos); c.SetFocalPoint(0, 0, 0); c.SetViewUp(*up)
    ren.ResetCamera(); c.Zoom(1.25)
    w.AddRenderer(ren)


def main():
    case_c, board_c = (0.35, 0.55, 0.85), (0.15, 0.15, 0.15)
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetSize(1800, 1200)
    p = lambda n: os.path.join(OUT, n)
    view([actor(p('print/pb04_mount_pin.stl'), case_c)], (60, -80, 90), (0, 0, 1), (0, 0.5, 0.5, 1), w,
         'print orientation (tape face on the bed), pin version')
    view([actor(p('print/pb04_mount_screw.stl'), case_c)], (-60, -80, 90), (0, 0, 1), (0.5, 0.5, 1, 1), w,
         'screw version (M1.4 self-tapping)')
    view([actor(p('asm_pb04_case.stl'), case_c), actor(p('asm_pb04_board.stl'), board_c)],
         (50, -70, -80), (0, 0, 1), (0, 0, 0.5, 0.5), w, 'in use, from below: lens + dToF open to the ground')
    view([actor(p('asm_pb04_case.stl'), case_c), actor(p('asm_pb04_board.stl'), board_c)],
         (120, -40, 10), (0, 0, 1), (0.5, 0, 1, 0.5), w, 'in use, connector end: plug + cable through the slot')
    w.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(w); f.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(os.path.join(RES, 'pb04_mount.png')); wr.SetInputConnection(f.GetOutputPort()); wr.Write()


if __name__ == '__main__':
    main()
