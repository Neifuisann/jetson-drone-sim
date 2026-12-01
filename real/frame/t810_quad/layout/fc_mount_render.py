"""Pictures of the FC-stack base: results/fc_mount_iso.png (in the frame) and results/fc_mount_part.png.

  python3 layout/fc_mount_render.py      # system python (python3-vtk9), after fc_mount.py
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


def shot(actors, out, pos, focal, up=(0, 0, 1), size=(1400, 1000), zoom=1.0):
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1)
    for a in actors:
        ren.AddActor(a)
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.AddRenderer(ren); w.SetSize(*size)
    c = ren.GetActiveCamera(); c.SetPosition(*pos); c.SetFocalPoint(*focal); c.SetViewUp(*up)
    ren.ResetCamera(); c.Zoom(zoom)
    w.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(w); f.Update()
    p = vtk.vtkPNGWriter(); p.SetFileName(out); p.SetInputConnection(f.GetOutputPort()); p.Write()
    print(out)


def main():
    L = lambda n: os.path.join(OUT, n)
    base = actor(L('asm_fc_mount.stl'), (0.95, 0.55, 0.1))
    stack = actor(L('asm_fc_stack.stl'), (0.2, 0.5, 0.2), 0.35)
    plate = actor(L('asm_plate_bot.stl'), (0.25, 0.25, 0.25))
    clamps = actor(L('asm_arm_clamps.stl'), (0.6, 0.45, 0.35), 0.6)
    spacers = actor(L('asm_plate_spacers.stl'), (0.7, 0.7, 0.75))
    shot([base, plate, clamps, spacers, stack], os.path.join(RES, 'fc_mount_iso.png'),
         pos=(160, -220, 170), focal=(0, 0, -10), zoom=2.2)
    shot([base, plate, clamps, spacers], os.path.join(RES, 'fc_mount_under.png'),
         pos=(120, -160, -170), focal=(0, 0, -14), zoom=2.4)
    part = actor(L('asm_fc_mount.stl'), (0.95, 0.55, 0.1))
    shot([part], os.path.join(RES, 'fc_mount_part.png'), pos=(110, -150, 140), focal=(0, 0, -12), zoom=1.3)


if __name__ == '__main__':
    main()
