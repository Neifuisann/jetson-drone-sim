"""Pictures of the lidar mast + GPS mount: results/top_mounts_*.png.

  python3 layout/top_mounts_render.py      # system python (python3-vtk9), after top_mounts.py
"""
import os
from fc_mount_render import actor, shot, OUT, RES


def main():
    L = lambda n: os.path.join(OUT, n)
    PETG = (0.95, 0.55, 0.1)
    plate = actor(L('asm_plate_top.stl'), (0.25, 0.25, 0.25))
    mast = actor(L('asm_lidar_mast.stl'), PETG)
    gps = actor(L('asm_gps_pedestal.stl'), PETG)
    lid = actor(L('asm_lidar_model.stl'), (0.15, 0.15, 0.2), 0.45)
    gpm = actor(L('asm_gps_model.stl'), (0.2, 0.35, 0.8), 0.6)
    clamps = actor(L('asm_arm_clamps.stl'), (0.6, 0.45, 0.35), 0.5)
    shot([plate, clamps, mast, gps, lid, gpm], os.path.join(RES, 'top_mounts_asm.png'),
         pos=(230, -260, 230), focal=(0, -30, 45), zoom=1.9)
    shot([plate, clamps, mast, gps, lid, gpm], os.path.join(RES, 'top_mounts_side.png'),
         pos=(400, -30, 50), focal=(0, -30, 45), zoom=1.8)
    shot([actor(L('asm_lidar_mast.stl'), PETG)], os.path.join(RES, 'top_mounts_mast.png'),
         pos=(150, 170, 150), focal=(0, -10, 40), zoom=1.3)
    shot([actor(L('asm_lidar_mast.stl'), PETG)], os.path.join(RES, 'top_mounts_mast_top.png'),
         pos=(0, -10, 300), focal=(0, -10, 40), up=(0, 1, 0), zoom=1.4)
    shot([actor(L('asm_gps_pedestal.stl'), PETG)], os.path.join(RES, 'top_mounts_gps.png'),
         pos=(120, 40, 140), focal=(0, -96, 40), zoom=1.4)
    shot([actor(L('print/lidar_fit_ring.stl'), PETG)], os.path.join(RES, 'top_mounts_fit_ring.png'),
         pos=(37, 54, 300), focal=(37, 54, 0), up=(0, 1, 0), zoom=1.2)


if __name__ == '__main__':
    main()
