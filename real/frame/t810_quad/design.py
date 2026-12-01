"""T810 plates as a quad: arm placement, new holes, and the arm clamp v2.

Arm local frame: s = distance from the plate centre along the arm, l = lateral (counter-clockwise
positive), z = up from the plate face the clamp half sits on.
The first-quadrant arm is at THETA; the other three are its mirror images about the plate axes
(the plates are mirror-symmetric), so every number below is for the first-quadrant arm.
"""
import numpy as np

THETA = 45.0           # deg, X quad
TUBE_D = 16.0          # arm tube OD
CLAMP_GAP = 0.35       # per half: groove centre sits 0.35 mm above the half's parting face, so
                       # two halves on a 16.0 tube leave 0.7 mm and the bolts squeeze the tube.
                       # 0.35 (was 0.2) covers the user's +-0.15 mm printer error: a groove printed
                       # 0.15 mm too big per half still leaves 0.4 mm of squeeze (2026-11-26)
HALF_H = 12.15         # clamp half height; stack between plates = 2*12.15 + 0.7 = 25.0
PLATE_GAP = 2 * HALF_H + 2 * CLAMP_GAP

# Bolts (s, l): one existing hole in both plates is reused, three are new.
BOLTS = [
    dict(s=55.44, l=14.99, new=False, note='existing hole (28.6, 49.8): top 3.2 mm, bottom 5.7 mm'),
    dict(s=53.00, l=-14.50, new=True, note='new'),
    dict(s=91.50, l=12.00, new=True, note='new'),
    dict(s=91.50, l=-12.00, new=True, note='new'),
]
DRILL_PLATE = 3.2      # mm, M3 clearance in carbon
DRILL_CLAMP = 3.4      # mm, M3 clearance in the printed part

# Clamp half outline in (s, l): slanted inner end keeps 0.9 mm clear of the bottom plate's
# silver nut flange at (25.7, 40.45) -> (s 46.8, l 10.4).
CLAMP_INNER = [(47.5, -19.5), (51.0, 19.5)]
BLOCK_END = 97.0       # block ends near the bottom plate's edge (s 99.8 on the arm line)
COLLAR_END = 117.0     # half-collar keeps supporting the tube past the block
TUBE_STOP = 55.0       # tube end sits here; wire hole through the stop wall
WIRE_D = 10.0
HALF_W_IN, HALF_W_OUT = 19.5, 16.5
# weight cut (v4, 2026-11-26): waist between the inner and outer bolt bosses leaves a 3 mm wall
# beside the groove, rounded ends; collar wall 3.5 mm. 14.9 cm3 per half (v2 solid block 19.3).
# clamp_fea.py: flight stress at 1.5 x max thrust 7.9 MPa peak (v2 7.8). None = v2 block
WAIST = dict(s0=60.0, s1=86.0, half_w=11.0, r=5.0)
COLLAR_R = 11.5       # v2 12.3
COLLAR_FLAT_HW = 9.0  # half width of the collar's flat bottom (print bed / plate contact)


def sl_to_xy(s, l, theta_deg=THETA):
    t = np.radians(theta_deg)
    return np.array([s * np.cos(t) - l * np.sin(t), s * np.sin(t) + l * np.cos(t)])


def arm_frames():
    """(name, sx, sy) for the four arms: mirror signs applied to the first-quadrant arm."""
    return [('front-right', 1, 1), ('front-left', -1, 1), ('rear-left', -1, -1), ('rear-right', 1, -1)]


def new_holes_xy():
    out = []
    for name, sx, sy in arm_frames():
        for b in BOLTS:
            x, y = sl_to_xy(b['s'], b['l'])
            out.append(dict(arm=name, x=round(sx * x, 2), y=round(sy * y, 2), new=b['new'], note=b['note']))
    return out


if __name__ == '__main__':
    for h in new_holes_xy():
        print('%-12s x %7.2f  y %7.2f  %s' % (h['arm'], h['x'], h['y'], 'NEW' if h['new'] else 'existing'))
