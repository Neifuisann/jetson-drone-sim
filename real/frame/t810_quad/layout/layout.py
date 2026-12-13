"""Where everything sits on the T810-plate quad: positions, sizes, masses (one source of truth).

Frame (same as the rest of real/frame/t810_quad): origin at the plate centre, +y = front (the FC
arrow, along the plates' 212 mm axis), +x = right, z = 0 on the arm-tube axis (mid-way between
the plates). Units mm, g.

The layout (2026-11-27), from the top down:
  * lidar on a printed mast (tube + 3 fins) on the top plate: scan plane at z 74.5, 60 mm above the
    top plate (user, 2026-11-29), so the 360 deg ring is clear of props, motors and the GPS.
  * GPS (BLITZ M10, 25 x 25 x 11) in a cradle on a hollow column at the rear of the top plate, its top
    8.5 mm below the lidar plane.
  * plates sandwich (25 mm gap; 26.0 mm on the built frame, 2026-11-28): FC + ESC (as now), RX,
    telemetry. The flow + belly-cam pod moved to the front on 2026-11-28 (no rear rods any more);
    on the cage it hangs under the tray's front edge (POD_C), because the spot the user used on
    the bare frame (12 cm ahead of the FC, 4 cm below) is where the D430 and front wall go.
  * under the bottom plate, a "cage": the printed PETG front wall (D430 cradle) and 8 aluminium M3 x 50
    hex standoffs (CAGE_MOUNT; the first design had printed middle + side walls) hanging a
    2 mm FR4 tray 50.5 mm below the bottom plate. UPS on the tray in front of the middle wall,
    Jetson behind it with its ports facing the open rear. The bottom plate is the roof, the tray
    the floor, the walls the sides: the Jetson sits in the middle of the drone, with the battery
    and the tray between it and the ground.
  * D430 in a cradle that is part of the front wall: z -40, 12 deg nose-down. Rigid to the
    plates (VIO needs a fixed camera-to-FC-IMU transform). Low + tilted keeps the props out of
    the image. The tilt is set by the props, not by flight pitch: the props tilt with the body, so
    any camera tilt under 10 deg shows them (640x480, 79 x 63 deg; level 3.3 %, 5 deg 1.2 %, 9 deg
    0.03 % with 5 mm coning). 10 deg was clear only with flat props; with 10-15 mm coning under
    the 3.1 kg hover it needs 11-12 deg, hence 12 (2026-11-28). Forward pitch at 3-4 m/s (~9-12 deg)
    still leaves the top view edge 8-11 deg above the horizon (docs/drone-layout.md).
  * battery strapped under the tray, the lowest heavy item; slide it fore/aft to trim the CG.
  * legs moved in to s 140 mm on the arms (just outside the arm clamps' collar at s 117 and
    inside the prop discs, which start at s 158), still vertical, 250 mm.

Masses marked est. are guesses: weigh the parts and edit MASS below, then re-run
layout_checks.py; it prints the CG and where to slide the battery.
"""
import numpy as np

# ---------------------------------------------------------------- frame heights (z)
ARM_Z = 0.0
PLATE_T = 2.0
Z_BOT = -14.5            # bottom face of the bottom plate (arm axis 14.5 mm above it, design.py)
Z_TOP = 14.5             # top face of the top plate
MOTOR_S = 285.0          # motor radius along the arm (model; ~280 on the built frame)
PROP_D = 254.0           # 10"
PROP_Z = 47.0            # est.: tube top 8 + mount 4 + 3115 motor ~30 + hub 5. Measure it.
MOTOR_D, MOTOR_Z0, MOTOR_Z1 = 37.0, 12.0, 42.0
LEG_S = 140.0            # leg joint centre along the arm (was ~175-200)
LEG_L = 250.0
LEG_SPLAY = 12.0         # deg outward along the arm (new joint leg_joint_splay12.stl); 0 = the user's khopnoichan
LEG_TOP_Z = -8.1         # the leg tube butts against the arm tube (khopnoichan socket opens into the groove)
FOOT_H = 3.0             # rubber cap


def leg_ends(splay=None, length=None, s=LEG_S):
    """(top, foot) of the first-quadrant leg axis; the foot point is on the ground side of the cap."""
    a = np.radians(LEG_SPLAY if splay is None else splay); L = LEG_L if length is None else length
    t = np.radians(45.0)
    top = np.array([s * np.cos(t), s * np.sin(t), LEG_TOP_Z])
    out = np.array([np.cos(t), np.sin(t), 0.0])
    foot = top + L * (np.sin(a) * out - np.cos(a) * np.array([0, 0, 1.0]))
    return top, foot


GROUND_Z = leg_ends()[1][2] - FOOT_H

# ---------------------------------------------------------------- cage (under the bottom plate)
CAGE_MOUNT = 'walls'       # 'walls' (chosen 2026-11-27: the user prefers printed walls); 'standoffs' (option): 8 aluminium M3 x 50 hex standoffs + the printed front
                           # wall hang the tray; 'walls': printed front + middle + 2 side walls (first design).
                           # Why standoffs: the same sway stiffness as the windowed walls (180 / 155 Hz vs 135-222 /
                           # 171-298 Hz, layout/standoff_cage.py), 68 g lighter, 3 fewer prints, no PETG in a bolted joint.
                           # The tray's lowest mode drops ~10 % (66 vs 73 Hz in that model): the tray sets it, not the walls.
CAGE_STANDOFF = dict(L=50.0, washer=0.5, af=5.0, mass_g=2.35)   # M3 x 50 Al hex (2.5 mm bore) + one M3 washer at the plate
# standoff positions: no new holes, clear of the Jetson / UPS. 'mf' = male-female 50+6 whose male end goes up through
# the bottom plate into the 25 mm plate spacer above; 'ff_clamp' = female-female 50 screwed onto an arm-clamp bolt in
# place of its nyloc (the rear needs support and has no free plate hole: without this pair the rear of the tray with the
# Jetson hangs free, 32 Hz)
CAGE_STANDOFFS = [((57.27, 0.0), 'mf'), ((-57.27, 0.0), 'mf'),                     # bottom plate 5.8 mm holes (washer!)
                  ((84.6, 25.25), 'mf'), ((84.6, -25.25), 'mf'), ((-84.6, 25.25), 'mf'), ((-84.6, -25.25), 'mf'),  # lobes
                  ((73.19, -56.21), 'ff_clamp'), ((-73.19, -56.21), 'ff_clamp'),  # rear arm-clamp bolts (M3 x 35)
                  ((56.21, 73.19), 'ff_clamp'), ((-56.21, 73.19), 'ff_clamp')]    # front arm-clamp bolts: replace the
# printed front wall's job of holding the tray's front (standoff_cage.py: sway 174 / 175 Hz, tray 69 Hz, vs 182 / 162 and
# 66 with the wall), so the only printed cage part left is a small D430 hanger (D430_HANGER)
D430_HANGER = True          # standoffs mode: front wall -> hanger (flange + 4 ribs + back plate, no web, not on the tray)
TRAY_EARS = [(84.6, 25.25), (84.6, -25.25), (-84.6, 25.25), (-84.6, -25.25)]      # tray tabs out to the lobe standoffs
TRAY_EAR = dict(half_w=8.0, past=7.0, r=4.0)    # 16 mm wide, 7 mm past the hole centre (washer OD 7 + 3.5 mm FR4)
# bottom plate -> tray top. Walls: 52 (UPS top 4 mm under the clamp-bolt nuts). Standoffs: 50 + 0.5 washer
# (the next stock length; UPS top 2.5 mm under the nuts)
CAGE_H = CAGE_STANDOFF['L'] + CAGE_STANDOFF['washer'] if CAGE_MOUNT == 'standoffs' else 52.0
TRAY_STIFFENER = 'none'    # 'none' (2026-11-29): one 2 mm sheet, nothing under the rear edge. With the truss walls
                           # + 12 plate spacers the cage FEA gives 189.5 / 220 / 264 Hz (vertical / side / fore-aft)
                           # vs 187 / 232 / 264 with the angle, so the angle (17 g + 2 bolts) went.
                           # 'angle': + an aluminium 15 x 15 x 1.5 mm angle under the free rear edge (see ANGLE_*);
                           # 'laminate': both FR4 sheets glued (4 mm)
ANGLE = dict(L=146.0, leg=15.0, t=1.5, y_edge=-96.0)   # spans the side walls' rear feet (x +-70)
ANGLE_BOLTS = [(-70.0, -84.0), (70.0, -84.0), (-25.0, -88.5), (25.0, -88.5)]   # outer two = side-wall rear foot bolts
TRAY_T = 4.0             # both 2 mm FR4 sheets, cut together and glued with epoxy. One 2 mm sheet left the tray's
                         # free rear edge soft: cage vertical mode 99 Hz (hover once-per-rev ~114 Hz); 8x the
                         # bending stiffness -> 180 Hz (cage_fea.py, 2026-11-27)
Z_TRAY_TOP = Z_BOT - CAGE_H          # -65.0 standoffs, -66.5 walls
if TRAY_STIFFENER != 'laminate':
    TRAY_T = 2.0
Z_TRAY_BOT = Z_TRAY_TOP - TRAY_T     # -70.5 laminate, -68.5 one sheet ('none' / 'angle')
NUT_DROP = 6.0           # clamp-bolt nyloc + washer below the bottom plate
WALL_STYLE = 'truss'     # 'truss' (2026-11-27): diagonal-braced webs with diamond windows (no flat print ceilings),
                         # feet = block + 2 thin ribs, middle wall bolted at its ends only, D430 cradle shelves cut to
                         # lips. 'windows': the first design (round-cornered windows, solid wedge feet, X flange)
WALL_T = 3.0             # printed wall web
FLANGE_T = 3.0

# tray outline (FR4): must fit a 200 x 200 sheet with a few mm to spare
TRAY_X = (-77.0, 77.0)       # 7 mm past the side-wall bolts (x +-70)
TRAY_Y = (-96.0, 100.0)
TRAY_CHAMFER = 14.0

# wall webs
FW_Y = (86.0, 89.0)      # front wall web (prints on its y = 86 face)
WEB_T = 2.4 if WALL_STYLE == 'truss' else 3.0   # middle + side webs; the braced web is stiffer in shear per gram than
                                                  # the windowed 3 mm one. The front wall (D430 mount) stays 3 mm
MW_Y = (-WEB_T / 2, WEB_T / 2)    # middle wall web
SW_X = (77.0, 77.0 + WEB_T)       # right side wall web (left = mirror); lobe-hole nuts stay outboard
SW_REAR_GUSSET = True   # x-z gusset at each side wall's rear end (x 52-77, y -92..-89): braces the open rear bay sideways

# bottom-plate bolt points each wall uses (existing holes / threaded inserts, see plates.py)
FW_PLATE_BOLTS = [(-15.9, 98.5), (15.9, 98.5), (-25.7, 91.8), (25.7, 91.8)]      # gold + silver nuts
MW_PLATE_BOLTS = [(-57.27, 0.0), (57.27, 0.0), (-15.9, 34.55), (15.9, 34.55),
                  (-15.9, -34.55), (15.9, -34.55)]                               # 5.8 holes + gold nuts
SW_PLATE_BOLTS = [(84.6, 25.25), (84.6, -25.25), (95.15, 40.85), (95.15, -40.85),
                  (100.0, 34.05), (100.0, -34.05)]                               # lobe holes (right)
# tray bolt points (M3 button head from below, nyloc on the flange)
FW_TRAY_BOLTS = [(-36.0, 92.0), (36.0, 92.0), (0.0, 92.0)]
MW_TRAY_BOLTS = [(-32.0, 0.0), (32.0, 0.0), (-56.0, 0.0), (56.0, 0.0)]   # clear of the battery (x +-23)
SW_TRAY_BOLTS = [(70.0, 36.0), (70.0, 0.0), (70.0, -36.0), (70.0, -84.0)]   # right; left = -x

# 25 mm aluminium spacers (M3 F-F hex 5.5) between the plates at the wall bolt points: the two
# plates then work as one sandwich instead of the 2 mm bottom plate carrying the cage in bending.
# Both plates have holes at all of these (bottom: gold nuts / 5.8 mm holes / lobe holes).
PLATE_SPACERS = [(-15.9, 34.55), (15.9, 34.55), (-15.9, -34.55), (15.9, -34.55), (-57.27, 0.0), (57.27, 0.0),
                 (84.6, 25.25), (84.6, -25.25), (-84.6, 25.25), (-84.6, -25.25), (-15.9, 98.5), (15.9, 98.5)]
USE_SPACERS = True

# clamp-bolt nuts hanging under the bottom plate (keep clear)
CLAMP_NUTS = []
for sx in (1, -1):
    for sy in (1, -1):
        for x, y in ((28.6, 49.8), (47.73, 27.22), (56.21, 73.19), (73.19, 56.21)):
            CLAMP_NUTS.append((sx * x, sy * y))

# ---------------------------------------------------------------- components
# each: name, shape ('box' size xyz | 'cyl' d,h vertical), centre (x,y,z), mass g, group, note
JET = dict(L=100.0, W=80.0, H=29.0)      # Nano A02 dev kit incl. heatsink + fan (measure)
JET_HOLES = (86.0, 58.0)                 # carrier mounting pattern (measure; slots in the tray allow +-2)
JET_STANDOFF = 7.0                       # as built: 4 PE feet 13/10 x 7 mm (thegioiic IC23538), M3 through-bolt; stiff = a hard mount (crash_jetson.py, 2026-11-30)
JET_C = (0.0, -50.0)                     # ports face the open rear (-y)
UPS = dict(L=90.0, W=70.0, H=40.0)       # user: 7 x 9 x 4 cm
UPS_PAD = 2.0                            # EVA / rubber pad
UPS_C = (0.0, 46.0)
UPS_FRAME_TABS = ([(52.0, 20.0), (52.0, 60.0), (-52.0, 20.0), (-52.0, 60.0)] if CAGE_MOUNT == 'standoffs' else
                  [(52.0, 20.0), (52.0, 70.0), (-52.0, 20.0), (-52.0, 70.0)])   # standoffs: front tabs at 60, clear of
                                                                                # the front standoffs at (+-56.21, 73.19)
UPS_STRAP_X = 53.5                       # strap over the UPS, slots at +-x
BATT_STRAP_DY = 40.0                     # battery straps at batt_y +- 40
BATT_SLOT_X = 28.0                       # strap slots at x +-28: fits packs 46-50 mm wide (5000 and 6200 mAh 4S)
BATT = dict(L=155.0, W=46.0, H=35.0)     # 510 g
BATT_PAD = 2.0
D430 = dict(L=90.0, D=25.0, H=25.0)      # module in its housing (measure)
D430_C = (0.0, 109.0, -40.0)             # centre of the housing (2 mm in front of the wall at its lowest point)
D430_PITCH = 12.0                        # deg nose-down: 10 deg + margin for prop coning (see top)
# Lidar: the user's unit, measured 2026-11-29 (calipers + a near top-down photo, scaled off the 71.6 mm disc).
# Round head D 71.6 on a base with 3 ears (through holes ~3.3, bosses ~8) and a tab with the drive motor under it.
# Lidar frame: origin on the disc axis at the ears' underside, +v towards the tab. Ears form an isosceles triangle:
# the 2 by the tab 40 mm apart (caliper 36.9 between the hole edges + hole), the third on the far side, ~79 mm away.
# Est. (+-2.5 mm, the mast's pads are slotted for it; lidar_fit_ring.stl checks it): ear positions, top_h, scan_h.
# H 22.8 = disc top to the motor can's bottom (caliper). The scan plane is 60 mm above the top plate (user, for prop
# clearance; the old design had 55.5).
LIDAR = dict(D=71.6, H=22.8, top_h=13.0, scan_h=7.0, ear_d=8.0, motor_d=23.0, tab_w=29.0, tab_r=56.0)
LIDAR_EARS = ((-20.0, 35.8), (20.0, 35.8), (0.0, -42.0))    # (u, v) in the lidar frame
LIDAR_MOTOR = (0.0, 46.0)                                     # motor can axis, under the tab (est. from the photos)
LIDAR_C = (0.0, -10.0)       # disc axis on the drone; tab + motor forward (+y): the motor's magnet is then 134 mm from
                             # the GPS compass, and no ear sits over a mast bolt (10 mm back keeps the front bolts clear)
LIDAR_SCAN_Z = Z_TOP + 60.0                     # 74.5
LIDAR_EAR_Z = LIDAR_SCAN_Z - LIDAR['scan_h']    # 67.5: the mast's pad tops
LIDAR_BASE_Z = LIDAR_EAR_Z
# GPS: iFlight BLITZ M10 GPS V2, 25 x 25 x 11 mm, 16 g (seller), compass on board (X = arrow = connector edge).
# Antenna up, arrow forward. Its top 8.5 mm under the lidar's scan plane, 86 mm behind the lidar axis (5.6 deg below).
GPS = dict(L=25.0, H=11.0)
GPS_C = (0.0, -96.0)
GPS_TOP_Z = 66.0
POD = dict(L=60.0, W=40.0, H=30.0)       # flow + belly cam case (size est.)
# 2026-11-28: the pod moved to the front (user: 12 cm ahead of the FC, 4 cm below, on the bare frame). That spot
# (y ~120, z ~-35) is inside the D430 + front wall, and anywhere ahead of the D430 at that height is in its image.
# So: under the tray's front edge, top face on the tray (y 85..125, z -98.5..-68.5), ahead of the battery (ends y ~80).
# Below the D430's lower view edge (44 deg down), flow cone clear. Flow sensor then ~0.105 m ahead of and ~0.10 m
# below the FC: EKF2_OF_POS_X / _Z / EKF2_RNG_POS_* need the new numbers once it is mounted (FC params: ask first).
POD_C = (0.0, 105.0, Z_TRAY_BOT - POD['H'] / 2)
# battery slide range under the tray: rear end 3.5 mm inside the tray's rear edge (y -96; this was the old aluminium
# angle's leg + 2 mm, kept so the CG and strap slots stay put), front end 2 mm behind the pod (y 85).
# layout_checks.py clips the CG-zeroing battery position to this.
BATT_Y_RANGE = (ANGLE['y_edge'] + ANGLE['t'] + 2.0 + 155.0 / 2, POD_C[1] - POD['W'] / 2 - 2.0 - 155.0 / 2)

MASS = {                                   # g; est. = guess, measure and edit
    'plate_top': 95, 'plate_bot': 81,                    # measured volume x 1.55
    'arm_clamps_8': 109,                                 # generated clamp, 13.6 g each
    'arm_tube': 18.3,                                    # each, 16x14 CF 250 mm
    'motor_prop_mount': 117,                             # each (memory: assumed in arm_beam.py)
    'fc_esc_stack': 45,                                  # est.
    'wiring_rx_telem_buck': 80,                          # est.: XT60 leads, RX, SiK radio
    'buck_5v': 15,                                       # est.: lidar 5 V buck
    'leg_tube': 18.3, 'leg_joint': 19.1 + 8.8 + 3.4, 'leg_foot': 4,  # each; v3 T-joint A+B 19.1 g (2026-12-12) + 4 x (M3 x 22 + nyloc + 2 washers) + 2 x M3 x 30 + nut retaining screws (leg + arm)
    'rods_pod': 80,                                      # est.: flow + belly cam case + its bracket (name kept; no rods since 2026-11-28)
    'clamp_bolts_4': 13.0,                               # per arm: 4 x (M3 x 40 pan 2.55 + nyloc 0.45 + 2 washers 0.24) g
    'jetson': 330, 'ups': 370, 'd430': 100,              # est. split of the user's 800 g
    'battery': 510,
    'lidar': 70,                                         # est.
    'gps': 16,                                           # BLITZ M10 GPS V2 (seller)
    'wfb_radio': 40,                                     # est.: RTL8812EU + 2 antennas
    'usb_cables': 30,                                    # est.
}
# printed / cut parts: filled in by build_layout.py (out/layout/parts.json); defaults until built
PART_MASS_DEFAULT = {'front_wall': 30, 'mid_wall': 22, 'side_wall': 18, 'tray': 75, 'lidar_mast': 18,
                     'gps_pedestal': 13, 'ups_stops': 6, 'hardware': 88}
# hardware 88 g (2026-11-28, Jetson line 2026-11-30; from the bought list; steel M3 pan head ~0.35 g + 0.055 g/mm, nyloc 0.45, nut 0.35,
# washer OD7 0.12): M3 x 8 18 (14.4), x 10 27 (24.3), x 12 16 (16.0), 16 nylocs (7.2), 15 nuts (5.3), FC stack
# 4 x M3 x 20 (5.8), Jetson 4 PE feet 13 x 10 x 7 + 4 x M3 x 20 button head + nylocs + washers (9), lidar self-tappers + D430 screws (4.6), washers (1).
# Arm-clamp and leg-joint bolts are booked with those parts, the plate standoffs below.
SPACER_G = 3.5 + 0.24    # brass M3 x 25 F-F hex (the shop has no aluminium) + 2 x 0.5 mm shim washers (26.0 mm gap)

BATT_Y = 0.0             # battery centre y; layout_checks.py suggests the value that zeroes CG y


def arm_dirs():
    t = np.radians(45.0)
    return [(sx * np.cos(t), sy * np.sin(t)) for sx in (1, -1) for sy in (1, -1)]


def components(part_mass=None, batt_y=None):
    """List of dicts: name, kind, centre, size, mass, group, color. Boxes are axis-aligned
    unless 'rot_x' (deg) is given (D430)."""
    pm = dict(PART_MASS_DEFAULT); pm.update(part_mass or {})
    by = BATT_Y if batt_y is None else batt_y
    M = MASS
    C = []
    def box(name, c, s, m, g, col, **kw):
        C.append(dict(name=name, kind='box', c=np.array(c, float), s=np.array(s, float), m=m, group=g, color=col, **kw))
    def cyl(name, c, d, h, m, g, col, axis='z', **kw):
        C.append(dict(name=name, kind='cyl', c=np.array(c, float), d=d, h=h, m=m, group=g, color=col, axis=axis, **kw))
    # frame (masses only here; the CAD uses the real meshes)
    box('plate_top', (0, 0, Z_TOP - 1), (207, 212, 2), M['plate_top'], 'frame', 'carbon')
    box('plate_bot', (0, 0, Z_BOT + 1), (207, 212, 2), M['plate_bot'], 'frame', 'carbon')
    for i, (dx, dy) in enumerate(arm_dirs()):
        C.append(dict(name=f'arm_clamp_pair_{i}', kind='point', c=np.array([82 * dx, 82 * dy, 0.]), m=M['arm_clamps_8'] / 4,
                      group='frame', color='petg'))
        C.append(dict(name=f'clamp_bolts_{i}', kind='point', c=np.array([70 * dx, 70 * dy, 0.]), m=M['clamp_bolts_4'],
                      group='frame', color='steel'))
        C.append(dict(name=f'arm_tube_{i}', kind='rod', p0=np.array([55 * dx, 55 * dy, 0.]),
                      p1=np.array([305 * dx, 305 * dy, 0.]), d=16.0, m=M['arm_tube'], group='frame', color='carbon'))
        cyl(f'motor_{i}', (MOTOR_S * dx, MOTOR_S * dy, (MOTOR_Z0 + MOTOR_Z1) / 2), MOTOR_D, MOTOR_Z1 - MOTOR_Z0,
            M['motor_prop_mount'], 'prop', 'motor')
        cyl(f'prop_{i}', (MOTOR_S * dx, MOTOR_S * dy, PROP_Z), PROP_D, 2.0, 0.0, 'prop', 'prop')
        lx, ly = LEG_S * dx, LEG_S * dy
        top, foot = leg_ends()
        sg = np.array([np.sign(dx), np.sign(dy), 1.0])
        C.append(dict(name=f'leg_joint_{i}', kind='point', c=np.array([lx, ly, -4.0]), m=M['leg_joint'], group='legs', color='petg'))
        C.append(dict(name=f'leg_{i}', kind='rod', p0=top * sg, p1=foot * sg, d=16.0, m=M['leg_tube'], group='legs', color='carbon'))
        C.append(dict(name=f'foot_{i}', kind='point', c=foot * sg, m=M['leg_foot'], group='legs', color='rubber'))
    C.append(dict(name='fc_esc_stack', kind='box', c=np.array([0, 0, 0.]), s=np.array([36, 36, 18.]), m=M['fc_esc_stack'],
                  group='sandwich', color='pcb'))
    C.append(dict(name='wiring_rx_telem_buck', kind='point', c=np.array([0, 0, -5.]), m=M['wiring_rx_telem_buck'],
                  group='sandwich', color='pcb'))
    box('rods_pod', POD_C, (POD['L'], POD['W'], POD['H']), M['rods_pod'], 'pod', 'petg_dark')
    # cage contents
    jz0 = Z_TRAY_TOP + JET_STANDOFF
    box('jetson', (JET_C[0], JET_C[1], jz0 + JET['H'] / 2), (JET['L'], JET['W'], JET['H']), M['jetson'], 'cage', 'jetson')
    uz0 = Z_TRAY_TOP + UPS_PAD
    box('ups', (UPS_C[0], UPS_C[1], uz0 + UPS['H'] / 2), (UPS['L'], UPS['W'], UPS['H']), M['ups'], 'cage', 'ups')
    box('battery', (0, by, Z_TRAY_BOT - BATT_PAD - BATT['H'] / 2), (BATT['W'], BATT['L'], BATT['H']), M['battery'],
        'cage', 'battery')
    box('d430', D430_C, (D430['L'], D430['D'], D430['H']), M['d430'], 'sensors', 'd430', rot_x=-D430_PITCH)
    mz = LIDAR_EAR_Z + LIDAR['top_h'] - LIDAR['H']        # motor can bottom
    cyl('lidar', (LIDAR_C[0], LIDAR_C[1], LIDAR_EAR_Z + LIDAR['top_h'] / 2), LIDAR['D'], LIDAR['top_h'], M['lidar'] - 15,
        'sensors', 'lidar')
    cyl('lidar_motor', (LIDAR_C[0] + LIDAR_MOTOR[0], LIDAR_C[1] + LIDAR_MOTOR[1], (mz + LIDAR_EAR_Z) / 2), LIDAR['motor_d'],
        LIDAR_EAR_Z - mz, 15, 'sensors', 'lidar')
    box('gps', (GPS_C[0], GPS_C[1], GPS_TOP_Z - GPS['H'] / 2), (GPS['L'], GPS['L'], GPS['H']), M['gps'], 'sensors', 'gps')
    if CAGE_MOUNT == 'standoffs':      # zip-tied to the outside of the two lobe standoffs on each side
        box('wfb_radio', (-93.5, 0.0, -40.0), (10, 45, 35), M['wfb_radio'], 'cage', 'pcb')
        box('buck_5v', (93.5, 0.0, -40.0), (10, 40, 22), M['buck_5v'], 'cage', 'pcb')
    else:
        box('wfb_radio', (-92.0, -20.0, -40.0), (10, 45, 35), M['wfb_radio'], 'cage', 'pcb')   # left wall, outside
        box('buck_5v', (92.0, -20.0, -40.0), (10, 40, 22), M['buck_5v'], 'cage', 'pcb')        # right wall, outside
    C.append(dict(name='usb_cables', kind='point', c=np.array([0, 20, -45.]), m=M['usb_cables'], group='cage', color='pcb'))
    # printed / cut parts
    C.append(dict(name='d430_hanger' if (CAGE_MOUNT == 'standoffs' and D430_HANGER) else 'front_wall', kind='point',
                  c=np.array([0, 96, -35.]), m=pm['front_wall'], group='mount', color='petg'))
    if CAGE_MOUNT == 'standoffs':
        for i, ((x, y), _) in enumerate(CAGE_STANDOFFS):
            C.append(dict(name=f'cage_standoff_{i}', kind='point', c=np.array([x, y, Z_BOT - CAGE_H / 2]),
                          m=CAGE_STANDOFF['mass_g'] + 1.0, group='mount', color='alu'))   # + bolt and washers
    else:
        C.append(dict(name='mid_wall', kind='point', c=np.array([0, 0, -38.]), m=pm['mid_wall'], group='mount', color='petg'))
        for sx in (1, -1):
            C.append(dict(name=f'side_wall_{sx:+d}', kind='point', c=np.array([sx * 86, 0, -36.]), m=pm['side_wall'],
                          group='mount', color='petg'))
    box('tray', (0, (TRAY_Y[0] + TRAY_Y[1]) / 2, Z_TRAY_TOP - TRAY_T / 2),
        (TRAY_X[1] - TRAY_X[0], TRAY_Y[1] - TRAY_Y[0], TRAY_T), pm['tray'], 'mount', 'fr4')
    C.append(dict(name='lidar_mast', kind='point', c=np.array([0, 0, 28.]), m=pm['lidar_mast'], group='mount', color='petg'))
    C.append(dict(name='gps_pedestal', kind='point', c=np.array([GPS_C[0], GPS_C[1], 30.]), m=pm['gps_pedestal'],
                  group='mount', color='petg'))
    C.append(dict(name='ups_stops', kind='point', c=np.array([0, 46, -60.]), m=pm['ups_stops'], group='mount', color='petg'))
    C.append(dict(name='hardware', kind='point', c=np.array([0, 0, -40.]), m=pm['hardware'], group='mount', color='steel'))
    if USE_SPACERS:
        C.append(dict(name='plate_spacers', kind='point', c=np.array([0, 20, 0.]), m=SPACER_G * len(PLATE_SPACERS),
                      group='mount', color='alu'))    # brass M3 x 25 hex + shims, SPACER_G each
    if pm.get('rear_angle'):
        C.append(dict(name='rear_angle', kind='point', c=np.array([0, ANGLE['y_edge'] + 5, Z_TRAY_BOT - 5]), m=pm['rear_angle'],
                      group='mount', color='alu'))
    return C


def inertia_about(c, comp):
    """Inertia tensor (g mm^2) of one component about point c."""
    m = comp['m']
    if m == 0:
        return np.zeros((3, 3)), np.zeros(3)
    if comp['kind'] == 'rod':
        p0, p1 = comp['p0'], comp['p1']; ctr = (p0 + p1) / 2; L = np.linalg.norm(p1 - p0); u = (p1 - p0) / L
        Ic = m * L ** 2 / 12 * (np.eye(3) - np.outer(u, u))
    elif comp['kind'] == 'box':
        ctr = comp['c']; a, b, h = comp['s']
        Ic = m / 12 * np.diag([b * b + h * h, a * a + h * h, a * a + b * b])
    elif comp['kind'] == 'cyl':
        ctr = comp['c']; r = comp['d'] / 2; h = comp['h']
        Ic = np.diag([m * (3 * r * r + h * h) / 12, m * (3 * r * r + h * h) / 12, m * r * r / 2])
    else:
        ctr = comp['c']; Ic = np.zeros((3, 3))
    d = ctr - c
    return Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d)), ctr


def centre(comp):
    if comp['kind'] == 'rod':
        return (comp['p0'] + comp['p1']) / 2
    return comp['c']


def mass_props(C):
    M = sum(c['m'] for c in C)
    cg = sum(c['m'] * centre(c) for c in C) / M
    I = sum(inertia_about(cg, c)[0] for c in C)
    return M, cg, I
