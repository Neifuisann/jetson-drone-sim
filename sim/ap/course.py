#!/usr/bin/env python3
"""The 2026 UAV contest course (Bang C final) as a Gazebo world, for sim/ap/p2p_test.py.

Layout from the rules' page-10 drawing at ~10 px per metre (its legend sizes - pads 5 x 3 m,
buildings 3 m apart, tunnel 3 m - fit that scale), see docs/competition-p2p.md. World frame:
origin at the start pad's centre, +x down the corridor towards the delivery pads, +y to the left,
z up. Everything the drone and the scorer need to know about the course is in the tables below
(MARKERS, OBSTACLES, PADS), so the mission code and the world cannot disagree.

  python3 sim/ap/course.py <out_dir> [--mid-markers]     write out_dir/world.sdf + textures

Surfaces: artificial turf in the corridor, darker grass outside (both with texture from 1 cm to
1 m, what the flow sensor and the D430 need), facades with windows on the buildings, trees
12 m and 30 m to the sides (outside the lidar's 8 m) and a far row of buildings past both ends,
so the forward IR camera has something above the horizon. Sun from the south-east, no shadows
(Gazebo headless shadows cost too much at three parallel runs).

ArUco markers: DICT_4X4_50, drawn into the pad / box textures with a white quiet zone. Each
marker lies flat; its "up" edge points +x (MARKER_YAW below = 0) unless stated.
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_textures import noise  # noqa: E402

ALT = 2.0  # cruise height, m (gate openings 1-3 m, tunnel 0-3 m)
DRONE_R = 0.40  # half the 800 mm size limit
BOX_XY = (0.0, 5.4)
START = (0.0, 0.0)
# id: (x, y, z of the marker surface, side m, yaw rad)
MARKERS = {
    0: (0.0, 0.0, 0.011, 0.50, 0.0),          # start pad (the drone sits on it at boot)
    2: (BOX_XY[0], BOX_XY[1], 0.101, 0.10, 0.0),  # top of the box
    10: (90.6, 4.4, 0.011, 0.50, 0.0),        # delivery pad (target)
    11: (90.3, 12.8, 0.011, 0.50, 0.0),
    12: (95.0, -0.8, 0.011, 0.50, 0.0),
    13: (95.0, 8.0, 0.011, 0.50, 0.0),
    14: (95.0, 17.8, 0.011, 0.50, 0.0),
}
MID_MARKERS = {  # optional ground markers before the gates and the tunnel (--mid-markers)
    20: (50.6, 9.6, 0.006, 0.50, 0.0),
    21: (55.6, 7.8, 0.006, 0.50, 0.0),
    22: (63.6, 8.7, 0.006, 0.50, 0.0),
}
PADS = {0: (0.0, 0.0), 10: (90.6, 4.4), 11: (90.3, 12.8), 12: (95.0, -0.8), 13: (95.0, 8.0), 14: (95.0, 17.8)}
BUILDINGS = [(26.4, 9.3), (32.0, 9.3), (37.7, 9.3), (43.1, 9.3)]  # 3 x 3 x 6 m
GATES = [(52.6, 9.6), (57.3, 7.8)]  # opening centre (x, y), opening 2 x 2 m from z 1 to 3, plane normal +x
GATE_Z = 2.0
TUNNEL = (67.3, 8.7)  # centre; 3 m long along x, inside 3 m wide, 3 m tall
GAPS = [(29.2, 9.3), (34.85, 9.3), (40.4, 9.3)]  # between the buildings
# x ranges flown at <= 1 m/s whatever --speed says: the gate pair (1.8 m sideways within 4.7 m)
# and the tunnel. At 2 m/s the S-turn between the gates overshot 0.6-0.8 m into gate 2's post.
SLOW_ZONES = [(47.0, 60.5, 1.0), (62.5, 71.5, 1.0)]


# The fast path (p2p_test.py --fast): the same corridor as path("t4") with every corner rounded
# by a circular arc of the radius given, so the drone never stops for a corner. The slalom lines
# move out to 1.5 + R m from the building row (y 9.3 +- 4.2 m) so each arc ends at the buildings'
# faces and the drone crosses each 3 m deep gap straight; R = 2.7 m is the largest that fits the
# 5.65 m between two gaps (two quarter arcs). The two gates are flown on ONE straight line through
# both centres (21 deg to the gate planes): the S-bend between them was tracked 0.3-0.5 m wide at
# 3 m/s (batch 8d). Clearance along the nominal line: buildings 0.8-0.9 m, gate posts 0.52 m,
# tunnel roof 0.6 m (drone radius 0.4 m taken off), gates crossed within 1 cm of their centre
# (checked offline, 2026-11-22).
FAST_R = 2.7
FAST_Y = (9.3 - 1.5 - FAST_R, 9.3 + 1.5 + FAST_R)
# m of the gate line kept straight before gate 1 and after gate 2. After gate 2 the path must bend
# back up 0.9 m to the tunnel axis within 8.5 m: with 2.0 m (and a 5 m arc) the bend ended 0.2 m
# from gate 2, and on every return leg the drone crossed gate 2 still swinging, 0.26-0.43 m off
# and 0.14-0.16 m from its post (batch 8f). 3.5 m with a 3 m arc leaves 1.45 m straight.
FAST_GATE_EXT = (2.0, 3.5)
FAST_GATE_R2 = 3.0
GATE_X = (49.5, 60.5)  # x range of the gate pair, for --speed-gates
# x ranges with no obstacle within 8 m of the line: the start field and the pad field
OPEN_X = [(-10.0, 21.0), (73.0, 120.0)]


def fast_wps():
    """(x, y, arc radius) from the box to the delivery pad; radius 0 at the two ends."""
    R, (yl, yh) = FAST_R, FAST_Y
    (g1x, g1y), (g2x, g2y) = GATES
    L = math.hypot(g2x - g1x, g2y - g1y)
    dx, dy = (g2x - g1x) / L, (g2y - g1y) / L
    e1, e2 = FAST_GATE_EXT
    return [(BOX_XY[0], BOX_XY[1], 0.0), (22.0, yl, 6.0), (29.2, yl, R), (29.2, yh, R), (34.85, yh, R),
            (34.85, yl, R), (40.4, yl, R), (40.4, yh, R), (46.0, yh, 3.0),
            (g1x - e1 * dx, g1y - e1 * dy, 5.0), (g2x + e2 * dx, g2y + e2 * dy, FAST_GATE_R2),
            (63.8, 8.7, 6.0), (70.8, 8.7, 8.0), (PADS[10][0], PADS[10][1], 0.0)]


def obstacles():
    """Axis-aligned boxes (name, cx, cy, cz, sx, sy, sz): collision, scoring and the lidar's map."""
    out = []
    for i, (x, y) in enumerate(BUILDINGS):
        out.append(("building_%d" % (i + 1), x, y, 3.0, 3.0, 3.0, 6.0))
    t, b = 0.08, 1.0  # gate bar thickness, half opening
    for i, (x, y) in enumerate(GATES):
        out += [("gate%d_post_l" % (i + 1), x, y + b + t / 2, (GATE_Z + b + t) / 2, t, t, GATE_Z + b + t),
                ("gate%d_post_r" % (i + 1), x, y - b - t / 2, (GATE_Z + b + t) / 2, t, t, GATE_Z + b + t),
                ("gate%d_top" % (i + 1), x, y, GATE_Z + b + t / 2, t, 2 * (b + t), t),
                ("gate%d_bottom" % (i + 1), x, y, GATE_Z - b - t / 2, t, 2 * (b + t), t)]
    x, y = TUNNEL
    out += [("tunnel_wall_l", x, y + 1.55, 1.55, 3.0, 0.1, 3.1),
            ("tunnel_wall_r", x, y - 1.55, 1.55, 3.0, 0.1, 3.1),
            ("tunnel_roof", x, y, 3.05, 3.0, 3.2, 0.1)]
    return out


def path(task):
    """World waypoints (x, y) of the course legs. The slalom passes 3 m from each building centre
    (1.5 m from its wall) and crosses each 2.6 m gap in the middle, at right angles."""
    slalom = [(22.0, 6.3), (29.2, 6.3), (29.2, 12.3), (34.85, 12.3), (34.85, 6.3), (40.4, 6.3),
              (40.4, 12.3), (46.6, 12.3)]
    gates = [(49.6, 9.6), (53.6, 9.6), (56.3, 7.8), (59.3, 7.8)]
    tunnel = [(63.8, 8.7), (70.8, 8.7)]
    pad = PADS[10]
    if task == "t3":
        return [BOX_XY, pad]
    return [BOX_XY] + slalom + gates + tunnel + [pad]


# ---------------------------------------------------------------- textures

def turf(rng, size, dark=False):
    """Artificial turf / grass, 1 px ~ 1 cm on a 10 m tile: blades (1-2 px), tufts, patches.
    Grey and bright: the D430 and the flow sensor look at ~850 nm, where vegetation reflects
    strongly. (Gazebo treats albedo maps as sRGB: the first, dark-green version rendered at
    ~15 DN and OpenVINS found no features on the ground, 2026-11-21.)"""
    img = (0.30 * noise(rng, (size, size), 96) + 0.30 * noise(rng, (size, size), 24)
           + 0.25 * noise(rng, (size, size), 6) + 0.15 * rng.random((size, size)).astype(np.float32))
    img = (img - img.min()) / (img.max() - img.min())
    g = (110 + 135 * img) if not dark else (90 + 130 * img)
    rgb = np.stack([g, g, g], -1)
    return rgb.clip(0, 255).astype(np.uint8)


def facade(rng, w=768, h=1536):
    """A 3 m x 6 m building face: concrete with a 4 x 8 grid of windows."""
    img = 120 + 60 * (0.6 * noise(rng, (h, w), 48) + 0.4 * noise(rng, (h, w), 8))
    for r in range(8):
        for c in range(4):
            y0, x0 = int(h * (r + 0.2) / 8), int(w * (c + 0.2) / 4)
            y1, x1 = int(h * (r + 0.8) / 8), int(w * (c + 0.8) / 4)
            img[y0:y1, x0:x1] = 40 + 50 * rng.random()
            img[y0:y1, (x0 + x1) // 2 - 3:(x0 + x1) // 2 + 3] = 200
    g = img.clip(0, 255)
    return np.stack([g, 0.95 * g, 0.9 * g], -1).astype(np.uint8)


def panel(rng, w=512, h=512, base=150):
    img = base + 60 * (0.5 * noise(rng, (h, w), 32) + 0.5 * noise(rng, (h, w), 6)) - 30
    g = img.clip(0, 255)
    return np.stack([g, g, g], -1).astype(np.uint8)


def aruco_img(mid, px):
    d = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.drawMarker(d, mid, px)


def pad_tex(mid, side, ppm=200, size=(5.0, 3.0)):
    """5 x 3 m pad: white, black ring of radius 1 m, the marker in the middle. Image rows run
    along the pad's x (the long side), so the image's top edge is the pad's +x edge."""
    W, H = int(size[1] * ppm), int(size[0] * ppm)  # image width along y, height along x
    img = np.full((H, W), 235, np.uint8)
    cv2.circle(img, (W // 2, H // 2), int(1.0 * ppm), 20, int(0.06 * ppm))
    m = aruco_img(mid, int(side * ppm))
    q = int(side * ppm)
    y0, x0 = H // 2 - q // 2, W // 2 - q // 2
    img[y0:y0 + q, x0:x0 + q] = m
    return img


def marker_tex(mid, side, ppm=1000, quiet=0.2):
    q = int(side * ppm)
    z = int(side * quiet * ppm)
    img = np.full((q + 2 * z, q + 2 * z), 240, np.uint8)
    img[z:z + q, z:z + q] = aruco_img(mid, q)
    return img


# ---------------------------------------------------------------- SDF

def mat(tex, rough=0.9):
    return ("<material><diffuse>1 1 1 1</diffuse><specular>0.05 0.05 0.05 1</specular>"
            "<pbr><metal><albedo_map>%s</albedo_map><roughness>%g</roughness><metalness>0</metalness>"
            "</metal></pbr></material>" % (tex, rough))


def box_link(name, cx, cy, cz, sx, sy, sz, tex, collide=True, yaw=0.0):
    geo = "<box><size>%g %g %g</size></box>" % (sx, sy, sz)
    col = "<collision name='c'><geometry>%s</geometry></collision>" % geo if collide else ""
    return ("<link name='%s'><pose>%g %g %g 0 0 %g</pose>%s<visual name='v'><geometry>%s</geometry>%s"
            "</visual></link>" % (name, cx, cy, cz, yaw, col, geo, mat(tex)))


def world_sdf(out, mid_markers):
    rng = np.random.default_rng(11)
    links, extra = [], []
    # ground: one collision plane, 10 m visual tiles (texture can't repeat in SDF), 3 variants each
    for k in range(3):
        Image.fromarray(turf(rng, 1024)).save(out / ("turf%d.png" % k))
        Image.fromarray(turf(rng, 1024, dark=True)).save(out / ("grass%d.png" % k))
    vis = []
    n = 0
    for ix in range(-4, 13):
        for iy in range(-4, 5):
            cx, cy = ix * 10.0 + 5 - 10, iy * 10.0 + 9
            inside = -5 <= cy <= 23 and -10 <= cx <= 100
            tex = out / (("turf%d.png" if inside else "grass%d.png") % (n % 3))
            vis.append("<visual name='g%d'><pose>%g %g 0 0 0 0</pose><cast_shadows>false</cast_shadows>"
                       "<geometry><plane><normal>0 0 1</normal><size>10 10</size></plane></geometry>%s</visual>"
                       % (n, cx, cy, mat(tex)))
            n += 1
    links.append("<link name='ground'><collision name='c'><geometry><plane><normal>0 0 1</normal>"
                 "<size>300 300</size></plane></geometry><surface><friction><ode><mu>0.8</mu><mu2>0.8</mu2>"
                 "</ode></friction></surface></collision>%s</link>" % "".join(vis))
    Image.fromarray(facade(rng)).save(out / "facade.png")
    Image.fromarray(panel(rng)).save(out / "panel.png")
    Image.fromarray(panel(rng, base=110)).save(out / "panel_dark.png")
    Image.fromarray(panel(rng, base=130)).save(out / "bark.png")
    crown = turf(rng, 512, dark=True)
    Image.fromarray(crown).save(out / "crown.png")
    for name, cx, cy, cz, sx, sy, sz in obstacles():
        tex = out / ("facade.png" if name.startswith("building") else
                     "panel_dark.png" if name.startswith("tunnel") else "panel.png")
        links.append(box_link(name, cx, cy, cz, sx, sy, sz, tex))
    # pads and markers (thin boxes, visual only so the drone lands on the ground plane)
    mk = dict(MARKERS)
    if mid_markers:
        mk.update(MID_MARKERS)
    for mid, (x, y, z, side, yaw) in mk.items():
        if mid in PADS:
            Image.fromarray(pad_tex(mid, side)).save(out / ("pad%d.png" % mid))
            links.append(box_link("pad_%d" % mid, x, y, z - 0.005, 5.0, 3.0, 0.01, out / ("pad%d.png" % mid),
                                  collide=False, yaw=yaw))
        elif mid == 2:
            Image.fromarray(marker_tex(mid, side)).save(out / "m2.png")
            links.append(box_link("box", x, y, 0.05, 0.15, 0.12, 0.10, out / "panel.png"))
            links.append(box_link("box_marker", x, y, z - 0.0005, side * 1.4, side * 1.4, 0.001, out / "m2.png",
                                  collide=False, yaw=yaw))
        else:
            Image.fromarray(marker_tex(mid, side)).save(out / ("m%d.png" % mid))
            links.append(box_link("marker_%d" % mid, x, y, z - 0.003, side * 1.4, side * 1.4, 0.006,
                                  out / ("m%d.png" % mid), collide=False, yaw=yaw))
    # trees outside the lidar's range, and far buildings past both ends
    for side_y in (-12.0, 30.0):
        for i, x in enumerate(np.arange(-20, 121, 8.0)):
            x += rng.uniform(-2, 2)
            yy = side_y + rng.uniform(-2, 2)
            h = rng.uniform(3, 6)
            links.append("<link name='tree_%d_%d'><pose>%g %g 0 0 0 0</pose>"
                         "<visual name='t'><pose>0 0 %g 0 0 0</pose><geometry><cylinder><radius>0.25</radius>"
                         "<length>%g</length></cylinder></geometry>%s</visual>"
                         "<visual name='c'><pose>0 0 %g 0 0 0</pose><geometry><sphere><radius>%g</radius></sphere>"
                         "</geometry>%s</visual></link>"
                         % (int(side_y), i, x, yy, h / 2, h, mat(out / "bark.png"), h + 1.0,
                            rng.uniform(1.5, 2.5), mat(out / "crown.png")))
    for i, (x, y) in enumerate([(-35, y) for y in range(-20, 41, 12)] + [(130, y) for y in range(-20, 41, 12)]):
        h = rng.uniform(8, 20)
        links.append(box_link("far_%d" % i, x, y, h / 2, 8, 10, h, out / "facade.png", collide=False))
    return """<?xml version="1.0" encoding="UTF-8"?>
<!-- generated by sim/ap/course.py -->
<sdf version="1.9">
  <world name="ap_course">
    <physics name="1ms" type="ignore"><max_step_size>0.001</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <scene><grid>false</grid><ambient>0.55 0.55 0.55 1</ambient><background>0.62 0.74 0.88 1</background><shadows>false</shadows></scene>
    <light name="sun" type="directional"><pose>0 0 50 0 0 0</pose><cast_shadows>false</cast_shadows><intensity>1</intensity>
      <direction>-0.4 0.3 -0.85</direction><diffuse>0.95 0.93 0.88 1</diffuse><specular>0.2 0.2 0.2 1</specular></light>
    <model name="course"><static>true</static>%s</model>
    <include><uri>model://ap_drone3kg</uri><pose degrees="true">0 0 0.195 0 0 0</pose></include>
    <spherical_coordinates><latitude_deg>-35.363262</latitude_deg><longitude_deg>149.165237</longitude_deg>
      <elevation>584</elevation><heading_deg>0</heading_deg><surface_model>EARTH_WGS84</surface_model></spherical_coordinates>
  </world>
</sdf>
""" % "".join(links)


def write(out, mid_markers=False):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.sdf").write_text(world_sdf(out, mid_markers))
    return out / "world.sdf"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--mid-markers", action="store_true")
    a = ap.parse_args()
    print(write(a.out, a.mid_markers))
