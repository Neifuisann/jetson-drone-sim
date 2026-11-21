#!/usr/bin/env python3
"""Floor / light / noise scenarios for the ArduPilot + Gazebo tests (sim/ap/run_test.py).

Each scenario writes its own world (the indoor room of sim/models/indoor_room, inlined so the floor
material can change) plus its textures into a run directory, and says how dark the sensors are.

  python3 sim/ap/scenarios.py --list
  python3 sim/ap/scenarios.py <scenario> <out_dir>      write out_dir/world.sdf + textures

What each floor is meant to stand for (the forward D430 sees the floor in the lower ~40 % of its
image at 1.5 m; the MTF-01P sees only the floor):

  concrete  textured concrete, 0.5 m tile joints, matte: the easy case (contrast ~150 DN)
  lowtex    smooth grey vinyl / sealed screed: features at 2-4 DN of contrast, matte
  shiny     polished tiles: little texture (~20 DN) under a glossy coat (roughness 0.08) and six
            ceiling lamps, so bright specular highlights move with the viewpoint, not the floor
  epoxy     shiny AND near-featureless (~4 DN): the worst floor we have seen in a lab
  dark      near-black low-contrast floor (old make_textures.py --floor dark)

Light is applied to the images after rendering (sim/ap/sensor_noise.py, same model as
scripts/ir_degrade.py: shot + read noise, auto-gain capped at x16), because Gazebo's images are
noise-free and a dark render is only low contrast, not noise. `light` = fraction of the room's
normal light for the IR pair, `flow_light` the same for the flow sensor (it has its own LED-less
exposure loop; below ~0.05 the PMW3901-class sensors stop reporting quality).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_textures import noise, wall  # noqa: E402

# name: floor style, wall style, floor roughness, ceiling lamps, light (IR), flow_light, notes
SCENARIOS = {
    "nominal":      dict(floor="concrete", wall="brick",   rough=0.9,  lamps=False, light=1.0,  flow_light=1.0),
    "lowlight":     dict(floor="concrete", wall="brick",   rough=0.9,  lamps=False, light=0.08, flow_light=0.08),
    "verydark":     dict(floor="concrete", wall="brick",   rough=0.9,  lamps=False, light=0.03, flow_light=0.03),
    "lowtex":       dict(floor="lowtex",   wall="brick",   rough=0.9,  lamps=False, light=1.0,  flow_light=1.0),
    "shiny":        dict(floor="shiny",    wall="brick",   rough=0.08, lamps=True,  light=1.0,  flow_light=1.0),
    "epoxy":        dict(floor="epoxy",    wall="brick",   rough=0.08, lamps=True,  light=1.0,  flow_light=1.0),
    "shiny_dim":    dict(floor="shiny",    wall="brick",   rough=0.08, lamps=True,  light=0.15, flow_light=0.15),
    "lowtex_dim":   dict(floor="lowtex",   wall="brick",   rough=0.9,  lamps=False, light=0.15, flow_light=0.15),
    "painted":      dict(floor="concrete", wall="painted", rough=0.9,  lamps=False, light=1.0,  flow_light=1.0),
    "worst":        dict(floor="epoxy",    wall="painted", rough=0.08, lamps=True,  light=0.15, flow_light=0.15),
}


def floor_tex(style, rng, size=2048):
    """2048 px over 20 m: 1 px ~ 1 cm."""
    def mixed():
        img = 0.45 * noise(rng, (size, size), 64) + 0.35 * noise(rng, (size, size), 16) + 0.20 * noise(rng, (size, size), 4)
        return (img - img.min()) / (img.max() - img.min())
    if style == "concrete":
        out = 60 + 150 * mixed()
        out[::50, :] *= 0.6
        out[:, ::50] *= 0.6
    elif style == "lowtex":
        out = 128 + 3 * mixed()
    elif style == "shiny":  # polished stone tiles: soft veining, thin joints every 0.6 m
        out = 120 + 20 * mixed()
        out[::60, :] *= 0.85
        out[:, ::60] *= 0.85
    elif style == "epoxy":
        out = 110 + 4 * mixed()
    elif style == "dark":
        out = 10 + 14 * mixed()
    else:
        raise ValueError(style)
    return out.clip(0, 255).astype(np.uint8)


def material(tex, rough, spec):
    return (f"<material><diffuse>1 1 1 1</diffuse><specular>{spec} {spec} {spec} 1</specular>"
            f"<pbr><metal><albedo_map>{tex}</albedo_map><roughness>{rough}</roughness>"
            f"<metalness>0.0</metalness></metal></pbr></material>")


BOXES = [  # name, pose, geometry  (sim/models/indoor_room)
    ("wall_north", "0 7 1.5 0 0 0", "<box><size>20.2 0.2 3</size></box>"),
    ("wall_south", "0 -7 1.5 0 0 0", "<box><size>20.2 0.2 3</size></box>"),
    ("wall_east", "10 0 1.5 0 0 0", "<box><size>0.2 14 3</size></box>"),
    ("wall_west", "-10 0 1.5 0 0 0", "<box><size>0.2 14 3</size></box>"),
    ("pillar_1", "4 2 1.5 0 0 0", "<cylinder><radius>0.25</radius><length>3</length></cylinder>"),
    ("pillar_2", "4 -2.5 1.5 0 0 0", "<cylinder><radius>0.25</radius><length>3</length></cylinder>"),
    ("pillar_3", "-5 3 1.5 0 0 0", "<cylinder><radius>0.25</radius><length>3</length></cylinder>"),
    ("crate_tall", "7 0 0.75 0 0 0.4", "<box><size>1 1 1.5</size></box>"),
    ("partition", "-3 -4 1 0 0 0", "<box><size>2 0.6 2</size></box>"),
    ("table_low", "1.5 5 0.4 0 0 0", "<box><size>1.5 1.5 0.8</size></box>"),
]


def world_sdf(sc, out):
    floor_png, wall_png = out / "floor.png", out / "wall.png"
    spec = 0.9 if sc["lamps"] else 0.05
    links = [f"""
    <link name="floor">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>20 14</size></plane></geometry>
        <surface><friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction></surface></collision>
      <visual name="v"><cast_shadows>false</cast_shadows>
        <geometry><plane><normal>0 0 1</normal><size>20 14</size></plane></geometry>
        {material(floor_png, sc['rough'], spec)}</visual>
    </link>"""]
    for name, pose, geo in BOXES:
        links.append(f"""
    <link name="{name}"><pose>{pose}</pose>
      <collision name="c"><geometry>{geo}</geometry></collision>
      <visual name="v"><geometry>{geo}</geometry>{material(wall_png, 0.9, 0.05)}</visual>
    </link>""")
    # A ceiling at 3 m, wall texture. Without it the top ~40 % of the forward IR images is empty
    # background: OpenVINS then kept ~20 features per camera, all of them SLAM, none reached the
    # MSCKF update, and in a hover the SLAM set died out (2026-11-21). Real rooms have ceilings.
    links.append(f"""
    <link name="ceiling"><pose>0 0 3.01 0 0 0</pose>
      <visual name="v"><geometry><box><size>20 14 0.02</size></box></geometry>{material(wall_png, 0.9, 0.05)}</visual>
    </link>""")
    lamps = ""
    if sc["lamps"]:
        # Six ceiling lamps 2.9 m up: on a glossy floor each shows as a bright spot whose
        # position depends on where the camera is, i.e. a feature that moves the wrong way.
        for i, (x, y) in enumerate([(x, y) for x in (-6, 0, 6) for y in (-3, 3)]):
            lamps += f"""
    <light name="lamp_{i}" type="point"><pose>{x} {y} 2.9 0 0 0</pose><cast_shadows>false</cast_shadows>
      <diffuse>1 1 1 1</diffuse><specular>1 1 1 1</specular><intensity>3</intensity>
      <attenuation><range>12</range><constant>0.3</constant><linear>0.1</linear><quadratic>0.02</quadratic></attenuation>
    </light>
    <model name="lamp_panel_{i}"><static>true</static><pose>{x} {y} 2.98 0 0 0</pose><link name="l">
      <visual name="v"><geometry><box><size>0.6 0.6 0.02</size></box></geometry>
        <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><emissive>1 1 1 1</emissive></material></visual>
    </link></model>"""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- generated by sim/ap/scenarios.py: {sc['name']} -->
<sdf version="1.9">
  <world name="ap_indoor">
    <physics name="1ms" type="ignore">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <scene>
      <grid>false</grid>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.7 0.7 0.7 1</background>
      <shadows>false</shadows>
    </scene>
    <light name="room_light" type="directional">
      <pose>0 0 10 0 0 0</pose><cast_shadows>false</cast_shadows><intensity>1</intensity>
      <direction>0.2 0.3 -0.9</direction>
      <diffuse>0.9 0.9 0.9 1</diffuse><specular>{0.6 if sc['lamps'] else 0.2} {0.6 if sc['lamps'] else 0.2} {0.6 if sc['lamps'] else 0.2} 1</specular>
    </light>{lamps}
    <model name="room"><static>true</static>{''.join(links)}
    </model>
    <include><uri>model://ap_quad</uri><pose degrees="true">0 0 0.195 0 0 0</pose></include>
    <spherical_coordinates>
      <latitude_deg>-35.363262</latitude_deg><longitude_deg>149.165237</longitude_deg><elevation>584</elevation>
      <heading_deg>0</heading_deg><surface_model>EARTH_WGS84</surface_model>
    </spherical_coordinates>
  </world>
</sdf>
"""


def write(name, out):
    sc = dict(SCENARIOS[name], name=name)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    Image.fromarray(floor_tex(sc["floor"], rng)).convert("RGB").save(out / "floor.png")
    Image.fromarray(wall(sc["wall"], rng)).convert("RGB").save(out / "wall.png")
    (out / "world.sdf").write_text(world_sdf(sc, out))
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.name:
        for k, v in SCENARIOS.items():
            print(f"{k:12s} {v}")
        return
    print(write(a.name, a.out))


if __name__ == "__main__":
    main()
