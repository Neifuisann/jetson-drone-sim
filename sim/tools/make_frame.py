#!/usr/bin/env python3
"""Generate sim/models/quad_frame: the real drone's airframe, built from PX4's stock x500.

The stock x500 (2.06 kg, 35 cm rotor square, 13" props, thrust/weight ~1.7) flew like a
different aircraft from ours: with our sensors added it hovered at 79% throttle and hit full
throttle in turns, where the real drone hovers at 43%. This script copies PX4's x500_base and
x500 motor plugins and rewrites the numbers that matter for flight to the real drone's:

  mass       2.8 kg all-up (user-measured), including the sensors that x500_full adds
  geometry   30 x 30 cm square between motor centres (user-measured)
  motors     Hobbywing XRotor 3115 900KV, 10" props (ASSUMED prop size), 4S
  thrust     max per motor from the real logs: hover thrust setpoint 0.43 with PX4's linear
             thrust model (THR_MDL_FAC 0) -> thrust/weight 1/0.43 = 2.33, 1.63 kg per motor.
             That matches what a 3115 900KV swings a 10" prop to on 4S.
  inertia    estimated from a parts breakdown below (not measured)

Run after changing any number here, then restart the sim (no PX4 rebuild needed):
    python3 sim/tools/make_frame.py
The Kakute H7 stage of the same drone (same frame, motors, battery; BLHeli_S on DShot300 hovers at
0.35 with THR_MDL_FAC 0, logs 2026-11-25) is a second frame with only the hover thrust changed.
--hover 0.39 makes PX4's hover thrust estimate read 0.35 in the sim (0.35 gave 0.311: the sim's
SIM_GZ_EC_MIN 150 rad/s offset and THR_MDL_FAC 0.75 curve do not map exactly):
    python3 sim/tools/make_frame.py --name kakute_frame --hover 0.39
The T810-plate frame (docs/frame-t810-quad.md: 250 mm arms, motors at r ~280 mm) and a reference
copy of today's 30 cm frame with the same parts list (117 g per motor + prop + mount, 16 x 14 mm
CF tubes), so that the two differ only in arm length (rate-gain check, 2026-11-26):
    python3 sim/tools/make_frame.py --name t810_frame --hover 0.39 --arm-xy 0.198 --motor-mass 0.117 --tube 0.073
    python3 sim/tools/make_frame.py --name kakute_r212_frame --hover 0.39 --motor-mass 0.117 --tube 0.073

The fully loaded drone (2026-12-01, fitted to the real sess144 flight with real/laptop/px4_sysid.py:
3087 g and inertia from docs/drone-layout.md, motor lag +10 ms, yaw moment x1.5; t810_quad carries
only 0.051 kg of sensor links, hence --sensor-links):
    python3 sim/tools/make_frame.py --name t810_loaded_frame --mass 3.087 --sensor-links 0.051 \
        --inertia 0.0370 0.0328 0.0551 --hover 0.44 --arm-xy 0.198 --motor-mass 0.117 --tube 0.073 \
        --tau 0.035 0.045 --moment 0.024

Propeller vibration is not modelled here (Gazebo's IMU noise is random, not a tone); it is added
inside PX4's sim bridge instead: scripts/sim.sh --vibration real.
"""
import argparse
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
PX4_MODELS = ROOT / "PX4-Autopilot/Tools/simulation/gz/models"
_ap = argparse.ArgumentParser()
_ap.add_argument("--name", default="quad_frame", help="model name and folder under sim/models")
_ap.add_argument("--hover", type=float, default=None, help="hover thrust (fraction of max)")
_ap.add_argument("--arm-xy", type=float, default=0.15,
                 help="motor centre offset in x and y, m (0.15 = 30 cm square, motor r 212 mm)")
_ap.add_argument("--motor-mass", type=float, default=0.09, help="motor mass at each arm tip, kg")
_ap.add_argument("--tube", type=float, default=0.0,
                 help="arm tube mass per metre, kg/m, from r 55 mm to 20 mm past the motor (0 = none)")
_ap.add_argument("--mass", type=float, default=2.8,
                 help="all-up mass of the sim model, kg (frame + the sensor links it carries)")
_ap.add_argument("--sensor-links", type=float, default=None,
                 help="mass of the sensor links the model adds on top of this frame, kg "
                      "(default 0.271 = x500_full's; 0.051 = t810_quad's flow + rangefinder)")
_ap.add_argument("--inertia", type=float, nargs=3, default=None, metavar=("IXX", "IYY", "IZZ"),
                 help="base_link inertia, kg m^2, instead of the parts-breakdown estimate")
_ap.add_argument("--tau", type=float, nargs=2, default=None, metavar=("UP", "DOWN"),
                 help="motor time constants, s (default 0.025 0.035)")
_ap.add_argument("--moment", type=float, default=None,
                 help="yaw moment constant, m (default 0.016, the x500's)")
_args = _ap.parse_args()
NAME = _args.name
OUT = ROOT / "sim/models" / NAME

G = 9.81
MASS_TOTAL = _args.mass  # kg, ready to fly (2.8 default)
SENSOR_LINKS = 0.05 + 0.001 + 0.19 + 0.03  # flow, rangefinder, lidar, camera links in x500_full
if _args.sensor_links is not None:
    SENSOR_LINKS = _args.sensor_links
ROTOR_LINK = 0.016  # prop mass per rotor link (kept from x500)
ARM_XY = _args.arm_xy  # m, motor centre offset from the middle in x and y (0.15: 30 cm square)
PROP_IN = 10.0  # ASSUMED
HOVER_THRUST = 0.43  # real logs: hover_thrust_estimate 0.41-0.45 over six flights
if _args.hover is not None:
    HOVER_THRUST = _args.hover
W_MAX = 1100.0  # rad/s at full command: 900KV x 14.8 V ~ 1390 rad/s unloaded, ~80% loaded
TAU_UP, TAU_DOWN = _args.tau if _args.tau else (0.025, 0.035)  # s, ASSUMED: 10" props spin up slower than the x500's
MOMENT_CONST = _args.moment if _args.moment else 0.016  # yaw torque / thrust, kept from x500

# ---- inertia from a parts breakdown (base_link only; sensor links add their own) ----
base_mass = MASS_TOTAL - SENSOR_LINKS - 4 * ROTOR_LINK
motors = 4 * _args.motor_mass  # 3115 motor + bell (+ prop mount), at the arm tips
r_mot = ARM_XY * 2 ** 0.5
r_in, r_out = 0.055, r_mot + 0.020  # arm tube: from the clamp stop to 20 mm past the motor
tubes = 4 * _args.tube * (r_out - r_in)
i_tubes = tubes * (r_out ** 3 - r_in ** 3) / (3 * (r_out - r_in))  # about z; half of it on x and y
battery, bat_box = 0.65, (0.16, 0.05, 0.045)  # 4S 6200 mAh, lengthwise along x
rest = base_mass - motors - tubes - battery
rest_box = (0.20, 0.15, 0.08)  # frame centre, FC, Jetson, ESCs, wiring


def box(m, a, b, c):
    return (m / 12 * (b * b + c * c), m / 12 * (a * a + c * c), m / 12 * (a * a + b * b))


ixx, iyy, izz = (sum(v) for v in zip(
    box(battery, *bat_box),
    box(rest, *rest_box),
    (motors * ARM_XY ** 2, motors * ARM_XY ** 2, motors * 2 * ARM_XY ** 2),
    (i_tubes / 2, i_tubes / 2, i_tubes),
))
if _args.inertia:
    ixx, iyy, izz = _args.inertia

t_max = MASS_TOTAL * G / (4 * HOVER_THRUST)  # N per motor
motor_const = t_max / W_MAX ** 2

# ---- rewrite PX4's x500_base ----
sdf = (PX4_MODELS / "x500_base/model.sdf").read_text()
sdf = sdf.replace("<model name='x500_base'>", "<model name='%s'>" % NAME)
sdf = re.sub(r"<mass>2\.0</mass>", "<mass>%.4f</mass>" % base_mass, sdf, count=1)
sdf = re.sub(r"<ixx>[^<]*</ixx>", "<ixx>%.5f</ixx>" % ixx, sdf, count=1)
sdf = re.sub(r"<iyy>[^<]*</iyy>", "<iyy>%.5f</iyy>" % iyy, sdf, count=1)
sdf = re.sub(r"<izz>[^<]*</izz>", "<izz>%.5f</izz>" % izz, sdf, count=1)
sdf = sdf.replace("0.174", "%.3f" % ARM_XY)  # motor mounts and rotor links (8 places)
# props: the mesh is a 13" prop; x500 scales it to 11"
s_old, s_new = 0.8461538461538461, PROP_IN / 13.0
k = s_new / s_old
sdf = sdf.replace("%r" % s_old, "%.4f" % s_new)
sdf = sdf.replace("-0.14638461538461536", "%.5f" % (-0.14638461538461536 * k))
sdf = sdf.replace("0.2792307692307692", "%.4f" % (0.0254 * PROP_IN))
assert sdf.count("%.3f" % ARM_XY) >= 8, "x500_base layout changed; check the replacements"
# IMU: ask for 1 kHz; Gazebo caps it at the world physics rate (250 Hz indoor, 1 kHz indoor_1k)
_imu = sdf.index('<sensor name="imu_sensor" type="imu">')
_ur = sdf.index("<update_rate>250</update_rate>", _imu)
sdf = sdf[:_ur] + ("<update_rate>1000</update_rate> <!-- capped at the world physics rate: 250 Hz in "
                   "indoor.sdf, 1 kHz in indoor_1k.sdf -->") + sdf[_ur + len("<update_rate>250</update_rate>"):]

# ---- motor plugins from PX4's x500, with our motor numbers ----
plugins = (PX4_MODELS / "x500/model.sdf").read_text()
plugins = plugins[plugins.index("<plugin"): plugins.rindex("</plugin>") + len("</plugin>")]
plugins = re.sub(r"<timeConstantUp>[^<]*", "<timeConstantUp>%g" % TAU_UP, plugins)
plugins = re.sub(r"<timeConstantDown>[^<]*", "<timeConstantDown>%g" % TAU_DOWN, plugins)
plugins = re.sub(r"<maxRotVelocity>[^<]*", "<maxRotVelocity>%g" % W_MAX, plugins)
plugins = re.sub(r"<motorConstant>[^<]*", "<motorConstant>%.4e" % motor_const, plugins)
plugins = re.sub(r"<momentConstant>[^<]*", "<momentConstant>%g" % MOMENT_CONST, plugins)

header = """<!--
  GENERATED by sim/tools/make_frame.py from PX4's x500_base + x500. Do not edit by hand.
  Real drone: %.1f kg, %.0f cm motor square, XRotor 3115 900KV, %.0f" props (assumed), 4S.
  Max thrust %.2f N per motor (thrust/weight %.2f), inertia %.4f %.4f %.4f kg m^2 (estimated).
-->
""" % (MASS_TOTAL, 200 * ARM_XY, PROP_IN, t_max, 4 * t_max / (MASS_TOTAL * G), ixx, iyy, izz)
sdf = sdf.replace("<sdf version='1.9'>", header + "<sdf version='1.9'>", 1)
sdf = sdf.replace("  </model>\n</sdf>", "    " + plugins + "\n  </model>\n</sdf>")
assert "MulticopterMotorModel" in sdf

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "model.sdf").write_text(sdf)
(OUT / "model.config").write_text("""<?xml version="1.0"?>
<model>
  <name>%s</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>%s (generated from PX4 x500 by sim/tools/make_frame.py)</description>
</model>
""" % (NAME, "Real drone airframe" if NAME == "quad_frame" else "Real drone airframe, hover %.2f" % HOVER_THRUST))
print("wrote %s: base %.3f kg, Ixx %.4f Iyy %.4f Izz %.4f, motorConstant %.4e (%.2f N max, T/W %.2f)" % (
    OUT / "model.sdf", base_mass, ixx, iyy, izz, motor_const, t_max, 4 * t_max / (MASS_TOTAL * G)))
