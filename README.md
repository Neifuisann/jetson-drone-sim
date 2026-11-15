# Drone simulation workspace

PX4 v1.17.0 SITL + Gazebo Harmonic + ROS 2 Jazzy, for developing the quadcopter stack
(MicoAir H7v2, Jetson Nano, RealSense, YDLidar, MTF-01P) before it flies.

## Layout

| Path | What |
|---|---|
| `PX4-Autopilot/` | Flight software, tag `v1.17.0`, built for simulation (`px4_sitl_default`) |
| `Micro-XRCE-DDS-Agent/`, `install/agent/` | PX4 <-> ROS 2 bridge, v2.4.3 (source and local install) |
| `ros2_ws/` | ROS 2 workspace; `src/px4_msgs` is on `release/1.17` and must match the PX4 version |
| `sim/` | Our own drone model, indoor world, PX4 settings file and ROS bridge config |
| `scripts/` | Start, environment and test scripts |
| `logs/` | Build and run logs |

## Daily use

Terminal 1 — simulator (Ctrl-C stops PX4, Gazebo and the agent):

```bash
scripts/sim.sh x500 --no-gcs
```

Terminal 2 — ROS 2 side:

```bash
source scripts/env.sh
python3 scripts/offboard_hover_test.py
```

The test arms, climbs to 3 m, hovers 8 s, lands, and prints `PASS` or `FAIL` with a reason.

## The full-sensor drone (`x500_full`)

One quad carrying stand-ins for all the real sensors, in a 20 x 14 m indoor room with textured
floor and walls, three pillars and three boxes. No GPS: PX4 holds position on optical flow.

| Real sensor | Simulated as | Goes to |
|---|---|---|
| MTF-01P flow | 42-degree flow camera, 50 Hz | PX4 (EKF2) |
| MTF-01P rangefinder | single beam down, 0.05-12 m, 50 Hz | PX4 (EKF2) |
| YDLidar S2 Pro | 360 points, 0.12-8 m, 10 Hz | PX4 (`obstacle_distance`) and ROS `/scan` |
| RealSense D430 depth | 424x240, 87-degree FOV, 0.2-10 m, 15 Hz | ROS `/camera/depth/image_rect_raw` |
| RealSense D430 IR pair | 2 x 424x240 mono, 50 mm baseline, 15 Hz | ROS `/camera/infra1` and `/camera/infra2` |

Three terminals:

```bash
scripts/sim.sh x500_full --world indoor --no-gcs
```

```bash
scripts/bridge.sh
```

```bash
source scripts/env.sh && python3 scripts/check_sensors.py
```

`check_sensors.py` prints rate and content per topic and saves one frame per camera to `logs/`.
Fly it with `python3 scripts/offboard_hover_test.py --alt 1.5` (the walls are 3 m high; above
that the lidar sees nothing).

Edit the model in `sim/models/x500_full/model.sdf`; changes apply on the next start. Re-run
`scripts/install_model.sh` only after adding a new model, world or airframe, or after
re-cloning PX4. It links `sim/` into the PX4 tree and adds one line to PX4's airframe list.

Ranges marked `ASSUMED` in the model (MTF-01P 12 m, S2 Pro 0.12-8 m) are from memory of the
datasheets, not measured. The lidar uses 360 points per turn instead of the real 300 because
PX4's bridge needs whole-degree spacing.

To test optical flow on bad floors, regenerate the floor texture and restart:

```bash
python3 sim/tools/make_textures.py --floor dark
```

(`dark` is near-black with very low contrast, `plain` has no features, default is `concrete`.)

## Stock PX4 models

Single-sensor models that ship with PX4:

| Command | Simulated sensor | Real counterpart |
|---|---|---|
| `scripts/sim.sh x500_flow` | downward optical flow + rangefinder | MicoAir MTF-01P |
| `scripts/sim.sh x500_depth` | forward depth camera | RealSense D430 |
| `scripts/sim.sh x500_lidar_2d` | 360-degree 2D lidar | YDLidar S2 Pro |

Options: `--world <name>` (default `default`), `--headless` (no Gazebo window), `--no-gcs`
(arm without QGroundControl connected).

## Things that will bite you

- **Do not build or start PX4 from a shell with ROS sourced.** PX4 links against the system
  Gazebo in `/usr`; ROS ships its own copy. `scripts/sim.sh` strips the ROS paths for you, but
  a manual `make px4_sitl` in a ROS shell can mix the two.
- **Keep NumPy below 2 in `~/.local`.** PX4's setup installs Python packages with pip; a newer
  pandas pulls NumPy 2, which shadows Ubuntu's 1.26 and breaks ROS packages such as `cv_bridge`.
  Currently pinned: `pandas<2.3`, system NumPy 1.26.4.
- **PX4 topic names carry a version suffix** when the message version is above 0, for example
  `/fmu/out/vehicle_status_v1` and `/fmu/out/vehicle_local_position_v1`.
- **Without `--no-gcs` PX4 will not arm** unless QGroundControl is connected (`NAV_DLL_ACT=2`).
- **Camera images are stamped with frame `camera_link`** (x forward, z up), not a ROS optical
  frame (z forward). Visual odometry will need a static transform for that.
- Flight logs accumulate in `PX4-Autopilot/build/px4_sitl_default/rootfs/log/` (tens of MB per run).

## Fresh clone

Git tracks only our own files (`sim/`, `scripts/`, this README). The upstream trees, builds
and `logs/` are ignored. To set up from a fresh clone of this repository:

```bash
git clone --recursive --branch v1.17.0 https://github.com/PX4/PX4-Autopilot.git
```

```bash
git clone --branch v2.4.3 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git
```

```bash
git clone --branch release/1.17 https://github.com/PX4/px4_msgs.git ros2_ws/src/px4_msgs
```

```bash
scripts/install_system.sh
```

```bash
cmake -S Micro-XRCE-DDS-Agent -B Micro-XRCE-DDS-Agent/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/install/agent" && cmake --build Micro-XRCE-DDS-Agent/build -j && cmake --install Micro-XRCE-DDS-Agent/build
```

```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build
```

```bash
scripts/install_model.sh
```

## Rebuilding

```bash
cd PX4-Autopilot && make px4_sitl_default
```

```bash
cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build
```

`scripts/install_system.sh` is the one-time system install (ROS 2, Gazebo, PX4 dependencies).
The ARM toolchain for building real MicoAir firmware (`micoair_h743-v2`) was skipped; run
`PX4-Autopilot/Tools/setup/ubuntu.sh` without `--no-nuttx` when you need it.
