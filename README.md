# Jetson drone workspace

Quadcopter companion-computer stack: a Jetson Nano with a RealSense D430, flight-controller IMU,
optical flow and lidar, developed in a PX4 + Gazebo simulator on the laptop and on a real test
bench, with visual-inertial odometry (OpenVINS) as the main goal. It flies on a Tarot T810 quad with a
Holybro Kakute H7 on PX4 v1.18.0 + our patches ([docs/systems.md](docs/systems.md)).

## Layout

| Path | What |
|---|---|
| `docs/` | All documentation: start at [docs/README.md](docs/README.md) |
| `sim/`, `scripts/` | Simulator: drone models, world, PX4 patches, OpenVINS configs; start/test scripts ([docs/sim.md](docs/sim.md)) |
| `real/jetson/` | Runs **on the Jetson** (copied by `real/jetson/sync.sh`): Dockerfiles, VIO launcher, sensor nodes, Wi-Fi tools |
| `real/laptop/` | Runs **on the laptop** against the bench: VIO launcher icon, loop recording, replays, scoring, checks |
| `real/kalibr/` | Kalibr image, AprilGrid target, conversion and evaluation tools, results |
| `real/openvins_bench/` | OpenVINS config used on the bench (copied to the Jetson) |
| `real/params/`, `real/firmware/` | Flight-controller parameter files and firmware patches (PX4 and ArduPilot) |
| `real/camera/`, `real/mtf01/` | Raspberry Pi camera stream; MTF-01P bench tool |
| `real/loopclose/` | Lidar map localisation and loop closure (`scan_loc.py`, [docs/lidar-loc.md](docs/lidar-loc.md)) |
| `real/frame/` | Tarot T810 quad frame: plate measurements, clamp, layout, FEA ([docs/frame-t810-quad.md](docs/frame-t810-quad.md), [docs/drone-layout.md](docs/drone-layout.md)) |
| `real/basalt/`, `real/vins/`, `real/orbslam3/` | Other VIO / relocalisation tried against OpenVINS ([docs/bench-vio.md](docs/bench-vio.md)) |
| `rl/` | RL navigation policy: training sim, Kaggle / Colab runners ([docs/rl-policy.md](docs/rl-policy.md)) |
| `pcb/` | KiCad boards (4-layer V3, 6-layer IOMU, `rover_drone_h743` FC design) |
| `prompts/` | Briefs written for other AI models (RTH + precision landing) |
| `PX4-Autopilot/`, `Micro-XRCE-DDS-Agent/`, `ros2_ws/` | Upstream trees and builds, git-ignored ([docs/sim.md](docs/sim.md), "Fresh clone") |
| `data_bench/`, `logs/` | Recordings and run logs, git-ignored |

## Quick start

Simulator (two terminals):

```bash
scripts/sim.sh x500_full --world indoor --no-gcs
```

```bash
source scripts/env.sh && python3 scripts/offboard_hover_test.py --alt 1.5
```

Bench VIO (Jetson on the USB cable, viewer on http://localhost:8091):

```bash
real/laptop/bench-vio-laptop.sh
```

For AI agents: [CLAUDE.md](CLAUDE.md).
