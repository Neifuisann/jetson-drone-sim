# Docs index

Pick by task. Topic docs describe how things are now; `journal/` keeps the dated evidence.

| Task | Read |
|---|---|
| Which machine/FC is which, addresses, sudo, networks, where data lives | [systems.md](systems.md) |
| Run, record, replay or tune VIO on the bench | [bench-vio.md](bench-vio.md) |
| Calibrate camera-IMU (Kalibr, time shift), score VIO against a target | [calibration.md](calibration.md) |
| Jetson software, Docker images, Wi-Fi, RealSense on USB 2 | [jetson.md](jetson.md) |
| YDLIDAR S2 Pro wiring and node | [lidar.md](lidar.md) |
| Simulator: start, sensors, VIO tests, batch runs, fresh clone | [sim.md](sim.md) |
| ArduPilot drone in Gazebo: floors, low light, noise, real OpenVINS + EKF3 in the loop | [sim-ap.md](sim-ap.md) |
| What to build next for hold / go-to / autonomy, and why (sim results) | [autonomy-plan.md](autonomy-plan.md) |
| PX4 drone: vibration, notch filters, baro, re-tune | [px4-drone.md](px4-drone.md) |
| ArduPilot drone + MTF-01P flow | [ardupilot-drone.md](ardupilot-drone.md) |
| VIO + flow + depth for position hold on that drone (Jetson -> FC) | [vio-flow-fusion.md](vio-flow-fusion.md) |
| Field walks over wfb-ng: belly camera, VIO, start/stop recording from the laptop window | [wfb-field.md](wfb-field.md) |
| PX4 firmware change for the filtered IMU over DDS | [../real/firmware/README.md](../real/firmware/README.md) |
| Pi camera stream | [../real/camera/README.md](../real/camera/README.md) |
| Known pitfalls | [gotchas.md](gotchas.md) |
| Why a setting is what it is (Nov 16-20 bench notes) | [journal/2026-11_jetson-bench-vio.md](journal/2026-11_jetson-bench-vio.md) |
| VIO + flow fusion SITL runs (Nov 20) | [journal/2026-11_vio-flow-fusion.md](journal/2026-11_vio-flow-fusion.md) |
| ArduPilot + Gazebo scenario runs, sim bugs found (Nov 20-21) | [journal/2026-11_ap-scenarios.md](journal/2026-11_ap-scenarios.md) |

## Writing docs here

- Topic docs: current state first (what to run, the numbers in use), then open issues. Update them
  when a default changes; do not let them grow into logs.
- New experiments: add a dated section to a journal file (`journal/YYYY-MM_<topic>.md`) with the
  recording names, commands and numbers, then update the topic doc's summary line and table.
- Plain language, units on every number, recording names so results can be reproduced.
