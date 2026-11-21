# ArduPilot drone: MicoAir743v2 + MTF-01P optical flow

Since 2026-11-19 the user calls this "the drone" (on the laptop's USB). Not the PX4 quad of
[px4-drone.md](px4-drone.md), and not the bench FC (Omnibus F4 Pro, [bench-vio.md](bench-vio.md)).
Always check the USB descriptor / HEARTBEAT autopilot type before assuming PX4 or ArduPilot.

## Firmware

ArduCopter 4.8.0 at `2959cdfa` + two changes, built in `~/src/ardupilot`, source changes and build
steps in [../real/firmware/ardupilot_micoair743v2/README.md](../real/firmware/ardupilot_micoair743v2/README.md):

- `FLOW_OPTIONS` bit 1 (value 2): average MAVLink flow over >= 53 ms windows. Stock EKF3 keeps one
  sample per 50 ms and drops the rest. At rest the flow std fell from 0.17 to 0.067 rad/s (x).
- `no_baro.hwdef`: the board's SPL06 baro is dead; boot without it, height from the rangefinder.

Flashing: the USB bootloader stopped accepting writes after the first flash, so the app went in over
SWD (WCH-Link in DAP mode, pyocd in `~/opt/pyocd-venv`, app at 0x08020000). A full flash backup is
kept next to the binaries (git-ignored).

## Parameters

- `real/params/ap_mtf01p_flow_uart1.param`: SERIAL1 MAVLink 115200, `FLOW_TYPE 5`, `RNGFND1_TYPE 10`,
  EKF3 sources flow velocity + rangefinder height (`EK3_SRC1_POSZ 2`), no GPS, logging options.
- `real/params/ap_set_params.py`: set a param file over MAVLink with read-back (refuses when armed).
- `real/params/fc_backup/micoair743v2_ap480_20261119_1842.param`: all 1220 params before our changes.
  The SWD flash reset everything to defaults once (calibration, RC, motor `SERVOx_FUNCTION`!):
  after any reflash, compare against this backup.

## MTF-01P

- Must be in MicoAssistant **"mav-apm"** mode with `mav_id 200` (the "PX4 MAV" mode sends
  OPTICAL_FLOW_RAD, which ArduPilot ignores). Delivers OPTICAL_FLOW at a true 100 Hz.
- Bench tool for the sensor alone: `real/mtf01/mtf01_tool.py`.
- `SET_MESSAGE_INTERVAL` for flow is not persistent across reboots.

## VIO + depth from the Jetson (2026-11-20)

The Jetson rides on the drone (D430 forward, level; FC on the Jetson's USB) and feeds OpenVINS as
ExtNav, fused together with the flow, and the depth as a proximity sensor:
[vio-flow-fusion.md](vio-flow-fusion.md). Params: `real/params/ap_vio_flow.param`,
`real/params/ap_depth_avoid.param`. The FC's DataFlash log now goes over MAVLink to the Jetson
(`LOG_BACKEND_TYPE 2`, `data/fclog/`), which replaces the dead SD card.

## Sim results and plan (2026-11-21)

ArduPilot SITL + Gazebo with real OpenVINS on bad floors / low light ([sim-ap.md](sim-ap.md)):
keep `FLOW_OPTIONS 2` (raw 100 Hz flow is 2-3x worse), VIO + flow holds 0.09-0.14 m vs 0.24-0.30 m
flow only, and a new `FLOW_QUAL_MIN` firmware option is recommended. What to do next, in order:
[autonomy-plan.md](autonomy-plan.md).

## Open (as of 2026-11-19)

- SD card dead (no logging), user said skip it.
- Not set yet: `FLOW_ORIENT_YAW` (verify with a props-off roll/pitch test before flying),
  `FLOW_FXSCALER/FYSCALER`, `FLOW_POS_*`, `RNGFND1_GNDCLR`, `EK3_FLOW_DELAY`.
