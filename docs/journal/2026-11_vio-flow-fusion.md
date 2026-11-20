# VIO + flow fusion for the ArduPilot drone (2026-11)

## 2026-11-20: design choices, checked in the ArduPilot source (`~/src/ardupilot` at `2959cdfa`)

- `EK3_SRC_OPTIONS` bit 0 (FuseAllVelocities): `AP_NavEKF_Source::useVelXYSource()` returns true
  for a velocity source used in *any* source set, so set 1 = ExtNav pos/vel and set 2 = flow fuse
  both at once. `readyToUseOptFlow()` uses the same test, so with ExtNav gone the EKF drops to flow
  velocity aiding on its own (stays "absolute" for `posRetryTimeUseVel_ms` 10 s, then relative).
- Bit 1 (AlignExtNavPosWhenUsingOptFlow) only acts while the active set's velocity is flow
  (`align_inactive_sources()`), so it never moves the VIO frame while set 1 is in use.
- ExtNav backends: `VISO_TYPE 2` (T265) ignores data for 1 s after a reset and aligns yaw only
  once at start; `3` (VOXL) re-aligns yaw and position on each reset, but to the *last VIO
  position*, not the EKF's. Both pre-arm on roll/pitch/yaw vs AHRS within 10 deg. `1` (MAV) does
  no alignment: chosen, the Jetson aligns each session to the EKF (yaw from ATTITUDE, position
  from LOCAL_POSITION_NED backed off by velocity x pose age).
- EKF3 keeps ExtNav samples >= 50 ms apart (`sensorIntervalMin_ms`): 15 Hz poseimu loses none.
- `GCS_MAVLINK::send_opticalflow()` puts compensated flow in rad/s into `flow_comp_m_x/y` (the
  field name says metres; it is not) and EKF height above ground into `ground_distance`.
- The FC's ODOMETRY velocity is body frame (`vel = q * vel` in `handle_odometry`), frames must be
  `MAV_FRAME_LOCAL_FRD` / `MAV_FRAME_BODY_FRD` or the message is dropped.
- Lua source switching (`ahrs-source.lua`) was dropped: scripts live on the SD card (dead) and a
  ROMFS script would mean another SWD flash.

## 2026-11-20: SITL runs (`real/laptop/sitl_vio_test.py`)

ArduCopter SITL built from `~/src/ardupilot` (`./waf configure --board sitl && ./waf copter`,
2 min 15 s), quad, no GPS, SITL flow (`FLOW_TYPE 10`, `SIM_FLOW_RND 0.05`) and rangefinder, wind
3 m/s with turbulence 1, `ap_vio_flow.param` + `VISO_DELAY_MS 80`. Fake OpenVINS: the SITL truth
80 ms old, 15 Hz, 3 mm noise, random heading and origin per session, constant drift per axis
drawn with sigma `--drift`. GUIDED hold at 1.5 m; numbers are metres, max over the phase.
"wander" = true position from where the phase started; "EKF drift" = growth of EKF minus truth.

| Run (seed, drift) | hold 30 s VIO | dropout 10 s | restart 30 s (new frame) | flow only 40 s | VIO back 15 s |
|---|---|---|---|---|---|
| A (1, 2 mm/s) | wander 0.13, EKF 0.12 | 0.10 / 0.09 | 0.06 / 0.05 | 0.16 / 0.13 | 0.11 / 0.07 |
| B (2, 2 mm/s) | 0.16 / 0.07 | 0.06 / 0.04 | 0.10 / 0.10 | 0.18 / 0.16 | 0.11 / 0.04 |
| C (1, 10 mm/s) | 0.48 / 0.53 | 0.06 / 0.09 | 0.49 / 0.56 | 0.17 / 0.14 | 0.28 / 0.32 |

What this shows:
- The chain works end to end in a real EKF3: ODOMETRY accepted ("is using external nav data"),
  flow fused at the same time ("fusing optical flow"), EKF flags 0x33f (absolute position).
- VIO restarts in a new frame (heading and origin random) cause no jump: 0.03-0.10 m, same as
  hover noise. Losing VIO for 10 s keeps the hold on flow (<= 0.10 m).
- With VIO in, the EKF follows the VIO position: run C's 1 cm/s drift went straight into the
  hold (0.5 m in 30 s). Position hold can only be as good as the VIO's hover drift; on the bench
  OpenVINS ended 0.07 m off after an in-place run (bench-vio.md), i.e. run A/B territory.
- SITL flow has no scale error, no bias, perfect texture: flow-only holds 0.16-0.18 m here,
  so SITL cannot show what VIO buys over a real MTF-01P. That needs the real drone.
- Sign check: the Bridge's flow-to-body-velocity mapping was inverted at first (gain -1.0 vs
  truth); fixed to (flow_comp_m_y, -flow_comp_m_x) x height, now +1.00/+1.00 to +1.06/+1.00.
- GUIDED takeoff is refused (COMMAND_ACK result 4) until an EKF origin is set: no GPS, no origin.
- Every run ends with "EKF variance: position lost" + "EKF Failsafe" ~1.3 s after touchdown,
  while still armed in LAND (run D = B again with SITL file logging, `logs/00000001.BIN`): the
  SITL rangefinder reads 0.00-0.01 m on the ground, the flow innovations blow up (XKF5 FIX/FIY
  30-50) while the ExtNav position test ratio stays at 0.00 (XKF4 SP), one EKF lane switches.
  A flow-at-zero-height effect, not a VIO one; on the drone `RNGFND1_GNDCLR` (still unset) is
  what tells EKF3 the on-ground range. Check it in the first real landing log.
- The `~/src/ardupilot` tree is now configured for `sitl`: reconfigure for the drone before the
  next firmware build (`./waf configure --board MicoAir743v2 --extra-hwdef=...`, see
  real/firmware/ardupilot_micoair743v2/README.md).
