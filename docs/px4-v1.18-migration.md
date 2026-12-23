# PX4 v1.18.0 migration plan (Kakute H7 + T810)

Status 2026-12-13: **done, the FC runs v1.18.0.** Flashed 2026-12-08 17:43 (`..._port12_local_tko_gcc10_20261208.px4`),
then 2026-12-12 `px4_v1.18.0_kakuteh7_port12_local_tko_3motfix_bdshotfd_ihdg_gcc10_20261211.px4` (1,627,268 B, gcc 10;
image contents: `real/firmware/px4_kakuteh7/README.md`). Flown from 2026-12-08 (log127) to log148 (2026-12-12).
Where the steps of section 5 ended up:
- 5.3 / 5.5: the first v1.18 flights ran BDShot300 + EDT with `FT_3MOT_EN 1`; motor 2 stopped 3 times in ~7.3 min
  airborne (log128, log131, log134), and the FTC landed none of them. Since 2026-12-09 20:49 one-way DShot300
  (`PWM_MAIN_TIM0/1 -4`), 0 stops in log139/log140; `FT_3MOT_EN 0` since 2026-12-11 (docs/3motor-emergency-landing.md).
- 5.4 (BDShot + RPM notch): done. BDShot300 + EDT and `IMU_GYRO_DNF_EN 3` since 2026-12-15 with the new AM32 ESCs (docs/kakute-h7.md "ESCs").
- 4.4: the Jetson's px4_msgs now come from the flashed tree (`real/jetson/px4_msgs_update.sh`, docs/jetson.md).
- 5.1 (unit tests, SITL on v1.18) is still open: the SITL tree is v1.17.0.

The rest of this page is the plan as written on 2026-12-08, before the flash.

Plan status 2026-12-08: plan only, nothing flashed, no FC parameter changed. The FC then ran
`px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_3mot_20261207.px4` (`.bin` 1,623,256 B).

All our patches were replayed onto stock PX4 `v1.18.0` (commit `935addf1d6`, tagged 2026-11-24) in a
scratch clone and the result **builds for `holybro_kakuteh7_default`: 1,637,864 B, 89.26 % of flash,
66,072 B under the 1,703,936 B ArduPilot bootloader cap** (gcc 13.2.1). The ported patches are in
`real/firmware/px4_kakuteh7/v1.18.0_port/`. Nothing in that port has run on hardware or in SITL yet.

## 1. Why upgrade (what v1.18.0 gives this drone)

| Change in v1.18.0 | What it means here |
|---|---|
| Bidirectional DShot on every timer (`PWM_MAIN_TIMx` = `-7` BDShot300), STM32 DShot bit timing fixed (ran ~5 % fast, 33/67 % duty instead of 37.5/75 %), EDT enable that works on Bluejay (#28511, #28436, #28826), bad GCR frames rejected (#29553) | Our motors sit on TIM3 (outputs 1-2) and TIM2 (outputs 3-4). v1.17 could capture eRPM on one timer only, so `DSHOT_BIDIR_EN 1` would have stopped motors 3-4 (`docs/kakute-h7.md` "ESCs"). In v1.18 both timers have capture DMA on the H7 (`DMAMAP_DMA12_TIM2CHx/TIM3CHx`), so all 4 Bluejay 0.21.0 ESCs can report eRPM. That enables the **ESC-RPM dynamic notch** (`IMU_GYRO_DNF_EN` bit 0) instead of / next to the FFT notch, ESC temperature/voltage via EDT, and a future RPM-based motor-failure fast path for the 3-motor detector. |
| Parameter storage fixes: DynamicSparseLayer data races (`02ecfd477`, `1c3295965`), recursive param mutex init, float default compare (`da315b781`), blank-storage self-init after ArduPilot -> PX4 (#27623), param sector compacted at boot instead of at the disarm save (#28093), flashfs buffer widened (#28622) | Candidate root causes of the **board/arch defaults dropping after the first disarm** (`SENS_IMU_MODE` 0 -> 1, `SYS_HAS_MAG`, `CBRK_BUZZER`; journal 2026-12_kakute-h7-px4 "2026-12-03 night" and "2026-12-04"), and of the ~1 s flash stall at the disarm-edge save that reset DShot ESCs on an H743. Not proven to fix our case: keep the SD `config.txt` pin until a v1.18 boot+disarm+reboot shows `SENS_IMU_MODE 1` without it. |
| EKF2 output-predictor attitude correction kept in earth frame (#29062) | Upstream fix for the same "fast yaw spin inverts the attitude correction" problem our 3-motor patch fixed in `output_predictor.cpp`. The port **drops our version and uses upstream's.** |
| Terrain-following position setpoint fix (#26975, plus `f2a3766f6d`, `101afb951d`) | Same bug as our `FlightTaskManualAltitudeSmoothVel` change (smoothing overwrote the `MPC_ALT_MODE 1` ground lock). The port **uses upstream's fix**; we keep only our trajectory-constraint reordering and the `GF_MAX_VER_DIST` 1.50 / 1.75 m ceiling. |
| IMU coning correction removes 83 % instead of 21 % of coning drift (#29215); latitude-dependent gravity (#27602) | Small EKF accuracy gains, no params. |
| PWM pins driven low from reset (#28746) | A floating unassigned pad can no longer pick up a neighbouring DShot signal. |
| `MPC_Z_ERR_MAX` (1.0 m), optional attitude feed-forward `MC_REF_FF` (default 0 = legacy) | Tuning options for later; defaults change nothing. |

What it does **not** fix: the STM32H7 arch default `SENS_IMU_MODE 0` / `EKF2_MULTI_IMU 3`
(`platforms/nuttx/init/stm32h7/rc.board_arch_defaults` is unchanged), and CollisionPrevention still
switches Position -> Hold after 5 s without obstacle data.

## 2. Our patches against v1.18.0

Scratch clone: v1.17.0 + each patch as its own commit (reproduces `kakuteh7_v1.17.0_full_3motor_20261207.patch`
byte for byte, plus the untracked `src/drivers/optical_flow/pb04/` and `ThreeMotorCutTest.cpp`, which the
full patch does not contain), then `git cherry-pick` onto `v1.18.0`.

| Patch | Onto v1.18.0 | What the port changed |
|---|---|---|
| `kakuteh7_v1.17.0_d6f12ad` (board trim, BMI088 I2C, ceiling, SmoothVel, DDS filtered IMU) | 4 files conflicted, resolved | Board file: kept our trims on top of upstream; upstream already removed `COMMON_OPTICAL_FLOW`; kept `TEMPERATURE_COMPENSATION` (upstream removed it, we have it now); **removed `SYSTEMCMDS_BL_UPDATE`** (upstream added it; with `SYS_BL_UPDATE 1` it would overwrite the ArduPilot bootloader). SmoothVel: took upstream's terrain fix (above). DDS yaml: re-added the 2 filtered IMU topics. |
| `range_max_invalid` | clean | - |
| `usart3_tel3` | clean | - |
| `pb04_bamu_driver` | 2 files conflicted | **Device IDs moved: 0xED/0xEE are taken upstream in v1.18 -> PB04 flow `0xF3`, distance `0xF4`.** Driver ported to the new non-template `ModuleBase` (#26476: `ModuleBase::Descriptor desc`). |
| `usart1_dma` | clean | - |
| `ekf2_of_terr` | clean | - |
| `flow_fc_gyro_delay` | params file conflicted | `sensor_params_flow.c` is gone upstream (all params are `module.yaml` now): `SENS_FLOW_GDLY` moved to `sensor_params_flow.yaml`. Not needed in flight (README); kept for parity. |
| 3-motor FTC | 21 files conflicted, resolved by hand | See 2.1. |
| `mpc_xy_i_hdg` (2026-12-11, written for v1.18 directly) | new | Param in `multicopter_position_control_gain_params.yaml`; built on the `bdshotfd` tree, flashed 2026-12-12 with `MPC_XY_I_HDG 1`, flown from log142 (2026-12-12). |
| sim (`gz_bridge`, `OpticalFlowSensor`, MicoAir BMI088 1 MHz) | 3 files / 6 hunks conflict, `parameters.c` -> yaml | **Not ported.** Needed before the SITL step (4.2): ~20 `SIM_VIB_*`, `SIM_BARO_DRF_*`, `SIM_OF_*`, `SIM_GZ_FAIL_*` params to yaml; upstream moved gz baro/IMU to the `PX4Barometer/PX4Accelerometer` classes and fills `esc_status.actuator_function` and temperature. Estimate 1-2 h. |

### 2.1 3-motor FTC: what changed in the port (review these before any flight)

1. **Failure detector restructure.** v1.18 moved ESC/motor failure checks out of `FailureDetector`
   into `HealthAndArmingChecks/escCheck` (`MOTFAIL_*`, `FD_ACT_EN` now default 0), and removed
   `vehicle_status.failure_detector_status`. The port re-hosts only the **sensorless detector** in
   `FailureDetector` (new `flags.motor` bit), ORs its mask into `failure_detector_status.motor_failure_mask`
   / `fd_motor` (not into `fd_arm_escs`), and `failureDetectorCheck.cpp` now sets `fd_motor_failure` from
   `fd_motor`. Commander publishes `failure_detector_status` right before the immediate health-check
   update, otherwise the failsafe would see the fault only at the next 10 Hz check (up to 100 ms later).
   EKF2 now reads the `failure_detector_status` topic for its spin hardening.
   **Dropped:** our ESC-current and `FD_ACT_MOT_RPM` eRPM paths inside `FailureDetector` (no ESC
   telemetry today). With BDShot this becomes worth re-adding, in `escCheck`.
2. **Reduced-attitude FTC** now aligns to `_q_ref`, the setpoint after v1.18's attitude reference model
   (`MC_REF_W_N` 50 rad/s). With `MC_REF_FF 0` this is the legacy controller's setpoint, but it is a
   filtered one: check FTC tilt tracking in SITL.
3. **Control allocator:** v1.18 already sets stopped/failed motors to NaN in `handle_stopped_motors()`;
   the port keeps only our "outputs 0 while killed / lockdown / terminated" rule.
4. **Position control:** upstream removed `MPC_USE_HTE` (HTE always on); the port skips the HTE update
   while the FTC is active, as before.
5. **Output predictor:** upstream's earth-frame fix replaces ours (see 1).
6. Commander: 250 Hz loop when armed with `FT_3MOT_EN` merged with upstream's "always sleep during
   calibration"; disarm reason `auto_disarm_land` was renamed `landing`.
7. All 29 `FT_3MOT_*` params converted from `.c` to the 5 module yaml files; defaults unchanged.

## 3. Flash budget

Same compiler for every row (gcc 13.2.1, Ubuntu 24.04 `gcc-arm-none-eabi`; the laptop builds with
gcc 10-2020-q4, which made the flashed image 1,623,256 B).

| Build | `.bin` | % of 1,792 KB | Under the 1,703,936 B cap |
|---|---|---|---|
| v1.17.0 + base patches (no FTC, no sim) | 1,584,608 B | 86.35 % | 119,328 B |
| v1.17.0 + full stack (= FC today; gcc 10 gave 1,623,256 B) | 1,604,464 B | 87.44 % | 99,472 B |
| v1.18.0 + base patches | 1,620,864 B | 88.33 % | 83,072 B |
| v1.18.0 + base + FTC, `BL_UPDATE` kept | 1,639,224 B | 89.33 % | 64,712 B |
| **v1.18.0 + base + FTC, `BL_UPDATE` removed (proposed)** | **1,637,864 B** | **89.26 %** | **66,072 B** |

v1.18 costs **+34,760 B** over v1.17 with the same patches. With the laptop's gcc 10 expect about
1,623,256 + 34,760 = **~1,658,000 B (90.5 %, ~46 KB under the cap)**. Build with gcc 13.2 (the v1.18
docker `px4io/px4-dev:v1.18.0` toolchain; `apt install gcc-arm-none-eabi` on 24.04) to keep the
extra ~19 KB. If more room is needed later: `TEMPERATURE_COMPENSATION` (upstream dropped it for this
board), `ATTITUDE_ESTIMATOR_Q`, `BATT_SMBUS`, `SMART_BATTERY_BATMON`, `ESC_BATTERY`.

## 4. Parameters

From the 2026-12-07 20:46 FC backup (`fc_backup/kakuteh7_px4_1170_20261207_2046_prefltmode.params`,
956 params) against the v1.18 port's `parameters.json` (1,573 params, 80 new).

### 4.1 Params on the FC that v1.18 no longer has

| Param (FC value) | In v1.18 | Action |
|---|---|---|
| `LNDMC_TRIG_TIME` (**0.75 s**, confirmed by log95) | **Removed** (#25251): fixed 1.0 s | Touchdown -> disarm gets ~0.25 s longer (log95: auto-disarm 3.3 s after contact). Accept, or carry a 1-line patch that keeps the param. Remove it from `kakuteh7_px4_land_opt.params`. |
| `MPC_USE_HTE` (1) | Removed, HTE always on | none (was 1) |
| `MOT_POLE_COUNT` (14) | Migrated to `DSHOT_MOT_POL1..12` (14) | check `DSHOT_MOT_POL1..4 = 14` after the flash |
| `DSHOT_BIDIR_EN` (0) | Removed: per timer via `PWM_MAIN_TIMx` -7 | see 4.3 |
| `COM_RC_OVERRIDE` (1), `COM_RC_STICK_OV` (30 %) | Replaced by `MAN_OVERRIDE_SPD` (default 1 stick-travel/s); only `0` is migrated | Override is now by stick speed and also applies in offboard. Keep 1, test a stick flick in Land. |
| `MPC_LAND_RC_HELP` (0) | -> `MPC_AUTO_NUDGING` bit 1 (migrated) | remove from `kakuteh7_px4_soft_land.params` |
| `EKF2_GPS_DELAY` (110 ms), `EKF2_GPS_POS_X/Y/Z` (0) | -> `SENS_GPS0_DELAY/OFFX..` (migrated) | none |
| `FD_ESCS_EN`, `FD_ACT_MOT_THR/C2T/TOUT`, `FD_ACT_MOT_RPM` | ESC checks moved to `escCheck` (`MOTFAIL_*`); `FD_ACT_EN` default now **0** | keep `FD_ACT_EN 0` and `COM_ARM_CHK_ESCS 0` at first (Bluejay on J-H-30 has no current sensing; at 1, an ESC dropping eRPM counts as a motor failure -> `COM_ACT_FAIL_ACT`) |
| `COM_FLTT_LOW_ACT`, `COM_IMB_PROP_ACT`, `COM_TAKEOFF_ACT`, `COM_KILL_DISARM`, `COM_LKDOWN_TKO`, `COM_FLT_PROFILE`, `COM_MOT_TEST_EN`, `COM_ARM_SDCARD`, `COM_OBC_LOSS_T`, `COM_HLDL_REG_T`, `COM_DISARM_MAN`, `COM_RC_ARM_HYST`, `GF_PREDICT`, `MC_AT_START`, `SYS_FAILURE_EN`, `BAT1_I_CHANNEL` | removed, all at their v1.17 defaults on our FC | none. `SYS_FAILURE_EN` is gone because failure injection moved to a manager module (#27572): re-check how `ThreeMotorCutTest` / SITL inject the motor fault. |
| `SENS_EN_PAA3905/PAW3902/PMW3901/PX4FLOW`, `SENS_TFLOW_CFG` | drivers not built (no `COMMON_OPTICAL_FLOW`) | none, PB04 has its own driver |

Every other line in `real/params/kakuteh7_px4_*.params` exists in v1.18. **Do not load a
v1.17 QGC param file onto v1.18** (release note item 13: renamed params are migrated only from the FC's
stored params; `RC*_REV` became int32). Use `px4_params.py apply` with our small `.params` files.

### 4.2 Defaults that changed and things to set

- `FD_ACT_EN` 1 -> 0, `SENS_MAG_AUTOCAL` 1 -> 0, `MPC_LAND_RADIUS` 1000 -> -1, `RCx_REV` float -> int.
- `COM_FLTMODE_BOOT` (new, default 4 = Hold): the FC boots in Hold until the RC mode switch moves; same
  "flick the switch" routine as today.
- **Logging:** `logger_topics.txt` is now **added to** the `SDLOG_PROFILE` set instead of replacing it
  (#27462). We have `SDLOG_PROFILE 1` and a topic list sized for the ~101 KB/s SPI1 SD card, so set
  **`SDLOG_PROFILE 0`** (file topics only) or the card will drop data. Log rotation is now on by default
  (`SDLOG_ROTATE 90 %`, `SDLOG_MAX_SIZE 1024 MB`).
- `FD_ALT_LOSS` (new) stays **0**: a 3-motor spin descent would trip it and terminate.
- `SYS_BL_UPDATE` must stay 0 (the command is not in our build anyway).
- `UXRCE_DDS_FLCTRL` (new, 0): leave 0, the TEL1 USB-TTL has no RTS/CTS wired.
- SD card: keep `/fs/microsd/etc/config.txt` (`param set-default SENS_IMU_MODE 1`) and
  `logger_topics.txt` as they are.

### 4.3 RPM notch with bidirectional DShot (step 5.4, after the stock-equivalent flights)

`PWM_MAIN_TIM0 -7`, `PWM_MAIN_TIM1 -7` (BDShot300 on TIM3/TIM2; today `-4` DShot300), leave
`PWM_MAIN_TIM2` (TIM5, outputs 5-6, unused) at `-4`, `DSHOT_MOT_POL1..4 14`, `DSHOT_BIDIR_EDT 1`
(temperature, voltage), then `IMU_GYRO_DNF_EN 3` (ESC RPM + FFT) for one flight to compare, then `1`
(RPM only; frees the `gyro_fft` CPU). `IMU_GYRO_DNF_HMC 3`, `IMU_GYRO_DNF_BW 15 Hz` and `DNF_MIN 25 Hz` stay.
Capture rotates through the 2 channels of each timer, so each motor's eRPM updates at about half the
800 Hz output rate (~400 Hz).

### 4.4 Jetson / ROS 2 side (uXRCE-DDS)

- Messages the VIO / obstacle path uses (`px4_cdr.py`, `px4_imu_to_ros.cpp`: `VehicleAngularVelocity`,
  `VehicleAcceleration`, `SensorCombined`, `VehicleAttitude`, `VehicleOdometry` (v1),
  `VehicleLocalPosition` (v1), `ManualControlSetpoint`, `ObstacleDistance`): **same fields and versions in
  v1.18**, so `vehicle_visual_odometry`, `obstacle_distance` and the filtered IMU keep working with the
  Jetson's px4_msgs `release/1.17`.
- **Telemetry in `pos_supervisor.py` and `vio_px4.py` breaks:** `VehicleStatus` goes from v1 to **v4**
  (topic `/fmu/out/vehicle_status_v4`; `failure_detector_status` removed, `nav_state_display` added), and
  `FailsafeFlags` and `EstimatorStatusFlags` are unversioned but changed layout (fd_* fields moved,
  11 `reject_*` fields removed), so release/1.17 classes mis-decode them. `bench_ctl.py` FLIGHT_TOPICS also
  records `/fmu/out/vehicle_status_v1`.
  Fix before the first v1.18 flight with the Jetson: px4_msgs `release/1.18` in `real/jetson/Dockerfile`
  (`sync.sh --build`, up to 1 h on the Nano), add `vehicle_status_v4` to the topic-name tuples in
  `pos_supervisor.py` (~line 2226), `vio_px4.py` (~line 433) and `bench_ctl.py` (line 138), then check the
  `fcs` status / failsafe / ekf fields read sane values on the bench.
  **Done instead (2026-12-08):** `real/jetson/px4_msgs_update.sh` builds the flashed tree's own messages into
  `drone-ros:vio` (docs/jetson.md). `pos_supervisor.py` and `vio_px4.py` add the `_v<MESSAGE_VERSION>` suffix from
  those messages (`vehicle_status_v4` on v1.18), and `bench_ctl.py` FLIGHT_TOPICS records `vehicle_status_v4`.
- Laptop: `scripts/offboard_*_test.py` and the sim use `vehicle_status_v1` / `vehicle_local_position_v1`
  with v1.17 SITL; they only need changes when the sim moves to v1.18.

## 5. Test sequence and rollback

Every step has the same rollback: flash the 2026-12-07 image (Verify 100 %, 25.8 s), apply
`fc_backup/kakuteh7_px4_1170_20261207_2046_prefltmode.params` + the files applied since
(`kakuteh7_px4_fltmode_alt_land_pos.params`) with `px4_params.py apply --force`, `param save`, reboot,
check `SENS_IMU_MODE 1`, accel 6953225 / gyro 2490402, `FT_3MOT_EN 1`. v1.17 ignores the new
`DSHOT_MOT_POLx` / `MAN_OVERRIDE_SPD` entries; params whose type changed (`RC*_REV`) are why the
`--force` re-apply is part of the rollback. The ArduPilot bootloader is never touched.

### 5.1 Laptop (no hardware)
1. Apply `real/firmware/px4_kakuteh7/v1.18.0_port/*.patch` (`git am`) on `v1.18.0`, build with gcc 13.2,
   confirm `.bin` ~1,637,864 B.
2. `make tests TESTFILTER=ThreeMotorCut` and the same for `AttitudeControl`,
   `ControlAllocationSequentialDesaturation`, `EKF_imuSampling`, `FailureDetector` (could not run here:
   the sandbox cannot download antlr4 for `px4_sitl_test`).
3. Port the sim patch (2, last row), then rerun the FTC SITL suite (`m5_tier4_final`, 39 cases) and the
   normal-flight sims on v1.18. Pass = same 39/39 and 0 false detections on the 7 real logs.
4. Replay log94/log95 through the v1.18 detector offline (`check_3mot_ground.py`): 0 detections.

### 5.2 Bench, props off, USB + battery
1. Backup params (`px4_params.py dump`), flash through the laptop or the Jetson (README commands).
2. Boot checks: `ver all` shows v1.18.0; `param show` for every pin in `kakuteh7_px4_airframe_pin.params`;
   `sensors status`: accel 6953225 (BMI088) + gyro 2490402 (ICM-42688P), `ekf2 status` 1 instance;
   `pb04 status` ~50 Hz frames, 0 bad, new device ids `0xF3` / `0xF4`; GPS on TEL3; uXRCE-DDS on TEL1 at
   921600 with the Jetson (`vehicle_angular_velocity` ~80 Hz, `vehicle_local_position_v1` ~17 Hz,
   `vehicle_status_v4` present, `failsafe_flags` decodes; see 4.4).
3. Apply 4.1/4.2 changes (`SDLOG_PROFILE 0`, remove the two dead lines from our param files).
4. Disarm/arm cycle, then reboot: `SENS_IMU_MODE` still 1? Repeat with the SD `config.txt` renamed;
   if it holds, the v1.18 param fixes solved it (journal it).
5. `top`: CPU disarmed and armed while logging (today 65.9 % armed + logging). Abort > 80 %.
6. `preflight.py motortest` (outstanding from the v1.17 FTC work anyway): order and direction of all 4.

### 5.3 Flights on v1.18, `FT_3MOT_EN 0`, DShot300 as today
1. 2 min hover in Altitude at ~1 m, then Position. Compare with log95: hover thrust 0.445,
   vz error, flow fused share, CPU, logging drops 0, touchdown 0.30-0.37 m/s, disarm time (+0.25 s).
2. Rollback trigger: any oscillation, EKF reset storm, or a log with dropped messages.

### 5.4 Bidirectional DShot + RPM notch (4.3)
1. Props off: `dshot status` shows eRPM on all 4 motors at idle, 0 errors growing; `esc_status` rpm
   sane (14 poles); CPU delta.
2. Hover with `IMU_GYRO_DNF_EN 3`, then `1`: compare gyro PSD at 94/171 Hz (log95 FFT peaks) and rate
   controller noise. Keep whichever is better.

### 5.5 3-motor FTC back on
1. Ground: `FT_3MOT_EN 1`, the `check_3mot_ground.py` props-off test, failsafe path with an injected
   fault in SITL first (failure injection API changed, 2.1).
2. Normal flights with `FT_3MOT_EN 1`: 0 false detections over >= 10 min airborne (log94/95 gave 13.8 min).

## 6. Open items

- Sim patch port (section 2, last row) blocks SITL validation of the FTC port.
- Unit tests not run (5.1 step 2).
- eRPM motor-failure fast path: written as `v1.18.0_port/0015` (in `FailureDetector`, not `escCheck`) and in the
  flashed image, but it runs only with BDShot and `FT_3MOT_EN 1`, so it has not run in flight.
- `LNDMC_TRIG_TIME`: decide accept 1.0 s or patch.
