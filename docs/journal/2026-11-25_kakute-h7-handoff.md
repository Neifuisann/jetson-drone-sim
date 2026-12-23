# Kakute H7 v1.5 — PX4 Flight Log & Session Handoff (2026-11-26)

Handoff summary of the 2026-11-25 Kakute H7 working session (ArduPilot -> PX4 v1.17.0 migration, external BMI088 bring-up, 5 test flights, and firmware/param fixes) so work can continue cleanly in Claude Code.
Full board history is in [kakute-h7.md](../kakute-h7.md).

---

## 1. Current State on the Board (as of 2026-11-26)

| Item | Current state |
|---|---|
| Board & USB | Holybro Kakute H7 v1.5, USB `/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00` |
| Bootloader | ArduPilot bootloader (`usb-ArduPilot_KakuteH7-BL_3A001D00025133338333038-if00`, board ID `1048`, **1,703,936 B** app cap) |
| Firmware | Custom PX4 `v1.17.0` (`d6f12ad` in `PX4-Autopilot/`), target `holybro_kakuteh7_default`, **1,597,020 B** (`87.03%` flash) |
| Primary IMU (`imu[0]`) | Onboard ICM42688P (SPI4, `7916 Hz` FIFO, `585 Hz` HW AAF), `CAL_ACC0/GYRO0_PRIO = 75` |
| Backup IMU (`imu[1]`) | External BMI088 (I2C1 `0x19`/`0x69`, `-R 6` YAW_270, patched `400 Hz` ODR / `47 Hz` gyro LPF / `100 Hz` poll), `CAL_ACC1/GYRO1_PRIO = 50` |
| Flow + Rangefinder | MTF-01P in `PX4 MAV` mode on USART6 (`MAV_1_CONFIG = 300`, `SER_RC_BAUD = 115200`, `MAV_1_MODE = 1` RX-only) |
| Compass & Baro | QMC5883P (`0x2c`, **disabled indoors** via `EKF2_MAG_TYPE = 5`); onboard baro (`0x76`, `EKF2_BARO_NOISE = 10.0 m`) |
| RC & Switches | ELRS CRSF on UART4 (`RC_PORT_CONFIG = 201`), RadioMaster Pocket: `SB` (ch6) = **Position / Altitude / Auto Soft Land** (`COM_FLTMODE1-6 = 2,2,1,1,11,11`); `SD` (ch8) = **Kill switch** |
| ESCs | BLHeli_S DShot300 (`PWM_MAIN_FUNC1-4 = 102, 104, 101, 103`) |
| SD Logging | Non-DMA SPI1 card (`101.2 KB/s` avg). Custom 56-topic `real/params/kakuteh7_logger_topics.txt` installed at `/fs/microsd/etc/logging/logger_topics.txt`: **69.3 KiB/s**, **0 armed dropouts**, **~60% med CPU** |
| Last backup | `real/params/fc_backup/kakuteh7_px4_1170_20261125_2025.params` (taken right before Flight 5 firmware + param updates) |
| Flight status | Flight 5 fixes flown 2026-11-25 as sess113 + sess114 (found 2026-11-26); results in [kakute-h7-improvements.md](../kakute-h7-improvements.md) |

---

## 2. Local PX4 Firmware Patches (`PX4-Autopilot/`, uncommitted on `v1.17.0` `d6f12ad`)

Build & flash:
```bash
make -C PX4-Autopilot holybro_kakuteh7_default
python3 PX4-Autopilot/Tools/px_uploader.py --port /dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00 \
  PX4-Autopilot/build/holybro_kakuteh7_default/holybro_kakuteh7_default.px4
```

Modified files (12 Kakute-related files):
1. `boards/holybro/kakuteh7/default.px4board` — disabled fixed-wing/VTOL/gimbal/camera-trigger/SIH so binary fits the `1,703,936 B` AP bootloader cap (`1,785,780 B` -> `1,590–1,597 KB`); enabled `CONFIG_DRIVERS_IMU_BOSCH_BMI088_I2C=y`.
2. `boards/holybro/kakuteh7/init/rc.board_sensors` — starts external BMI088 accel (`0x19`) & gyro (`0x69`) on I2C1 with `-R 6` (YAW_270).
3. `src/drivers/imu/bosch/bmi088_i2c/*` (6 files) — fixed stock driver that left gyro at `2000 Hz` ODR on a `~110 Hz` I2C1 bus (caused FIFO overruns and `-2917 mrad/s` bursts). Patched to `400 Hz` ODR (`47 Hz` gyro filter `0x03`, accel `0xAA`), `10 ms` poll, full FIFO drain (up to 32 frames), overrun reset + perf counters. Result at rest: `0` overflows, gyro std `1.4/1.0/5.5 mrad/s` (matches ICM42688P `1.1/1.2/5.8 mrad/s`).
4. `src/modules/flight_mode_manager/tasks/ManualAltitude/FlightTaskManualAltitude.{hpp,cpp}` — enforces `GF_MAX_VER_DIST` (`1.50 m`) directly on rangefinder `dist_bottom` in both `ALTCTL` and `POSCTL` without GPS, using a 2-stage ceiling:
   - **Soft ceiling (`1.50 m`):** tapers climb to `0`, blocks further climb, no downward punch.
   - **Hard ceiling (`1.75 m` = `+0.25 m` buffer):** active `2.0 * overshoot` downward push + setpoint/terrain-lock clamp.
5. `src/modules/flight_mode_manager/tasks/ManualAltitudeSmoothVel/FlightTaskManualAltitudeSmoothVel.cpp` — reordered `_updateTrajConstraints()` after `FlightTaskManualAltitude::_updateSetpoints()` (zero-tick ceiling lag) and fixed `_setOutputState()` to preserve `MPC_ALT_MODE = 1`'s `_dist_to_ground_lock` instead of overwriting it with drifting baro `z` every tick.
6. `src/modules/uxrce_dds_client/dds_topics.yaml` — adds filtered IMU topics (`vehicle_angular_velocity`, `vehicle_acceleration`) for Jetson OpenVINS VIO.

---

## 3. 2026-11-25 Working Session Log (Bench + Flights 1–5)

### Pre-flight setup (2026-11-25 13:18–18:00)
- Backed up ArduCopter 4.7.3 (`real/params/fc_backup/kakuteh7_ap473_20261125_1318.param`, 1231 params).
- Flashed PX4 v1.17.0, applied `SYS_AUTOSTART 4001` + `real/params/kakuteh7_px4_from_ap.params` (86 params), switched MTF-01P to `PX4 MAV`.
- Brought up external BMI088 on I2C1, verified axis signs (`-R 6`, gyro corr `+0.97/+0.97/+0.99`), patched `bmi088_i2c` driver.
- Applied `real/params/kakuteh7_px4_optimize.params` + `kakuteh7_logger_topics.txt`: `IMU_GYRO_RATEMAX 1000 Hz`, FFT dynamic notch on (`IMU_GYRO_DNF_EN 2`, `30–250 Hz`, `gyro_fft` gaps `16 -> 0`), `MAV_1_MODE 1` (cut `mavlink_if` CPU `3.25% -> 0.59%`), `MC_BAT_SCALE_EN 1`, IMU priority fixed (`75 > 50`).
- Confirmed `SENS_FLOW_ROT = 0` by props-off tilt test (`1207/1207` valid, roll corr `+0.893`, pitch corr `+0.874`).
- Applied indoor safety limits (`real/params/kakuteh7_px4_safety_indoor.params`: `1.0 m/s`, `15 deg` max tilt, `MPC_ALT_MODE 1`).

### Flight-by-flight results & fixes (2026-11-25 18:00–20:27)

Logs are stored off-repo (SD card / `~/Documents/log_bay/`). Reference ArduPilot baseline from 2026-11-23 (`~/Documents/log_bay/kakute_20261123_eve/00000003.BIN`): `ThO std 0.004`, `roll lag 0–20 ms`, `VIBE 4.8/8.5/2.2 m/s²`.

| Flight | Log(s) | Key measurements | Problems found | Fixes applied |
|---|---|---|---|---|
| **F1** | `sess102/log100.ulg` (`104.2 s` armed, `96.2 s` air, `6` drops = `0.65%`, CPU `60.9%` med) | Hover thrust `0.339` (`0.334–0.343`); FFT peaks `94.5 / 93.5 / 171.2 Hz`; flow vs accel corr `0.992` (`+140 ms` lag, `1.12x` scale); baro drifted `-0.91 m`; motors `[0.328, 0.359, 0.267, 0.277]` (tail-heavy) | (1) `SENS_FLOW_MAXHGT = 1.67 m` soft ceiling crept to `1.67 m`, cut off optical flow and cleared `hagl_max_xy -> inf`, climbing to `2.59 m` (`POSCTL -> ALTCTL`). (2) Aggressive stock XY braking + `200 ms` roll lag caused `0.7 Hz` `+-13.5 deg` pull-back wobble. (3) QGC accel cal reset `CAL_ACC0/1_PRIO`. | **FW:** patched `FlightTaskManualAltitude` for hard `1.50 m` rangefinder ceiling (`GF_MAX_VER_DIST`). **Params (`kakuteh7_px4_flight1_fix.params`):** `SENS_FLOW_MAXHGT 8.0`, softer XY (`MPC_XY_P 0.55`, `VEL_P 1.2`, `VEL_D 0.12`, `ACC_HOR 1.5`, `JERK 4.0`), `MC_ROLL/PITCH_P 5.5`, `MPC_THR_HOVER 0.34`, `EKF2_OF_DELAY 100 ms`, `SENS_FLOW_SCALE 0.90`, restored IMU prio `75/50`. |
| **F2** | `sess105/log100.ulg` (`154 s`) & `log101.ulg` (`103 s`, **0 drops**, CPU `60.3%` med) | `1.50 m` ceiling held (`p95 1.57 / 1.49 m`); flow fused `99.4% / 97.1%`; roll wobble halved (`std 2.5 -> 1.1–1.5 deg`, lag `200 -> 160 ms`); ICM42688P vib `12.79 m/s²` (`az` shift `+0.172 m/s²`) vs BMI088 `1.10 m/s²` (`az -9.811`) | (1) Indoor magnetic distortion (`0.44–0.91 G`, `23–27%` rejected) pulled yaw `+49 deg` in F2a and caused 3 `31–45 deg` heading resets in F2b (pure ICM42688P gyro drifted `< 1.2 deg / 26 s`). (2) ICM42688P `az` vib shift + `-1.16 m` baro drift caused `+0.121 m/s` fake downward `vz` bias. (3) Brief `0.1 s` kill-switch blip at `261.0 s` in F2b. | **Params (`kakuteh7_px4_flight2_fix.params`):** `EKF2_MAG_TYPE 5` (None indoors), `EKF2_BARO_NOISE 10.0`, `EKF2_RNG_NOISE 0.05`, `EKF2_ACC_B_NOISE 0.01`, `MPC_THR_HOVER 0.35`. |
| **F3** | `sess107/log100.ulg` (`101.6 s` armed, `94.1 s` air, **0 drops**, CPU `59.9%` med) | Yaw clean (`-0.2 -> +2.4 deg`, `0` resets); `0` IMU switches; flow fused `99.8%`; stationary hover glass-smooth (`dist_bottom pp 0.02 m`, roll/pitch `0.5 / 0.3 deg`); inner rate lag `50 ms`, outer angle lag `140 ms` | Riding throttle (`+0.29`) on the `1.50 m` ceiling + `14` brief `10–30 ms` ToF glint spikes (`1.66–1.80 m`) fed through tight `EKF2_RNG_NOISE 0.05` & `MPC_Z_VEL_P_ACC 4.0` -> `0.79 Hz` vertical bounce (`thr_z 0.331–0.383`). | **FW:** 2-stage ceiling (`1.50 m` soft / `1.75 m` hard). **Params (`kakuteh7_px4_flight3_fix.params`):** `EKF2_RNG_NOISE 0.15`, `MPC_Z_VEL_P_ACC 2.5`, `MPC_Z_VEL_I_ACC 1.0`, `MC_ROLL/PITCH_P 7.0`. **Also added Auto Soft Land (`kakuteh7_px4_soft_land.params`):** `SB` high = Land (`11`), `MPC_LAND_ALT3 2.0 m`, `MPC_LAND_CRWL 0.28 m/s`, `LNDMC_Z_VEL_MAX 0.20 m/s`, `COM_DISARM_LAND 0.5 s`. |
| **F4** | `sess108/log100.ulg` (`75.9 s`) & `log101.ulg` (`102.3 s`, **0 drops**) | Smooth moving flight (`roll/pitch p95 1.79 / 0.74 deg`); 2-stage ceiling held (`max 1.540 / 1.684 m`); **both Auto Soft Landings clean** (`6.43 / 7.04 s`, XY drift `0.13–0.15 m`, tilt `<= 2.1 deg`, `0` bounce, auto-disarm `0.51 s`) | Hard to hold altitude with non-centering friction stick: (1) `MAN_DEADZONE 0.10` (`45–55%`) kept pilot inside lock band only `3.1% / 6.4%` of flight. (2) Onboard ICM42688P vib (`11.7 m/s²`, `+0.115 m/s²` `az` shift) still creates `+0.085–0.129 m/s` fake `EKF_vz` bias (vs `+0.004 m/s` on BMI088 in `sess105/log101`), shifting open-loop zero-climb to `~1385 us` (`-0.23`). | **Params (`kakuteh7_px4_flight4_fix.params`):** kept `EKF2_HGT_REF 0` (tested `2`, reverted — see gotchas), `MAN_DEADZONE 0.18` (`41–59%`), `MPC_Z_VEL_MAX_UP 0.7`, `MPC_Z_VEL_MAX_DN 0.6`. |
| **F5** | `sess111/log100.ulg` (`104.0 s`) & `log101.ulg` (`45.9 s`, **0 drops**) | Hover/liftoff thrust `0.355–0.365` at `15.8 V` | (1) `FlightTaskManualAltitudeSmoothVel::_setOutputState()` ignored `MPC_ALT_MODE = 1` (`_dist_to_ground_lock`) and overwrote it with drifting baro `z` every tick (`dist_bottom` drifted `+0.28 m` in `log100`, `-0.50 m` in `log101`). (2) Takeoff took `7.0 s` (`2.5 s` at `100%` stick) because `MPC_TKO_RAMP_T 3.0 s` + `MPC_Z_VEL_I_ACC 1.0` + `MAX_UP 0.7` + `DEADZONE 0.18` starved thrust buildup (`+0.028/s`). | **FW:** patched `SmoothVel::_setOutputState()` to preserve `_dist_to_ground_lock`. **Params (`kakuteh7_px4_flight5_fix.params`):** `MPC_TKO_RAMP_T 1.0 s`, `MPC_Z_VEL_MAX_UP 1.0`, `MPC_Z_VEL_I_ACC 1.5`, `MPC_THR_HOVER 0.365`, `MAN_DEADZONE 0.14` (`43–57%`). **Not flown yet.** |

---

## 4. PX4 Filter Flow & Critical Gotchas (Do Not Re-Hit)

### Filter architecture summary
- **Rate controller gyro (`VehicleAngularVelocity`):** runs at raw `7916 Hz` FIFO -> FFT dynamic notch (`IMU_GYRO_DNF_EN = 2`, `30–250 Hz`, 3 peaks/axis) -> static notches (off) -> `40 Hz` 2nd-order LPF -> publishes `vehicle_angular_velocity.xyz` at `990 Hz`. D-term differentiates that filtered buffer -> `20 Hz` 1st-order LPF (`IMU_DGYRO_CUTOFF`).
- **Filtered accel (`VehicleAcceleration`):** `30 Hz` 2nd-order LPF (`IMU_ACCEL_CUTOFF`) -> `vehicle_acceleration` (`200 Hz`, used by land detector & DDS VIO, **not EKF2**).
- **EKF2 IMU (`VehicleIMU`):** **NO software notch and NO software LPF** — integrates raw `sensor_gyro` + `sensor_accel` over `5 ms` (`IMU_INTEG_RATE = 200 Hz`) straight into EKF2. That is why the rate loop is clean while ICM42688P frame vibration (`11.7–12.8 m/s²`) still biases EKF2 `vz` (`+0.085–0.129 m/s`).
- **Optical flow (`VehicleOpticalFlow` -> `Ekf::controlOpticalFlowFusion`):** accumulates up to `SENS_FLOW_RATE = 70 Hz`, scales `0.90`, rotates `0` -> delayed by `EKF2_OF_DELAY = 100 ms` -> quality `>= 15`, height `[0.08, 8.0] m`, gyro-rate compensated, `3.0`-sigma gate -> fuses `vx, vy` using `dist_bottom`.

### Hard-won PX4 v1.17 traps
1. **Never set `EKF2_HGT_REF = 2` (Range):** PX4 v1.17 calls `stopRngTerrFusion()` when `HGT_REF == RANGE` (`range_height_control.cpp:179`), forcing `dist_bottom_valid = False` permanently — which disables both the `1.50/1.75 m` ceiling and `MPC_LAND_CRWL`. Keep `EKF2_HGT_REF = 0`, `EKF2_RNG_CTRL = 2`. `EKF2_BARO_CTRL = 1`, `EKF2_BARO_NOISE = 10.0`. If the baro misreads (2026-11-28: a sealed/blocked baro read board temperature), `EKF2_BARO_CTRL = 0` is safe: PX4 falls back to the rangefinder as reference and `dist_bottom` stays valid (`real/params/kakuteh7_px4_baro_off.params`).
2. **Never use `SENS_FLOW_MAXHGT` as a ceiling:** touching it cuts off optical flow and clears `hagl_max_xy -> inf`. Keep `SENS_FLOW_MAXHGT = 8.0 m` and use our patched `GF_MAX_VER_DIST = 1.5 m`.
3. **QGC IMU calibration resets priorities:** external BMI088 (`-X`) gets `75` and internal ICM42688P gets `50`. Always verify `CAL_ACC0/GYRO0_PRIO = 75` and `CAL_ACC1/GYRO1_PRIO = 50` after any calibration.
4. **Custom logger line length:** every line in `/fs/microsd/etc/logging/logger_topics.txt` must be `< 75` chars (PX4 `fgets` buffer is `80 B`).
5. **USB arming breaker:** `CBRK_USB_CHK = 197848` is currently set — **keep props off whenever USB is plugged in**.

---

## 5. Active Parameter & Backup Files

All in `real/params/`:
- Base migration: `kakuteh7_px4_from_ap.params`
- Optimization & logging: `kakuteh7_px4_optimize.params`, `kakuteh7_logger_topics.txt`
- Safety & soft landing: `kakuteh7_px4_safety_indoor.params`, `kakuteh7_px4_soft_land.params`
- Per-flight fixes (applied in order): `kakuteh7_px4_flight1_fix.params` .. `kakuteh7_px4_flight5_fix.params`
- Upload helper: `real/params/px4_set_params.py`
- Backups (`real/params/fc_backup/`):
  - `kakuteh7_ap473_20261125_1318.param` (last ArduCopter 4.7.3 state)
  - `kakuteh7_px4_1170_20261125_1506.params`, `_1756.params`, `_1833.params`, `_2025.params`

---

## 6. Recommended Next Steps (Not Done Yet)

1. **Test Flight 6 (verify Flight 5 fixes):** short indoor Position-mode flight + Auto Soft Land. Check the new `.ulg` for:
   - Prompt liftoff (`< 2 s` instead of `7.0 s`).
   - Flat `dist_bottom` while throttle sits inside the `43–57%` (`MAN_DEADZONE = 0.14`) lock band (confirming the `SmoothVel` patch stopped the `+0.28 / -0.50 m` baro drift).
   - Smooth `1.50 / 1.75 m` 2-stage ceiling and clean Auto Soft Land.
2. **Fix hardware vibration (root cause):** onboard ICM42688P hover vibration is `11.7–12.8 m/s²` (causing `+0.085–0.129 m/s` fake EKF `vz` bias; BMI088 reads `1.0–1.1 m/s²`). Check/balance props, check tail-heavy CG (`[0.328, 0.359, 0.267, 0.277]`) and motor alignment, soft-mount the FC, and put open-cell foam over the baro.
3. **BEC load check + tuning + Jetson VIO:**
   - Measure `5 V` and `9 V` pads on battery (props off, peripherals on, motors spun up) — Kakute H7 has no 5 V sense pin.
   - Once vibration is `< 5–8 m/s²`, run PX4 autotune (`MC_AT_EN`) and check `SENS_FLOW_SCALE`.
   - Next major milestone: connect Jetson OpenVINS VIO + depth to Kakute H7 PX4 (`docs/vio-flow-fusion.md`, `real/firmware/README.md`).
