# Kakute H7 v1.5 FC

Holybro Kakute H7 v1.5, bought second-hand. The seller reported "instability under load". Since
2026-11-23 it is the FC in use. **Switched to PX4 v1.17.0 on 2026-11-25, to PX4 v1.18.0 on 2026-12-08** (USB
`/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00`; bootloader remains ArduPilot's
`usb-ArduPilot_KakuteH7-BL_3A001D000251333338333038-if00`, board ID 1048, 1,703,936 B app cap).
The image on the FC now and what it contains: [../real/firmware/px4_kakuteh7/README.md](../real/firmware/px4_kakuteh7/README.md);
the move to v1.18 and its param changes: [px4-v1.18-migration.md](px4-v1.18-migration.md). The v1.17.0 section below is the
bring-up of 2026-11-25.

## PX4 v1.17.0 (on the board since 2026-11-25)

- **Backup before switch**: `real/params/fc_backup/kakuteh7_ap473_20261125_1318.param` (1231/1231
  ArduCopter 4.7.3 params).
- **Build**: `PX4-Autopilot` (`v1.17.0` `d6f12ad` + filtered IMU uXRCE-DDS topics), target
  `holybro_kakuteh7_default` with fixed-wing/VTOL/gimbal/camera-trigger/SIH disabled in
  `PX4-Autopilot/boards/holybro/kakuteh7/default.px4board` so it fits the ArduPilot bootloader's
  1,703,936 B cap (stock was 1,785,780 B; trimmed is **1,590,188 B**, 86.66% of 1792 KB). Flashed
  with `PX4-Autopilot/Tools/px_uploader.py`, verify 100%, 23.7 s.
- **Parameters**: applied `SYS_AUTOSTART 4001` + `SYS_AUTOCONFIG 1` + reboot, then uploaded all
  86 params from `real/params/kakuteh7_px4_from_ap.params` via `real/params/px4_set_params.py`
  and verified 86/86 persisted after reboot. Fixes made to the param file before upload:
  `SER_GPS1_BAUD` -> `SER_RC_BAUD 115200` (port 300 = RC / USART6 for MTF-01P),
  removed obsolete `COM_POS_FS_ACT` -> `COM_POS_LOW_ACT 0`, updated `MPC_THR_HOVER` 0.19 -> 0.20.
- **Bench check (2026-11-25, 4 s MAVLink sample, 4S battery on bench, TX off)**:
  - IMU (ICM42688P): `HIGHRES_IMU` 44 Hz (`zacc -9.807 m/s^2`, gyro 0.0002-0.002 rad/s).
  - Baro: 1005.14 hPa. External compass (QMC5883P on I2C1): detected, `0.130/-0.455/-0.572 G`
    (`mag_ratio 0.033`).
  - MTF-01P on USART6 (`MAV_1_CONFIG 300`, `SER_RC_BAUD 115200`): `DISTANCE_SENSOR` 9 Hz, 0.24 m.
    `OPTICAL_FLOW_RAD` not arriving yet (MTF-01P still in `mav-apm` mode; switch to `PX4 MAV` in
    MicoAssistant).
  - Battery: 16.70 V, 0.57 A, 99%. CPU load: 50.9% (290 msgs/s USB), 0 comm errors/drops.
- **Still needed before flight**: switch MTF-01P to `PX4 MAV`, run QGC calibrations (Accel, Gyro,
  Compass, Level, RC), verify ELRS link + SB/SD switches, props-off motor order/spin check in QGC
  Actuators tab, verify `OPTICAL_FLOW_RAD` + EKF2 fusion, and test `GF_MAX_VER_DIST 0.9 m` fence.
  Note `CBRK_USB_CHK 197848` allows arming on USB (keep props off while plugged in).

### ESCs: MicoAir 70A 4-in-1, AM32 2.22 (patched), BDShot300 + EDT (since 2026-12-15)

Replaces the J-H-30 Bluejay board (motor 2 stops, below). AT32F421 per channel, AM32 target `F4A_4IN1_F421`,
bootloader PA2. Shipped on 2.19, flashed to **2.22** (EEPROM layout 4) with https://am32.ca/configurator in Brave
through PX4's `esc_4way` passthrough on the FC USB (esc-configurator.com can't read layout 3+). Motor order and
direction were set in QGC: `PWM_MAIN_FUNC1-4 = 101/103/102/104`, ESC 3 Reversed.

On 2026-12-16, all 4 ESCs were flashed with our patched AM32 v2.22 (`real/firmware/am32_micoair70a/`, commit `fbc961d`)
which sets `NO_VOLTAGE_SENSE` / `NO_CURRENT_SENSE` and smooths the AT32F421 die temperature (fixing AM32 #376 / #479
fake `19.75-21.00 V` / `78-102 A` EDT readings and `22-33 C` jitter). Later on 2026-12-16 (backup
`real/params/fc_backup/am32_esc_settings_20261216_1712_16khz.json`), PWM was lowered from `24 kHz` to **`16 kHz` fixed**
with **`auto_advance` on** (`19.69 deg` base, `advance_level=31`), backed by the thermal ODE model
`real/laptop/esc_thermal_model.py` (`R_th = 12.10 K/W`, `C_th = 3.20 J/K`).

| AM32 setting | Value | Why |
|---|---|---|
| Motor KV / poles | `900` / `14` | default KV `2220` sets AM32's low-RPM power cap for a 2.5x faster motor: about `46 %` duty max near hover (`~5,300 rpm`, estimate) and `~78 %` at full speed on 4S |
| Timing | `19.69 deg` base (`level=31`), **auto advance on** | switched from `22.5 deg` fixed on 2026-12-16; `0` desyncs in `log25/26/27` |
| Demag compensation | `1/32 power cut` (mildest) | new in 2.22; clean on 10" props across `log13/17/19/20/25/26/27` |
| PWM | **fixed `16 kHz`**, complementary on | lowered from `24 kHz` on 2026-12-16; cut steady-state ESC rise `-5.6..-6.0 C` (`M1` peak `78-80 C` in `log26/27` vs `89-91 C` in `log17/19`) |
| Stuck rotor protection | **off** | above `~15 %` throttle, `10` missed zero crossings latch the motor off until throttle returns to zero |
| Sinusoidal startup | off | would run idle (`DSHOT_MIN 0.07`) to `15 %` open-loop, then switch modes in the air |
| Current limit | **disabled, keep it** | MicoAir 70A has no per-ESC shunt; stock 2.21+ read PA6 NTC as `~40 A` (AM32 #479) |
| Temperature limit, low-voltage cut-off | disabled / off | PX4 handles battery and warns at `ESC_TEMP_WARN_TH 90` |
| Brake on stop / zero throttle | off / default | — |

**Temperature & telemetry:** stock 2.19 read PA6 with the MCU formula (`90-176 C`, #479); stock 2.22 read the unsmoothed
AT32 die sensor (`24-60 C` jumps at rest) alongside floating-ADC EDT voltage (`17 -> 21 V`) and fake current. With
patched AM32 v2.22 (`fbc961d`), EDT reports `0.00 V`, `0.0 A`, and smooth `1-2 C` p2p die temps (`0` PX4 thermal alarms
in `log17/19/20/25/26/27`; steady-state `M1-M4` peaks `[78, 74, 64, 77] C` in `235.8 s` `log27` at `16 kHz`). Battery
voltage and current come from the FC ADC (`BAT1_SOURCE 0`).

**PX4 (applied 2026-12-15 18:19, `real/params/kakuteh7_px4_bdshot_am32.params`, backup
`fc_backup/kakuteh7_px4_1180_20261215_1818_pre_bdshot_am32.params`):** `PWM_MAIN_TIM0/1 -7` (BDShot300),
`DSHOT_BIDIR_EDT 1`, `DSHOT_ESC_TYPE 1`, `IMU_GYRO_DNF_EN 3` (ESC-RPM notch + FFT; testing `DNF=1, FFT=0` in `log19/20`
only saved `~2 %` FC CPU `70.1 vs 72.3 %`, so `3 / 1` was restored on 2026-12-16), `COM_ARM_CHK_ESCS 1`.
After reboot, disarmed: all 4 online, EDT mask `0x0f`, `~20,500` replies per channel with `9` CRC errors on outputs
1 and 3 (all at boot, `0` new over 30 s). Revert: `kakuteh7_px4_dshot300.params`.

**First flight 2026-12-15 18:37 (`sess236/log100`, console `flight_sessions/20261215_183633`, log_bay
`kakute_20261215/`, plot `sess236_esc_heat.png`):** `327 s` armed, hover `~1.1 m`, landed `0.71 m` from home.
- BDShot clean: 4/4 online all flight, `0` CRC errors in the air (errors only at arming and after disarm), no motor
  dropout (min `4,800 rpm` airborne). Hover `6,000-6,300 rpm`, motor 1 highest.
- ESC temperature rose from `33-45 C` (disarmed) to `72-86 C` median per ESC in `~2 min`, then flat; peaks
  `97-111 C`. EDT voltage drifted the same way (`17 -> 21 V` while the pack fell `16.7 -> 14.4 V`), triggering `40`
  PX4 "High ESC temperature" warnings (`ESC_TEMP_WARN_TH 90`). Later confirmed as AM32 #376 ADC drift and fixed by
  patching AM32 v2.22 (`fbc961d`) on 2026-12-16.
- FC battery current still used the old ESC's `BAT1_A_PER_V 19.8`: median `7.0 A` in hover, `689 mAh` logged on the
  **4S 6000 mAh** pack (rested at `15.19 V`, `3.80 V`/cell).

**Current calibration (2026-12-15 18:59, updated 2026-12-16):** `real/params/kakuteh7_px4_bat_micoair_6000.params`
(backup `fc_backup/kakuteh7_px4_1180_20261215_1859_pre_bat_micoair.params`): from `log134` electrical power
`P = 0.329 W x sum(krpm^3) + 8.6 W` (`5 %` rms), `sess236` hovered at `~311 W`, `20.5 A` mean airborne ->
`BAT1_A_PER_V 84` (`76-93` for `+-10 %`; MicoAir spec `98`), `BAT_V_OFFS_CURR 0.100`, `BAT_AVRG_CURRENT 20.5`.
On 2026-12-16 switched back to the 4S 5300 mAh pack (`BAT1_CAPACITY` reverted) and set `BAT1_I_FILT 0.5` (`s`) to cut
raw `5 Hz` current ripple (`-2.67..+58.00 A`, `std 12.75 A` in `log17`) while keeping `I_avg = 20.32-20.98 A` across
`log17/19/20/25/26/27`. Check with a charger refill (mAh back vs FC mAh at unplug).

**Optical-flow de-weighting & `SA down` Altitude override (applied 2026-12-16, `real/params/kakuteh7_px4_of_deweight_alt_slot2.params`,
backup `fc_backup/kakuteh7_px4_1180_20261216_1817_pre_fix3_sa.params`):** `EKF2_OF_N_MIN 0.30`, `EKF2_OF_N_MAX 0.50`,
`EKF2_OF_GATE 1.5` (keeps `EKF2_OF_CTRL 1` and `EKF2_OF_QMIN 25`, since SITL proved `OF_CTRL 0` deadlocks pre-arm
`xy_valid`), and `COM_FLTMODE2 1` (Altitude on CH6 Slot 2 for RadioMaster Pocket `SA down -> Replace -55 %`).
Verified in `log26` (`5.6 s` Altitude mode + white-floor stability) and `log27` (`235.8 s`, `0` `vxy/z/hdg` resets).

### ESCs: Bluejay 0.21.0 (flashed 2026-12-03, replaced 2026-12-15)

4-in-1 ESC, all four channels `J-H-30` (EFM8BB21). Was BLHeli_S 16.7 with demag compensation
**Low**, timing Medium, startup power 0.50, direction Reversed on all 4. Changed because of the log67
motor-1 stop (likely desync, `docs/journal/2026-12_sensor-fusion.md` 2026-12-03).

| Setting | Value | Why |
|---|---|---|
| Firmware | Bluejay 0.21.0, 24 kHz PWM | lower PWM: more low-RPM torque on the 3115 900KV / 10" |
| Motor direction | Reversed (all 4, as before) | spin directions checked 2026-11-23 |
| Demag compensation | High | the setting against desync on a sudden throttle step |
| Motor timing | 22.5 deg (Medium-High) | large low-KV motor |
| RPM power protection (rampup) | 4x | |
| Startup power min / max | 1010 / 1020 | Bluejay's 4S suggestion |
| Power rating | 2S+ | |
| Temperature protection | Disabled | a power cut in the air is a crash; ~4.5 A per motor in hover |
| Brake on stop | off | |

**How to flash or change them (stock PX4 v1.17 has no ESC passthrough; the v1.18 image carries PX4 main's `esc_4way`
server, patch `v1.18.0_port/0012`, host tool `v1.18.0_port/esc_4way.py`, written for AM32 settings and not tried on
these Bluejay ESCs, so the ArduPilot round trip below is still the tested way):** back up the PX4 params
(`real/laptop/px4_params.py dump`), `px4_params.py shell "reboot -b"` and at once
`~/src/ardupilot-473/Tools/scripts/uploader.py --port '/dev/serial/by-id/usb-*' build/KakuteH7/bin/arducopter.apj`
(ArduCopter 4.7.3; the bootloader stays). After the first boot the USB did not enumerate until the cable
was replugged. Set `FRAME_CLASS 1`, `FRAME_TYPE 1`, `MOT_PWM_TYPE 5`, `SERVO_BLH_AUTO 1`, reboot. Battery
in, props off, https://esc-configurator.com in **Brave** (Firefox snap has no Web Serial; Brave needs
the serial flag in `brave://flags`). The first Read Settings found no ESCs; the next read worked. Flash
with both checkboxes off (no cross-firmware migration), set the values by hand, Write, Read back. Then
close the tab and `PX4-Autopilot/Tools/px_uploader.py --port '/dev/serial/by-id/usb-*' <image>.px4`
(23.8 s). The PX4 params survived the ArduPilot round trip on 2026-12-03 (931/931 equal to the
backup `fc_backup/kakuteh7_px4_1170_20261203_1702.params`; ArduPilot's storage did not overwrite them).

**No ESC RPM telemetry with PX4 on this board.** Bluejay sends eRPM over bidirectional DShot (and
EDT), but PX4 v1.17's STM32 DShot driver runs bidirectional on one timer only ("only one timer will be
used", `platforms/nuttx/src/px4/stm/stm32_common/dshot/dshot.c`). The motors are on TIM3 (outputs 1-2)
and TIM2 (outputs 3-4), so `DSHOT_BIDIR_EN 1` would stop motors 3 and 4: keep it 0. BLHeli_S boards have
no serial telemetry wire (`dshot status`: telemetry on `/dev/ttyS5`, 0 frames). RPM would need a PX4
driver change (sequential capture per timer) or ArduPilot's `KakuteH7-bdshot` build.

**v1.18 (since 2026-12-08): one-way DShot300, `PWM_MAIN_TIM0/1 -4`, `DSHOT_BIDIR_EDT 0`.** v1.18 can run
bidirectional DShot on both timers, but BDShot300 + EDT stopped motor 2 three times in `~7.3 min` airborne
(2026-12-08/09; in `log134` the ESC's replies stopped `0.24 s` before the thrust). On the same build, one-way
DShot300 flew `log139` (`65 s`) and `log140` (`498 s`, 2026-12-11) with `0` stops. Keep `-4` until BDShot runs
clean on the bench (props off, `dshot status` errors) and the motor 2 signal wire / pad is checked. Journal:
`docs/journal/2026-12_kakute-h7-px4.md` "`log140`".


### External BMI088 on I2C1 (2026-11-25)

- **Wiring check**: `i2cdetect -b 1` shows `0x19` (BMI088 accel), `0x69` (BMI088 gyro),
  `0x2c` (QMC5883P compass), `0x76` (baro).
- **Firmware**: the stock Kakute H7 build has only SPI IMU drivers. Added
  `CONFIG_DRIVERS_IMU_BOSCH_BMI088_I2C=y` to `default.px4board` and two start lines to
  `boards/holybro/kakuteh7/init/rc.board_sensors`
  (`bmi088_i2c -A|-G -X -b 1 -a 0x19|0x69 -R 0 start`). Image 1,596,476 B (cap 1,703,936 B).
  Params backed up first to `real/params/fc_backup/kakuteh7_px4_1170_20261125_1506.params`
  (892 params); flashed with `px_uploader.py`, verify 100%, 25.7 s.
- **Result**: `sensors status` lists two IMUs: ICM42688P (SPI4, id 2490402, 1979 Hz) and BMI088
  (accel id 6953225 = 0x6A1909, gyro id 6711561 = 0x666909, I2C1, `vehicle_imu` interval
  9.3 ms with 6 FIFO samples per read, `error_count 0`). The onboard ICM42688P stays the selected IMU.
- **Mounting + rotation (retest 2026-11-25)**: module fixed chip up, X arrow to the left of the
  heading, Y arrow backwards. `bmi088_i2c` already flips the chip's Y and Z into FRD, so this is
  `-R 6` (YAW_270), not 14: with `-R 14` the level board read accel z +992 mG. In
  `rc.board_sensors` and flashed. Axis check (20 s hand-rocked in pitch, roll, yaw, after a
  power cycle): BMI088 vs ICM42688P gyro correlation x +0.97, y +0.97, z +0.99, std 156/159/309
  vs 155/159/311 mrad/s, peaks within 30 mrad/s: all three signs are right.
- **Remounted 2026-11-28 -> `-R 2` (YAW_90)**: chip up, Y arrow forward, X arrow right. The QGC
  accel calibration failed with the old `-R 6`. `CAL_ACC1_ROT` cannot carry the fix: PX4's accel
  calibration calls `Reset()`, which sets an external sensor's ROT back to 0. So the rotation
  lives in `rc.board_sensors` (patch updated). Params backed up first to
  `fc_backup/kakuteh7_px4_1170_20261128_0951.params` (904/904); flashed, verify 100 %, 25.7 s
  (image 1,597,708 B, also carries `EKF2_OF_TERR` at its stock default 1). Check, 25 s hand-rocked,
  1225 pairs at 50 Hz: BMI088 vs ICM42688P corr gyro x/y/z +0.99/+0.99/+0.99, accel x/y
  +0.99/+0.98. Level at rest: BMI088 -999 mG z, ICM42688P -1006 mG.
- **Stock driver was the noise, not the chip.** Stock `bmi088_i2c` left the gyro at its 2000 Hz
  default ODR while integrating with a 400 Hz dt, polled accel every 625 us at 1600 Hz ODR, and
  read at most 6 frames per run. On `wq:I2C1` it only ran ~110 Hz, so the FIFO stayed full
  (~50 ms old data). At rest 1.8% of 20 ms `SCALED_IMU2` windows had gyro bursts (z ~1450 mrad/s
  for ~160 ms, one x spike -2917 mrad/s); x/y std up to 138 mrad/s. `-f 400` changed nothing
  (400 kHz is already the default).
- **Driver patch** (`PX4-Autopilot/src/drivers/imu/bosch/bmi088_i2c`, 6 files, not upstream):
  gyro ODR 400 Hz / 47 Hz filter (`GYRO_BANDWIDTH 0x03`), accel ODR 400 Hz (`ACC_CONF 0xAA`),
  both polled every 10 ms, the whole FIFO drained each run (up to 32 frames), FIFO reset and
  counted on overrun, failed transfers counted, `FIFO read` timing perf counters added. Image
  1,596,724 B; flashed 2026-11-25, verify 100%, 25.7 s.
- **Result (board still, 15 s)**: both drivers at 99.7 Hz, `vehicle_imu` 1 interval 10.0 ms,
  0 overflows / bad transfers. Gyro std BMI088 1.4 / 1.0 / 5.5 mrad/s vs ICM42688P
  1.1 / 1.2 / 5.8 mrad/s, max |gyro| 23 vs 25 mrad/s. Accel BMI088 (2, -28, -996) mG vs
  ICM42688P (-21, 0, -1005) mG. Each I2C read takes 2.9 ms (gyro) and 3.4 ms (accel) on this
  bus, which is why the stock poll rate could not be met; the queue now spends ~63% of its time
  on the BMI088.
- **Before flight**: calibrate accel + gyro in QGC (`CAL_ACC1_ID` /
  `CAL_GYRO1_ID` fill then). BMI088's 47 Hz gyro filter and 10 ms batches suit a backup IMU, not
  the primary.

### Optimization & PC Sim/Model Logging (2026-11-25)

- **Backup before change**: `real/params/fc_backup/kakuteh7_px4_1170_20261125_1756.params`
  (910/910 params).
- **Applied**: `real/params/kakuteh7_px4_optimize.params` (14/14 verified after reboot) + custom
  56-topic logger list `real/params/kakuteh7_logger_topics.txt` installed at
  `/fs/microsd/etc/logging/logger_topics.txt`.
- **What changed**:
  - **IMU priority**: swapped `CAL_ACC0/GYRO0_PRIO` 50 -> 75 (ICM42688P) and `CAL_ACC1/GYRO1_PRIO`
    75 -> 50 (BMI088), which QGC calibration had inverted because BMI088 is external (`-X`).
    `sensors status` now reports `validator: best: 0` (ICM42688P primary, BMI088 backup).
  - **Rate loop & FFT dynamic notch**: `IMU_GYRO_RATEMAX` 2000 -> 1000 Hz (raw ICM42688P FIFO
    stays **7916 Hz**, rate loop + DShot300 run at **990 Hz** / `1011 us`), `IMU_GYRO_DNF_EN`
    0 -> 2 (FFT dynamic notch active, `454` updates), `IMU_GYRO_FFT_MAX` 150 -> 250 Hz.
    `gyro_fft` FIFO data gaps dropped from **16 -> 0**.
  - **MAVLink & battery**: disabled unused `MAV_0_CONFIG` 101 -> 0 (TELEM1); set `MAV_1_MODE`
    0 -> 1 (Custom, TX nothing) on USART6 MTF-01P (`tx` 1931 -> 51.9 B/s, `mavlink_if` CPU
    3.25% -> 0.59%, `rx` 7401 B/s with 0.0% loss, optical flow + rangefinder still fusing in both
    EKF2 instances); enabled `MC_BAT_SCALE_EN 1`.
  - **Logging for PC EKF2 replay & system ID**: `sd_bench -r 5 -d 1 -b 4096` measured **101.2 KB/s**
    avg (`84.0-109.3 KB/s`, max write `31 ms`; SPI1 has no DMA). Default `SDLOG_PROFILE 1` wrote
    43 KiB/s (0 drops) but logged motors at 10 Hz, flow 2 Hz, range 1 Hz, and no `ekf2_timestamps`.
    A first 200 Hz custom pass hit 113 KiB/s (30.5% CPU in `log_writer_file`, 88% total CPU).
    Final `logger_topics.txt` logs full-rate EKF2 replay topics + 100 Hz
    `vehicle_angular_velocity` / `rates_setpoint` / `torque_setpoint` / `thrust_setpoint` /
    `actuator_motors` + 50 Hz attitude/accel + 20 Hz local pos/flow vel + 10 Hz FFT & dual-IMU:
    steady-state **69.3 KiB/s** over 10 s, **0 dropouts**, max buffer `43.2 / 64 KiB` (7 boot-time
    dropouts max `0.304 s` occurred during initial ULog header + USB param verify). Set
    `SDLOG_MODE 1` (boot until disarm) + `SDLOG_BOOT_BAT 1` (skip boot log on USB-only power),
    kept `EKF2_LOG_VERBOSE 1` for `estimator_aid_src_*`.
- **CPU result (`top once`, bench, USB MAVLink connected)**:
  - Before (not logging, 2 kHz, DNF off): **60.9% busy** (`39.1%` idle).
  - After (actively logging 69.3 KiB/s on non-DMA SPI1 + 1 kHz + FFT DNF on): **65.9% busy**
    (`34.1%` idle; `log_writer_file` 21.0%, core flight tasks **~44%** vs 61% before).
- **PB04 flow + ToF (PAA3905E1) replaces the MTF-01P (2026-12-01)**: pod 20 cm BEHIND the FC, 4 cm
  below, on USART6 (`/dev/ttyS4`, `MAV_1_CONFIG 300`, 115200). Switched from its BAMU protocol with
  `<Agreement:2>`; the module FORGETS it at every power-off, so `/fs/microsd/etc/extras.txt` resends it
  3 s and 5 s after each boot (files in `real/firmware/px4_kakuteh7/sd_etc/`). No-return range = 5.00 m
  is rejected by the flashed `range_max_invalid.patch` (2026-12-01). It sends its gyro as
  0.0, not NaN, so `EKF2_OF_GYR_SRC 1` (EKF gyro) is required. Rock test 2026-12-01 over texture at
  1.08 m: **`SENS_FLOW_ROT 4`** (rms 0.31 rad/s, gains +1.10 / +1.11 with scale 0.90 included; next
  best flips an axis). Still noise over texture 0.05-0.08 rad/s std; over a plain white surface
  2.6-2.9 rad/s with quality still 245 (the module's quality never drops, so PX4 cannot reject it). Applied
  `real/params/kakuteh7_px4_pb04_gps.params` 17:45 (OF/RNG_POS_X -0.20, GYR_SRC 1, old compass off,
  `GPS_1_CONFIG 101`; backup `fc_backup/kakuteh7_px4_1170_20261201_1745.params`), not flown. `EKF2_MIN_RNG 0.18`
  (PB04 on its legs). Still from the MTF-01P: `SENS_FLOW_SCALE 0.90` (rock gain hints ~0.82), `EKF2_OF_DELAY
  100 ms`; fit both from a hover log.
  Journal `journal/2026-12_kakute-h7-px4.md`.
- **PB04 native BAMU driver (2026-12-02, flashed 2026-12-02 12:50, params applied)**: `pb04` driver
  (`pb04_bamu_driver.patch`) reads the module's own protocol, so it works from power-on without the
  SD boot script (the module forgets `<Agreement:2>` at every power-off, and an in-flight reset of
  the module would have lost flow + range until the FC rebooted). Same flow values as MAVLink mode;
  adds the dTOF confidence (`PB04_CONF_MIN`, -1 = off until the bench shows good values). Params
  `real/params/kakuteh7_px4_pb04_bamu.params` (`MAV_1_CONFIG 0`, `SENS_PB04_CFG 300`); remove
  `/fs/microsd/etc/extras.txt` (renamed to `extras.txt.pb04_mavlink_mode` 2026-12-02). Bench after the
  flash: 49.6 Hz frames, 1 bad in 688, range 0.196 m on its legs, flow quality 245, `<Agreement:0>`
  sent once (the module was still in MAVLink mode from the last boot). The first build never received a
  byte (port opened in the wrong NuttX task, fixed; real/firmware/px4_kakuteh7/README.md).
  **Rock test on BAMU (2026-12-02 evening): `SENS_FLOW_ROT 0`** (`real/params/kakuteh7_px4_pb04_flowrot.params`,
  applied 20:07). With the MAVLink mode's 4, flow vs gyro while rotating was corr -0.97 / -0.88 (x / y),
  slope -1.00 / -1.03: EKF2's gyro compensation doubled the rotation, 1.44 m/s rms fake velocity, and
  the EKF jumped 1.8 m while VIO was out (log sess152/log100). With 0: corr +0.97 / +0.97, slope
  +1.17 / +1.08 (hand pivot), 0.31 m/s rms. The flow follows the gyro linearly through both signs, so
  the int32 parsing is right. 49.2 Hz, quality 245, 0 errors.
- **PB04 firmware 1.1.6 check & optimization (2026-12-04, applied + flight-verified in `log85`)**: after flashing PB04
  fw 1.1.6 on Windows (`<Agreement:N>` now persists, MAVLink gyro is NaN, no-return distance is 0,
  real PAA3905 SQUAL instead of 0/245), the `pb04` driver auto-switched it back to BAMU (`<Agreement:0>`,
  now saved across boots: `<Agreement:0> sent 0` after reboot, 49.7 Hz, 0 bad frames). Kept BAMU over
  MAVLink because BAMU carries real dTOF confidence (100 % on the legs, 99.95 % = 100 % across
  103,427 logged flight samples) while fw 1.1.6 MAVLink truncates `DISTANCE_SENSOR` to 14 B (`signal_quality`
  always 0), and BAMU is 18 B vs ~82 B (~5.5 ms lower latency). Real SQUAL reads 81–103 (med 91) on the
  bench, which under the old `EKF2_OF_N_MIN/MAX` (0.15 / 0.50) inflated live `observation_variance` 5.6x
  (0.027 -> 0.147–0.151). Applied `real/params/kakuteh7_px4_pb04_fw116_opt.params` (backup
  `fc_backup/kakuteh7_px4_1170_20261204_1937.params`, 6/6 verified after reboot): `EKF2_OF_DELAY`
  100 -> 20 ms (matches 20–25 ms PB04 lag across 5 logs; cuts `log67`/`log77` >0.5 rad/s innovations
  12.9 -> 6.5 % and 6.1 -> 1.5 %), `EKF2_OF_QMIN` 15 -> 25 (PAA3905 `0x19` floor), `EKF2_OF_N_MIN/MAX`
  0.15/0.50 -> 0.10/0.22 rad/s (live `observation_variance` 0.147 -> 0.0344–0.0348, `fused: True`),
  `PB04_CONF_MIN` -1 -> 50 % (rejects glints/weak returns), `SENS_FLOW_MAXR` 8.0 -> 7.4 rad/s (PAA3905
  limit). `SENS_FLOW_SCALE 0.90` kept (unbiased IMU-dv fit across `log67`/`log77`/`log82`: 0.87–0.91).
  **Bench-verified (`flowbench_pb04_fw116_20261204.json`, 35,757 frames / 0 bad, 49.55 Hz):**
  `SENS_FLOW_ROT 0` confirmed (`texture_rock` 1.00 m: rms 0.319 rad/s, corr 0.97/0.97, gain +1.19/+1.17;
  next best 1.419), delay fit **25 ms** (matches `EKF2_OF_DELAY 20 + 5 ms`), `texture_still` 0.55 m
  std 0.066/0.037 rad/s (SQUAL 94–116 med 104), `far` (> 6 m) sends `distance_mm = 0`, `confidence = 0`,
  so `PB04_CONF_MIN 50` rejected **496/496** no-return frames (`signal_quality = 0`, 0 false drops on
  2,776 valid frames), and `white_still` 0.20 m noise jumped 7x (`0.38/0.43 rad/s`) while SQUAL only
  dipped to 77–101 (med 88, overlapping `texture_rock` min 87, so PX4 cannot gate plain white floors by
  SQUAL alone). Minor: `PB04.cpp` only marks `distance_mm >= 5000` as `no_return`, so `flow.dist` logs
  `0.00 m` instead of `NaN` during `far` (harmless; EKF2 uses `distance_sensor`).
  **Flight-verified (`data_bench/fclog/log85_20000101_070920.ulg`, 2026-12-04, 422.7 s airborne hover at 0.92 m med HAGL):**
  `estimator_aid_src_optical_flow` fused **99.74 %** (`n = 4,227`, rejected `0.26 %`), live `observation_variance`
  median **0.0303** (`sigma = 0.174 rad/s`), flow innovation std `0.088 / 0.068 rad/s`; dTOF `distance_sensor`
  (`n = 20,947`) held `signal_quality = 100` on **100.0 %** of airborne samples (`0` drops); BMI088 accel (`IMU[1]`)
  airborne vibration `0.275 m/s^2` vs ICM-42688P (`IMU[0]`) `1.116 m/s^2`, EKF `vz` mean `-0.007 m/s`.
  Journal `journal/2026-12_kakute-h7-px4.md`.
- **GPS on T3/R3 = TELEM3 (2026-12-02, flashed + applied 12:50)**: stock PX4 uses USART3 (T3/R3) as the
  NuttX console, so no driver can open it. `usart3_tel3.patch` makes it TELEM3 (`/dev/ttyS2`); then
  `real/params/kakuteh7_px4_gps_tel3.params` sets `GPS_1_CONFIG 103`, `SER_TEL3_BAUD 0` (auto).
  Ports after it: USART1 = TEL1 (T1/R1, HD connector, free), USART2 = TEL2 (ESP32-C3 Bluetooth on
  the v1.5, not usable), USART3 = TEL3 (GPS), UART4 = ELRS, USART6 = flow, UART7 = DShot telemetry.
  No serial console any more: use QGC MAVLink Console over USB. Do not re-apply
  `kakuteh7_px4_pb04_gps.params` after this: it sets `GPS_1_CONFIG 101` (TEL1). Bench after the flash:
  `gps status` UBX at 115200 on `/dev/ttyS2`, 1354 B/s, position 9.3 Hz (no fix indoors).
- **TEL1 = uXRCE-DDS to the Jetson (2026-12-02, params applied, adapter not wired yet)**: T1/R1 (HD
  connector) to a 3.3 V USB-TTL adapter on the Jetson; the USB-C stays for the laptop (QGC, params,
  flashing). Chosen over DDS on the USB-C: PX4 runs MAVLink or DDS on its USB port, not both, and its
  USB auto-start cannot detect a DDS agent (it never speaks first). `real/params/kakuteh7_px4_uxrce_tel1.params`:
  `UXRCE_DDS_CFG 101`, `SER_TEL1_BAUD 921600`, `UXRCE_DDS_PTCFG 1` (needed for the Jetson's
  localhost-only ROS nodes, docs/vio-px4.md). `usart1_dma.patch` gives USART1 RX + TX DMA. Wiring:
  adapter TX -> R1, RX -> T1, GND -> GND, adapter VCC unconnected; check the HD connector's pinout
  first (it also carries the video transmitter supply). `uxrce_dds_client status` = "Running,
  disconnected" until the agent runs. CPU after the flash, disarmed, not logging: 26.2 % busy.
- **Params and shell without QGC (2026-12-02)**: `real/laptop/px4_params.py dump|get|apply [--dry-run]|shell|reboot`,
  on the laptop's USB or through the Jetson (`fc_tcp_relay.py` there, `--port tcp:192.168.55.1:5760`).
  `CBRK_USB_CHK` is 197848 on this FC, so a MAVLink session on its USB does not block arming.
- **Flow pod moved to the front (2026-11-28)**: 12 cm in front of the FC, 4 cm below, arrow to
  the nose. Rock test (`real/laptop/px4_flow_rot_check.py flow`) -> **`SENS_FLOW_ROT 4`** (flow/gyro
  +0.99 / +0.90; the old 0 gave -0.99 / -0.90). Set with `EKF2_OF_POS_X` / `EKF2_RNG_POS_X` +0.12 m,
  `EKF2_MIN_RNG 0.25` (reads 0.25 m on its legs, tape 0.17 m) and the accel priorities 75 / 50:
  `real/params/kakuteh7_px4_t810_flow_fix.params`, applied 10:25. The 2026-11-25 test below is for
  the old rear mount.
- **IMU split (2026-11-28 night): BMI088 accel for the EKF, ICM42688P gyro for the rate loop.**
  `real/params/kakuteh7_px4_imu_split.params` (backup `fc_backup/kakuteh7_px4_1170_20261128_1846.params`):
  `SENS_IMU_MODE 1` (one EKF; accel and gyro voted separately; since 2026-12-04 pinned by
  `/fs/microsd/etc/config.txt` = `param set-default SENS_IMU_MODE 1`, because `param save` cannot keep it,
  journal 2026-12_kakute-h7-px4 '2026-12-04'), `CAL_ACC0/1_PRIO 50 / 75`,
  `CAL_GYRO0/1_PRIO 75 / 50`, `IMU_INTEG_RATE 100`, `IMU_GYRO_RATEMAX 1000 -> 800` (rate loop
  990 -> 792 Hz), level trim `SENS_BOARD_X/Y_OFF +0.45 / -1.78 deg` (estimate). Why: the ICM accel
  reads 0.05-0.21 m/s2 light in flight (vibration), which no filter removes and which biased EKF vz;
  its gyro is fine (`real/laptop/px4_imu_compare.py`, journal "IMU split"). The two rate params
  keep accel and gyro steps both 10 ms; otherwise the EKF counts BMI088 accel time x2 (`IMU_INTEG_RATE
  200`) or x0.85 (`IMU_GYRO_RATEMAX 1000`). Bench-checked (99 Hz, 10.1 / 9.2-10.0 ms, hand-rocked);
  not flown. Check on the first flight: hover vz vs rangefinder < 0.03 m/s, sticks-centred accel
  setpoint < 0.1 m/s2, and that the FFT notch updates with motors running.
  **Flown sess139 (2026-11-28): vz error -0.001 m/s, hover accel sp +0.01 / +0.04 m/s2.** A 360 deg
  yaw spin made the EKF learn the 2.7 deg BMI088-accel / ICM-gyro angle as a -0.40 m/s2 x bias (and
  `SENS_IMU_AUTOCAL` saved it), so `real/params/kakuteh7_px4_accel_align.params` aligns the BMI088 accel
  to the ICM with `CAL_ACC1_XOFF -0.523` and moves `SENS_BOARD_Y_OFF` to +0.30 deg (estimate), applied
  2026-11-28 19:17, bench-checked, not flown. A QGC accel calibration resets `CAL_ACC1_XOFF`: re-derive
  it as old offset - (ICM - BMI088 accel x on the ground) after one.
- **Spring-centred throttle (2026-11-28 night):** `real/params/kakuteh7_px4_centred_throttle.params`,
  `MPC_Z_VEL_MAX_UP 0.7 m/s` (was 1.0), `MPC_ACC_UP_MAX 2 m/s2` (was 4), applied 19:48, not flown.
  Take-off triggers at throttle > +0.3; after touchdown hold the throttle down until it disarms.
- **sess140 (2026-11-28 night): flies well on the full set.** vz error <= 0.005 m/s, hover accel
  setpoint -0.07 / +0.04 m/s2, bias x within +-0.04 m/s2 through 7 yaw turns. Small tune applied 20:15
  (`real/params/kakuteh7_px4_sess140_tune.params`: trim X +0.70 / Y +0.62 deg, `MPC_THR_HOVER 0.35`,
  `EKF2_ACC_B_NOISE 0.003`), not flown.
- **Hover hold (2026-11-29 16:20):** `real/params/kakuteh7_px4_xy_hold.params` applied
  (`MPC_XY_VEL_P_ACC` 1.2 -> 2.4, `MPC_XY_P` 0.55 -> 0.8; backup `fc_backup/kakuteh7_px4_1170_20261129_1619.params`,
  900/900), read back after a reboot. Flown sess142 (2026-11-29 evening): push 1.04 m from a 4.26 m/s
  impulse, back in 2.1 s, 0.27 m past, settles in 9.6 s; a ~+14 % mass drop sank 0.31 m, back in 5.2 s.
  Autocal committed ACC1 [-0.371 -0.113 0.077] at the last disarm (journal "sess142").
- **Height hold (2026-11-29):** `real/params/kakuteh7_px4_z_hold.params` (`MPC_Z_VEL_P_ACC` 2.5 -> 4.0,
  `MPC_Z_VEL_I_ACC` 1.5 -> 3.0, `MPC_Z_P` 1.0 -> 1.5) halves the sag under a weight in the sim; applied 18:20
  (backup `fc_backup/kakuteh7_px4_1170_20261129_1819.params`, 900/900), read back after a reboot, not flown
  (docs/kakute-h7-improvements.md item 9).
- **log67 fixes (2026-12-03 18:42):** `real/params/kakuteh7_px4_smooth_move.params` applied through the flight
  console's Fix (backup `fc_backup/kakuteh7_px4_1170_20261203_1842.params`, 930/930), all 8 read back:
  `CP_GUIDE_ANG` 30 -> 0, `CP_DIST` 0.8 -> 0.7 m, `CP_DELAY` 0.4 -> 0.25 s, `EKF2_EV_CTRL` 13 -> 9 (no EV
  velocity: the log67 crash trigger), `MPC_MAN_Y_MAX` 90 -> 50 deg/s, `MPC_MAN_Y_TAU` 0.08 -> 0.20 s,
  `MPC_JERK_MAX` 8 -> 3.5, `MPC_XY_VEL_P_ACC` 2.4 -> 1.8. The last one undoes part of the hover-hold tune
  above (1.2 -> 2.4, flown sess142): expect a softer push recovery; back to 2.4 if hold drift grows. SITL-tested
  (docs/vio-px4.md), not flown.
- **Optical flow orientation test under PX4 (2026-11-25, props off, 25 s hand-rocked, 1207/1207
  valid samples, quality 63-142 med 117, distance 0.22-1.26 m med 0.50 m)**: **`SENS_FLOW_ROT 0`
  confirmed right** (best of all 4 yaw rotations and flips, `rms_err 0.400 rad/s` vs `0.609-1.046`
  for all others). Active motion (`n=53`, peak `0.47 rad/s` roll/pitch): roll `fx vs gx` corr
  **+0.893** (ratio `+1.73`), pitch `fy vs gy` corr **+0.874** (ratio `+1.54`; pitch-only `n=19`
  corr `+0.863`, ratio `+1.41`). Elevated ratio vs 1.0 likely from wrist pivot/translation at low
  rate (`0.47 rad/s`) and `0.50 m` height; re-check `SENS_FLOW_SCALE` (currently `1.0`) from a
  faster pivot or first hover log.
- **Indoor safety limits (2026-11-25, `real/params/kakuteh7_px4_safety_indoor.params`, 15/15
  verified after reboot)**:
  - **Height (rangefinder primary AGL + baro backup)**: `EKF2_HGT_REF 0`, `EKF2_RNG_CTRL 2`,
    `EKF2_BARO_CTRL 1`, `MPC_ALT_MODE 1` (terrain following: holds rangefinder height above floor,
    reverts to baro/EKF height if rangefinder drops). Live verified: `dist_bottom_valid: True`
    (`0.27 m`), both `rng_hgt` and `baro_hgt` `fused: True` on both EKF2 instances.
    **2026-11-28 17:24 to evening `EKF2_BARO_CTRL 0` (rangefinder only, no baro backup):** from boot
    sess127 the baro reads board temperature (`1004 -> 1052 hPa` over `29.6 -> 39.2 C`), which
    reset the EKF height by `62-84 m` every `10-15 s` and biased vz `+0.13 m/s`
    (`real/params/kakuteh7_px4_baro_off.params`, journal 2026-11-28). The user fixed the baro the
    same evening (`1008.4-1008.5 hPa` flat over `32 -> 36 C`) and `EKF2_BARO_CTRL 1` is back
    (`kakuteh7_px4_baro_on.params`). If the pressure moves with temperature again, use baro_off.
  - **1.5 m ceiling**: `SENS_FLOW_MAXHGT 1.67` -> live `hagl_max_xy = 1.503 m` (enforced in
    **Position** mode via `FlightTaskManualAcceleration::_respectMaxAltitude`). `GF_MAX_VER_DIST`
    also set to `1.5 m` (`GF_ACTION 5`), but note PX4 `GF_MAX_VER_DIST` does not fire without GPS
    / global origin, and **Altitude/Stabilized** modes do not enforce `hagl_max_xy`.
  - **Speed & lean**: `MPC_VEL_MANUAL / MPC_XY_VEL_MAX / MPC_XY_CRUISE / MPC_Z_VEL_MAX_UP / DN = 1.0 m/s`;
    `MPC_MAN_TILT_MAX = 15 deg`, `MPC_TILTMAX_AIR = 15 deg`, `MPC_TILTMAX_LND = 12 deg`.
- **PX4 Flight 1 (`sess102/log100.ulg`, 2026-11-25, 104.2 s armed / 96.2 s airborne, 8.6 MB) &
  fixes applied**:
  - **What happened**: (1) Holding throttle up (`+0.85..+0.91`) against the old `SENS_FLOW_MAXHGT 1.67`
    soft ceiling (`hagl_max_xy 1.503 m`) crept to `1.58-1.64 m`; a hand pull at `98.0 s` touched
    `1.67 m`, cutting off optical flow and clearing `hagl_max_xy -> inf`, so the drone climbed to
    `2.59 m` and dropped `POSCTL -> ALTCTL` until lowered below `1.67 m`. (2) Aggressive stock
    `POSCTL` braking (`MPC_XY_P 0.95`, `MPC_XY_VEL_P_ACC 1.8`, `MPC_ACC_HOR 3.0`, `MPC_JERK_MAX 8.0`)
    plus `200 ms` roll lag (`MC_ROLL_P 4.0`) caused `0.7 Hz` `+-13.5 deg` pull-back oscillations on
    stick release (`t = 63-78 s`). (3) Good news: 56-topic logging had only 6 dropouts (`682 ms` =
    `0.65%`), CPU `60.9%` med (`75.6%` max), FFT peaks `94.5 / 93.5 / 171.2 Hz`, hover thrust
    `0.339` (`0.334-0.343`), flow vs accel vel corr `0.992` (`+140 ms` lag, `1.12x` scale), baro
    drifted `-0.91 m` while rangefinder held true floor (`0.26 m` on landing). Motors mean
    `[0.328, 0.359, 0.267, 0.277]` (tail-heavy).
  - **Firmware patch (flashed 2026-11-25, `1,596,900 B` / 87.0% flash, verify 100%, 25.7 s)**:
    patched `FlightTaskManualAltitude` + `FlightTaskManualAltitudeSmoothVel` to enforce
    `GF_MAX_VER_DIST` directly on rangefinder `dist_bottom` in both `ALTCTL` and `POSCTL` without
    GPS (blocks climb at ceiling, actively pushes down at `2.0 * overshoot` if above ceiling,
    clamps terrain lock, zero-tick constraint lag). Backup before flash:
    `real/params/fc_backup/kakuteh7_px4_1170_20261125_1833.params` (904 params).
  - **Params applied (`real/params/kakuteh7_px4_flight1_fix.params`, 21/21 verified after reboot)**:
    `SENS_FLOW_MAXHGT` `1.67 -> 8.0 m` (live `hagl_max_xy = 7.20 m`, `dist_bottom_valid: True`),
    `GF_MAX_VER_DIST 1.5 m`, `MPC_XY_P 0.55`, `MPC_XY_VEL_P_ACC 1.2`, `MPC_XY_VEL_D_ACC 0.12`,
    `MPC_ACC_HOR 1.5`, `MPC_ACC_HOR_MAX 2.5`, `MPC_JERK_MAX 4.0`, `MC_ROLL_P / MC_PITCH_P 5.5`,
    `MPC_THR_HOVER 0.34`, `EKF2_OF_DELAY 100 ms`, `SENS_FLOW_SCALE 0.90`, restored
    `CAL_ACC0_PRIO 75` / `CAL_ACC1_PRIO 50` (both gyro & accel `validator: best: 0`).
- **PX4 Flight 2 (`sess105/log100.ulg` 154 s & `log101.ulg` 103 s, 2026-11-25) & fixes applied**:
  - **What improved**: hard `1.50 m` rangefinder ceiling held (`rng` p95 `1.57 m` / `1.49 m`, flow
    fused `99.4%` / `97.1%`, never dropped out of `POSCTL`); roll oscillation cut in half
    (`std 2.5 -> 1.1-1.5 deg`, peak `+-13.5 -> +-7.9..9.4 deg`, lag `200 -> 160 ms`); F2b had **0
    armed logger dropouts** (`60.3%` med CPU).
  - **Two issues found**: (1) Indoor compass distortion (`0.44-0.91 G`, `23-27%` `mag_aid` rejected)
    pulled EKF yaw `+49 deg` over 26 s in F2a and triggered 3 `31-45 deg` heading resets in F2b,
    while pure ICM42688P gyro (`unaided_heading`) drifted `< 1.2 deg` over 26 s. (2) ICM42688P
    hover vibration (`vib 12.79 m/s^2`, `az` shifted `+0.172 m/s^2` from `-9.767 -> -9.595` vs
    BMI088 `vib 1.10 m/s^2`, `az -9.811`) plus `-1.16 m` baro drift caused a fake `+0.121 m/s`
    downward `vz` bias in F2a; in F2b a 0.1 s kill-switch blip at `261.0 s` caused a bounce and
    `+1.8 m` baro spike.
  - **Params applied (`real/params/kakuteh7_px4_flight2_fix.params`, 5/5 verified after reboot)**:
    `EKF2_MAG_TYPE 5` (None — gyro heading indoors), `EKF2_BARO_NOISE 10.0`, `EKF2_RNG_NOISE 0.05`,
    `EKF2_ACC_B_NOISE 0.01`, `MPC_THR_HOVER 0.35`. Post-reboot live check: `health_error_flags 0`,
    `xy_valid / z_valid / dist_bottom_valid` all `True`, `heading_reset_counter 0`.
- **PX4 Flight 3 (`sess107/log100.ulg`, 2026-11-25, 101.6 s armed / 94.1 s airborne) & fixes
  applied**:
  - **What worked**: yaw fixed (`-0.2 -> +2.4 deg`, 0 heading resets), **0 IMU switches** (100% on
    ICM42688P — dual IMU ruled out), **0 armed logger dropouts**, CPU `59.9%` med, flow fused
    `99.8%`, stationary hover glass-smooth (`dist_bottom pp 0.02 m`, roll/pitch `0.5 / 0.3 deg`).
  - **Cause of bounce while moving (`t = 55-89 s`)**: throttle held at `+0.29` riding the `1.50 m`
    ceiling (`dist_bottom 1.555 m` med, max tilt `5.69 deg`, tilt error `<= 7.4 mm`) + `14` brief
    10-30 ms ToF glint spikes (`1.66-1.80 m` at `0.6-2.5 deg` tilt) fed through tight
    `EKF2_RNG_NOISE 0.05` and `MPC_Z_VEL_P_ACC 4.0` into a `0.79 Hz` vertical bounce (`thr_z`
    swung `0.331-0.383`, vs ArduPilot `00000003.BIN` `ThO std 0.004`, `roll lag 0-20 ms`). PX4
    inner rate loop was clean (`50 ms` lag, gain `0.92-1.03`), outer angle lag `140 ms`.
  - **Params applied (`real/params/kakuteh7_px4_flight3_fix.params`, 5/5 verified after reboot)**:
    `EKF2_RNG_NOISE 0.15`, `MPC_Z_VEL_P_ACC 2.5`, `MPC_Z_VEL_I_ACC 1.0`, `MC_ROLL_P / MC_PITCH_P 7.0`.
  - **2-stage ceiling firmware update (`1,596,948 B` / 87.03% flash, 2026-11-25)**: updated
    `FlightTaskManualAltitude::_respectMaxAltitude()` to use a quiet `0.25 m` buffer between the
    **soft ceiling** (`GF_MAX_VER_DIST = 1.50 m`: tapers climb to `0`, blocks further climb, no
    downward punch so normal motion/ToF ripple stays smooth) and the **hard ceiling**
    (`GF_MAX_VER_DIST + 0.25 m = 1.75 m`: active `2.0 * overshoot` downward push + setpoint clamp).
  - **Auto Soft Landing on RadioMaster Pocket `SB` (`real/params/kakuteh7_px4_soft_land.params`,
    12/12 verified after reboot, 2026-11-25)**:
    - `COM_FLTMODE5 / COM_FLTMODE6` `8 -> 11` (**Land**, replacing Stabilized on `SB` ch6 high:
      `SB` is now **Position / Altitude / Land**; flipping `SB` back to Altitude or Position aborts
      landing immediately, and Land blocks arming if left on).
    - **2026-12-04: middle position Altitude -> Stabilized** (`COM_FLTMODE3/4 1 -> 8`,
      `real/params/kakuteh7_px4_mid_stabilized.params`, backup `fc_backup/kakuteh7_px4_1170_20261204_1604.params`,
      saved). `SB` is now **Position / Stabilized / Land**. Stabilized has no height hold: the throttle stick is
      thrust, so hover needs the stick near 0.35-0.43, not centre.
    - Smooth descent & touchdown tuning: `MPC_LAND_ALT3 2.0 m` (rangefinder crawl below 2.0 m),
      `MPC_LAND_CRWL 0.28 m/s`, `LNDMC_Z_VEL_MAX 0.20 m/s` (`<= 0.28/1.2`, `1.1*0.20 <= 0.28`,
      vs `0.024 m/s` grounded noise in Flight 3), `MPC_LAND_SPEED 0.6 m/s`, `MPC_Z_V_AUTO_DN 0.8 m/s` (PX4 caps it at `MPC_Z_VEL_MAX_DN`, so it reads `0.6 m/s` since Flight 4),
      `MPC_JERK_AUTO 2.0 m/s^3`, `MPC_ACC_DOWN_MAX 2.0 m/s^2`, `MPC_TILTMAX_LND 10.0 deg`,
      `MPC_LAND_RC_HELP 0`, `COM_DISARM_LAND 0.5 s` (~1.5 s total spin after touchdown with
      `LNDMC_TRIG_TIME 1.0 s`).
    - Post-reboot live check: `health_error_flags 0`, `can_run_mode_flags` bit 18 (`AUTO_LAND`) set,
      `commander mode auto:land` switched cleanly to `Land` without GPS.
  - **PX4 Flight 4 (`sess108/log100.ulg` 75.9 s & `sess108/log101.ulg` 102.3 s, 2026-11-25, 0 dropouts)**:
    - **What worked**: moving smooth (`roll / pitch p95 1.79 / 0.74 deg` in `log101`), 2-stage ceiling
      held cleanly (`p95 1.500 / max 1.540 m` in `log100`, `p95 1.632 / max 1.684 m` in `log101`),
      and **both Auto Soft Landings** were clean (`0.95 -> 0.25 m` in `6.43 s` / `1.25 -> 0.14 m` in
      `7.04 s`, XY drift `0.13-0.15 m`, tilt `<= 2.1 deg`, `0` bounce, auto-disarm `0.51-0.52 s`
      after `landed`).
    - **Why altitude felt hard to balance**: (1) `MAN_DEADZONE 0.10` (`45-55%`) was too narrow for a
      non-centering friction throttle stick — pilot was only inside the altitude-lock band `3.1%` /
      `6.4%` of flight (`log100` / `log101`); whenever inside, `_terrainFollowing` locked `dist_bottom`
      within `0.023-0.031 m`. (2) Onboard `ICM42688P` hover vibration (`11.7 m/s^2`, `+0.115 m/s^2`
      rectified `az` shift vs external `BMI088` `1.01 m/s^2` / `-0.0014 m/s^2`) produces a steady
      `+0.085-0.129 m/s` fake downward `EKF_vz` bias on all 5 flights on `imu[0]` (vs `+0.004 m/s` on
      `imu[1]` BMI088 in `sess105/log101`), shifting open-loop zero-climb down to `~1385 us` (`-0.23`),
      outside the center deadzone.
    - **Gotcha caught live**: tested `EKF2_HGT_REF = 2` (Range sensor) after reboot — PX4 v1.17 calls
      `stopRngTerrFusion()` when `HGT_REF == RANGE`, setting `dist_bottom_valid = False` permanently
      (which would disable both the `1.50 / 1.75 m` ceiling and `MPC_LAND_CRWL`). Reverted immediately
      to `EKF2_HGT_REF = 0` (`dist_bottom_valid: True`, `dist_bottom_sensor_bitfield: 3`,
      `health_error_flags: 0`).
    - **Params applied (`real/params/kakuteh7_px4_flight4_fix.params`, 4/4 verified after reboot)**:
      `EKF2_HGT_REF 0` (kept), `MAN_DEADZONE 0.18` (`41-59%` altitude-lock band),
      `MPC_Z_VEL_MAX_UP 0.7 m/s`, `MPC_Z_VEL_MAX_DN 0.6 m/s`.
    - **PX4 Flight 5 (`sess111/log100.ulg` 104.0 s & `sess111/log101.ulg` 45.9 s, 2026-11-25, 0 dropouts) & fixes applied**:
      - **Two issues found**: (1) `FlightTaskManualAltitudeSmoothVel::_setOutputState()` only checked
        `_terrain_hold` (`MPC_ALT_MODE 2`), overwriting `MPC_ALT_MODE 1`'s rangefinder `_dist_to_ground_lock`
        with drifting baro `z` every tick (`log100 t=28.6-38.9 s`: `-z` flat `1.038->1.070 m` while
        `dist_bottom` drifted `+0.28 m`; `log101 t=25.6-33.0 s`: `dist_bottom` dropped `-0.50 m`).
        (2) Takeoff took `7.0 s` (`2.5 s` at `100%` stick) because `MPC_TKO_RAMP_T 3.0 s` blocked lift
        for `2.55 s` (`-9.81 / 2.5`) and `MPC_Z_VEL_I_ACC 1.0` + `MPC_Z_VEL_MAX_UP 0.7` + `MAN_DEADZONE 0.18`
        slowed thrust buildup to `+0.028/s` against `0.355-0.365` actual hover thrust at `15.8 V`.
      - **Firmware fix (`1,597,020 B` / 87.03% flash, verify 100%, backup
        `real/params/fc_backup/kakuteh7_px4_1170_20261125_2025.params`)**: updated
        `FlightTaskManualAltitudeSmoothVel::_setOutputState()` (and made `_dist_to_ground_lock` protected
        in `FlightTaskManualAltitude.hpp`) to preserve `_terrainFollowing`'s rangefinder setpoint when
        `MPC_ALT_MODE == 1 && PX4_ISFINITE(_dist_to_ground_lock)` while keeping `_smoothing` synced.
      - **Params applied (`real/params/kakuteh7_px4_flight5_fix.params`, 5/5 verified after reboot)**:
        `MPC_TKO_RAMP_T 1.0 s`, `MPC_Z_VEL_MAX_UP 1.0 m/s`, `MPC_Z_VEL_I_ACC 1.5`, `MPC_THR_HOVER 0.365`,
        `MAN_DEADZONE 0.14` (`43-57%` lock band).
      - Post-reboot live check: `health_error_flags 0`, `xy_valid / z_valid / dist_bottom_valid` all
        `True`, `dist_bottom_sensor_bitfield 3`, `vz -0.005 m/s`.
    - **PX4 Flight 6 = Flight 5 fixes flown (`sess113/log100.ulg` 79.7 s air, `sess114/log100.ulg` 53.6 s air, 2026-11-25 evening)**:
      take-off detected 0.8-1.2 s after the stick (rangefinder +5 cm after 3.8 / 1.4 s, was 7.6 / 7.8 s), ceiling held (max 1.47 / 1.61 m), soft land 0.02 m/s, lock hold +0.002 m/s over 37 s.
      Open: `dist_bottom` ran 0.5 m above the rangefinder in sess113 (drone pushed from 0.84 to 0.37 m).
      Analysis and fixes: [kakute-h7-improvements.md](kakute-h7-improvements.md).
    - **2026-11-26 16:07: `EKF2_TERR_NOISE` 5.0 -> 0.5** (`real/params/kakuteh7_px4_flight7_hagl.params`,
      verified after reboot, backup `fc_backup/kakuteh7_px4_1170_20261126_1607.params`): sim-tested
      height-hold fix; firmware unchanged (the `EKF2_OF_TERR` build is not flashed). Not flown yet.

---

### RTH switch SC on AUX1 (applied 2026-12-19 20:17)

`RC_MAP_AUX1 7` (`real/params/kakuteh7_px4_rc_aux1_sc.params`, backup
`fc_backup/kakuteh7_px4_1180_20261219_2017_pre_rc_aux1_sc.params`): RadioMaster Pocket `SC` (ch7, RC7 1000/1500/2000,
not reversed) reaches the Jetson as `manual_control_setpoint.aux1`; `offboard_exec.py` starts RTH on SC up and cancels
on SC leaving up ([rth-precision-land.md](rth-precision-land.md)). PX4 itself uses no AUX1 function here. SC = ch7 is
the Pocket default; checked on the bench 2026-12-19 ~20:30: SC up read `aux1 +1.00` on the Jetson.

## Previous: ArduPilot Firmware (2026-11-23 to 2026-11-25)

Previous USB ID: `/dev/serial/by-id/usb-ArduPilot_KakuteH7_3A001D000251333338333038-if00` (1209:5741).

ArduCopter 4.7.3 (`d9c5097c`) + the flow averaging patch (`FLOW_OPTIONS` bit 1) + `FLOW_QUAL_MIN`
(`flow_mav_average_qualmin.patch`, flashed 2026-11-23 19:25, verify 100 %). After the flash: board
ID 1048, all 1230 old params kept (diff vs `kakuteh7_ap473_20261123_1915.param` shows only the
safety limits applied after that backup, plus the new `FLOW_QUAL_MIN 0`), flow quality 102 on the
bench, compass healthy, CPU load 20 % idle. `FLOW_QUAL_MIN` set to 15 on 2026-11-23 (in `real/params/kakuteh7_safety_indoor.param`). First flight's
in-flight quality was 22-91 (median 46, 1.5 % below 30, 389 logged samples), so a threshold of
about 15-20 drops only junk on that floor; the sim's 50 would drop 72 % of it. Build and flash:
[../real/firmware/ardupilot_kakuteh7/README.md](../real/firmware/ardupilot_kakuteh7/README.md).
It arrived with stock 4.7.3 at the same commit.

## Parameters

- Backup before our flash: `real/params/fc_backup/kakuteh7_ap473_20261123_1229.param` (1230 params).
- Already set when it arrived: `FLOW_TYPE 5`, `RNGFND1_TYPE 10`, `SERIAL4_PROTOCOL 2` and
  `SERIAL6_PROTOCOL 2` (MAVLink), `SCHED_LOOP_RATE 400`, `BATT_MONITOR 0`,
  `SERVO1-4_FUNCTION 34,36,33,35`.
- `FLOW_OPTIONS` 2 and `RNGFND1_POS_Z` +0.04 m were set by the user on 2026-11-23, after the flash.
- Receiver (2026-11-23): BetaFPV ELRS Lite (flat antenna, V1.2). ELRS sends CRSF over a UART,
  which the default R6 timer input (SBUS/PPM) can't read. Set `BRD_ALT_CONFIG` 0 -> 1 (R6/T6
  become USART6), `SERIAL6_PROTOCOL` 2 -> 23 (RC input; serial 6 no longer carries MAVLink),
  `RC_OPTIONS` 32 -> 8224 (adds bit 13, 420 kbaud for ELRS). Wiring: receiver TX -> R6, RX -> T6.
- **Rewired 2026-11-23 (evening): flow and receiver swapped ports.** Flow (MTF-01P) TX -> R6
  (SERIAL6), receiver TX -> R4 / RX -> T4 (SERIAL4), compass on I2C1. Set `SERIAL4_PROTOCOL`
  2 -> 23 and `SERIAL6_PROTOCOL` 23 -> 2 (both bauds 115). Kept `BRD_ALT_CONFIG 1` (R6/T6 must
  stay a UART), `RC_OPTIONS 8224`, and `MAV2_OPTIONS 2` (MAV2 = the second MAVLink port, now
  SERIAL6, so the flow is still forwarded to USB). After the reboot: `OPTICAL_FLOW` quality 90,
  distance 0.227 m, flow sensor healthy; UART6 1 framing error. RC 0 channels with the transmitter
  off (UART4 ~15 bytes, all framing errors, the same as the unlinked case below). After pairing
  (boot 37): 16 channels, RC healthy, UART4 ~55-65 kB/s. Compass found after the user fixed the
  wiring (boot 38): `COMPASS_DEV_ID 1453057` (QMC5883P, 0x2C), healthy, field 768 mG on the desk
  (local field ~450 mG expected: desk interference or stale calibration; recalibrate away from
  metal). Before that fix it was **not detected**: `COMPASS_DEV_ID 0`, mag 0/0/0 (it was the
  QMC5883P at I2C 0x2C, `COMPASS_PRIO1_ID 1453057`); check SDA/SCL, GND and its 5 V supply, then
  reboot (compasses are probed only at boot). The SD card also reported
  `Failed to create log directory /APM/LOGS : ENOSPC`. That was not a full card: in
  `AP_Filesystem_FATFS.cpp` ENOSPC stands for FatFS `FR_NOT_ENABLED` (volume not mounted). Later
  boots mounted it; the card then held one log (see "Logging" below).

### Safety limits (indoor, applied 2026-11-23)

File: `real/params/kakuteh7_safety_indoor.param` (each value's reason is in the file). Backup
taken just before: `real/params/fc_backup/kakuteh7_ap473_20261123_1915.param`. All 11 values
read back equal.

| Limit | Params | How it acts |
|---|---|---|
| Height 1.8 m | `FENCE_ENABLE 1`, `FENCE_TYPE 1` (max altitude only), `FENCE_ALT_MAX 1.8`, `FENCE_MARGIN 0.3`, `FENCE_ACTION 2` (Land) | AltHold/Loiter stop climbing at 1.5 m (`AVOID_ENABLE 3`). Above 1.8 m (e.g. Stabilize), the FC switches to Land. Pre-arm refuses if the height already reads over 1.8 m |
| Height reference | `FENCE_ALT_MAX_TP 2` (above EKF origin) | There's no GPS, so home is never set. In the home frame (1) the fence would use raw baro, which read -2.5 m after the first flight. **Wrong assumption, found in the evening flight:** with `EK3_SRC1_POSZ 1` the EKF height is baro in manual modes, so the fence missed 2.29 m. See "Evening flights" |
| Speed 1 m/s | `LOIT_SPEED_MS 1`, `PILOT_SPD_UP 1` (descent uses the same, `PILOT_SPD_DN 0`) | Loiter only, plus the climb rate in AltHold/Loiter. Stabilize and AltHold have no horizontal speed limit |
| Lean angle | `ATC_ANGLE_MAX` 30 -> 20 deg | the only cap on speed in Stabilize/AltHold |
| Yaw | `PILOT_Y_RATE` 202.5 -> 90 deg/s | |
| RTL height | `RTL_ALT_M` 15 -> 1 m | RTL needs a home, so failsafes land; this only matters if a home ever exists |

Already in place: radio failsafe Land (`FS_THR_ENABLE 3`), EKF failsafe Land, battery low and
critical Land, crash check, vibration failsafe, SD switch = motor e-stop. Pre-arm after
applying: fence healthy, no fence complaint. It still failed on `Logging failed` (SD card not
mounted on that boot), `Motors Emergency Stopped` (SD switch) and `Radio failsafe on` (transmitter off).

### Evening flights (2026-11-23, SD logs 1-4)

The SD card came out with a damaged FAT (kernel: `invalid access to FAT (entry 0x00101083)`,
would not mount). Imaged it with `dd` to `~/Documents/log_bay/sd_20261123_2000.img` and pulled
the logs out with a small FAT reader; all four log files had intact cluster chains. Copies:
`~/Documents/log_bay/kakute_20261123_eve/`. All flights had the safety limits, `FLOW_QUAL_MIN 15`
and lean logging on.

| Log | What | Result |
|---|---|---|
| 1 | Stabilize, armed 12.0-25.0 s, on the ground | then a trim (level) calibration |
| 2 | Stabilize, armed 12.6-32.9 s | climbed to 1.27 m (rangefinder), SD switch (motor e-stop) at 27.9 s, dropped, impact 43.9 m/s/s (4.5 g) at 27.94 s, stayed upright (attitude never above 30 deg). After the impact the rangefinder sent **no data** until a reboot (`PreArm: Rangefinder 1: No Data`), and the EKF height ran to -9.3 m |
| 3 | Loiter, armed 13.3-209.0 s | rangefinder max **2.29 m** (p95 2.20), EKF height max 1.51 m: **the 1.8 m fence never fired.** Horizontal speed p95 0.51, max 1.17 m/s. Flow quality 28-100 (median 49), none below 15. Battery 15.49 -> 15.09 V, 10.4 A mean. VIBE 4.8/8.5/2.2, 8 clips. **0 dropped log messages** (lean logging works armed) |

**Why the fence missed:** the EKF height followed the baro, not the rangefinder. Across log 3
the EKF height read 0.6-0.7 m below the rangefinder, and down to -1.41 m on the ground after
landing. The EKF absorbed the difference as a moving floor (`XKF5.TOfs` 0.36 -> 1.5 m).
`EK3_RNG_USE_HGT 70` only switches to the rangefinder while the terrain is "stable", and Copter
sets that only during auto takeoff and landing (`ArduCopter/baro_ground_effect.cpp:82`), never
in Stabilize/AltHold/Loiter. A fence on EKF height therefore needs `EK3_SRC1_POSZ 2`
(rangefinder). Then the EKF height = tilt-corrected range minus the ground clearance
(`RNGFND1_GNDCLR`, 0.1 now; the sensor reads 0.22-0.34 m on the ground), with a fallback to
baro only when range data stops.

### Logging within the SD card's speed (applied 2026-11-23)

The card writes at most ~79-81 kB/s (SPI). Measured disarmed over MAVFTP (file growth over 30-35 s,
dropped messages = `SYS_STATUS.errors_count3`):

| Settings | Write rate | Dropped log messages |
|---|---|---|
| before (`LOG_BITMASK 966655`, `INS_RAW_LOG_OPT 9`, `LOG_REPLAY 1`, no rate cap) | 79.0 kB/s (card limit) | 8099 in 35 s (~230/s) |
| `real/params/kakuteh7_log_tune1.param` (`LOG_BITMASK 180223`, `INS_RAW_LOG_OPT 0`, `LOG_FILE_RATEMAX 50`, `LOG_REPLAY 0`, `INS_LOG_BAT_OPT 5`), after reboot | 42.9 kB/s | 0 in 34 s |

The downloaded 66 s disarmed log has ATT/RATE/PIDR/P/Y/A at a steady 50 Hz, batch-sampler
ISBD at 50 Hz (raw gyro for the notch FFT), IMU 25 Hz, EKF (XKF1-5) 24.6 Hz, OF 18 Hz (flow
averaged over ~53 ms windows), RFND 20 Hz. Armed adds CTUN/PSC*/RCIN/RCOU at lower rates; not
measured yet. The file's old `LOIT_SPEED_MS 3` line was removed before applying (it would undo
the 1 m/s limit). `LOG_REPLAY 1` is off; turn it back on only with `INS_LOG_BAT_MASK 0`.

### Flight readiness (checked 2026-11-23, props off, USB power): NOT ready

Applied later on 2026-11-23: `real/params/kakuteh7_flow_flight.param` (two passes, reboot between;
all 33 read back equal). Afterwards the EKF reported `POS_HORIZ_REL` (flow fused, no const-pos mode),
USB got only the requested 50 Hz flow (it was 150 Hz), and the battery read 14.42 V / 0.37 A on a
4S pack. `BATT_VOLT_MULT` was then calibrated to 11.24 against a meter (FC 15.10 V at 10.1 vs
meter 16.80 V; an earlier pair 14.42 / 16.08 V gives 11.26): the README's 10.1 reads ~10 % low. 4S thresholds set: low 14.0 V, critical 13.2 V, arm
above 15.2 V. Still open from the table: BEC under load, tuning (RC, ESC protocol, motor test and flow sign test done 2026-11-23).


| Item | State | Needed |
|---|---|---|
| RC input (done) | ELRS RX on SERIAL6 (see Parameters), RadioMaster Pocket. Unlinked: 0 channels, SERIAL6 got 18 bytes in ~60 s, all framing errors (an ELRS RX sends nothing until linked). Linked: `ELRS: Link rate 250Hz`, 16 channels, RC healthy. RC calibrated (RC1-4 988-2011, RC5-9 999-2000). Switch test 2026-11-23: SB = ch6 (up 2000, mid 1503, down 999), SD = ch8 (up 999, down 2000), ch5 (ELRS arm channel) stays 2000 | - |
| EKF3 sources (fixed) | SRC1 = GPS (POSXY/VELXY/VELZ 3, POSZ 1 baro), no GPS port, so the EKF sits in const-pos mode and the flow isn't fused | flow in SRC1: `POSXY 0, VELXY 5, VELZ 0`, POSZ baro or rangefinder |
| Flight modes + motor stop (done) | `FLTMODE_CH 6` = SB: up Stabilize, middle AltHold (both without flow), down Loiter (flow); `FLTMODE1-6` 5,5,2,2,0,0. `RC6_OPTION` 90 -> 0 (its high position picked EKF source set 3, no horizontal source). `RC8_OPTION 31` = SD down: motor emergency stop. Live check 2026-11-23: SB 999 -> Loiter, 2000 -> Stabilize; SD down -> `RC8: MotorEStop HIGH` + `PreArm: Motors Emergency Stopped`, up -> LOW. AltHold (1503) not seen live: SB passed the middle in under 0.4 s | hold SB in the middle a few seconds to see AltHold |
| Battery (fixed: monitor + 4S thresholds) | `BATT_MONITOR 0`: no voltage, no battery failsafe | `BATT_MONITOR 4` (hwdef pins 10/11, scale 11.0 / 59.5 A/V; check against a meter) + failsafe |
| Flow setup (orientation checked) | `FLOW_ORIENT_YAW 0` is right: props-off tilt test 2026-11-23 (below). `FLOW_POS` x -0.12, y 0, z +0.04 m. `FXSCALER/FYSCALER` 0 | scalers from a first AltHold hover log |
| Motors (done) | BLHeli_S / Bluejay ESCs, `MOT_PWM_TYPE` 0 -> 5 (DShot300), `SERVO_BLH_AUTO 1`; battery cycled so the ESCs pick up DShot. Outputs 1-4 = motors 2,4,1,3. Props-off motor test 2026-11-23, 8 % for 3 s each: A front-right CCW, B rear-right CW, C rear-left CCW, D front-left CW, all correct | - |
| Flow forwarding (fixed) | MAV2 (SERIAL4) forwards the 100 Hz flow to USB (SERIAL6 is RC input since 2026-11-23) | `MAV2_OPTIONS 2`, as on the MicoAir |
| Tuning | default rate PIDs (0.135), `INS_GYRO_FILTER 20`, `INS_HNTCH_ENABLE 0`. First flight 2026-11-23 (below): hover thrust learned 0.187, log too sparse for a notch | lean logging (`real/params/kakuteh7_log_tune1.param`), 2 min hover log, notch from the batch FFT, then autotune |
| Logging for the PC (done) | `LOG_BITMASK 966655` (+ATTITUDE_FAST, IMU_FAST, IMU_RAW), `INS_RAW_LOG_OPT 9` (main gyro pre + post filter), `LOG_REPLAY 1`, `LOG_DISARMED 3` (logs from boot for EKF Replay, deletes logs that never armed at the next boot), `LOG_FILE_DSRMROT 1` (one file per flight). SD card OK 2026-11-23: 7 logs, 81 kB/s (~4.9 MB/min) disarmed. No ESC RPM (no bidirectional DShot on this board) | first flight: 1.7 M dropped messages, the card writes only ~81 kB/s. Fix: `real/params/kakuteh7_log_tune1.param` |

OK: accel calibrated (scales 1.0017-1.0030), external compass calibrated (`COMPASS_ORIENT 12`),
level 1.1 deg roll / -0.7 deg pitch at rest, vibration 0.01-0.03 m/s/s and 0 clipping at rest,
`FS_THR_ENABLE 1`, `FS_EKF_ACTION 1`, `ARMING_SKIPCHK 0`, flow quality 93-102, rangefinder 0.22-0.25 m
on the bench.
- The flow sensor is on UART4 (SERIAL4): 2156 B/s in, 0 errors. Flow and distance arrive at
  100 Hz. The FC forwards them on USB, and with a 50 Hz stream requested that adds up to 150 Hz
  there.

### Flow orientation test (2026-11-23, props off, hand-held 0.3-1.4 m over the floor)

Mounting: MTF-01P 12 cm behind the FC, its board arrow pointing to the tail, the PMW3901 nearer
the FC than the ToF. The arrow suggested 180 deg, but the test says `FLOW_ORIENT_YAW 0`: with the
sensor fixed to the frame, a pure rotation makes the flow rate equal the body rate (same sign,
ratio ~1). A 180 deg error would make both ratios negative; a 90 deg one would cross the axes.
Measured from the FC's `OPTICAL_FLOW` at 50 Hz (flow_rate vs flow_rate - flow_comp_m), 12 s each:

| Phase | Gyro peak | flowY vs bodyY | flowX vs bodyX | Cross terms |
|---|---|---|---|---|
| Pitch | 2.32 rad/s | corr +0.98, ratio +0.97 | corr +0.69, ratio +1.02 | corr -0.30 to -0.19 |
| Roll (weak, mostly lifted) | 0.30 rad/s | corr +0.57, ratio +1.21 | corr +0.42, ratio +1.67 | corr -0.14 to -0.02 |

A first try with the drone left on the floor (gyro peak 0.004 rad/s) gave nothing. The ratios
near 1.0 in the pitch phase also say the default scale is within ~3 %; check against a hover log.

## First flight (2026-11-23, SD log 00000008.BIN)

Copies of the SD card: `~/Documents/log_bay/kakute_20261123/` (logs 1-8; 8 is the flight, 7 a
disarmed boot before it). Loiter the whole time (SB down), armed at 14.1 s, about 1.2 m over the
floor by the rangefinder, landed by hand and stopped with SD (motor e-stop) at 163.3 s, disarmed
168.3 s. The "Radio Failsafe - Disarming" at 191.7 s came after the disarm (transmitter off).

| Item | Result |
|---|---|
| Logging | **Broken.** The SD card (SPI1, 25 MHz) wrote a flat 73-85 kB/s in every DSF; demand was ~400 kB/s (raw gyro + accel 1.9 kHz, ATT_FAST 400 Hz, EKF replay). 1,705,871 messages dropped, free buffer at 0 the whole time. RATE/PID arrived at 57 Hz in 3-sample bursts, CTUN had 5 s holes, the batch sampler wrote nothing. No notch frequency or rate-loop verdict is possible from this log |
| Hover | MOT_THST_HOVER learned 0.187 (saved at disarm); ThO 0.17 mean. Motors 1340-1430 us of 1000-2000 |
| Motor balance | CCW motors (1 front-right, 2 rear-left) 1422 us mean, CW (3, 4) 1352 us: a constant ~7 % yaw demand, yaw I-term +0.058, yaw output up to 0.37. Left/right and front/back within 40 us. Check for twisted motor mounts or a mismatched prop |
| Vibration | VIBE X/Y/Z 4.2 / 6.1 / 3.2 m/s/s mean, Y max 10.7, 0 clipping. Acceptable (< 15); Y is the worst axis |
| Loiter | position error 0.09 m (N) / 0.07 m (E) rms, velocity error 0.22 / 0.14 m/s rms, 2.5 m/s peak. Height by rangefinder surface tracking (DSAlt) |
| Flow | quality median 45 (5-95 %: 36-59) in flight vs 85-96 on the bench. Rotation ratio flow/body X 1.02-1.05, Y 1.09 on the 8-9 samples above 1 rad/s: too few to set `FLOW_FxSCALER`, left at 0 |
| Baro | EKF height (baro) read -2.5 m on the ground after landing (prop wash); the rangefinder kept Loiter height right |
| Battery | 16.55 -> 15.77 V, 10.1 A mean (15.3 A max), 412 mAh in 149 s, internal resistance 0.024 ohm |
| Board under load | no reboot, MCU 3.3 V rail 3.377-3.393 V, CPU load 24.6 %, max loop time 2.56 ms, 0 long loops. The seller's "unstable under load" didn't show at 10-15 A |

**Disarmed loop stalls (log 7).** Twice, at 26.7 s and 57.4 s, the main loop stopped for 236 ms and
187 ms (PM MaxT 235808 / 186740 us), 30.7 s apart and ~4 s before the 30 s `STAT_RUNTIME`
saves. Most likely the flash sector erase for parameter storage: it halts the whole MCU and
ArduPilot only allows it disarmed (`Storage::_flash_erase_ok`). Not proven. The EKF then got 2.30 m/s of delta-velocity labelled as 25 ms
(EKF replay frame RISI) and its vertical velocity jumped to -3.8 m/s; the height ran up to +8-10 m
with the drone on the bench and the baro was rejected (height test ratio 2.1). In flight (log 8)
there were no stalls (IMU dt never above 6 ms). Rule: before arming, check the HUD altitude is
near 0; if not, power-cycle.

## Health check (USB power only, 2026-11-23)

`python3 real/laptop/fc_health.py --stress --threads`

| | stock 4.7.3 | 4.7.3 + flow avg |
|---|---|---|
| CPU load, idle | 16.3 % | 16.0 % |
| CPU load, ~2000 msgs/s telemetry | 19.9 % (max 20.3 %) | 19.0 % (max 20.3 %) |
| SYS_STATUS errors_count1-4 | 0 | 0 |
| Thread stacks | max ArduCopter 4064 / 7168 B | - |

- **The BEC cannot be checked from the FC.** The KakuteH7 hwdef has no 5 V sense pin, so
  POWER_STATUS Vcc reads 0. MCU_STATUS isn't sent, and battery sensing is off (`BATT_MONITOR 0`).
  CPU load also barely changes the BEC's current: the MCU draws well under 1 W, and the BEC's load
  is the receiver, VTX, camera and flow sensor. To test it: battery in, props off, a meter on the
  5 V and 9 V pads, peripherals on, motors spun up. Watch for USB re-enumeration or reboots
  (`journalctl -k | grep KakuteH7`; `STAT_BOOTCNT` going up).
- Two programs on the port (Mission Planner + a script) drop the link with "device reports
  readiness to read but returned no data". That's not the board: the kernel log showed no USB
  disconnect.

## Yaw in place (2026-12-11)

The drone wanders in a yaw turn for two reasons: a hover trim fixed to the airframe that PX4 holds in a world-frame
integrator, and VIO dropping above `~15-20 deg/s`. Both fixes are on the drone since 2026-12-12 and first flew in log142
the same day (spins at 18-20 deg/s; in-flight lidar map mostly failed above ~1.2 m in that room; journal
`2026-12_kakute-h7-px4.md` "log142"):
- Firmware param `MPC_XY_I_HDG` (`real/firmware/px4_kakuteh7/mpc_xy_i_hdg_v1.18.0.patch`). SITL halves the wander at
  `60-90 deg/s`. Flashed 2026-12-12 (`..._bdshotfd_ihdg_gcc10_20261211.px4`, verify 100 %, 25.9 s; `reboot -b` first,
  the uploader alone timed out). All 988 params kept; `MPC_XY_I_HDG 1` set from `real/params/kakuteh7_px4_xy_i_hdg.params`,
  saved, read back after a reboot; accel 6953225 / gyro 2490402 selected. Backup
  `fc_backup/kakuteh7_px4_1180_20261212_1325_pre_ihdg_flash.params`. `ver all` still says "Build datetime Dec 8 17:43"
  because `ver` was not recompiled in the incremental build; `MPC_XY_I_HDG` existing is the check. This image also
  carries the never-flown 3-motor allocator change and the BDShot stall detector; both run only with `FT_3MOT_EN 1`
  (and BDShot for the detector), and `FT_3MOT_EN` is 0. Set `MPC_XY_I_HDG 0` outdoors in wind.
- `pos_supervisor.py --self-map`: the lidar map is built in flight when none is picked (`docs/vio-px4.md`).

Keep `MPC_MAN_Y_MAX 20`; raise it only once the 20 deg/s spins hold with both (journal 2026-12-11). `MPC_YAWRAUTO_MAX` is `60 deg/s`, so offboard / RL yaw can out-spin
VIO.

