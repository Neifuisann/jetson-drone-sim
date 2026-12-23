# Kakute H7 v1.5 FC

Holybro Kakute H7 v1.5, bought second-hand. The seller reported "instability under load". Since
2026-11-23 it is the FC in use. **Switched to PX4 v1.17.0 on 2026-11-25, to PX4 v1.18.0 on 2026-12-08** (USB
`/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00`; bootloader remains ArduPilot's
`usb-ArduPilot_KakuteH7-BL_3A001D000251333338333038-if00`, board ID 1048, 1,703,936 B app cap).
The image on the FC now and what it contains: [../real/firmware/px4_kakuteh7/README.md](../real/firmware/px4_kakuteh7/README.md);
the move to v1.18 and its param changes: [px4-v1.18-migration.md](px4-v1.18-migration.md). Bring-up, the v1.17 and ArduPilot flights, the Bluejay ESC and
every older param change: [journal/2026-11_kakute-h7-bring-up.md](journal/2026-11_kakute-h7-bring-up.md).

## On the FC now

Read from the full dump of 2026-12-23 16:11 (`real/params/fc_backup/kakuteh7_px4_1180_20261223_before_clock.params`) plus the one file applied after it
(`kakuteh7_px4_log_clock.params`). Look a value up in the newest dump, not in an older text: `grep -w CP_DIST real/params/fc_backup/<newest>.params`.

| What | Values |
|---|---|
| Motors | `PWM_MAIN_TIM0/1 -7` (BDShot300), `DSHOT_BIDIR_EDT 1`, `FT_3MOT_EN 0` |
| Gyro filters | `IMU_GYRO_DNF_EN 3`, `IMU_GYRO_FFT_EN 1`, static notch `IMU_GYRO_NF0_FRQ 40.5` / `BW 10` Hz, `IMU_GYRO_CUTOFF 30`, `IMU_DGYRO_CUTOFF 15` Hz, `IMU_GYRO_RATEMAX 800` Hz |
| Rate loop | pitch P 0.115 / D 0.0024, roll P 0.14 / D 0.0028 |
| Moving | `MPC_VEL_MANUAL` and `MPC_XY_VEL_MAX` 1.0 m/s, `MPC_ACC_HOR 0.9`, `MPC_JERK_MAX 4.5`, `MPC_JERK_AUTO 8`, `MPC_MAN_Y_MAX 45` deg/s, `MPC_MAN_Y_TAU 0.25` s, `MPC_XY_I_HDG 1` |
| Take-off, landing | `MPC_TKO_SPEED 0.7` m/s, `MPC_TKO_XY_LOCK 1`, `MPC_LAND_SPEED 0.3` m/s, `MPC_THR_HOVER 0.45` |
| Position | `EKF2_EV_CTRL 13`, `EKF2_OF_CTRL 1` (`N_MIN 0.30`, `N_MAX 0.50`, `GATE 1.5`, `DELAY 20` ms), `EKF2_HGT_REF 2` (rangefinder), `EKF2_RNG_CTRL 2`, `EKF2_BARO_CTRL 1`, `EKF2_MAG_TYPE 5` (no compass) |
| Limits | `CP_DIST 1.2` m, `CP_GUIDE_ANG 0`, `GF_MAX_VER_DIST 1.5` m, `GF_MAX_HOR_DIST 0` (off), `GF_ACTION 5` |
| Battery | `BAT1_CAPACITY 3300` mAh, `BAT1_A_PER_V 84`, `BAT1_I_FILT 0.5` s, `BAT_LOW/CRIT/EMERGEN_THR` 0.15 / 0.07 / 0.03 |
| Switches | `COM_FLTMODE1..6` = 11, 1, 2, 2, 10, 10; `RC_MAP_AUX1 7` (SC = RTH) |
| IMUs | `SENS_IMU_MODE 1`: BMI088 accel (I2C1, `-R 2`) for the EKF, ICM42688P gyro for the rate loop. `param save` cannot keep it: `/fs/microsd/etc/config.txt` sets it |
| Logs, clock | `SDLOG_MODE 1`, `UXRCE_DDS_SYNCC 1`, `SDLOG_UTC_OFFSET 420` min |
| USB | `CBRK_USB_CHK 197848`: a USB cable does **not** block arming. Props off while it is plugged in |

| Port | What |
|---|---|
| TEL1 (T1/R1) | uXRCE-DDS to the Jetson, 921600 baud, `UXRCE_DDS_CFG 101`, `UXRCE_DDS_PTCFG 1` (needed, see [vio-px4.md](vio-px4.md)) |
| TEL3 (T3/R3) | GPS, `GPS_1_CONFIG 103`. There is no serial console any more: use `px4_params.py shell` |
| UART4 | ELRS receiver |
| USART6 | PB04 flow + rangefinder, own BAMU driver (`SENS_PB04_CFG 300`, `SENS_FLOW_ROT 0`, `SENS_FLOW_SCALE 0.90`, `PB04_CONF_MIN 50`), 0.20 m behind the FC (`EKF2_OF_POS_X -0.20`) |
| I2C1 | BMI088 (0x19, 0x69), QMC5883P compass (0x2c, not fused), baro (0x76) |
| USB-C | laptop: `real/laptop/px4_params.py dump`, `get`, `apply`, `shell`, `reboot`; QGC closed |

A QGC accel calibration resets `CAL_ACC1_XOFF`: work it out again after one (bring-up journal, "IMU split").

## ESCs: MicoAir 70A 4-in-1, AM32 2.22 (patched), BDShot300 + EDT (since 2026-12-15)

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

## RTH switch SC on AUX1 (applied 2026-12-19 20:17)

`RC_MAP_AUX1 7` (`real/params/kakuteh7_px4_rc_aux1_sc.params`, backup
`fc_backup/kakuteh7_px4_1180_20261219_2017_pre_rc_aux1_sc.params`): RadioMaster Pocket `SC` (ch7, RC7 1000/1500/2000,
not reversed) reaches the Jetson as `manual_control_setpoint.aux1`; `offboard_exec.py` starts RTH on SC up and cancels
on SC leaving up ([rth-precision-land.md](rth-precision-land.md)). PX4 itself uses no AUX1 function here. SC = ch7 is
the Pocket default; checked on the bench 2026-12-19 ~20:30: SC up read `aux1 +1.00` on the Jetson.

## Date on the logs (applied 2026-12-23 19:14 Jetson time, checked after a reboot)

`UXRCE_DDS_SYNCC 1`, `SDLOG_UTC_OFFSET 420` (`real/params/kakuteh7_px4_log_clock.params`, backup
`fc_backup/kakuteh7_px4_1180_20261223_before_clock.params`): PX4 takes its date from the Jetson when it is more than 5 s off, checked once a second.
Checked on USB: `date` on the FC read 2026-12-09 12:14:49, the Jetson's (wrong) time at that moment. Message timestamps do not change.
Logs now go to `/fs/microsd/log/<date>/<time>.ulg` in local time. The first log after a boot still goes to `sessNNN`.
`python3 real/laptop/fc_logs.py` (= the console's **Download FC log**) fetches every new log of both kinds and says which flight it is.

## Receiver bytes lost (found and fixed 2026-12-23, flown in flight #16)

Now: the fix is on the FC and the Pocket sends at 250 Hz. In the four logs of flight #16 (5,236 logged `input_rc` samples) no sample has two or more
channels jump away for one sample only; the logs of flight #14 had 3 in 759 (`sess265_log101`) and those of flight #15 had 1 in 573 (`16_48_33`). The 99th
percentile of the time between samples (200 ms wanted) went from 304-310 ms (#14) to 205-208 ms (#15 and #16). Either change alone would do this; the logs do
not tell them apart. `rc_input status` after the flash has not been read. The rest of this section is how it was found.

`rc_input` reads the receiver once every 4 ms, 37 bytes at most, so 9,250 B/s. An ELRS link at 500 Hz sends about 13,000 B/s. The 600-byte UART queue
then stays full, bytes are dropped, and the start of one channel frame gets joined to the next. The 8-bit CRC passes 1 in 256 of those, so wrong stick,
switch and kill values reach PX4.

| Evidence | |
|---|---|
| `rc_input status` after flight #14 | 185,520 B in 1,061 accepted frames, about 20 s: about 9,270 B/s, the read limit |
| Time between logged `input_rc` samples, log17 and before (2026-12-16) | 96-100 % on time (200 ms) |
| The same, log19 and every log since | 65-71 % on time |
| Bad frames in the logs (about 1 frame in 20 is logged) | 0-8 per flight since 2026-12-16; run 2 of flight #14 had 3 |
| Decoded bytes of a bad frame | 6 payload bytes, then `C8 18 16` (the next frame's header) and its payload; CRC valid |
| Real parser on the laptop, 500 Hz | 30 % of the bytes dropped, 0.8 % of the published frames wrong |
| The same at 250 Hz, or at 500 Hz with the fix | 0 dropped, 0 wrong |

What it did: SC read "down" for 8 ms during the RTH landing of run 2 and cancelled it; the next RTH ended with "Pilot took over using sticks" with the
sticks at rest. The kill channel read "on" in one frame. PX4 needs two equal readings in a row for the kill and mode switches, but not for sticks or AUX1.

- **Without flashing:** set the ELRS packet rate on the Pocket to 250 Hz (done 2026-12-23). The rate in use since 2026-12-16 is not in any log: 500 Hz is inferred from the bytes.
- **Fix:** `real/firmware/px4_kakuteh7/crsf_rx_overrun_v1.18.0.patch`: reads up to 256 bytes each time, and rejects a frame that holds another frame's header.
- **On the FC since 2026-12-23 17:55:** `px4_v1.18.0_kakuteh7_port12_crsf_rx_fix_only_gcc10_20261223.px4` (1,629,388 B, 88.79 % of the flash): the 10 Hz telemetry
  that is believed to be on the FC (commit `9a3473d`) plus only this fix. `..._crsf_rx_fix_gcc10_20261223.px4` also holds the 20 Hz telemetry scheduler, which was never flown.
- **Jetson side:** SC needs 0.15 s in its new position. Replay of the last 18 flight logs: 2 false starts and 2 false cancels gone, every real one kept.
- **Check:** `rc_input status` twice, 10 s apart, Pocket on. The accepted frames ("publish interval" events) should grow by about 250 per second (or the link rate if lower).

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

`MPC_MAN_Y_MAX` was 20 deg/s then and is 45 since 2026-12-19 (`kakuteh7_px4_brake_yaw45.params`). `MPC_YAWRAUTO_MAX` is `60 deg/s`, so offboard / RL yaw can out-spin
VIO.

