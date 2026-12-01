# Kakute H7 on PX4, December 2026

## 2026-12-01: PB04 flow + ToF module (PAA3905E1 + dTOF) brought up on USART6

Module: 八目科技 PB04 (spec `PB04 规格书 V1.1.5`; bought for 80 CNY, ~350k VND, per the user), PAA3905E1 flow (42 deg FOV, 126 fps at 60 lux),
single-point dTOF 0.02-6 m, UART 115200, 3.7-5.5 V. It ships in its own BAMU protocol
(18-byte frames `0xFE 0x0E ... 0x55`), which PX4 cannot read. The protocol is changed by sending
`<Agreement:N>` (0 BAMU, 1 MAVLink APM, 2 MAVLink PX4, 3 MSP v2), and the module saves it through
power cycles. `<Angle:0|90|180|270>` rotates its output.

How it was switched, from the laptop over the FC's MAVLink shell (no USB-UART adapter, port stays
wired to the FC):

    echo "<Agreement:2>" > /dev/ttyS4     # USART6 = MAV_1 (MAV_1_CONFIG 300) at 115200

Send it while PX4's MAVLink instance still has the port open. With the instance stopped first
(`mavlink stop -d /dev/ttyS4`) the module ignored it, probably because the port reopened at another baud.
Correction (user, later the same day): the PB04 is fed from the FC's 5 V rail, which USB powers too, so
no battery is needed on the bench. In the first check the port only heard the FC's own TX echoed back
(`sysid 1 compid 1`, ~37 B/s) for another reason (likely not plugged in yet).

Result: `mavlink status` on ttyS4 shows sysid 0 / compid 158, 4.1 kB/s, 0 % loss.
`sensor_optical_flow` 50 Hz (integration 20 000 us), quality 245 (module gives only 0 or 245),
distance 0.182 m on the desk; `distance_sensor` min 0.02 / max 5.00 m, orientation 25 (down),
reading 0.18 m.

Trap: the spec says the flow message's integrated gyro is NaN, but the module sends **0.0**.
PX4 then sets `delta_angle_available` true with [0, 0, 0] (mavlink_receiver only checks
`isAllFinite()`), so with `EKF2_OF_GYR_SRC 0` (auto, current) EKF2 compensates flow with a zero
gyro: any tilt or yaw reads as velocity. Fixes: `EKF2_OF_GYR_SRC 1` (EKF uses its own gyro; no flash),
or a firmware change treating an all-zero gyro as missing. `real/laptop/px4_flow_rot_check.py`
compares `pixel_flow` against the streamed `delta_angle`, so it cannot find `SENS_FLOW_ROT` for
this module until it takes the FC gyro from another stream.

Params still fitted to the MTF-01P (not changed): `SENS_FLOW_ROT 4`, `SENS_FLOW_SCALE 0.90`,
`EKF2_OF_DELAY 100 ms`, `EKF2_MIN_RNG 0.25 m` (MTF-01P ground reading; the PB04 read 0.18 m on
the desk; re-measure on the legs).

## 2026-12-01: iFlight BLITZ M10 GPS + compass

Compass: I2C1 now has 0x0D (QMC5883L, type 0x08, `CAL_MAG1_ID 527625`, the BLITZ M10's) next to the
old 0x2C (QMC5883P, `CAL_MAG0_ID 994313`); both publish `sensor_mag`, both `PRIO 75`, `ROT 0`.
`EKF2_MAG_TYPE 5` (no mag fusion, indoor setting since 2026-11-25) is unchanged.

GPS: wired to USART3 (ArduPilot `SERIAL3`, pads R3/T3). In the PX4 Kakute H7 build that port is
the NuttX serial console (`CONFIG_USART3_SERIAL_CONSOLE=y`, `/dev/ttyS2`), so no GPS driver can use it
(`gps status`: not running, `GPS_1_CONFIG 0`, `SYS_HAS_GPS 0`, `EKF2_GPS_CTRL 0`). Port map with
`SERIAL_DISABLE_REORDERING=y`: USART1 = ttyS0 = TEL1 (free), USART2 = ttyS1 = TEL2 (free),
USART3 = ttyS2 = console, UART4 = ttyS3 = "GPS1" name but used by the ELRS receiver
(`RC_PORT_CONFIG 201`), USART6 = ttyS4 = "RC" name but used by the flow module (`MAV_1_CONFIG 300`),
UART7 = ttyS5. Fix: move the GPS to TEL1 or TEL2 pads and set `GPS_1_CONFIG` 101 / 102, or rebuild
the firmware with the console off USART3.

Compass check, FC on the desk on USB, 40 samples each (`sensor_mag`, raw sensor frame):
0x0D (BLITZ, QMC5883L) [0.498, 0.037, -0.224] G, |B| 0.547 G, noise 1.6-2.0 mG per axis;
0x2C (old QMC5883P) [0.341, 0.188, -0.434] G, |B| 0.583 G, noise 9.0-16.5 mG. Only one
`vehicle_magnetometer` is published (0x2C, calibration offsets ~0.02 G, i.e. close to uncalibrated):
dip -48.7 deg. In Vietnam the field points down (dip ~+20 to +30 deg, |B| ~0.42-0.45 G), so both
chips read z the wrong way round with `ROT 0` and too strong: they need a calibration (with
`SENS_MAG_AUTOROT 1` to find the rotation) before any heading is trusted.

UART2 on the v1.5 goes to the onboard ESP32-C3 Bluetooth MCU, so its pads cannot be shared with a
GPS. UART1 (T1, R1) is on the 6-pin JST-SH HD connector (9V, G, T1, R1, G, R6); that connector
has no 5 V, so the GPS takes 5 V and GND from a 5 V pad.

Prepared `real/params/kakuteh7_px4_pb04_gps.params` (OF_GYR_SRC 1, OF/RNG_POS_X -0.20 (pod 20 cm behind the FC, 4 cm below), CAL_MAG0_PRIO 0,
GPS_1_CONFIG 101), not applied.

## 2026-12-01 17:45: params applied, rock test

Backup `real/params/fc_backup/kakuteh7_px4_1170_20261201_1745.params` (916 params), then
`kakuteh7_px4_pb04_gps.params` applied 5/5 and read back after a reboot (927 params used after it:
the GPS driver started on TELEM1).

`px4_flow_rot_check.py` now falls back to the FC's `ATTITUDE` body rates (200 Hz, averaged over each
20 ms flow window on FC time) when the flow message's gyro is 0 or NaN. Rock test, 35 s by hand
with spoken cues, 1708 samples (all with FC rates), quality 245 throughout, distance median 0.18 m
(near the ground, not the 0.3-1 m asked), 335 samples above 0.3 rad/s:

| SENS_FLOW_ROT | rms (rad/s) | gain x | gain y |
|---|---|---|---|
| 4 (current) | 1.100 | +1.09 | +1.48 |
| 8 | 1.594 | -1.09 | +1.48 |
| 12 | 1.915 | +1.09 | -1.48 |
| 0 | 2.236 | -1.09 | -1.48 |
| 2 / 6 / 10 / 14 | 1.68-1.85 | +-0.36 | +-0.10 |

ROT 4 kept: it is the only one with both signs right. The rms (1.10 vs 0.46 rad/s for the MTF-01P on
2026-11-28) and the 1.48 y gain come from translation at 0.18 m (the pod moves when rocked about the
legs), so this run says nothing about `SENS_FLOW_SCALE`; take that from a hover log.

`EKF2_MIN_RNG` 0.25 -> 0.18 m applied 2026-12-01 (PB04 on its legs on the bench, 0.17-0.18 m; added
to `kakuteh7_px4_pb04_gps.params`, no reboot needed).

Still test on the bench over a completely white surface (10 s, 453 flow samples at 46 Hz, range
0.17 m): quality 245 on every sample, yet flow rate |x| p50 1.30 / p90 4.58 / max 10.5 rad/s, |y| p50
1.65 / p90 6.92 / max 17.8 rad/s, std 2.6 / 2.9 rad/s, wandering over 0.1-0.5 s (0.5 s mean std 1.4 /
2.7 rad/s). At 0.17 m that is ~0.7 m/s of fake velocity. Whether the drone was perfectly still was not
logged (no gyro in that run). The module's quality never drops, so PX4 cannot reject this: a
textureless floor feeds the EKF garbage flow. The rock test above ran on the same white surface.

## 2026-12-01 evening: still + rock test over a textured surface

Same bench, a textured sheet under the pod instead of the white one.

Still, 10 s (scratchpad `still.py`, now also logs the FC gyro): 454 samples at 45 Hz, range 0.93 m,
FC roll/pitch rate median 0.001 rad/s (max 0.014: really still). Flow rate mean +0.002 / -0.003,
std **0.046 / 0.077 rad/s** (white surface: 2.6 / 2.9), |flow| p50 0.000 and p90 0.087 rad/s on both
axes, 262 of 454 samples exactly 0 on both. One count is 0.087 rad/s per 20 ms sample (MTF-01P 0.096).
At 0.93 m that is ~0.08 m/s velocity noise. Quality 245 throughout, as on the white surface: the
module's quality says nothing about texture.

Rock test, 35 s held over the texture, distance median 1.08 m, 1697 samples, 1518 above 0.3 rad/s:
**ROT 4 rms 0.307 rad/s, gain x +1.10, y +1.11** (MTF-01P on 2026-11-28: 0.456, +0.99 / +0.90). Next
best ROT 8 rms 1.312 (x flipped). `SENS_FLOW_ROT 4` confirmed. The streamed `pixel_flow` already
includes `SENS_FLOW_SCALE` 0.90 (the script's old docstring said otherwise; fixed), so gain 1.10 means
the raw PB04 reads ~1.22x the true rotation and a matched scale would be ~0.82. A hand pivot ~0.1 m
off the sensor at 1.08 m biases this by ~10 %, so `SENS_FLOW_SCALE` stays 0.90 until a hover log
(flow vs accel/rangefinder) fits it.

## 2026-12-01 17:57: dark and no-return test

Props off, by hand with spoken cues, MAVLink streams (flow 50 Hz, range 50 Hz, ATTITUDE 200 Hz)
saved to `~/Documents/log_bay/kakute_20261130/pb04_dark_far_20261201_1757.json`. Room lights off,
~10 lux (user's reading). Phases: dark still 10 s, dark gentle rock 15 s, lights on + sensor pointed
at something > 6 m away 10 s, back to the floor 6 s.

| Phase | flow vs FC gyro (rate > 0.3 rad/s) | flow \|x\| / \|y\| p90 (rad/s) | range | quality |
|---|---|---|---|---|
| dark still | (gyro p90 0.001) | 0.087 / 0.087, max 0.17 | 0.93 m all 496 | 245 all |
| dark rock | 306 samples, corr 0.92 / 0.96, gain +1.26 / +1.44, rms 0.29 | 0.69 / 0.61 | 0.72-1.20 m, no 5.00 | 245 all |
| pointed far | 149 samples, corr 0.66 / 0.28, rms 0.68 | 2.5 / 8.2, max 21.8 | **5.00 m in 246 of 496** | 245 all |
| back to floor | 107 samples, corr 0.82 / 0.87, gain +1.08 / +1.12 | 0.87 / 0.43 | 0.56-1.0 m, 5.00 in 66 of 297 (while tilting) | 245 all |

Flow in the dark room: as quiet still as with the lights on and still tracks rotation (corr > 0.9);
the gentle rock (gyro p50 0.24 rad/s) makes translation a larger share, hence the higher gains.
So the PB04 works at ~10 lux (spec: > 5 lux, 50 fps at 5 lux, 126 fps at 60 lux); below 5 lux is untested.

No return: the module sends exactly 5.00 m (its declared max_distance) whenever the laser sees
nothing, also for moments while tilting back to the floor. PX4 accepts it: `SensorRangeFinder::
isDataInRange()` is `rng <= max`, and the PB04's signal_quality is 0 (= unknown, -1 in PX4), so the
5.00 reading passes the quality check too. A held 5.00 (glass, black or shiny floor at a tilt, open
stairwell, sun) would reset terrain to 5 m: flow velocity = flow x HAGL would be ~5x too large and
the custom GF_MAX_VER_DIST ceiling (uses EKF dist_bottom) would push the drone down. The flow quality
also stays 245 while pointing at nothing (flow up to 21.8 rad/s). No PX4 parameter clips this.
Fix: firmware, `mavlink_receiver.cpp` `handle_message_distance_sensor`: a reading >= max_distance
-> signal_quality 0 (EKF ignores range for `EKF2_RNG_QLTY_T` after the last bad sample).

## 2026-12-01 18:17: MTF-01P on the same bench test (`real/laptop/flow_bench_test.py`)

New tool `real/laptop/flow_bench_test.py`: seven phases with spoken cues (texture still / rock, dark
still / rock at ~10 lux, white still, pointed far, back), streams flow + range + FC rates, saves after
every phase; `analyse` scores flow against the FC gyro and, for the still phases, keeps only settled
samples (FC rate < 0.02 rad/s, 0.3 s trimmed either side) because placing the drone counts as motion.
MTF-01P run: `~/Documents/log_bay/kakute_20261130/flowbench_mtf01p_20261201.json` (MTF-01P on
USART6 in PX4 MAV mode, sysid 1 comp 88, 7.4 kB/s, range declared 0.02-12 m, sends no gyro). The PB04
numbers are from the earlier runs (texture still/rock, white, dark/far), not this tool, and two of
the still phases were at different heights, so read the white/dark-still rows as rough.

The MTF-01P's flow came out reversed on both axes with the PB04's `SENS_FLOW_ROT 4` (rock corr -0.93 /
-0.93): as plugged in today it would need ROT 0 (the 2026-11-28 pod had it at 4). Rows below use the
flipped sign.

| Test | PB04 | MTF-01P |
|---|---|---|
| still over texture, ~0.93 m | std 0.046 / 0.077 rad/s, p90 0.087 / 0.087 (10 s) | std 0.15 / 0.13 (2.0 s settled), back phase 0.12 / 0.08 (6 s); p90 0.19-0.29 / 0.10-0.19 |
| rock over texture, ~1.05 m | rms 0.31 rad/s, gain +1.10 / +1.11 | rms 0.29, gain +1.23 / +0.86, corr 0.93 / 0.93 |
| gentle rock at ~10 lux | **corr 0.92 / 0.96**, rms 0.29 | corr 0.40 / 0.37, gain +0.26 / +0.24, rms 0.82 |
| still at ~10 lux | p90 0.087 / 0.087 (0.93 m) | p90 2.9 / 0.58 (0.22 m, 2.2 s settled) |
| still on a white sheet | std 2.6 / 2.9 (0.17 m, earlier run) | std 0.59 / 0.42 (0.22 m) |
| flow quality | 245 always | texture 107, white 53, dark 34-64, rock 73; never near `EKF2_OF_QMIN` 15 |
| laser gets no return | **5.00 m (= max) on 246 of 496, PX4 accepts** | **0.00 m on 214 of 500 (< min 0.02, PX4 rejects)**, up to 11.67 m |
| range on the legs vs tape 0.17 m | 0.17-0.18 m | 0.25-0.27 m |

Verdict: the PB04 has the cleaner flow (about half the still noise), far better low-light tracking
(the MTF-01P loses rotation tracking at ~10 lux) and an accurate range. The MTF-01P is better on a
white surface and fails safe with no laser return (0.00 m is rejected), and its quality at least moves,
though not enough for QMIN 15 to reject white or dark. For dim indoor flight the PB04 wins once its
5.00 m no-return reading is rejected (firmware patch, not done) and the floor has texture.

## 2026-12-01 18:27: firmware with the range "no return" fix, PB04 delay fit

`real/firmware/px4_kakuteh7/range_max_invalid.patch` (mavlink_receiver `handle_message_distance_sensor`:
a DISTANCE_SENSOR reading >= its max_distance gets signal_quality 0, so EKF2 drops the rangefinder
until `EKF2_RNG_QLTY_T` after the last such reading; the flow-message distance is not used as a
fallback because the distance_sensor topic keeps updating). Built on a clean `v1.17.0` + the
Kakute patch only (`PX4-Autopilot` WIP saved to `real/firmware/px4_kakuteh7/tree_wip_backup_20261201.patch`
first, restored after, plus this patch): `.bin` 1,597,036 B. Image
`real/firmware/px4_kakuteh7/px4_v1.17.0_d6f12ad_kakuteh7_rngmax_20261201.px4`, flashed 18:3x
(the first `px_uploader` try timed out after 240 s without output; the second programmed and verified
in 26 s). Params backup before: `fc_backup/kakuteh7_px4_1170_20261201_1827.params` (921); after the
flash all 920 match. The missing one is `EKF2_OF_TERR` (was 1 = stock): the firmware on the FC before
had `ekf2_of_terr.patch` too, although the README said it was not flashed. Nothing in flight changes.
`ver all` still prints "Build datetime: Nov 25 2026" for both images, so it cannot tell builds apart.

The PB04 was back in BAMU after being unplugged for the MTF-01P swap (898 B/s, nothing parsed), so
the `<Agreement:2>` setting did NOT survive that power cycle, despite the spec. Sent it again.

PB04 run with `flow_bench_test.py --phases texture_still,texture_rock,far,back`
(`~/Documents/log_bay/kakute_20261130/flowbench_pb04_20261201.json`, lights on):

- far: range 5.00 m in 333 of 495 readings, **all 333 marked bad** (PX4 stream signal_quality 1 =
  uORB 0). The fix works.
- texture_rock (1.05 m, 879 samples > 0.3 rad/s): gain +1.19 / +1.41, corr 0.94 / 0.95, rms 0.39.
  **Delay fit: best 25 ms** (corr 0.945; 0.940 at 0 ms). The MTF-01P run gives 25 ms too, which
  fits the 2026-11-29 timing study (image ~30 ms before arrival, best gyro delay 35-40 ms).
  `EKF2_OF_DELAY` is 100 ms (from the 2026-11-25 F1 flow-vs-accel lag of 140 ms); left as is until
  a hover log compares both.
- back (still, 0.94 m): std 0.042 / 0.035 rad/s, p90 0.087. texture_still at 0.96 m was noisier
  (std 0.35 / 0.16, p90 0.52 / 0.17) although the gyro was still (p50 0.001): something in the view
  moved, or that spot on the sheet had less texture.
- Gains (with `SENS_FLOW_SCALE` 0.90) were 1.10 / 1.11 in the first rock and 1.19 / 1.41 here:
  hand-rock scale is not repeatable, fit it from a hover.

## 2026-12-01 18:40: PB04 forgets its protocol at power-off -> boot script

Two battery power cycles (USB left in): both times the PB04 came back in BAMU (880-900 B/s on ttyS4,
nothing parsed, `distance_sensor` never published). Sending the command with CR LF (as the vendor's
XCOM tool does, file `pb04_px4.txt`) switches it the same way but is not kept either. The module does
not store `<Agreement:N>`, whatever the spec says.

Fix without firmware: `/fs/microsd/etc/extras.txt` (PX4 rcS runs it at the end of every boot) waits
3 s for the module's start-up and sends `pb04_px4.txt` to `/dev/ttyS4` twice, 2 s apart. Copies in
`real/firmware/px4_kakuteh7/sd_etc/` (copy both files to the card's `etc/` after a card swap or
format). Tested with an FC reboot while the module sat in BAMU: after the reboot ttyS4 carries 4.0 kB/s
from sysid 0 / comp 158, range 0.93 m, flow quality 245. The battery plug-in itself seemed to reset the
FC on USB (the first shell try after each plug-in got no answer), so the script likely covers that too.

Cold start, 2026-12-01 18:4x: USB unplugged (FC and PB04 off), plugged back in (both start together on
the USB 5 V rail): ttyS4 4.0 kB/s from sysid 0 / comp 158, range 0.94 m, flow quality 245. The boot
script covers the cold start too, so a battery power-up (same: both start together) should behave
the same.

## 2026-12-01 night: loaded sim model fitted to sess144

Goal: a SITL model of the fully loaded drone (sess144, 2026-11-30, ~3.1 kg) to search gains on
before flying it loaded again. New tools: `real/laptop/px4_sysid.py` (plant fit from any log),
`sim/tools/make_frame.py --mass/--sensor-links/--inertia/--tau/--moment`, a per-case
`SIM_MODEL=` in `scripts/sim_batch.sh`, and `scripts/kakute_param_opt.py` (gain search).

Plant fit (`px4_sysid.py`: angular acceleration = K x lagged/delayed torque setpoint, both sides
low-passed at 8 Hz zero phase; K by instrumental variable = d/dt of the rate setpoint, because the
real torque setpoint carries aliased vibration that biases plain least squares ~0.6x low):

| Log | roll K | pitch K | yaw K | roll/pitch closed-loop lag | yaw lag / gain | hover thrust |
|---|---|---|---|---|---|---|
| real sess144 (78-185.5 s) | 177 | 192 | 98 (OLS 42) | 46 / 46 ms | 86 ms / 0.99 | 0.429 |
| real sess140 log101 | 171 | 153 | 64 (OLS 24) | 46 / 48 ms | 90 ms / 0.98 | 0.348 |
| sim t810_quad (2026-11-26, 2.58 kg) | 313 | 306 | 17 | 34-38 ms | 220 ms / 0.82 | 0.347 |
| sim t810_loaded_quad, yaw moment 0.064 (2 runs) | 213-215 | 192-209 | 56-66 | 48 / 44-46 ms | 122-126 ms / 2.4-3.0 (oscillates) | 0.428-0.429 |

Real r2 is 0.1-0.4 (vibration, 100 Hz logging), sim 0.7-0.9, so the real K values are +-20 % at
best. The real yaw acts with ~0 lag: likely the reaction torque of the props spinning up, which
Gazebo's motor model does not have (its yaw torque follows the motor lag).

Model `t810_loaded_quad` on `t810_loaded_frame`: 3.087 kg and inertia 0.0370 / 0.0328 / 0.0551 kg m2
from docs/drone-layout.md, `--hover 0.44` (PX4 hover estimate 0.43, real 0.429), motor tau
35 / 45 ms (t810_frame 25 / 35; the real torque->acceleration delay is ~10 ms longer), yaw moment
constant 0.024 (t810: 0.016). The old t810_frame's `--hover 0.39` -> 0.35 mapping was mostly a mass
error: make_frame took 2.8 kg but t810_quad only carries 0.051 kg of its 0.271 kg sensor allowance,
so that model weighs 2.58 kg; `--sensor-links 0.051` fixes it for the new frame.

Yaw moment sweep, FC gains, `rate_step_test.py` (cases `sim/kakute_cases_loaded_yaw.txt`):

| moment | yaw lag | gain | overshoot | ring | hover yaw gyro rms |
|---|---|---|---|---|---|
| 0.024 | 178 ms | 1.08 | 7 % | 18.6 deg/s | 0.041 rad/s |
| 0.032 | 152 ms | 1.21 | 26 % | 15.9 | 0.055 |
| 0.040 | 164 ms | 0.62 | 38 % | 21.6 | 0.217 |
| 0.064 | 122-126 ms | 2.4-3.0 | 54-85 % | 3.7-12.4 | 0.65-0.71 |

No moment reproduces the real 86 ms without oscillating, so 0.024 is kept and the model is NOT used
for yaw gains. Roll/pitch match: closed-loop lag 44-48 ms (real 46), K within the real spread.
Take-off on this model drops flow validity for ~4 s during the climb (PX4 "invalid setpoints ->
blind land", then recovers); the flights continue.

Power check (not from the sim): docs/drone-layout.md expects ~565 W to hover at 3087 g; sess144
logged 283 W (18 A x 15.8 V). The FC current reading (`BAT1_A_PER_V` 17) may be ~2x low, so the
"~8.8 min to 20 %" in the sess144 entry is an upper bound until a charger refill checks the mAh.

### Gain search on the loaded model (2026-12-01 night - 2026-12-02)

`scripts/kakute_param_opt.py`, cross-entropy search over log-multipliers of the sess144 gains
(flown: MC_ROLL/PITCHRATE P 0.18 I 0.24 D 0.0036, MC_ROLL/PITCH_P 7.0, MPC_Z_VEL_P_ACC 4.0,
MPC_Z_VEL_I_ACC 3.0, MPC_Z_P 1.5), model `gz_t810_loaded_quad`, 3 sims at a time. Logs and
`opt.json` in `logs/kakute_sim/opt_loaded/{rate,z}/`.

Rate stage (`rate_step_test.py`, 5 generations x 6, roll + pitch only; cost = tracking error +
rise/1000 + overshoot above 10 % + ring/5 + a motor-noise penalty). Confirm runs, 2 each:

| gains | cost | rise roll / pitch | rate err roll / pitch | overshoot roll | ring roll / pitch | hover motor noise |
|---|---|---|---|---|---|---|
| flown (FC) | 2.494, 2.482 | 250-256 / 256-260 ms | 0.73-0.74 / 0.70-0.72 | 0 % | 1.5-1.6 / 1.0-1.2 | 0.009-0.015 |
| best g1_5: rate P x0.93 I x1.38 D x0.99, att P x1.24 | 2.300, 2.292 | 176-178 / 184-187 ms | 0.79-0.82 / 0.78-0.79 | 1.0 % | 1.0-1.2 / 0.65 | 0.009-0.016 |
| rounded: att P 8.7 + rate I 0.33, rate P/D as flown | 2.370, 2.307 | 182-186 / 183-190 ms | 0.78-0.82 / 0.77-0.78 | 0 % | 0.78-0.84 / 1.14 | 0.010-0.017 |
| att P 8.7 alone | 2.800, 2.353 | 183-184 / 195-204 ms | 0.78-0.96 / 0.76-1.06 | 0 % | 1.18-1.25 / 0.82-0.92 | 0.011-0.018 |

The rounded set keeps the gain (cost 2.31-2.37) and is written as
`real/params/kakuteh7_px4_loaded_att.params` (not applied). Angle P alone gives the same rise time,
but one of its two runs lagged 56 ms with 0.96-1.06 rate error, so it is not offered alone.

The 0.19 cost gain is ~15x the confirm spread (0.01). Almost all of it is rise time: the attitude
loop gets to the commanded angle ~70 ms (28 %) sooner. Rate P and D did not move outside the search
noise (x0.93, x0.99); rate tracking error is ~8 % worse with the best set. The search's own runs
had 5 outliers out of 30 with cost 4.9-6.8 (one was an FC-gain run in generation 0: lag 54-60 ms,
motor noise 5x), so single runs are not to be trusted; only the paired confirm runs are.

Height stage (`kakute_weight_test.py`, 4 generations x 6, 4 weight steps per flight; cost = sag +
0.05 x back time + overshoot + 2 x z rms). Confirm runs, 2 each:

| gains | cost | sag | back | overshoot | z rms |
|---|---|---|---|---|---|
| flown (z_hold.params) | 0.575, 0.694 | 0.26-0.28 m | 2.0-2.1 s | 0.09-0.10 m | 0.07-0.11 m |
| best g2_3: Z_VEL P x1.13 I x1.27, Z_P x1.14 | 0.583, 0.632 | 0.23-0.24 m | 1.7-2.3 s | 0.11-0.12 m | 0.06-0.10 m |

No difference beyond the spread (the search's 0.460 was a lucky run): the height gains from
2026-11-29 (`kakuteh7_px4_z_hold.params`) are already right for the 3.1 kg drone in this model.

Limits: the model has no frame flex or resonance and its yaw is not trusted (above), and the real
drone's rate-loop noise is higher than the sim's, so a raised attitude P has to be checked in a
real log (overshoot, motor noise) before it stays.

## 2026-12-02: USART3 (T3/R3) turned from console into TELEM3 for the GPS

The GPS stays on T3/R3 because T1/R1 (HD connector) are hard to reach on the built drone. The
console was the only thing on USART3, and the MAVLink shell over USB does the same job, so the
firmware gives the port to the GPS instead. `real/firmware/px4_kakuteh7/usart3_tel3.patch`:
`CONFIG_USART3_SERIAL_CONSOLE=y` removed, `# CONFIG_DEV_CONSOLE is not set` added (as on the
MicoAir H743 / Cube Orange boards; the built `.config` has `CONFIG_NO_SERIAL_CONSOLE=y`), and
`CONFIG_BOARD_SERIAL_TEL3="/dev/ttyS2"`. The USART3 buffers stay at 600 B RX / 1500 B TX, the same
as the other GPS-capable ports on this board.

Built on a clean `v1.17.0` + Kakute patch + `range_max_invalid.patch` + this patch, which is the
image on the FC plus the port change only. `PX4-Autopilot` WIP saved first to
`tree_wip_backup_20261202.patch` (`--binary`) and restored after (byte-identical diff). `.bin`
1,596,796 B (87.02 %, 240 B smaller than the 2026-12-01 image, under the 1,703,936 B cap). The
built params list `GPS_1_CONFIG` option 103 = "TELEM 3" and `SER_TEL3_BAUD` (default 57600, 0 =
Auto). Image `px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_20261202.px4`, not flashed yet. Params for
after the flash: `real/params/kakuteh7_px4_gps_tel3.params` (`GPS_1_CONFIG` 101 -> 103,
`SER_TEL3_BAUD 0`). Lost: the boot log on T3/R3. A board that does not boot can still be
reflashed through the ArduPilot bootloader / DFU.

## 2026-12-02: native PX4 driver for the PB04's BAMU protocol

Why: the PB04 boots in BAMU at every power-on (2026-12-01, two power cycles), and the MAVLink mode
only came from the SD boot script resending `<Agreement:2>`. A module reset in flight (it runs from
the FC 5 V rail) or a card without `etc/extras.txt` would leave PX4 with no flow and no range until
the next FC reboot. BAMU also carries the dTOF confidence (byte 15, 0-100 %), which the module's
MAVLink DISTANCE_SENSOR leaves unused.

BAMU frame (spec V1.1.5, 5.1): `FE 0E`, int32 flow x / y (micro-rad, integrated), uint16
integration time (us), uint16 range (mm, 5000 = no return), valid (0 / 245), confidence (%), XOR of
bytes 2-15, `55`. 18 B at ~50 Hz = ~900 B/s, matching the 880-900 B/s seen on ttyS4 on 2026-12-01.
The spec's MAVLink PX4 mode is the same data: integrated_x/y = BAMU / 1e6, quality = valid,
distance = BAMU range, gyro "NaN" (really 0.0).

Driver `pb04` (`real/firmware/px4_kakuteh7/pb04_bamu_driver.patch`): work-queue item on the
serial port's queue, polls every 4 ms, timestamps each frame at its last byte (read time minus
87 us per later byte in the same read). Publishes `sensor_optical_flow` (fields as the MAVLink
path, no gyro, limits NaN so `SENS_FLOW_*` apply; distance only when < 5000 mm) and a downward
`distance_sensor` (0.02-5.0 m, variance 1e-4 m^2 as the module's MAVLink message; signal_quality
0 on no-return or confidence < `PB04_CONF_MIN`, else confidence clamped to 1-100, so it is logged
without reading as invalid). After 1.5 s without frames it sends `<Agreement:0>\r\n` every 2 s.
`pb04 status`: frame / bad counts, confidence min / max, last raw frame in hex.

Parser host test `real/firmware/px4_kakuteh7/pb04_test/test_pb04_parser.cpp`: 7 cases (spec
example frame incl. its checksum 0x6C, negative int32, the module's text reply before frames, bad
checksum, a lost byte, a doubled 0xFE, one byte per read): all pass.

Built on clean `v1.17.0` + Kakute patch + `range_max_invalid` + `usart3_tel3` + this: `.bin`
1,600,496 B (87.22 %, +3,700 B). Image `px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_20261202.px4`,
not flashed. `PX4-Autopilot` WIP restored with this driver added.

Open before flight:
- The spec's example frame has flow_y = `FE FF 00 00`, which is +65534 urad as the int32 the spec
  defines; if the writer meant -2, the module sends int16 in 4 bytes. Check on the bench: tilt or
  slide one way and read `pb04 status` (int32 negative = `xx FF FF FF`).
- Spec 6.2 draws the module's default heading for BAMU 180 deg from the one for ArduPilot / PX4.
  `SENS_FLOW_ROT 4` was fitted in MAVLink mode: repeat the rock test (`px4_flow_rot_check.py flow`).
- Frames are 18 B instead of ~82 B of MAVLink, so each arrives ~5 ms sooner; `EKF2_OF_DELAY` (still
  100 ms from the MTF-01P; bench fit 25 ms) needs its fit from a hover log anyway.
- Confidence values unknown (the spec example shows 0 on a 2.557 m reading): leave
  `PB04_CONF_MIN -1` until `pb04 status` shows them over texture, white floor and no return.

