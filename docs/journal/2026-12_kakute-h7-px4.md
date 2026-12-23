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


## 2026-12-02 12:39-12:55: TEL3 + PB04 + TEL1 DMA flashed through the Jetson; DDS link on TEL1

The Kakute's USB-C was in the Jetson (Jetson on the drone, on the USB cable to the laptop). The user
chose a USB-TTL adapter on TEL1 for the uXRCE-DDS link and keeps the USB-C for the laptop; DDS on the
USB-C was dropped because PX4's USB port carries MAVLink or DDS, not both, and `cdcacm_autostart` only
detects MAVLink, nsh and u-blox (the DDS agent never sends first).

- Firmware: clean `v1.17.0` + Kakute + `range_max_invalid` + `usart3_tel3` + `pb04_bamu_driver` + new
  `usart1_dma.patch` (USART1 RX/TX DMA on DMA2, as `kakuteh7dualimu`). Tree WIP saved to
  `tree_wip_backup_20261202b.patch`, restored byte-identical.
- Flashed from the Jetson: `px_uploader.py` with the laptop's pyserial 3.5 copied to `~/drone_ws/pylib`
  (the Jetson has neither pyserial nor pymavlink), 27.7 s, verify 100 %. Params backed up first through
  `real/jetson/fc_tcp_relay.py` + `real/laptop/px4_params.py dump`: 926/926,
  `real/params/fc_backup/kakuteh7_px4_1170_20261202_1239.params`.
- Applied: `GPS_1_CONFIG 101 -> 103`, `SER_TEL3_BAUD 57600 -> 0`, `MAV_1_CONFIG 300 -> 0`,
  `SENS_PB04_CFG 0 -> 300`, `UXRCE_DDS_CFG 0 -> 101`, `SER_TEL1_BAUD 57600 -> 921600`,
  `UXRCE_DDS_PTCFG 0 -> 1`; `extras.txt` renamed to `extras.txt.pb04_mavlink_mode`.
- GPS on TEL3 worked at once: UBX 115200 on `/dev/ttyS2`, 1354 B/s, 9.3 Hz position, no fix indoors.
- **PB04 driver bug**: 0 frames, 0 bad, `<Agreement:0> sent 0`, while `work_queue status` showed `pb04`
  at 246.7 Hz on `wq:ttyS4`. `init()` opened `/dev/ttyS4` from the task running `pb04 start`; `Run()`
  used that fd on the work-queue thread, where it is not valid (NuttX fds are per task group), so every
  read and write failed. The host parser test and the sim could not show this. Fix: the port is opened
  in `Run()` only (patch updated, reflashed 12:50). Then: 688 frames in ~14 s (49.6 Hz, interval
  20.2 ms, 16.1-24.5 ms), 1 bad, `<Agreement:0>` sent 1 (module was in MAVLink mode from the previous
  boot's `extras.txt`), range 0.196 m on its legs, quality 245, confidence 100.
- CPU after the flash, disarmed, not logging: 26.2 % busy.
- DDS: see docs/vio-px4.md (`UXRCE_DDS_PTCFG 1` needed for the localhost-only ROS nodes; tested with
  SITL over UDP into the agent on the Jetson).

Open: USB-TTL adapter wiring + first link test; PB04 rock test (`SENS_FLOW_ROT`) and sign check in
BAMU; `EKF2_OF_DELAY` from a hover log; `PB04_CONF_MIN` from bench values.

## 2026-12-03 evening: sess159/log105 (first flight after Bluejay, ~3 kg) and lost airframe defaults

FC log 77 = `data_bench/fclog/log77_20000101_071044.ulg` (SD `sess159/log105.ulg`), 183 s in Position mode, kill switch
at the end.

**Airframe/board defaults lost.** Since the 2026-12-02 12:50 flash every `param set-default` value from ROMFS
(4001 geometry, `MAV_TYPE 2`, `IMU_GYRO_FFT_EN 1`, `CBRK_SUPPLY_CHK`, `EKF2_MULTI_IMU 3`, `EKF2_RNG_FOG 1`,
`NAV_ACC_RAD 2`, `RTL_DESCEND_ALT 10`, `MC_AT_EN 1`) reads as the firmware default on some boots: backups 12-02 19:56,
12-03 17:02/18:42 and log105 show `CA_ROTOR_COUNT 0`, all `CA_ROTORn_PX/PY 0`; log67 (12-02 night) had them. log105
still mixed as a quad X (motor-torque correlation 0.4-0.6), so control_allocator had loaded them before they went.
After a USB reboot at 19:15 `control_allocator status` said **Configured actuators: 0**. Root cause not found
(`param status`: only 27 custom defaults). Fix: `real/params/kakuteh7_px4_airframe_pin.params` saves the 12-02 12:39
values as user values; APPLIED 19:18 (backup `fc_backup/kakuteh7_px4_1170_20261203_1918.params`), after reboot
4 actuators, quad X matrix (+-6.5 roll/pitch, +-0.325 yaw), FFT on.

**Motor start.** Armed idle = DShot 109-113 (~3 %); Bluejay startup power Min 1010 / Max 1020 -> some motors don't
start at idle with 10" props; all four ran within 0.5 s of throttle-up (6.6 s). Fix candidates: Bluejay Max
Startup Power ~1040-1050 and/or `DSHOT_MIN` 0.055 -> ~0.07. Not changed.

**Stutter.** 5 Hz roll/pitch oscillation (peak 5.0-5.3 Hz), 3-8 Hz band 0.073 rad/s vs sess144 (3 kg, BLHeli)
0.054-0.065 and sess142 (light) 0.016-0.042; rate error 0.09-0.15 rad/s > rate setpoint 0.05-0.07 rad/s.
Torque setpoint -> angular acceleration lag 50 ms (sess142 22-26 ms), effectiveness 143/122 rad/s2 per unit.
Rate loop near crossover with that delay: lower gains (rate P 0.18 -> ~0.14, att P 7 -> ~6), not
`kakuteh7_px4_loaded_att.params` (att P 8.7). FFT notch was off in this flight. Not changed.

**Yaw split.** CCW motors (M1, M2) 0.51/0.50 vs CW 0.39/0.39 = split +0.11 (sess142 -0.01..-0.03, log67 +0.02),
yaw torque setpoint mean +0.056: likely crash damage (motor tilt, arm turned in its T-joint, prop). Check the frame.

Prepared: `real/params/kakuteh7_px4_loaded_soft.params` (not applied) (rate P 0.18 -> 0.14, att P 7 -> 6, roll and
pitch) and `real/params/kakuteh7_px4_idle_up.params` (`DSHOT_MIN` 0.055 -> 0.07, ~DShot 140, instead of a Bluejay
startup-power change, which needs the ArduPilot passthrough round trip): APPLIED 19:22 (backup `fc_backup/kakuteh7_px4_1170_20261203_1922.params`), props-on idle test still to do.

## 2026-12-03 night: sess161 log100/log101 (FC log ids 79, 80), "stable on PID but drifting"

Pulled over MAVLink LOG_REQUEST to `data_bench/fclog/log79_*.ulg` and `log80_*.ulg` (log 78 = sess160, 39 MB, not
pulled: flight_console.py took the port). Two Position-mode hops of 18 s each at 0.2-0.7 m height, both ended by the
kill switch.

- **Attitude loop is fine now:** hover roll/pitch torque trim < 0.01, front-rear and left-right motor split < 0.011.
  Yaw split CCW-CW +0.125 / +0.132 (sess159 +0.11, pre-crash -0.01..+0.02) = still the frame/motor damage.
- **Two EKFs again, and they switch in flight.** Both logs run EKF instances 0 (ICM-42688, accel vib 3.4-3.8 m/s2,
  learned accel bias -0.2..-0.4 / +0.4) and 1 (BMI088, vib 0.86). log67 ran one. Each kill came < 1 s after a primary
  switch: log79 1->switch at 111.4 s, kill 112.0 s; log80 1->0 at ~138.9 s, position step +0.48 -> -0.30 m, vx -1.27 m/s,
  accel setpoint 3.3 m/s2, kill 139.2 s. `kakuteh7_px4_airframe_pin.params` pins EKF2_MULTI_IMU 3 (from the 12-02 12:39
  backup); log79 shows SENS_IMU_MODE 0, so the sess139 imu_split (one EKF, BMI accel + ICM gyro) was not in effect.
- **VIO is not usable in the air yet.** vehicle_visual_odometry jumps ~1 m per second with quality 1-49 (log79 104 s:
  x -1.58, z 1.09 at 0.65 m height; log80 141 s: x 3.78, z 2.65). log80: first EV fusion at 131 s moved the EKF
  position 0.55 m in y; EV innovations then grew to 1.4 m and were rejected.
- **Flow is weak at these heights.** Flow fused 55-70 %, rejected 28-31 %, innovations spike to 1-4.7 rad/s.
  Over 131-138 s of log80 flow velocity std 0.04-0.09 m/s while VIO moved 0.34-0.59 m/s std; the pilot pulled pitch
  -0.85 at 137 s (drift forward that VIO saw, ~1.1 m over 5 s, and the EKF did not). Flow lag to gyro 15-20 ms
  (EKF2_OF_DELAY is 100).

**Applied 20:40** (user OK; backup `fc_backup/kakuteh7_px4_1170_20261203_2036.params`):
`real/params/kakuteh7_px4_single_ekf.params` (EKF2_MULTI_IMU 3 -> 0, SENS_IMU_MODE 1, EKF2_EV_CTRL 9 -> 0), and
`kakuteh7_px4_airframe_pin.params` now pins EKF2_MULTI_IMU 0. After the reboot: `ekf2 status` 1 instance,
EKF2_MULTI_IMU reads back 1 (= single EKF), `sensors status` selected accel 6953225 (BMI088) + gyro 2490402 (ICM),
sensor_combined accel dt 10.0 ms, control_allocator 4 actuators. EKF2_OF_DELAY left at 100. Not flown.
Next hover: 0.8-1 m over texture, check flow fused share, EKF vel vs flow, no primary switch.

## 2026-12-03 night: sess163 log100 (FC log id 82), motor 1 stopped again, this time with no trigger

Pulled over MAVLink to `data_bench/fclog/log82_20000101_070514.ulg` (log83 = sess163 log101, 35 s on the ground
after the crash, kill switch toggled, motors never ran). First flight on `single_ekf.params` (1 EKF instance in the
log, EV_CTRL 0, vxy resets only at 1.9 / 2.4 s before take-off) and Bluejay. Armed 35.7 s, take-off 39.8 s, Position
mode hover at ~1.1 m, sticks centred, for 4.4 min.

- **Same failure as log67: motor 1 (front-right) stops.** Battery current against a per-motor fit on 40-300 s
  (`I = 19.6 c1^1.5 + 18.1 c2^1.5 + 16.6 c3^1.5 + 14.1 c4^1.5 - 0.4`, residual sd 2.0 A): at 306.38 s it matches all
  four motors (21.7 A); by 306.46 s it is 12.9 A, which is exactly the fit without motor 1 (full fit 21.2 A). Motor 1
  went from its normal ~7.5 A to 0 in ~80 ms. The attitude reacted only after that (roll/pitch rate +6/-1 deg/s at
  306.47, +20/-17 at 306.50 = front-right corner dropping); the controller drove motor 1 to 1.00 by 306.57 with
  current 0.4-0.9 A (fit with motor 1 dead: ~0.9 A). Tilted, climbed on 3 motors with the others pulled down,
  kill switch at 307.2-307.4 s (ch8 1117 -> 2000), on the floor at ~28 deg roll from 308.0 s.
- **No trigger this time.** Motor commands before were steady and balanced in pairs (0.51-0.53 / 0.49-0.53 /
  0.37-0.41 / 0.35-0.41), rate setpoints < 0.15 rad/s, attitude setpoint constant, no EKF reset, no stick input.
  So the log67 "EV velocity reset -> command step -> BLHeli_S desync" trigger is not needed: the motor 1 channel
  stops on its own, on two ESC firmwares (BLHeli_S 16.7 in log67, Bluejay 0.21.0 here, temp protection off).
- **No earlier drop-outs:** 0.5 s residual means never below -3.5 A over the flight (a stopped motor 1 = -7.5 A).
  Both failures came after minutes of hover (log67 3.0 min, log82 4.4 min) with motor 1 the highest-loaded motor
  (0.50 -> 0.53 over the flight; yaw split CCW-CW +0.15, was +0.11 at sess159, +0.02 at log67).
- **Verdict:** a hardware fault on motor 1's path: the J-H-30 4-in-1 channel 1 (MOSFET / gate driver), a phase
  wire or solder joint, its connector, or the motor (winding). Heat-related fits the minutes of run time. The FC
  output is unlikely (motor 3 shares TIM2 DMA and kept working; actuator command for motor 1 stayed valid).
  Not flyable until found: props-off, warm the motor/ESC with a 3-4 min run of motor 1 alone at ~0.5 in the motor test
  while watching it, check phase joints and the motor for a hot spot / rough bearing / burnt smell, swap motor 1
  with motor 3 (or move it to another ESC channel) to see whether the fault follows the motor or the channel.

## 2026-12-03 night: log82 "climbs back after I release throttle-down" = EKF vz bias from the ICM accel

User report: after a throttle-down and release the drone rises again instead of holding where released.
log82 (sess163 log100), 4 clean releases (208.4, 247.0, 258.2, 297.9 s): the altitude lock is set at about the
lowest point (0.2-0.5 s after release), then the drone climbs 0.25-0.35 m (rangefinder 1.07 -> 1.47 m at 208 s) and
sits 0.2-0.3 m above the lock for > 3 s while EKF vz reads -0.30..-0.47 m/s (descending) and z, baro and rangefinder
are flat. Over the whole flight, 10 s means of EKF vz are -0.10..-0.41 m/s while dz/dt, d(rng)/dt, d(baro)/dt are
within +-0.05 m/s. The height loop balances MPC_Z_P 1.5 x 0.3 m against the fake 0.45 m/s descent, so the drone holds
high. Not stick lag.

Cause: the EKF ran on the ICM-42688 accel (`sensor_selection` accel 2490402 from 1.79 s; ICM accel vib 2.73 vs BMI
0.76 m/s2; EKF accel z bias -0.20 -> -0.03 m/s2 still drifting at 300 s). The log's initial params show
SENS_IMU_MODE 0 and EKF2_MULTI_IMU 1: with SENS_IMU_MODE 0 ekf2 starts in multi mode (EKF2.cpp ~2791), clamps
MULTI_IMU 0 -> 1 and runs one instance on vehicle_imu 0 = ICM. So the 20:40 single_ekf.params (SENS_IMU_MODE 1) was
not in effect at this boot (same "value not kept" pattern as the lost airframe defaults?). Fix: SENS_IMU_MODE 1 must
read back 1 after a reboot and `sensor_selection` must show accel 6953225 (BMI088). Check before the next flight.

## 2026-12-03 night: why arming needs the mode-switch dance, and SENS_IMU_MODE flipping

- **Arming:** every boot (log79, log82) the FC goes Position -> Hold at 7.3 s by itself: `vehicle_command` 176
  (DO_SET_MODE 1/4/3 = AUTO_LOITER) from sys 1 comp 1. Source: CollisionPrevention.cpp `_publishVehicleCmdDoLoiter()`
  (CP_DIST > 0, Position mode, no obstacle data for TIMEOUT_HOLD_US 5 s; the Jetson's obstacle stream arrives only
  after uXRCE-DDS connects at ~18-29 s). Hold is not armable indoors (pre_flight_checks_pass 1 -> 0 at 7.33 s, no
  home / global position). Moving the RC mode switch makes a new mode request -> Position again (log82 33.94 s,
  checks pass again), and by then obstacle data flows. One switch flick away from Position and back is enough;
  the mode change does not touch IMU selection (ekf2 picks IMUs once, at its start).
- In flight log82 also printed "No obstacle data, not moving" at 125.0, 127.2, 159.1 s: during those gaps CP zeroes
  the horizontal stick; a gap > 5 s in Position mode would switch to Hold in the air.
- **SENS_IMU_MODE is not stable:** initial params log77 1, log79 0, log80 1 (log79 and log80 are the same boot, sess161),
  log82 0; all 2026-12-03 backups read 1. Nothing in the PX4 tree writes SENS_IMU_MODE (only ekf2 reads it at start,
  sensors at start). The 20:40 check "EKF2_MULTI_IMU reads back 1" was itself the sign of SENS_IMU_MODE 0 (ekf2 multi
  mode clamps 0 -> 1); the BMI accel seen in `sensors status` is the sensors voter, not what ekf2 used. Open: find
  what changes it (FC needed: `param show SENS_IMU_MODE` right after boot, then after the Jetson connects).
- **Traced offline (2026-12-03 late, FC not connected).** The 0 is the STM32H7 arch default:
  `platforms/nuttx/init/stm32h7/rc.board_arch_defaults` has `param set-default SENS_IMU_MODE 0` (+ EKF2_MULTI_IMU 3).
  The only params that flip between a boot log and a later log of the same power-on (log79 -> log80, log82 -> log83)
  are SENS_IMU_MODE 0 -> 1, SYS_HAS_MAG 0 -> 1, CBRK_BUZZER 782090 -> 0: exactly the board/arch `set-default` values
  that are not saved user values; all pinned ones stay. So at boot the FC runs on these defaults, and later in the
  power-on they fall back to the firmware defaults. `parameter_update` at the log82 disarm (312.39 s) still counts 27
  custom defaults, so the change happens after the first (kill-switch) disarm, before the next arm (log83 372.8 s;
  log79 -> log80: 112-122 s). Not logged (logger runs only while armed). Disarm is when vehicle_imu commits accel
  offsets and PX4 writes the param flash (flashfs32.c on H7): suspected, not proven. Same pattern as the 19:18
  "0 actuators" loss of the airframe defaults.
- Why 1 was never saved: `px4_params.py apply` skips a line when the FC already reads the target, and at 20:40 the FC
  read 1 (defaults already gone that power-on), so SENS_IMU_MODE 1 never became a user value.
- Not the radio: PX4's crsf_rc defines CRSF PARAMETER_WRITE (0x2D) but never handles it, and MAV_0/1/2_CONFIG are 0.
  The ELRS RX "model mismatch" (3 fast blinks) means Model Match is on with a different model ID: the RX then sends no
  channels; log82 had RC the whole time (rc_lost 0).
- Prepared: `px4_params.py apply --force` (writes every line), SENS_IMU_MODE 1 added to `kakuteh7_px4_airframe_pin.params`.
  Next with the FC: apply pin --force, `param save`, reboot, check a boot log reads SENS_IMU_MODE 1; then disarm once
  and check `param show SENS_IMU_MODE SYS_HAS_MAG CBRK_BUZZER` + `param status` (custom default count).
- **ArduCopter round trip for the Bluejay flash (2026-12-03 17:14-17:36) likely lost the saved SENS_IMU_MODE 1.**
  PX4 keeps its params in flash sector 15 (0x081E0000, `boards/holybro/kakuteh7/src/init.c`); ArduPilot KakuteH7
  uses STORAGE_FLASH_PAGE 14 (sectors 14 + 15) for its own storage, so booting ArduCopter overwrites PX4's params.
  Back on PX4 the flash import fails and rcS restores `/fs/microsd/parameters_backup.bson`, which PX4 writes without
  values equal to the default active at save time: a saved 1 written while the board defaults had already dropped
  (1 = firmware default) is left out. The "931/931 unchanged" check compared live values, which cannot see this.
  Saved user value 1: boot logs up to log67 (12-02 night); boot log79 (12-03 evening) 0. Check when the SD card is out:
  `param_import_fail.bson` / `param_import_fail.txt` in the card root = proof. The board-default drop itself is older
  (12-02 19:56 backup already had CA_ROTOR_COUNT 0). After any other firmware on this FC: apply pin files --force.

## 2026-12-03 late: PX4 v1.18.0 (stable 2026-11-24) param fixes that v1.17.0 lacks

Checked over the GitHub API (local PX4 tree is a shallow v1.17.0 clone). None of these are in v1.17.0:
- `02ecfd477` + `1c3295965` DynamicSparseLayer data races: in v1.17 `_grow()` unlocks around malloc and can memcpy
  past the new buffer if another thread grows the layer meanwhile, and `store()` reuses decisions made before the
  grow. A heap overrun there can clobber neighbouring heap blocks, e.g. the runtime_defaults slot array = the
  "board defaults drop after disarm" (disarm = several modules commit params at once). Most likely candidate, unproven.
- `1ab4774e3` recursive param mutex initialised in param_init(); `1224aa32f` null-pointer fix in the param module;
  `da315b781` param_value_is_default float compare (v1.17 has `a - b < FLT_EPSILON` without fabs).
- `88951f01e` (#27623): after ArduPilot -> PX4 on H7 flash-param boards the store read back stale data (DCACHE, fixed in
  PX4/NuttX#381) and rcS "persisted" the SD backup with a `cp` that is a no-op on FLASH_BASED_PARAMS boards, so every
  boot re-imported the SD backup and played the error tune. = our 2026-12-03 17:36 Bluejay round trip.
- `760e4830d` (#28093): the save ~300 ms after disarm can wrap the 128 KB param sector and erase it inline, stalling
  the flash bank ~1 s (2.2 s worst case); DShot had no frames for 768 ms on an H743, ESCs reset. Not the in-flight
  motor-1 stop (no param save while armed in log82: parameter_update only at 0.68 and 312.39 s).
- `d8cfed756` (#28622): flashfs working size was uint16 (64 KiB of the 128 KiB sector).
No v1.18 change to `platforms/nuttx/init/stm32h7` (SENS_IMU_MODE 0 stays the H7 default) or collision_prevention
(Hold after 5 s without obstacle data stays). kakuteh7 board: PWM low at reset (#28746), H7 bootloader ECC scrub (#27715).
Options: cherry-pick the 8 param commits onto our v1.17.0 tree (small), or move to v1.18.0 and re-apply our patches.

## 2026-12-04: SENS_IMU_MODE pinned by the SD config.txt (one EKF on BMI accel + ICM gyro)

Before (backup `real/params/fc_backup/kakuteh7_px4_1170_20261204_1549.params`): `SENS_IMU_MODE` read 1, but
`ekf2 status` showed the selector ("available instances: 1") and `sensor_selection` accel 2490402 (ICM-42688P).
So ekf2 had started in multi mode with `SENS_IMU_MODE 0` (same as log82) and the EKF used the ICM accel.

Why `apply --force` + `param save` could never fix it: `param_export` (parameters.cpp ~1088) skips a value
equal to the runtime default. The STM32H7 `rc.board_arch_defaults` sets the default to 0 at boot, and later
the custom defaults fall back to the firmware default, which is 1 (`sensor_params.c`). Once that happens a
user 1 equals the default and is never written, so the next boot starts at 0 again. ekf2 reads the param
only once, at `ekf2 start` (EKF2.cpp ~2790).

Fix (no reflash): `/fs/microsd/etc/config.txt` = `param set-default SENS_IMU_MODE 1` (copy in
`real/firmware/px4_kakuteh7/sd_etc/config.txt`). rcS runs it after the arch and board defaults and before
`rc.sensors` / `ekf2 start`. After the reboot at 15:5x the boot log shows `Custom: /fs/microsd/etc/config.txt`
and `ekf2 status` shows no selector, `EKF dt 0.0100 s`. `sensor_selection` shows accel 6953225 (BMI088, I2C1
0x19) and gyro 2490402 (ICM-42688P). If the SD card is swapped or wiped, copy the file back.

Still open: the board defaults `SYS_HAS_MAG 0` and `CBRK_BUZZER 782090` were already missing at boot (they read
the firmware defaults 1 / 0 and are not user values). That gives "Preflight Fail: Found 0 compass", which blocks
arming. User OK'd the pin: applied both as user values with `px4_params.py apply --force` + `param save` at
~16:05 (they now show as saved, `+`), now also in `kakuteh7_px4_airframe_pin.params`. After a reboot:
`SYS_HAS_MAG 0`, `CBRK_BUZZER 782090`, `SENS_IMU_MODE 1`, accel 6953225 / gyro 2490402, no compass fail.
The FC's USB MAVLink once went silent (0 bytes in 4 s, no laptop USB reset) until the cable was replugged.

## 2026-12-04: SB middle position Altitude -> Stabilized

User request. `COM_FLTMODE3/4` 1 -> 8 (`real/params/kakuteh7_px4_mid_stabilized.params`), saved ~16:05; backup
`fc_backup/kakuteh7_px4_1170_20261204_1604.params`. `SB` (ch6) is now up Position / middle Stabilized / down Land.

## 2026-12-04 19:37: PB04 firmware 1.1.6 check and EKF2/driver optimization

PB04 updated to firmware 1.1.6 on Windows (`<Agreement:N>` now persists, MAVLink gyro = NaN, MAVLink
out-of-range distance = 0 cm / 0.0 m, continuous PAA3905 SQUAL in both BAMU and PX4 modes; MAVLink
`DISTANCE_SENSOR` still truncated to 14 B with `signal_quality = 0`; rate still ~50 Hz; flow step still
1928 urad / 20 ms = 0.0964 rad/s) and plugged back into the Kakute H7.

**Initial bench check (before changes):**
- The `pb04` driver (`SENS_PB04_CFG 300`, `MAV_1_CONFIG 0`) automatically switched the module back from
  MAVLink to BAMU (`<Agreement:0>`), and fw 1.1.6 saved it. BAMU stays preferred over MAVLink because
  byte 15 provides real dTOF confidence (`22-100 %` live; 100 % on the legs) vs always-0 in MAVLink,
  and 18 B frames save ~5.5 ms wire time vs ~82 B MAVLink.
- Live 5 s sample (still on legs at 0.198-0.200 m, FC rate max 0.0015 rad/s): 49.6 Hz (`20.17 ms` avg),
  SQUAL `81-103` (med 91), dTOF confidence `100 %`, raw step `1928 urad` (`0x0788` / `0xFFFFF878`).
  On the smooth bench at 0.20 m still flow std was `0.26-0.68 / 0.38-1.20 rad/s` (max `3.73 rad/s`),
  which triggered `Preflight Fail: horizontal velocity unstable` on the ground.
- **SQUAL variance bug exposed:** under `EKF2_OF_QMIN 15`, `EKF2_OF_N_MIN 0.15`, `EKF2_OF_N_MAX 0.50`,
  PX4 `calcOptFlowMeasVar()` linearly maps `quality = 91` (real SQUAL, vs old constant `245`) to
  `sigma = 0.389 rad/s` (`observation_variance = 0.147` live, vs `0.027` at `q=245` — **5.6x higher**),
  weakening velocity fusion and widening the 3-sigma gate 2.3x.

**Offline fit on PB04 BAMU flight logs (`log67_flight.ulg`, `log77`, `log82`, `sess152_log100_rock.ulg`):**
- **Delay (`EKF2_OF_DELAY`):** unbiased IMU-dv vs flow-dv (0.6 s window, h > 0.6 m) and pure rock:
  `sess152_rock` best **25 ms** (corr 0.964/0.974), `log67` **25-30 ms** (dv rms `0.453` vs `0.675 m/s`
  at 100 ms), `log77` **10-20 ms** (`0.101-0.104` vs `0.312 m/s`, corr `0.986` vs `0.882`), `log82`
  **20-30 ms** (`0.318` vs `0.404 m/s`). Since PX4 subtracts `dt_ekf_avg/2 = 5 ms` in
  `estimator_interface.cpp`, `EKF2_OF_DELAY = 20 ms` gives 25 ms total shift and cuts simulated airborne
  `> 0.5 rad/s` innovations `12.9 -> 6.5 %` (`log67`) and `6.1 -> 1.5 %` (`log77`).
- **Scale (`SENS_FLOW_SCALE`):** unbiased regression at 20-30 ms gave `0.905` (`log67`, n=2986),
  `0.883` (`log77`, n=132), `0.870` (`log82`, n=1223) -> mean `0.886`; `0.90` kept.
- **Steady hover noise:** `log77` std `0.098/0.103` (robust `0.083/0.091`), `log82` `0.154/0.156`
  (robust `0.098/0.085`), `log67` `0.223/0.133` rad/s.
- **dTOF confidence (`PB04_CONF_MIN`):** across 103,427 flight samples (`log67`/`77`/`79`/`80`/`82`),
  99.95 % of floor returns had `confidence = 100 %`; `< 50 %` occurred only on 27 glint/edge/pre-dropout
  samples in `log67` (0 in `log77`/`79`/`80`/`82`).

**Applied (`real/params/kakuteh7_px4_pb04_fw116_opt.params`):**
- Backup: `real/params/fc_backup/kakuteh7_px4_1170_20261204_1937.params` (924/924).
- Changed: `EKF2_OF_DELAY` `100 -> 20.0 ms`, `EKF2_OF_QMIN` `15 -> 25`, `EKF2_OF_N_MIN` `0.15 -> 0.10`,
  `EKF2_OF_N_MAX` `0.50 -> 0.22`, `PB04_CONF_MIN` `-1 -> 50 %`, `SENS_FLOW_MAXR` `8.0 -> 7.4 rad/s`.
- Verified after `param save` + reboot: all 6 match; `pb04 status` 352 frames / 0 bad, `20.12 ms` avg
  (49.7 Hz), `<Agreement:0> sent 0` (BAMU persisted), `PB04_CONF_MIN 50`, confidence `100 %`;
  `ekf2 status` 1 instance (`dt 0.0100 s`), `sensor_selection` accel `6953225` (BMI088) + gyro `2490402`
  (ICM-42688P), `control_allocator` 4 actuators; `estimator_aid_src_optical_flow` `observation_variance`
  dropped `0.147 -> 0.0344-0.0348` (`fused: True`); `estimator_aid_src_rng_hgt` `fused: True`.

**Voice-guided bench test on fw 1.1.6 (`~/Documents/log_bay/kakute_20261130/flowbench_pb04_fw116_20261204.json`, 19:47–19:49):**
`pb04 status` after test: `35,757` frames, `0` bad, `20.18 ms` avg (`49.55 Hz`), `<Agreement:0> sent 0`,
`no-return frames 0`, `confidence min 0 max 100`, `PB04_CONF_MIN 50`.

| Phase | Height | Flow std (x / y) or rock fit | SQUAL min / med / max | dTOF `signal_quality` |
|---|---:|---|---:|---|
| `texture_still` (9.6 s settled) | `0.55 m` | std `0.066 / 0.037 rad/s`, p90 `0.087 / 0.087` | `94 / 104 / 116` | `100` (496/496) |
| `texture_rock` (1254 > 0.3 rad/s) | `0.63–1.38 m` (med 1.00) | **`ROT 0` rms `0.319 rad/s`**, corr `0.97 / 0.97`, gain `+1.19 / +1.17`, **delay fit `25 ms`** (next best `ROT 8` `1.419`) | `87 / 109 / 133` | `100` (1487/1487) |
| `white_still` (9.9 s settled) | `0.20 m` | std `0.380 / 0.426 rad/s`, p90 `0.607 / 0.694` (~7x noisier) | `77 / 88 / 101` | `100` (496/496) |
| `far` (`> 6 m`) | `0.00 m` (496/496) | std `0.048 / 0.053 rad/s` | `108 / 117 / 128` | **`0` / rejected (496/496)** (`MAVLink sq=1`) |
| `back` (bench) | `0.20 m` | std `0.401 / 0.535 rad/s` | `83 / 93 / 103` | `100` (297/297) |

Takeaways:
- **`SENS_FLOW_ROT 0`** and **`EKF2_OF_DELAY 20 ms`** (delay fit `25 ms` = `20 + 5 ms`) are both confirmed on fw 1.1.6.
- **`PB04_CONF_MIN 50` works as the fw 1.1.6 no-return fix without reflashing:** BAMU 1.1.6 sends `distance_mm = 0`
  and `confidence = 0` on no-return, so `PB04_CONF_MIN 50` marks all 496/496 `far` frames `signal_quality = 0`
  (engaging `EKF2_RNG_QLTY_T = 1.0 s`) with 0 false rejections across all 2,776 valid readings. Minor: `PB04.cpp`
  still publishes `flow.distance_m = 0.0` (not `NaN`) during `far` because `no_return` only checks `>= 5000 mm`;
  EKF2 ignores `flow.distance_m` while `distance_sensor` updates, so only fix if rebuilding firmware anyway.
- **Plain white sheet:** noise jumped ~7x (`0.38/0.43` vs `0.066/0.037 rad/s`), yet SQUAL only dropped to `77–101`
  (med 88), overlapping `texture_rock` (`min 87`). SQUAL cannot reject a white floor; keep flying over texture
  (and/or VIO/lidar).
- **Flight-verified (`data_bench/fclog/log85_20000101_070920.ulg`, 2026-12-04 night, `422.7 s` airborne at `0.92 m` median HAGL):**
  - `estimator_aid_src_optical_flow` (`n = 4,227` airborne): **99.74 % fused** (`0.26 %` rejected), `observation_variance`
    median **`0.0303`** (`sigma = 0.174 rad/s`, confirming the bench SQUAL fix in real flight), flow innovation std
    `0.088 / 0.068 rad/s`.
  - `distance_sensor` (`n = 20,947` airborne, `50 Hz`): `signal_quality = 100` on **100.0 %** of samples (`0` drops,
    `PB04_CONF_MIN = 50` caused zero false rejections over the real hall floor).
  - Dual-IMU in-flight check: selected BMI088 accel (`IMU[1]`, `6953225`) airborne vibration metrics mean **`0.275 m/s^2`**
    vs unselected ICM-42688P (`IMU[0]`, `2490402`) `1.116 m/s^2` (**4.1x cleaner**), EKF `vz` mean **`-0.007 m/s`**,
    `0` airborne `vxy/z/vz/hdg` resets.
  - Flown MPC limits recorded in `log85` (`MPC_TILTMAX_AIR = 15.0 deg`, `MPC_ACC_HOR = 1.5 m/s^2`, `MPC_JERK_AUTO = 2.0 m/s^3`,
    `MPC_XY_VEL_P_ACC = 1.8`, `MPC_XY_VEL_I_ACC = 0.4`) now also parameterise `FC_PX4` in `rl/rlnav/env.py`.


## 2026-12-05 evening: Afternoon flight `log86` hardware audit (Motor 1 cross-flight comparison, BMI088 bias, `#28093` flash stall, and `EKF2_HGT_REF=2` baro drift fix)

Audit of `data_bench/fclog/log86_20000101_070604.ulg` (`sess165/log100.ulg`, `211 s` airborne `140.70-351.60 s`, ended by Motor 1 cutout at `351.60 s`, pilot kill `352.00 s`, floor hit `352.30 s` at `roll +27.9 deg`, `az -19.7 m/s^2`, disarm `361.73 s`) compared across `log67`, `log77`, `log82`, and `log85` (the only flight >3 min where Motor 1 did not fail):

**1. Motor 1 (front-right, FC output 4 / TIM2 CH3) cross-flight forensic comparison:**

| Flight (`data_bench/fclog/`) | Date / ESC fw | Air time | Outcome | Mean M1/M2/M3/M4 | Yaw split `(M1+M2)-(M3+M4)` | M1 jitter RMS / p99 20 ms step | `imu0` vib / `imu0_T` max | `|dV|` p95 / max | Energy |
|---|---|---:|---|---|---|---|---|---|---:|
| `log67_flight.ulg` | 2026-12-02 / BLHeli_S 16.7 | `176 s` | **M1 FAIL** | `0.459/0.491/0.464/0.471` | `+0.015` | `0.0365 / 0.145` | `1.39 m/s^2` / `54.7 C` | `1.34 / 2.38 V` | `14.1 Wh` |
| `log77_20000101_070209.ulg` | 2026-12-03 / Bluejay 0.21 | `124 s` | OK | `0.386/0.453/0.448/0.422` | `-0.031` | `0.0169 / 0.064` | `1.47 m/s^2` / `60.6 C` | `1.38 / 2.41 V` | `9.8 Wh` |
| `log82_20000101_071444.ulg` | 2026-12-03 / Bluejay 0.21 | `299 s` | **M1 FAIL** | `0.517/0.483/0.427/0.426` | `+0.146` | `0.0252 / 0.088` | `1.65 m/s^2` / `65.1 C` | `1.39 / 2.41 V` | `24.8 Wh` |
| `log85_20000101_070920.ulg` | 2026-12-04 / Bluejay 0.21 | `428 s` | **OK** | `0.390/0.453/0.494/0.456` | `-0.108` | `0.0086 / 0.028` | `1.12 m/s^2` / `69.7 C` | `1.44 / 2.71 V` | `36.0 Wh` |
| `log86_20000101_070604.ulg` | 2026-12-05 / Bluejay 0.21 | `211 s` | **M1 FAIL** | `0.385/0.456/0.480/0.448` | `-0.087` | `0.0086 / 0.026` | `1.01 m/s^2` / `61.2 C` | `1.51 / 2.34 V` | `17.5 Wh` |

- **Exact `log86` cutout trace**: steady hover (`10 s` after descending `1.23 -> 0.88 m`), zero stick input, zero EKF reset. Battery current dropped `22.23 A (351.51 s) -> 9.31 A (351.72 s) -> 0.00 A (351.92 s)` while `M1` (`actuator_outputs[3]`) climbed `857 -> 1260 -> 1960 -> 1999` (`control[0] -> 1.000`).
- **Why `log85` survived while `log86` failed**: `log85` and `log86` had **identical** flight-control parameters (only `BAT1_R_INTERNAL`, `COM_FLIGHT_UUID`, `LND_FLIGHT_T_LO` differed), identical M1 command (`0.390` vs `0.385`, M1 was the *lightest* loaded motor), identical jitter (`0.0086` rms), and `log85` flew **2x longer** (`36.0` vs `17.5 Wh`) and **8.5 C hotter** (`69.7` vs `61.2 C`). M1 failed across both BLHeli_S 16.7 (`log67`) and Bluejay 0.21 (`log82`, `log86`).
- **Verdict**: intermittent hardware fault on the Motor 1 power/signal path (4-in-1 ESC channel 1 MOSFET/gate driver/DShot pad, phase solder joint/bullet, or Motor 1 winding). Also check ESC main low-ESR capacitor (`|dV|` p95 `1.34-1.51 V` across all 5 flights) and arm twist in the T-joints (yaw split flipped `+0.146` in `log82` to `-0.108 / -0.087` in `log85`/`log86`). **Do not fly again before hardware isolation** (swap M1 with M3 motor, inspect ESC ch 1 solder joints/signal pad, or replace 4-in-1 ESC).

**2. BMI088 (`imu1`, `6953225`) X-axis offset & live PX4 v1.17 `#28093` flash erase stall:**
- BMI088 read `[-0.44, -0.01, -9.80] m/s^2` on the level floor at `t = 5 s` vs ICM `[-0.08, -0.08, -9.87]`, hidden until the `245-260 s` 360 deg yaw turn made X accel bias observable (`acc_bias[0]` moved `+0.123 -> -0.355 m/s^2`, triggering `Preflight Fail: High Accelerometer Bias` at `276.85 s`). PX4 automatically committed `CAL_ACC1_XOFF: -0.058 -> -0.416` on disarm at `361.74 s` (verify level accel cal on next bench check).
- `320 ms` after disarm (`361.73 s`), that parameter commit triggered PX4 v1.17's STM32H7 sector-15 inline flash erase (`#28093`), stalling `/fmu_imu` for **`1,561.1 ms`** at `362.06 s` (post-disarm only; safe in flight since no param saves happen while armed).

**3. Thermal baro drift (`-2.90 m` in `log86`) & verified `EKF2_HGT_REF=2` fix (`real/params/kakuteh7_px4_rng_hgt_ref.params`, NOT applied):**
- In `log86`, `imu0_T` rose `32.7 -> 61.9 C` and baro drifted `-2.90 m`, dragging `ekf_z` `+1.00 -> -1.67 m` (same `-2.06 m` in `log85`) because `EKF2_HGT_REF = 0` (Baro) freezes `HeightBiasEstimator` on the barometer.
- PX4 v1.17 SITL A/B test (`x500_full + pos_supervisor`, `--baro real`, `45 s` waypoint flight, `+74.6 m` baro drift):

| Config (`EKF2_BARO_CTRL=1`) | `baro_alt_drift` | `ekf_z_drift` (max `|err|`) | `z / vz` resets | `baro_bias` | Flight / Landing |
|---|---:|---:|---:|---|---|
| `EKF2_HGT_REF=0, EKF2_RNG_CTRL=2` (`log86` baseline) | `+23.91 m` (aborted) | **`-23.015 m`** (`41.291 m`) | `1 / 1` | `none` (frozen) | FAIL (`rc=1`) |
| `EKF2_HGT_REF=2, EKF2_RNG_CTRL=1` (`Conditional`) | `+73.27 m` | `+0.020 m` (`0.239 m`) | **`9 / 9`** (switched mid-move) | `0.349 -> 1.311 m` | PASS, bad resets |
| **`EKF2_HGT_REF=2, EKF2_RNG_CTRL=2`** (`Enabled`, 2/2 runs) | **`+74.59 / +74.64 m`** | **`-0.030 / -0.028 m`** (`0.264 / 0.257 m`) | **`0 / 0`** | **`0.31 -> 85.3 m`** | **PASS (`landed=1`, `0` warns)** |

- Prepared `real/params/kakuteh7_px4_rng_hgt_ref.params` (`EKF2_HGT_REF 0 -> 2`, keeping `EKF2_RNG_CTRL 2` and `EKF2_BARO_CTRL 1` so `fuseVerticalPosition()` keeps `_time_last_hgt_fuse` fresh without the `BARO_CTRL=0` `vz`-reset bug). **Applied to the real FC on 2026-12-07 (below).**


## 2026-12-07: 3-Motor Emergency Spinning Landing (`FT_3MOT_EN`) — System ID, `39/39` SITL/ULog verification, Kakute H7 flash & Jetson DDS bench check

Built and verified a low-altitude (`1.05–4.0 m`) 3-motor emergency spinning landing system in an isolated worktree (`/home/neifui/Desktop/jetson_wt_3motor`, branch `feat/px4-3motor-land`), then cross-compiled for Holybro Kakute H7 v1.5 and deployed to both FC and Jetson (topic doc: `docs/3motor-emergency-landing.md`).

**1. Real ULog System ID (`log67`, `log79`, `log80`, `log82`, `log83`, `log85`, `log86`):**
- Pooled hover throttle (`88,701` motor samples): `0.447` at `15.2 V` (`-0.0207 / V`), HTE `0.446` at `15.2 V` (`log85` quiet hover: `m_avg = 0.450`, `HTE = 0.454`, `14.99 V`, `20.51 A`; `sensor_combined` quiet hover std `acc = [0.143, 0.212, 0.249] m/s^2`, `gyr = [0.028, 0.027, 0.023] rad/s`).
- Measured real Motor-1 cutout spin-down time constants (linear-`u` fit): `205 ms` (`log67`, `r2=0.987`), `160 ms` (`log82`, `r2=0.993`), `175 ms` (`log86`, `r2=0.985`); `t_onset = 1435.67 s` (`log67`), `306.48 s` (`log82`), `351.66 s` (`log86`).
- Reproduced the exact unpatched `log67` failure mode in Gazebo `t810_loaded_full` (`3.087 kg`): killing 1 motor drove `Vz = 2.51–3.03 m/s`, `13.8–180.0 deg` post-touchdown flips, and `109.9–135.6 g` impacts.

**2. Firmware design & frozen Cycle 5f verification (`logs/3motor_land/m5_tier4_final/report.md`: `39/39 PASS, 0 FAIL`):**
- Implemented `FT_3MOT_EN` + 28 tuning params (`FD_ACT_MOT_RPM` + `FT_3MOT_*`) across `FailureDetector` (sensorless 3-axis roll/pitch/thrust deficit + CUSUM), `mc_att_control` + `mc_rate_control` (reduced-attitude primary-axis control tilted `FT_3MOT_PTILT=14.0 deg` toward the failed motor + gyroscopic feedforward, `FT_3MOT_RATE_I=0`), `control_allocator` (`yaw_weight=0`, failed motor forced to `0`, `CA_R0..3_SLEW` bypassed to `0` on fault), `mc_pos_control` (`FT_3MOT_DESC_VZ=0.80 m/s`, `FT_3MOT_TILT_MX=10.0 deg`), `ekf2` (`isSpinHardened()` halts EV/mag/bias fusion on fault or `|wz| > 6 rad/s`), `commander` (`250 Hz` tilt-compensated PB04 proactive near-ground motor cut `FT_3MOT_CUT_H=0.170 m`, `FT_3MOT_CUT_VZ=1.00 m/s`, `FT_3MOT_IMP_G=3.3 g0` fallback), and `failsafe` (non-deferrable `Action::Descend`).
- Offline replay across all `9/9` real ULog slices (`log67`, `log79`, `log80`, `log82_clean/fail`, `log83`, `log85`, `log86_clean/fail`): **`0` false positives**, real Motor-1 isolation latency `61.2 ms` (`log82`), `85.4 ms` (`log86`), `108.5 ms` (`log67`).
- Closed-loop SITL (`t810_loaded_full`, `3.087 kg`):
  - `1.8 m` (`8/8`, `M1..4` × 2 seeds): detect `88–108 ms`, proactive cut `-68..-36 ms` pre-touchdown at `0.06–0.09 m` AGL, final tilt `0.004–0.04 deg`, stabilized spinning tilt `14.4–22.0 deg`, touchdown `Vz = 0.61–0.87 m/s`, XY drift `0.16–1.10 m`, steady `wz = 12.2–13.8 rad/s`, impact `8.0–10.8 g`.
  - `4.0 m` (`8/8`, `M1..4` × 2 seeds): detect `88–108 ms`, cut `-68..-48 ms` at `0.06–0.08 m`, final tilt `0.01–0.07 deg`, `Vz = 0.43–0.91 m/s`, XY drift `0.12–1.12 m`, steady `wz = 16.9–18.3 rad/s`.
  - `1.05 m` indoor `log67`-twin (`4/4`): detect `96–108 ms`, cut `-68..-32 ms` at `0.06–0.09 m`, final tilt `0.01–0.05 deg`, `Vz = 0.73–0.95 m/s` (vs `2.51–3.03 m/s` unpatched), XY drift `0.17–1.08 m`, steady `wz = 9.2–10.5 rad/s`.
  - `1.0 m/s` move + `1.5 m/s^2` gust (`2/2`): detect `88–100 ms`, final tilt `0.11–0.20 deg`, `Vz = 0.56–0.62 m/s`, XY drift `1.82–1.86 m`.
  - Partial `20%` thrust (`2/2`): detect `124 ms` (`92 ms` phys), final tilt `0.02–0.03 deg`, `Vz = 0.70–0.74 m/s`, XY drift `0.14–0.17 m`.
  - Healthy 4-motor aggressive flights (`2/2`, default + `CA_R0..3_SLEW=0.08`): `0` false positives; `32/32` `ctest`, `43/43` unit tests, `0/3,312` FP sweep; `0` EKF2 resets and `ground_active_cmd_max = 0.00` across all `24/24` fault runs.

**3. Kakute H7 v1.5 build, flash, parameter application, and Jetson bench verification:**
- Clean-built `holybro_kakuteh7_default` with `usart3_tel3.patch` + `usart1_dma.patch` + all Kakute H7 patches + 3-motor FTC: `0` errors, `.bin = 1,623,256 B` (`88.46%` flash, `80,680 B` under the `1,703,936 B` bootloader limit). Exported `real/firmware/px4_kakuteh7/px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_3mot_20261207.px4` (`SHA-256 c6b326e0...8852`) + `3motor_ftc_v1.17.0_kakuteh7.patch` (`154 KB`) + `kakuteh7_v1.17.0_full_3motor_20261207.patch` (`190 KB`).
- Backed up FC params (`924/924`) to `real/params/fc_backup/kakuteh7_px4_1170_20261207_1743.params`, flashed via `px_uploader.py` (`Verify 100.0%`, `25.844 s`), applied `real/params/kakuteh7_px4_3motor_land.params` (`FT_3MOT_EN=1`, `EKF2_OF_TERR=0`, `CA_R0..3_SLEW=0.08`) and `real/params/kakuteh7_px4_rng_hgt_ref.params` (`EKF2_HGT_REF 0 -> 2`), saved and rebooted.
- Live FC bench check (props OFF, `415 s` uptime after clean power cycle): `Build Dec 7 2026 17:40:28`, `SENS_IMU_MODE=1` via SD `config.txt`, `ICM42688P` gyro `7915.6 Hz FIFO` (`0` gaps), `BMI088` accel `100.0 Hz` (`0` gaps), `PB04` `/dev/ttyS4` `21,756` frames / `0` bad (`49.55 Hz`, conf `100%`), `ekf2:0 dt=0.0100 s` (`230.4 us` avg, `0` missed IMUs), `GPS` opened `/dev/ttyS2`, `dshot` outputs `104/102/103/101`, `battery_status` live (`16.57 V`, `0.42–0.58 A`, `BAT1_V_CHANNEL=-1`, `BAT1_I_CHANNEL=-1`), `failure_detector_status` `fd_motor=False` / `motor_failure_mask=0`, CPU `47.3%` (`52.0%` idle).
- **Transient `BAT1_V_CHANNEL=49` / `BAT1_I_CHANNEL=26` diagnosis**: immediately after applying params at runtime (before power cycle), `BAT1_V_CHANNEL` read `49` in `runtime_defaults` and froze `battery_status` at `t = 0.999 s`. Checking backup history proved this is an existing upstream PX4 v1.17.0 `DynamicSparseLayer::_grow()` heap race (already seen on Dec 2 firmware: `20261203_1918 BAT1_I_CHANNEL=26`, `20261203_2036 BAT1_V_CHANNEL=49`, `20261204_1937 BAT1_I_OVERWRITE=27`, `20261207_1743 BAT1_I_CHANNEL=26` pre-flash; fixed in PX4 v1.18 `02ecfd477` + `1c3295965`). Clean power cycle restored `BAT1_V_CHANNEL=-1` / `BAT1_I_CHANNEL=-1` and live `100 Hz` `battery_status`. Always reboot after changing params and verify live battery voltage before arming.
- **Jetson Nano sync & live TEL1 DDS smoke**: `real/jetson/sync.sh` (`23/23` files in sync, `py_compile` clean) + `hall_flight_map_20261205_r11.npz` copied to `~/drone_ws/data/`. Live `MicroXRCEAgent` on CP2102 (`921600` baud) inside `drone-ros:vio` received `vehicle_angular_velocity 82.6 Hz`, `vehicle_acceleration 33.6 Hz`, `vehicle_local_position_v1 17.0 Hz` (`xy_ok=True`, `z_ok=True`, `dist_bottom=0.182 m`), `battery_status_v1` (`16.554 V`, `0.524 A`, `93.0%`), `vehicle_status_v1` (`failsafe=False`, `fd=0`).
- **SD logger, clean backup & `preflight.py` (`data_bench/flight_sessions/20261207_181306`)**: appended `failure_detector_status 0 0` to `/fs/microsd/etc/logging/logger_topics.txt`, dumped clean post-reboot `956/956` params to `real/params/fc_backup/kakuteh7_px4_1170_20261207_post3mot.params` (`BAT1_V_CHANNEL=-1`, `BAT1_I_CHANNEL=-1`, `FT_3MOT_EN=1`, `EKF2_HGT_REF=2`, `EKF2_OF_TERR=0`, `CA_R0..3_SLEW=0.08`), and ran `preflight.py`: all FC hardware checks `OK` (`CPU 45%`, `16.52 V / 0.48 A`, level `roll -1.2 / pitch +1.5 deg`, PB04 `19 cm` / flow qual `144`, EKF2 att/vel/pos `OK`, smooth-move profile `8/8` match).
- **Not verified yet**: props-off `preflight.py motortest`, Motor 1 hardware fault isolation, full Jetson VIO flight stack test, and props-on flight.

## 2026-12-07 evening: `log94` flight audit (7.3 min clean flight, 2× `1000 uF 35 V` caps, IMU thermal, landing optimization & `pos_supervisor` OdometryParser fix)

First real flight on the 3-motor FTC firmware (`data_bench/fclog/log94_20000101_071050.ulg`, `44.97 MB`, `0` dropouts; dashboard `flight_sessions/20261207_181438/console.jsonl`; Jetson `rec_20261207_112145`, `pos_supervisor_20261207_112013.csv`, `pos_lidar_20261207_112013.csv`):
- **Flight result**: `440.0 s` airborne (`207.76–647.72 s`), `35.4 Wh`, **`0` crashes**, **`0` failsafes**, **`0` airborne EKF resets** (`xy/vxy/z/vz/hdg = 0`), **`0` 3-motor false positives** (`failure_detector_status` `fd_motor = 0`, offline residual replay `res_false_positives = 0`, peak healthy `0.1335 < FT_3MOT_GATE 0.145`).
- **`EKF2_HGT_REF = 2` height hold**: raw SPA06 baro drifted `-1.81 m` ground-to-ground while EKF height held `1.22 m` with only **`-0.031 m`** ground-to-ground drift (`rng_hgt` / `baro_hgt` / `ev_pos` / `ev_yaw` all `100%` fused).
- **2× `1000 uF 35 V` low-ESR caps (Chongx) + `CA_R0..3_SLEW = 0.08 s`**: battery voltage ripple `|dV|` dropped **`-47% to -51%`** (`med 0.260 V`, `p95 0.744 V`, `max 1.188 V` vs `0.49–0.54 / 1.34–1.51 / 2.00–2.73 V` across `log67–86`), current ripple `|dA|` p95 dropped `6.0–7.1 -> 5.10 A`, M1 `10 ms` RMS / `20 ms` p99 step dropped to `0.0061 / 0.0158` (`-40%` vs `log85`), mean motors `0.441/0.448/0.447/0.466` (yaw split `-0.024`).
- **IMU thermal & vibration**: `ICM-42688P` `42.3 -> 44.9 -> 63.3 C` (`+17.8 C`, accel vib `0.702 m/s^2`, `0` clips; still gyro drift `+1.40/+1.68/+1.80 mrad/s` tracked cleanly by EKF); external `BMI088` vib **`0.189 m/s^2`** (`3.7x` cleaner, `0` clips, `d(BMI-ICM)` accel slope `-3.7 mm/s^2/C`, still drift `< 0.08 m/s^2`; driver does not publish BMI088 die temp -> `NaN`). `EKF acc_bias_Y` hit the `+0.400 m/s^2` clamp from hovering at constant `-9.6 deg` yaw (`roll +2.0..+2.5 deg` unobservable coupling, not BMI088 thermal drift). `SPA06` baro temp hit PX4's `60.0 C` `TEMPERATURE_MAX_CELSIUS` clamp at `t = 370 s`.
- **Jetson localization**: `pos_supervisor.py` ran `10.00 Hz` (`0` gaps `> 250 ms`, `97.76%` LiDAR ICP, `1.99%` VIO, `0.26%` holdover, `0%` dropouts, `innov_m` med `0.037 m` / p95 `0.124 m`), `obstacle_distance` `8.02 Hz` (max gap `358 ms`, `0` gaps `> 1 s`), `rs_ir_pub` `15.0 Hz` clean + `15.0 Hz` depth (`4` total drops vs `3,476` in `log86`, `0` stalls).
- **Fixes applied after `log94` audit**:
  1. **Landing optimization (`real/params/kakuteh7_px4_land_opt.params`, applied & verified after reboot)**: under `EKF2_HGT_REF = 2`, EKF2 leaves `dist_bottom_valid = 0`, so `FlightTaskAuto` skipped `MPC_LAND_CRWL (0.28 m/s)` and landed at `MPC_LAND_SPEED (0.60 m/s)`, delaying `ground_contact` by `1.0 s` while XY control tilted to `+14.5 deg` roll before pilot Kill. Applied `MPC_LAND_SPEED 0.60 -> 0.30 m/s`, `MPC_THR_HOVER 0.35 -> 0.45`, `LNDMC_TRIG_TIME 1.0 -> 0.75 s` (backup `kakuteh7_px4_1170_20261207_1919_prelandopt.params`; post-reboot verified `BAT1_V_CHANNEL = -1`, `BAT1_I_CHANNEL = -1`).
  2. **`pos_supervisor.py` `OdometryParser` startup race fix (synced to Jetson)**: `log94` `vio_live.log` showed `no vehicle_odometry after 1.5 s -> falling back to vehicle_attitude + vehicle_angular_velocity` because `1.5 s` timed out before `MicroXRCEAgent` finished connecting, leaving BOTH `on_odom` and `on_att`/`on_ang_vel` active (`441 Hz` wakeups + shared `st_gyro`). Fixed to start the `1.5 s` timer only after the first `vehicle_local_position` arrives and to destroy `odom_subs` + guard `on_odom` if fallback ever triggers.
  3. **Switched default map to `hall_flight_map_20261205_r11.npz` (`rmax = 11.5 m`, `7,689` occ)** in `real/laptop/flight_console.py`, `docs/flight-console.md`, and `jetson:~/drone_ws/data/.vio_args.json`.
  4. **Battery current & capacity calibration (`real/params/kakuteh7_px4_bat_cal.params`)**: balance-charging the 4S Ovonic 5200 mAh pack from `15.1 V` rested to `16.80 V` FULL put back `3,169 mAh` (minus `~380 mAh` for `log94`'s `16.52 -> 16.80 V` start offset = `~2,789 mAh` vs `2,401 mAh` logged → `1.162x` low, true hover `~22.5 A` / `337 W`, `109 W/kg`, usable capacity `~4,500 mAh`). Applied `BAT1_A_PER_V 17.0 -> 19.8`, `BAT1_CAPACITY 3300 -> 4500 mAh`, `BAT_AVRG_CURRENT 15.0 -> 22.5 A` (backup `kakuteh7_px4_1170_20261207_2020_prebatcal.params`).

## 2026-12-07 night: `log95` moving + 360° yaw flight (`390 s`, `r11` map, `OdometryParser`, smooth Auto Land, loose `CUR` pin caught, `SB` -> `Altitude / Land / Position`)

First moving + full-360° yaw flight on the 3-motor FTC firmware + `hall_flight_map_20261205_r11.npz` + `OdometryParser` + optimized landing (`data_bench/fclog/log95_20000101_070840.ulg`, `36.33 MB`, `0` dropouts; dashboard `flight_sessions/20261207_202506/console.jsonl`; Jetson `rec_20261207_132547`, `pos_supervisor_20261207_132531.csv`, `pos_lidar_20261207_132531.csv`, live IR/depth snaps in `data_bench/rec_20261207_132547/ir_depth_snap/`):
- **Flight & maneuver envelope**: `390.0 s` airborne (`128.09–518.05 s`), `0` crashes, `0` failsafes, `6.45 × 4.07 m` XY span, `0.77 m/s` max speed, full `360°` yaw (`-180..+180 deg`, max `41.8 deg/s`), climbs up to `2.57 m` AGL, roll/pitch `[-6.8..+8.6] / [-7.3..+7.1] deg`.
- **3-motor FTC (`FT_3MOT_EN = 1`)**: `0` false positives (`fd_motor = 0`, `motor_failure_mask = 0`), even through a takeoff `Stabilized -> Position` jump where `M2` hit `1.00` (`t = 129.1 s`); offline residual replay `PASS` (`0` FP).
- **Optimized Auto Land (`MPC_LAND_SPEED=0.30, MPC_THR_HOVER=0.45, LNDMC_TRIG_TIME=0.75`)**: descended smoothly at `0.30–0.37 m/s`, touched down at `516.35 s` (`vz 0.01 m/s`), `ground_contact` at `517.25 s`, `maybe_landed` at `517.85 s`, `landed` at `518.45 s`, auto-disarmed at `519.31 s` with **max floor tilt `0.6 deg`** (vs `14.5 deg` before Kill in `log94`).
- **EKF2 & thermal**: `EKF2_HGT_REF = 2` held `-0.020 m` ground-to-ground height drift against `-2.22 m` raw baro drift (`0` `vxy/z/vz/hdg` resets, `1` `xy` reset). The 360° yaw turn cleanly broke `log94`'s `acc_bias_Y = +0.400` clamp (`acc_bias_X/Y` settled at `+0.097 / +0.048 m/s^2`, auto-committing `CAL_ACC1 [-0.416,-0.037,0.059] -> [-0.316,0.008,-0.190]` on disarm). `ICM-42688P` `34.0 -> 43.3 -> 66.7 C`, `BMI088` accel vib `0.191 m/s^2` (`0` clips), 2× `1000 uF` cap `|dV|` p95 `0.783 V`.
- **Jetson `OdometryParser` + `r11` map**: **`0` OdometryParser fallbacks** (`98 Hz` `/fmu/out/vehicle_odometry` all flight), `hall_flight_map_20261205_r11.npz` (`7,689` occ, `rmax 11.5 m`) held `97.6%` rank-3 ICP (`98.1%` med inliers, `innov_m` med `0.064 m`), `pos_supervisor` `0` gaps `> 250 ms`, `obstacle_distance` `8.06 Hz` (max gap `343 ms`, `0` gaps `> 1 s`).
- **Hardware fault caught — floating/loose ESC `CUR` wire**: pre-arm disarmed current read `16.09 A` (vs `0.52 A` in `log94`) and tracked `VBAT` downward (`16.1 -> 13 A`) during flight with an intermittent `22–26 A` jump at `225–275 s` (causing logged `2,316 mAh` / `16.02 A` despite full `16.8 -> 15.1 V` discharge). Inspect/reseat the 8-pin ESC-to-FC `CUR` pin.
- **Mode switch updated (`real/params/kakuteh7_px4_fltmode_alt_land_pos.params`)**: changed `SB` (ch6) from `Position / Stabilized / Land` to **`Altitude (up, 1) / Land (middle, 11) / Position (down, 2)`** to remove the `Stabilized` middle-position raw-throttle jump (backup `kakuteh7_px4_1170_20261207_2046_prefltmode.params`).

## 2026-12-09: `log127` (2026-12-08 19:27 flight) and `log128` (dark flight, motor 2 loss + 3-motor landing fall)

Both pulled over the Kakute's USB-C (`data_bench/fclog/log127_20000101_071048.ulg` `43.7 MB` = `sess203`,
`log128_20000101_070108.ulg` `4.5 MB` = `sess204`). Note: on v1.18 the USB port stays silent until the laptop sends
a MAVLink HEARTBEAT (SYS_USB_AUTO protocol sniffing); a listen-only pymavlink script sees nothing.

**`log127` = the 19:27-19:32 flight** (DDS time offset puts arming at 19:27:25, `290 s` airborne, `EKF2_EV_CTRL 9`):
- EKF followed VIO closely: EV position innovation `< 0.25 m` all flight, `12` EKF xy resets, the largest `0.08 m`.
  The "0.2-0.4 m EKF step per re-anchor" claim is **not** in the log. VIO itself has no position jump `> 0.08 m`
  beyond its own velocity.
- VIO gaps: `14.9 s` at `413.9 s` and `7.3 s` at `580.1 s` (both during full-stick yaw, `MPC_MAN_Y_MAX` still `50`),
  `2.3 s` at `469.0 s`; flow held the EKF through them (flow fused `93 %` airborne).
- Position-hold error per hover segment: median `0.03-0.15 m` for the first 9 holds, `0.24 m` at `557 s` and
  `0.25 m` median / `0.50 m` max in the last hold (`627-635 s`, battery `14.4 V`, motors max `0.58`, not
  saturated). Flow test ratio went `> 1` three times in that hold (flow disagreeing with the VIO-driven EKF
  velocity), so the end wander is VIO drift the FC cannot see: with no lidar map loaded (2026-12-08 night journal in
  `2026-12_sensor-fusion.md`) nothing corrected it. Then the pilot pulled full back stick and landed.

**`log128` = dark flight, phone flashlight, flow only** (`22 s` airborne, Takeoff -> Hold -> Position -> Hold, no stick input):
- The Jetson was not feeding the FC: no `vehicle_visual_odometry`, no EV fusion, `CollisionPrevention: No obstacle data`.
- Flow in the dark: quality median `74` (vs `93` in `log127`, `100` in `log95`), fused `73 %` of airborne samples (vs
  `93 %`), hold error by the FC's own estimate median `0.21 m` / p95 `0.50 m` (vs `0.08 / 0.31 m`). Real drift was larger
  than the FC saw.
- **Crash = real motor 2 (rear-left, CCW) thrust loss at `65.71 s`**, hover at `1.21 m`. Motor 2 command rose
  `0.47 -> 0.71` in `90 ms` while the body kept rolling left (`-0.61 rad/s`) and pitching nose-up (`+0.58 rad/s`), which is
  exactly the rear-left corner dropping, and specific force fell `9.6 -> 8.1 m/s^2`. No accel spike before it (no prop
  strike). Battery current read `34.6 A` in that `100 ms` sample (from `20 A`): a stalled/desynced motor, or a prop
  slipping on its hub. Earlier losses were all motor 1 (`log67`, `log82`, `log86`); motors 1 and 2 are the CCW pair and
  run `0.03-0.04` above motors 3/4.
- 3-motor FTC detected it in `~90 ms` (`motor_failure_mask 2`), zeroed motors 1 and 2, motor 3 to `1.0`. To counter the
  left roll the allocator then cut motor 4 from `0.97` to `0.23-0.31` (`unallocated_thrust` down to `-0.54`), so the
  frame fell: `vz 3.0 m/s` at `66.5 s`, impact `66.60 s` (`141 m/s^2` on `vehicle_acceleration`), yaw only `-3 rad/s`
  (design `9-18 rad/s`). The PB04 still read `0.70 m` at impact (lag + tilt), so the `0.17 m` pre-touchdown cut never
  fired; the impact disarm did (`8.87 g`, `agl 0.31 m`). The SITL design predicted `0.73-0.95 m/s` touchdown from
  `1.05 m`; real was about `3 m/s` from `1.2 m`, close to the SITL unpatched baseline.

Fixes applied the same day (user: prop 2 was loose; Jetson UPS removed, TPS54560 buck instead):
- FC: `MPC_MAN_Y_MAX` `50 -> 20` deg/s (`real/params/kakuteh7_px4_yaw20.params`, saved; backup
  `real/params/fc_backup/kakuteh7_px4_1180_20261209_1352_pre_yaw20.params`). Not flown yet.
- Jetson: the 2026-12-08 lidar-map fix was not enough: `.vio_args.json` already held `lidar_map ""` from the
  mapless boot start, so every later boot kept no map. `bench_ctl.py` now keeps a person's pick in
  `data/.lidar_map_pick` (seeded with `hall_flight_map_20261205_r11.npz`), `vio_autostart.py` reads it. Synced, VIO
  re-applied with the map.
- Jetson power cuts: crash-safe recordings and boot repair, see docs/jetson.md "Boot and power loss".
- Copied `rec_20261208_122709` (the 19:27 flight, 66 MB, `/scan` + EKF + VIO pose, no images). An offline
  `scan_loc.py loc` on `hall_flight_map_20261205_r11.npz` did not lock (38-543 fixes, wrong matches with wide
  search), so the true end drift is still unmeasured.


## 2026-12-11: 3-motor FTC review over its three real activations (`log128`, `log131`, `log134`)

Question: keep the 3-motor FTC (`FT_3MOT_EN 1`) or drop it. Both later flights of 2026-12-09 ended with it
active, after prop 2 had been tightened. All three were flown on the v1.18 build of 2026-12-08 17:43
(`ver_sw 0cda9a8`, boot console of `log134`), so none has the uncommitted allocator change ("3motfix",
`mixThreeMotor()` in `~/src/px4_v118_test`, images built 2026-12-09 18:30 and 19:03, never flown).

| Log | Fault | Height at detection | What the FTC did | End |
|---|---|---|---|---|
| `log128` | motor 2 at `65.71 s` | `1.21 m` | attitude held, motor 4 pulled down to `0.23-0.31` | fell, `vz 3.0 m/s`, impact disarm `8.9 g` |
| `log131` | motor 2 at `114.05 s`, `20 s` after takeoff | `1.13 m` | climbed to `1.65 m`, yaw `-9.7 rad/s`, pitch rate up to `4.2 rad/s` | pilot kill at `+1.35 s`; after kill off motor 1 ramped to `1.0` with motor 2 dead; fell from `1.7 m` at `4.5 m/s`, disarm `7.2 g` |
| `log134` | motor 2 at `238.77 s`, `95 s` after takeoff | `1.46 m` | motor 3 at `1.0`, motor 4 stuck at `0.70` from `+0.84 s`, roll rate ran away to `-16.4 rad/s` | hit the floor at `+1.30 s` (`49 m/s^2` z sample), disarm `3.5 g` |

- **All three detections were real faults.** Each shows the rear-left corner dropping before the trigger
  (motor 2 command up `0.06-0.29`, roll negative and pitch positive, specific force `-10.0 -> -8.5 m/s^2`). In
  `log134` BDShot was on: motor 2's eRPM froze at `6285 rpm` and its error count went from `~0.5 /s` to
  `~400 /s` at `-0.24 s`, then thrust went at about `-0.05 s`. The ESC stopped answering before the prop slowed,
  so the fault is on the ESC/signal/power side, not the prop. Detection `~60-90 ms`, `0` false positives in the
  flights before (`log94` + `log95` `13.8 min`, `log127` `290 s`).
- **No controlled landing in any of them.** SITL predicted `0.73-0.95 m/s` touchdown from `1.05 m`. Real:
  `3.0 m/s`, a climb then `4.5 m/s` after a kill, and a roll-over. The pre-touchdown cut (`0.17 m`) never fired; the
  impact disarm ended all three.
- **CCW pair load** (mean `(m1+m2-m3-m4)/2` while airborne, before any fault): `log128 +0.034`, `log131 +0.117`,
  `log134 +0.051`, but it was already `-0.11 .. +0.16` on v1.17 (`log77 +0.112`, `log82 +0.144`, `log85 -0.111`,
  `log94 -0.012`, `log95 +0.015`; the arm-twist yaw split of 2026-12-05). Not new and not tied to the failures.

### Bidirectional DShot vs the motor stops (same day)

User: 3 flights were fine on plain (one-way) DShot. `PWM_MAIN_TIMx`: `-7` = BDShot300, `-4` = DShot300
(`src/drivers/pwm_out/module.yaml`). TIM0 = Timer3 (out 1, 2 = motors 4, 2), TIM1 = Timer2 (out 3, 4 = motors 3, 1).
FC backups: BDShot300 + EDT from the v1.18 flash (2026-12-08) to 2026-12-09 20:47; DShot300, EDT off, notch
`IMU_GYRO_DNF_EN 2` from 20:49 (`fc_backup/*_2049_post_dshot300.params`). FC logs `135`, `136`, `138` (pulled
2026-12-11, the boots after that) never armed (`arming_state` 1 only, all motor commands 0); `137` is `0.3 MB`.
So **no one-way DShot flight on v1.18 exists yet**; the 3 clean one-way flights are v1.17 (`log85`, `log94`, `log95`).

| Period | Protocol | Flights `> 60 s` or ending in a stop | Motor stops |
|---|---|---|---|
| v1.17, before the `2x 1000 uF` caps (to 2026-12-05) | DShot, one-way | `log67, 77, 82, 85, 86` | 3, all motor 1, after `185-272 s` |
| v1.17, caps fitted (2026-12-07) | DShot, one-way | `log94 437 s`, `log95 388 s` | 0 |
| v1.18 (2026-12-08/09) | BDShot300 + EDT | `log127 294 s`, `log128`, `log131`, `log134` | 3, all motor 2, after `23 s`, `23 s`, `97 s` |
| v1.18, from 2026-12-09 20:49 | DShot300 | `log139 65 s`, `log140 498 s` (2026-12-11) | 0 |

- `log134` order of events: motor 2's BDShot replies stop at `-0.24 s` (error count `~400 /s`, eRPM frozen), the
  motor keeps its thrust for another `~0.2 s`, then thrust goes. A brown-out reset would lose thrust at once; this
  looks like the ESC no longer getting valid frames, running on and then stopping on signal loss. Motor 4 shares
  Timer3/DMA with motor 2 and never missed, so the FC's output side is unlikely: the motor 2 signal wire, its pad, or
  ESC channel 2.
- BDShot reply errors per flight (perf counter): `log127 0 / 254030`, `log128 623 / 25261`, `log134 823 / 93906`
  (most of them after the stop). Before the stop motor 2 had the same `~0.5 /s` as the others.
- Rough rate: 3 stops in `~7.3 min` airborne on v1.18 + BDShot. At that rate, `13.8 min` (`log94+95`) without a stop
  would happen by chance `~0.3 %` of the time. But two things changed together on 2026-12-08: the v1.18 firmware
  (which also changed DShot bit timing for one-way DShot) and BDShot + EDT. The logs cannot separate them.
- Reading: BDShot is a plausible trigger of the motor 2 stops (the ESC link failed before the thrust), not proven.
  One-way DShot is no cure on its own: it lost motor 1 three times before the caps. Test: fly v1.18 on DShot300
  (as set now) over a soft floor, short hovers first, and inspect the motor 2 signal wire/pad on the 4-in-1.

### `log139`: first v1.18 flight on one-way DShot300, 3-motor FTC off (2026-12-11)

`data_bench/fclog/log139_20000101_070604.ulg` (`24.5 MB`, no dropouts). Params: `PWM_MAIN_TIM0/1 -4`,
`DSHOT_BIDIR_EDT 0`, `FT_3MOT_EN 0`, `MPC_MAN_Y_MAX 20`, `EKF2_EV_CTRL 9`. Takeoff `290.3 s`, Position mode all
flight, kill switch at `356.54 s` (all four motors to 0 in one sample, user's choice; ignored here). Figures for
`291-356.4 s` (`65 s` airborne):
- Motors: mean `0.392 / 0.387 / 0.427 / 0.432` (hover `0.410`; log95 `0.445`), largest 100 ms rise per motor
  `0.05-0.06`, no motor-stop signature, `failure_detector_status` all 0. CCW-CW `-0.040` (inside the old range).
- Attitude: tilt p95 roll `1.7` / pitch `1.2 deg`, max `4.3 / 2.7 deg`; body rate rms `0.06 / 0.05 / 0.01 rad/s`.
- Hold: height `0.96 m` median (rangefinder), z error p95 `0.17 m`; xy error median `0.05 m`, p95 `0.14-0.16 m`.
- Estimator: EV pos + yaw, flow, rangefinder fused `100 %`; VIO `10.0 Hz`, longest gap `0.13 s`; flow quality median
  `96`; horizontal accuracy `0.12 m`; CPU max `64 %`; battery `16.69 -> 15.12 V`, `19.8 A` median.
- After the kill: dropped from `0.93 m`, `3.2 m/s` at contact, tipped (roll rate `-12.5 rad/s`, roll `74 deg`).
- `65 s` clean is weak evidence on BDShot vs DShot: the BDShot stops came at `23`, `23`, `97 s`; at that rate
  (`~0.4 /min`) a clean minute happens `~64 %` of the time. Several minutes of hover are needed.
- **Drift in `log139` (user: "height ok but drifting around"):** new flying location. The boot VIO (19:10:31)
  started with `hall_flight_map_20261205_r11.npz`, the person restarted VIO from the console at 19:12:18 with no
  map (`lidar_map ""`), so the Jetson sent `source=vio` all flight: no lidar fixes, `hover_hold` off (it needs
  rank-3 lidar fixes). EKF vs VIO innovation `0.02-0.25 m`, EKF xy wander `+-0.15 m` around a fixed setpoint in the
  `311-353 s` hold. The lidar localisation only works against a map built beforehand (`docs/lidar-loc.md`); there is
  no online mapping, so a new place means VIO + flow only (as in `log127`: `0.25 m` median / `0.5 m` max wander).

### `log140`: 8.3 min hover on one-way DShot300, no motor stop (2026-12-11)

`data_bench/fclog/log140_20000101_070934.ulg` (`40.4 MB`, no dropouts), console session
`data_bench/flight_sessions/20261211_195950`, Jetson bag `rec_20261211_130008` (`548 s`, `86 MB`, still on the
Jetson: no cable at the time). Same build as the three motor-2 stops (`ver_sw 0cda9a8`), so the motor side differs
from `log128/131/134` only in the protocol: `PWM_MAIN_TIM0/1 -4` (DShot300), `DSHOT_BIDIR_EDT 0`, plus
`IMU_GYRO_DNF_EN 2` and `FT_3MOT_EN 0`. Armed 20:00:19 (`71.7 s`), Position mode, Land mode at `568.8 s`, landed
`573.3 s`, disarmed `573.8 s`. Airborne `498 s`; figures for `76-568 s`:
- Motors: mean `0.424 / 0.428 / 0.448 / 0.454` (hover `0.439`, rising `0.41 -> 0.45` with the battery), CCW-CW
  `-0.025` (per minute `-0.014 .. -0.038`, no trend). Largest 100 ms rise per motor `0.055-0.086` (touchdown
  excluded); largest deviation of one motor from the mean of four `0.07-0.10`. No motor-stop signature, no command
  above `0.67` or below `0.05`, `failure_detector_status` flags all 0 (imbalanced-prop metric `-0.1`, threshold `30`).
  No `esc_status` (one-way DShot has no telemetry), so this is the command side only.
- Attitude: tilt p95 roll `2.9` / pitch `2.2 deg`, max `10.9 / 9.3 deg`; body rate rms `0.07 / 0.06 / 0.06 rad/s`;
  yaw rate max `0.33 rad/s` (`19 deg/s`, `MPC_MAN_Y_MAX 20`).
- Hold (FC's own estimate): height `0.97 m` median, z error p95 `0.03 m`; x / y error median `0.03 m`, p95 `0.11 m`.
- Estimator: EV pos + yaw fused `92 %`, flow and rangefinder `100 %`, `eph` `0.11 m` median. VIO `9.3 Hz` with 3 gaps:
  `7.6 s` at `272 s` and `4.3 s` at `287 s` (the yaw turns at `<= 0.32 rad/s`), and `25.5 s` at `385 s` with no yaw
  (`0.06 rad/s`; console: 5-6 features, a bare view at the new place). In the gaps flow held xy at `0.05-0.12 m`
  median, `0.16 m` max.
- Vibration: ICM accel metric `0.71` median / `2.2` max, BMI `0.20`, no clipping. CPU max `69 %`.
- Battery: `16.14 -> 14.79 V` (loaded), `21.2 A` median, `28.9 A` max, `2898 mAh` used in `498 s`.
- Landing (Land mode, not a kill): `vz <= 0.30 m/s`, contact peak `25 m/s^2`, disarm `0.5 s` after landed. The first
  clean auto landing since the motor-2 stops.

**BDShot vs DShot now:** on the same v1.18 build, BDShot300 + EDT stopped motor 2 three times in `~7.3 min`
airborne (`~0.41 /min`); one-way DShot300 has `0` stops in `9.4 min` (`log139` + `log140`). With the BDShot rate,
`9.4 min` clean would happen by chance `exp(-0.41 x 9.4) = ~2 %` of the time. This flight also passed the
`185-272 s` at which the pre-caps v1.17 motor-1 stops came. So BDShot (or EDT) on motor 2's channel is the likely
trigger, and the firmware build is cleared. One-way DShot with the caps: `log94 + log95 + log139 + log140` =
`23.2 min`, `0` stops. Still open: the motor 2 signal wire / pad / ESC channel was not inspected, and eRPM (RPM notch,
an eRPM motor-failure path) stays unavailable until BDShot runs clean on the bench (`docs/px4-v1.18-migration.md` 5.4).


#### The Jetson bag of `log140`: real drift by lidar (2026-12-11)

`rec_20261211_130008` copied over the cable to `data_bench/` (`86 MB`, `528 s` of `/scan`, OpenVINS pose,
`/fmu_imu`, obstacles; no images). Writing started at 20:00:28, `~9 s` after takeoff. The laptop has no `px4_msgs`,
so the FC position came from `log140` (`vehicle_local_position`), aligned to the bag by speed cross-correlation
(offset `-0.86 s` from the arm time, correlation `0.83`). The Jetson clock read 2026-12-09 17:36 after the flight
(right at takeoff: `+0.2 s`), so it lost time between flight and cable, probably a power cut.
- Lidar SLAM with loop closure (`scan_loc.py map --poses slam --close-loop`, `593` loop edges, area `3.2 x 2.5 m`)
  vs the FC's position, aligned on the first `30 s`: error median `0.14-0.28 m` per minute for the first 4 min, then
  growing from `0.19 m` at FC `290 s` to `1.01 m` at `382 s` (mostly in x, while VIO was fused), and yaw `-2 -> -9 deg`
  over `362-427 s` (through the `25.5 s` VIO gap). `0.86 m` median for the last 4 min. Raw VIO aligned the same way:
  `1.6-1.7 m`. The FC thought it held within `0.11 m` p95; the drone moved about `1 m`. The SLAM map is the more
  consistent one (`8857` occupied cells vs `11323` drawn with the FC's poses), but it is not ground truth.
- Lidar localisation works here: a map from the first `200 s` alone localises the whole flight, `2960` fixes, `1`
  rejected, rank 3 in `100 %`, ICP `1.4 ms` median. With those fixes fused, the difference to the FC's position is
  `0.21 m` median / `1.0 m` max, the same drift seen from the other side. The flight was flown with `lidar_map ""`
  (no map of this place), so none of this reached the FC.
- Map of this place from the whole flight: `data_bench/flight_map_20261211_log140.npz` (same format as
  `hall_flight_map_20261205_r11.npz`). Copied to the Jetson and selected the same evening (`/apply`, `.lidar_map_pick`);
  `pos_supervisor` loaded it (`524x463`, `8857` occupied). Its origin is this flight's VIO start, so VIO has to start
  with the drone on the same takeoff spot and heading (first search `0.6 m` / `6 deg`).


## 2026-12-11: why the drone wanders when it yaws in place

User: forward/back/sideways moves are fine, but a yaw spin drifts around; wants to spin in place, a DJI-like
base for later autonomy / RL. Data: `log140` (one slow 360 deg, lidar track from `rec_20261211_130008`),
`log127` (spins up to 52 deg/s, 2026-12-08), `log134`. Scripts and outputs in `data_bench/yaw_study/`
(`yaw_segments.py`, `yaw_innov.py`, `spin_plot.py`, `trim_fit.py`, `spin_model.py`).

| Turn | Rate | FC's own excursion | Real (lidar) | VIO |
|---|---|---|---|---|
| `log140 257-288 s`, `+363 deg`, no stick | `12-18 deg/s` (limit `MPC_MAN_Y_MAX 20`) | `0.19 m` | `0.40 m` max, ends `0.30 m` away | not fused `274-280 s`, `287-290 s` |
| `log127 410-423 s`, `-321 deg`, no stick | `30 deg/s` (limit was 50) | `0.52 m`, `+-0.2-0.3 m` swings with `+-3 deg` roll/pitch | no lidar log | lost from `416 s` |
| `log127` turns with stick | `37-52 deg/s` | `1.4-1.65 m` | - | gaps up to `2.3 s` |

Ruled out:
- **Sensor timing / lever arms.** No innovation grows with yaw rate (slopes `|k| <= 0.045` per rad/s for EV
  position, EV yaw and flow in both logs; fast-yaw rms equal to or below the hover rms). `EKF2_EV_DELAY 0`,
  `EKF2_OF_POS_X -0.20` and the VIO lever arm are consistent with the data.
- **Yaw authority.** Yaw rate tracks its setpoint (`0.04-0.09 rad/s` rms), `unallocated_torque[2]` 0, torque
  achieved `97-100 %`. The CW/CCW pairs split by `~0.08` at `30 deg/s`, inside the range.

Found:
1. **Body-fixed hover trim in a world-frame integrator.** To hover still, the drone needs a tilt that is fixed to its
   own nose: `log140` fit over `386 deg` of heading: `+0.40 deg` forward, `-0.93 deg` right in the heading frame vs
   `0.3 deg` fixed to the world (fit rms `0.72` vs raw `1.05 deg`; heading-frame spread `0.33-0.46 deg` vs NED
   `0.79-0.96 deg` over the slow 360). The measured hover attitude agrees (roll `-0.84`, pitch `-0.67 deg`). The trim is
   not the same between flights (`log127` `+0.04 / +0.53`, `log134` `-0.83 / -1.43 deg`), so a fixed
   `SENS_BOARD_X/Y_OFF` (now `0.70 / 0.62`) can't cancel it. PX4's velocity integrator holds it in NED: when the
   drone yaws, the needed trim rotates and the integrator has to re-learn it all the way round. Model of PX4's loop
   with `log140` gains (`spin_model.py`): `0.11-0.17 m` wander during a 360 at `18-120 deg/s` and `0.09-0.12 m` after
   the stop; with the horizontal integrator turned with the heading: `0.03-0.04 m`. That is about half of what the
   FC saw in `log140`.
2. **VIO drifts and drops in yaw.** The rest of the real drift is the estimate: lidar `0.40 m` vs FC `0.19 m` in the
   slow 360, and VIO stops above `~15-20 deg/s` (one forward camera; features leave the view). Faster spins then
   run on flow alone.
3. **The lidar does not care about heading.** A map built from only the first `20 s` of the `log140` hover (one
   heading, `118` scans) gave fixes on `205 / 224` scans of the 360 turn (rank 3 in `88 %` of the flight); a `60 s` map
   gave `224 / 224` (`99 %` rank 3). So a map made after takeoff, no map beforehand, would hold position through the
   spin. The Jetson only has lookup code; the map build uses `scipy.ndimage` (not checked in the container yet; a
   numpy distance map out to `0.6 m` would do).

Note for autonomy: `MPC_YAWRAUTO_MAX` is `60 deg/s` (auto/offboard yaw) while manual is capped at `20 deg/s`
because of VIO. An automatic or RL yaw command can spin 3x faster than VIO survives.

Plan (not done): (a) `pos_supervisor.py` builds its lidar map from the first `~20-30 s` of hover when no map is set,
then localises against it (offline test above; replay with `replay_pos_supervisor.py` before flight); (b) PX4 patch:
turn the horizontal velocity integrator with the heading (behind a param, off outdoors where wind is world-fixed),
SITL spin test, then flash; (c) then raise `MPC_MAN_Y_MAX` / lower `MPC_YAWRAUTO_MAX` to what the lidar hold
supports.

### (a) done: lidar map built in flight (2026-12-11 evening, laptop only, not flown)

`pos_supervisor.py --self-map 20` (default when no `--lidar-map`): map from the first `20 s` of steady hover in the
EKF frame, then grown from rank-3 fixes with `>= 0.75` inliers and rebuilt every `15 s`. `scan_loc.GridMap.build` got a
numpy fallback for `scipy.ndimage` (`_NumpyNdimage`: distance map identical within `1 m`, same nearest wall cell on
`98.7 %` of cells, the rest equal-distance ties; `0.51 s` vs scipy `0.01 s` on the laptop). Replay
`real/laptop/replay_self_map.py` of `log140` with the real `/scan` (open loop, against the whole-flight SLAM track):

- Map ready `28 s` after takeoff (65 scans over `22 s`).
- 360 deg turn: fixes `0.05 m` median, `0.15 m` p95; the FC's EKF was `0.26 m` off at the same time.
- First growth-free try: fine for `4 min` (`0.15-0.20 m`), then lost the map `2-3 m` from the takeoff spot (`low_rank` /
  `bad_fix`, `0.7-1.5 m`). A separate check matching single scans to a `10 s` map gave only `0.6-0.7` inliers away
  from the spot. Growing the map fixed it: `ok` on `>= 98 %` of scans the whole flight.
- After `322 s` the grown map's fixes are `0.34-0.67 m` from the SLAM track (map drift without loop closure; the EKF
  was `0.5-1.0 m`).

### (b) done: `MPC_XY_I_HDG` patch, SITL spin A/B (2026-12-11 evening, not flown)

Patch: `real/firmware/px4_kakuteh7/mpc_xy_i_hdg_v1.17.0_sitl.patch` (SITL tree) and `mpc_xy_i_hdg_v1.18.0.patch`
(flight tree). New param `MPC_XY_I_HDG` (0..1, default 0 = stock): every position-control cycle the horizontal
velocity integral is turned by the heading change times this fraction, so a body-fixed trim stays body-fixed.
Wind is world-fixed, so keep 0 outdoors.

SITL: `gz_t810_quad`, airframe 4052, `log140` gains, `scripts/kakute_spin_test.py` (Position mode, full yaw stick:
+360, -360, +720 deg, 15 s hover after each), scored by `scripts/kakute_spin_score.py` against ground truth. Trim =
`SENS_BOARD_X_OFF 0.9 / Y_OFF 0.4` (fit in the sim: `+0.46 deg` fwd, `-1.02 deg` right, like `log140`).

- With the flow-only estimate (`sim/kakute_cases_spin.txt`, one run each) the estimate's own wander (`0.1-0.4 m`)
  buried the effect, and `r20_trim_stock` never took off (rangefinder stuck at `0.1 m`).
- With sim GPS + compass, flow off (`sim/kakute_cases_spin_gps.txt`, 2 runs each, 16/16 flew). Mean wander over
  the 3 turns, during / max in the 12 s after (m):

| Case | stock (a, b) | `MPC_XY_I_HDG 1` (a, b) |
|---|---|---|
| trim, `20 deg/s` | `0.19 / 0.15`, `0.25 / 0.24` | `0.13 / 0.13`, `0.21 / 0.19` |
| trim, `60 deg/s` | `0.29 / 0.26`, `0.23 / 0.22` | `0.13 / 0.16`, `0.13 / 0.15` |
| trim, `90 deg/s` | `0.22 / 0.21`, `0.23 / 0.21` | `0.12 / 0.10`, `0.13 / 0.24` |
| no trim, `60 deg/s` (control) | `0.10 / 0.15`, `0.20 / 0.22` | `0.12 / 0.13`, `0.16 / 0.25` |

At `60-90 deg/s` with the trim, the patch halves the wander during the turn (`0.23-0.26` -> `0.12-0.13 m`, both runs
of each). That is down to the no-trim level, and the no-trim control does not change. At `20 deg/s` the gain is
inside the run-to-run spread. The part left (`~0.12 m`) is the sim's GPS noise and the turn itself.

Firmware: `px4_v1.18.0_kakuteh7_port12_local_tko_3motfix_bdshotfd_ihdg_gcc10_20261211.px4` = the 2026-12-09
`..._bdshotfd_...` image (the last build in `~/src/px4_v118_test`) + this patch only (1,627,268 B, 88.68 %). Built
2026-12-11; the patch is reverted in that tree after the build. Not flashed. Flashing it changes nothing until
`MPC_XY_I_HDG` is set.

Next flight (both together, indoors): flash, set `MPC_XY_I_HDG 1`, sync the Jetson, fly with
`vio_bench.sh --to-fc --supervisor --lidar` and no map picked (self-map). Hover `>= 30 s` before the first turn
(`.vio_px4.json` `self_map.state` = ready), then 360s at `20 deg/s`. Raise `MPC_MAN_Y_MAX` only after that holds.

## 2026-12-11: FC fan and the Panasonic FM 1500 uF cap (logs only, no bench test)

The user fitted a fan on the FC stack and replaced the 2x Chongx 1000 uF low-ESR caps with one Panasonic FM 1500 uF.
The logs don't record when; the ICM temperature says the fan was on in `log139` and `log140`. Script:
`data_bench/power_vib/power_vib.py`.

| Flight | ICM temp start -> end (max) | ICM vib, motors off: accel / gyro | ICM vib in the air: accel / gyro | BMI accel vib in the air | Sag rest -> hover | R (battery + wires) |
|---|---|---|---|---|---|---|
| `log94` (2x 1000 uF, no fan) | `44 -> 61 C` (`63`) | `0.086 / 0.0046` | `0.66 / 0.017` | `0.175` | `0.73 V` at `18.7 A` | `40 mOhm` |
| `log127` | `44 -> 56 C` (`57`) | `0.064 / 0.0015` | `0.65 / 0.019` | `0.175` | `0.65 V` at `20.3 A` | `33 mOhm` |
| `log134` (90 s) | `48 -> 53 C` | `0.038 / 0.0013` | `0.56 / 0.017` | `0.229` | `0.64 V` at `19.5 A` | `33 mOhm` |
| `log139` (65 s, fan) | `40 -> 42 C` | `0.109 / 0.0049` | `0.79 / 0.029` | `0.191` | `0.72 V` at `19.6 A` | `37 mOhm` |
| `log140` (8.2 min, fan) | `37 -> 44 C` (`44`) | `0.121 / 0.0059` | `0.71 / 0.027` | `0.195` | `0.70 V` at `19.6 A` | `36 mOhm` |

- **Fan, temperature:** the ICM rose only `+7 C` over 8 min (`+17-23 C` before) and stayed below `45 C`. Less thermal
  gyro drift; the baro no longer reaches its `60 C` clamp.
- **Fan, vibration:** with motors off it shows as a `88-91 Hz` gyro FFT peak and 2x accel / 3-4x gyro vibration on
  the ICM. In the air the ICM gyro vibration is `~40 %` higher (`0.027-0.029` vs `0.017-0.021`) and the ICM accel is
  unchanged within flight-to-flight spread. The BMI088 (what EKF2 uses, `SENS_IMU_MODE 1`) is unchanged
  (`0.19-0.20`). One-way DShot went in at the same time (`log139`), so the extra gyro vibration in the air can't be
  pinned on the fan alone. `IMU_GYRO_CUTOFF 40 Hz` already cuts `90 Hz` well. The FFT notch (`IMU_GYRO_DNF_EN 2`,
  `30-250 Hz`) locks onto the fan only on the ground; in the air its peaks were the motors' (`99-115 Hz`).
  The accel clips (`log139` 185, `log134` 237) are all at touchdown, not vibration.
- **Cap, sag:** unchanged, `0.64-0.73 V` at `19-20 A` and `33-40 mOhm` source resistance in every flight. That is the
  pack and its wires; no capacitor changes DC sag. `log95` left out: loose CUR pin.
- **Cap, ripple:** `battery_status` is logged at `5 Hz`, so ESC switching ripple and spikes (the cap's job, kHz) are
  invisible in the logs. The 5 Hz `|dV|` (`log140` `0.21 / 0.59 V` median / p95 vs `0.26 / 0.74-0.78 V` in
  `log94/95`) mostly follows load steps. Checking the cap needs a scope or a fast ADC on the ESC pads at a hover
  throttle step.


## 2026-12-12: log142, first flight with `MPC_XY_I_HDG 1` and the in-flight lidar map

Files: `data_bench/fclog/log142_20000101_071012.ulg` (9.2 min airborne, Position mode), console
`data_bench/flight_sessions/20261212_142800/`, Jetson bag `data_bench/rec_20261209_104149/` (last 4.3 min of the flight
only: record was pressed 5 min after takeoff; Jetson clock resets to 2026-12-09 17:36 every boot),
supervisor/lidar CSVs + live log `data_bench/flight_20261212_jetson/`, belly video `data_bench/belly/flight_20261212/`
(segments 0000-0014, 60 s each from Jetson 17:36:08; takeoff Jetson 17:36:51, landing 17:46:05, so 0000-0009 hold the flight).

- **Yaw turns in place (sticks centred, 18-20 deg/s), FC's own estimate**: log142 8 turns of 145-370 deg: max wander
  0.13-0.42 m, end 0.02-0.42 m (first 6 turns end 0.02-0.11 m). log140 (stock): 245 deg 0.20 / 0.14 m, 87 deg 0.18 /
  0.15 m. The ends come back closer, but the position source was poor, so the real drift is unknown.
- **Lidar self-map**: built 27 s after takeoff (122 scans over 20 s, 489 occupied cells, 1.6 s build on the Nano). Then
  it mostly failed: the lidar returned only 2-33 points per turn in the air (59-95 on the ground after landing; ~210 in
  the log140 room), median 8-9 points per scan from minute 4. Fix status over the flight: 2329 bad_fix, 341 low_rank,
  107 ok. The supervisor's source: VIO 62 %, none 22 %, holdover 11 %, lidar 4 %. Few points = walls out of range or
  out of the scan plane (large space or sunlight); not a software fault.
- **VIO**: reset once in the air (speed 41 m/s at Jetson 17:39:26, 2.6 min after takeoff) and lost for 22 % of the time.
- **Battery**: see `docs/battery-endurance.md` (thresholds applied after this flight).

### log142 follow-up: height kills the lidar here; belly video measures the real spin drift

User (2026-12-12): same room as log140, flown higher; the spins felt much better.

- **Height vs lidar**: rangefinder median 0.93 m in log140, 1.15-1.35 m in log142 (rising over the flight). Lidar
  points per scan in log142 by height: 0.9-1.1 m 23, 1.1-1.2 m 20, 1.2-1.3 m 9, 1.3-1.4 m 7, 1.4-1.6 m 4 (log140 at
  0.93 m: 49). In this room what the scan plane hits sits below ~1.2 m, so the in-flight map only works when hovering
  at ~0.9-1.1 m. Clock link: Jetson clock = FC log time + 1796812556.20 s (pos_supervisor ekf_yaw vs FC heading, r 0.993).
- **Belly video drift** (`real/laptop/belly_track.py`, new): KLT + RANSAC rigid fit on the floor, chained, scaled by the
  rangefinder. 97-100 % of frames tracked at 1.1-1.4 m height. Each 60 s segment aligned to the FC by yaw rate
  (r 0.78-0.95 where the drone turned). Raw belly speed reads 1.69x the FC speed: the 150 deg equidistant lens model is
  a guess. First pass scaled to the FC speed (x1/1.69); corrected the same day with the lens scale from the gyro
  (x0.752, next section: the speed-ratio check was biased low by noise). The table uses the gyro scale. The camera's
  nadir sits 0.24 m from the rotation centre (fitted over all spins; tilt or off-centre mount) and is removed.

| Spin (FC s) | Turn | Belly cam: max / end | FC estimate: max / end |
|---|---|---|---|
| 109-120 | +178 | 0.29 / 0.24 m | 0.13 / 0.09 m |
| 165-184 | +356 | 0.22 / 0.12 m | 0.25 / 0.01 m |
| 340-349 | +146 | 0.18 / 0.05 m | 0.18 / 0.04 m |
| 413-424 | +189 | 0.19 / 0.08 m | 0.22 / 0.22 m |
| 426-435 | +158 | 0.28 / 0.08 m | 0.20 / 0.02 m |
| 510-520 | +179 | 0.17 / 0.02 m | 0.17 / 0.07 m |
| 534-544 | +176 | 0.41 / 0.19 m | 0.36 / 0.11 m |
| 584-604 | +368 | 0.56 / 0.56 m | 0.44 / 0.43 m (last 20 s before landing, pack empty) |

The 360 deg turn at 165 s moved 0.22 m at most and ended 0.12 m off; log140's stock 360 (lidar SLAM) moved 0.40 m and
ended 0.30 m off. That matches the user's "much better". Caveats: one flight, scale tied to the FC velocity, lever fitted.

### Belly camera as an optical-flow sensor, step 1 (offline on log142)

User asked to build flow from the belly camera (2026-12-12). Step 1: lens scale from the camera itself, then compare
with the PB04. Script `real/laptop/belly_flow_eval.py` (uses `belly_track.py track` output).

- **Lens without a calibration board**: the image motion is regressed on gyro rate x dt and FC velocity / height
  together (0.3-6 Hz band, turns > 5 deg/s left out), R2 0.957. Gyro gain 1.33 over the 150 deg equidistant guess =
  ~113 deg horizontal FOV equidistant. Video vs gyro lag +0.01 s (the MKV timestamps are good). A takeoff
  self-calibration (floor points scaling with the rangefinder from 0.46 to 1.24 m) was tried and dropped: only 67
  points survived the climb and the cost was flat in focal length.
- **Velocity vs the FC EKF** (body frame, 2 Hz low-pass, 54-607 s): belly camera scale 0.91 / 0.92 (fwd / right),
  error median 0.054 m/s, p95 0.140 m/s. PB04 (PX4 `vehicle_optical_flow_vel`) scale 1.03 / 1.02, error median
  0.067, p95 0.189 m/s. The EKF fuses the PB04, so this favours the PB04, and the belly camera is still closer.
- **In turns (> 8 deg/s)**: belly camera scale stays 0.92 / 0.90; PB04 jumps to 1.14 / 1.30 (yaw leaking into the
  PB04 flow; it sends no gyro). Error median 0.084 vs 0.102 m/s.
- **Belly vs PB04 directly**: scale 0.79 / 0.82, error median 0.066 m/s, 30 s integrated difference 0.22 m median
  (18 windows).
- **Open**: the belly camera reads 8-9 % lower than the EKF and ~20 % lower than the PB04. Which one is right is not
  settled by this flight: the PB04's scale is its own (SENS_FLOW_SCALE), the gyro lens fit is +-5 % at best. A
  checkerboard calibration of the belly camera (fisheye model) would fix the camera side.
- **OpenVINS is no reference on this flight**: bag covers 374-610 s only, frame fitted to NED (mirrored, det -1), and
  even the EKF matches it at only 0.88 / 0.61 scale with p95 0.46 m/s errors (VIO resets/jumps).
- Tracking: 97-100 % of frames at 1.1-1.4 m height, 30 fps 640x360 KLT on the laptop; Nano cost not measured yet.

### Belly camera velocity, step 2: live on the Jetson into EKF2 (2026-12-12 afternoon)

User said ok to step 2. Built `real/jetson/belly_flow.py` + `belly_vel.py`, wired into `pos_supervisor.py` and
`belly_cam.sh` (docs/vio-px4.md "Belly camera velocity"). Lever fitted on log142 (wz x (0.036, -0.218) m): with it the
belly velocity's error against the EKF is 0.042 m/s median (PB04 0.067), in turns 0.045 (PB04 0.102).
- Nano cost alone: 640x360 6.5 ms/frame, 480x270 4.8, 320x180 2.3 (12 % fewer inliers). With the flight stack
  up: idle CPU 10 % -> 3 % at 30 fps, 6 % at 15 fps -> 15 fps default.
- First feed was shmsink: logind RemoveIPC deleted the socket when the SSH session ended. Now GDP over TCP.
- `EKF2_EV_CTRL` 9 -> 13 at 15:34; EKF2 fused it on the bench (`cs_ev_vel` true, flow and EV position still on).
  Off switch `~/drone_ws/data/.belly_vel` = 0 tested live. Left off until a props-off hand-move test.
- Hand-move test 15:50 (props off, FC on battery, ~1 m, spoken cues): belly vs EKF slope +1.03 / +1.00
  (fwd / right), corr 0.90 / 0.84, extra delay +0.02 / -0.03 s, error median 0.034 m/s. Turned on. Note: against
  the EKF on this bench the scale is 1.0, while log142 offline read 0.90; still no checkerboard calibration.

## 2026-12-12 evening: `log145`, first flight with belly velocity on (drift at start, far point, landing)

Flight 18:31:36-18:37:45 local, 369 s armed, Position mode by hand, two trips to ~17 m north and back, Land at
363.8 s. Files: `data_bench/fclog/log145_20000101_070814.ulg`, console `data_bench/flight_sessions/20261212_183020`,
Jetson bag + supervisor/belly CSVs + belly video in `data_bench/flight_20261212_1831/` (git-ignored). Jetson clock
= FC log time + 1797075095.44 s (fit on supervisor `ekf_x`, mean error 0.003 m). The belly recording starts at FC 7.5 s,
so it misses the take-off. User report: drift near the start and near the far point, and 1.8 m off home on landing.

- **1.8 m at landing is mostly an estimate error after touchdown.** The console's home distance after disarm read
  1.78 m. EKF (-0.73, -0.69) at touchdown (366.6 s) = 0.74 m from home (-0.27, -0.11). Then it slid 1.38 m north at
  0.5 m/s while the drone sat on the floor: belly video moved 0.01 m (366.6-375 s, 98 % of frames tracked).
  The chain: a touchdown bump of ax -1.2 m/s2 at 367.0 s started the slide. PB04 flow was rejected at 0.20-0.22 m. Belly velocity
  is gated below 0.3 m. VIO was right and stayed at -0.58 m, but the supervisor's VIO-vs-EKF gate re-anchored VIO to the EKF
  (reanchors 227 -> 231) and holdover published the EKF's own position. So EV position followed the slide (EV innovation
  < 0.1 m). Flow fused again at 369.75 s and the velocity went to 0, 1.4 m off.
- **Before Land, the lidar disagreed with the EKF by 0.5-1.2 m** (345-364 s, rank 3, inliers 0.6-0.75). The lidar put
  the drone at (-0.25, -0.17) when Land started, 0.06 m from home. The EKF said (-0.61, -0.78). The supervisor only
  closes that gap at `--v-nudge` 5 cm/s with `--max-lead` 0.25 m, and every lidar -> VIO switch re-anchors VIO to the
  EKF. So the EKF lagged and the console's home line pointed 0.5-1 m off. The map is grown in flight, so it can drift
  too; the user's own look at where it landed decides this.
- **Drift at the start and at the far point is the known yaw problem.** Turns at 15-20 deg/s (peak 21-23) with full yaw stick
  drop VIO (`feat 0-4`). Supervisor source: start turn 42-62 s `none` 52 %, VIO back only at ~73 s; far point 1
  203-224 s `none` 86 %. The lidar map (built at +27 s near the start) does not reach the far end (17 m), so nothing
  gives position there. Belly-measured real motion in the start turn was 0.28 m, the EKF's own error 0.38-0.45 m. Turn
  at 128-150 s: real 0.36 m, EKF 0.72 m. Short hovers with centred sticks: 0.06-0.17 m real.
- Take-off: the EKF moved 0.25 m off the fixed setpoint during the climb (3.5-8 s, VIO source). No video for it.
- Belly velocity in flight: sent 52 % of the time (`tracking weak` 33 %, `frames stale` 11 %, worst at ~1 m/s).
  Against the EKF: error median 0.079 m/s, p90 0.25, scale 0.97 above 0.4 m/s. Ground-scan ICP of the lift-off
  scans against the post-landing scans was ambiguous (15 % inliers at 0.2 m height), so it gives no landing truth.
- Fixes made the same evening (user said yes; laptop only, not synced or flown): `belly_vel.py` sends down to 0.12 m
  and opens its gate to 1.0 m/s below 0.35 m while landing. `pos_supervisor.py` adds the `land` source, which freezes
  the published position in Land below 0.5 m or after touchdown. `flight_console.py` freezes the map position and `D`
  at touchdown. Open-loop replay of the touchdown (logged EKF, bag VIO, belly tracker CSV): belly velocity sent on
  17 of 26 ticks at -0.12 to 0.00 m/s (before: 0). The published position held at the latch (-0.61, -0.87) for 1.6 s
  instead of following the EKF, until the open-loop EKF ran 0.6 m past it. The console replay froze `D` at 0.74 m
  instead of 1.78 m. Closed-loop effect (does the EKF stop sliding?) needs a flight. Docs: vio-px4.md "Landing hold",
  flight-console.md "Touchdown freeze".
- Take-off drift (user question): from 5.75 to 8.0 s, with the sticks centred, the EKF position crept 0.25 m forward of the
  setpoint while EKF velocity stayed ~0. EV (VIO) position innovation was +0.07 m, so VIO saw the creep and
  pulled the EKF slowly (pos_std 0.7). The FC answered only with 1.2-1.6 deg nose-up from 7.25 s, and the pilot pulled
  back at 8.7 s, 0.13 m from home. Nothing measured velocity well during the climb: the belly tracker started only
  at FC 7.6 s (belly pipeline relaunched at 18:31:41, 5.9 s after arming), and PB04 flow from 0.2 to 0.5 m was
  rejected in patches (2.75-3.5, 6.25-6.5, 7.5, 8.0-8.5 s) and read -0.54 to +0.80 m/s. Attitude tracked its
  setpoint throughout. The second pull-back near home (254-259 s, full stick, heading 81 deg after a turn)
  had VIO lost (`feat 1-3`), no lidar fix and the belly tracker weak (median inliers 6-16), so EKF2 ran on flow alone.
- Belly camera USB: on the bench after the sync (2026-12-12 evening, Jetson clock 2026-12-09) the icSpring camera
  dropped off USB 6 times in 15 min of uptime (`usb 1-2.2: USB disconnect`, gst "Could not read from resource"). It sits on
  the USB 2 hub (bus 1 port 2) with the cp210x and the RTL8812EU 5 GHz radio. The tracker had no gap > 1 s during the
  flight itself.

## 2026-12-12 night: Takeoff-mode climb shaping (sim)

User: Takeoff mode "not as smooth as I do", so not used. Scored log128/131/134 with the new
`scripts/kakute_tko_score.py`: peak 0.34-0.38 m/s, then a 0.22-0.28 m/s dip, 70->95 % of height in 1.6-2.8 s
(stick take-off log145: steady 0.10-0.24 m/s). Cause read from v1.18 FlightTaskAuto/PositionSmoothing: below
MPC_LAND_ALT1 the climb speed is the jerk-limited stopping speed, ~MPC_JERK_AUTO/(2 accel) x distance left.
SITL A/B (15 runs, sim/kakute_cases_tko.txt, data_bench/sim_tko_20261212/): MPC_JERK_AUTO 8 + MPC_TKO_SPEED 0.7
climbs in one push (peak 0.56-0.58 m/s, dip 0.00-0.01, tail 0.6-0.7 s, 3 runs) vs as flown (dip 0.12-0.14, tail
2.2-3.9 s). Table in docs/auto-takeoff-land.md section 8; file real/params/kakuteh7_px4_v118_tko_smooth.params,
applied to the FC 19:52 (backup fc_backup/kakuteh7_px4_1180_20261212_1952_pre_tko_smooth.params), not flown.

## 2026-12-12 night: three Takeoff-mode flights (log146/147/148) after JERK_AUTO 8 / TKO_SPEED 0.7

Session `data_bench/flight_sessions/20261212_195958`, Jetson data `data_bench/flight_20261212_2000/` (supervisor,
lidar, belly CSVs, bag `rec_20261212_130020`, belly video). Arms 20:00:27, 20:03:39, 20:06:03.

- Take-off: liftoff to 90 % 1.25-1.37 s (was 3.6-5.2), tail 0.38-1.05 s, but tilt 6.9-9.0 deg: trajectory xy accel
  1.37-1.74 m/s^2 vs 0.46-0.86 with jerk 2, attitude setpoint +/-5-8 deg at ~1.7 Hz, position error < 0.03 m
  (docs/auto-takeoff-land.md section 8).
- Hands-off hover in Position: EKF speed median 0.02 m/s, belly 0.02-0.03 m/s (p90 0.06-0.12). Good.
- Hold after Takeoff: EKF drifted up to 0.21 m from the setpoint while the belly saw ~0 (flight 3, 8.3-8.8 s); VIO
  (re)initialises at every take-off (none/holdover -> vio 1.5-3.9 s after arming).
- Flight 1: supervisor flipped lidar <-> VIO 235 times in 150 s (fix age 0.24-0.44 s vs 0.5 s limit).
- After flight 1's touchdown (log146 234.1 s) the EKF slid 1.35 m at up to 0.78 m/s with no velocity aiding (flow
  rejected; belly blocked, EKF HAGL 0.05-0.13 m < 0.12 m), the landing hold capped its lead at 0.6 m, and after
  disarm VIO re-anchored onto the slid EKF. Flights 2-3 then matched the self-built map 0 % at the EKF prior; the
  saved build-1 map matched 1.8-2.0 m away (0.70 inliers, yaw within 1-2 deg). Wide-search relock candidates
  (0.83-0.95 inliers) came 1.5-3.3 s apart and never paired (window 1.5 s, search every 1.5 s).
- Flight 3 landing: console 0.24 m from home; belly-video path (rotation fitted to the EKF path, mean residual
  0.39 m, rough) puts the real offset near 0.4 m, with the EKF 0.8 m off at 60-64 s (VIO only). EKF still slid 0.19 m
  after contact (belly 0.01 m).
- Fixes (pos_supervisor.py, not synced, not flown): parked hold through disarm until lifted (>= 0.25 m) or airborne,
  zero horizontal EV velocity after touchdown and while parked; `--lidar-stale-s 0.9`; relock hint (next scan seeded
  from the relock candidate). Offline: relock old never / new 11.0 s and 8.9 s after arming (1.9 m offset both);
  switching model 102 -> 7.5 per min. land_state stepped through land/disarm/re-arm/take-off/carry.

## 2026-12-14: take-off tilt in SIH SITL and the `MPC_TKO_XY_LOCK` patch (cloud machine, not flown)

- Goal: level take-off at MPC_JERK_AUTO 8 (log146-148 tilted 6.9-9.0 deg). PX4 v1.18.0 + port 0001-0015 +
  auto_takeoff_nogps + ihdg rebuilt in a cloud VM (Python 3.12 venv for empy 3.3.4), SIH quad with the FC's gains and
  T810 numbers (`sim/airframes/10090_sih_t810_kakute`), vision pos+vel injected over MAVLink ODOMETRY at 15 Hz from
  the sim truth plus noise (`scripts/kakute_tko_sih.py`).
- Noise sweep (2 take-offs each): vision velocity 0.10+0.04, 0.06+0.02, 0.04+0.01 m/s all gave jerk 8 tilt 9.9-12.0
  deg and jerk 2 4.4-5.8 deg; zero noise (j8n0) 9.6-10.3 deg. So the wobble is a limit cycle of the jerk-limited
  re-seed loop around the actuation lag, not noise. Sim/real tilt ~1.3x; jerk 8/jerk 2 ratio ~2 in both.
- Tried a separate horizontal jerk for the climb (0.5 and 1.0 m/s^3): climb level-ish (2.8-5.2 deg first take-offs) but the
  trajectory drifted with the drone and snapped back at Hold (10-14 deg on second take-offs). Dropped.
- `MPC_TKO_XY_LOCK` (trajectory held at the lift-off point, PID only): 1.7-2.8 deg, 90 % height 1.9-2.6 s, accel
  setpoint 0.11-0.37 m/s^2 (stock jerk 8: 8.3-11.2 deg, 1.6-2.6 s, 1.60-2.09). Regression profile 4 vs 3 runs: no
  difference in Hold, Position, Land, Return (refused, no GPS), vision-loss failsafe. Table: docs/auto-takeoff-land.md
  section 9. Patch `real/firmware/px4_kakuteh7/tko_xy_lock_v1.18.0.patch`, KakuteH7 build 1,609,244 B (gcc 13.2).
- SIH artefact: after a landing the SIH can leave the airframe resting tilted 2-18 deg, which disturbs the next
  take-off; the scorer's `gnd` column shows it, and `--takeoffs 1` avoids it.
- Seen on the way: at jerk 8 the switch into Land jolts 9-12 deg for ~1 s in the sim (both builds), jerk 4 5-7 deg.

## 2026-12-14: crash `sess223/log100` = motor 2 stop again, on one-way DShot300 with the fan

File: SD `sess223/log100.ulg` (MAVLink log id 0, not the highest id), copied to
`data_bench/fclog/fc_20261214/log0_20000101_070532.ulg` and `~/Documents/log_bay/kakute_20261214/sess223_log100.ulg`.
Same build `0cda9a8`, `PWM_MAIN_TIM0/1 -4` (DShot300), `DSHOT_BIDIR_EDT 0`, `FT_3MOT_EN 0`. Armed `71.3 s`, takeoff
`75.7 s`, Position mode, fault `248 s` after takeoff at `1.12 m`.

- **Order of events**: pilot releases a pitch stick of `-0.84` (`323.3-323.9 s`); current peaks at `26.3 A` at
  `323.70 s` (flight mean `20.8 A`, max `30.6 A`). From `323.72 s` the total current falls (`26.3 -> 13.2 A` by
  `323.84 s`) while motors 1/3/4 still run at `0.24-0.50`. Yaw rate turns negative (`-0.31 rad/s` at `323.84 s`,
  the CCW motor's torque gone), roll negative and pitch positive (rear-left corner drops). Motor 2's command climbs
  `0.44 -> 1.0` by `323.95 s` and stays at `1.0`; motor 1 goes to `0`. Roll `-52 deg`, fall from `1.12 m` at
  `3.4 m/s`, impact `324.40 s` (`-22.9 m/s^2` sample), drone came to rest at `-34 deg` roll, kill switch `325.2 s`.
- **Same signature as `log128/131/134`**: rear-left corner, CCW, the controller saturating motor 2 while the
  current drops. The current falls while the command rises, so motor 2 stopped drawing power: ESC/signal/power side,
  or a prop that came off. No sign of a slowly loosening prop: accel vibration flat `0.155-0.173 m/s^2` from `80 s`
  to `320 s` (5 s windows); gyro `0.06 rad/s` at `310-320 s` follows the stick inputs.
- **Not thermal**: ICM `42-48 C`, BMI `42-48 C`, the same band as the clean flights (`37-51 C`).
- **Not a random rate: stops come in runs, and every clean run started after work on the ESC/power stack.**
  Sequence: motor 1 stops `log67/82/86` (v1.17, no caps, `log77/85` clean between); 2026-12-07 `2x 1000 uF` caps soldered
  on -> `log94 437 s`, `log95 390 s`, `log127 295 s` clean (`19 min`); then motor 2 stops `log128` (`23 s`), `log131`
  (`23 s`), `log134` (`97 s`) with only prop 2 tightened between; 2026-12-11 fan fitted + cap swapped for one 1500 uF
  (plus DShot300 since 12-09) -> `log139-148` clean (`30.4 min`); then this stop at `248 s`. Pattern: good for
  `~20-30 min` airborne after the stack is handled, then the fault comes back and repeats fast. That fits a joint or
  wire on the motor path that rework/handling resets and vibration/heat cycles open again; a constant rate does not
  (an earlier draft of this entry said the clean streak was `~42 %` chance: wrong model).
- **No precursor in the logs**: across `log139 -> crash` motor 2 vs mean `-0.023..-0.008`, accel vib
  `0.167-0.192 m/s^2`, `|dV|` p95 `0.56-0.64 V`, source resistance `39-59 mOhm` are flat. `battery_status` at `5 Hz` can't
  see a joint opening. Ripple p95 fell `1.35-1.51 -> 0.56-0.89 V` when the caps went in (motor 1 run ended), but was
  the same in the motor 2 failing and clean flights.
- Protocol: today's stop was on one-way DShot300 like the clean run, so the protocol is not the whole story. Firmware:
  today's build added `MPC_TKO_XY_LOCK` (take-off only); the 12-12 flash (`MPC_XY_I_HDG`) was followed by clean
  flights, so a new flash does not mark the runs.
- Next: find the joint before flying. Props off, battery, motor test at hover throttle on motor 2 while flexing its
  phase wires, signal wire and the stack; inspect ESC motor 2 / power pad and cap joints under a loupe; check the fan
  mount does not press on wires; swap motor 2 onto another ESC output to see if the fault follows the motor or channel.
- Earlier stops on v1.17 one-way DShot before the caps were motor 1 (the other CCW motor, on the other timer).
- Bench 2026-12-14 (props off, `15.35 V`): actuator test of PX4 motor 2 alone (FC output 2, `PWM_MAIN_FUNC2 102`),
  `8 %` for `3 s`: accepted, `0.62 -> 1.15 A` (`+0.53 A`), and the **rear-left** motor spun (user). The ESC's pad
  labels are not assumed to match PX4 numbers; find motor 2's ESC pads by tracing the rear-left motor's wires.
- Bench A/B 2026-12-14 (props off, `15.32 V`, motor 2 at `8 %`, `10 s` each, `5 Hz` battery current): hands off,
  min `0.75 A`, median `1.03 A`, `0/19` samples at or below idle (`0.65 A`); wiggling the FC-ESC cable, min `0.32 A`,
  median `0.83 A`, `8/20` samples at or below idle (`0.57-0.68 A`, one `0.32 A`, below idle). The motor did not visibly
  stop (it coasts with no prop). The same cable carries the current-sense pin (`log95` had a loose CUR pin), so the
  dips may be the reading, not the motor: next, wiggle it with the motors off.
- Motors-off check (same session): hands off `0.39-0.60 A` (spread `0.21 A`); wiggling the FC-ESC cable `0.00-0.82 A`
  (spread `0.82 A`), voltage steady `15.30-15.34 V`. **The current-sense pin in that cable is loose**: the motor-on
  dips above are mostly the reading, not motor 2. The flight stop is still real (attitude + motor 2 saturation). The
  current-based motor test and current logs are unreliable until the cable is reseated or replaced.
- BDShot bench (2026-12-14 18:22-18:40, props off, `PWM_MAIN_TIM0/1 -7` temporarily, backup
  `fc_backup/kakuteh7_px4_1180_20261214_1822_pre_bdshot_bench.params`; restored to `-4`, reboot, full dump identical).
  Each motor alone at `8 %` for `10 s`, `dshot status` fail_crc on its own channel: motor 2 (Ch2) `6.7 / 3.1 / 6.2 %`,
  motor 4 (Ch1, same timer) `2.5 / 3.7 / 2.7 %`; non-spinning channels `0`. Wiggling the FC-ESC cable with motor 2 on:
  `8.8 %`. Spinning gives reply errors on any channel; the ranges overlap, so the bench does not single out motor 2's
  signal path at `8 %` (no load, no prop). The fault needs load/vibration or is on the power side; still to inspect:
  motor 2's ESC phase pads and FETs, the cap and battery joints, and the FC-ESC cable (its current-sense pin is loose).
- **ESC flipped and rewired (user, 2026-12-14 evening)**: board mirrored, plug header facing the same way; motor
  identity and direction set by the user in QGC (directions live in the ESCs, not in PX4 params). Backup
  `fc_backup/kakuteh7_px4_1180_20261214_1952_post_esc_flip.params`. Only change vs `_1822_pre_bdshot_bench`:
  `PWM_MAIN_FUNC1-4` `104/102/103/101 -> 102/104/101/103`. Output (= ESC channel, cable unchanged) -> motor now:
  1 -> motor 2 rear-left, 2 -> motor 4 rear-right, 3 -> motor 1 front-right, 4 -> motor 3 front-left. The old
  failing channel (output/ESC ch 2) now drives the rear-right motor; rear-left motor 2 is on ESC ch 1 (Timer3).
  Next stop on the rear-right = ESC channel; on the rear-left again = motor 2, its wires or arm.

## 2026-12-14 night: first flight after the ESC flip (`sess229/log100`), clean

Files: `data_bench/fclog/fc_20261214/sess229_log100.ulg` (MAVLink id 6), console
`data_bench/flight_sessions/20261214_203256/`, Jetson bag `rec_20261209_103659` (Jetson clock, 69.5 MB, not copied).
`PWM_MAIN_FUNC1-4 102/104/101/103`, DShot300. Armed `69.4 s`, takeoff `73.2 s`, Position mode, Land mode, touchdown
`369.8 s`, disarm `370.3 s`: `~297 s` airborne, `0` motor stops, failure flags `0`, touchdown `0.30 m` from home.
- Height median `1.15 m`; span `2.89 x 2.15 m`; max `0.73 m/s`; sticks over `0.3`: pitch `23 %`, roll `27 %`, yaw `10 %`
  of the time. Tilt p95 roll `3.7` / pitch `2.9 deg` (max `8.1 / 7.8`); body rate rms `0.093 / 0.083 / 0.074 rad/s`.
- Motors 1-4 mean `0.383 / 0.386 / 0.474 / 0.476`, max `0.48 / 0.48 / 0.57 / 0.57`; largest 100 ms rise `0.10-0.12`.
  **CCW-CW split `-0.091`** (log142-148 and the crash flight `-0.03..-0.01`): the CW motors now carry a constant
  yaw load. New since the crash/rework: arm twist in a T-joint, a bent motor mount, or a prop; check the arms.
- Battery `16.11 -> 14.35 V`, `21.4 A` median, `31.9 A` max, `|dV|` p95 `0.56 V`; BMI `31-46 C`.
- Jetson (console, 282 records in the air): position source lidar `74 %`, VIO `24 %`, holdover/none `2 %`; lidar rank
  3 on `254/282`; self-map 11 builds (712 scans, 3013 cells); VIO quality < 50 in `40/282` (feature-poor, `hyst`);
  EV innovation p50 `0.14` / p95 `0.25 m`; obstacle output `>= 7 Hz` (depth `7.5 Hz`, lidar `6 Hz`).
- One clean `5 min` flight is what the run pattern predicts after rework (`~20-30 min` clean); it does not clear the
  fault yet. A stop on the rear-right would point at old ESC channel 2, on the rear-left at motor 2 / its wiring.

## 2026-12-16: Dec 14–15 flight forensics (`log0` crash, `sess229`, `log13` AM32 EDT drift & FC CPU), param/patch proposals, and log tools

Forensic audit of all 11 PX4 v1.18 (`ver_sw 0cda9a859b81`, Kakute H7, 4S 3300 mAh) ULogs from 2026-12-14..15
(`data_bench/fclog/fc_20261214/`, `fc_20261215/`, `log149_20000101_075428.ulg`), `data_bench/crash_export_20261214/`,
`sess236_esc_heat.png`, and 6 console sessions (`data_bench/flight_sessions/20261214_*`, `20261215_183633`).
Only 3 ULogs were airborne; the other 8 (`log139`, `log144-149`, `sess228`) were disarmed USB bench logs (`0.0 V`).

| Flight (`data_bench/fclog/`) | Console session | Airborne | Outcome | Motors mean `[M1..M4]` | Yaw trim | Air resets (`xy/vxy/z/vz/hdg`) | EV max gap | Battery (`pre -> min`, `I_med`) | FC CPU (`med / p95 / max`) |
|---|---|---:|---|---|---|---|---|---|---|
| `fc_20261214/log0_20000101_070532.ulg` (`sess223`) | `20261214_171519` | `254.8 s` | **CRASH** (M2 loss) | `[0.401, 0.415, 0.435, 0.443]` | `-0.0113` | `5 / 1 / 0 / 0 / 0` | `1,120 ms` (`97.4 s`) | `16.63 -> 14.18 V` (`3.54 V/c`), `20.9 A` (`1,430 mAh`) | `59.9 / 63.3 / 66.8 %` |
| `fc_20261214/sess229_log100.ulg` | `20261214_203256` | `296.6 s` | Clean `AUTO_LAND` (`0.30 m`) | `[0.383, 0.386, 0.474, 0.476]` | **`-0.0453`** | `2 / 0 / 0 / 0 / 0` | `2,014 ms` (`96.9 s`) | `16.73 -> 14.12 V` (`3.53 V/c`), `21.4 A` (`1,724 mAh`) | `60.2 / 63.8 / 70.4 %` |
| `fc_20261215/log13_20000101_070700.ulg` (`sess236`) | `20261215_183633` | `324.5 s` | Clean `AUTO_LAND` (`0.71 m`) | `[0.428, 0.432, 0.427, 0.427]` | `+0.0014` | `1 / 0 / 0 / 0 / 0` | `967 ms` (`117.3 s`) | `16.67 -> 14.14 V` (`3.54 V/c`), **`7.0 A`** (`616 mAh`) | **`72.2 / 75.3 / 79.1 %`** |

**1. `log0` (`sess223`, 2026-12-14) crash root cause — Motor 2 (rear-left CCW) thrust loss + post-impact floor slide:**
- At FC `323.76 s` in POSCTL (`vx = -0.38 m/s`, `h = 1.09 m`), battery current collapsed `26.7 -> 8.0 -> 2.5 A` at
  `323.80 s`, `M2` (`CA_ROTOR1 = (-1, -1, +0.05)`) saturated to `1.00`, `M1` cut to `0.00` (`91` asymmetric saturation
  samples), drone rolled to `-52.7 deg`, fell at `az = -1.0 m/s^2`, and struck the floor at `324.40 s` (`az = -23.94 m/s^2`,
  `imu0` accel clipped `[36, 46, 92]`). Pilot Kill engaged at `325.18 s`.
- Earlier in `log0`, a `22.9 s` EV-pos=NaN outage (`169.8–192.7 s`, `9.9 %` of flight) occurred at `x = -5.0 m` outside the
  initial SelfMap while OpenVINS had `0–6` features; PX4 logged `ev_pos` `rej = 9.9 %`, `innov = 5.01 m`, `test_ratio = 79.6`.
- After impact (`324.5–330.2 s`), the drone sat tipped on the floor (`roll = -34.5 deg`, `rng = 0.11 m`) while still armed
  in POSCTL; PX4 did not declare `landed` due to tilt, so `holdover` chased a `> 2 m` EKF floor slide. Fixed in
  `pos_supervisor.py` (`eval_land_state` tipped-over crash latch: airborne + `h < 0.25 m` + `tilt >= 28 deg` -> `hold + zero-vel`).

**2. `log13` (`sess236`, 2026-12-15, MicoAir 70A AM32 v2.22 BDShot300) — "111 C ESC overheat" is AM32 Issue #376 EDT ADC/VREF drift:**
- Pre-arm (`10–85 s`): `FC_V = 16.67 V`, `ESC_V / FC_V = 0.960–1.021x`, raw `ESC_T = 33–45 C`.
- Late airborne (`350–412 s`): `FC_V` sagged to `14.66 V`, while `ESC_V` rose to **`19.75–21.00 V`** (`ESC_V / FC_V = 1.340–1.435x`,
  `+37.7 %..+40.5 %` impossible on a discharging 4S pack) alongside raw `ESC_T = 97–111 C` (`38` PX4 thermal warnings,
  `corr(ESC_V/FC_V, ESC_T) = 0.769–0.856` on 10 s medians; `0.601` raw airborne). Post-disarm (`419–420 s`) `ESC_V` stayed
  `19.8–21.2 V` while `ESC_T` jumped `+/-20 C` in `0.5 s`.
- Root cause confirmed as **AM32 Issue #376** (`AT32F421` `AM32_F4A_4IN1_F421` ADC/VREF drift, not MOSFET overheating).
- Cross-check implemented across `pos_supervisor.py` (`parse_esc_status`), `preflight.py`, `flight_console.py`,
  `px4_log_metrics.py`, and `flight_report.py`: when `|esc_V - bat_V| > 1.5 V` or `> 10 %`, readings are flagged
  `edt_suspect` (`INFO` / `ESC 111C?`) with **zero** false red alarms or safety aborts.
- Also verified in `log13` writers and `~/src/px4_v118_test/src/modules/uxrce_dds_client/dds_topics.yaml`: stock PX4 v1.18
  does **not** publish `/fmu/out/esc_status` over uXRCE-DDS. Added patch `real/firmware/px4_kakuteh7/uxrce_esc_status_v1.18.0.patch`
  (adds `/fmu/out/esc_status` at `rate_limit: 2.`; verified clean with `git apply --check` against `~/src/px4_v118_test`; not compiled/flashed yet).

**3. `log13` FC CPU (`72.2 / 75.3 / 79.1 %`), `BAT1_A_PER_V` (`19.8`), height hold, and bench DDS disconnects:**
- **FC CPU**: `log13` ran `+12 %` higher CPU than `log0`/`sess229` (`59.9–60.2 %` med) because `IMU_GYRO_DNF_EN = 3`
  (ESC RPM + FFT dynamic notch) and `IMU_GYRO_FFT_EN = 1` ran together redundantly while BDShot RPM telemetry was active.
  Prepared `real/params/proposed/kakuteh7_px4_v118_dec15_opt.params` (`IMU_GYRO_DNF_EN 1`, `IMU_GYRO_FFT_EN 0`; not applied to FC, pending SITL verification).
- **Battery current scale (`BAT1_A_PER_V = 19.8`)**: the new MicoAir 70A 4-in-1 ESC has a ~3x lower current-sense sensitivity
  than the previous ESC, so `log13` read `7.0 A` hover / `616 mAh` (`remaining = 50 %` at `14.14 V` = `3.54 V/cell`) vs real
  `20.9–21.4 A` / `1,430–1,724 mAh` in `log0`/`sess229`. Real 4S voltage curve across all 3 flights: `16.63–16.73 V` pre-arm ->
  `-0.58..-0.62 V` initial hover sag -> `-0.281..-0.304 V/min` hover slope -> `14.12–14.18 V` (`3.53–3.54 V/cell`) transient min.
  Needs bench clamp-meter calibration (`~59–61 A/V` estimate, not guessed into params).
- **Height hold & obstacles (working cleanly across all 3 flights)**: `EKF2_HGT_REF=2, RNG_CTRL=2, BARO_CTRL=1` held
  `|dist_bottom - rng|` median `0.040–0.041 m` / p95 `0.061–0.066 m` with `0` `z/vz` resets despite `-0.36..-1.44 m` baro drift;
  `obstacle_distance` ran `9.6–9.7 Hz` airborne with `0` gaps `> 300 ms` (max `221–245 ms`).
- **Bench DDS disconnects**: `sess222` (`log149`) had periodic `uxrce_dds_client: No ping response` every `57–89 s` (`6 s`
  reconnect, FC CPU `88–98 %` on USB bench), whereas **0** DDS disconnects occurred airborne across all 3 flights (the single
  logged disconnect in `log0` and `log13` happened pre-arm during boot/clock sync).
- **Post-flight tools upgraded**: upgraded `real/laptop/px4_log_metrics.py` (bench-log safe; adds airborne EKF resets, EV
  gaps/aid_src, obstacle gaps/min, ESC AM32 EDT drift check, CPU p95, SD dropouts) and added `real/laptop/flight_report.py`
  (combined ULog + `console.jsonl` health report with `--json`). Verified against `log0`, `sess229`, `log13`, and `log149`.
- **Not verified yet**: flashing/flying `uxrce_esc_status_v1.18.0.patch`, applying `kakuteh7_px4_v118_dec15_opt.params` to the
  real FC, clamp-meter measurement of `BAT1_A_PER_V`, and real-hardware testing of the Jetson/console changes.
- **2026-12-16 12:00 bench follow-up (patched AM32 ESCs + two bench fixes)**:
  - `@am32-patcher` traced the fake `ESC_V` (`16.0-17.25 -> 19.75-21.00 V`) and standstill `ESC_I` (`78-102 A`) further to
    upstream AM32 commit `1922093` deleting `PA6_NTC_ONLY` without adding `NO_VOLTAGE_SENSE`/`NO_CURRENT_SENSE` (MicoAir
    70A has no per-ESC `PA3` divider or `PA6` shunt; shared analog shunt is `10.2 mV/A`). After flashing the patched AM32
    v2.22 firmware on all 4 ESCs, live props-off bench test verified `1-2 C` p2p temp jitter, `0.00 V`, `0.0 A`, `30-45 C`,
    and `3385-3600 rpm` (`+-3.1 %`) across all 4 motors.
  - **Fix 1 (`real/laptop/preflight.py` `motor_test`)**: previously failed `M1 3600 rpm (-4.52 A, 45C) BAD` and
    `M2 3471 rpm (-0.39 A, 39C) BAD` because `delta_a >= 0.05` was still required alongside BDShot eRPM despite shared
    Jetson rail swings and 3x-low `BAT1_A_PER_V`. Now gates pass on `ok_ack and rpm_ok` (`>= 500 rpm`, `+-25 %`) when all
    4 ESCs report eRPM (keeping `delta_a >= 0.08 A` fallback for non-BDShot ESCs) and drains stale MAVLink packets before
    each baseline.
  - **Fix 2 (`real/jetson/bench_ctl.py` `belly_mkv_health` + `docs/flight-console.md`)**: jumping the Jetson clock forward
    7 days (`Dec 9 -> Dec 16`) stalled `belly-cam.service`'s `gst-launch-1.0` (`belly_20261216_115013_0000.mkv` stuck at
    `0 B`) while `systemctl` stayed `active (running)`. Added `belly_mkv_health()` to `bench_ctl.py` checks (`WARN` if
    newest `.mkv` is `0 B` for `>= 5 s` or unchanged for `>= 10 s`).

## 2026-12-16 12:08: `log17` (`sess240`) real-flight baseline on patched AM32 v2.22 ESCs & `BAT1_I_FILT` current ripple analysis

Real `4.44 min` armed (`262.3 s` airborne, `266.3 s` armed) baseline flight on the patched AM32 v2.22 ESCs (`fbc961d`) with
the **pre-optimization** Jetson stack (`data_bench/fclog/fc_20261216/log17_20000101_070604.ulg`, `34.0 MB`, `58` SD dropouts
totalling `7,463 ms`; console `data_bench/flight_sessions/20261216_120847/console.jsonl`):

| Metric | `log13` (`2026-12-15`, stock AM32 2.22) | `log17` (`2026-12-16`, patched AM32 `fbc961d`) |
|---|---|---|
| Airborne / outcome | `324.5 s` / clean `AUTO_LAND` | `262.3 s` (`266.3 s` armed) / clean `AUTO_LAND` |
| PX4 `High ESC temperature` warns | **`38`** | **`0`** |
| ESC temps (min -> end, max) | `33–45 -> 97–111 C` (bimodal `22–33 C` p2p) | **`M1 45->86 (89), M2 38->82 (84), M3 30->73 (75), M4 42->85 (87) C`** (`+41..+44 C` uniform, max step `3–4 C`) |
| ESC EDT voltage / current / `dErr_air` | `19.75–21.00 V` (`1.34–1.44x`), `78–102 A` | **`0.00 V`, `0.0 A`, `dErr_air = [0, 0, 2, 0]`** |
| Motors mean `[M1..M4]` / yaw trim | `[0.428, 0.432, 0.427, 0.427]` / `+0.0014` | `[0.437, 0.437, 0.418, 0.416]` / `+0.0100` (`max_tilt = 9.2 deg`, `0` clips) |
| Battery params / current / mAh | `BAT1_A_PER_V=19.8`, `7.0 A` (`616 mAh`) | `BAT1_A_PER_V=84.0, V_OFFS=0.100, I_FILT=0.0` -> **`I_avg = 20.47 A` med** (`1,468–1,486 mAh`), raw `I` **`-2.67..+58.00 A` (`std 12.75 A`)** |
| EV max gap / air resets (`xy/vxy/z/vz/hdg`) | `967 ms` (`117.3 s`) / `1 / 0 / 0 / 0 / 0` | **`1,796 ms` (`121.9 s`, Build #1)** / `6 / 0 / 0 / 0 / 0` (old stack: 4/4 flights!) |
| Obstacles / height hold | `9.7 Hz` (max `244 ms`) / `|hagl-rng| 0.041 m` | `9.7 Hz` (max `215 ms`, `0` >300 ms) / `|hagl-rng| 0.041 m` (`0` z resets) |
| FC CPU (`med / p95 / max`) | `72.2 / 75.3 / 79.1 %` (`DNF=3 + FFT=1`) | `72.2 / 75.2 / 78.0 %` (`DNF=3 + FFT=1`) |

**Key findings & fixes added (`pos_supervisor.py`, `flight_console.py`, `preflight.py`, `kakuteh7_px4_v118_dec15_opt.params`):**
- **Patched AM32 real-flight confirmation**: eliminated all `38` false thermal alarms, bimodal `22–33 C` jitter, and fake
  `21 V` / `102 A` EDT readings; `flight_report.py` classifies `log17` ESCs as `OK` (`max 89.0 C`).
- **Raw battery current ripple (`BAT1_I_FILT = 0.0`)**: with `BAT1_A_PER_V = 84.0` and `BAT_V_OFFS_CURR = 0.100`, PX4's
  `current_average_a` (`tau = 50 s`, armed-only) was rock-steady (`20.47 A` med, `std 0.16 A`, `1,468–1,486 mAh`), but
  raw `current_a` swung `-2.67..+58.00 A` (`std 12.75 A`, `p95 42.24 A`) on the dashboard. Note: while disarmed, PX4
  resets `current_average_a` to `BAT_AVRG_CURRENT` (`22.50 A` vs real `2.13 A` pre-arm in `log17`), so it must NEVER be
  displayed disarmed.
  - **FC param (`real/params/proposed/kakuteh7_px4_v118_dec15_opt.params`)**: added **`BAT1_I_FILT 0.5`** (`s`, verified in
    `~/src/px4_v118_test/src/modules/battery_status/{module.yaml:71,analog_battery.cpp:102-109,battery_status.cpp:107}`,
    `100 Hz` ADC `AlphaFilter`, range `0.0–5.0 s`). Offline replay on `log17`'s decimated `5 Hz` samples gives `std 12.75 -> 5.28 A`
    with `-0.01 A` bias (`< 0.05 %`); at PX4's `100 Hz` ADC loop rate, white/PWM ripple drops ~4.5x further (`~1.3 A` std).
  - **Jetson & Console (`pos_supervisor.py`, `flight_console.py`, `preflight.py`)**: `pos_supervisor.py` now extracts
    `current_average_a` and computes an unbiased `1.0 s` EMA `current_filt_a` (works both disarmed and armed); `flight_console.py`
    displays `current_filt_a` (plus `(avg XX.X A)` while armed only, never the stale `22.5 A` disarmed reset).
- **4/4 flights on the old Jetson stack hit the SelfMap Build #1 freeze (`1,796 ms` at `121.9 s` -> `xy_reset`)** and
  `50` lidar<->VIO re-anchors / `33.8 %` moving `belly_vel` `tracking weak` — all targeted by our new stack (`_SelfMapWorker`,
  `lidar_drop_grace_s`, `belly_vel` fixes), not yet synced/flown on the real drone.

## 2026-12-16 afternoon/evening: Flights #2–#7 (`log19`, `log20`, `log25`, `log26`, `log27`), ESC `16 kHz` thermal model, `log25` poison fix, `log26` supervisor optimizations, and Teamwork audit

Summary across all 6 airborne flights on `2026-12-16` (Kakute H7 PX4 v1.18.0, patched AM32 v2.22 `fbc961d`, 4S 5300 mAh pack):

| Flight / ULog (`data_bench/fclog/`) | Airborne | `I_avg` med / `V_min` | ESC peak `[M1..M4]` | Air resets `xy/vxy/z/hdg` | FC CPU `med/p95` | Key change / outcome |
|---|---:|---|---|---|---|---|
| #1 `fc_20261216/log17_20000101_070604.ulg` | `261.9 s` | `20.48 A` / `14.19 V` | `[89, 84, 75, 87] C` (`24 kHz`) | `6 / 0 / 0 / 0` | `72.2 / 75.2 %` | Baseline patched AM32 (`fbc961d`), pre-opt Jetson, `DNF=3/FFT=1` |
| #2 `fc_20261216_2/log19_20000101_070430.ulg` | `176.8 s` | `20.98 A` / `14.30 V` | `[91, 86, 78, 90] C` (`24 kHz`) | `0 / 0 / 0 / 0` | `70.2 / 74.0 %` | New Jetson stack + CRSF 20 Hz + `DNF=1/FFT=0`; landed `~0.15 m`, `111` lidar `<70 cm` self-hits |
| #3 `fc_20261216_3/log20_20000101_070404.ulg` | `170.6 s` | `20.44 A` / `14.58 V` | `[88, 83, 74, 86] C` (`24 kHz`) | `0 / 0 / 0 / 0` | `70.1 / 73.4 %` | Hover clamp + `--lidar-rmin 0.32 m` (`0/1,379` self-hits, `+/-3 cm` climb, `5.6/2.5 cm` hover); `f7f6e17` |
| #5 `fc_20261216_4/log25_20000101_070206.ulg` | `47.7 s` | `20.63 A` / `15.22 V` | `[69, 63, 54, 66] C` (`16 kHz`) | `0 / 1 / 0 / 0` | `72.0 / 75.4 %` | `DNF=3/FFT=1` restored + `16 kHz + auto_advance`; white-floor `MTF-01` aliasing poisoned EKF (`+7.90 m`) -> wall touch & kill |
| #6 `fc_20261216_6/log26_20000101_070456.ulg` | `212.7 s` | `20.56 A` / `14.22 V` | `[80, 75, 66, 78] C` (`16 kHz`) | `2 / 0 / 0 / 0` | `72.5 / 75.8 %` | Fixes 1–3 (`EV_vel` + `F=ma` guard + `OF_N_MIN=0.30` + `SA` Alt): white floor to `-8.6 m` clean, `~0.20 m` land; `-5.6..-6.0 C` ESC heat |
| #7 `fc_20261216_7/log27_20000101_070510.ulg` | `235.8 s` | `20.32 A` / `14.18 V` | `[78, 74, 64, 77] C` (`16 kHz`) | `1 / 0 / 0 / 0` | `72.3 / 75.3 %` | 5 supervisor opts: `AutoMap` `1.9 s` match + `8` extends to `-5.6 m`, `140 -> 1` searches, `87 -> 9` `src=none`, `0 ms` VIO vel lag |

### 1. ESC thermal ODE physics model & `16 kHz fixed + auto_advance` validation (`real/laptop/esc_thermal_model.py`)
- Live EEPROM readback via `esc_4way.py` (`real/params/fc_backup/am32_esc_settings_20261216_1701.json`) confirmed all 4
  MicoAir 70A ESCs were already on `24 kHz` fixed (`advance_level=34` = `22.5 deg`, `auto_advance=0`, `DEAD_TIME=75` = `625 ns`).
- Joint ODE fit across `log17/19/20` (`0` per-flight parameters, RMSE `0.80–1.48 C`, `R^2 = 0.977–0.995`): stagnant-stack
  `R_th = 12.10 K/W`, `C_th = 3.20 J/K` (`tau = 38.7 s`, idle `0.95 W` -> `+11.5 C`), active 4-ch loss `3.32–3.58 W`
  (`31.8 %` `I^2 R`, `31.8 %` dead-time body diode, `29.6 %` switching/`Qrr`/`Coss`, `5.7 %` gate).
- Switched all 4 ESCs to **`16 kHz` fixed + `auto_advance=1`** (`advance_level=31` = `19.69 deg` base, backup
  `am32_esc_settings_20261216_1712_16khz.json`). Real-flight validation:
  - `log26` (`212.7 s`, `311.7 W` vs `log17` `305.9 W` `+1.9 %`): steady-state `dT` at `180–212 s` dropped
    **`+42.5 -> +36.5..+36.9 C`** (`-5.6 to -6.0 C`, `-13.5 %`), `M1` peak **`89 -> 80 C`** (`-9 C`), `0` desyncs,
    `IMU1` vib `0.44` vs `0.45 m/s^2`, `IMU0` `1.77 m/s^2`.
  - `log27` (`235.8 s`): `M1..M4` peaks `[78, 74, 64, 77] C` (`dT +38 C`), `0` desyncs.

### 2. Flight #5 (`log25`) white-floor velocity poisoning -> Fixes 1–3 & Gazebo SITL A/B
- **Root cause (`log25`, `47.7 s` airborne)**: over a smooth/shiny floor patch, `belly_vel` gated itself out (`NaN`),
  `MTF-01` optical flow aliased with wrong sign (`+0.37..+1.12 m/s` at `q = 98..113`) pulling EKF2 `vx` to `+7.90 m`
  error (`1` `vxy` reset), and `pos_supervisor.py` blamed truthful OpenVINS (`vio_ekf_err`) and re-anchored it `5x`
  onto the poisoned EKF, causing a slow wall bump and pilot motor kill.
- **Fixes implemented & verified**:
  1. `pos_supervisor.py` (`--vio-vel-std 0.25`, `--vio-vel-max-lead 0.55`): OpenVINS `EV_vel` fallback (NED -> body FRD)
     when `belly_vel` is `None` airborne, clamped within `0.55 m/s` of EKF.
  2. `pos_supervisor.py` (`--ekf-phys-err 0.38`): 1 s velocity-change $F=ma$ tilt-physics guard (`ekf_pois`) so a
     poisoned EKF cannot force healthy OpenVINS to re-anchor (`log25` replay: `64/64` VIO ticks, `0` holdover drops,
     `64/64` `EV_vel` ticks vs `8` re-anchors / `24` holdover before; `log79/80` VIO runaways still caught).
  3. FC params (`real/params/kakuteh7_px4_of_deweight_alt_slot2.params`, backup `*_20261216_1817_pre_fix3_sa.params`):
     `EKF2_OF_N_MIN 0.30`, `EKF2_OF_N_MAX 0.50`, `EKF2_OF_GATE 1.5`, `COM_FLTMODE2 1` (`SA down` Altitude override).
- **Gazebo SITL (`scripts/vio_px4_test.sh --px4-params`)**:
  - `fix12_3b_of_off` (`EKF2_OF_CTRL 0`): **DEADLOCK** — pre-arm `xy_valid` never became true; kept `EKF2_OF_CTRL 1`.
  - `fix12_3a_clean` (`EKF2_OF_N_MIN 0.30`, 70 s faults + push + lidar drop + VIO jump + 360 deg yaw, `--belly-port 0`):
    **PASS** (`ekf_err` p50 `1.1 cm`, p95 `5.7 cm`, max `8.0 cm`, `0` resets, `mot20ms = 0.011`, `EV_vel` `100.0 %`, land `2.5 cm`).

### 3. Flight #6 (`log26`) validation -> 5 supervisor optimizations & Teamwork pre-flight audit
- **`log26` (`212.7 s` airborne)**: Fixes 1–3 held the white-floor excursion to `x = -8.6 m` with `0` `vxy/hdg/z` resets,
  `EV_VEL` `1,981/1,981` (`100.0 %` fused / `0.0 %` rej), `ekf_pois` `10` ticks (`t = 159–161 s`), `SA down` Altitude
  worked (`5.6 s`), touchdown `~0.20 m` from home, PX4 tracking `p50 = 4.5 cm` / `v_p50 = 4.2 cm/s`.
- **Pre-relock in-air error diagnosis (`t = 20–190 s`)**: `|ekf - lidar_ref|` was `0.295 m` p50 / `0.603 m` p75 /
  `0.741 m` p90 / `0.928 m` max (vs `0.068 m` p50 after home relock), caused by 5 `pos_supervisor.py`/`scan_loc.py` issues:
  1. `hover_calm` clamped `pub_step > 0.04 m` to `0.001 m/tick` -> raised teleport threshold `0.04 -> 0.12 m` with strict
     `dt`-scaled `max_step = v_eff * dt` (`Seg 6` wrong-sign ticks `82/140 -> 0/140`, `max corr_m 0.805 -> 0.553 m`).
  2. Locked `srch=1` wide search fired `140x` (`29.1 s` ICP CPU, `51.9 %` core) and walked lidar `+0.64 m` onto a
     corridor alias -> skip search while local ICP holds rank-3 lock (`inl >= 0.50, n >= 24`), enforce `0.35 m / 8 deg`
     alias fence on ALL locked ranks (`rank == 2` / `None` included), throttle out-of-map searches (`1.0 / 3.0 s` after
     3 empty scans), `scan_loc.py` `topk=12`.
  3. `AutoMap` `record_fix` required `inl >= 0.78` (`12` scans in `167 s`, stalled at `747 occ` / `x >= -2.4 m`) ->
     decoupled `extend_min_inl = 0.55`, `extend_min_lxy0 = 12.0`, `dxy <= 0.20 m / 5 deg`, `--self-map-grow 8.0 s`,
     `extend_min_scans = 8`, `extend_min_novel_pts = 40`, plus consensus-gated local-first takeoff match (`min_inl = 0.68`,
     `--auto-map-max-candidates 5`).
  4. Velocity-aided holdover (`--holdover-vel-s 9.0`, `1.0 s` blink grace) cut `log26` `src = none` `87 -> 3` (`-96.6 %`).
  5. OpenVINS `EV_vel` tilt-physics $F=ma$ lag compensation (`ekf_tilt_dv(..., min_span=0.04)`) cut `log26` (`n = 581`)
     `EV_vel` RMSE `-18.4 %` fwd (`0.1386 -> 0.1131 m/s`) and `-19.5 %` right (`0.0594 -> 0.0478 m/s`).
- **Teamwork pre-flight audit (`f853d841`, PX4 SITL built in `/dev/shm`, cleaned up)**:
  - `r2_faults`: `PASS` (`SCORE_GATE=PASS`, `ekf_p50=4.0 cm / p95=14.4 cm / max=17.4 cm`, `EV 100 % fused`, `rst vxy=0 hdg=0`, `mot20ms=0.010`).
  - `r2_check` 3 m square: `PASS` (`ekf_p95=13.6 cm`, true landing `6.3 cm`, `EV 100 % fused`).
  - Caught 3 edge-case bugs (`fast_hit` premature 360-search skip, `0.05 m/tick` clamp floor / zero-crossing bypass,
    `_accept_search_fix` missing `rank == 2` fence) — all 3 fixed, covered by `real/laptop/test_flight_stack_opt.py`
    (**`38/38` PASS**), Python 3.6.9 compiled, and synced to Jetson. Also cataloged 6 Gazebo SITL realism gaps
    (shiny white floor, synthetic `belly_flow` drops + `MTF-01` aliasing, `11 deg` pitched OpenVINS camera, parallel
    corridor alias room, multi-zone AutoMap takeoff/extension, hover-only drift).

### 4. Flight #7 (`log27`, `235.8 s` airborne) — A/B vs Flight #6 (`log26`) & remaining issues
Files: `data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg` (`29.7 MB`), `pos_supervisor_20261216_124456.csv`,
`pos_lidar_20261216_124456.csv`, `belly_vel_20261216_124456.csv`, `auto_map_20261216_113648.npz`.

| Metric | Flight #6 (`log26`, `212.7 s`) | Flight #7 (`log27`, `235.8 s`) | Change |
|---|---:|---:|---|
| `AutoMap` takeoff match | `17.3 s` (`0` matched) | **`1.9 s`** (`inl 0.85`, `4/4` scans) | `-89 %` time |
| `AutoMap` live extensions / occ / reach | `1` / `811 occ` / `x >= -2.4 m` | **`8`** / **`1,370 occ`** / **`x >= -5.6 m`** | `+3.2 m` reach |
| Locked wide searches (`srch=1`) | `140` (`29.1 s` ICP) | **`1`** | **`-99.3 %`** |
| ICP median / CPU core | `65.5 ms` / `51.9 %` | **`39.4 ms` / `39.0 %`** | **`-40 %` / `-12.9 pp`** |
| Airborne `src = none` ticks | `87` (`8.7 s`) | **`9`** (`0.9 s`) | **`-90 %`** |
| `EV_POS` / `EV_VEL` fused | `96.6 %` (`73` rej) / `100.0 %` | **`99.4 %` (`13` rej) / `100.0 %` (`2,164/2,164`)** | `-82 %` pos rej |
| `EV_vel (vio)` lag | `~250 ms` | **`0 ms`** | lag eliminated |
| Airborne resets `xy/vxy/hdg/z` | `2 / 0 / 0 / 0` | **`1 / 0 / 0 / 0`** (`dxy = 2.9 cm`) | `-1` xy reset |
| Median `corr_m` | `0.072 m` | **`0.025 m`** | **`-65 %`** |

**Remaining Flight #7 issues (open for next swarm session):**
1. **Yaw-turn drift at `x = -2.83 m` (`air_t = 90.6–109.7 s`, `+353 deg` spin)**: `0` lidar fixes during the `19 s` turn
   because `132` valid `rank == 2` corridor scans (`t = 40–100 s`) were discarded while `lidar_lost == True` AND `86/186`
   `rank == 2` scans returned `u_perp = NaN` in `real/loopclose/scan_loc.py:656` (eigenvalue threshold `lxy[0] >= 5.0`
   vs `lam[0] < 5.0`). OpenVINS had `0–6` features for `16 s`, while `belly_vel` blinked `NaN` on `26 %` (`49/190`) of
   ticks where `MTF-01` spiked `+1.95 m/s` (`t = 105.1 s`) and `(-1.40, -1.99) m/s` (`t = 112.6 s`) with mean bias
   `(+2.8, -4.1) cm/s` -> `0.76 m` drift (`ekf = (-2.71, +0.01)` vs `lidar = (-3.07, -0.66)`).
2. **New bug — `lidar_last_good_err` corridor-slide snowball (`t = 210–214 s`, `corr = 1.47 m`)**: `map_prior_from_ekf()`
   (`pos_supervisor.py:1845-1848`) feeds `lidar_last_good_err` back into the next ICP prior, pinning lidar along parallel
   corridor walls (`-3.85..-4.09 m`) while the drone moved to `-1.97 m` until dropping and snapping to true `-0.54 m`
   (`inl 0.93–1.00`). Also `AutoMap.record_fix()` (`pos_supervisor.py:3990`) checked `dxy <= 0.20 m` against `prior_ekf`
   (which includes `lidar_last_good_err`) rather than raw `ekf`, admitting one slid `-3.94 m` scan into the map.
3. **`-8 m` unmapped excursion (`t = 140–200 s`)**: map reached `x = -5.6 m` (`0` lidar beyond `-5.6 m`); `ekf_pois`
   fired `15` ticks (`t = 158–161 s`) preventing EKF blowup, leaving `~0.25–0.50 m` solo VIO drift. Minor takeoff note
   (`t = 31–35 s`): pilot walking away behind drone (`Bw: 2.06 -> 8.01 m` while `Fw` held `2.69 m`) briefly pulled ICP `+1.1 m`.

**Not verified yet**: Gazebo SITL re-run after the 3 final Teamwork-audit bug fixes in `pos_supervisor.py`; fixes for
the 3 Flight #7 issues above; charger refill mAh check on `BAT1_A_PER_V 84`.

## 2026-12-19 16:21: Flight #8 (`sess257/log100`, 7.2 min), depth phantoms facing the sunlit doorway, ESC heat

Data: `data_bench/flight_sessions/20261219_162122/` (FC log `data_bench/fclog/fc_20261219/log34_20000101_070818.ulg` = sess257/log100, `console.jsonl`, Jetson bag `rec_20261209_103701`
— the Jetson clock restarts at 2026-12-09 17:36 every boot — and `jetson/` supervisor CSVs). Params: `brake_yaw45` set.
The pilot reports no wobble on stick release and good yaw. `flight_report.py`: airborne 429.3 s, 0 EKF resets,
EV 10 Hz (7 gaps > 200 ms, max 328 ms), obstacles 9.3 Hz, BDShot 0 slip / desync / link loss, max tilt 12.6 deg,
battery 16.63 -> 14.83 V in the air (min 13.84 V = 3.46 V/cell), 2469 mAh, 20.9 A median, R_int 10.1 mOhm/cell,
FC CPU 72.6 % median, 135 lidar <-> VIO re-anchors.

**Depth phantoms.** At x = -5.8 m facing -x (the sunlit doorway, exposure 6.3-11.7 ms at gain 16) the drone would
not go forward on full stick (console t_rel 103-112 s and 166 s). Front bins 70-2 read 81-285 cm while the lidar
(+-15 deg) read 9.9-11.0 m; 10 episodes in the bag, the longest 12.4 s. Flying backwards or sideways over the same
ground reached x = -8.4 m. The phantom ranges recur: 81, 105, 152, 283 cm = disparity 23.7, 18.3, 12.6, 6.8 px
(fx 385 px, baseline 49.9 mm), even ~5.6 px steps above the real ~1.9 px: a repeating texture outside matched 1-4
periods off. With the old `persist_depth` a published value is max of 2 frames, so a 81 cm bin means both frames
were <= 81 cm: the aliasing is stable frame to frame. An approximate replay of the bag's published front bins
through a range-agreement rule cut confirmed phantoms only 188 -> 177 (the bag holds post-filter values, not raw).

Camera depth control read live (advanced mode on): librealsense Default values, `deepSeaSecondPeakThreshold 325`,
texture thresholds 0, `lrAgreeThreshold 24`. Live A/B at the desk (`data_bench/depth_cap/sp_sweep/`, 6 s each,
written while rs_ir_pub streamed, restored to 325 after): depth fill 90.8 % at 325, 85.6 % at 645, 65.3 % at 1000
(< 3 m fill 32.0 / 30.6 / 23.2 %); 1023 is the maximum (1500 is refused).

Fixes (synced to the Jetson 2026-12-19, active from the next Jetson boot; not flown):
1. `rs_ir_pub.py --depth-second-peak 645` (default; 0 = leave the camera's), applied with the other camera
   settings, so a camera reset re-applies it. Log line `depth second-peak threshold 325 -> 645`.
2. `rs_ir_pub.py --depth-sat-thr 250 --depth-sat-grow 8`: depth zeroed where the dotted left IR frame is
   saturated, grown 8 px (`mask_saturated_depth`; Nano 0.13 ms with nothing saturated, 3.3 ms with 15 % of the
   frame saturated). The 5 s log line gains `depth masked (IR >= 250) x %`.
3. `obstacle_px4.persist_depth`: two frames must also agree on the range (+-max(30 cm, 25 %)), else UNKNOWN, so
   the lidar decides in `merge()`. Catches the flicker cases (bin 70: 283 / 154 / 281 / 83 cm), not the stable aliases.
4. IR haze: at the desk (`data_bench/depth_cap/depth_cap_desk.npz`, new `real/jetson/depth_capture.py`) the clean IR
   had a flat grey patch over ~13 % of the middle of the view in both cameras (Laplacian 0.7 vs 6-7 elsewhere):
   the glare fill merged scattered saturated pixels (windows between people) into one region. `ToneMapper` now
   leaves a grown region alone when it is > 4 % of the frame and < 20 % saturated (`--tm-glare-blob-max-frac 0.04`);
   solid lamps (35-45 % dense after the grow) are filled as before.
Tests: `TestBrightDoorwayDepth` in `test_flight_stack_opt.py`; laptop suites 626 passed, 6 failed on missing
`rl/runs/2026-12-17_colab_rd` files only.
Still to verify: a fixed-length `depth_capture.py` facing the doorway in daylight (fill and front bins), then fly.

**ESC heat.** Per-ESC temperature at arm -> end: 42 -> 83 (max 85), 36 -> 77, 28 -> 68, 40 -> 79 C; every ESC rose
+39 to +41 C, so the 14 C spread is sensor offset / position in the stack, not load. Steady state ~3 min, still
+0.5 C/min at 7 min. RPM median 6314 / 6085 / 5900 / 5971 at equal commands (0.445 / 0.446 / 0.438 / 0.438): the CCW
pair (ESC 0, 1) spins 3-7 % faster (props differ?). Battery 311 W median (20.8 A). `esc_thermal_model.py` predicted
74 C for ESC 1 at 16 kHz + auto advance; the flight peaked 85 C, so the PWM change gave ~-4 C, not -10 C.
The remaining lever is the thermal path (model: -40 % R_th = -16 C): ESC out of the closed stack or into prop wash,
or a thermal pad + small heatsink.

## 2026-12-21 19:28: Flight #13 (`sess262/log100-101`), two of three RTHs landed, stops from a too-small lidar map

Bags `rec_20261221_122849`, `rec_20261221_123258`, session `20261221_192500`. Full write-up: [2026-12-22_handoff.md](2026-12-22_handoff.md).

- RTH 1 from 12.0 m and RTH 2b from 10.5 m landed 0.12 and 0.09 m from the corrected home. RTH 2a from 10.9 m was cancelled.
- Auto-Map matched `auto_map_20261219_124037.npz` (581 cells). Scans matched: 95 % at 0-2 m, 67 % at 2-4 m, 10 % at 4-6 m,
  0 % beyond 8 m. With VIO at 1-4 features this left no position source for 38 s in RTH 1 and 16.5 s in RTH 2a.
- `hall_merged_20261220.npz` (4,892 cells) replayed over the same scans: 100 % fixes in the RTH 2a stop, 15 % and 48 % in the
  two parts of the RTH 1 stop (7-10 points per scan there).
- Belly velocity reached the EKF for most of both stops.

Fixes (2026-12-22, not flown): near-home yaw hold and `acquire` / `return` bounce (`6a95e1c`); fuller map first and more tries in
Auto-Map; RTH on belly velocity for up to 30 s. Fixture `real/laptop/fixtures/flight13_automap.npz`, tests `TestFlight13Fixes`.
Joined probe scans against one scan at a time, hall map only, one try per window over the first 40 s: 11 against 8 locks of 36 (log100)
and 9 against 3 of 63 (log101). Retrying each scan in turn gave one wrong place (3.7 m, 70 deg off), so it was not used.
