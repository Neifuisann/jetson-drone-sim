# VIO into PX4 EKF2 (Kakute H7 drone)

How OpenVINS reaches the Kakute H7's EKF2 on PX4 v1.17 as external vision (EV). The ArduPilot version
is [vio-flow-fusion.md](vio-flow-fusion.md) (`vio_mavlink.py`). State: built and tested in PX4 SITL on
2026-12-02 ([journal](journal/2026-12_sensor-fusion.md)). On the drone: FC side flashed and set up
2026-12-02 (DDS link on TEL1), Jetson side in `vio_bench.sh --px4`; waiting for the USB-TTL adapter.

## How it works

```
D430 IR pair ─┐
FC IMU (DDS: vehicle_angular_velocity + vehicle_acceleration) ─┴─ OpenVINS ── vio_px4.py ── /fmu/in/vehicle_visual_odometry
                                                    /fmu/out/vehicle_attitude, vehicle_local_position ──┘   (uXRCE-DDS)
FC: EKF2 = IMU + EV (position, velocity, yaw) + flow + rangefinder + baro
```

- `real/jetson/vio_px4.py` reuses `vio_mavlink.py`'s `Bridge`: the same quality score (SLAM feature
  count, sigma growth, divergence = 0), and each OpenVINS session is rotated and shifted onto the EKF's
  yaw and position at its start.
- Sent as `POSE_FRAME_NED`, velocity in `BODY_FRD`, quality 0-100. EKF2 drops samples under
  `EKF2_EV_QMIN 50` and the flow carries alone. After a quality drop `< 50`, `Px4Bridge` holds quality
  `< 50` until it recovers `>= --q-recover` (65) for `--q-hold` (0.5 s) so flicker during turns does
  not restart `ev_yaw` and trigger EKF2 velocity resets.
- `send_odometry` sends the smoother 2-step secant velocity with `--vel-std 0.25` (`deriv3` stays active
  inside `Bridge` for divergence/jump detection); `/ov_msckf/init_state` publishes at 20 Hz only when
  `/ov_msckf/poseimu` has been silent `> 0.3 s` (startup or mid-air restart).
- Position std in the message is fixed at 0.15 m, not OpenVINS's own sigma. That sigma is relative to
  take-off and only grows, so EKF2 would trust VIO less the longer it flies.
- No re-align while OpenVINS keeps running (`--realign-after 0`). Only a restarted OpenVINS starts a new
  session.
- PX4 does not send flow over DDS, so the ArduPilot bridge's VIO/flow cross-check is off here.

## Parameters (SITL values; for the drone after a bench check)

| Parameter | Value | Why |
|---|---|---|
| `EKF2_EV_CTRL` | 13 (or 9: drop EV vel) | horizontal pos + yaw (`9`, `kakuteh7_px4_smooth_move.params`) avoids `reset_vel_to_vision` kicks during turns (`13` adds EV vel; 5 if compass is trusted) |
| `EKF2_MAG_TYPE` | 6 (init only) with EV yaw | compass sets the start heading, then VIO holds it |
| `EKF2_EV_QMIN` | 50 | same cut as `VISO_QUAL_MIN 50` on ArduPilot |
| `EKF2_EV_DELAY` | 0 | `timestamp_sample` is the pose's own time; PX4 subtracts this on top |
| `EKF2_EV_NOISE_MD` | 0 | message variances (max'ed with `EKF2_EVP_NOISE` / `EVV_NOISE` 0.1) |
| `EKF2_BARO_CTRL` | 1 (as on the Kakute) | with rangefinder-only height, EV velocity resets vz on every sample (below) |

## SITL results (2026-12-02, `scripts/vio_px4_test.sh`, x500_full in the indoor room, 0.7 m/s at 1.5 m)

EKF2's position (what the drone flies on) against ground truth, after a 2D yaw + offset fit:

| Case | flown | EKF error RMSE / max | true landing point from take-off |
|---|---|---|---|
| flow + rangefinder only (`--ev none`) | 22 m (3 m square) | 0.331 / 0.730 m | 0.436 m |
| VIO, NED, EV yaw, compass at start only | 22 m | **0.089 / 0.242 m** | 0.128 m |
| VIO, NED, compass yaw (`EV_CTRL 5`, mag auto) | 23 m | 0.127 / 0.603 m | 0.095 m |
| VIO, FRD frame, EV yaw | 33 m | 0.272 / 1.275 m | 0.043 m (1.9 m off the path in flight) |
| VIO, FRD, re-align after 1 s (`vio_mavlink.py` default) | 42 m | 2.665 / 4.196 m | 3.620 m |
| VIO, NED, EV yaw, 68 m room loop (`--route room`) | 76 m | 0.101 / 0.304 m | 0.152 m |
| ground truth as EV (bridge check), EV yaw | 22 m | 0.028 / 0.091 m | 0.030 m |

## Traps found

1. **FRD frame + EV yaw = yaw resets.** EKF2 v1.17 resets its yaw to EV and clears `yaw_align` every time
   EV yaw fusion (re)starts in an FRD frame. Each quality dip (fast turns: 0-5 SLAM features) then caused
   two resets of up to 1.8 rad: EV, then the compass realigning it. NED (the bridge already aligned the
   frame) fuses yaw as a plain measurement.
2. **Compass heading in this sim drifted 35-46° against the true heading** over a 25 m square in 2 of 3
   runs (the switch from heading to 3D mag fusion reset the yaw at 29 s). EV yaw with the compass for the
   start heading only fixed it. The real drone flies indoors next to steel, so expect the same or worse.
3. **Re-aligning a session on every quality dip locks in heading errors.** With EV yaw fused, a new
   session takes whatever heading the EKF drifted to while VIO was out. In one 3 m square, 18 re-aligns
   left the heading 67° off.
4. **Rangefinder-only height + EV velocity.** PX4 v1.17 fuses rangefinder height through `fuseHaglRng`,
   which never refreshes `_time_last_hgt_fuse`. So `isHeightResetRequired()` is always true, and EV
   velocity fusion resets vz on every EV sample (5583 resets in one flight). The land detector then
   never saw "landed", because the land setpoint restarts at each reset. With `EKF2_BARO_CTRL 1` (the
   Kakute's setting) baro fusion keeps the timer fresh.

## OpenVINS restarted in the air from the FC's state

OpenVINS initialises from stillness. A restarted OpenVINS in flight (a crash, or `vio_view.py` killing
a diverged one) never got going in SITL: "failed static init: platform moving too much", 672 times over
the rest of a room loop, which then ran on flow alone. `sim/patches/openvins-init-state.patch` adds the
ROS parameter `topic_init_state`. While OpenVINS is not initialised, it starts from the newest state on
that topic (via `VioManager::initialize_with_gt`) at the first camera frame. `vio_px4.py --init-topic
/ov_msckf/init_state` publishes the FC's attitude, position and velocity for it, converted to
north-west-up / FLU.

| Room loop, OpenVINS killed ~45 s in (2 runs each) | EKF error RMSE / max | landed from take-off |
|---|---|---|
| fresh OpenVINS waits for stillness (stock): never came back in the air | 0.347 / 0.684, 0.194 / 0.541 m | 0.492, 0.614 m |
| fresh OpenVINS starts from the FC's state | 0.118 / 0.253, 0.218 / 0.444 m | **0.067, 0.179 m** |

With the topic set, the first OpenVINS on the ground also takes the FC's state (once, over its own
static start, which succeeds a frame earlier); the flights were fine with that, biases start at 0.
On the drone: run OpenVINS with `-p topic_init_state:=/ov_msckf/init_state`, and run `vio_px4.py` with
`--init-topic`. The patch is in the laptop's OpenVINS tree, which `sync.sh --vio` copies into the
Jetson image.

## First real flights: state and pre-flight (2026-12-02 evening)

FC (backup before: `real/params/fc_backup/kakuteh7_px4_1170_20261202_1956.params`):
`real/params/kakuteh7_px4_vio_cp.params` (`EKF2_EV_CTRL` 0 -> 13, `EKF2_EV_QMIN` 0 -> 50, `CP_DIST` -1 -> 0.8)
and `real/params/kakuteh7_px4_pb04_flowrot.params` (`SENS_FLOW_ROT` 4 -> 0, docs/kakute-h7.md) applied;
velocity limits as before (`MPC_VEL_MANUAL` / `MPC_XY_VEL_MAX` 1.0 m/s). The SD card's
`etc/logging/logger_topics.txt` now also logs `vehicle_visual_odometry`, `estimator_aid_src_ev_pos|vel|yaw`,
`obstacle_distance(_fused)` and `collision_constraints` (`real/params/kakuteh7_logger_topics.txt`); after
an FC reboot the logger ran 63 topics at 67 KiB/s, 0 dropouts.

Guards against VIO running away (the walked loop `rec_20261202_121922` diverged to 3-5 m/s with
quality >= 50 on 71 % of those poses): `vio_px4.py --speed-max 2.5` (quality -1 above it; 26 % left in
the replay) and `vio_view.py --reset-speed 2.5` (restart after 0.5 s, from the FC's state). In the
props-off test (log sess152/log100) VIO diverged once while being put down: its quality fell to 1-8
from the first metre, 0 of those samples were fused, and EKF2's own gate rejected them too (test ratio up
to 17.9).

Jetson side on the drone (props off, still, `vio_bench.sh --px4 --lidar`, obstacles on by default):
OpenVINS 13.6 updates/s, `vio_px4.py` 15 Hz at 70-115 ms, obstacles 6.1 Hz, VIO 11.4 Hz arriving in
the FC, load 6.4.

Pre-flight: `real/laptop/flight_console.py` / `preflight.py` (docs/flight-console.md). The log67 crash was a
stopped motor 1 after an EV velocity reset, not mechanical (journal 2026-12-03).

First flight (`data_bench/fclog/log67_flight.ulg`, 2026-12-02 night, 176 s hover + moving + turns,
ended by motor 1 failure): VIO fused `73.2 %` pos / `99.8 %` vel / `71.8 %` yaw, but `440-821 ms` lag
early (`1265-1309 s`) ended in a `21.5 s` VIO outage (`1309-1330.5 s`), and quality flickering across
`50` during turns (`10` re-entries) triggered `10` EKF2 velocity resets with `6.6-13.7 deg` roll/pitch
kicks; collision prevention (`CP_GUIDE_ANG 30`, `CP_DIST 0.8`) + `168` single-frame `20-34 cm` D430
spikes deflected moving stick acceleration `> 15 deg` on `55 %` of samples. Fixes now in repo (NOT yet
synced to Jetson or applied to FC): `vio_px4.py` quality hysteresis (`--q-recover 65 --q-hold 0.5`),
2-step secant velocity (`--vel-std 0.25`), on-demand `init_state`; `obstacle_px4.py` `raw=True` CDR +
`--depth-rmin 0.35 --depth-persist 2`; and `real/params/kakuteh7_px4_smooth_move.params` (`CP_GUIDE_ANG 0`,
`CP_DIST 0.7`, `CP_DELAY 0.20`, `EKF2_EV_CTRL 9`, `MPC_MAN_Y_MAX 50`, `MPC_MAN_Y_TAU 0.20`,
`MPC_JERK_MAX 3.5`, `MPC_XY_VEL_P_ACC 1.8`, [journal](journal/2026-12_sensor-fusion.md)). `vio_px4.py` also
defers aligning new OpenVINS sessions during `< --feat-min` blind spots (`--no-defer-align` to turn off),
and `obstacle_px4.py` adds yaw-stabilized `ObstacleFilter` + 12 Hz dual-source publishing (`--lidar-kth 3`).
Closed-loop SITL checks (`scripts/log67_sim_test.sh`, `t810_loaded_full` across 4 scenarios: `log67`,
`table_low`, `pillar_slalom`, `vio_outage`, `opt_v2` 2x each): `0` turn `vxy` resets across all 8 `opt_v2` runs,
moving `|d(tilt)/dt|` p90 dropped `56-58 -> 13-23 deg/s`, `spk%` `12-22 % -> 0.0 %`, and EKF XY RMSE stayed
`0.02-0.11 m` without collisions (`min_obs_m 0.73-1.35 m`). Not flown on the real drone or timed on the Jetson Nano yet.

Before each flight:
1. FC first, then the Jetson: `vio_bench.sh --px4 --lidar` once the FC is up. **If the FC reboots, restart
   the Jetson stack**: after one, `vio_px4.py` saw stamps jump (25 s "lag"), opened 64 sessions and sent
   nothing. The agent may need ~40 s to re-establish the DDS session after a start.
2. Hold the drone still on the ground ~2 s (OpenVINS initialises from stillness), then check
   `vio_px4: sent ~75 in 5 s`, `session 1`, and once it moves `q` >= 50; on a still drone with few features
   it reads q ~41 and EKF2 flies on flow alone, as intended.
3. Position mode is the one that uses VIO and collision prevention. Way out of anything odd: Altitude mode
   (no horizontal position, no collision prevention). If the Jetson stops sending obstacles, Position mode
   holds and does not move sideways: switch to Altitude.
4. After the flight: the FC log (`sess*/log*.ulg`) and `~/drone_ws/data/vio_px4/*.csv` on the Jetson.

## Slow absolute position supervisor (`real/jetson/pos_supervisor.py`, 2026-12-03)

Why: real logs showed direct VIO fusion is too tight for EKF2 — `log67_flight.ulg` (2026-12-02) had EV
velocity resets producing 0.27 motor-command steps in 20 ms, and `log79`/`log80` (2026-12-03) had
OpenVINS drift ~1 m/s and step up to 3.76 m while hovering, pulling EKF position 0.55 m and triggering
17 + 7 EKF position resets. With EV off (`log82`), EKF drifted with no absolute anchor.

```
/scan (6 Hz) ── scan-to-map ICP (worker thread, EKF prior) ──┐
/ov_msckf/poseimu + points_* (OpenVINS) ─────────────────────┼─ pos_supervisor.py ── /fmu/in/vehicle_visual_odometry (8 Hz)
/fmu/out/vehicle_{attitude,local_position}, manual_control ──┘     (position + yaw only, rate-limited <= 5 cm/s)
obstacle_px4.py (independent) ─────────────────────────────────────────────────────── /fmu/in/obstacle_distance (~10-18 Hz)
```

How `real/jetson/pos_supervisor.py` keeps EKF2 fast and smooth on IMU + PB04 flow + rangefinder while
correcting drift slowly:

- **Single EV publisher, position + yaw only**: never fuses velocity (`velocity = NaN` with
  `VELOCITY_FRAME_BODY_FRD` so PX4's `ev_control.cpp` does not early-return) and never sends VIO height
  (`EKF2_EV_CTRL` omits VPOS; `position[2]` echoes EKF z with variance 100 m^2 because `EKF2.cpp:2282`
  requires finite z to accept x/y).
- **Priority `lidar (rank-3) > VIO > none`**: scan-to-map ICP runs in a worker thread using the EKF pose
  as prior (not VIO), so lidar keeps working even if OpenVINS restarts or diverges. Rank < 3 (featureless
  corridor / open space) falls back to VIO; if neither is healthy, it publishes nothing and EKF2 rides on
  optical flow.
- **Slow by construction**: 8 Hz publish rate (125 ms, safely inside PX4's `EV_MAX_INTERVAL = 200 ms`),
  large reported std (`0.35 m` moving lidar, `0.45 m` VIO), tight gate (`EKF2_EVP_GATE 3.0`), and a
  `0.05 m/s` (`5 cm/s`, `6.25 mm/tick`) slew limit on how fast the published position may move away from
  EKF + previous offset (plus `0.25 m` max lead so EKF2 never hits `no_aid_timeout_max` resets).
- **Re-anchoring instead of jumps**: `reset_counter` stays `0` forever (incrementing it forces an EKF2
  hard reset in `ev_control.cpp:52`). Single-frame VIO jumps (`> 0.25 m`), speed `> 2.5 m/s`, 1 s
  VIO-vs-EKF drift `> max(0.35 m, 45 % of EKF motion)`, quality drops, and lidar <-> VIO switches are
  re-anchored internally at the current EKF pose with zero step; lidar relocks keep the room-map anchor
  and slew the accumulated offset back at `<= 5 cm/s`.
- **Hover-hold mode**: when sticks are centred, EKF speed `< 0.10 m/s`, tilt `< 5 deg`, and lidar has a
  rank-3 fix (`>= 50` matched pts, inliers `>= 0.60`, held `>= 0.5 s`), `pos_std` tightens to `0.20 m`
  (`yaw_std 0.10 rad`). Moving or tilted immediately returns to `0.35 m` (lidar) / `0.45 m` (VIO).
- **Params file (not yet applied to the FC)**: `real/params/kakuteh7_px4_pos_supervisor.params`
  (`EKF2_EV_CTRL 9` [or `1` for conservative pos-only first check], `EKF2_EVP_GATE 3.0`,
  `EKF2_EVP_NOISE 0.15`, `EKF2_EVA_NOISE 0.05`, `EKF2_EV_NOISE_MD 0`, `EKF2_EV_QMIN 50`, `EKF2_EV_DELAY 0`).

### SITL & offline replay results (2026-12-03, `scripts/vio_px4_test.sh --ev supervisor`, 2 runs each)

Fault suite (`--profile faults`, 110 s airborne: 2 Gazebo pushes, 360 deg yaw, 0.8/1.2/1.5 m VIO jumps,
2 lidar dropouts, featureless corridor, mid-air OpenVINS kill + restart, realistic VIO drift 3 % /
2 deg/min / 0.06 m/sqrt(s), `obstacle_px4.py` running; full-rate 250 Hz `actuator_motors`):

| Config (2 runs each) | EKF err p50 / p95 (m) | Yaw max err (deg) | Largest EKF step (m) | Max motor step in 20 ms | Airborne resets xy / vxy / hdg |
|---|---|---|---|---|---|
| EV off (`EV_CTRL 0`) | 0.168-0.202 / 0.271-0.297 | 1.73-4.51 | 0.008 | 0.011-0.013 | 0 / 0 / 0 |
| Old `vio_px4` (`EV_CTRL 13`) | 0.746-1.000 / 1.020-1.118 | 1.56-3.19 | 0.096-0.150 | 0.045-0.093 | 1 (0.095-0.151 m) / 1 / 0 |
| `pos_supervisor` (`EV_CTRL 1`) | **0.087-0.094 / 0.178-0.186** | 1.05-2.33 | **0.008** | **0.011** | 2 (max 0.007 m) / 0 / 0 |
| `pos_supervisor` (`EV_CTRL 9`) | **0.107-0.111 / 0.184-0.234** | **0.34-0.62** | **0.008** | **0.011-0.013** | 2 (max 0.006 m) / 0 / 0 |

3-minute hover drift (`--profile hover3m`, 180 s hover with realistic VIO drift, 2 runs each):

| Config (2 runs each) | EKF err p50 / p95 (m) | Final 3-min drift (m) | Yaw max err (deg) | Largest EKF step (m) | Max motor step in 20 ms | Resets xy / vxy / hdg |
|---|---|---|---|---|---|---|
| EV off (`EV_CTRL 0`) | 0.005-0.011 / 0.006-0.015 | 0.027-0.032 | 0.11-0.28 | 0.000 | 0.001-0.002 | 0 / 0 / 0 |
| Old `vio_px4` (`EV_CTRL 13`) | 0.931-1.252 / 1.397-1.678 | 1.123-1.718 | 5.33-5.78 | 0.002-0.042 | 0.002-0.017 | 0-2 / 0-1 / 0 |
| `pos_supervisor` (`EV_CTRL 1`) | 0.052-0.076 / 0.065-0.124 | 0.074-0.131 | 0.13-0.39 | 0.000 | 0.002 | 0 / 0 / 0 |
| `pos_supervisor` (`EV_CTRL 9`) | **0.011-0.013 / 0.016-0.020** | **0.025-0.027** | **0.10-0.15** | **0.000** | **0.002** | **0 / 0 / 0** |

Offline replay of real `log79_20000101_000158.ulg` and `log80_20000101_000226.ulg`
(`real/laptop/replay_pos_supervisor.py`): raw VIO stepped up to `3.764 m` (`log79`) / `0.404 m` (`log80`)
with `0.969 m` / `1.222 m` innovations; `pos_supervisor.py` kept max innovation `<= 0.071 m` (`log79`) /
`0.109 m` (`log80`), `reset_counter = 0`, and max relative step `0.0063 m` (`0.050 m/s` exact rate limit).
Full numbers in [journal](journal/2026-12_sensor-fusion.md). Not yet timed on the Jetson Nano or flown.

## Run it

Sim (supervisor):
```bash
scripts/vio_px4_test.sh --ev supervisor --profile faults --ev-ctrl 9 --mag-type 6 \
  --evp-gate 3.0 --evp-noise 0.15 --eva-noise 0.05 \
  --lidar-map data_bench/sim_lidar/map1_slam.npz --obstacles --init-from-fc --vio-restart 95 \
  --fault-args '--seed 1 --drift "0.03 2.0 0.06" --vio-jumps "22:0.8:0,58:1.2:90,71:1.5:180" --lidar-drop "10-18,88-94" --corridor "65-77"'
```
Sim (legacy): `scripts/vio_px4_test.sh --ev vio --mag-type 6 --ev-ctrl 13 [--route room] [--record DIR]`
(`--ev none` for flow only, `--ev truth` to fly on the simulator's pose).

On the drone:

```bash
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --px4 --supervisor [--lidar [--lidar-map hall_map.npz]]'
```

The link (2026-12-02): Kakute TEL1 (T1/R1) -> 3.3 V USB-TTL adapter -> Jetson USB, 921600 baud,
FC params `real/params/kakuteh7_px4_uxrce_tel1.params` (applied). `--px4` starts `MicroXRCEAgent` on the
adapter (`/dev/serial/by-id/*-port0`, or `--px4-dev`), `px4_imu_to_ros.py --source filtered`,
`vio_px4.py --init-topic /ov_msckf/init_state`, `obstacle_px4.py`, and OpenVINS with
`-p topic_init_state:=/ov_msckf/init_state`. `drone-ros:vio` is built on `drone-ros:humble`, which has
`px4_msgs` and the agent.

**`UXRCE_DDS_PTCFG 1` is required.** The ROS nodes in `vio_bench.sh` run CycloneDDS with
`ROS_LOCALHOST_ONLY=1` (kept since a cable unplug starved OpenVINS on 2026-11-17). Cyclone then sees `lo`
as not multicast-capable and discovers by unicast to 127.0.0.1 only, while the agent's default Fast-DDS
participant announced the Jetson's other addresses. Test 2026-12-02: PX4 SITL (SIH) on the laptop over
UDP into the agent in `drone-ros:humble` on the Jetson: 0 `/fmu` topics with the default, 67 with
`PTCFG 1`, and `/fmu/in/vehicle_visual_odometry` published from the container arrived in PX4. A
default Fast-DDS profile for the agent (`FASTRTPS_DEFAULT_PROFILES_FILE`) did not help: PX4 creates
its participant from its own XML. (`ros2 topic list` against a just-started ros2 daemon also shows 0
topics; use `--no-daemon --spin-time 4` or `ros2 topic echo --once`.)

First run on the drone (2026-12-02, CP2102 adapter, `vio_bench.sh --px4`, drone still on the floor of
the lit hall, `EKF2_EV_CTRL 0`): FC `uxrce_dds_client` "connected", timesync converged, 46.5 KB/s FC ->
Jetson (about half of 921600) and 2.7 KB/s back, cycle 2.2 ms avg / 13.8 ms max; FC CPU 34.5 % (26.2 %
without DDS, the client 7.4 %). On the Jetson `/fmu/out/vehicle_angular_velocity` 245 Hz, `/fmu_imu`
192 Hz, `vio_px4.py` sent ~15 Hz and PX4's `vehicle_visual_odometry` arrived 71 ms after its sample
time. OpenVINS, though, tracked only 2-9 SLAM features (a stool and chair 0.5 m in front of the
camera, shiny floor, exposure 9-10 ms at gain 248), drifted 0.12 m in 45 s standing still, then
diverged (-2.9, +4.5 m, 1-2 m/s) and was restarted (quality 1 throughout, so EKF2 would have dropped
it). Also not yet right for this drone: `--imu-rot fwd` assumes a level camera, while the image's far
wall sits above the centre (camera pitched down ~6-10 deg, the 12 deg mount), and the time shift is
the bench FC's. Kalibr on the drone is the next step.

Fixes after that run (2026-12-02):
- Camera-IMU rotation `fwd_down12` (rs_ir_pub.py): the D430 is pitched 12 deg down (payload design,
  confirmed by the user), now the `--px4` default. `real/jetson/cam_tilt_check.py` (floor plane from the
  depth image vs the FC attitude) gave 11.7 deg once, but 9-20 deg with other fit regions over the
  shiny, cluttered hall floor; use it on a clear matte floor.
- CycloneDDS participant limit: with `ROS_LOCALHOST_ONLY` it discovers over participant indices 0-9 only,
  so the 11th DDS participant on the Jetson fails ("Failed to find a free participant index"). Test:
  13 nodes, 4 failed (and the ros2 CLI); with `MaxAutoParticipantIndex 32` in `CYCLONEDDS_URI`, 0
  failed. `vio_bench.sh` sets it for every run.
- CPU: with everything on, the Nano ran at load 7 (OpenVINS 95 %, `px4_imu_to_ros.py` 68 %,
  `vio_px4.py` 63 %, `obstacle_px4.py` 42 %, `vio_view.py` 21 %, `rs_ir_pub.py` 16 %, `ir_tap.py` 10 %,
  agent 10 %); OpenVINS fell to 7-9 Hz, `vio_px4.py` ran ~1 s behind and OpenVINS logged "No IMU
  measurements to propagate". DDS rates: `vehicle_attitude` 99 Hz (no rate limit in dds_topics.yaml),
  `vehicle_acceleration` 100 Hz, `vehicle_angular_velocity` 245 Hz. `obstacle_px4.py` is now opt-in
  (`--obstacles`).
- Rerun without `obstacle_px4.py` (3 min, still drone, `fwd_down12`): OpenVINS 22.7 Hz, 5 ms behind,
  lag to the FC 63-96 ms, load 5.0; still 1-11 features, ~0.3 m drift in a minute and one divergence
  (8.1 m/s, lag 0.8 s and 6 "No IMU measurements" warnings around it, OpenVINS restarted). A still drone
  is the worst case here: `--px4` keeps ZUPT to the start only (as the sim's drone config), and without
  parallax MSCKF features are not used, so the "features" count stays near 0 and nothing holds the IMU
  bias. Next: a hand-carried loop with the drone, then Kalibr.
- First loop with the drone (2026-12-02 evening, `rec_20261202_111348`, carried near the mark, ~29 m of
  path within 1.3 m of it): VIO ended 0.33-0.82 m from the start over 6 replays (3 configs tie), yaw
  +2.5 to +11.8 deg; the FC's own EKF ended 4.51 m off with 39 deg of heading error. Time shift measured
  +10.8 ms (no better than 14.8 ms in replays). Journal: 2026-12_sensor-fusion.md.
- Kalibr on the drone (2026-12-02, `rec_20261202_115024`, 32 mm AprilGrid, `drone1c`): fx 373, camera
  8.6 deg down, time shift 9.8 ms. On the same loop, 4 replays each: xy 0.18-0.46 m, z <0.1 m, yaw ~3 deg
  vs 0.25-0.63 m, z 0.21 m, yaw -0.2 to +9.5 deg with factory + `fwd_down12`. Now the `--px4` default
  (`openvins_bench/imucam_kalibr_drone_20261202.yaml`, shift 0.0098; docs/calibration.md).

Before EV fusion:
1. Wire the adapter (docs/kakute-h7.md), run `--px4`, check `/fmu_imu` ~ the gyro rate and
   `uxrce_dds_client status` "connected" on the FC.
2. ~~Kalibr on the drone and the time shift~~ done 2026-12-02 (`--px4` default since). Still: a walked
   loop that goes several metres out, to check the scale (Kalibr's VIO path was 26-28 m vs factory's 29 m
   on the near-mark loop; which is right is unknown). The first try, `rec_20261202_121922` (~20 m out), diverged
   at ~90 s with either calibration on open shiny floor with few corners and motion blur (journal 2026-12_sensor-fusion).
3. Bench, props off: carry the drone 1 m forward and 1 m right; EKF position must follow. Set
   `EKF2_EV_CTRL` last.
