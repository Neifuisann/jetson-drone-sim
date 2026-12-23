# VIO into PX4: first bench runs, SITL suites and first flights (2026-12-02 to 2026-12-19)

Moved here word for word from [vio-px4.md](../vio-px4.md) on 2026-12-23. "Default", "not flown" and "next" mean the date of that entry. How it works now is in vio-px4.md.

### SITL & offline replay results (2026-12-03, `scripts/vio_px4_test.sh --ev supervisor`, 2 runs each)

Fault suite (`--profile faults`, 110 s airborne: 2 Gazebo pushes, 360 deg yaw, 0.8/1.2/1.5 m VIO jumps,
2 lidar dropouts, featureless corridor, mid-air OpenVINS kill + restart, realistic VIO drift 3 % /
2 deg/min / 0.06 m/sqrt(s), `obstacle_px4.py` running; full-rate 250 Hz `actuator_motors`):

| Config (2 runs each) | EKF err p50 / p95 (m) | Yaw max err (deg) | Largest EKF step (m) | Max motor step in 20 ms | Airborne resets xy / vxy / hdg |
|---|---|---|---|---|---|
| EV off (`EV_CTRL 0`) | 0.168-0.202 / 0.271-0.297 | 1.73-4.51 | 0.008 | 0.011-0.013 | 0 / 0 / 0 |
| Old `vio_px4` (`EV_CTRL 13`) | 0.746-1.000 / 1.020-1.118 | 1.56-3.19 | 0.096-0.150 | 0.045-0.093 | 1 (0.095-0.151 m) / 1 / 0 |
| `pos_supervisor` (`EV_CTRL 1`) | **0.087-0.094 / 0.178-0.186** | 1.05-2.33 | **0.008** | **0.011** | 2 (max 0.007 m) / 0 / 0 |
| `pos_supervisor` (`EV_CTRL 9`, 2026-12-03) | **0.107-0.111 / 0.184-0.234** | **0.34-0.62** | **0.008** | **0.011-0.013** | 2 (max 0.006 m) / 0 / 0 |
| `pos_supervisor` v2 (`EV_CTRL 9`, 2026-12-04, `sup9_v2_faults_r1/r2`) | **0.040-0.101 / 0.198-0.200** | **0.4-1.1** | **0.008** | **0.013** | 2 (max 0.007 m, 99 % EV fused) / 0 / 0 |

3-minute hover drift (`--profile hover3m`, 180 s hover with realistic VIO drift, 2 runs each):

| Config (2 runs each) | EKF err p50 / p95 (m) | Final 3-min drift (m) | Yaw max err (deg) | Largest EKF step (m) | Max motor step in 20 ms | Resets xy / vxy / hdg |
|---|---|---|---|---|---|---|
| EV off (`EV_CTRL 0`) | 0.005-0.011 / 0.006-0.015 | 0.027-0.032 | 0.11-0.28 | 0.000 | 0.001-0.002 | 0 / 0 / 0 |
| Old `vio_px4` (`EV_CTRL 13`) | 0.931-1.252 / 1.397-1.678 | 1.123-1.718 | 5.33-5.78 | 0.002-0.042 | 0.002-0.017 | 0-2 / 0-1 / 0 |
| `pos_supervisor` (`EV_CTRL 1`) | 0.052-0.076 / 0.065-0.124 | 0.074-0.131 | 0.13-0.39 | 0.000 | 0.002 | 0 / 0 / 0 |
| `pos_supervisor` (`EV_CTRL 9`) | **0.011-0.013 / 0.016-0.020** | **0.025-0.027** | **0.10-0.15** | **0.000** | **0.002** | **0 / 0 / 0** |

Offline replay of real `log79_20000101_000158.ulg`, `log80_20000101_000226.ulg`, and `log85_20000101_070920.ulg` +
`rec_20261204_131232`: raw VIO stepped up to `3.764 m` (`log79`), `0.404 m` (`log80`), and `5.399 m` (`18` jumps
`> 0.25 m`, `59` sessions in `log85`); `pos_supervisor.py` + `imu_kakute_20261204.yaml` + scaled `scan_loc.py`
cut `log85` VIO sessions `59 -> 1`, achieved `57.7 %` `hover_hold`, kept `reset_counter = 0`, and exact `0.0063 m/tick`
(`0.050 m/s`) slew limit. Post-hardening `replay_pos_supervisor.py` (2026-12-05): `log85 --mode vio` `pub=934 (vio=698),
reanchors=28, reset_cnt=0, max_innov=0.127 m, max_abs_step=0.097 m`; `log79/80 --mode lidar_vio` `log79 pub=690,
reanchors=5, max_innov=0.099 m`; `log80 pub=146, reanchors=10, max_innov=0.073 m`.

### Harder 5-scenario SITL stress suite (2026-12-05, `scripts/vio_px4_test.sh --suite`, Cycles 1-4)

5 harder fault scenarios (`<= 0.15 m` `ekf_p95` gate, `8.10-8.69 deg` sustained wind tilt, `15.47-15.70 deg` gusts,
world-fixed `rank=2` corridor, yaw slips, long blackouts):

| Scenario | Cycle 1 -> Cycle 4 `ekf_p95` (m) | Cycle 4 `p50 / max / fin` (m) | Cycle 4 `d0_bias / yaw_max / mot20ms / rst(xy/vxy/hdg)` | Status |
|---|---|---|---|---|
| `s1_long_blackout` | `0.285 -> 0.083` | `0.014 / 0.126 / 0.015` | `+0.02° / 0.18° / 0.019 / 1,0,0` | **PASS** |
| `s2_yaw_slips` | `0.249 -> 0.204` | `0.034 / 0.309 / 0.029` | `-0.06° / 0.68° / 0.010 / 1,0,0` | FAIL (`sim/` plateau) |
| `s3_world_corridor` | `0.616 -> 0.227` | `0.040 / 0.280 / 0.010` | `-0.01° / 0.46° / 0.018 / 1,0,0` | FAIL (`sim/` plateau) |
| `s4_wind_gusts` | `0.175 -> 0.082` | `0.025 / 0.143 / 0.016` | `-0.02° / 0.52° / 0.006 / 0,0,0` | **PASS** |
| `s5_combined_chaos` | `0.539 -> 0.275` | `0.051 / 0.361 / 0.024` | `-0.03° / 0.48° / 0.007 / 1,0,0` | FAIL (`sim/` plateau) |

- **5/5 `flight=PASS`**, `0 vxy_rst`, `0 hdg_rst`, `ekf_step_exc <= 0.033 m`, `ev_fused = 99.8-100.0 %`.
- **Why `s2`/`s3`/`s5` plateaued (`sim/` limits, not `pos_supervisor.py`):** `sim/models/x500_full/model.sdf:27,32` has
  `<include>` (`-0.10 0 -0.1`) vs `<joint>` (`0 0 -0.1`) mismatch giving `+0.0444 m/s` (`+30 deg/s`) / `-0.0647 m/s`
  (`-30 deg/s`) optical-flow bias, and `sim/openvins/estimator_config.yaml` drops to `feat <= 4` (or diverges `27.311 m`
  in `s3`) during `360 deg` hover yaw turns; PX4 integrates the biased flow during `--lidar-drop` (`s2`) or `rank=2`
  corridors (`s3`, `s5`). Not yet verified live on the Jetson Nano hardware after merge.

### Continuous XY comparison (2026-12-13, offline only)

After sync, add `--fusion-shadow` to `vio_bench.sh --px4 --supervisor --lidar` for a disarmed
comparison. It writes `data/vio_px4/xy_shadow_<UTC>.csv` at 10 Hz. PX4 continues receiving
the existing supervisor output. The new estimate has no publisher and does not change yaw,
height, map building, velocity or the two-scan relock gate.

`xy_fusion.py` interpolates local position using FC timestamp_sample in ROS time. It tracks
one XY offset from the FC. Healthy VIO increments correct relative motion. Each accepted lidar
fix updates that offset once at the scan stamp, undoing any newer VIO increments for comparison.
A corridor only corrects across its walls. VIO restart discards the previous increment and keeps
the map correction. The estimate expires after 2.5 s without either input. Landing hold, an FC
position or heading reset, or a gap over 150 ms in FC samples clears the history. Rows report
the latest FC sample plus the offset, sample ages and cumulative counts. Missing XY is NaN.
The existing matcher still uses the supervisor's DDS source-time history and one pose per scan.
The shadow cannot recover an incorrect map or identify a loop on its own.

[Two room2 replays](2026-12_sensor-fusion.md#2026-12-13---d430-rate-fc-sample-time-and-continuous-xy-during-losses)
showed the largest gain during lidar loss. No change to flight defaults.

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
`MPC_JERK_MAX 3.5`, `MPC_XY_VEL_P_ACC 1.8`, [journal](2026-12_sensor-fusion.md)). `vio_px4.py` also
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

## First runs of the link on the drone (2026-12-02)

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

## Changes after the flights of 2026-12-16 to 2026-12-19

- **Flight #6 (`log26`) in-air drift, lidar CPU, and AutoMap frontier optimizations (2026-12-16)**:
  Before the final home lidar relock (`t < 190 s`), `log26` still had `0.295 m` median / `0.741 m` p90 / `0.928 m` max
  in-air `|ekf - lidar_ref|` error (despite PX4 position tracking `p50 = 4.5 cm`), caused by 5 Jetson supervisor issues:
  1. **Hover drift swallowing (`pos_supervisor.py` Step 3)**: `hover_calm` clamped any `pub_step > 0.04 m` to `0.001 m/tick`
     and pinned wrong-sign innovation (`Seg 6`: `29 cm` real drift swallowed into `corr_m 0.43 -> 0.805 m`, `82/140` ticks
     wrong-sign `pub_y`). Raised sudden teleport threshold `0.04 -> 0.12 m` while keeping strict `dt`-scaled
     `max_step = v_eff * dt` (respects `v_nudge` at all tick rates under 9 cm hover jitter); `Seg 6` replay dropped
     wrong-sign ticks `82/140 -> 0/140` (`max corr_m 0.805 -> 0.553 m`).
  2. **Locked-state `want_search` & corridor-alias walk (`pos_supervisor.py` `_should_lidar_search`/`_accept_search_fix`,
     `scan_loc.py` `topk=12`)**: `inl < 0.78` triggered `140` unnecessary `srch=1` wide searches while already locked
     (`29.1 s` of `110.3 s` total ICP CPU = `51.9 %` of 1 Nano core) and walked lidar `+0.64 m` onto a false corridor alias
     (`t = 121..136 s`, `1.42 m` snap at `138 s`). Never search while local ICP holds a valid rank-3 lock (`inl >= 0.50`,
     `n >= 24`); enforce the `<= 0.35 m / 8 deg` alias fence on ALL locked searches (including `rank == 2` / `None`, plus
     `+0.08` inl when already rank-3); throttle out-of-map searches (`1.0 / 3.0 s` after 3 empty scans). `log26` locked
     searches `140 -> 0`.
  3. **AutoMap frontier extension & fast room match (`AutoMap`)**: `record_fix` previously required `inl >= 0.78` (only
     `12` scans near takeoff passed in `167 s`, stalling the map at `747 occ` and losing lidar for `50 s` on the `-8.6 m`
     leg). Decoupled `extend_min_inl = 0.55` + `extend_min_lxy0 = 12.0` + `dxy <= 0.20 m / 5 deg` (`306` frontier scans
     pass in `log26`), lowered `--self-map-grow 15 -> 8 s`, `extend_min_scans 15 -> 8`, `extend_min_novel_pts 80 -> 40`;
     added local-first takeoff match pass (only skipping 360 deg search after multi-scan consensus confirms) and
     `min_inl = 0.68` (`--auto-map-max-candidates 5`).
  4. **Velocity-aided holdover (`--holdover-vel-s 9.0`)**: keeps `EV_pos` alive at `pos_std = 1.50 m` up to `9.0 s` while
     `belly_vel` is healthy (`1.0 s` blink grace), cutting `log26` airborne `src = none` ticks `87 -> 3` (`-96.6 %`) to
     eliminate the `73` NaN `EV_pos` rejections and `2` airborne `xy_reset_counter` steps (`t = 83.7, 121.1 s`).
  5. **OpenVINS `EV_vel` tilt-physics lag compensation**: propagates differentiated VIO velocity forward from its window
     midpoint (`~250 ms` lag) using pure attitude tilt $F=ma$ (zero EKF velocity feedback); `log26` (`n = 581`) `EV_vel`
     RMSE dropped `0.1386 -> 0.1131 m/s` (`-18.4 %`) fwd and `0.0594 -> 0.0478 m/s` (`-19.5 %`) right.
  Verified via `test_flight_stack_opt.py` (`38/38` pass), `log26` replay, Gazebo SITL `/dev/shm` `r2_faults` (`PASS`,
  `ekf_p50=4.0 cm / p95=14.4 cm`, `EV 100 % fused`, `rst vxy=0 hdg=0`, pre-audit-fix build), Jetson Python 3.6.9
  compile (`sync.sh`), and **Flight #7 (`log27`, 2026-12-16, `235.8 s` airborne)**:
  - `AutoMap` matched `auto_map_20261216_113648.npz` at takeoff in **`1.9 s`** (`inl 0.85`, `4/4` scans, vs `17.3 s / 0`
    in `log26`) and performed **`8` live frontier extensions** (`811 -> 1,370 occ`, extending map reach to `x = -5.6 m`
    vs `-2.4 m` in `log26`).
  - Locked-state wide searches dropped **`140 -> 1` (`-99.3 %`)**; ICP median dropped `65.5 -> 39.4 ms` (`-40 %`, CPU
    `51.9 -> 39.0 %` of 1 Nano core); airborne `src = none` ticks fell **`87 -> 9` (`-90 %`)**; `EV_POS` fused
    `99.4 %` (`13` rej vs `73`), `EV_VEL` fused **`100.0 %`** (`2,164/2,164`, `0` rej), `EV_vel (vio)` lag `250 -> 0 ms`,
    airborne resets `xy/vxy/hdg/z = 1/0/0/0` (`dxy = 2.9 cm`), median `corr_m` `0.072 -> 0.025 m` (`-65 %`).
  - **Remaining issues found in `log27` (open for next swarm)**:
    1. *Yaw-turn drift at `x = -2.83 m` (`air_t = 90.6-109.7 s`, `+353 deg`)*: `0` lidar fixes during the `19 s` spin
       (`132` valid `rank == 2` corridor scans discarded because `lidar_lost == True` and `86/186` `rank == 2` scans had
       `u_perp = NaN` in `scan_loc.py:656` when `lxy[0] >= 5.0` while `lam[0] < 5.0`), while OpenVINS had `0-6` features
       and `MTF-01` spiked `+1.95 m/s` / `(-1.40, -1.99) m/s` during `belly_vel` blinks (`26 %` of ticks) -> `0.76 m` drift.
    2. *`lidar_last_good_err` corridor-slide snowball (`t = 210-214 s`, `corr = 1.47 m`)*: `map_prior_from_ekf()` feeds
       `lidar_last_good_err` back into the next ICP prior, pinning lidar along parallel corridor walls (`-3.85..-4.09 m`)
       while the drone moved to `-1.97 m`; `AutoMap.record_fix()` also checked `dxy <= 0.20 m` against `prior_ekf` rather
       than raw `ekf`, admitting one slid `-3.94 m` scan.
    3. *`-8 m` excursion (`t = 140-200 s`)*: beyond map reach (`x = -5.6 m`), `ekf_pois` fired `15` ticks (`t = 158-161 s`)
       preventing EKF blowup, leaving `~0.25-0.50 m` solo VIO drift.
  Not yet Gazebo-retested after the 3 final audit bug fixes in `pos_supervisor.py`.
- **Flight #2 (`log31`, 2026-12-18, `rec_20261218_134722`) dim-room VIO, belly-vel, AutoMap, and sparse-lidar optimizations (2026-12-19, synced & flown in `log33`)**:
  1. **Manual in-place yaw relaxation (`--pos-std-lidar-yaw 0.90`, `xy_sticks_centred`)**: relaxes lidar `pos_std` to `0.90 m` while keeping `yaw_std = 0.10 rad` and `hover_calm` active during pure manual yaw (`|wz| >= 10 / 6 deg/s`, `speed < 0.25 m/s`, XY sticks centred, EKF velocity healthy) to stop `+260 ms` delayed-horizon XY orbit limit cycles (in `log33`, 13 yaw turns held `1.6-8.0 cm` p50 radius).
  2. **`BellyVel` smooth-tile hysteresis (`soft_min_nin = 20`, `soft_min_good = 0.65`, `soft_hold_s = 3.0 s`, `yaw_min_nin = 16`)**: keeps `min_nin = 25` for cold-start acquisition (`0` extra false sends on `log27` white floor), while bridging non-yaw dips to `20 <= nin_med < 25` after a strong lock at `1.45x` std (`"ok soft"`, never refreshing strong-lock age). On `log31` replay (`n = 2,450` ULog-covered airborne ticks): armed uptime `79.4 -> 88.7 %` (`+9.3 %`), `tracking weak` `441 -> 188` (`-57.4 %`), velocity error vs EKF `p50 = 0.046 -> 0.049 m/s`; in `log33` live flight, `belly_vel` held `91.9 %` overall (`93.3 %` airborne during yaw).
  3. **Dim-room VIO feature curve (`--feat-min 2 --feat-good 8`, was `3 / 10`)**: `rec_20261218_134722` showed OpenVINS 1 s displacement accuracy at `feat 5-7` (`p50 0.032-0.045 m`, `p90 0.096-0.126 m`) matched `feat >= 8` (`0.030 / 0.101 m`); keeps `n <= 4` rejected (`q <= 33`), keeps `n = 5` usable (`q = 50`) and `n = 6` recovering (`q = 66 >= 65`) at gentle `pos_std = 0.45 m`. On `log31` replay: `vio_usable` `1,909 -> 2,336` (`+42.7 s`), airborne `source = none` **`87 -> 0` ticks** (eliminates both airborne `xy_reset_counter` steps).
  4. **`AutoMap` repeatable-cell trigger (`extend_min_new_cells = 6` default, `fast_frontier >= 10` novel cells with `>= 3` hits)**: stops 1-cell transient-ray rebuild spam (`log31` flew `24` rebuilds / `26.1 s` CPU, `10` adding `0-4` cells). On `rec_20261218_134722` bag replay: already-mapped rebuilds `26 -> 7` (`-73.1 %`, `0-4`-cell spam `13 -> 0`, `occ 1,089 -> 1,144`), and trimmed-frontier rebuilds `28 -> 10` (`-64.3 %`, spam `11 -> 0`, `occ 845 -> 910`) because genuine far walls accumulate cleanly to `3` hits instead of being flushed early.
  5. **Locked sparse rank-3 lidar (`18 <= n < 24`, `inl >= 0.65`, `lxy0 >= 1.5*thr`, `pos_std = 0.28 m`; relock stays strict) + `_scan_overlaps_map_bbox` + consecutive-unusable search backoff (`0.4 / 1.0 / 1.5 s`, `1.5 / 3.0 / 4.0 s`) + skip impossible `wide_search` when `n_raw < relock_min_pts`**: saves `66` locked hallway scans from false `bad_fix` rejections in `log31`, skips `49/49` out-of-map searches with `0` missed good fixes on `rec_20261218_134722`, and cuts `did_search 1/2` CPU `25.41 -> 14.79 s` (`-41.8 %`).
- **Flight #8 (`sess257/log100`, 2026-12-19 16:21, 7.2 min)**: no wobble, yaw good. Facing the sunlit doorway
  at x = -5.8 m the D430 gave stable aliased depth (81-283 cm, lidar 10 m) and PX4 collision prevention held the
  drone. Fixed in `rs_ir_pub.py` (second-peak threshold 645, saturated-IR depth mask, glare fill no longer greys
  large sparse regions) and `obstacle_px4.persist_depth` (range agreement); synced, not flown. ESCs +40 C over
  the flight (max 85 C): the thermal path, not PWM frequency, is the lever now. Journal 2026-12_kakute-h7-px4.md.
- **Flights #3–#4 (`log32` / `log33`, 2026-12-19) obstacle self-hit guard, sunlight IR sharpness, lidar gyro deskew, motor chatter notch, braking wobble fix, and `45 deg/s` yaw (synced to Jetson & applied to Kakute H7)**:
  1. **Obstacle rear self-hit guard (`obstacle_px4.py`)**: `--lidar-rmin 0.32 -> 0.50 m` (`--sim` stays `0.15 m`) + 2-scan close-hit persistence (`--lidar-persist 2`, `persist_lidar_close()`); `log32` replay cleared `CP#7` `47 -> 801 cm`, and `log33` live flight recorded `0` mid-flight `< 60 cm` false rear hits.
  2. **Sunlight doorway IR sharpness & fast AE (`rs_ir_pub.py`)**: `ToneMapper` tightened to `glare_thr = 248.0`, `glare_max_frac = 0.05` so large sunlit doorways stay sharp instead of smearing grey while compact `< 5 %` lamp glares still clamp; `AutoExposure` indoor<->sunlight step sped up (`0.45 / 0.65` drop, `urgent` on `ratio > 2.0` or `< 0.50`).
  3. **50-ray YDLIDAR strong relock & CW gyro deskew (`pos_supervisor.py`)**: `strong_relock` / `strong_2d_lock` fixed from `lxy[0] >= 50.0` to `n_pts >= 36 and lxy[0] >= max(15.0, 3.0 * thr)`; added `deskew_scan_yaw()` + midpoint scan timestamping (`t_start + 0.5 * scan_time`) + `scan_yaw_rate_ned()` to remove `7.5 deg` / `+-26 cm` intra-scan smear at `45 deg/s` yaw (`--sim` stays a no-op).
  4. **FC tuning (`kakuteh7_px4_motor_cool_dz.params`, `kakuteh7_px4_brake_yaw45.params`, `kakuteh7_px4_smooth_move.params`)**: `40.5 Hz` static gyro notch + `IMU_GYRO_CUTOFF 30` / `IMU_DGYRO_CUTOFF 15` + trimmed roll/pitch D & pitch P cut `log33` `25-49 Hz` pitch torque `-88.9 %`, motor `|d1|_p95` `5.0 -> 0.9 %` (`-82 %`), and `imu0` accel/gyro vib `-47 % / -53 %` (confirming `60-70 C` motor warmth is normal 4S hover $I^2 R$ loss, not PID chatter); `MPC_ACC_HOR 1.5 -> 0.9` + `MPC_JERK_MAX 3.5 -> 4.5` eliminates `StickAccelerationXY` braking oscillation (`rebound 6.7 -> 0.9 deg`, `lock 3.2 -> 1.0 s` in closed-loop sim, not yet flight-tested); `MPC_MAN_Y_MAX 20 -> 45 deg/s`, `MPC_MAN_Y_TAU 0.20 -> 0.25 s` (not yet flight-tested).
