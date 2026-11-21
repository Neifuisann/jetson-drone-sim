# Journal: ArduPilot drone in Gazebo, floors / light / noise with OpenVINS in the loop (Nov 20-21 2026)

How the closed-loop sim of [../sim-ap.md](../sim-ap.md) was built, what was wrong on the way,
and the batch results behind [../autonomy-plan.md](../autonomy-plan.md).

## 2026-11-20/21: building it

ArduCopter 4.8.0 SITL (`2959cdfa` + the flow-average patch) driven by Gazebo Harmonic through
ardupilot_gazebo (`f116b03`, JSON, lock-step), the iris airframe with the drone's sensors added
(`sim/models/ap_quad`), OpenVINS (`sim/openvins_fc`) on the rendered IR pair, `vio_mavlink.Bridge`
sending ODOMETRY, an image-based MTF-01P stand-in sending OPTICAL_FLOW + DISTANCE_SENSOR at
100 Hz on SERIAL1, a 3 m square at 1.5 m in GUIDED. Smoke runs were tagged `smoke1..8`,
`tune_*`, `dbg_*`, `chk_*`, `shadow*` (logs deleted; the findings are below).

Things that were wrong, in the order found:

1. OpenVINS publishes no pose during its zero-velocity updates on the ground, so a runner that
   waits for VIO before arming waits forever. VIO starts at take-off; arm without it.
2. The runner's own ROS node sat on ROS domain 0 while everything it started was on 40+i.
3. 4.8 renamed `WPNAV_SPEED` (cm/s) to `WP_SPD` (m/s): with the old names the square was flown
   at 2.7 m/s with 0.5 m overshoot. With `WP_SPD 1`: 1.34 m/s peak, 0.06 m overshoot.
4. Phase correlation on 48x48 frames: +0.1 px at rest, +30-50 % at 0.2-0.44 px/frame, lost at
   2 px/frame (synthetic frames of the floor texture). Global Lucas-Kanade (2 pyramid levels):
   unbiased to 1 px/frame, 0.02 px noise. Flow then read 0.91 of the truth through
   vio_mavlink's own conversion, because ArduPilot's OPTICAL_FLOW `ground_distance` is the EKF's
   height of the vehicle origin, ~0.14 m less than what the sensor sees at 1.4 m.
5. The iris on copter.parm rate gains limit-cycles in roll at 17.4 Hz, 0.47 rad/s std on the
   IMU (also with no gusts and no VIO). OpenVINS then rejected every MSCKF update. ATC_RAT_RLL
   P/I 0.09, D 0.002: 0.002 rad/s. Pitch was clean.
6. **`AHRS_EKF_TYPE` was 10**: ardupilot_gazebo's iris has `no_time_sync 1`, and
   `SIM_JSON.cpp` then defaults the AHRS to the simulator's truth "as otherwise EKF is likely to
   diverge". Runs 1-7 flew on perfect state; flow-only "held" 2 cm and closed the loop to 7 mm.
   With time sync on and `AHRS_EKF_TYPE 3`: flow-only hold 0.30 m, loop 0.40 m (smoke8).
7. `vio_mavlink.py` rated VIO by features in the last update, 100 at 35. OpenVINS's
   `points_msckf` holds ~0-2 points, `points_slam` up to max_slam 25: quality topped out at 66
   and averaged 43-55, under `VISO_QUAL_MIN 50` half of the time, so the FC dropped half of a
   good VIO stream (smoke8: 49 % fused). Rescaled to 100 at 15, 0 at 3. The bench config has
   the same max_slam 25, so this applies to the real drone.
8. The FC IMU for VIO was point-sampled from Gazebo's IMU at 200 Hz. The rotors put 0.49 m/s2
   of z vibration at 200 / 400 Hz on the airframe, which folds to ~0 Hz at 200 Hz. Changed to
   sampling at 1 kHz and low-passing like ArduPilot (accel 20 Hz, gyro 40 Hz) before taking
   every 5th sample; OpenVINS then estimates a 6.5-7.5 ms camera-IMU offset (the filters' group
   delay), as it should. Whether this mattered is NOT shown: the runs before and after differed
   in other ways too, and `nominal_imuraw_s1` (1 kHz, no low-pass, every 5th sample) later flew
   as well as the filtered runs (loop 0.09 m). The VIO run-to-run spread is large (see below).
9. Scored against true north the VIO looked 0.35-0.49 m off mid-loop; the best-fit rotation
   between EKF frame and truth was 0 to -3 deg. Setting the EKF origin gives ArduPilot a
   location and it then applies the declination (13 deg at SITL's site); the heading offset is
   now measured once flying, and positions are scored in the EKF's frame.
10. OpenVINS had ~20 features per camera, detected 0 new ones per frame (FAST threshold 20 on
    a sparse room, the top 40 % of the image empty background), sent ~0 features to its MSCKF
    update (615 of 755 frames: "MSCKF update (0 feats)"), and in a hover the SLAM set died out
    (25 -> 1). In `nominal_vio_s1` this froze the VIO position for ~3 s at quality 100 while the
    drone crept 0.15 m/s; the EKF followed it 0.6 m off before the feature count dropped. A
    ceiling was added to every room (did not change the MSCKF count: 0.4 mean). vio_mavlink's
    1 s speed check (> 0.4 m/s) never fired; it was replaced by a 2 s displacement check
    (> max(0.3 m, 30 %)), which on a replay of that run trips at 49.2 s (VIO quality fell at
    49.6 s) and does not trip on the good seed-2 run (0.25 m tripped once in seed 2's hold).

## 2026-11-21: batch results

`python3 sim/ap/batch.py` over `sim/ap/cases_{sweep,flowrate,failsafe,qualmin,rerun,flowtrust,armcheck}.txt`,
2-4 sims at once (load 14-20 on 12 threads, real-time factor ~0.6-0.9; lock-step, so results do
not depend on it). All runs: 3 m square at 1.5 m, 1 m/s, flow scale error 1.04 / 0.97, VIO lag
80 ms. **Gusts**: `GustForce` never loaded in the first batches (its registered name is
`gz::sim::v8::systems::GustForce`; fixed with an alias), so only the last group has them; the
`nominal_gust15_*` runs had none. "hold max" = hold1 (20 s after take-off); "loop" = mean
distance from the start during hold2; "wp err" = mean over the 4 corners of the distance from
the target over each leg's last 2 s; all in the EKF's frame. `fell / landed` = true height
< 0.3 m in a flight phase (furniture or EKF land), `flew away` = > 8 m from the start.
`shiny_benchcfg_s1` hung at start and was not rerun.

**Flow handling, flow only, nominal and shiny** (metres; flow q 0-255)

| case | hold max | wp err | loop | EKF-truth max | VIO err max | VIO fused % | flow q | result |
|---|---|---|---|---|---|---|---|---|
| stock_flow_nom_s1 | 0.567 | 0.925 | 1.074 | 1.147 |  |  | 255 | ok |
| stock_flow_nom_s2 | 0.706 | 0.723 | 0.887 | 1.089 |  |  | 255 | ok |
| nominal_flow_s1 | 0.298 | 0.383 | 0.361 | 0.596 |  |  | 255 | ok |
| nominal_flow_s2 | 0.241 | 0.212 | 0.484 | 0.461 |  |  | 255 | ok |
| fast_flow_nom_s1 | 0.335 | 0.418 | 0.373 | 0.632 |  |  | 255 | ok |
| fast_flow_nom_s2 | 0.206 | 0.204 | 0.424 | 0.41 |  |  | 255 | ok |
| div5_flow_nom_s1 | 0.295 | 0.4 | 0.284 | 0.549 |  |  | 255 | ok |
| stock_flow_shiny_s1 | 0.442 | 0.919 | 0.752 | 1.353 |  |  | 208 | ok |
| shiny_flow_s1 | 0.2 | 1.482 |  | 1.802 |  |  | 199 | fell / landed during wp2 |
| fast_flow_shiny_s1 | 0.254 | 1.656 |  | 2.766 |  |  | 203 | flew away (8.1 m from start) in wp2 |

**Flow handling with VIO, nominal** (metres; flow q 0-255)

| case | hold max | wp err | loop | EKF-truth max | VIO err max | VIO fused % | flow q | result |
|---|---|---|---|---|---|---|---|---|
| stock_vio_nom_s1 | 0.138 | 0.194 | 0.062 | 0.367 | 0.403 | 99 | 255 | ok |
| nominal_vio_s1 | 0.085 | 0.154 | 0.033 | 0.29 | 0.388 | 99 | 255 | ok |
| nominal_vio_s2 | 0.122 | 0.191 | 0.057 | 0.331 | 0.387 | 99 | 255 | ok |
| fast_vio_nom_s1 | 0.106 | 0.334 | 0.366 | 0.546 | 0.69 | 99 | 255 | ok |

**Floors and light, VIO + flow** (metres; flow q 0-255)

| case | hold max | wp err | loop | EKF-truth max | VIO err max | VIO fused % | flow q | result |
|---|---|---|---|---|---|---|---|---|
| shiny_vio_s1 | 0.049 | 0.127 | 0.068 | 0.472 | 0.293 | 92 | 208 | ok |
| shiny_vio_s2 | 0.062 | 0.217 | 0.147 | 0.368 | 0.405 | 97 | 205 | ok |
| shiny_dim_vio_s1 | 0.134 | 0.252 | 0.458 | 0.472 | 0.696 | 91 | 34 | ok |
| epoxy_vio_s1 | 0.074 | 2.087 |  | 5.822 | 1.301 | 86 | 210 | fell / landed during wp1 |
| lowtex_vio_s1 | 6.145 | 2.968 |  | 5.678 | 31.685 | 0 | 8 | flew away (8.0 m from start) in wp1 |
| lowtex_vio_s2 | 6.664 |  |  | 8.03 | 9.267 | 72 | 6 | fell / landed during hold1 |
| lowtex_dim_vio_s1 | 7.473 |  |  | 12.721 | 7.469 | 0 | 9 | fell / landed during hold1 |
| lowlight_vio_s1 | 8.017 |  |  | 8.442 | 10.649 | 61 | 19 | flew away (8.0 m from start) in hold1 |
| lowlight_vio_s2 | 0.562 | 1.653 | 1.943 | 2.581 | 2.349 | 22 | 19 | ok |
| verydark_vio_s1 | 8.012 |  |  | 8.009 | 1.58 | 0 | 0 | flew away (8.0 m from start) in hold1 |
| worst_vio_s1 | 0.774 | 3.429 |  | 14.484 | 1.084 | 77 | 43 | fell / landed during wp1 |

**Floors and light, flow only** (metres; flow q 0-255)

| case | hold max | wp err | loop | EKF-truth max | VIO err max | VIO fused % | flow q | result |
|---|---|---|---|---|---|---|---|---|
| lowlight_flow_s1 | 1.087 | 3.692 |  | 4.3 |  |  | 16 | flew away (8.0 m from start) in wp1 |
| verydark_flow_s1 | 8.02 |  |  | 8.022 |  |  | 0 | flew away (8.0 m from start) in hold1 |
| lowtex_flow_s1 | 5.374 | 5.59 |  | 6.397 |  |  | 27 | flew away (8.0 m from start) in wp1 |
| epoxy_flow_s1 | 8.024 |  |  | 7.797 |  |  | 209 | flew away (8.0 m from start) in hold1 |
| worst_flow_s1 | 8.129 |  |  | 9.102 |  |  | 42 | flew away (8.1 m from start) in hold1 |

**IMU to VIO, OpenVINS config, heading source** (metres; flow q 0-255)

| case | hold max | wp err | loop | EKF-truth max | VIO err max | VIO fused % | flow q | result |
|---|---|---|---|---|---|---|---|---|
| nominal_imu100_s1 | 0.138 | 0.239 | 0.123 | 0.383 | 0.461 | 99 | 255 | ok |
| nominal_imuraw_s1 | 0.11 | 0.097 | 0.094 | 0.185 | 0.301 | 100 | 255 | ok |
| nominal_vib_s1 | 0.299 | 0.394 | 0.356 | 0.597 |  | 0 | 255 | ok |
| nominal_benchcfg_s1 | 0.338 | 0.209 | 0.19 | 0.389 | 0.354 | 99 | 255 | ok |
| lowlight_benchcfg_s1 | 0.455 | 0.394 | 0.518 | 0.652 | 0.715 | 99 | 18 | ok |
| nominal_extnav_s1 | 0.244 | 0.16 | 0.194 | 0.266 | 0.433 | 77 | 255 | ok |
| magaly_compass_s1 | 0.135 | 0.767 |  | 0.674 | 1.435 | 94 | 255 | fell / landed during wp2 |
| magaly_extnav_s1 | 0.191 | 0.353 | 0.254 | 0.426 | 0.762 | 57 | 255 | ok |
| nominal_gust15_s1 | 0.104 | 0.184 | 0.1 | 0.329 | 0.349 | 99 | 255 | ok |
| nominal_gust15_flow | 0.283 | 0.448 | 0.328 | 0.63 |  |  | 255 | ok |

**Failsafe and FLOW_QUAL_MIN (FS_EKF_ACTION 1 = Land)** (metres; flow q 0-255)

| case | hold max | wp err | loop | EKF-truth max | VIO err max | VIO fused % | flow q | result |
|---|---|---|---|---|---|---|---|---|
| lowtex_vio_fsland | 3.592 | 4.038 |  | 5.5 | 7.822 | 0 | 7 | flew away (8.1 m from start) in wp1 |
| lowlight_vio_fsland | 0.688 | 1.2 |  | 2.079 | 1.934 | 39 | 20 | fell / landed during wp2 |
| epoxy_flow_fsland | 8.004 |  |  | 7.645 |  |  | 210 | flew away (8.0 m from start) in hold1 |
| verydark_flow_fsland |  |  |  |  |  |  |  | flew away (8.0 m from start) in climb |
| nominal_vio_qmin | 0.391 | 0.303 | 0.415 | 0.563 | 0.438 | 99 | 255 | ok |
| nominal_flow_qmin | 0.489 | 0.479 | 0.545 | 0.803 |  |  | 255 | ok |
| lowlight_vio_qmin | 4.13 | 3.176 |  | 4.169 | 3.912 | 60 | 19 | fell / landed during wp3 |
| lowtex_flow_qmin |  |  |  |  |  |  |  | flew away (8.0 m from start) in climb |
| verydark_flow_qmin |  |  |  |  |  |  |  | flew away (8.0 m from start) in climb |

**WITH gusts 0.5 N (GustForce loaded) unless named gust15** (metres; flow q 0-255)

| case | hold max | wp err | loop | EKF-truth max | VIO err max | VIO fused % | flow q | result |
|---|---|---|---|---|---|---|---|---|
| gust05_vio_s1 | 0.348 | 0.216 | 0.099 | 0.216 | 0.326 | 99 | 255 | ok |
| gust05_flow_s1 | 0.538 | 0.534 | 0.703 | 0.775 |  |  | 255 | ok |
| gust15_vio_s1 | 0.851 | 0.42 | 0.568 | 0.167 | 0.329 | 99 | 255 | ok |
| gust15_flow_s1 | 0.868 | 0.499 | 1.014 | 0.931 |  |  | 255 | ok |
| painted_vio_s1 | 0.415 | 0.701 |  | 0.927 | 0.705 | 86 | 255 | fell / landed during wp2 |
| lowtex_vio_qmin |  |  |  |  |  |  |  | flew away (8.1 m from start) in climb |
| nominal_vio_nse05 | 0.281 | 0.236 | 0.13 | 0.305 | 0.301 | 99 | 255 | ok |
| shiny_vio_nse05 | 0.296 | 0.17 | 0.133 | 0.32 | 0.337 | 95 | 199 | ok |
| epoxy_vio_s2 | 3.987 | 6.665 |  | 8.55 | 1.447 | 27 | 177 | fell / landed during wp2 |
| epoxy_vio_nse05 | 0.312 | 2.163 |  | 12.315 | 2.887 | 59 | 167 | fell / landed during wp2 |
| epoxy_vio_gate2 | 0.968 | 8.012 |  | 14.212 | 0.865 | 34 | 175 | fell / landed during wp1 |
| lowtex_flow_armchk |  |  |  |  |  |  |  | could not arm |
| lowtex_flow_armchk_qmin |  |  |  |  |  |  |  | could not arm |
| nominal_flow_armchk_qmin |  |  |  |  |  |  |  | could not arm |

Readings (the plan is in ../autonomy-plan.md):

- Raw 100 Hz flow (EKF keeps 1 in 5) holds and closes the loop 2-3x worse than any averaged
  variant; the averaged ones (53 ms on the FC, 23 ms + EKF at 50 Hz, 20 Hz from the sensor) are
  within run-to-run spread of each other. The 50 Hz variant flew away on the shiny floor and its
  one VIO run closed the loop to 0.37 m vs 0.03-0.06 m: not adopted.
- VIO fixes the shiny floor (flow alone fell). Nothing fixes epoxy (flow reports 170-210 quality
  and is wrong; EK3_FLOW_M_NSE 0.5 or EK3_FLOW_I_GATE 200 did not help), the low-texture floor
  (in this room VIO's features are mostly on the floor: OpenVINS diverged on the ground) or
  < 10 % light. EKF failsafe Land did not stop the fly-aways: the EKF was confidently wrong.
- `nominal_vib_s1`: OpenVINS never initialised (the vibration is added on the ground too, unlike
  a real drone before arming); the run flew on flow. Not a VIO result.
- FLOW_QUAL_MIN 50 costs nothing on a good floor (quality 255 there). Over the blank floor the
  sim's take-off (arming checks off) still ended in a fly-away, now with no aiding at all. Its
  use is that the EKF stops calling junk flow healthy, which the arming checks and the EKF
  failsafe of the real drone can then act on.
- **Arming**: with `ARMING_SKIPCHK 0` all three runs, the good floor too, were refused with
  "Arm: VisOdom: not healthy". `VISO_TYPE 1` makes VIO a pre-arm requirement, and OpenVINS sent
  its first pose only at take-off in these runs. Check on the bench that `vio_mavlink.py` sends
  ODOMETRY while the drone sits still, or the real drone will not arm.
