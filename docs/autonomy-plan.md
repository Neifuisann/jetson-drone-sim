# Plan: stable hold, go-to, then an autonomous / DJI-like drone (ArduPilot drone)

For the MicoAir743v2 + MTF-01P + Jetson/D430 drone ([ardupilot-drone.md](ardupilot-drone.md),
[vio-flow-fusion.md](vio-flow-fusion.md)). Based on the closed-loop sim of
[sim-ap.md](sim-ap.md): real ArduCopter 4.8 EKF3, real OpenVINS on rendered IR images, flow measured
from rendered floor images, 3 m square at 1.5 m, 1 m/s. Every number below is from
`logs/ap_scen/<case>/summary.json` (2026-11-21, runs listed in
[journal/2026-11_ap-scenarios.md](journal/2026-11_ap-scenarios.md)). One or two runs per case;
run-to-run spread on the same case is up to 2-3x, so only differences larger than that count.

## Short answers

**Use all 100 Hz of the flow, or process it first?** Process it first, but on the FC, the way the
firmware on the drone does now (`FLOW_OPTIONS 2`). EKF3 takes at most one flow sample per 50 ms;
forwarding the raw 100 Hz stream throws 4 of 5 samples away, and the one it keeps carries the full
per-sample noise (0.17 rad/s measured on the real MTF-01P). Flow only, nominal floor:

| Flow handling | hold max | loop error | waypoint error |
|---|---|---|---|
| raw 100 Hz, EKF keeps 1 in 5 (`FLOW_OPTIONS 0`) | 0.57 / 0.71 m | 0.89 / 1.07 m | 0.72 / 0.93 m |
| averaged over 53 ms, ~18 Hz (`FLOW_OPTIONS 2`, flashed) | 0.24 / 0.30 m | 0.36 / 0.48 m | 0.21 / 0.38 m |
| averaged over 23 ms + EKF3 at 50 Hz (firmware change) | 0.21 / 0.34 m | 0.37 / 0.42 m | 0.20 / 0.42 m |
| sensor sends 20 Hz (5 frames summed) | 0.30 m | 0.28 m | 0.40 m |

Averaging is 2-3x better than raw; how and where it is averaged makes no measurable difference.
The 50 Hz EKF change gained nothing and its one shiny-floor run flew away, so it is **not**
recommended (kept as `sim/ap/ap_flow_fast_full.patch`). With VIO fused the flow handling matters
much less (raw vs averaged: loop 0.06 vs 0.03-0.06 m; the 50 Hz variant 0.37 m, one run).

**IMU for VIO:** keep the FC's filtered IMU at 200 Hz. 100 Hz cost a little (loop 0.12 m vs
0.03-0.06 m, one run); unfiltered samples flew as well in the sim (one run), but the real drone's
vibration (PX4 runs in [sim.md](sim.md)) says keep the filters.

**VIO + flow vs flow only (nominal floor):** hold max 0.09-0.14 m vs 0.24-0.30 m, waypoint error
0.15-0.19 m vs 0.21-0.38 m, loop 0.03-0.06 m vs 0.36-0.48 m. VIO is what makes go-to-a-coordinate
repeatable; flow alone drifts ~3-4 % of the distance flown (its uncalibrated scale is in the sim:
FLOW_FXSCALER).

## Floors, light, noise (VIO + flow unless marked)

| Scenario | VIO + flow | flow only | Why |
|---|---|---|---|
| nominal concrete | hold 0.09-0.14 m, loop 0.03-0.06 m | hold 0.24-0.30, loop 0.36-0.48 m | |
| shiny tiles + lamps | hold 0.05-0.06, loop 0.07-0.15 m | **fell** (stock: loop 0.75 m) | flow quality ~205/255 while highlights drag it; VIO looks forward |
| shiny, 15 % light | hold 0.13, loop 0.46 m | - | flow quality 34 |
| epoxy (shiny + featureless) | **fell** | **flew away** | flow reports quality 210 and is wrong; VIO cannot outvote it |
| low-texture floor | **flew away** (2 runs) | **flew away** | flow quality 6-27 but fused; VIO's features are mostly on the floor in this room |
| 8 % light | flew away / loop 1.9 m | flew away | flow quality 16-20; IR image noise |
| 3 % light | flew away | flew away | nothing works |
| worst (epoxy, painted walls, 15 %) | fell | flew away | |
| painted walls (+ 0.5 N gusts) | **fell** (VIO error 0.7 m, off course into the room's furniture) | - | VIO starved |
| gusts 0.5 N (~0.3 m/s2 on the 1.5 kg iris) | hold 0.35, loop 0.10 m | hold 0.54, loop 0.70 m | |
| gusts 1.5 N | hold 0.85, loop 0.57 m | hold 0.87, loop 1.01 m | the position loop, not the estimator |
| magnetic anomaly 120 mGauss at the floor, compass yaw | **fell** (VIO error 1.4 m) | | heading changes with height; VIO stays aligned to the ground heading |
| same anomaly, VIO yaw (`EK3_SRC1_YAW 6`) | hold 0.19, loop 0.25 m | | |
| nominal, VIO yaw | hold 0.24, loop 0.19 m (VIO fused 77 %) | | worse than compass yaw on a clean floor |
| the drone's OpenVINS tracking (half-res, 150 pts, CLAHE, FAST 10): nominal / 8 % light | hold 0.34 / 0.46, loop 0.19 / 0.52 m | | survives the dark where the sim config failed; worse on a good floor |

What this means:

1. **The drone needs light.** Below ~10 % of normal room light both the D430 IR images and the
   flow sensor give up. An 850 nm IR flood (no dot pattern) for the D430 and a white or IR LED
   ring next to the MTF-01P are the cheapest fix for both (the earlier PX4-sim result: VIO needs
   an IR image SNR of ~10).
2. **Shiny floors break flow, not VIO.** Flow's own quality does not drop on highlights, so the
   EKF has no way to tell. With VIO fused the drone held 5-6 cm there. A flow-only drone (no
   Jetson) should not fly over polished floors.
3. **A confidently wrong estimate is not caught by ArduPilot's EKF failsafe.** The fly-aways took
   seconds and the EKF variance never rose (failsafe Land on: same fly-aways): the EKF fused junk
   flow (quality 6-27) that said "not moving". A new firmware parameter, `FLOW_QUAL_MIN`, drops
   such samples (`real/firmware/ardupilot_micoair743v2/flow_mav_average_qualmin.patch`; no cost
   on a good floor). In the sim it did not save the flight: with arming checks off the drone
   still took off over the blank floor and, now with no aiding at all, flew away. What it buys is
   an EKF that knows it is blind, so the real arming checks and failsafe can act. Not proven in
   the sim; worth having.
4. **Heading indoors.** VIO is aligned to the EKF heading at take-off; a floor anomaly that
   fades with height then turns the frame under it, and with compass yaw that run fell. With VIO
   yaw (`EK3_SRC1_YAW 6`) it flew (loop 0.25 m), but on a clean floor VIO yaw was worse than the
   compass (loop 0.19 vs 0.03-0.06 m; one run each). Fly compass yaw first; measure the compass
   at 0 / 0.5 / 1.5 m over the real floor (`MAG` in the log), and switch to VIO yaw where it moves
   more than a few degrees.
5. **Gusts dominate hover accuracy once the estimate is good**: with 0.5 N of gusts VIO + flow
   held 0.35 m (0.09-0.14 m without), flow only 0.54 m. That is position-loop tuning on the real
   airframe (`PSC_NE_*`), after the estimator works.
6. **Flow vs VIO on lying floors**: raising the flow noise (`EK3_FLOW_M_NSE 0.5`) or tightening
   its gate (`EK3_FLOW_I_GATE 200`) did not save the epoxy floor (both fell; these runs had
   0.5 N gusts, as did a plain rerun that also fell). `EK3_FLOW_M_NSE 0.5` cost nothing on the
   nominal and shiny floors (hold 0.28-0.30, loop 0.13 m with gusts). When flow reports
   high quality and is wrong, the EKF cannot know; only a quality that sees highlights (or
   turning flow fusion off over such floors) would.
7. **The real drone may refuse to arm.** With arming checks on, every sim run (good floor too)
   was refused: "Arm: VisOdom: not healthy". `VISO_TYPE 1` makes VIO a pre-arm requirement, and
   OpenVINS sent no pose before take-off here. Check on the bench that `vio_mavlink.py` reports
   poses "sent" while the drone sits still.

## Changes already made (2026-11-21)

- `real/jetson/vio_mavlink.py`: quality now 100 at 15 SLAM features (was 35: the FC threw away
  ~half of a good VIO stream at `VISO_QUAL_MIN 50`); the VIO/flow cross-check compares net
  displacement over 2 s (> max(0.3 m, 30 %)), which catches VIO freezing in a hover.
- New firmware option `FLOW_QUAL_MIN` (patch above; built for SITL, not for the board yet).

## The plan

### 1. Before the next flight (bench, props off)

1. Rebuild and flash 4.8.0 + `flow_mav_average_qualmin.patch` + `no_baro.hwdef` (SWD, as in
   [../real/firmware/ardupilot_micoair743v2/README.md](../real/firmware/ardupilot_micoair743v2/README.md)),
   restore params from `real/params/fc_backup/`, reapply the param files.
2. Parameters (not set on the drone yet):
   - `FLOW_QUAL_MIN 50` (the sim's good floors gave 200-255, the bad ones 6-43);
   - `FLOW_FXSCALER/FYSCALER` from a measured walk, `FLOW_ORIENT_YAW` (roll/pitch test),
     `RNGFND1_GNDCLR` (sensor height on the ground; the old SITL landing failsafe came from it);
   - waypoint speeds by their 4.8 names: `WP_SPD 1.0`, `WP_ACC 1.0`, `WP_SPD_UP 0.5`,
     `WP_SPD_DN 0.5` (the `WPNAV_*` names are gone and silently ignored);
   - `FS_EKF_ACTION 2` (AltHold) with `FS_EKF_THRESH 0.8`, so a blind EKF hands the sticks back
     instead of landing somewhere random.
3. `real/jetson/sync.sh` (new `vio_mavlink.py`), Kalibr on the drone, time shift
   ([vio-flow-fusion.md](vio-flow-fusion.md) "Before the first flight").
4. Arming with VIO: Jetson running, drone still on the ground, `vio_mavlink:` lines must show
   poses sent and the GCS must not say "VisOdom: not healthy". If OpenVINS stays silent until it
   moves, make `vio_mavlink.py` repeat the last pose while OpenVINS is in its zero-velocity
   updates, or arm with VIO excluded from the checks and switch modes after take-off.

### 2. First flights: hold (tethered, lab floor)

AltHold, then Loiter on flow only, then Loiter with VIO. Pass mark from the sim: 0.1-0.15 m hold
with VIO, ~0.3 m flow only. Look at the `vio_fc` CSV: quality should sit at 100 in a hover; any
"VIO moved .. vs flow .." line means the two disagree.

### 3. DJI-like manual flying

- OpenVINS settings: the drone's (half-res, CLAHE, FAST 10) for dim rooms; full-res tracking
  was better on a well-lit floor (hold 0.09-0.14 vs 0.34 m). Re-check on the real camera.
- Loiter is the "P-mode": sticks centred = hold. Tune `LOIT_SPEED_MS` (start 2), `LOIT_ACC_MAX_M`,
  `LOIT_BRK_*` for a soft stop.
- Fall-back ladder, all automatic: VIO + flow -> flow only (VIO quality < 50) -> AltHold (EKF
  failsafe) -> pilot. Each step should be audible / visible on the GCS.
- Depth proximity and simple avoidance on (`ap_depth_avoid.param`): stop 1 m before walls.

### 4. Autonomous go-to

- A Jetson node that does what `sim/ap/run_test.py` does: set the EKF origin at boot
  (SET_GPS_GLOBAL_ORIGIN, needed for GUIDED and it applies the declination), GUIDED,
  SET_POSITION_TARGET_LOCAL_NED with a fixed yaw. The sim's 3 m square landed within 0.15-0.19 m
  of each corner.
- Fence on the EKF origin (`FENCE_TYPE` circle + altitude) and RTL to the origin.
- Waypoints in the VIO/EKF frame are repeatable only within a flight: OpenVINS has no loop
  closure. For repeated missions, add a fixed reference (AprilTags at known spots, or a VIO with
  loop closure such as VINS-Fusion, heavier on the Nano).

### 5. Robustness to bad floors and light

IR / LED illumination (point 1 above), then re-fly the sim's hard cases on the real floors you
have. If the flight area has a polished floor, keep VIO mandatory for position modes there.

## Not answered by the sim

- The sim airframe is the 1.5 kg iris, not the 2.8 kg drone; hold numbers are about the
  estimators, not the tune.
- Gusts were not applied in the main batches (a plugin name bug, found afterwards); only the
  `gust*` runs and the `painted_vio_s1` / `lowtex_vio_qmin` reruns have them.
- Rendered images: no rolling shutter, no auto-exposure, ideal lens. OpenVINS kept only ~20
  features per camera in this room and almost never ran its MSCKF update; on real images it
  tracks more.
