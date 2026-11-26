# ArduPilot sim: floors, light and noise with real OpenVINS in the loop

Closed-loop test bench for the ArduPilot drone's position hold and go-to on bad floors, low light
and noise. Unlike [sim.md](sim.md) (PX4 + Gazebo) and `real/laptop/sitl_vio_test.py` (fake VIO),
the code that will fly runs here unchanged: ArduCopter 4.8.0 SITL with the drone's param files,
EKF3, OpenVINS on rendered IR images, `real/jetson/vio_mavlink.py`'s Bridge. Results and the
resulting flight plan: [autonomy-plan.md](autonomy-plan.md); dated runs in
[journal/2026-11_ap-scenarios.md](journal/2026-11_ap-scenarios.md). The contest course (3 kg drone, outdoor
field, ArUco + lidar anchors) reuses this loop: [competition-p2p.md](competition-p2p.md).

```
Gazebo (sim/ap/scenarios.py world + sim/models/ap_quad) --JSON lock-step-- ArduCopter SITL (EKF3)
  IR pair 15 Hz, FC IMU 1 kHz, floor camera 100 Hz, ToF            ^ SERIAL1: OPTICAL_FLOW +
     |                                                             |   DISTANCE_SENSOR, 100 Hz
  sim/ap/sensor_noise.py: light, noise, blur; IMU 20/40 Hz LPF -> 200 Hz      (sim/ap/mtf01_sim.py:
     v                                                             |    flow from the images)
  OpenVINS (sim/openvins_fc) -> vio_mavlink.Bridge (80 ms lag) -> ODOMETRY on SERIAL0
  sim/ap/gust_plugin: random force on the airframe, 0.5 N 1-sigma, 1.5 s correlation
```

## Run it

```bash
source scripts/env.sh
```

```bash
python3 sim/ap/run_test.py --scenario shiny
```

One flight takes ~3 min (real time x ~0.9): boot, OpenVINS initialises on the ground, GUIDED
take-off to 1.5 m, hold 20 s, a 3 m square at 1 m/s (12 s per side), hold 20 s back at the
start, land. The last line is `RESULT <tag> {...}`; `logs/ap_scen/<tag>/` has `summary.json`,
`track.csv` (20 Hz: truth, EKF, VIO, flow, quality), every process's log and the SITL's
DataFlash log (`sitl/logs/*.BIN`).

Many at once (each case gets its own SITL ports, Gazebo partition and ROS domain; 3 in
parallel keep the laptop near real time):

```bash
python3 sim/ap/batch.py sim/ap/cases_sweep.txt --parallel 3
```

`python3 sim/ap/batch.py --table` re-prints `logs/ap_scen/results.md`.

Options of `run_test.py` (full list at the top of the file):

| Option | What |
|---|---|
| `--scenario` | floor / light, below |
| `--no-vio` | flow + rangefinder only (EK3_SRC1 VELXY 5, today's setup without the Jetson) |
| `--vio-shadow` | OpenVINS runs and is scored, the FC flies on flow only |
| `--flow stock\|avg\|fast` | FLOW_OPTIONS 0 / 2 / 6 (fast needs the patched SITL binary) |
| `--flow-div N` | the sensor sends every Nth frame's flow, summed (N=5: 20 Hz) |
| `--vib-acc --vib-gyr` | extra IMU vibration left after the FC's filters |
| `--imu-div 2`, `--imu-raw` | 100 Hz IMU to VIO; point-sampled IMU with no low-pass |
| `--gust N` | random force, N 1-sigma (default 0.5) |
| `--lag s` | VIO pose delay in sim time (default 0.08, the Nano) |
| `--ov-config dir` | OpenVINS config (`sim/openvins_fc_bench` = the drone's tracking settings) |
| `--param NAME=VALUE` | any FC parameter, e.g. `EK3_SRC1_YAW=6`, `SIM_MAG_ALY_Y=120` |

## Scenarios (`python3 sim/ap/scenarios.py --list`)

| Name | Floor | Light (IR / flow) | Stands for |
|---|---|---|---|
| nominal | textured concrete, 0.5 m tiles, ~150 DN contrast, matte | 1.0 | easy lab floor |
| lowlight / verydark | same | 0.08 / 0.03 | dim room, lights off with daylight left |
| lowtex | grey, 3 DN of texture | 1.0 | vinyl, sealed screed |
| shiny | stone tiles, 20 DN, roughness 0.08, 6 ceiling lamps | 1.0 | polished floor with moving highlights |
| epoxy | shiny and 4 DN | 1.0 | worst lab floor |
| shiny_dim / lowtex_dim | as above | 0.15 | |
| painted | concrete floor, featureless walls | 1.0 | VIO starved, flow fine |
| worst | epoxy + painted walls | 0.15 | |

All rooms are 20 x 14 x 3 m with a textured ceiling, 3 pillars and 3 boxes. Light is applied to
the images after rendering (shot + read + fixed-pattern noise, auto-gain capped at x16 for the
D430 and x24 for the flow sensor), because Gazebo images are noise-free.

## Sensor models and why

- **MTF-01P** (`mtf01_sim.py`): 48x48 px, 42 deg, 100 Hz camera looking down; global
  Lucas-Kanade shift between frames (`flow_lk.py`); + 0.12 rad/s white noise per sample (the
  real unit's at-rest std was 0.17 / 0.086 rad/s per 100 Hz sample); scale error 1.04 / 0.97
  (`FLOW_FXSCALER` not calibrated yet); SQUAL-like quality from the texture over the noise.
  On the 48 px frames phase correlation read +0.1 px at rest and 30-50 % high at 0.2-0.4 px per
  frame, so it was dropped.
- **FC IMU to VIO** (`sensor_noise.py`): Gazebo IMU at 1 kHz, 2nd-order low-pass 20 Hz (accel)
  / 40 Hz (gyro), every 5th sample = 200 Hz, like ArduPilot's INS filters before HIGHRES_IMU.
  The rotors shake the airframe at 200/400 Hz (0.49 m/s2 z), which point-sampling folds to
  ~0 Hz. One unfiltered run (`--imu-raw`) flew as well as the filtered ones, so the sim does
  not prove the filter matters; the real drone's case is in sim.md (PX4 vibration runs).
- **D430 IR pair**: 424x240, 91 deg, 50 mm baseline, 15 Hz, 8 ms fixed exposure with rotational
  blur from the gyro.
- **Airframe**: ardupilot_gazebo's iris (1.5 kg), not the 2.8 kg drone. Roll rate gains lowered
  (ATC_RAT_RLL_P/I 0.09, D 0.002) because copter defaults limit-cycle on it at 17 Hz.

## Things that bit (and will bite again)

- **ardupilot_gazebo's iris sets `no_time_sync 1`, and SITL's JSON backend then defaults
  `AHRS_EKF_TYPE` to 10 = the simulator's perfect state.** The drone flew on truth and every
  estimator looked perfect. `run_test.py` sets time sync on and `AHRS_EKF_TYPE 3`.
- ArduPilot 4.8 renamed `WPNAV_SPEED` (cm/s) to `WP_SPD` (m/s), `WPNAV_ACCEL` to `WP_ACC`, etc.
  Old names in a param file are silently ignored (the sim flew its square at 2.7 m/s).
- With no GPS the EKF has no location until the origin is set; setting it applies the magnetic
  declination and the heading jumps (13 deg at SITL's site). Set the origin before arming.
- OpenVINS publishes no pose while it does zero-velocity updates on the ground: VIO starts at
  take-off. Arming must not wait for VIO.
- OpenVINS's `points_msckf` holds only the last MSCKF update's features (~0-2); the feature
  count `vio_mavlink.py` rates is effectively the SLAM features (max_slam 25).
- Gazebo registers systems under an inline namespace (`gz::sim::v8::systems::...`): a plugin
  without `GZ_ADD_PLUGIN_ALIAS` for the plain name fails to load with only an `[Err]` line in
  `gz.log`. The gust plugin did, for most of the 2026-11-21 batches.
- `run_test.py` skips arming checks (`ARMING_SKIPCHK -1`). With them on, every run was refused
  "Arm: VisOdom: not healthy": no VIO pose before take-off (see autonomy-plan.md).
- Running 4+ sims at once, about 1 in 40 hung at start (Gazebo never sent the first JSON frame);
  rerun the case.

## Setup (once)

- ArduPilot Gazebo plugin: `git clone https://github.com/ArduPilot/ardupilot_gazebo ~/src/ardupilot_gazebo`
  (built at `f116b03`), then `cmake -S ~/src/ardupilot_gazebo -B ~/src/ardupilot_gazebo/build -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build ~/src/ardupilot_gazebo/build -j8` (GZ_VERSION=harmonic).
- Gust plugin: `cmake -S sim/ap/gust_plugin -B ~/src/gust_build -DCMAKE_BUILD_TYPE=Release && cmake --build ~/src/gust_build`.
- SITL binaries in `~/src/ap_bins/`: `arducopter_sitl_avg` = 4.8.0 at `2959cdfa` +
  `real/firmware/ardupilot_micoair743v2/flow_mav_average.patch`; `arducopter_sitl_fast` = the same +
  the EKF3 flow-interval change, all of it in `sim/ap/ap_flow_fast_full.patch`. Build in
  `~/src/ardupilot`: `./waf configure --board sitl && ./waf copter`, copy `build/sitl/bin/arducopter`.
  Reconfigure for the drone afterwards (real/firmware/ardupilot_micoair743v2/README.md).
