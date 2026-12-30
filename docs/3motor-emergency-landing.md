# 3-Motor Emergency Spinning Landing (PX4 v1.17.0, Kakute H7 + T810)

Low-altitude (`1.05–4.0 m` AGL) fault-tolerant relaxed-hover emergency landing for the `3.087 kg` Tarot T810 quadcopter on Holybro Kakute H7 v1.5 (`DSHOT_BIDIR_EN=0`, no ESC eRPM telemetry required).

## Status (2026-12-11): turned off, `FT_3MOT_EN 0`

`real/params/kakuteh7_px4_3motor_off.params`. In its 3 real activations (`log128`, `log131`, `log134`, all motor 2
at `1.1-1.5 m`, firmware of 2026-12-08) the detector was right every time (`60-90 ms`, `0` false detections) but
no landing was controlled: a `3.0 m/s` fall, a climb to `1.65 m` then a `4.5 m/s` fall after a pilot kill, and a
roll-over. SITL had predicted `0.7-0.95 m/s`. The firmware still contains the code; `FT_3MOT_EN 1` + save +
reboot turns it back on. The uncommitted allocator change in `~/src/px4_v118_test` (`mixThreeMotor()`) has never
flown. Evidence: journal `2026-12_kakute-h7-px4.md`, "2026-12-11". The rest of this page describes the
system as built on 2026-12-07.

## State as built (2026-12-07)

- **Firmware on FC**: `real/firmware/px4_kakuteh7/px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_3mot_20261207.px4` (`.bin` `1,623,256 B`, `88.46%` of `1,792 KB` flash, `80,680 B` under the `1,703,936 B` ArduPilot bootloader cap; SHA-256 `c6b326e034c94c9c24de8bc5967d93d22680aabedcb4530ef5eed225c18d8852`).
- **Patches**:
  - `real/firmware/px4_kakuteh7/3motor_ftc_v1.17.0_kakuteh7.patch`: 3-motor detection, reduced-attitude FTC, EKF2 spin hardening, and near-ground proactive cutoff (`src/` delta vs Kakute H7 tree).
  - `real/firmware/px4_kakuteh7/kakuteh7_v1.17.0_full_3motor_20261207.patch`: full unified diff against stock PX4 `v1.17.0` (`d6f12ad`), including Kakute H7 base, `range_max_invalid`, `usart3_tel3`, `pb04_bamu_driver` (with `Run()` fd fix), `usart1_dma`, `ekf2_of_terr`, `flow_fc_gyro_delay`, and 3-motor FTC.
- **Parameters applied on FC**:
  - `real/params/kakuteh7_px4_3motor_land.params`: `FT_3MOT_EN=1`, `EKF2_OF_TERR=0`, `CA_R0..3_SLEW=0.08` (pre-flash backup `real/params/fc_backup/kakuteh7_px4_1170_20261207_1743.params`).
  - `real/params/kakuteh7_px4_rng_hgt_ref.params`: `EKF2_HGT_REF=2` (Rangefinder primary height reference, keeping `EKF2_RNG_CTRL=2` and `EKF2_BARO_CTRL=1`).
- **Jetson side**: synced (`23/23` files in sync via `real/jetson/sync.sh`), `hall_flight_map_20261205_r11.npz` copied to `~/drone_ws/data/`, live TEL1 `921600` DMA uXRCE-DDS verified (`vehicle_angular_velocity 82.6 Hz`, `vehicle_acceleration 33.6 Hz`, `vehicle_local_position_v1 17.0 Hz`, `battery_status_v1 16.55 V / 0.52 A`, `vehicle_status_v1 fd=0`).

## Architecture & control loop

1. **Sensorless single-motor failure detector (`src/modules/commander/failure_detector/FailureDetector.cpp`)**:
   - Compares measured 3-axis roll/pitch angular acceleration and specific thrust against a rotor-lag model (`FT_3MOT_TAU_UP=0.065 s`, `FT_3MOT_TAU_DN=0.035 s`, `FT_3MOT_KR=45.0 rad/s^2`, `FT_3MOT_KT=5.45 m/s^2`) using dynamic `CA_ROTOR0..3_*` geometry and `dt`-normalized integration (`[2 ms, 50 ms]`).
   - Requires joint normalized deficit on roll, pitch, and thrust (`FT_3MOT_GATE=0.145`, `FT_3MOT_THR0=0.112`, command-rate margin `FT_3MOT_CTAU=0.015 s`) integrated via CUSUM (`FT_3MOT_CUSUM=0.00024 s`) when mean motor command `>= FT_3MOT_ACT_MIN (0.20)`. Also supports optional eRPM fast-path (`FD_ACT_MOT_RPM=1000 rpm`) if `DSHOT_BIDIR_EN=1` is ever enabled.
2. **Low-spin reduced-attitude 3-motor FTC (`mc_att_control`, `mc_rate_control`, `control_allocator`, `mc_pos_control`)**:
   - Immediately zeros the failed motor (`u_fail=0`), bypasses `CA_R0..3_SLEW` to `0 s` in emergency (`ControlAllocator.cpp`), drops yaw torque control (`yaw_weight=0`), and shifts the controlled primary axis toward the failed motor by `FT_3MOT_PTILT=14.0 deg` to maximize vertical braking while reducing steady yaw spin (`9.2–18.3 rad/s` across `1.05–4.0 m`, vs higher uncontrolled/high-altitude spin).
   - Compensates gyroscopic coupling $\omega \times (I\omega)$ (`FT_3MOT_IX/IY/IZ`, `FT_3MOT_TAU_SCL=9.48 Nm`) with zero rate integral windup (`FT_3MOT_RATE_I=0`), commands controlled descent (`FT_3MOT_DESC_VZ=0.80 m/s`, outer tilt cap `FT_3MOT_TILT_MX=10.0 deg`), and enforces non-deferrable `Action::Descend` in `commander/failsafe/failsafe.cpp`.
3. **EKF2 spin hardening (`src/modules/ekf2/EKF/`)**:
   - `isSpinHardened()` activates immediately on motor failure or $|\omega_z| > 6.0\text{ rad/s}$, halting external-vision (`ev_pos`/`ev_vel`/`ev_yaw`/`ev_hgt`), magnetometer, and IMU bias fusion while keeping PB04 rangefinder + barometer vertical height alive (`0` EKF2 resets across all `24/24` SITL fault runs).
4. **Proactive near-ground motor cutoff & instant disarm (`Commander.cpp`)**:
   - Runs at `250 Hz` (`4 ms`) when armed with `FT_3MOT_EN=1`. Uses tilt-compensated PB04 `dist_bottom` (lever arm `EKF2_RNG_POS_X/Y`) to cut all motors *before* ground contact once `h <= FT_3MOT_CUT_H (0.170 m)` and `vz <= FT_3MOT_CUT_VZ (1.00 m/s)` after `FT_3MOT_CUT_MS (150 ms)`, backed up by impact acceleration (`FT_3MOT_IMP_G=3.3 g0`) and contact-stall disarm (`< 30 ms` fallback). Props are stopped (`ground_active_cmd_max = 0.00`) before touchdown so the spinning frame cannot tip or strike blades on the floor.

## Key parameters (`FT_3MOT_*`)

| Parameter | Default | Applied | Unit | Purpose |
|---|---:|---:|---|---|
| `FT_3MOT_EN` | `0` | **`1`** | — | Master enable for 3-motor detection + FTC (`0` = stock PX4 behavior) |
| `FT_3MOT_FD_EN` | `1` | `1` | — | Sensorless single-motor failure detector enable |
| `FT_3MOT_KR` / `KT` | `45.0` / `5.45` | default | `rad/s^2` / `m/s^2` | Model roll/pitch angular accel & specific thrust gains (T810 sysid) |
| `FT_3MOT_IX/IY/IZ` | `0.0370 / 0.0328 / 0.0551` | default | `kg·m^2` | Body inertia tensor for gyroscopic feedforward |
| `FT_3MOT_TAU_UP/DN/Y` | `0.065 / 0.035 / 0.002` | default | `s` | Rotor spin-up/spin-down & measurement LPF time constants |
| `FT_3MOT_GATE / THR0 / CTAU / CUSUM` | `0.145 / 0.112 / 0.015 / 0.00024` | default | `— / — / s / s` | Per-axis deficit gate, base threshold, rate margin, CUSUM threshold |
| `FT_3MOT_ATT_P / RATE_P / RATE_D` | `2.8 / 0.22 / 0.0045` | default | `1/s / — / —` | Reduced-attitude & body-rate PD gains (`FT_3MOT_RATE_I=0`) |
| `FT_3MOT_PTILT / TAU_SCL` | `14.0` / `9.48` | default | `deg` / `Nm` | Primary-axis tilt toward failed motor & gyroscopic torque scale |
| `FT_3MOT_DESC_VZ / TILT_MX` | `0.80` / `10.0` | default | `m/s` / `deg` | Target near-ground descent speed & outer-loop tilt cap |
| `FT_3MOT_CUT_EN / H / VZ / MS` | `1 / 0.170 / 1.00 / 150` | default | `— / m / m/s / ms` | Proactive pre-touchdown motor cut gate |
| `FT_3MOT_IMP_G / ATT_LIM` | `3.3` / `85` | default | `g0` / `deg` | Fallback impact disarm threshold & 3-motor attitude failsafe limit |
| `CA_R0..3_SLEW` | `0.0` | **`0.08`** | `s` | Normal 4-motor slew-rate limit (auto-bypassed to `0` on motor fault) |

## Tools (in this repo since 2026-12-30)

- `scripts/test_3motor_land.sh` (`--list`, `--dry-run --tier tier4`, `--case <id>`): the SITL runs of the table below, one at a time. Cases and scoring in `scripts/e2e_3motor/`.
- `scripts/render_3motor_gazebo.py`, `scripts/plot_3motor_diag.py`: films and plots of a run. `scripts/sysid/`: motor and inertia numbers from flight logs, the detector replayed on them, flight log67 repeated in Gazebo
  (`SIM_GZ_FAIL_HOOK.patch` is what makes a motor fail in the simulator).
- They need PX4 v1.17 SITL built with `3motor_ftc_v1.17.0_kakuteh7.patch` and the hook patch, in a checkout of its own (it was `~/Desktop/jetson_wt_3motor`); the plain `PX4-Autopilot` here does not have them.
  Without that build 41 of the 43 tests in `test_e2e_3motor_unit.py` pass and 2 fail (2026-12-30, the same in both checkouts: they look for the patched simulator). `scripts/test.sh` leaves this file out.
  The SITL runs themselves were not repeated.

## Verification summary (frozen Cycle 5f, `m5_tier4_final`: `39/39 PASS`)

All offline ULog replays (`data_bench/fclog/log67, 79, 80, 82, 83, 85, 86`) and closed-loop Gazebo `t810_loaded_full` (`3.087 kg`, PB04 + baro + vibration) runs were executed inside worktree `/home/neifui/Desktop/jetson_wt_3motor` (`logs/3motor_land/m5_tier4_final/report.md`, `32/32` PX4 `ctest`, `43/43` harness unit tests, `0/3,312` FP sweep).

| Group | Runs | Detection (ms) | Cut vs TD (ms) | Cut Alt (m) | Final Tilt (deg) | Stab. Tilt (deg) | TD `Vz` (m/s) | XY Drift (m) | Steady `wz` (rad/s) | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpatched baseline (`1.05 m`, `M1..4`) | `4/4` | `392–412` (res only) | `+14288..+18240` | `0.00–0.31` | **`13.8–180.0`** (flips) | `75.4–81.8` | **`2.51–3.03`** | `1.54–3.11` | — | `0` |
| Hover `1.8 m` (`M1..4` × 2 seeds) | `8/8` | `88–108` | `-68..-36` | `0.06–0.09` | **`0.004–0.04`** | `14.4–22.0` | `0.61–0.87` | `0.16–1.10` | `12.2–13.8` | `0` |
| Hover `4.0 m` (`M1..4` × 2 seeds) | `8/8` | `88–108` | `-68..-48` | `0.06–0.08` | **`0.01–0.07`** | `14.3–22.1` | `0.43–0.91` | `0.12–1.12` | `16.9–18.3` | `0` |
| Low `1.05 m` `log67`-twin (`M1..4`) | `4/4` | `96–108` | `-68..-32` | `0.06–0.09` | **`0.01–0.05`** | `14.7–21.7` | `0.73–0.95` | `0.17–1.08` | `9.2–10.5` | `0` |
| Move `1.0 m/s` + `1.5 m/s^2` gust (`M1/M3`) | `2/2` | `88–100` | `-40..-20` | `0.04–0.06` | **`0.11–0.20`** | `23.9–24.0` | `0.56–0.62` | `1.82–1.86` | `12.6` | `0` |
| Partial `20%` thrust (`M1/M3`) | `2/2` | `124` (`92` phys) | `-56..-52` | `0.07–0.08` | **`0.02–0.03`** | `14.4–14.5` | `0.70–0.74` | `0.14–0.17` | `12.0–12.3` | `0` |
| Healthy 4-motor aggressive (`slew=0/0.08`) | `2/2` | — | — | — | — | — | — | — | — | **`0`** |
| Real ULogs offline (`log67,79,80,82,83,85,86`) | `9/9` | `61.2 / 85.4 / 108.5` | — | — | — | — | — | — | — | **`0`** |

- Every powered SITL fault run (`24/24`) had `ground_active_cmd_max = 0.00`, `ground_prop_strike_spin = False`, `ekf_resets_during_3mot = 0`, and `touchdown_impact_g = 7.9–12.8 g` (vs `109.9–135.6 g` unpatched).

## Rollback / disabling

- To disable 3-motor FTC without reflashing: set `FT_3MOT_EN = 0`, run `param save`, and reboot.
- To restore pre-flash firmware: flash `real/firmware/px4_kakuteh7/px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_20261202.px4` and re-apply `real/params/fc_backup/kakuteh7_px4_1170_20261207_1743.params`.

## Open issues & not verified yet

- **Do NOT fly before isolating Motor 1 hardware**: real Motor 1 cutouts happened across both BLHeli_S 16.7 (`log67`) and Bluejay 0.21 (`log82`, `log86`) on the lightest-loaded motor; 3-motor FTC is an emergency safety net, not a substitute for fixing the Motor 1 ESC/phase/winding fault.
- **Not verified yet on real hardware**:
  - Props-off `python3 real/laptop/preflight.py motortest` and props-on hover / real mid-air single-motor cut.
  - Full Jetson VIO + `pos_supervisor.py` + `obstacle_px4.py` flight run with the new firmware (only `MicroXRCEAgent` TEL1 DDS topics and `preflight.py` FC+Jetson bench checks were verified: `CPU 45%`, `16.52 V / 0.48 A`, PB04 `19 cm` / flow qual `144`, EKF2 att/vel/pos `OK`, SD `logger_topics.txt` updated with `failure_detector_status 0 0`, clean backup `kakuteh7_px4_1170_20261207_post3mot.params` `956/956`).
- **Known PX4 v1.17.0 `DynamicSparseLayer` race**: writing parameters at runtime can transiently corrupt a `runtime_defaults` slot (observed on both Dec 2 and Dec 7 firmware: `BAT1_I_CHANNEL=26`, `BAT1_I_OVERWRITE=27`, `BAT1_V_CHANNEL=49`, freezing `battery_status` until reboot). Always reboot after any parameter change and verify live `battery_status` voltage before arming.
