# Sensorless Single-Motor Failure Detector — C++ Specification for M3 (`ctrl-firmware`)

## 1. Summary & Verified Performance

A 100 Hz 3-axis normalized model-residual motor-failure detector inside `FailureDetector` (`Commander::run()`) achieves:
- **0 false positives** across all 7 real Kakute H7 ULogs (`log67` `[0, 1435.60 s]`, `log79` `17.6 s` with `±120 °/s` doublets & `vxy` reset, `log80`, `log82` `[0, 306.40 s]`, `log83` bench, `log85` `428.6 s` with `-0.0558` yaw trim, `log86` `[0, 351.55 s]`) and the Gazebo `gz_log67_baseline` pre-fault segment (`2.6x` margin on `log79`: `max_S = 0.00057` vs `0.00150` threshold).
- **<= 120 ms detection latency** and exact **Motor 1 (`0x01`)** isolation on all four real/simulated thrust-loss events:

| Log | Healthy Max $S_k$ | Healthy FP | Fault Onset (`s`) | Detection (`s`) | Latency (`ms`) | Isolated Motor |
|---|---:|---:|---:|---:|---:|---|
| `log67_flight.ulg` | `0.00000` | `0` | `1435.665` | `1435.7506` | **`85.6`** | `M1 (0x01)` |
| `log79_20000101_000158.ulg` | `0.00057` | `0` | — | `None` | — | — |
| `log80_20000101_000226.ulg` | `0.00000` | `0` | — | `None` | — | — |
| `log82_20000101_070514.ulg` | `0.00000` | `0` | `306.469` | `306.5604` | **`91.4`** | `M1 (0x01)` |
| `log83_20000101_070650.ulg` | `0.00000` | `0` | — | `None` | — | — |
| `log85_20000101_070920.ulg` | `0.00000` | `0` | — | `None` | — | — |
| `log86_20000101_070604.ulg` | `0.00000` | `0` | `351.665` | `351.7808` | **`115.8`** | `M1 (0x01)` |
| `gz_log67_baseline.ulg` | `0.00000` | `0` | `27.040` | `27.1360` | **`96.0`** | `M1 (0x01)` |

---

## 2. Motor Index & `PWM_MAIN_FUNC1..4` vs `actuator_motors.control[0..3]` Contract

Both `failure_detector_status.motor_failure_mask` and `ControlAllocator::_handled_motor_failure_bitmask` (`ControlAllocator.cpp:540-558`) index **exclusively** by logical rotor `k in {0, 1, 2, 3}` (`actuator_motors.control[k]`, `CA_ROTOR{k}`), **never** by physical `PWM_MAIN` pin:

| Logical Index `k` | Mask Bit | `actuator_motors` | Frame Pos | Spin | `CA_ROTOR{k}` `(PX, PY, KM)` | Kakute H7 `PWM_MAIN_FUNC` | Gazebo `4052` `SIM_GZ_EC_FUNC` |
|---|---|---|---|---|---|---|---|
| `0` (`M1`) | `0x01` | `control[0]` | FR | CCW | `(+1, +1, +0.05)` | `PWM_MAIN4 = 101` | `FUNC1 = 101` |
| `1` (`M2`) | `0x02` | `control[1]` | BL | CCW | `(-1, -1, +0.05)` | `PWM_MAIN2 = 102` | `FUNC2 = 102` |
| `2` (`M3`) | `0x04` | `control[2]` | FL | CW | `(+1, -1, -0.05)` | `PWM_MAIN3 = 103` | `FUNC3 = 103` |
| `3` (`M4`) | `0x08` | `control[3]` | BR | CW | `(-1, +1, -0.05)` | `PWM_MAIN1 = 104` | `FUNC4 = 104` |

`FunctionMotors::value(OutputFunction::Motor1 + k)` (`FunctionMotors.hpp:69`) resolves `101 + k -> control[k]` identically on hardware (`DShot`) and SITL (`GZMixingInterfaceESC`).

---

## 3. Tuned `FT_3MOT_*` Parameters (for `failure_detector_params.c`)

| Parameter | Type | Default | Range | Unit | Purpose |
|---|---|---:|---|---|---|
| `FT_3MOT_EN` | `INT32` | `0` | `0..1` | bool | Master enable for 3-motor detection + FTC (`0`=stock PX4, `1`=enabled) |
| `FT_3MOT_FD_EN` | `INT32` | `1` | `0..1` | bool | Enable sensorless IMU/model-residual motor-failure detector |
| `FT_3MOT_KR` | `FLOAT` | `45.0` | `5..200` | `rad/s^2` | Roll/pitch angular accel per unit normalized mixer diff (`s_r^T f`) |
| `FT_3MOT_KT` | `FLOAT` | `5.45` | `1..25` | `m/s^2` | Upward specific force per unit motor command (`g / (4 * thr_hover)`) |
| `FT_3MOT_TAU_UP` | `FLOAT` | `0.050` | `0.01..0.25` | `s` | Rotor spin-up + phase-alignment LPF time constant |
| `FT_3MOT_TAU_DN` | `FLOAT` | `0.040` | `0.01..0.25` | `s` | Rotor spin-down + phase-alignment LPF time constant |
| `FT_3MOT_TAU_Y` | `FLOAT` | `0.008` | `0.0..0.10` | `s` | Light smoothing on measured `xyz_derivative` and `-a_z` |
| `FT_3MOT_IX` | `FLOAT` | `0.0370` | `0.001..1.0` | `kg*m^2` | Body roll inertia $I_x$ (`t810_loaded_frame`) |
| `FT_3MOT_IY` | `FLOAT` | `0.0328` | `0.001..1.0` | `kg*m^2` | Body pitch inertia $I_y$ (`t810_loaded_frame`) |
| `FT_3MOT_IZ` | `FLOAT` | `0.0551` | `0.001..1.0` | `kg*m^2` | Body yaw inertia $I_z$ (`t810_loaded_frame`) |
| `FT_3MOT_GATE` | `FLOAT` | `0.130` | `0.05..0.50` | `norm` | Min per-axis normalized deficit $\min(r_k, p_k, z_k)$ |
| `FT_3MOT_THR0` | `FLOAT` | `0.120` | `0.05..0.50` | `norm` | Base normalized weighted-residual threshold |
| `FT_3MOT_CTAU` | `FLOAT` | `0.050` | `0.0..0.20` | `s` | Dynamic command-rate uncertainty coefficient |
| `FT_3MOT_CUSUM` | `FLOAT` | `0.0015` | `0.0005..0.05` | `s` | CUSUM integration threshold to latch fault |
| `FT_3MOT_ACT_MIN` | `FLOAT` | `0.20` | `0.05..0.50` | `norm` | Min mean motor command for airborne sensorless check |
| `FD_ACT_MOT_RPM` | `FLOAT` | `1000.0` | `0..10000` | `RPM` | Optional `esc_status` fast-path minimum RPM when `esc_rpm > 0` observed |

---

## 4. Exact Equations (100 Hz Loop inside `FailureDetector`)

1. **Geometry weights** from `CA_ROTOR{0..3}_{PX,PY,PZ,AX,AY,AZ,CT}` (fallback if `CA_ROTOR_COUNT != 4`):
   $$\mathbf{m}_i = c_{T,i}(\mathbf{p}_i \times \hat{\mathbf{a}}_i), \quad s_{r,i} = \frac{m_{x,i}}{\max_j |m_{x,j}|}, \quad s_{p,i} = \frac{m_{y,i}}{\max_j |m_{y,j}|}, \quad s_{z,i} = \frac{-c_{T,i}\hat{a}_{z,i}}{\max_j (c_{T,j}|\hat{a}_{z,j}|)}$$
   Notice $\mathbf{s}_\psi = [+1, +1, -1, -1]^T$ is strictly orthogonal to $\mathbf{s}_r, \mathbf{s}_p, \mathbf{s}_z$, giving exact immunity to steady yaw-torque trims (`log85` `-0.0558`, `log86` `-0.0446`, `log82` `+0.0730`).

2. **Rotor thrust state & sensor smoothing** (updated on every armed tick including pre-liftoff):
   $$u_i = \text{constrain}(\text{control}[i], 0, 1)\;(0\text{ if non-finite})$$
   $$f_i \leftarrow f_i + \frac{\Delta t}{\tau_i + \Delta t}(u_i - f_i), \quad \tau_i = \begin{cases} \text{FT\_3MOT\_TAU\_UP} & u_i \ge f_i \\ \text{FT\_3MOT\_TAU\_DN} & u_i < f_i \end{cases}$$
   $$\dot{f}_r = \left|\frac{\mathbf{s}_r^T(\mathbf{f}_k - \mathbf{f}_{k-1})}{\Delta t}\right|, \quad \dot{f}_p = \left|\frac{\mathbf{s}_p^T(\mathbf{f}_k - \mathbf{f}_{k-1})}{\Delta t}\right|, \quad \dot{f}_z = \left|\frac{\mathbf{s}_z^T(\mathbf{f}_k - \mathbf{f}_{k-1})}{\Delta t}\right|$$
   $$\alpha_{x,f}, \alpha_{y,f}, a_{\text{up},f} \leftarrow \text{LPF}(\alpha_{x,\text{meas}}, \alpha_{y,\text{meas}}, -a_{z,\text{meas}}; \tau_y)$$

3. **Airborne & safety gate (`ok`):**
   Reset `cusum[0..3] = 0` and return unless:
   `armed && !kill && !lockdown && !termination && !landed && mean(u) > FT_3MOT_ACT_MIN && sc.accelerometer_clipping == 0 && sc.gyro_clipping == 0`.
   (Clear `_sensorless_motor_failure_mask = 0` only when disarmed!)

4. **3-Axis prediction, gyroscopic feedforward & per-motor CUSUM:**
   $$\hat{\alpha}_x = k_r(\mathbf{s}_r^T\mathbf{f}) - \frac{I_z - I_y}{I_x}\omega_y\omega_z, \quad \hat{\alpha}_y = k_r(\mathbf{s}_p^T\mathbf{f}) - \frac{I_x - I_z}{I_y}\omega_x\omega_z, \quad \hat{a}_{\text{up}} = k_T(\mathbf{s}_z^T\mathbf{f})$$
   $$e_x = \frac{\hat{\alpha}_x - \alpha_{x,f}}{k_r}, \quad e_y = \frac{\hat{\alpha}_y - \alpha_{y,f}}{k_r}, \quad e_z = \frac{\hat{a}_{\text{up}} - a_{\text{up},f}}{k_T}$$
   $$\text{thr}_{\text{dyn}} = \text{FT\_3MOT\_THR0} + \text{FT\_3MOT\_CTAU}(0.5\,\dot{f}_r + 0.5\,\dot{f}_p + 0.25\,\dot{f}_z)$$
   For each $k \in \{0..3\}$: $r_k = s_{r,k} e_x$, $p_k = s_{p,k} e_y$, $z_k = e_z$, $\text{proj}_k = 0.35 r_k + 0.35 p_k + 0.30 z_k$.
   If $\min(r_k, p_k, z_k) > \text{FT\_3MOT\_GATE}$ and $f_k > 0.30$ and $u_k \ge f_k - 0.05$ and $\text{proj}_k > \text{thr}_{\text{dyn}}$:
   $$S_k \leftarrow S_k + (\text{proj}_k - \text{thr}_{\text{dyn}})\Delta t$$
   else $S_k \leftarrow \max(0, S_k - 3.0\,\Delta t)$.
   When $\max_k S_k \ge \text{FT\_3MOT\_CUSUM}$, set `_sensorless_motor_failure_mask = (1u << argmax_k S_k)` and `_status.flags.motor = true`.

---

## 5. Critical C++ Integration Guards in `FailureDetector.{hpp,cpp}` & `Commander.cpp`

1. **Prevent `updateMotorStatus()` from clearing sensorless latch (`FailureDetector.cpp:334-343`)!**
   Currently `FailureDetector.cpp:334-343` computes:
   ```cpp
   bool critical_esc_failure = (_motor_failure_esc_timed_out_mask != 0 || _motor_failure_esc_under_current_mask != 0);
   ...
   } else if (!critical_esc_failure && _status.flags.motor) {
       _status.flags.motor = false;
   }
   ```
   When `esc_status` updates in SITL (`GZMixingInterfaceESC`) or hardware, `updateMotorStatus()` runs and would reset `_status.flags.motor = false` if `critical_esc_failure` omits `_motor_failure_esc_under_rpm_mask` and `_sensorless_motor_failure_mask`!
   **Fix:**
   ```cpp
   const bool critical_esc_failure = (getMotorFailures() != 0);
   ```
   where `getMotorFailures()` returns `_motor_failure_esc_timed_out_mask | _motor_failure_esc_under_current_mask | _motor_failure_esc_under_rpm_mask | _sensorless_motor_failure_mask`.

2. **Optional `esc_status` eRPM fast-path + `actuator_function` guard (`FailureDetector.cpp:272-276`):**
   - Keep `const unsigned i_esc = cur_esc_report.actuator_function - actuator_motors_s::ACTUATOR_FUNCTION_MOTOR1; if (i_esc >= actuator_motors_s::NUM_CONTROLS) { continue; }`.
   - Because `GZMixingInterfaceESC.cpp:114-126` leaves `actuator_function == 0`, Gazebo SITL safely skips `updateMotorStatus()` (`0 - 101` unsigned >= 12) and tests sensorless detection genuinely without false `esc_status` shortcuts.
   - On hardware with `DSHOT_BIDIR_EN=1` (where DShot populates `actuator_function = 101 + k` and `esc_rpm > 0`): if `esc_rpm > 500` was previously observed while armed and `esc_throttle > _param_fd_motor_throttle_thres.get()` (`0.20`) with `esc_rpm < _param_fd_mot_rpm.get()` (`1000 RPM`) for `>= 40 ms`, latch `_motor_failure_esc_under_rpm_mask |= (1 << i_esc)`.

3. **`Commander.cpp:1857-1961` publication & failsafe trigger:**
   - `Commander::run()` already sets `_status_changed = true` whenever `_failure_detector.update(...)` returns `true` (`_status.value != status_prev.value`).
   - Also check `getMotorFailures()` / `getMotorStopMask()` changes if needed, and ensure `Failsafe` / `Commander` enters 3-motor emergency descent when `FT_3MOT_EN > 0 && _status_flags.fd_motor` even if `COM_ACT_FAIL_ACT == 0` (`Warn`).
