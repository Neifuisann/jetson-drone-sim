# AM32 v2.22 ESC Telemetry Drift on MicoAir 70A 4-in-1 (`F4A_4IN1_F421`)

**Date:** 2026-12-16
**Status:** Root cause proven from `fc_20261215/log13_20000101_070700.ulg` + AM32/PX4 source audit; patch built and compile-verified (`22,796 B / 27 KB` flash, `0` warnings). **Flashed on all 4 ESCs on 2026-12-16 (`fbc961d`) and flown since log17: [kakute-h7.md](kakute-h7.md) "ESCs".**
**Recommendation:** Flash the patched `AM32_F4A_4IN1_F421_2.22.hex` built by [real/firmware/am32_micoair_f421/build.sh](../real/firmware/am32_micoair_f421/build.sh) (props OFF bench check first), and always use the FC analog battery monitor (`battery_status.voltage_v`), never ESC EDT voltage/current, on this 4-in-1 board.

## 1. Observed symptom (`fc_20261215/log13_20000101_070700.ulg`)

During the `324.5 s` hover flight on 2026-12-15 (Kakute H7 PX4 v1.18, BDShot300 + EDT `DSHOT_BIDIR_EDT = 1`, `DSHOT_TEL_CFG = 0`, 4S 3300 mAh pack, ~21 A hover = ~5-7.5 A/ESC on a 70 A-rated MicoAir 4-in-1 running stock AM32 `v2.22` `F4A_4IN1_F421`), all four ESCs reported impossible voltage, impossible standstill current, and violently jittering temperature:

| Metric (`esc_status` vs `battery_status`) | Pre-arm (`15-85 s`, `0 RPM`) | Late hover (`360-415 s`, `~6200 RPM`) | Post-disarm (`419.4-420.1 s`, `0 RPM`) |
|---|---|---|---|
| Real FC `battery_status.voltage_v` | `16.67 V` | `14.64 V` (`-2.03 V`) | `15.08 V` |
| `ESC[0..3]` `esc_voltage` (median) | `17.00 / 16.50 / 16.00 / 16.75 V` | `21.00 / 20.25 / 19.75 / 20.25 V` (`+3.75..+4.00 V`) | `21.00 / 20.25 / 19.75 / 20.50 V` (stuck high) |
| `ESC[0..3]` `esc_current` (median) | `84 / 81 / 78 / 82 A` (**motors OFF!**) | `102 / 98 / 95 / 98 A` | `102 / 99 / 95 / 98 A` (**motors OFF!**) |
| `ESC[0..3]` `esc_temperature` (med [min..max]) | `45 [36..61] / 39 [28..52] / 33 [23..45] / 41 [31..56] C` | `88 [78..111] / 82 [71..103] / 78 [64..97] / 88 [73..106] C` | `79-103 C` (`+-20 C` jumps in `0.5 s`) |
| `ESC[0..3]` `esc_temperature` std | `8.31 / 8.02 / 7.47 / 8.09 C` | `10.61 / 10.38 / 10.51 / 11.13 C` | bimodal `22-33 C` peak-to-peak |

- `M1` crossed PX4's `ESC_TEMP_WARN_TH = 90 C` just `40 s` after takeoff, firing `38` `High ESC temperature. Reduce throttle!` warnings in flight.
- `corr(esc_voltage, esc_current) = 0.979..0.982` across all 4 ESCs (`I / V` median `4.86..4.89 A/V` from boot to disarm).
- BDShot link health was clean: only `0-25` total CRC errors (`esc_errorcount`) per ESC over `420 s`.

## 2. PX4 v1.18 EDT decoder check (ruled out as root cause)

Audited `/home/neifui/src/px4_v118_test/`:
- `platforms/nuttx/src/px4/stm/stm32_common/dshot/dshot.c:671-764, 886-913`: GCR decode + 4-bit inverted XOR CRC check, EDT detection `!(mantissa & 0x0100)`, 4-bit type (`0x02` temp, `0x04` volt, `0x06` curr, `0x0E` state/event) and 8-bit payload. Matches the Extended DShot Telemetry spec.
- `src/drivers/dshot/DShot.cpp:708-730`: scales temp `1 C/LSB`, voltage `0.25 V/LSB`, current `1 A/LSB` (matching AM32 `Src/dshot.c:256-266`). Note: `dshot.c:1135` prints `curr * 0.5` in the CLI `dshot status` debug text only (cosmetic); uORB `esc_status` uses `1 A/LSB`.
- **Important PX4 side effect found (`src/modules/commander/HealthAndArmingChecks/checks/escCheck.cpp:264-272, 294-301`)**:
  1. `checkEscTemperature()` re-arms the warning flag whenever `max_temperature < warn_temp - 5 C` (`85 C`). Because unfiltered AM32 temperature bounced `78 <-> 106 C` every `0.52 s`, PX4 re-triggered the alarm `38` times.
  2. `checkMotorStatus()` enables current-based motor-failure checks as soon as `esc_current > FLT_EPSILON`. AM32's false `84-102 A` standstill current arms `_esc_has_reported_current[i] = true` on all 4 ESCs even though the board has no per-ESC current sensors. Setting `esc_current = 0 A` keeps that false-positive path cleanly disabled.

## 3. Proven root causes in AM32 v2.22 (`3863f9dfd9`)

### 3.1 Fake voltage (`16 -> 21 V`) and fake current (`84 -> 102 A`): upstream regression `1922093`

1. **No per-ESC voltage divider on `PA3` (`ADC_CHANNEL_3`) — proven two independent ways:**
   - **Takeoff step test (`log13`, `t = 91-98 s`)**: real `FC_V` sagged `-0.75 V` (`16.66 -> 15.91 V`), yet all four `ESC_V` showed **zero drop** (`M0: 17.12 -> 17.25 V`, `M1: 16.52 -> 17.06 V`, `M2: 16.12 -> 16.41 V`, `M3: 16.75 -> 17.11 V`).
   - **High-pass correlation (`100-415 s`, `10 s` moving average subtracted, `std(FC_V_hp) = 0.154 V`)**: `corr(FC_V_hp, ESC_V_hp)` is `+0.017` (M1), `-0.007` (M2), `+0.0004` (M3), `+0.023` (M4) — **statistically zero**.
   - Matches upstream AM32 Issue `#465` (`XROTOR65_F421` with floating `PA3`/`PA6` reported `15.5-16.75 V` and `75-83 A` identically on both `17.1 V` and `25.2 V` bench supplies).
2. **No per-ESC current sensor on `PA6` (`ADC_CHANNEL_6`) — upstream regression `1922093` (Issue `#479`):**
   - MicoAir 70A 4-in-1 has one shared pack-level analog current sensor (`10.2 mV/A`) wired directly to the FC `CURR` pin, not to the four `AT32F421` MCUs.
   - In AM32 `v2.19` and `v2.20`, `F4A_4IN1_F421` defined `#define PA6_NTC_ONLY` (`Inc/targets.h:653` in `v2.20`), and `HARDWARE_GROUP_AT_E` still carries `#define USE_PA6_TEMP` (`Inc/targets.h:5419`).
   - On 2025-12-29, commit `1922093` (`"remove incomplete ntc code for pa6"`, shipped in `v2.21` and `v2.22`) deleted `PA6_NTC_ONLY` from `F4A_4IN1_F421` (`Inc/targets.h:886-894`) **without adding `NO_VOLTAGE_SENSE` or `NO_CURRENT_SENSE`**.
   - As a result, `MCU_AT421` defaults (`Inc/targets.h:6122-6133, 3708-3722`) took over: `VOLTAGE_ADC_CHANNEL = ADC_CHANNEL_3` (`PA3`, `TARGET_VOLTAGE_DIVIDER = 110`) and `CURRENT_ADC_CHANNEL = ADC_CHANNEL_6` (`PA6`, `MILLIVOLT_PER_AMP = 20`, `CURRENT_OFFSET = 0`).
3. **Why both `ESC_V` and `ESC_I` drifted up together (`+4 V` and `+18 A`) as the PCB warmed:**
   - Reconstructing raw 12-bit ADC counts from `Src/main.c:2341, 2343`:
     - `M0`: `ADC_v: 1932 -> 2383` (`Δ = +451`), `ADC_i: 2100 -> 2547` (`Δ = +447`)
     - `M1`: `ADC_v: 1875 -> 2299` (`Δ = +424`), `ADC_i: 2025 -> 2448` (`Δ = +423`)
     - `M2`: `ADC_v: 1819 -> 2242` (`Δ = +423`), `ADC_i: 1951 -> 2373` (`Δ = +422`)
     - `M3`: `ADC_v: 1904 -> 2299` (`Δ = +395`), `ADC_i: 2050 -> 2448` (`Δ = +398`)
   - On all 4 independent MCUs, `PA6` rises `~1.57-1.69 V -> ~1.91-2.05 V` as the board warms (consistent with a high-side NTC divider on `PA6`, matching Issue `#479`'s `~1.7 V -> ~2100 raw -> ~84-85 A` at standstill on MicoAir 55A `F4A_4IN1_F421`), and unconnected floating `PA3` (Rank 1, immediately before `PA6` Rank 2) couples 1:1 to `PA6` within `1-4` counts (`-131..-168` count constant offset).
   - Pure coincidence on a 4S pack: `~1.52 V * 11.0 = 16.7 V` looked right at pre-arm, then rose to `~21.0 V` as `PA6` warmed up.

### 3.2 `22-33 C` peak-to-peak temperature jitter, `VDDA` sensitivity, and ADC hygiene (`Mcu/f421/Src/ADC.c`, `Src/main.c`)

1. **Zero filtering on `degrees_celsius` (`Src/main.c:2320, 2333`)**: `battery_voltage` uses an 8-sample IIR (`>> 3`) and `actual_current` uses a 50-sample moving average, but `degrees_celsius` takes a single raw conversion from `ADCDataDMA[3]`. In `log13`, all 4 ESCs showed an arcsine-like bimodal oscillation of `+-11..16 C` (`22-25 C` p2p even disarmed at `0 RPM`, `32-33 C` p2p in flight) with zero cross-correlation between MCUs (`-0.05..+0.15`), matching asynchronous beat ripple between each MCU's `1 kHz` ADC trigger and switching/supply ripple.
2. **AT32F421 ADC initialization & sampling bugs (`Mcu/f421/Src/ADC.c`)**:
   - `ADCDataDMA[]` (`ADC.c:11,13`) was not `volatile` (unsafe under `-O3`).
   - `ADC_CHANNEL_17` (`VINTRV = 1.20 V` typ) was sampled at `ADC_SAMPLETIME_28_5` = `3.80 us` at `7.5 MHz` (`120 MHz / 16`), violating the AT32F421 datasheet minimum `T_S_VINTRV >= 5.1 us` (`>= 38.25` cycles), and its DMA slot `ADCDataDMA[2]` was never read.
   - `adc_dma_mode_enable(ADC1, TRUE)` (`ADC.c:108`) ran before `adc_enable` + `adc_calibration_init` + `adc_calibration_start` (`ADC.c:110-116`), and calibration ran immediately after `adc_enable` with zero stabilization delay (`t_STAB` / internal sensor `t_START <= 100 us`). Also `UTILITY_TIMER` (`TMR17`, `peripherals.c:188-196, 309`) had no `TMR_OVERFLOW_SWTRIG` to load its `div = 119` shadow prescaler before first overflow (`546 us`).
   - `ADC_DMA_Callback()` did not verify `DMA1_FDT1_FLAG` after commit `5a60e53` turned off `repeat_mode`.
   - `getConvertedDegrees()` (`ADC.c:130`) assumed fixed `3300 mV` `VDDA` and divided by `-42` instead of the AT32F421 datasheet typical `Avg_Slope = -4.30 mV/C` (`-43`, Table 44).
3. **In-flight cutoff hazards (`Src/main.c:2348-2374, 2412-2415`, `Src/dshot.c:265`, Issue `#376`)**:
   - In `Src/main.c:2412-2415`, crossing `eepromBuffer.limits.temperature` by `1 C` immediately chops `duty_cycle_maximum` from `2000` (100%) to `500` (25%) because `map()` uses `[limit - 10, limit + 10]` -> `[1000, 1]`, and `+10 C` cuts throttle to `1` (0.05% = motor stop). Because AT32F421 has no factory calibration for `V25` (datasheet: up to `+-50 C` chip-to-chip variation), a spurious die-temp reading can cause a sudden mid-air cutoff.
   - Without guarding `low_voltage_cut_off` under `#ifndef NO_VOLTAGE_SENSE`, setting `NO_VOLTAGE_SENSE` (`battery_voltage = 0`) would falsely trip `low_voltage_cut_off == 2` after `10 s`.
   - `Src/dshot.c:265` casts `(uint8_t)degrees_celsius` without clamping; any negative reading on a cold uncalibrated chip wraps to `250-255 C`.

## 4. Patch design & verification

Patch file: [real/firmware/am32_micoair_f421/am32_v2.22_f4a_4in1_f421_adc_fix.patch](../real/firmware/am32_micoair_f421/am32_v2.22_f4a_4in1_f421_adc_fix.patch) against AM32 `v2.22` (`3863f9dfd9132cc0f6d42dce5dede49faa72c8ca`).

| File | Change | Effect |
|---|---|---|
| `Inc/targets.h` (`F4A_4IN1_F421`) | Add `NO_VOLTAGE_SENSE`, `NO_CURRENT_SENSE`, `NO_TEMP_LIMIT` | Reports `0.00 V` / `0 A` cleanly; disables uncalibrated internal-temp motor cutoff |
| `Mcu/f421/Src/ADC.c` | `volatile ADCDataDMA[2]` internal-only scan (`CH17` + `CH16`, both `239.5` cyc = `31.9 us`, total scan `67.2 us` vs `1000 us` period); `TMR_OVERFLOW_SWTRIG` + `delayMicros(100)` before calibration; enable DMA after calibration; gate callback on `DMA1_FDT1_FLAG`; zero-bias unsigned Q8 IIR (`tau = 256 ms` at `1 kHz`); `VREFINT`-compensated `getConvertedDegrees()` with `-43` slope & `[1100, 2200]` sanity fallback | Removes floating `PA3`/`PA6` from ADC MUX; fixes `VINTRV` sample time (`31.9 us >> 5.1 us`); attenuates `23 C` p2p `10-385 Hz` ripple to `<= 1 C` (`0 C` at `385 Hz`); eliminates `VDDA` sag error (`+93 C -> 0 C` at `VDDA = 2.60 V`) |
| `Src/main.c` | Guard `use_current_limit`, `low_voltage_cut_off`, and thermal throttle clamp with `#ifndef NO_CURRENT_SENSE` / `NO_VOLTAGE_SENSE` / `NO_TEMP_LIMIT` | Prevents false LVC / current / thermal cutoffs when those sensors are absent or uncalibrated |
| `Src/dshot.c` | Clamp EDT temperature byte to `[0, 255]` | Prevents negative cold temperatures wrapping to `250-255 C` |

**Compile & static verification (2026-12-16, `arm-none-eabi-gcc 10.2.1`, `-Wall -Wundef -Wextra -Werror`):**
- `F4A_4IN1_F421` (`F421_ADC_INTERNAL_ONLY` path): `FLASH 22,796 B / 27 KB` (`82.45%`, `-132 B` vs stock), `RAM 3,712 B / 15 KB` (`24.17%`, `+16 B`), `0` warnings. Disassembly confirmed `ADC_DMA_Callback` (`112 B`) and `getConvertedDegrees` (`72 B`, `~0.17 us` at `120 MHz`).
- Cross-checked other `F421` ADC `#ifdef` branches: `SEQURE_4IN1_F421` (`USE_NTC`, `23,616 B` flash) and `FLYWOO_F421` (standard 4-ch, `23,324 B` flash) both built with `0` warnings.
- Host Python simulation of the exact Q8 IIR & integer `getConvertedDegrees()`: exact zero-bias convergence (`1500 -> 1700` and `1900 -> 1700`), `23 C` p2p ripple reduced to `1 C` at `10 Hz` and `0 C` at `385 Hz`, max `<= 1 C` quantization error across `VDDA = 2.60-3.60 V` and `T = -20..125 C`.

## 5. Bench verification & optional future PA6 NTC check

See [real/firmware/am32_micoair_f421/README.md](../real/firmware/am32_micoair_f421/README.md) for full **PROPS OFF** backup, single-ESC test flash, telemetry verification, and rollback steps.

**Optional future check if calibrated board NTC temperature is wanted later (2 minutes with a multimeter, battery disconnected):**
1. Measure resistance from `AT32F421` `PA6` (pin 12) to `GND` and from `PA6` to `3.3 V` at room temperature (`~25 C`).
2. Warm the PCB near the MOSFETs by `+20 C` with a hair dryer and re-measure both resistances to confirm whether `PA6` is a high-side NTC (`3.3 V -> NTC -> PA6 -> R_down -> GND`, matching the rising `1.69 -> 2.05 V` seen in `log13`) and identify `R_25` / `Beta`. Only after measuring those parts should a verified `NTC_table` be added.

**Note on Kakute H7 pack current scaling (`log13`, separate from AM32):** MicoAir 70A spec lists its shared analog current sensor at `10.2 mV/A` (`~98 A/V`), whereas `log13` still ran `BAT1_A_PER_V = 19.8` from the old ESC (reading ~3x low). Verify with a bench clamp meter before changing FC params.

## 6. Not verified

- Not flashed or run on physical MicoAir 70A 4-in-1 hardware.
- Not flown.
- `PA6` NTC schematic / divider resistance values not measured on the physical PCB.
- Absolute `V25` chip-to-chip offset of the 4 AT32F421 dies on this board is uncalibrated (datasheet allows up to `+-50 C` chip-to-chip spread); EDT temperature after patching is smooth and `VDDA`-compensated, suitable for relative heating trend monitoring only.
