# Patched AM32 v2.22 for MicoAir 70A 4-in-1 (`F4A_4IN1_F421`)

Fixes the simultaneous voltage (`16.0 -> 21.0 V` on a discharging 4S pack), fake standstill current (`78-84 -> 95-102 A`), and noisy internal temperature (`22-33 C` peak-to-peak jitter, spiking to `111 C`) seen on the MicoAir 70A 4-in-1 ESC in `fc_20261215/log13_20000101_070700.ulg` (2026-12-15).

Full root-cause analysis and flight-log numbers: [docs/am32-esc-drift.md](../../../docs/am32-esc-drift.md).

## Summary of root causes

1. **Missing `NO_VOLTAGE_SENSE` / `NO_CURRENT_SENSE` on `F4A_4IN1_F421` (upstream commit `1922093`, AM32 Issue #479 & #465)**:
   - Upstream `v2.19`/`v2.20` defined `PA6_NTC_ONLY` for `F4A_4IN1_F421`. Commit `1922093` ("remove incomplete ntc code for pa6", shipped in `v2.21`/`v2.22`) deleted `PA6_NTC_ONLY` without disabling voltage/current sensing.
   - `MicoAir 70A 4-in-1` has no per-ESC VBAT divider on `PA3` (high-pass `corr(FC_V, ESC_V) = -0.007..+0.023`, zero response to `-0.75 V` takeoff sag) and no per-ESC shunt on `PA6` (a single `10.2 mV/A` pack shunt goes to the FC `CURR` pin; `PA6` carries an uncharacterized NTC reading `~1.6-1.7 V` cold -> `~1.9-2.05 V` warm).
   - AM32 v2.22 reads `PA6` as `78-84 A` at standstill rising to `95-102 A` in flight, and floating `PA3` (Rank 1) couples 1:1 to `PA6` (Rank 2) with a `-131..-168` count offset (`corr(V, I) = 0.979..0.982`), reading `16.0-17.25 V` cold (coincidentally near 4S) and `19.75-21.00 V` warm.
2. **AT32F421 ADC & unfiltered internal temperature (`Mcu/f421/Src/ADC.c`, `Src/main.c`)**:
   - `degrees_celsius` had zero filtering (`Src/main.c:2320,2333`), exposing `22-33 C` peak-to-peak bimodal ripple (`std = 7.5-8.3 C` even disarmed at `0 RPM`, `10.4-11.1 C` in flight) and causing 38 false PX4 `High ESC temperature` warnings.
   - `ADC_CHANNEL_17` (`VINTRV = 1.20 V` typ) was sampled at `28.5` cycles (`3.80 us < 5.1 us` AT32F421 datasheet min) and completely unused (`ADCDataDMA[2]` discarded).
   - `ADCDataDMA[]` lacked `volatile`; `adc_dma_mode_enable` ran before calibration; calibration ran immediately after `adc_enable` without a stabilization delay (`t_STAB` / `t_START <= 100 us`); `ADC_DMA_Callback()` did not check `DMA1_FDT1_FLAG`; `getConvertedDegrees()` used `-42` instead of AT32F421 datasheet `-43` (`-4.30 mV/C`).
3. **Thermal & low-voltage cutoff safety guards (`Src/main.c`, `Src/dshot.c`, Issue #376)**:
   - Guarded `low_voltage_cut_off` with `#ifndef NO_VOLTAGE_SENSE` and `use_current_limit` with `#ifndef NO_CURRENT_SENSE`.
   - Added `NO_TEMP_LIMIT` on `F4A_4IN1_F421` so the uncalibrated AT32F421 die sensor (datasheet: up to `+-50 C` chip-to-chip offset) can never trigger an in-flight throttle cutoff (`Src/main.c:2412-2415` drops `duty_cycle_maximum` from `2000` to `500` at `limit + 1 C`), while still reporting filtered, `VREFINT`-compensated EDT temperature.
   - Clamped EDT temperature byte to `[0, 255]` (`Src/dshot.c:265`) to prevent negative cold readings wrapping to `250-255 C`.

## Target, base commit, and verified build output

- **Target**: `F4A_4IN1_F421` (`AT32F421K8U7`, `32 KB` flash / `27 KB` app region at `0x08001000`, `15 KB` RAM)
- **Upstream base**: `am32-firmware/AM32` tag `v2.22`, commit `3863f9dfd9132cc0f6d42dce5dede49faa72c8ca`
- **Patch**: [am32_v2.22_f4a_4in1_f421_adc_fix.patch](am32_v2.22_f4a_4in1_f421_adc_fix.patch)
- **Compiler**: `arm-none-eabi-gcc 10.2.1` (`gcc-arm-none-eabi-10-2020-q4-major`), zero warnings under `-Wall -Wundef -Wextra -Werror`
- **Memory usage**:
  - `FLASH`: `22,796 B / 27 KB` (`82.45%`, `-132 B` vs stock `22,928 B`)
  - `RAM`: `3,712 B / 15 KB` (`24.17%`, `+16 B` vs stock `3,696 B`)
  - `FILE_NAME` section (`0x08007be0`): `F4A_4IN1_F421` (`32 B / 32 B`)
- **Compiled output (2026-12-16, `/tmp/am32_out/`, not committed to git)**:
  - `AM32_F4A_4IN1_F421_2.22.hex` (`63 KB`): SHA256 `ed8a769db7f6ef32a2e87098e985e76824baa24a48624367c71eb59e1e8b4317`
  - `AM32_F4A_4IN1_F421_2.22.bin` (`27 KB`): SHA256 `5f97c1bea6789bb74ee8443eca320e8f2467580e6386c50b4874e04dc9ca3300`

## Rebuild

```bash
real/firmware/am32_micoair_f421/build.sh
```

Builds in `/dev/shm/am32_src` (RAM tmpfs) and writes `.hex` + `.bin` to `/tmp/am32_out/`.

## Flashing and bench test (PROPS OFF)

**REMOVE ALL FOUR PROPELLERS BEFORE POWERING THE ESC ON THE BENCH.**

1. **Back up existing ESC settings** (before flashing) using either [am32.ca](https://am32.ca) over Kakute H7 USB passthrough or PX4 `Tools/esc_4way.py settings` (included in our v1.18 Kakute H7 port patch `0012-kakuteh7-ESC-passthrough-esc_4way-from-PX4-main-5845.patch`). Record motor direction, poles (`14`), PWM frequency (`48 kHz`), and startup settings for all 4 ESCs.
2. **Flash one ESC first (ESC 1)** with `/tmp/am32_out/AM32_F4A_4IN1_F421_2.22.hex` via `am32.ca` WebSerial (load local file) or `Tools/esc_4way.py flash --esc 0 /tmp/am32_out/AM32_F4A_4IN1_F421_2.22.hex`. Confirm bootloader accepts target `F4A_4IN1_F421` without `--force`.
3. **Power-cycle and check disarmed BDShot300 + EDT telemetry** in PX4 MAVLink shell (`dshot status` or `listener esc_status`):
   - All 4 ESCs online, `fail_crc` near `0`, `eRPM` rate steady.
   - Patched ESC reports `esc_voltage = 0.00 V` (not `17 V`) and `esc_current = 0.0 A` (not `84 A`).
   - Patched ESC `esc_temperature` stays smooth (`<= 1-2 C` jitter over `60 s` disarmed, compared to `22-25 C` peak-to-peak on unpatched ESCs 2-4!).
4. **Flash ESCs 2-4** once ESC 1 passes Step 3. Restore/verify motor directions (`1..4`) and verify low-throttle spin test (**PROPS OFF**), checking smooth eRPM telemetry, zero desyncs, and steady temperature trend.
5. **Thermal trend check (PROPS OFF, gentle heat gun or hair dryer to ~50 C PCB)**: verify `esc_temperature` rises smoothly and monotonically without `+-15 C` spikes and never cuts motor throttle.
6. **Rollback**: re-flash stock upstream `AM32_F4A_4IN1_F421_2.22.hex` from [am32.ca](https://am32.ca) if any issue appears.

## Not verified

- **Not flashed or tested on physical MicoAir 70A hardware yet** (no hardware touched during this task).
- **Not flown**.
- **`PA6` NTC circuit values** (resistance at `25 C`, Beta constant, and pull-down resistor value) were not probed on the physical PCB, so `PA6` is excluded from ADC scanning rather than guessing an unverified NTC lookup table.
- **AT32F421 absolute temperature offset**: `VREFINT` compensation removes `VDDA` drift and the Q8 IIR removes `22-33 C` jitter, but AT32F421 chips have no factory `V25` OTP calibration (`+-14 C` typical, up to `+-50 C` chip-to-chip per datasheet). Treat ESC temperature as a relative heating trend unless single-point calibrated on the bench.
