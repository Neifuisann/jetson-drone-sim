# ArduPilot for the MicoAir743v2 drone (MTF-01P optical flow)

ArduCopter 4.8.0 at commit `2959cdfa` (the version the FC shipped with) plus two changes:

- `flow_mav_average.patch`: new `FLOW_OPTIONS` bit 1 (value 2), "MAVLink average to EKF rate".
  EKF3 keeps at most one flow sample per 50 ms (`sensorIntervalMin_ms`, hard-coded) and drops
  the rest, so with the MTF-01P at 100 Hz it used one 10 ms sample out of five. With the bit set,
  the MAVLink flow driver averages every message in a >= 53 ms window (~18 Hz) instead, and uses
  the per-message time so the flow scale does not change. Bit clear = stock behaviour.
  Measured at rest on the FC (2026-11-19): std x 0.17 -> 0.067, y 0.086 -> 0.035 rad/s.
- `no_baro.hwdef`: `HAL_BARO_ALLOW_INIT_NO_BARO`. This board's SPL06 baro is dead and stock
  firmware stops at "Config Error: Baro". Height then has to come from the rangefinder
  (`EK3_SRC1_POSZ 2`, in `../../params/ap_mtf01p_flow_uart1.param`).

- `flow_mav_average_qualmin.patch` (2026-11-21, not flashed yet): `flow_mav_average.patch` plus a
  new `FLOW_QUAL_MIN` (0-255, default 0 = stock): flow samples below it reach the EKF as quality
  0, which EKF3 ignores. Stock EKF3 fuses any quality > 0, and in the ArduPilot sim junk flow
  over a featureless floor (quality 6-27) kept the EKF "healthy" while the drone drifted away
  ([../../../docs/autonomy-plan.md](../../../docs/autonomy-plan.md)). Apply it instead of
  `flow_mav_average.patch`; suggested `FLOW_QUAL_MIN 50`.

Binaries (`*.apj`, `*.bin`, `*.hex`, flash backups) are kept here but not committed.

## Build

```bash
git clone https://github.com/ArduPilot/ardupilot ~/src/ardupilot && cd ~/src/ardupilot
git checkout 2959cdfa && git submodule update --init --recursive
git apply ~/Desktop/jetson/real/firmware/ardupilot_micoair743v2/flow_mav_average.patch
export PATH=~/opt/gcc-arm-none-eabi-10-2020-q4-major/bin:$PATH   # gcc 10-2020-q4 from firmware.ardupilot.org
./waf configure --board MicoAir743v2 --extra-hwdef=$HOME/Desktop/jetson/real/firmware/ardupilot_micoair743v2/no_baro.hwdef
./waf copter        # -> build/MicoAir743v2/bin/arducopter.{apj,bin}
```

Check out every submodule fully: an interrupted `submodule update` left some empty, and the
build then fails on a missing `CrashCatcher_armv7m.S`.

## Flash

- USB: `Tools/scripts/uploader.py --port "/dev/serial/by-id/usb-ArduPilot_MicoAir743v2*" arducopter.apj`.
  Worked once; after that the bootloader enumerated as `MicoAir743v2-BL` but never read from USB
  (writes time out), and it fell back to the old app after ~20 s.
- SWD (what worked): WCH-Link in DAP mode (CMSIS-DAP, needs a udev rule for 1a86:8011) and
  pyocd. The bootloader is unchanged, so write only the app at 0x08020000, sector erase so the
  parameter sectors (0x081C0000, 0x081E0000) survive:

  ```bash
  pyocd flash -t stm32h743xx -f 4000000 --erase sector --base-address 0x08020000 arducopter.bin
  ```

**Check the parameters after any flash.** On 2026-11-19 they all came back as defaults
(calibration, RC, `SERVOx_FUNCTION` motor order). Restore from `../../params/fc_backup/` and
reapply `../../params/ap_mtf01p_flow_uart1.param` with `../../params/ap_set_params.py`.
