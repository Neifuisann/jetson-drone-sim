# ArduPilot for the Holybro Kakute H7 v1.5 (flow averaging)

ArduCopter **4.7.3** (tag `Copter-4.7.3`, commit `d9c5097c`, the release the board ran when we got
it) plus `../ardupilot_micoair743v2/flow_mav_average.patch`: `FLOW_OPTIONS` bit 1 (value 2)
averages MAVLink flow over >= 53 ms windows, so the MTF-01P's 100 Hz reaches EKF3 instead of one
sample in five. 4.7.3 has the same 50 ms EKF3 gate (`sensorIntervalMin_ms`), and the patch
applies cleanly there. No `no_baro.hwdef`, because this board's baro works.

Target `KakuteH7`, board ID 1048 (0x418). `KakuteH7-bdshot`, `KakuteH7v2` and `KakuteH7Mini` are
different targets: check the board ID the FC reports (`real/laptop/fc_health.py`) before building.

Binaries (git-ignored):
- `arducopter_4.7.3_d9c5097c_flowavg_kakuteh7.apj`: `flow_mav_average.patch` only. 1439540 B of
  flash, 264388 B free. Flashed 2026-11-23 (first flight).
- `arducopter_4.7.3_d9c5097c_flowavg_qualmin_kakuteh7.apj`: `flow_mav_average_qualmin.patch`
  (the flow averaging above + `FLOW_QUAL_MIN`). 1439584 B, 264348 B free. **On the board since
  2026-11-23 19:25.** `FLOW_QUAL_MIN` (index 8, free in 4.7.3 too) feeds samples below that
  quality to the EKF as quality 0, which EKF3 skips. Stock EKF3 fuses every sample above 0.
  Default 0 = stock. With `FLOW_OPTIONS 2` the compared quality is the window's mean.

## Build

A separate worktree, so the 4.8.0-dev tree in `~/src/ardupilot` (MicoAir, SITL) stays as it is:

```bash
cd ~/src/ardupilot && git worktree add --detach ~/src/ardupilot-473 Copter-4.7.3
cd ~/src/ardupilot-473 && git submodule update --init --recursive --depth 1     # ~5 min
git apply ~/Desktop/jetson/real/firmware/ardupilot_micoair743v2/flow_mav_average_qualmin.patch   # superset of flow_mav_average.patch
export PATH=~/opt/gcc-arm-none-eabi-10-2020-q4-major/bin:$PATH
./waf configure --board KakuteH7 && ./waf copter     # 1.5 min -> build/KakuteH7/bin/arducopter.apj
```

## Flash (USB, ~30 s)

```bash
cd ~/src/ardupilot-473
python3 Tools/scripts/uploader.py --port "/dev/serial/by-id/usb-ArduPilot_KakuteH7*" build/KakuteH7/bin/arducopter.apj
```

Pass the **glob** (`KakuteH7*`). The uploader reboots the app into the bootloader, which comes up
as `usb-ArduPilot_KakuteH7-BL_*`. If the port is the full app path, the uploader keeps waiting
for a name that no longer exists and hangs, as it did on 2026-11-23. Close Mission Planner
first. Parameters live in flash page 14 (0x081C0000) and survived the flash: all 1230 matched the
backup.
