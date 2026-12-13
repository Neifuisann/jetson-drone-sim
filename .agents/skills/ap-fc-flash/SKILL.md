---
name: ap-fc-flash
description: Switch to / identify an ArduPilot flight controller on the laptop's USB, back up its params, build our patched ArduCopter (flow averaging) for that board on the version it already runs, flash it over USB, verify, and check CPU load / health. Use when the user says "switch to <FC>", "flash the custom flow firmware", "backup params", "check firmware on the FC", or asks to check FC load / BEC / stability.
---

# Flash our ArduCopter build onto an FC

Background: docs/systems.md (which FC is which), docs/kakute-h7.md, docs/ardupilot-drone.md,
real/firmware/*/README.md. Don't change FC parameters unless the user asks, and that includes
`FLOW_OPTIONS`: ask before setting it.

## 1. Identify the board (never assume)

- `ls /dev/serial/by-id/; lsusb | grep 1209` shows the USB product name (e.g. `KakuteH7`, `MicoAir743v2`).
- `fuser -v /dev/ttyACM0`: if Mission Planner (`mono MissionPlanner.exe`) holds the port, ask the
  user to disconnect it. Two readers drop both links.
- `python3 real/laptop/fc_health.py --seconds 5` prints autopilot (3 = ArduPilot), firmware
  version, git hash and **board ID**. Match the board ID to a hwdef:
  `grep -n "<id>" ~/src/ardupilot/Tools/AP_Bootloader/board_types.txt`. Variants such as
  `-bdshot`, `v2` and `Mini` are different targets with different IDs.

## 2. Back up params (before anything else)

```bash
python3 real/params/ap_param_backup.py real/params/fc_backup/<board>_ap<ver>_$(date +%Y%m%d_%H%M).param \
  --port "/dev/serial/by-id/usb-ArduPilot_<Board>_*-if00"
```

It must report N / N. Note the flow/rangefinder/serial/motor params in the topic doc.

## 3. Build on the version the board runs

Rule: keep the board on the release it came with, and apply only our patch on top. The patches
are in `real/firmware/ardupilot_micoair743v2/`: `flow_mav_average.patch` is the flown one, and
`flow_mav_average_qualmin.patch` adds `FLOW_QUAL_MIN` (on the Kakute H7 since 2026-11-23, not yet flown). Use the
qualmin patch only if the user asks.

- `~/src/ardupilot` = 4.8.0-dev `2959cdfa` with the qualmin patch applied (MicoAir, SITL). Leave it alone.
- Other versions: one worktree per release, e.g. `~/src/ardupilot-473` (Copter-4.7.3, KakuteH7
  already built). New one: `git worktree add --detach ~/src/ardupilot-<v> Copter-<v>`, then
  `git submodule update --init --recursive --depth 1` in the background (~5 min).
- `git apply --check <patch>`, then apply it. Check that the EKF3 50 ms gate still exists
  (`grep sensorIntervalMin_ms libraries/AP_NavEKF3/AP_NavEKF3.h`).
- `export PATH=~/opt/gcc-arm-none-eabi-10-2020-q4-major/bin:$PATH; ./waf configure --board <Target> && ./waf copter`
  (background, ~1.5 min). MicoAir743v2 needs `--extra-hwdef .../no_baro.hwdef`; other boards don't.
- Copy the `.apj` to `real/firmware/ardupilot_<board>/arducopter_<ver>_<hash>_flowavg_<board>.apj`
  and add a `.gitignore` line for that folder's binaries.

## 4. Flash over USB

```bash
cd ~/src/ardupilot-<v> && timeout 120 python3 -u Tools/scripts/uploader.py \
  --port "/dev/serial/by-id/usb-ArduPilot_<Board>*" build/<Target>/bin/arducopter.apj > <scratch>/upload.log 2>&1
tail -c 400 <scratch>/upload.log | tr '\r' '\n'      # want "Verify ... 100.0%" and "Rebooting."
```

- **Use the glob `<Board>*`.** The bootloader enumerates as `<Board>-BL`. With the full app path
  the uploader waits forever. If a run hangs, the board sits in `-BL`: rerun with the glob.
- Don't pipe the uploader through `grep | tail`: you see nothing until it ends.
- Bootloader that never takes writes (MicoAir743v2): SWD instead, see its README.

## 5. Verify

- `fc_health.py --seconds 5`: same board ID, expected version. A patch on the same commit keeps
  the same git hash, so the uploader's verify pass is the proof of what was flashed.
- Back up again to a scratch file and diff it against step 2. Ignore `STAT_*`, `BARO*_GND_PRESS`
  and `INS_*CALTEMP` / `INS_GYROFFS`. If params reset, restore with `real/params/ap_set_params.py` (asks first).
- Flow arriving: OPTICAL_FLOW / DISTANCE_SENSOR rate on USB (sensor 100 Hz + any requested stream).

## 6. Load / stability check

- `python3 real/laptop/fc_health.py --seconds 20` then `--stress --threads`: CPU load idle vs
  ~2000 msgs/s, errors_count, thread stack headroom, UART errors. Kakute H7 reference: 16 % / 20 %.
- If Vcc reads 0, the board has no 5 V sense pin and the FC can't test the BEC. Ask the user for a
  battery-powered, props-off test with a meter on the 5 V / 9 V pads and peripherals on. Watch
  `journalctl -k | grep -i <Board>` for re-enumeration, and `STAT_BOOTCNT` for brownout reboots.
- "device reports readiness to read but returned no data" = another process on the port, not a crash.

## 7. Record

Update the board's topic doc (firmware, backup file name, numbers with dates) and docs/systems.md.
Commit only if asked.
