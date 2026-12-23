---
name: px4-fc-log
description: Pull flight logs (ULog) off the PX4 Kakute H7 FC over its USB-C, find the right one (the latest flight, a crash), copy them out and give a quick summary. Use when the user says "pull the FC log", "latest log", "download the crash log", "copy the log out", or asks what happened in the last flight.
---

# Pull a PX4 FC log

FC: Holybro KakuteH7, USB id `3162:0050`, `/dev/ttyACM0`, connected with `preflight.Fc()`
(`real/laptop/preflight.py`). `SDLOG_MODE 1`: logging runs from boot until disarm, and the next arm
starts a new file. Each FC boot is a folder `/fs/microsd/log/sessNNN/log1NN.ulg`.

## Normal way (since 2026-12-23)

Right after a flight, `scripts/ros.sh python3 real/laptop/after_flight.py` does all of it: the FC logs as below, the Jetson's bags and logs into the
session folder (USB cable in the Jetson), the flight list and a health report per flight. `--skip jetson` for the FC only, `--dry-run` to look first.
Is the log on the laptop already? `python3 real/laptop/flight_catalog.py --show <flight number, log, session or date>`.

`python3 real/laptop/fc_logs.py` (FC on USB, disarmed, QGC and the console's download not running) fetches every new flight log into
`data_bench/fclog/fc_<date>/` and prints its armed times, the console session and the Jetson clock of the flight. `--list` only looks.
What it fetched before is in `data_bench/fclog/index.json`. The FC has the right date once the Jetson has it (`UXRCE_DDS_SYNCC 1`): logs are then in
`/fs/microsd/log/<date>/`, except the first one after a boot (`sessNNN`). Use the steps below only when that fails or for an older log.

## Trap: the highest log id is NOT the newest log

PX4's LOG_REQUEST_LIST numbers files by folder name order, so the folder numbers don't map to
ids in boot order. On 2026-12-14 the crash flight `sess223/log100.ulg` had **id 0**. The highest id,
149 (`sess222/log105`), was an older 128 s log in which the drone never armed. Ids also change from one day to the next, so the
`data_bench/fclog/log<id>_*.ulg` names already on the laptop don't match today's ids. The
`pf.fc_log_download(fc)` with no `log_id` takes the highest id, so it can fetch the wrong file.
Before 2026-12-23 the `time_utc` field didn't help either: every file was dated 2000-01-01.

## Steps

1. Check the FC is on USB: `lsusb | grep 3162:0050`.
2. Find the newest folder and its files (read only):
   ```bash
   python3 .claude/skills/px4-fc-log/fc_shell.py "ls /fs/microsd/log"
   python3 .claude/skills/px4-fc-log/fc_shell.py "ls -l /fs/microsd/log/sess<newest>" "logger status"
   ```
   The highest `sessNNN` is the newest boot (it may be listed first, not last). If `logger status` says
   "Logging", the newest file is still open. Never download it while the drone is armed.
3. Match the file to its id by size: `python3 .claude/skills/px4-fc-log/fc_shell.py --list-ids`.
4. Download by id, into a dated folder so it doesn't overwrite older files:
   ```bash
   cd real/laptop && python3 -c "import preflight as pf; fc=pf.Fc(); print(pf.fc_log_download(fc, log_id=<id>, out_dir='../../data_bench/fclog/fc_<YYYYMMDD>', progress=lambda s: None)); fc.close()"
   ```
   About 250 KB/s (23.5 MB takes about 91 s). Run downloads one at a time, because only one process can use the USB port.
5. Check that it's the right flight before you hand it over. Use pyulog: the `vehicle_status` arming state must
   include 2 (armed). Also print the height and tilt ranges and the logged messages (Armed / Takeoff / Kill / Disarmed / failsafe).
   A log with only state 1 (disarmed) is a ground session and is not the flight.
6. Logs stay in `data_bench/fclog/` (no second copy in `~/Documents/log_bay`, that only doubled the disk use). If the user wants one
   to hand, put it on `~/Desktop/` with a clear name, and send it with SendUserFile. Name files by SD path,
   not by MAVLink id.

Don't change FC parameters or delete logs on the SD card unless the user asks.
