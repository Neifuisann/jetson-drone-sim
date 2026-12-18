---
name: px4-fc-log
description: Pull flight logs (ULog) off the PX4 Kakute H7 FC over its USB-C, find the right one (the latest flight, a crash), copy them out and give a quick summary. Use when the user says "pull the FC log", "latest log", "download the crash log", "copy the log out", or asks what happened in the last flight.
---

# Pull a PX4 FC log

FC: Holybro KakuteH7, USB id `3162:0050`, `/dev/ttyACM0`, connected with `preflight.Fc()`
(`real/laptop/preflight.py`). `SDLOG_MODE 1`: logging runs from boot until disarm, and the next arm
starts a new file. Each FC boot is a folder `/fs/microsd/log/sessNNN/log1NN.ulg`.

## Trap: the highest log id is NOT the newest log

PX4's LOG_REQUEST_LIST numbers files by folder name order, so the folder numbers don't map to
ids in boot order. On 2026-12-14 the crash flight `sess223/log100.ulg` had **id 0**. The highest id,
149 (`sess222/log105`), was an older 128 s log in which the drone never armed. Ids also change from one day to the next, so the
`data_bench/fclog/log<id>_*.ulg` names already on the laptop don't match today's ids. The
console's **Download FC log** button and `pf.fc_log_download(fc)` with no `log_id` take the highest id, so they can fetch the wrong file.
The `time_utc` field doesn't help either: the FC has no clock, so every file is dated 2000-01-01 and
the time only counts from boot.

## Steps

1. Check the FC is on USB: `lsusb | grep 3162:0050`.
2. Find the newest folder and its files (read only):
   ```bash
   python3 .agents/skills/px4-fc-log/fc_shell.py "ls /fs/microsd/log"
   python3 .agents/skills/px4-fc-log/fc_shell.py "ls -l /fs/microsd/log/sess<newest>" "logger status"
   ```
   The highest `sessNNN` is the newest boot (it may be listed first, not last). If `logger status` says
   "Logging", the newest file is still open. Never download it while the drone is armed.
3. Match the file to its id by size: `python3 .agents/skills/px4-fc-log/fc_shell.py --list-ids`.
4. Download by id, into a dated folder so it doesn't overwrite older files:
   ```bash
   cd real/laptop && python3 -c "import preflight as pf; fc=pf.Fc(); print(pf.fc_log_download(fc, log_id=<id>, out_dir='../../data_bench/fclog/fc_<YYYYMMDD>', progress=lambda s: None)); fc.close()"
   ```
   About 250 KB/s (23.5 MB takes about 91 s). Run downloads one at a time, because only one process can use the USB port.
5. Check that it's the right flight before you hand it over. Use pyulog: the `vehicle_status` arming state must
   include 2 (armed). Also print the height and tilt ranges and the logged messages (Armed / Takeoff / Kill / Disarmed / failsafe).
   A log with only state 1 (disarmed) is a ground session and is not the flight.
6. Copy it out: `~/Documents/log_bay/kakute_<YYYYMMDD>/sess<NNN>_log<NNN>.ulg`. If the user wants it
   to hand, also put it on `~/Desktop/` with a clear name, and send it with SendUserFile. Name files by SD path,
   not by MAVLink id.

Don't change FC parameters or delete logs on the SD card unless the user asks.
