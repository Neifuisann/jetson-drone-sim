# Flight console and pre-flight checks (Kakute H7 drone, PX4 + Jetson VIO)

One window for a flight day: checks with fix buttons, VIO for flight, belly camera, VIO/EKF map,
obstacles + depth, and logging. Built 2026-12-03 after the log67 crash (journal
`journal/2026-12_sensor-fusion.md`, "log67 motor-1 loss: not mechanical").

| What | Run |
|---|---|
| Everything (Jetson clock, wfb link both ends, then the window) | desktop icon **Drone Flight Console** = `real/laptop/field_start.sh --flight` |
| The window only | `python3 real/laptop/flight_console.py` |
| Checks in a terminal (exit 1 on any FAIL) | `python3 real/laptop/preflight.py` (FC over USB if plugged, else over DDS while VIO runs; `--no-fc` skips it) |
| One fix | `python3 real/laptop/preflight.py --fix sync` (names: `wfb_gs`, `jetson_services`, `jetson_clock`, `sync`, `start_vio`, `apply_profile`) |
| Motor test, props OFF | console button, or `python3 real/laptop/preflight.py motortest` |
| Newest FC log over USB | console button, or `python3 real/laptop/preflight.py fclog [--id N]` -> `data_bench/fclog/` |

## Order

The field has no cables: the Jetson is reached over the wfb-ng radio (10.5.0.2), or over Wi-Fi as the
fallback without the radio (docs/wfb-field.md, `real/laptop/jetson_link.py` picks cable > radio > Wi-Fi),
and the FC only through the Jetson's uXRCE-DDS link (TEL1). What needs the FC's USB is done on the bench first.

**Bench (FC USB-C into the laptop), once a day and after any change or crash:**
1. Battery in, transmitter on. **Run checks.** Over USB this also reads the parameters and saves the
   parameter lines to `data_bench/flight_sessions/last_fc_usb.json`, which the field checks repeat.
2. **Motor test (props OFF)**: each motor alone at 15 % for 2 s; it must add >= 0.08 A to the battery
   current. log67's motor 1 drew ~0 A at full command.
3. **Apply profile** (Fix) if you want it; parameters can only change here.

**Field (no cables, drone on the ground):**
1. **Run checks**: link, Jetson (clock and scripts over the radio), FC line says "read once VIO runs".
   The Jetson clock fix and Sync fix work over the radio too.
2. **Start VIO (flight)** = `vio_bench.sh --px4 --lidar` on the Jetson. Drone still until OpenVINS is
   initialised, then **Run checks** again. FC lines now come over DDS: arming, mode, pre-arm, failsafe
   flags, battery, level, rangefinder (EKF distance to ground), EKF2 aiding, RC. VIO -> FC, uXRCE-DDS
   session and Obstacles must be OK.
3. **Start flight log** (bag on the Jetson, 600 s cap), fly, **Stop flight log**.
4. Back at the bench: **Copy last recording** (cable), **Download FC log** (FC USB). The console log is
   already on the laptop.

Nothing arms the FC. FC parameters change only through **Fix** on the profile line, after a
confirmation and a full dump to `real/params/fc_backup/`.

## Checks and why

| Group | Check | FAIL / WARN when | Why |
|---|---|---|---|
| link | laptop wfb-ng end, belly video | supervisor down, no packets | field control and video go over it |
| Jetson | bench_ctl, clock, scripts = repo (md5 of 16 files) | no answer, > 2 s off, any file differs | a stale script on the Jetson flew last time |
| Jetson | D430, USB-TTL (exactly one `-port0`), lidar UART, `drone-ros:vio`, disk >= 8 GB, temp < 70 C, services | missing / low | |
| Jetson (VIO on) | uXRCE-DDS session | no "session established" | no FC IMU = OpenVINS never starts (seen 2026-12-03, fixed by the agent watchdog) |
| Jetson (VIO on) | OpenVINS initialised | bench "successful initialization" or init-state patch "started from the external state" missing | |
| Jetson (VIO on) | VIO -> FC | < 8 Hz, lag > 150 ms (FAIL > 200 = `EKF2_DELAY_MAX`), quality < 50 | |
| Jetson (VIO on) | EKF vs VIO position | > 0.3 m (FAIL > 1 m) while quality >= 50 | |
| Jetson (VIO on) | Obstacles -> FC | < 6 Hz, depth < 3 Hz, a source off | CP_DIST > 0 holds the drone without it |
| FC | disarmed, Position mode, sensor health, PX4 pre-arm, CPU | | |
| FC | battery | < 3.85 V/cell WARN, < 3.7 FAIL, no voltage FAIL | |
| FC | level, rangefinder 12-35 cm, flow quality, EKF2 flags, RC link, kill switch (`RC_MAP_KILL_SW`) | | |
| FC | `SENS_FLOW_ROT 0`, `EKF2_BARO_CTRL 1`, `EKF2_EV_QMIN 50`, `UXRCE_DDS_CFG 101`, `SER_TEL1_BAUD 921600`, `UXRCE_DDS_PTCFG 1`, `CBRK_USB_CHK`, `COM_MOT_TEST_EN` | different | each one cost a flight or a day before (preflight.py header) |
| FC | `EKF2_EV_CTRL` with the velocity bit (4) | FAIL | log67 crash trigger |
| FC | profile `real/params/kakuteh7_px4_smooth_move.params` | any value differs (WARN, Fix applies it) | log67 fixes, SITL-tested; applied 2026-12-03 18:42, not flown |
| FC | motor test | never / failed / > 12 h old | |
| FC over DDS (field) | link | no `vehicle_status` for > 3 s while VIO runs | the agent session or the FC is down |
| FC over DDS (field) | failsafe flags | any set except the ones normal here (no GCS, no GPS lock, no home, no mission, no offboard); FAIL for motor/ESC/IMU/battery/RC loss | DDS gives no pre-arm text; these flags name the reason |
| FC over DDS (field) | EKF2 | tilt not aligned or a baro/rangefinder/accel fault = FAIL; yaw not aligned or no VIO position = WARN | no compass: yaw aligns from VIO yaw (seen 2026-12-03 before VIO was fused) |
| FC over DDS (field) | parameters, kill switch | repeated from the last USB check (WARN if older than 48 h); kill switch INFO | DDS cannot read parameters or the kill switch |

**"dots" checkbox** (next to lidar): starts the D430 in `rs_ir_pub.py --alternate` (docs/jetson.md). On by
default since 2026-12-03 (OpenVINS checked with it on the still drone: 15 Hz, quality 100). On the desk it raised
depth fill from ~50 % to 86 % (daylight) and from 27-30 % to 44-47 % (night), obstacle rate to PX4 from 7.5 to
9.1-9.4 Hz. Untick it for a passive-depth A/B or on USB 2.

## Logs

- `data_bench/flight_sessions/<YYYYMMDD_HHMMSS>/console.jsonl`: every check result, FC params read,
  action, and at 1 Hz the Jetson's `/flight` state (VIO quality, rate, lag, EKF position/velocity,
  attitude, obstacle bins and rates). Lives on the laptop, so it survives a Jetson that dies in a crash.
  `motor_test_<time>.json` next to it.
- Jetson bag `~/drone_ws/data/rec_<UTC>` in flight mode (`bench_ctl.py FLIGHT_TOPICS`): FC IMU, IR pair +
  exposure, `/ov_msckf/poseimu`, FC attitude / local position / odometry / status, what went to the FC
  (`/fmu/in/vehicle_visual_odometry`, `/fmu/in/obstacle_distance`) and `/scan`.
- FC ULog on its SD card; **Download FC log** fetches the newest one.

## Jetson side

`bench_ctl.py` (port 8093, radio 10.5.0.2 or cable 192.168.55.1): `/apply` takes `"mode": "flight"`
and `"lidar"`; `GET /flight` returns the state files `vio_px4.py --state-file` and
`obstacle_px4.py --state-file` write every 0.5 s (`/data/.vio_px4.json`, `/data/.obstacles.json`, the
latter with an 80 x 60 depth preview once a second, ~6 KB/s over the radio); `GET /checks` is the
Jetson half of the checks. **Sync Jetson scripts** runs `real/jetson/sync.sh` and restarts bench_ctl
by its systemd MainPID (a `pgrep -f bench_ctl.py` also matches the VIO container's `docker run` and
stopped a running VIO).

## Nothing in the flight loop needs the laptop

VIO, obstacles, the DDS link to the FC, lidar and the flight bag all run on the Jetson (bench_ctl starts the
VIO container detached; a recording finishes without the laptop). The laptop link (radio or Wi-Fi) only carries
ssh, the console's checks and its 1 Hz view. Two streams go one way to the laptop: the belly camera (wfb only)
and the live IR, which bench_ctl encodes only while the wfb tunnel (`wfb-tun`) is up: on the Wi-Fi fallback,
10.5.0.1 routes out the hotspot gateway and the 1 Mbit/s stream would have gone there for nobody (2026-12-03).

## Open

- Not used in a real flight yet. First flight: watch that the console's 1 Hz log and the flight bag
  do not raise OpenVINS lag (bag ~9 MB/s next to OpenVINS; the recorder's own safety stops apply).
- PX4 pre-arm reasons come as MAVLink events, which this tool does not decode: the line says FAIL and
  the other FAIL lines (RC, battery, ...) usually name the reason; QGC lists all.
- Measured on the Nano (2026-12-03, drone on the desk): obstacles reach PX4 at 6.6-9.3 Hz (depth in
  6-15 Hz, processed 1.5-8.7 Hz with OpenVINS at load 4-7), not the 11-12 Hz of the laptop SITL.
