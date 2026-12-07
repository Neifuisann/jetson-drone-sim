# Flight console and pre-flight checks (Kakute H7 drone, PX4 + Jetson VIO)

One window for a flight day: checks with fix buttons, VIO for flight, belly camera, VIO/EKF map,
obstacles + depth, and logging. Built 2026-12-03 after the log67 crash (journal
`journal/2026-12_sensor-fusion.md`, "log67 motor-1 loss: not mechanical").

| What | Run |
|---|---|
| Everything (Jetson clock, wfb link both ends, then the window) | desktop icon **Drone Flight Console** = `real/laptop/field_start.sh --flight` |
| The window only | `python3 real/laptop/flight_console.py` |
| Checks in a terminal (exit 1 on any FAIL) | `python3 real/laptop/preflight.py` (FC over USB if plugged, else over DDS while VIO runs; `--no-fc` skips it) |
| One fix | `python3 real/laptop/preflight.py --fix sync` (names: `wfb_gs`, `wifi_ap`, `jetson_services`, `jetson_clock`, `sync`, `start_vio`, `apply_profile`) |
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
1. Opening `flight_console.py` automatically starts `DroneLink5G` (`real/laptop/wifi_ap.sh start` in the background) whenever the wfb-ng supervisor (`/run/wfb-gs/supervisor.pid`) is off and `DroneLink5G` is not already active on `wlp1s0` (you can also click **5 GHz Hotspot** or **Start radio link** manually). Click **Run checks**: link, Jetson (clock and scripts), FC USB parameter snapshot.
2. Pick **Map** (`hall_flight_map_20261205_r11.npz` selected automatically when present in `~/drone_ws/data`, or `none`) next to `lidar` / `dots` / `sup`, and click **Start VIO (flight)** (`vio_bench.sh --px4 --lidar --supervisor [--lidar-map <map>]`). Keep the drone still until OpenVINS is initialised. Battery (`V`, `V/cell`, `A`, `%`), FC state / RC (`DISARMED`/`ARMED`, mode, PB04 height in `cm`, EKF2 `flow` / `EV pos` / `EV yaw`, supervisor source `lidar` / `lidar_r2` / `vio` / `holdover` / `hover_hold`, RC link), VIO -> FC, EKF, and Obstacles auto-update live at **5 Hz (`0.20 s`)** — and refresh the live rows in the check table in-place without resetting static USB parameter check rows.
3. **Start flight log** (bag on the Jetson, 600 s cap), fly, **Stop flight log**.
4. Back at the bench: **Copy rec (cable)**, **FC log (USB)**. The console log is already on the laptop.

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
default everywhere since 2026-12-04 (clean-frame ROI AE capped at 14 ms + photometric log LUT, 15 Hz clean IR
and 15 Hz active dotted depth). Untick it (`--no-alternate`) for a passive-depth A/B or on USB 2.

## Logs

- `data_bench/flight_sessions/<YYYYMMDD_HHMMSS>/console.jsonl`: every check result, FC params read,
  action, and at 1 Hz the Jetson's `/flight` state (throttled from the 5 Hz UI poll so session files stay
  compact: VIO/supervisor quality, source, rate, lag, FC battery/mode/EKF/RC, EKF position/velocity,
  attitude, obstacle bins and rates). Lives on the laptop, so it survives a Jetson that dies in a crash.
  `motor_test_<time>.json` next to it.
- Jetson bag `~/drone_ws/data/rec_<UTC>` in flight mode (`bench_ctl.py FLIGHT_TOPICS`, ~120 KB/s): FC IMU,
  `/camera/infra1/exposure`, `/ov_msckf/poseimu`, FC attitude / local position / odometry / status, what went
  to the FC (`/fmu/in/vehicle_visual_odometry`, `/fmu/in/obstacle_distance`) and `/scan`. Raw stereo IR images
  (9.2 MB/s) are OFF by default (tick **+IR** to include them): recording raw IR next to live VIO + obstacles
  caused 37 s SD writeback stalls (`obstacle_distance` gaps 1-2 s, 11x CollisionPrevention Hold) in `log85`.
- FC ULog on its SD card; **Download FC log** fetches the newest one.

## Jetson side

`bench_ctl.py` (port 8093, radio `10.5.0.2`, cable `192.168.55.1`, 5 GHz AP `10.42.0.x`, or Wi-Fi): `/status`
includes `"lidar_maps"` (`*.npz` in `~/drone_ws/data`); `/apply` takes `"mode": "flight"`, `"lidar"`,
`"supervisor"`, and optional `"lidar_map"`; `GET /flight` returns the state files `pos_supervisor.py` /
`vio_px4.py` and `obstacle_px4.py` write every **0.20 s (5 Hz)** in tmpfs RAM
(`/dev/shm/drone_vio/.vio_px4.json`, `/dev/shm/drone_vio/.obstacles.json`, with fallback to `/data/`,
2.0 s sliding-window rate/lag counters, and full 5 Hz `"fc"` DDS telemetry in both `pos_supervisor.py`
and `vio_px4.py`; moving these off `/data/` plus async CSV logging in `pos_supervisor.py` eliminated the
57 synchronous SD writeback stalls of up to 2.05 s seen in `rec_20261204_131232` / `log85` even when
`+IR` bag recording is on); `GET /checks` caches static subprocess checks (`lsusb`, `docker images`,
`systemctl`) for 10 s and reads at most 16 KB of `xrce_agent.log` (down from 2 MB). On the laptop,
`bench_gui.py` `Link` reuses thread-local persistent `HTTP/1.1` Keep-Alive connections (`TCP_NODELAY`),
`FlightPoller` polls `/flight` at 5 Hz (`0.20 s`), `/ir.jpg` fallback runs on a dedicated `IrPoller`
thread suppressed whenever UDP `:5601` frames arrived within 2.5 s, and `Video` decodes RTP H.264 on
UDP `:5600` (Belly) and `:5601` (IR) with `rtpjitterbuffer latency=30 drop-on-latency=true` (`sync=false`)
and live `fps` readout across radio, Wi-Fi, and cable. **Sync Jetson scripts** runs `real/jetson/sync.sh`
and restarts bench_ctl by its systemd MainPID (a `pgrep -f bench_ctl.py` also matches the VIO container's
`docker run` and stopped a running VIO).

## Nothing in the flight loop needs the laptop

VIO, obstacles, the DDS link to the FC, lidar and the flight bag all run on the Jetson (bench_ctl starts the
VIO container detached; a recording finishes without the laptop). The laptop link (radio, 5 GHz Hotspot, or
Wi-Fi) only carries ssh, the console's checks, its 5 Hz HUD view, and one-way RTP H.264 Belly (`:5600`) +
live IR (`:5601`) video while an active console client is polling (`< 10 s` timeout on Wi-Fi/cable).

## Open

- Flown on `2026-12-04` (`log85_20000101_070920.ulg`, `data_bench/flight_sessions/20261204_201002/console.jsonl`,
  `rec_20261204_131232`). Re-verify live Nano load and `obstacle_distance` max gap after syncing the `/dev/shm`
  state-file + `histogram_method: "NONE"` + `bench_ctl` check-cache updates (Jetson offline during 2026-12-04 late pass).
- PX4 pre-arm reasons come as MAVLink events, which this tool does not decode: the line says FAIL and
  the other FAIL lines (RC, battery, ...) usually name the reason; QGC lists all.
- Measured on the Nano (2026-12-03, drone on the desk): obstacles reach PX4 at 6.6-9.3 Hz (depth in
  6-15 Hz, processed 1.5-8.7 Hz with OpenVINS at load 4-7), not the 11-12 Hz of the laptop SITL.
