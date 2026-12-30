# Flight console and pre-flight checks (Kakute H7 drone, PX4 + Jetson VIO)

The recorder reuses the container ROS environment and reserves each new bag name. Automatic flight logging is capped at 600 s by default. Check for actual writes before relying on the bag. The Nano clock resets at boot. See the [2026-12-20 bench results](journal/2026-12-20_long-horizon-rd.md).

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
| All new FC logs over USB | console button, or `python3 real/laptop/fc_logs.py [--list]` -> `data_bench/fclog/fc_<date>/`, each matched to its flight |
| Everything after a flight | `scripts/ros.sh python3 real/laptop/after_flight.py`: FC logs, the Jetson's bags and logs into the session folder, flight list, health reports (`--dry-run` looks only) |
| Jetson clock | set by itself on every connect (see "Clock and logs" below); one-time setup `ssh -t jetson 'sudo bash ~/drone_ws/scripts/install_clock.sh'` |

## Screen (DJI-style, 2026-12-12)

The left of the window is one painted stage, the right a side panel (checks, status details, buttons, log).

- **Checks panel** (2026-12-24): FAIL first, then WARN, one card each: what is wrong (bold), `Do:` what to do, the
  **Fix** button beside it, then the full text of the check (long ones behind "Show the full text"). The OK and INFO lines
  are folded into one button below. **Copy all** puts the whole report on the clipboard, and every run saves it as
  `checks_<HHMMSS>.txt` in the session folder (path under the list). **Full page** makes the panel 60 % wide and hides the
  buttons until the FC arms; **A-** / **A+** change the text size. Live values change a card in its place: it does not
  move, a selection stays, a problem that is gone says `NOW OK` until the next run. If the run itself or a Fix fails,
  its full error is the first card. Before: a table whose text column was 33 px wide on a 1920 x 1165 screen (one line
  up to 1293 px tall), and errors cut to 80-400 characters.
- **Sizes**: drag the borders between the picture, the checks, the buttons and the messages. The window fits 1366 x 768
  (it needed 1414 x 1131 px before); on a low screen the button groups scroll.
- **Main view** (biggest area): belly camera by default. The other three views sit as tiles in the bottom
  dock: map, left IR, obstacles (polar bins + D430 depth). Click a tile, or press `1` belly, `2` map,
  `3` IR, `4` obstacles, to make it the main view. The main view's corner shows its fps and
  "stalls / 10 s" (pauses > 0.15 s between frames; 0.3 s until 2026-12-24).
- **Top bar**: `DISARMED` / `ARMED` / `IN FLIGHT`, flight mode, Autonomy chip (`RTH` / `MIS` / `AUTO RDY`),
  pre-flight verdict (click = checks tab), and on the right battery (`V` and `V/cell`), ESC temp chip (AM32 EDT
  drift-aware: shows `ESC 111C?` as `info` when `ESC_V` diverges from FC `bat_V`, red only on validated overheat),
  link + RTT, video fps (belly / IR), VIO source + quality + rate, RC, `REC`, Jetson temp.
- **Warnings** (centre top of the main view): `NO BATTERY`, `BATTERY LOW` (armed `< 3.70 V/cell` warn / `< 3.60 V/cell`
  fail; disarmed `< 3.85 / < 3.70 V/cell`), `ESC HOT` (only when `edt_suspect` is false), `JETSON CLOCK OFF` (`> 5 s`
  skew vs laptop), `RC LOST`, `VIO OFF`, `VIO LOST`, `NO OBSTACLE DATA`, `NO FC TELEMETRY`, `BELLY VIDEO LOST`,
  `JETSON NOT REACHABLE`, Jetson `>= 75 C`. Red when it matters for flying (armed), orange otherwise.
- **Autonomy (RTH / Mission) panel (2026-12-16)**: side-panel controls for `Start RTH`, `Cancel RTH/Mis`, `Load Mission`,
  `Start Mission`, `Pause`, and `Resume` (confirmation dialogs, disabled when `offboard_node` is offline, never arms the FC).
  `bench_ctl.py` exposes `"offboard"` (`.offboard.json`) and `"jetson_clock_s"` on `GET /flight` and proxies
  `POST /mission/{upload,start,pause,resume,cancel}`, `/rth/{start,cancel}`, and `/home/set` to local `offboard_node`
  (`http://127.0.0.1:14680`, HTTP 503 if offline). `Set home here` also syncs `POST /home/set`; while a mission or RTH runs the drone refuses and the `H` stays. Active mission waypoints
  render as a green dashed path with numbered circles on the map.
- **Attitude ball** (bottom dock): heading-up, horizon from roll / pitch, compass ring, obstacles closer than
  4 m as arcs (red < CP_DIST + 0.2 m, orange < max(1.5 m, CP_DIST + 0.6 m); default CP_DIST 1.2 m, synced from
  FC preflight checks), home direction `H` with a dashed line, heading on top.
- **Flight numbers**: `D` distance to home (m), `H` height over home (m, EKF), `H.S` / `V.S` (m/s),
  `AGL` PB04 (cm), nearest obstacle (cm and bearing), and what EKF2 fuses.

**Home point.** The EKF position (NED) when the FC arms = the take-off spot, spoken "Home point recorded"
and written to `console.jsonl` (`"home"`). Before arming it follows the drone on the ground (hollow `H`);
after landing it stays until the next arming. **Touchdown freeze** (2026-12-12): from touchdown (Land mode with
the rangefinder under 0.30 m, or the FC's ground contact / landed, after the drone was airborne) until it climbs
over 0.50 m again, the drone's map position, `D` and the track stop where it touched down, and `console.jsonl`
gets a `"touchdown"` record with the distance to home. Why: in `log145` the EKF slid 1.38 m on the floor after
touchdown (belly video 0.01 m), so `D` read 1.78 m where 0.74 m was the EKF's touchdown value. Started while already armed: the EKF origin. **Set home here**
moves it to the drone's position now. The map draws the home `H`, the dashed return line from the drone to
it with its length, the EKF track (blue) and the VIO / lidar reference (grey). PX4 has no home of its own
here (`home_position_invalid`: no GPS), so this is the console's, not the FC's: RTL does not use it.

**Video path.** `FrameSource` decodes in its own thread, scales the frame there to the size it is drawn at, and keeps
only the newest one; a new frame repaints only its own view (since 2026-12-24). `/flight` and `/status` answers also reach the
window newest-only (`Newest`). Replay of 30 s of flight `20261223_164353` offscreen at 1920 x 1165 with 30 fps belly (1280 x 720)
and 15 fps IR: a belly frame costs the GUI thread 1.8 ms median (was 9.1-9.6), a status poll 0.9 ms (was 8.8), and the
thread is busy 19-21 % of the time (was 63-65 %).
The old console queued every decoded frame to the GUI thread, which also
re-laid out the window at 10 Hz from the status labels and resized check-table rows: frames piled up and
played in bursts. Status labels now update at 4 Hz, live check rows at 2 Hz.
`bench_gui.video_pipe` dropped the RTP jitterbuffer (`JETSON_VIDEO_JITTER_MS=0`, set 60 for the old one):
with `drop-on-latency` it threw away packets arriving > 60 ms behind their RTP time, each break lasting
until the next I-frame (IR: 1 s). Bursty-sender test (15 fps, 120-260 ms holds every 0.5-1.1 s, 20 s each):
60 ms buffer 13.8 fps shown, longest gap 0.77 s; none 14.9 fps, longest gap 0.33 s. `avdec_h264
output-corrupt=false` skips patched frames (short freeze instead of grey smear).

**Depth was slow on the Jetson, not here** (2026-12-12, flight mode, dots on): `rs_ir_pub` published depth
at 15.0 Hz, `obstacle_px4` received 4.5 Hz (`depth_in_hz`), later 0 Hz, and the preview changed 4.5 times/s.
Cause: the kernel UDP receive buffer cap (212992 B) was smaller than one 614 KB depth frame. Fixed the same
day (docs/jetson.md "Software", `net.core.rmem_max` 8388608): depth in 15.0 Hz, processed 7.5 Hz
(`--depth-rate 10`), obstacles to PX4 8.5-9.0 Hz (was 6.0-7.5; lidar is 6.0 Hz).

## Order

The field has no cables: the Jetson is reached over the wfb-ng radio (10.5.0.2), or over Wi-Fi as the
fallback without the radio (docs/wfb-field.md, `real/laptop/jetson_link.py` picks cable > radio > Wi-Fi),
and the FC only through the Jetson's uXRCE-DDS link (TEL1). What needs the FC's USB is done on the bench first.

**Bench (FC USB-C into the laptop), once a day and after any change or crash:**
1. Battery in, transmitter on. **Run checks.** Over USB this also reads the parameters and saves the
   parameter lines to `data_bench/flight_sessions/last_fc_usb.json`, which the field checks repeat.
2. **Motor test (props OFF)**: each motor alone at 15 % for 2 s. On BDShot ESCs (all 4 motors reporting eRPM), pass
   requires accepted ACK + symmetric eRPM (`>= 500 rpm`, within `+-25 %` of median); unloaded `delta_a` is logged for
   reference only because Jetson Nano rail load swings (`2-6 A`) and uncalibrated `BAT1_A_PER_V` can make props-off
   `delta_a` negative (seen 2026-12-16: `M1 3600 rpm -4.52 A`, all 4 motors `3385-3600 rpm` `+-3.1 %`). On non-BDShot
   ESCs (no eRPM), pass falls back to `>= 0.08 A` current rise (`log67` motor 1 drew ~0 A at full command).
   Stale MAVLink packets are drained before each 1 s baseline.
3. **Apply profile** (Fix) if you want it; parameters can only change here.

**Field (no cables, drone on the ground):**
1. Opening `flight_console.py` automatically starts `DroneLink5G` (`real/laptop/wifi_ap.sh start` in the background) whenever the wfb-ng supervisor (`/run/wfb-gs/supervisor.pid`) is off and `DroneLink5G` is not already active on `wlp1s0` (you can also click **5 GHz Hotspot** or **Start radio link** manually). Click **Run checks**: link, Jetson (clock and scripts), FC USB parameter snapshot.
2. Pick **Map** (**`auto`** by default since 2026-12-16: automatically matches saved `*.npz` maps in `~/drone_ws/data`, extends the matched map online when visiting new areas, or falls back to building & saving `auto_map_<UTC>.npz` in a new room so the next flight recognizes it; `none` for fresh SelfMap only, or any specific `.npz` override) next to `lidar` / `dots` / `sup`, and click **Start VIO (flight)** (`vio_bench.sh --px4 --lidar --supervisor`). Keep the drone still until OpenVINS is initialised. Battery (`V`, `V/cell`, `A`, `%`), FC state / RC (`DISARMED`/`ARMED`, mode, PB04 height in `cm`, EKF2 `flow` / `EV pos` / `EV yaw`, supervisor source `lidar` / `lidar_r2` / `vio` / `holdover` / `hover_hold`, RC link), Auto-Map status (`mode: status active_map`, score, updates, plus topbar `MAP` chip), VIO -> FC, EKF, and Obstacles auto-update live at **5 Hz (`0.20 s`)** — and refresh the live rows in the check table in-place without resetting static USB parameter check rows.
3. **Start flight log** (bag on the Jetson, 600 s cap), fly, **Stop flight log**.
4. Back at the bench: **Copy rec (cable)**, **FC log (USB)**, and **Shutdown Jetson** (refuses while FC is armed; stops recording + VIO cleanly, syncs ext4, and powers off — 1-click if `NOPASSWD: /sbin/poweroff` is in `/etc/sudoers.d/`, else opens a terminal for Jetson sudo over the active link). The console log is already on the laptop.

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
| FC | `EKF2_EV_CTRL` with the velocity bit (4) | INFO (FAIL only if the EKF fuses EV velocity and the supervisor sends no belly velocity) | since 2026-12-12 the EV velocity is the belly camera's, guarded against the log67 resets (docs/vio-px4.md) |
| FC | Belly camera flow | OK sending / waiting for 0.3 m, INFO off, WARN tracker down or disagreeing | docs/vio-px4.md "Belly camera velocity" |
| FC | profile `real/params/kakuteh7_px4_smooth_move.params` | any value differs (WARN, Fix applies it) | log67 fixes, SITL-tested; applied 2026-12-03 18:42, not flown |
| FC | motor test | never / failed / > 12 h old | |
| FC over DDS (field) | link | no `vehicle_status` for > 3 s while VIO runs | the agent session or the FC is down |
| FC over DDS (field) | failsafe flags | any set except the ones normal here (no GCS, no GPS lock, no home, no mission, no offboard, `remote_id_unhealthy`); FAIL for motor/ESC/IMU/battery/RC loss | DDS gives no pre-arm text; these flags name the reason |
| FC over DDS (field) | ESCs (DDS) | `>= 90 C` WARN, `>= 100 C` FAIL (if `edt_suspect` false); INFO if missing or AM32 EDT ADC drift (`|ESC_V - FC_V| > 1.5 V` or `> 10 %`) | requires `uxrce_esc_status_v1.18.0.patch`; avoids false alarms on AM32 Issue #376 |
| Jetson (field) | Offboard / Autonomy | OK when ready, INFO when offline or waiting on preconditions, WARN on `FAULT` | reads `.offboard.json` via `/flight` |
| FC over USB (bench) | CPU / current scale warnings | WARN on `IMU_GYRO_DNF_EN=3 + IMU_GYRO_FFT_EN=1` (redundant FFT load) or `DSHOT_BIDIR_EDT=1 + BAT1_A_PER_V~19.8` | caught in `log13` (`72.2–79.1 %` CPU, `7.0 A` low current reading) |
| FC over DDS (field) | EKF2 | tilt not aligned or a baro/rangefinder/accel fault = FAIL; yaw not aligned or no VIO position = WARN | no compass: yaw aligns from VIO yaw (seen 2026-12-03 before VIO was fused) |
| FC over DDS (field) | parameters, kill switch | repeated from the last USB check (WARN if older than 48 h); kill switch INFO | DDS cannot read parameters or the kill switch |

**"dots" checkbox** (next to lidar): starts the D430 in `rs_ir_pub.py --alternate` (docs/jetson.md). On by
default everywhere since 2026-12-04 (clean-frame ROI AE capped at 14 ms + photometric log LUT, 15 Hz clean IR
and 15 Hz active dotted depth). Untick it (`--no-alternate`) for a passive-depth A/B or on USB 2.

## Logs

- `data_bench/flight_sessions/<YYYYMMDD_HHMMSS>/console.jsonl`: every check result, FC params read,
  action, and at 1 Hz the Jetson's `/flight` state (throttled from the 5 Hz UI poll so session files stay
  compact: VIO/supervisor quality, source, rate, lag, FC battery/ESC/mode/EKF/RC, EKF position/velocity,
  attitude, obstacle bins/rates/gaps, plus laptop-side `link` RTT, `video` fps/stalls, `jetson_clock_skew_s`,
  and active `warnings`). Lives on the laptop, so it survives a Jetson that dies in a crash.
  `motor_test_<time>.json`, `checks_<HHMMSS>.txt` (each check report) and `messages.log` (every line of the message
  pane, which itself keeps 1000) next to it. Post-flight summary: `python3 real/laptop/flight_report.py <log.ulg> --console <console.jsonl>`.
- Jetson bag `~/drone_ws/data/rec_<UTC>` in flight mode (`bench_ctl.py FLIGHT_TOPICS`, ~120 KB/s): FC IMU,
  `/camera/infra1/exposure`, `/ov_msckf/poseimu`, FC attitude / local position / odometry / status, what went
  to the FC (`/fmu/in/vehicle_visual_odometry`, `/fmu/in/obstacle_distance`) and `/scan`. Raw stereo IR images
  (9.2 MB/s) are OFF by default (tick **+IR** to include them): recording raw IR next to live VIO + obstacles
  caused 37 s SD writeback stalls (`obstacle_distance` gaps 1-2 s, 11x CollisionPrevention Hold) in `log85`.
- FC ULog on its SD card; **Download FC log** fetches every log over 1 MB that is not on the laptop yet.

## Jetson side

`bench_ctl.py` (port 8093, radio `10.5.0.2`, cable `192.168.55.1`, 5 GHz AP `10.42.0.x`, or Wi-Fi): `/status`
includes `"lidar_maps"` (`*.npz` in `~/drone_ws/data`); `/apply` takes `"mode": "flight"`, `"lidar"`,
`"supervisor"`, and optional `"lidar_map"`; `GET /flight` returns the state files `pos_supervisor.py` /
`vio_px4.py` and `obstacle_px4.py` write every **0.20 s (5 Hz)** in tmpfs RAM
(`/dev/shm/drone_vio/.vio_px4.json`, `/dev/shm/drone_vio/.obstacles.json`, with fallback to `/data/`,
2.0 s sliding-window rate/lag counters, and full 5 Hz `"fc"` DDS telemetry in both `pos_supervisor.py`
and `vio_px4.py`; moving these off `/data/` plus async CSV logging in `pos_supervisor.py` eliminated the
57 synchronous SD writeback stalls of up to 2.05 s seen in `rec_20261204_131232` / `log85` even when
`+IR` bag recording is on); `GET /checks` reads background-refreshed static subprocess checks (`lsusb`, D430 USB speed, `docker images`, `systemctl`) plus `D430 camera stream` rate/stalls, and reads at most 16 KB of `xrce_agent.log` (down from 2 MB); `GET /flight` and `GET /status` use non-blocking cache snapshots (~5-10 ms on localhost, zero subprocesses on the hot path). On the laptop, `preflight.py` warns if `gnome-control-center` is open on Wi-Fi (1-click `close_settings` fix), `bench_gui.py` `Link` reuses thread-local persistent `HTTP/1.1` Keep-Alive connections (`TCP_NODELAY`), `FlightPoller` polls `/flight` at 5 Hz (`0.20 s`), `/ir.jpg` fallback runs on a dedicated `IrPoller` thread suppressed whenever UDP `:5601` frames arrived within 2.5 s, and `FrameSource` decodes RTP H.264 on UDP `:5600` (Belly, `1200 kbit/s` on Wi-Fi) and `:5601` (IR) without a jitterbuffer (`sync=false`, see "Video path" above) with live `fps` and stall readout across radio, Wi-Fi, and cable. **Sync Jetson scripts** runs `real/jetson/sync.sh`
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
  6-15 Hz, processed 1.5-8.7 Hz with OpenVINS at load 4-7), not the 11-12 Hz of the laptop SITL. The
  varying depth-in rate was most likely the UDP buffer overflow fixed 2026-12-12.
- **Clock-jump gotcha (`belly-cam.service`, 2026-12-16)**: jumping the Jetson wall clock forward by days (e.g.
  `Dec 9 -> Dec 16` after an offline boot) can stall `belly-cam.service`'s `gst-launch-1.0` child (leaving the
  newest `~/drone_ws/data/belly/belly_*.mkv` stuck at `0 B`) while `systemctl` still reports `active (running)`.
  `bench_ctl.py` (`belly_mkv_health`) now checks the newest `.mkv` and raises a `WARN` if it stays at `0 B` for
  `>= 5 s` or stops growing for `>= 10 s`; restarting `belly-cam.service` (or killing its `gst-launch-1.0` child)
  recovers the stream immediately.
- New screen not yet used on the real link: the bursty test was offline (`video_ab`), the render test used the
  live Jetson state with local test video.

## Map lock, lidar odometry and RTH detail (2026-12-23)

- "Lidar map" row and MAP chip: green only for a confirmed lock on a hall map. Orange with "checking the match, wait" or "SMALL MAP: stay within 4 m" otherwise.
- Spoken in the air, once per flight and map: "Lidar map matched." or "Small map only. Stay close."
- Position source `lidar_odom` shows as LIDAR ODOM. It is a real position, but its error grows with distance.
- RTH line adds the next breadcrumb, detour points and "NO WAY n s". A mission refused because only lidar odometry is there is spoken as "V I O not ready".
- Pre-flight, since 2026-12-24: battery, EKF, rangefinder or failsafe data that never came or stopped for 5 s is FAIL (it stayed green), no heartbeat is FAIL, and so is more than 4.3 V per cell, on the console too: that is an empty
  4S pack read as 3S.
- Pre-flight "Hall map" (map swapped back 2026-12-23) fails if `hall_merged_20261220.npz` is missing, too old for Auto-Map's list of 5, or `hall_ba_20261222.npz` is still beside it; it warns if the copy is not the one with the take-off spot (2026-12-25). "Jetson scripts" now also compares
  `scan_loc.py`, `gauss_odom.py`, `nav_primitives.py`, `home_anchor.py` and `vio_bench.sh`.

## Clock and logs (2026-12-23)

The Jetson has no clock battery: each boot started at 2026-12-09 17:36, so on flight #14 it was 14 days behind and its bags, the console and the FC logs
had to be matched by hand. Now:

- **Jetson:** the console compares the clocks on every connect. When they differ by more than 2 s for 3 s, it runs `real/laptop/field_start.sh --clock`,
  which sets the clock and restarts VIO (keep the drone still). It never does this while the FC is armed, while a recording runs, or while VIO runs and
  the FC's state is unknown. At most one try a minute. The next boot starts from the last set time.
- **One time only:** `real/jetson/install_clock.sh` on the Jetson, with its password. It allows one root-owned program, `/usr/local/sbin/drone-set-clock`, which
  can only set a date between 2026-12-01 and 2036. `--undo` removes it. Without it the console says so once and flying still works.
- **FC:** takes its date from the Jetson (`UXRCE_DDS_SYNCC 1`, [kakute-h7.md](kakute-h7.md)).
- **FC logs:** `real/laptop/fc_logs.py` looks at the 8 newest boots and 8 newest days on the card, finds the download id of each file by its size, and skips
  what `data_bench/fclog/index.json` already has. It matches all logs of one boot to the armed times in `console.jsonl` with one clock offset. Checked on the
  15 flight logs of 2026-12-19..23: all matched (length alone put 2 of them on the wrong flight).
