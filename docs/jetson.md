# Jetson Nano: setup, Docker images, Wi-Fi, RealSense

The companion computer. Access and networking: [systems.md](systems.md). VIO on it:
[bench-vio.md](bench-vio.md). Lidar: [lidar.md](lidar.md). Measurements behind the settings below:
[journal/2026-11_jetson-bench-vio.md](journal/2026-11_jetson-bench-vio.md).

## Software

- L4T R32.7.1 / JetPack 4.6.1 / Ubuntu 18.04, Python 3.6 on the host. It cannot move to 22.04, so
  ROS 2 Humble runs in Docker (Docker 20.10, default runtime `nvidia`, user in the `docker` group).
- **`drone-ros:humble`**: `dustynv/ros:humble-ros-base-l4t-r32.7.1` + Micro-XRCE-DDS-Agent v2.4.3 +
  `px4_msgs` release/1.17 (`real/jetson/Dockerfile`). Build: `real/jetson/sync.sh --build` (~1 h).
  RMW is CycloneDDS (the laptop sim is Jazzy: check DDS interop first if topics do not cross).
- **UDP receive buffer: `net.core.rmem_max = 8388608`** (`/etc/sysctl.d/60-dds-rmem.conf`, set 2026-12-12; one
  sudo line: `echo net.core.rmem_max=8388608 | sudo tee /etc/sysctl.d/60-dds-rmem.conf && sudo sysctl -p
  /etc/sysctl.d/60-dds-rmem.conf`). Cyclone sends over loopback UDP in 14.7 KB pieces: one 614 KB depth frame is
  42 datagrams, and the stock 212992 B cap overflowed whenever a reader was late. Flight mode, load 5.7-7.9:
  depth published 15 Hz, `obstacle_px4` got 4.5 Hz then 0 Hz, an idle test subscriber 9.5 Hz, UDP
  `RcvbufErrors` 80/s (obstacle_px4 51/s, OpenVINS 15/s). After the change and a VIO restart: depth in 15.0 Hz,
  processed 7.5 Hz (its `--depth-rate 10`), obstacles to PX4 8.5-9.0 Hz (was 6.0-7.5), `RcvbufErrors` +0 in 20 s.
  `vio_bench.sh` also asks Cyclone for up to 8 MB (`SocketReceiveBufferSize max`, soft). A new Jetson / reflashed
  SD card needs the sysctl again: check with `sysctl net.core.rmem_max`, or `grep ^Udp: /proc/net/snmp` twice
  (5th number = RcvbufErrors) while VIO runs.
- **`drone-ros:vio`**: the above + Ceres 2.0.0 (miniglog) + OpenVINS at the repo's pinned commit with
  the Jazzy header patch reversed (`real/jetson/Dockerfile.vio`). Build: `real/jetson/sync.sh --vio`
  (~45 min; apt inside the build needs internet, see systems.md).
- **`drone-ros:vio` with the FC's own px4_msgs** (2026-12-08): `real/jetson/px4_msgs_update.sh <PX4 tree>` builds
  the firmware tree's `msg/` + `msg/versioned/` + `srv/` as an overlay (`/px4msgs_ws`, `Dockerfile.px4msgs`) on
  `drone-ros:vio-base` (the plain OpenVINS image), rebuilds the C++ IMU bridge, and tags the result
  `drone-ros:vio-msgs-<hash>` and `drone-ros:vio` (~20-40 min, detached, log `~/drone_ws/px4_msgs_fw/build.log`).
  **Rerun it after every firmware flash** and after `sync.sh --vio`. `--status` shows what the image carries,
  `--rollback` goes back to `vio-base`. First run: PX4 `v1.18.0-12-g0cda9a8` (the 2026-12-08 flash,
  `~/src/px4_v118_test`): of the topics the Jetson uses, VehicleStatus, FailsafeFlags and EstimatorStatusFlags
  changed from release/1.17; odometry, IMU, attitude, local position and obstacle_distance did not.
- `real/jetson/sync.sh` (no flag) only copies files: run it after editing anything in `real/jetson/`
  or `real/openvins_bench/`. It does not copy `real/laptop/`.
- `~/drone_ws/run.sh [cmd]`: the `drone-ros:humble` container (host network, privileged, `/dev`,
  `/scripts`, `/data`). VIO uses its own `docker run` inside `vio_bench.sh`.
- pyrealsense2 / librealsense 2.55.1 are a host build (`~/rs-build`), mounted into the containers.
- rclpy on Humble: `Image.data = bytes` is slow (2 Hz per-element check); publish `array('B')`.

## Running things detached over SSH

- `setsid -f` does nothing on 18.04. Use `(setsid sh -c "cmd > log 2>&1" </dev/null >/dev/null 2>&1 &)`.
- Containers that should outlive the cable or SSH session: start them that way and set
  `ROS_LOCALHOST_ONLY=1` if all nodes are in the container (Cyclone otherwise binds to whichever
  interface it saw first, e.g. the USB link, and fails when it goes away).
- Tools that read a tty under `timeout` (e.g. `ros2 bag record`) need `< /dev/null`, or they stop
  on SIGTTIN when started from `ssh -t`.

## RealSense D430

- **Now on USB 3** (2026-12-03: `lsusb -t` 5000M, rs_ir_pub "on USB 3.2"). The notes below are from when it was
  on USB 2. `rs_ir_pub.py --alternate` is **default on** (whenever depth is on, across `rs_ir_pub.py`,
  `vio_bench.sh`, `bench_ctl.py`, `flight_console.py`, `preflight.py`, `bench_gui.py`, `record_loop.sh`, and
  `record_calib.sh`; pass `--no-alternate` or untick "dots" for passive 15 fps): 30 fps, projector on every other
  frame, clean tone-mapped IR pair 15 Hz to OpenVINS, depth from the dotted frames 15 Hz. If the D430 drops to
  USB 2 (480M), `rs_ir_pub.py` auto-falls back to passive 15 fps (18.4 MB/s, 0 stalls) and restores 30 fps if USB 3 returns.
  - **2026-12-04 firmware finding & fix**: live probes on fw `5.17.0.10` (`rs_alt_ae_probe.py`) proved that
    `emitter_on_off=1` **freezes** the camera's hardware AE permanently at its startup value (live setpoint/limit
    writes do nothing; live `laser_power` writes silently kill `emitter_on_off` and put dots on every frame).
    Old `--alt-ae camera` at 6 ms starved clean frames in `log82` (`q >= 50` 33.3 %, 0.0 % in turns).
  - **Defaults since 2026-12-04**: `--alt-ae own` (clean-frame ROI metering `y 25-87.5 %, x 10-90 %`, capped at
    `--alt-exp-max 14000` us, gain base `16`, wide `0.55-1.8x` deadband) + per-frame photometric Log LUT
    (`--tone-map`, `0.42 ms/pair` = `0.6 %` of a Nano core; cancels hardware AE steps from `actual_exposure x gain`
    metadata; `vio_bench.sh` passes `--raw` to `ir_tap.py` to avoid double CLAHE). Each hardware exposure change uses
    the clean-write sequence `off -> emitter_enabled=0 -> exp/gain -> emitter_enabled=1 -> on` (`~265 ms`; 10/10 stress
    writes on fw `5.17.0.10`: 0 dot leaks, 0 stuck alternations, 0 frame drops). Live on the Nano in `drone-ros:vio`
    (2026-12-04): settled in 1 write (`12.4 ms / gain 248`), 15.0 / 15.0 Hz, 80 % depth fill vs 36 % passive, 0 drops,
    tone-mapped `p05/p50/p95 = 48 / 93 / 134` (86 DN spread), `rs_ir_pub.py` 24.5 % of a core. Not yet checked: a
    walked loop or flight with the new defaults.
- Which frame is clean comes from the camera's own label once it has proved right; the fill of the picture no longer overrules it (2026-12-24: 22 swaps in 5 of 18 flight-session logs had sent dotted pictures to OpenVINS for up to 45 s).
  If the IR stops while depth goes on, the camera is reopened after 3 s and 30 pictures without IR. Neither has run on the real D430 yet: check `data/vio_live.log` at the first start after a sync.
- Was on **USB 2 on purpose** (USB 3 not trusted under vibration). All four USB-A ports share one
  480 Mbit hub with the Wi-Fi card and the FC. Budget: 640x480 @ 15 fps IR pair + passive depth =
  18.4 MB/s, clean next to ~19 MB/s of Wi-Fi; the bus fails between ~37 and ~43 MB/s total and the
  camera loses, not Wi-Fi. Projector alternation needs 30 fps and does not fit (only 480x270 would).
- `real/jetson/rs_ir_pub.py`: IR pair (+ depth) to ROS, projector off, its own exposure controller
  (default) or fixed exposure/gain, frames stamped at mid-exposure from the per-frame metadata
  (actual_exposure, gain_level: supported on fw 5.17 with the V4L2 backend); each exposure/gain write
  blocks ~65-75 ms, so a thread does them; resets the
  camera on start (needed after the depth supervisor), recovers from stalls (reopen -> hardware
  reset -> retry) and re-applies projector/exposure every 2 s (librealsense's silent reconnect
  brings the camera back with the projector on and auto exposure).
- Checks: `rs_usb_check.py` (frame-counter gaps, stalls, `--alternate`),
  `realsense_ir_check.py --reset --width 640 --height 480 --fps 15 --exposures ... --gains ...`
  (exposure/gain sweep: mean grey, SNR, blur; saves frames). Both on the host, camera must be free.
- Boot depth supervisor `~/ps4cam-drone-depth/realsense_start.py` (cron @reboot, not in this repo)
  owns the camera after boot: `kill $(cat ~/.cache/ps4cam/startup.lock)` stops it until reboot
  (`vio_bench.sh` does this). The `jetson-camera` skill views its preview.

## Wi-Fi

The radio is the **RTL8812EU** (0bda:a81a, the same card wfb-ng will use), driver svpcom
`rtl8812eu` built on the Jetson (`~/drv/8812eu`, ~15 min) and installed by
`real/jetson/install_8812eu.sh`.

- `sudo bash ~/drone_ws/scripts/wifi_mode.sh wifi|wfb|status` switches jobs (reloads the module;
  wfb power options are load-time). 5 GHz only in practice; 80 MHz is fine (13.6 MB/s sustained).
- `wifi-watchdog.service` (`wifi_watchdog.sh`): reconnects when NetworkManager 1.10 gives up
  ("no-secrets" after a timeout), reloads/replugs a hung card, re-applies the cap. Logs:
  `journalctl -u wifi-watchdog`.
- **Cap** `wifi_cap.sh` (out 64 / in 40 Mbit/s, HTB + iptables hashlimit; this kernel has no ingress
  qdisc) keeps camera + Wi-Fi under the USB 2 limit. `sudo wifi_cap.sh off` for big copies on the
  ground; better: copy over the USB cable.
- Saved networks: `B4-520 5G` (lab), `Mikudayo` (user's phone hotspot, 5 GHz), `B4-520`.
- Older dongle RTL8821CU (`install_8821cu.sh`, `setup_wifi_dongle.sh`): morrownr driver, must run at
  40 MHz (80 MHz stalls uploads). Kept for reference.
- **wfb-ng** (2026-11-21): `wfb-link.service` puts the card in monitor mode at boot and carries the belly
  camera + an IP tunnel (Jetson 10.5.0.2) to the laptop's RTL8812EU: [wfb-field.md](wfb-field.md).
  While it runs there is no Wi-Fi client; `wifi_mode.sh wifi` switches back until the next boot.

## Boot and power loss (no UPS)

Measured 2026-12-08 (L4T R32.7.1, one 58 GB ext4 root on `mmcblk0p1`, Docker overlay2 in `/var/lib/docker`):

- Boot: `systemd-analyze` 2.3 s kernel + 11.4 s userspace = **13.7 s** to multi-user (bootloader not counted).
  Critical chain: `docker.service` 7.5 s, then `bench-ctl.service` at 11.3 s. Already multi-user (no desktop);
  apt timers, whoopsie, ModemManager, packagekit and gpsd masked earlier; `/` is `noatime`; zram swap only.
- **VIO at boot**: `vio-autostart.service` runs `real/jetson/vio_autostart.py`, which waits for the D430 and
  `bench_ctl.py`, lets the cron `@reboot` depth supervisor start (up to 40 s of uptime) and then POSTs `/apply`
  to bench_ctl (default flight mode, lidar, pos_supervisor, and the lidar map a person last picked, kept in
  `data/.lidar_map_pick` by bench_ctl on every `/apply` that is not the autostart's own, if its file is still in
  `~/drone_ws/data`; until 2026-12-08 it started with no map, which left the 19:27 flight on VIO alone, and the
  first fix read `.vio_args.json`, which the mapless boot start had already overwritten with no map; override in
  `~/drone_ws/vio_autostart.json` with the `/apply` keys). After a crash (seen gone 3 times in a row, about 4 s; no answer from Docker does not count) it re-applies the last settings (`data/.vio_args.json`), backoff
  30 / 60 / 120 s. It never starts a second VIO: it only acts when the `drone-ros-vio` container is not running.
  - Off without sudo: `touch ~/drone_ws/NO_AUTOSTART`. The boot depth supervisor (cron `@reboot`) now runs only
    when that file exists (old crontab: `~/drone_ws/crontab_backup_20261208.txt`). **Stop VIO** in the GUI/console writes
    `/run/lock/vio_user_stop`: VIO then stays off until Start VIO or a reboot.
  - Before `./vio_bench.sh --record N` or a camera check by hand: Stop VIO first (the container name and the
    camera are taken).
  - `field_start.sh` sets the Jetson clock around a running VIO (stop, set, re-apply the same settings) only
    when the FC reports disarmed; otherwise it warns and leaves the clock.
  - `vio_bench.sh` removes a dead `drone-ros-vio` container record before `docker run` (a power cut can leave one).
- **Boot to VIO ready, 2026-12-08** (`vio_start_timing.py`, uptime = from kernel start; bootloader not measured,
  no serial console): multi-user 12.7 s, autostart `/apply` 14.6 s, container 18.1 s, FC DDS topics 25.7 s,
  camera frames 27.2 s, OpenVINS initialised 32.5 s (before these changes: first VIO 47.6 s). On a restart
  (container start = 0): FC topics +8.7 s, OpenVINS initialised +11.7 s. "Ready" = OpenVINS initialised + FC data:
  a still drone gets no VIO poses (zero-velocity update) until it moves or spins up.
  What made it faster: FC link started before the camera; no separate factory-calibration camera pass with
  Kalibr; ROS env cached per image (`data/.ros_env_<id>`, -3.7 s); OpenVINS binary run directly (-1.5 s); no
  camera reset on a fresh boot; the uXRCE agent at `chrt -f 50`. **PX4 creates no DDS topic before 500
  timesync replies under 10 ms each** (`uxrce_dds_client.cpp`, `Timesync.hpp`): a normal-priority agent next to
  the starting camera and nodes took 46 s for that, real-time 6 s (the floor: 500 x ~12 ms).
  **Under 20 s from power-on is not reachable with Docker**: kernel + userspace to Docker ready is ~13.5 s
  (dockerd, a 92 MB binary, prints its first line 4.4 s after systemd starts it), the camera's first frames
  come ~9 s after the container starts (Python imports + librealsense on a cold SD card), and PX4 timesync
  needs >= 6 s. The remaining big lever is starting the same image without dockerd (systemd-nspawn on an
  exported rootfs, untested).
- `real/jetson/harden_boot.sh [--dry-run|--undo]` (sudo, backups and a change record in `/var/backups/harden_boot/`):
  disables rsyslog (it wrote `/var/log/syslog` 27 MB + `kern.log` to the SD card) and nvweston, pins journald to RAM
  (`Storage=volatile`, 50 MB), checks multi-user + `noatime`, installs and enables `vio-autostart.service`.
- **No boot fsck on this L4T**: NVIDIA's `/boot/initrd` mounts `/` read-write itself and has no `e2fsck`, so
  `systemd-fsck-root` is skipped and `fsck.repair=yes` would do nothing. ext4's journal (`data=ordered`) keeps the
  file system consistent after a cut; files written in the last ~5 s (commit interval) can be lost or empty.
  Live flight state already goes to `/dev/shm` (docs/gotchas.md).
- **Recordings and power cuts** (no UPS since 2026-12-09: the Jetson runs from a TPS54560 buck, so a battery
  unplug cuts it): `bench_ctl.py` records with `--storage-preset-profile resilient` (SQLite WAL, synchronous
  NORMAL: a cut leaves a readable `.db3`) and a 1 MiB write cache for flight bags (20 MiB with images) instead of
  the 100 MiB default, so a cut loses seconds. `meta.json`, `marks.csv` and the config yamls go into the bag folder
  as soon as the bag has data and again on every mark (stop = "unfinished: power cut or crash before Stop"),
  each fsync'ed and renamed. At the next bench_ctl start, once the VIO container is up, a folder with a `.db3`
  but no `metadata.yaml` has its SQLite WAL checkpointed into the `.db3`, gets `ros2 bag reindex` in a scratch
  folder holding only the `.db3` (Humble's reindex tries every file in the folder and fails on our yamls), and its
  `meta.json` stop becomes "power cut or crash (metadata rebuilt ...)". Tested 2026-12-09: recorder killed with
  SIGKILL 9 s after it started writing, 10.5 s of data back after the repair (`ros2 bag info` on the laptop reads it). Stop also kills a
  `ros2 bag record` left running when its `timeout` wrapper died (it kept recording with no limit in that test).
  The sidecar writes use a plain `docker exec ... python3` (~0.5 s): through `/ros_entrypoint.sh` each took ~10 s
  under OpenVINS and a 20 s recording stopped at 49 s.
- `/checks` "SD card file system" reads `/sys/fs/ext4/mmcblk0p1/errors_count` (0 on 2026-12-09): the only sign
  of ext4 damage, since nothing fscks the root at boot.
- **Read-only root (overlayroot), not done**: the package exists (0.40ubuntu1.1) but works through
  initramfs-tools hooks, and extlinux boots NVIDIA's own initrd (`/boot/initrd`), not
  `/boot/initrd.img-4.9.253-tegra`. It would need extlinux pointed at a rebuilt initramfs-tools initrd (untested
  on this board; a bad initrd needs the serial console or a reflash), plus a writable ext4 for Docker (overlay2 cannot
  sit on an overlay root) and for `~/drone_ws/data`: a second SD partition (shrinking `/` offline) or a USB drive.

## CPU budget with the flight stack running

### Nano camera CUDA setup (2026-12-20)

The drone uses CUDA for stereo tone mapping only. The other nodes retain their CPU
backend. The camera runs at nice −3 with CUDA. The host monitors read Docker status
over its local socket and USB IDs from sysfs, with command-line fallbacks.
See the [disarmed recordings](journal/2026-12-20_long-horizon-rd.md#camera-cuda-and-cpu-load).

After `real/jetson/sync.sh`, build on the Nano in a separate directory so the
other nodes will not select CUDA automatically. Run from `~/drone_ws` while disarmed.

```bash
mkdir -p gpu/ir &&
make -B -C gpu CUDA_ARCH=sm_53 CUDA_LIB=ir/new.so cuda &&
mv gpu/ir/new.so gpu/ir/libdrone_gpu_cuda.so &&
echo 1 > data/.ir_cuda
```

Apply the existing settings with the drone still and disarmed. Look for
`IR backend: cuda_sm53` in `data/vio_live.log`. To return to CPU, write
`echo 0 > data/.ir_cuda` and Apply again.

The Nano's systemd unit raises the GPU minimum to 460.8 MHz before VIO autostart.
It leaves a higher minimum alone and keeps the governor and maximum unchanged.
Sync stages the unit. Install once from the laptop or repeat after changing it.

```bash
ssh -t jetson 'sudo install -m 0644 ~/drone_ws/scripts/drone-gpu-clock.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now drone-gpu-clock.service'
ssh jetson 'systemctl is-active drone-gpu-clock.service && cat /sys/class/devfreq/57000000.gpu/min_freq'
```

To remove the boot setting, disable the unit with `sudo systemctl disable --now drone-gpu-clock.service`
on the Nano. The current minimum remains until reboot.

### Cheaper data path (2026-12-30, on the laptop only: not on the Jetson, not flown)

Measurements and what did not work: [journal/2026-12-30_cpu-budget.md](journal/2026-12-30_cpu-budget.md).

| Change | Way back |
|---|---|
| `pos_supervisor`, `obstacle_px4`, `offboard_node`, `vio_view` run on `px4_cdr.LeanLoop` (plain timers) instead of rclpy's executor | `--poll-hz 0` (first three nodes); `vio_view` has none |
| `rs_ir_pub.py` sends `/camera/infra1\|2/half` (320x240) and `/camera/depth/small` (160x120). The 640x480 topics are sent only while something listens (recorder, `depth_capture.py`, `rl_shadow.py`) | `vio_bench.sh --full-pics` |
| OpenVINS gets the 320x240 pictures with `downsample_cameras: false`. It halved the 640x480 ones itself before, with the same result | `vio_bench.sh --full-pics` |
| `belly_flow.py` tracks at half size when the floor allows it | `--scale 1` |
| Flight bags without pictures no longer hold `/fmu_imu` (49 % of all messages) | record with pictures |
| `sync.sh` builds the C++ kernels (`gpu/build_native.sh`) and installs them only when `gpu/selftest.py` finds the same results as NumPy | `touch ~/drone_ws/scripts/gpu/.no_native`, then run `build_native.sh` |

Check on the Nano after the sync: `python3 ~/drone_ws/scripts/vio_cpu.py --seconds 60` disarmed with the stack initialised, once as is and
once with `--full-pics`.

### Earlier CPU measurements

Measured 2026-12-12 on the bench (drone disarmed, OpenVINS initialised, lidar, belly flow on, laptop console open
over the Jetson's Wi-Fi AP), % of one core over 60 s with `/proc/<pid>/stat`; the Nano has 400 %:

| Process | % of a core |
|---|---|
| `rs_ir_pub.py` (D430 30 fps alternate, tone map, publish) | 82 |
| OpenVINS `run_subscribe_msckf` | 35 |
| `belly_flow.py` (nice 5, takes what is left) | 27-35 |
| `pos_supervisor.py` | 24-26 (55 before polling) |
| `obstacle_px4.py` | 22 (30 before polling) |
| `gst-launch` belly camera (HW decode/encode, MJPEG recording) | 18 |
| `vio_view.py` | 17-27 (36-40 before) |
| MicroXRCEAgent / `bench_ctl.py` / `px4_imu_to_ros` / `ydlidar_s2.py` / IR encoder / `ir_tap.py` | 12 / 10 / 8 / 8 / 7 / 6 |
| **Total** | **~290** (348 before, same scene) |

- **rclpy's executor costs 1.82 ms of CPU per delivered message on the Nano**, before the callback runs, even with
  `raw=True` and an early return. High-rate topics (PX4 attitude / local position at 50 Hz each) go through
  `px4_cdr.PolledSubs`: subscriptions on a node no executor waits on, drained by one timer (`--poll-hz 25` in
  `pos_supervisor.py` and `obstacle_px4.py`). Bench test: the same 2 topics cost 17.2 % via callbacks, 6.9 % drained
  at 25 Hz, 3.4 % at 10 Hz, no message lost.
- **The load average stays at 7-9 with 20-40 % idle**: every camera frame wakes the publisher, OpenVINS, the
  viewers and the DDS receive threads at once (28-44 k context switches/s, 0 threads in I/O wait). Judge health by
  the consumers keeping up (VIO 14.4 of 15 Hz, `pos_supervisor` "lag med 0 ms", belly flow 14.9 fps), not by the
  load number.
- The console's IR picture without H.264 video (`bench_gui.py` -> `bench_ctl.py /ir.jpg`, 1 Hz) is the plain left
  IR image; OpenVINS draws its 1.8 MB track images only while a browser keeps `vio_view`'s stream open > 4 s.

### Disarmed 30 Hz trial

The flight default remains 15 Hz clean IR plus 15 Hz active depth. After syncing, add
`--clean30` to a disarmed `vio_bench.sh` run for 30 Hz passive IR, at most 15 Hz passive ASIC
depth and a 32 Hz OpenVINS tracking limit in the runtime YAML. This overrides `--rs`, caps
exposure at 14 ms and falls back to passive 15 Hz on USB 2. Use only one camera owner.
With the stack initialised, run `python3 ~/drone_ws/scripts/vio_cpu.py --seconds 60` on the
Jetson host to measure CPU over the next minute. Add `--profile-ir` to both runs to log
median and p95 wall times in ms every 5 s. Service includes tone mapping and publishing,
excluding queue wait. Passive depth publishes in that worker, active depth on the capture
thread. These are elapsed times for completed items, so check the overrun counter too.
On the Nano, the 30 Hz passive trial delivered 23.6–24.0 Hz in two stationary
60 s runs. With `--clean30-lut-only`, the same trial skipped post-LUT CLAHE
and delivered 28.8–29.0 Hz. With both profiles fixed at 12 ms exposure and
gain 85, delivered IR was 22.8 Hz with CLAHE and 27.1 Hz without it. The
stationary box measurements favoured different profiles for latency and
coverage. Keep 15 Hz alternating IR and active depth for flight until the
passive profiles have moving tracking and broader depth evidence. See the
[Nano bench measurements](journal/2026-12_sensor-fusion.md#2026-12-14-nano-bench-and-first-map-warmup).

For a fixed-target check with the updated scripts, let the disarmed stack
initialise with lidar and obstacles enabled. On the Nano host run the following
while it is already running. The example expects a target at 2.0 m filling
columns 30–49 and rows 36–47 in the 80×60 depth preview. Adjust these to
the measured target. Keep the same scene, distance, light and rectangle in
both modes and repeat each twice.

```bash
docker exec drone-ros-vio bash -c 'source /opt/ros/humble/setup.bash && python3 /scripts/vio_depth_check.py --stationary --seconds 60 --roi 30 36 50 48 --target-m 2.0 --tolerance-m 0.15'
```

The monitor reads the existing obstacle preview and small ROS messages.
It opens no camera and sends no flight commands. It counts each preview
stamp once. A 25 mm depth bin is represented by its midpoint. Zero bins and
clipped bins are excluded from target matches. A complete image with the
wrong distance can have 0% holes and 0% matches. Check target_pct_p05,
frames_without_target and the preview silence together. Preview age includes
the JSON writer and reader intervals. The IR proxy counts exposure messages
sent after the stereo image writes. Pose age includes clock conversion and
scheduling. Lidar age includes scan acquisition. None measures FC receipt.
Exit 2 indicates incomplete stream evidence or invalid arguments. Exit 0
does not certify performance. Check state_errors and the sample counts.
With `--stationary`, IR, lidar and preview samples are required and poses are
reported when available. Omit it for a motion run to require pose samples.
A moving target outside the rectangle invalidates the fixed-distance coverage comparison.

See the [timing and comparison plan](journal/2026-12_sensor-fusion.md#2026-12-13---d430-rate-fc-sample-time-and-continuous-xy-during-losses).

## FC link

- Bench: `fc_mavlink_imu.py` (stdlib only; pymavlink needs Python >= 3.8) plays GCS over USB MAVLink,
  asks for HIGHRES_IMU or RAW_IMU (`--source auto`; the F4 only has RAW_IMU) at 200 Hz, `--ros`
  publishes `/fmu_imu` in FLU. 400 Hz is refused at `SCHED_LOOP_RATE` 400.
- Drone (PX4): planned uXRCE-DDS on TELEM2 at 921600 for PX4's filtered IMU pair:
  [../real/firmware/README.md](../real/firmware/README.md). That UART collides with the lidar's pin 10.
