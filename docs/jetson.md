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
- **`drone-ros:vio`**: the above + Ceres 2.0.0 (miniglog) + OpenVINS at the repo's pinned commit with
  the Jazzy header patch reversed (`real/jetson/Dockerfile.vio`). Build: `real/jetson/sync.sh --vio`
  (~45 min; apt inside the build needs internet, see systems.md).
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
  frame, clean tone-mapped IR pair 15 Hz to OpenVINS, depth from the dotted frames 15 Hz.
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

## FC link

- Bench: `fc_mavlink_imu.py` (stdlib only; pymavlink needs Python >= 3.8) plays GCS over USB MAVLink,
  asks for HIGHRES_IMU or RAW_IMU (`--source auto`; the F4 only has RAW_IMU) at 200 Hz, `--ros`
  publishes `/fmu_imu` in FLU. 400 Hz is refused at `SCHED_LOOP_RATE` 400.
- Drone (PX4): planned uXRCE-DDS on TELEM2 at 921600 for PX4's filtered IMU pair:
  [../real/firmware/README.md](../real/firmware/README.md). That UART collides with the lidar's pin 10.
