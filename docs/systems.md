# Systems: what each machine is, how to reach it, what runs where

Seven pieces of hardware show up in this project. Check which one you are talking to before
changing anything: two of them are MicoAir flight controllers on different firmware, plus a Kakute H7.

| Name in these docs | Hardware | Firmware / OS | Reach it |
|---|---|---|---|
| **laptop** | this machine, repo at `~/Desktop/jetson` | Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, Docker | local |
| **Jetson** | original Jetson Nano 4 GB (Maxwell), A02 carrier | L4T R32.7.1 / Ubuntu 18.04, Python 3.6; ROS 2 Humble **only in Docker** | `ssh jetson` (USB cable) or Wi-Fi, below |
| **bench** | Jetson + RealSense D430 on top + Omnibus F4 Pro FC on USB, two bucks on a board. Not a drone | FC: ArduPilot 4.8.0 (MPU6000) | FC = `/dev/serial/by-id/usb-ArduPilot_omnibusf4pro_*` on the Jetson |
| **ArduPilot drone** | MicoAir743v2 + MicoAir MTF-01P (flow + rangefinder) on UART1 | ArduCopter 4.8.0 at `2959cdfa` + our patch, no baro | USB `/dev/serial/by-id/usb-ArduPilot_MicoAir743v2_*` on the laptop; [ardupilot-drone.md](ardupilot-drone.md) |
| **Kakute H7** | Holybro Kakute H7 v1.5 (second-hand) on the T810 quad, FC in use since 2026-11-23; PB04 flow + rangefinder on USART6, ELRS on UART4, GPS on TEL3, uXRCE-DDS to the Jetson on TEL1 | PX4 v1.18.0 + our port patches since 2026-12-08 (PX4 v1.17.0 from 2026-11-25, ArduCopter 4.7.3 before); ArduPilot bootloader kept | USB `/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00` (laptop or Jetson); [kakute-h7.md](kakute-h7.md), [../real/firmware/px4_kakuteh7/README.md](../real/firmware/px4_kakuteh7/README.md) |
| **PX4 drone** | MicoAir H743 V3DUAL (BMI088 + ICM-42688-P), dual GPS, flow + rangefinder | custom PX4 1.18 beta, branch `v3b-handoff` (not public, not on the laptop) | logs only: `~/Documents/log_bay`; [px4-drone.md](px4-drone.md) |
| **Pi** | Raspberry Pi 5 + Camera Module 3 on the drone | Debian 13 | `ssh duonganthinh@10.42.0.27` (Ethernet cable); [../real/camera/README.md](../real/camera/README.md) |

The simulator (PX4 v1.17.0 SITL) models the PX4 drone's and the Kakute drone's sensors: [sim.md](sim.md).
The Kakute's own firmware is v1.18.0; the SITL tree has not moved to v1.18 ([px4-v1.18-migration.md](px4-v1.18-migration.md)).

## Access and permissions

- **sudo needs a password on the laptop, the Jetson and the Pi.** An agent cannot type it: give
  the user a one-line command to run (over `ssh -t` for the Jetson) and wait.
- **Jetson over the USB cable**: `ssh jetson` = 192.168.55.1 (laptop side `enx7e76ff4e7d42`,
  192.168.55.100). Fast (~36 MB/s): use it for copying recordings.
- **Jetson's own Wi-Fi AP** (default since 2026-12-09, [wfb-field.md](wfb-field.md)): the Jetson hosts
  `DroneJetson5G` (5 GHz ch 149) at the fixed address **10.43.0.1**; the laptop joins with
  `real/laptop/wifi_ap.sh join` (gets 10.43.0.x, keeps no default route there, so no internet on Wi-Fi
  while joined: `wifi_ap.sh leave` gives it back). Then `ssh -o HostName=10.43.0.1 -o HostKeyAlias=192.168.55.1 jetson`.
  Back to client mode: `ssh -t jetson "sudo bash ~/drone_ws/scripts/wifi_mode.sh wifi"`.
- **Jetson over Wi-Fi as a client** (before 2026-12-09): works only when the laptop is on the same network (lab `B4-520 5G`, or the
  user's phone hotspot `Mikudayo`, 5 GHz). The Jetson's Wi-Fi IP changes per network; ask it over
  the cable (`ssh jetson ip -4 -o addr show wlan0`) and cache it in `~/.cache/bench-vio/wifi_ip`.
  Then: `ssh -o HostName=<ip> -o HostKeyAlias=neifui-desktop.local jetson-wifi`.
  **Do not trust `jetson-wifi` / `neifui-desktop.local` (mDNS) while the cable is in**: the Jetson
  announces that name on the cable too, so it resolves to 192.168.55.1 and dies when the cable is
  pulled. Wi-Fi is capped at ~7-13 MB/s (`wifi_cap.sh`).
- **The Jetson has no internet of its own.** For apt/pip/docker pulls share the laptop's: laptop
  `ip_forward` + iptables MASQUERADE, Jetson `ip route add default via 192.168.55.100` and
  `nameserver 8.8.8.8` (needs sudo on both, not persistent). Or put the Jetson on Wi-Fi.
- **Pi**: Ethernet cable 10.42.0.27 (Wi-Fi 192.168.0.27 is weak). No passwordless sudo.
- **Laptop Docker**: user is in the `docker` group. Image `kalibr` (Kalibr, ROS Noetic) is built here.
- **Jetson over wfb-ng** (since 2026-11-21, [wfb-field.md](wfb-field.md)): the Jetson's RTL8812EU is the
  same radio as its Wi-Fi AP, so wfb-ng runs only after a switch to wfb mode
  (`ssh -t jetson "sudo bash ~/drone_ws/scripts/wifi_mode.sh wfb"`, which also enables `wfb-link.service`; from
  2026-11-21 to 2026-12-09 it ran from boot). Laptop end: `sudo real/laptop/wfb_gs.sh start`, then the
  tunnel reaches the Jetson at 10.5.0.2: `ssh -o HostName=10.5.0.2 -o HostKeyAlias=neifui-desktop.local jetson`.
- **Laptop radios**: `wlp1s0` (built-in Wi-Fi) and a USB RTL8812EU (`wlxfc23cd178638`), the wfb-ng ground radio.

## What runs where

| Where | What | Source in the repo |
|---|---|---|
| laptop | simulator, OpenVINS replays (Jazzy `ros2_ws`), Kalibr (Docker), analysis | `scripts/`, `sim/`, `real/laptop/`, `real/kalibr/` |
| laptop -> Jetson | `real/jetson/sync.sh` copies the Jetson-side files to `~/drone_ws` (flattened: Python tools go to `~/drone_ws/scripts/`) and builds images (`--build`, `--vio`) | `real/jetson/` |
| Jetson host | Wi-Fi drivers/scripts, `wifi-watchdog.service`, pyrealsense2 (host build `~/rs-build`), boot depth supervisor `~/ps4cam-drone-depth` (not in this repo) | `real/jetson/install_*.sh`, `wifi_*.sh` |
| Jetson container | ROS 2 Humble nodes: FC IMU, RealSense publisher, OpenVINS, lidar, viewers | `real/jetson/*.py`, `vio_bench.sh`, `run.sh` |
| Pi | camera stream service | `real/camera/` |

Jetson file layout (`~/drone_ws`): `vio_bench.sh`, `run.sh`, `replay_jetson.sh`, `scripts/`
(mounted at `/scripts` in containers), `openvins_bench/` (`/config`), `data/` (`/data`;
recordings `data/rec_<UTC time>/`, root-owned because the container writes them).

## Logs and data

**Every flight and its files: [flights.md](flights.md)** (`python3 real/laptop/flight_catalog.py --show <flight>` for full paths). In `data_bench/` (laptop, git-ignored):

| Folder | What |
|---|---|
| `flight_sessions/<laptop time>/` | one console session: `console.jsonl`, in `jetson/` the bags and logs copied from the Jetson, `report_<log>.txt`. `_empty/` = sessions with nothing in them |
| `fclog/fc_<date>/` | FC logs `<folder>_<file>.ulg`; `fclog/index.json` = what `fc_logs.py` has fetched |
| `map_ba_<date>/` | hall maps solved from many flights: `truth/` reference tracks, `loo*/` maps without one flight |
| `rec_<Jetson time>/` | bench recordings (ROS 2 bags, `/fmu_imu` + IR pair, 9 MB/s). Tests read several of them: `grep -rn rec_ real/laptop/test_*.py` before moving one |
| `bench_2026-11/` | old tuning output (`opt_*`, `cfg_A`-`F`, `replay_*.log`) |
| `jetson_backup/` | holds `wifi.env`: never upload |

- The Jetson names bags by its own clock (UTC). Until 2026-12-23 that clock restarted at 2026-12-09 17:36 on most boots, so `rec_20261209_*` can be any later day.
- `~/Documents/log_bay`: PX4 drone flight logs, and `kakute_<date>/` = copies of Kakute logs, most also in `data_bench/fclog`. `3/log/` = SD card, board V3DUAL (Nov 12-15 2026);
  `3/LOG V3A/log/` = older board (Nov 3-6); `2/log100.ulg` = high-rate raw-gyro log (Nov 16);
  `3/log/sess014/` = Nov 15 flight (raw 8.4 kHz gyro). Summarise any log with `python3 scripts/flight_summary.py <ulg>`.
- `logs/` (laptop, git-ignored): sim build/run logs and sensor snapshots.
