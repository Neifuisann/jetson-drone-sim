# Wi-Fi link journal, December 2026

## 2026-12-09: the Jetson becomes the Wi-Fi access point

Why: with the laptop hotspot (DroneLink5G) the drone's network only existed while the laptop was on and in AP
mode. The user chose the Jetson as AP (its RTL8812EU has 2 external antennas on the drone).

- `iw list` on the Jetson: interface modes `managed`, `monitor` only. The svpcom/rtl8812eu Makefile has
  `CONFIG_AP_MODE = n`. Rebuilt in `~/drv/8812eu-ap` with `CONFIG_AP_MODE = y`: 6 min at `nice -n 19 make -j3`
  with live VIO running (load 13). Installed with `SRC=... install_8812eu.sh`; old tree kept.
- `wifi_mode.sh ap`: NetworkManager 1.10.6 + wpa_supplicant 2.6 AP, ch 149, came up first try:
  `type AP`, `width: 20 MHz`, `txpower 13.00 dBm`, wlan0 10.43.0.1/24. No hostapd on the Jetson (no internet).
- Laptop MT7922: `valid interface combinations` allow 2 managed + up to 2 channels, so `wifi_ap.sh dual` adds
  `wlp1s0d` and the laptop keeps Mikudayo (internet) on wlp1s0. Laptop got 10.43.0.114, MCS 15, -29 dBm.
- First ping: 0.82 / 33.1 / 194.8 ms (min/avg/max, 200 pings). Not the second interface: same with Mikudayo
  disconnected (43 ms avg) and with only wlp1s0 on the drone AP (38.8 ms avg). The Jetson's
  `all_sta_info` showed the laptop flipping to sleep (state 0x4005, sleepq_len 1) every few hundred ms.
  - Fix 1: mt76 debugfs `runtime-pm` and `deep-sleep` to 0 (now in `wifi_ap.sh dual-up`, run at boot). Helped,
    but spikes stayed (35 ms avg).
  - Fix 2: `iw event -t` showed a full 2.4/5/6 GHz scan every 15.0 s lasting 8.1 s, from an open
    `gnome-control-center`. Closed: 0.87 / 1.25 / 10.0 ms over 600 pings, 0 % loss.
- Throughput (ssh, 60 MB / 40 MB of zeros): 6.9 MB/s Jetson -> laptop, 11.1 MB/s laptop -> Jetson.
- Not done yet: power-cycle check (AP + VIO back at boot), range walk.

## 2026-12-09 (evening): dashboard stutter over Jetson AP and persistent VIO FAIL

Session: `data_bench/flight_sessions/20261209_164736/console.jsonl`, Jetson `vio_live.log`, `pos_supervisor_20261209_094415.csv`.

- **Stutter 1 — GNOME Settings scans both Wi-Fi interfaces back-to-back (>100 % duty cycle):** with dual Wi-Fi (`wlp1s0` + `wlp1s0d`), open `gnome-control-center wifi` triggered an 8.20 s 62-channel scan on `wlp1s0` followed 2 ms later by an 8.20 s scan on `wlp1s0d` = **16.4 s / 15 s**. Live `ping -i 0.2 10.43.0.1` + `iw event -t` (18 s, 90 pings): **1.1-2.2 ms avg (1.7-5.6 ms max)** between scans vs **24-80 ms avg / 113-204 ms max** during scans (`all_sta_info` showed `state=0x4005, sleepq_len=1` in 2 of 5 samples), dropping belly video from 30 to **16.6 fps**. Fix: `preflight.py` detects open `gnome-control-center` on Wi-Fi (`WARN` + `close_settings` fix), `flight_console.py` warns on the `Control link` line, and `bench_gui.py` raises `rtpjitterbuffer` `latency=30` -> `60 ms`.
- **Stutter 2 — `bench_ctl.py` synchronous subprocess stalls:** measured on Jetson localhost (`127.0.0.1:8093`), `GET /flight` took **5.3-5.9 ms** warm but **796-863 ms** every 10.0 s (`_static_info()` ran `lsusb`, `docker images`, `docker inspect`, `pgrep`, `systemctl` synchronously — causing 15 gaps of `1.4-2.5 s` at exact 10 s multiples in `console.jsonl` past `FlightPoller`'s 1.2 s timeout), and `GET /status` took **170.5-230.8 ms** on every 1 s poll (calling `docker inspect` + `pgrep`, which made the HUD display `wifi_ap, 248 ms` even at 1.4 ms ping). Fix: background `static_refresher()` every 3 s with non-blocking snapshots. After restart: localhost `/status` **8.5-9.4 ms**, `/flight` **5.0-10.9 ms** over 12 s with zero 10 s spikes.
- **Stutter 3 — `belly_cam.sh` bitrate override:** `/etc/default/wfb-link` sets `BELLY_KBPS=3000`, which overrode the intended `1200 kbit/s` Wi-Fi default. Fix: `belly_cam.sh` now uses `BELLY_KBPS_WIFI` (default `1200 kbit/s`) whenever `wfb-tun` is absent (verified live: `1280x720 @ 30 -> H.264 1200 kbit/s`).
- **VIO FAIL 1 — D430 USB 3 -> USB 2.1 fallback death spiral:** at `dmesg` `3062.7 s` (when the Jetson USB cable was unplugged), `usb 2-1.2` reset and logged `usb 2-1-port2: Cannot enable. Maybe the USB cable is bad?`, re-enumerating on **USB 2.1 (`1-2.2`, 480M)** on the same 480M hub as belly-cam + RTL8812EU. `rs_ir_pub.py` printed a warning but still ran 30 fps `--alternate` (`36.9 MB/s`), stalling **75 times** (`0.0-0.4 Hz`, 2047 drops, 6-22 s lag, OpenVINS segfault, `ir_tap 0.2 fps`, `pos_supervisor` `session 1 -> 29`, `q 1 defer`). Fix: `rs_ir_pub.py` now auto-falls back to passive **15 fps (`18.4 MB/s`)** on USB 2 (and restores 30 fps if USB 3 returns); `bench_ctl.py` `/checks` now checks D430 USB speed (`480M` -> `WARN`) and `D430 camera stream` rate/stalls. Verified live on USB 2.1: **15.0 Hz IR + 15.0 Hz depth, 0 drops, 0 stalls**, `Obstacles -> FC` back to **7.5-10.0 Hz** (depth on).
- **VIO FAIL 2 — false FAIL on ground ZUPT / low-feature standby:** `pos_supervisor.py` intentionally publishes `0.0 Hz` (`source="none"`) while still on the ground in OpenVINS ZUPT (`session 0`, `no vio`; lidar off `< 0.35 m` HAGL) or while `vio_q < 50`, which `bench_ctl.py` and `flight_console.py` marked red `FAIL` (`rate < 4 Hz`). Fix: `eval_vio_check()` in `bench_ctl.py` + `flight_console.py` marks healthy ground ZUPT `OK` and ground low-q standby `WARN`, while keeping `FAIL` for camera stall (`< 5 Hz`), dead OpenVINS, missing DDS/timesync, or airborne loss. Verified live (`data_bench/flight_sessions/20261209_170602`): **READY: 0 FAIL, 5 WARN**.
