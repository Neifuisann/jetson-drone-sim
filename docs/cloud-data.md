# Recordings and flight logs on another machine

The data is git-ignored and too big for git: about 20 GB on 2026-12-13, mostly bags and video (`data_bench/` 15 GB,
`logs/` sim ulogs 2.1 GB, real flight logs `~/Documents/log_bay` 2.6 GB). GitHub rejects files
over 100 MB and pushes over 2 GB, so it lives as assets of the release `data-bench` on
`origin` (public). Each entry is one `.tar.zst`, split into `.partNN` pieces of 1900 MB when
larger; `SHA256SUMS` lists every asset.

**The repo is public since 2026-12-13**, so the release is too: anyone can download it. Which flight a log or bag belongs to: [flights.md](flights.md).

What is up (2026-12-13): 25 assets, 785 MB compressed. Videos (mkv, mp4, webm) are always left out.

| Asset | What |
|---|---|
| `fclog` | 33 real Kakute flight ulogs, log67-log148 |
| `log_bay` | every `*.ulg` of `~/Documents/log_bay` (MicoAir + Kakute, Nov 2026), no SD card image |
| `flight_20261212_1831`, `flight_20261212_2000`, `flight_20261212_jetson` | 2026-12-12 flights: Jetson bags, supervisor / lidar CSVs, belly flow npz |
| `flight_sessions` | flight console session logs (jsonl) |
| `crash_20261209_1740` | crash CSVs + log |
| `belly`, `belly_vel_check`, `yaw_study` | belly-cam flow tracks (npz) and the yaw-spin study |
| `rec_20261205_091851` to `rec_20261211_130008` (7 bags, 27-101 MB) | bench / flight recordings of IMU + IR pair |
| `jetson_20261205_091851`, `vio_px4`, `sim_tko_20261212`, `sim_lidar`, `cfg_drone_20261202` | Jetson run CSVs, VIO-PX4 SITL CSVs, take-off sim ulogs, lidar sim maps, drone OpenVINS configs |
| `flight_map_20261211_log140.npz`, `hall_flight_map_2026120{4,5}*.npz` | lidar maps |

Left on the laptop: the 2026-12-02 and 2026-12-04 bench bags (122 MB to 5 GB), `opt_*` and
`runs_drone_*` tuning output, `bench_2026-11/` (old `replay_*.log`, `cfg_A`-`cfg_F`, `opt_*`), `logs/` (sim, regenerable) and
`jetson_backup` (it holds `wifi.env`: never upload it). Upload one with
`scripts/data_upload.sh <entry>` when a cloud task needs it.

## On the cloud machine

Needs `zstd` and `curl` + `python3` (or a signed-in `gh`). The repo is public, so no token is needed.

```bash
scripts/data_fetch.sh --list                              # what is there, sizes
scripts/data_fetch.sh fclog log_bay                       # real flight ulogs -> data_bench/fclog, ./log_bay
scripts/data_fetch.sh flight_20261212_2000 crash_20261209_1740
scripts/data_fetch.sh --all                               # everything on the release
```

`data_bench/<entry>` unpacks into `data_bench/`, `logs` into `logs/`, `log_bay` into `./log_bay`
(on the laptop it is `~/Documents/log_bay`; pass that path where a doc names it). Fetch only what
the task needs: the bags are 27-101 MB each.

## On the laptop, after new recordings

```bash
scripts/data_upload.sh --flights          # fclog + log_bay ulogs (re-run after new flights: see below)
scripts/data_upload.sh flight_20261214_x  # one data_bench entry
scripts/data_upload.sh --useful           # the list in the script
```

It skips assets already uploaded, so re-run it after an interruption. An entry whose upload broke
half way through its parts is also skipped: delete its parts on the release page first. It stages
one entry at a time in `/tmp` (the laptop disk had 17 GB free on 2026-12-13). A changed entry keeps
its old asset: delete the asset on the release, then upload again.
