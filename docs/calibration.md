# Calibration: D430 IR pair + FC IMU (bench and drone)

What is calibrated, the numbers in use, and how to redo it. Details and the runs behind it:
[journal/2026-11_jetson-bench-vio.md](journal/2026-11_jetson-bench-vio.md) (sections from Nov 18 on).

## In use

| Item | Value | Source |
|---|---|---|
| Intrinsics, cam0 / cam1 (640x480, radtan) | fx/fy 393.9/393.4, 394.6/394.1 (factory says 385: **+2.3 %**), k1 ~0.05 | Kalibr, Nov 20 night, `real/kalibr/results_20261120/k1-*` |
| Stereo baseline | 50.1 mm (factory 49.9) | Kalibr |
| Camera-IMU rotation + translation | IMU at (87 right, 60 down, 6 forward) mm in the left-IR frame; rotation 4.4 deg from the old targetless one | Kalibr |
| Time shift (t_imu = t_cam + shift) | **14.8 ms** for every exposure since 2026-11-21 (`rs_ir_pub.py` stamps the middle of the exposure). Older recordings are stamped at the exposure end (frame_timestamp - sensor_timestamp = E/2 in the metadata): **14.8 ms - exposure/2**, i.e. 13.3-13.8 ms at 3000 us, 10.8 ms at 8000 us, 3.4 ms at 20000 us | Kalibr +13.8 / +13.5 ms, targetless +13.3 / +13.4 ms (end-of-exposure stamps) |
| OpenVINS file | `real/openvins_bench/imucam_kalibr_20261120.yaml`; `vio_bench.sh` fills in the time shift | |

**Drone** (Kakute H7, `vio_bench.sh --px4`), Kalibr 2026-12-02 on `rec_20261202_115024`
(`real/kalibr/work/drone1c-*`, OpenVINS file `real/openvins_bench/imucam_kalibr_drone_20261202.yaml`):

| Item | Value | Check |
|---|---|---|
| Intrinsics, cam0 / cam1 | fx/fy 372.9/372.9, 374.4/374.4 (factory 385: **-3.1 %**; the bench Kalibr gave 394), k1 -0.025/-0.028 | reprojection 0.57 / 0.58 px |
| Stereo baseline | 48.8 mm (factory 49.9) | |
| Camera-IMU | camera 8.6 deg down from the FC (design 12); left IR camera 71 mm forward, 15 mm left, 19 mm below the FC IMU | gyro-only solve (`cam_imu_check.py --solve-rotation`): 12.0 deg on the Kalibr recording, 7.2 deg on the loop: does not pin the pitch |
| Time shift | **9.8 ms** | targetless 9.3 ms (Kalibr rec), 11.1 / 10.8 ms (loop). **In flight 19.5-23.7 ms**: PX4's clock sync falls behind; 12.0-13.3 ms with `ClockTrim` in `px4_imu_to_ros.cpp` (2026-12-30, not on the Jetson, [journal](journal/2026-12-30_vio-first.md)) |
| IMU noise | `real/kalibr/imu_kakute.yaml` (from the loop's still start) | gyro residual 0.94 mrad/s, accel 0.05 m/s2 |

Replays of the loop `rec_20261202_111348`, 4 runs each: Kalibr xy 0.18-0.46 m (median 0.44), z <0.1 m,
yaw ~3 deg; factory + `fwd_down12` xy 0.25-0.63 m (median 0.57), z 0.21-0.23 m, yaw -0.2 to +9.5 deg;
factory intrinsics + Kalibr extrinsics (2 runs) 0.56-0.68 m, no better. As on the bench: whole set or
nothing. The loop stayed within 1.5 m of the mark, so scale is not checked (VIO path 26-28 m with Kalibr,
29 m with factory).

Use the Kalibr set whole or not at all: its intrinsics with the old extrinsics replayed worse than
either. Re-measure after changing the FC, its filters (`INS_*_FILTER`), the IMU message, the camera
mounting, or the resolution.

## Kalibr (target-based)

Image `kalibr` (ROS Noetic, `real/kalibr/Dockerfile`, built on the laptop). `real/kalibr/kalibr.sh`
runs it with `real/kalibr/work/` (git-ignored) mounted at `/data`; paths are relative to `work/`.

1. **Target**: `real/kalibr/aprilgrid_6x4_33mm_A4.pdf`, laser-printed (toner is black in IR; an LCD
   is invisible to the IR cameras). The user's print came out at 91 %: tags measure **30.0 mm**,
   `tagSize: 0.030` in `aprilgrid.yaml`. **Tape it flat to something stiff**: a creased print gave
   fx 403 and a residual ridge down its middle (Nov 20 school run, `results_20261120/school/`).
2. **Record** on the Jetson: `./vio_bench.sh --record 90` with the target 0.4-1 m away: 3 s still,
   then both cameras on the target from many angles (up to ~45 deg), near and far, all image
   corners, all 3 rotation and translation axes, not too fast. Copy over the cable to `data_bench/`.
3. **Convert and run** (laptop, Jazzy sourced for step a):
   ```bash
   python3 real/kalibr/rec_to_kalibr.py data_bench/rec_<t> real/kalibr/work/<name> --skip 3 [--stretch]
   real/kalibr/kalibr.sh rosrun kalibr kalibr_bagcreater --folder <name> --output-bag <name>.bag
   printf '385\n385\n' | real/kalibr/kalibr.sh rosrun kalibr kalibr_calibrate_cameras --bag <name>.bag \
       --target aprilgrid.yaml --models pinhole-radtan pinhole-radtan \
       --topics /cam0/image_raw /cam1/image_raw --dont-show-report
   real/kalibr/kalibr.sh rosrun kalibr kalibr_calibrate_imu_camera --bag <name>.bag \
       --target aprilgrid.yaml --cam <name>-camchain.yaml --imu imu_fc.yaml --dont-show-report
   ```
   Gotchas: keep `rosrun kalibr` (bare names are not on PATH); the `printf` answers cam1's focal
   prompt (its auto-init fails); time calibration is on by default (`--no-time-calibration` to
   disable); `--stretch` when the target is dim (detector found 0 tags at 25..44 grey); `--clahe 4`
   when it is dark and uneven (drone 2026-12-02: grey ~48 at 12 ms / gain 248, 0 corners without it).
   Drone: `real/laptop/record_calib.sh --vio "--px4"` (spoken cues, the whole drone moved, props off),
   target `aprilgrid_32mm.yaml` (A4 print measured 32 mm), IMU `imu_kakute.yaml`.
4. **Check**: reprojection rms ~0.3 px and baseline ~50 mm are good. Per-corner residuals on a
   flat target are uniform; a ridge means a bent target. Compare with the previous results.
5. **Use**: write a new `real/openvins_bench/imucam_kalibr_<date>.yaml` (copy the header of the
   current one; OpenVINS needs `%YAML:1.0`, topics `/camera/infra1|2/image_rect_raw`), point
   `KALIBR_FILE` in `vio_bench.sh` at it, replay a loop to compare before switching.

## VIO scored against the target

An AprilGrid recording is also ground truth (camera pose per frame from PnP):

```bash
real/kalibr/kalibr.sh bash -c 'source /catkin_ws/devel/setup.bash; cd /data; python3 export_corners.py <name>'
real/laptop/replay_laptop.sh data_bench/rec_<t> <cfg dir> <out> 41
python3 real/kalibr/ov_vs_target.py real/kalibr/work/<name>/corners_cam0.csv \
    real/kalibr/results_20261120/k1-camchain.yaml <cfg dir> <out>/est.txt
```

Prints ATE (rigid alignment), scale (similarity alignment) and rotation rms. Near-target motion is
easy for VIO, so it ranks calibrations (factory vs Kalibr, wrong extrinsics -> scale 0.97) but not
estimator settings; use a closed walking loop for those ([bench-vio.md](bench-vio.md)).

## Targetless check (no print needed)

`python3 real/laptop/cam_imu_check.py data_bench/rec_<t> [--solve-rotation] [--plot out.png]`
(Jazzy sourced) on any recording that starts still and then rotates: camera rotation from KLT vs
gyro gives the time shift (agrees with Kalibr to 0.5 ms), per-axis camera/gyro scale (a focal
error shows on x/y only) and, with enough rotation on all axes, the camera-IMU rotation. Needs
light: at mean grey 18 the result scattered by 7 ms.
