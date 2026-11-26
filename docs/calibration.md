# Calibration: D430 IR pair + bench FC IMU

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
   disable); `--stretch` when the target is dim (detector found 0 tags at 25..44 grey).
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
