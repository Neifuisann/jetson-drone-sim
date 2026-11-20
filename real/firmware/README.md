# Firmware: filtered FC IMU to the Jetson over uXRCE-DDS

OpenVINS on the flight controller's IMU needs PX4's **filtered** gyro and accel, not
`sensor_combined` (why, and the sim results: `docs/sim.md`, "Visual-inertial odometry"). The
drone's firmware (custom PX4 1.18 beta, branch `v3b-handoff`, board `MICOAIR_H743_V3DUAL`) has no
uXRCE-DDS client and no MAVLink message carries the filtered accel, so it has to be rebuilt.

That branch is not public: it is PX4 `main` at `6041c961dd61` (2026-09-03) plus the V3DUAL board
files and the `gripper_uart` module. Build from that tree, not from stock PX4, or the board
setup and the gripper are lost.

## 1. Patch and build (in the `v3b-handoff` tree)

```bash
git apply /path/to/jetson/real/firmware/uxrce-filtered-imu.patch
```

It adds `/fmu/out/vehicle_angular_velocity` and `/fmu/out/vehicle_acceleration` to
`src/modules/uxrce_dds_client/dds_topics.yaml`, each rate-limited to ~200 Hz. Checked to apply
on `6041c961dd61`; both messages are version 0 there and match the `px4_msgs` (release/1.17)
in the Jetson image, so the topic names have no `_v1` suffix and the image needs no rebuild.

Then make sure the board builds the client. In the V3DUAL board's `default.px4board`:

```
CONFIG_MODULES_UXRCE_DDS_CLIENT=y
```

(upstream MicoAir H743 boards have it; this build does not, its log has no `UXRCE_*` params).
Same rebuild, worth adding while at it (`docs/px4-drone.md`, "Later: firmware with a dynamic
notch"): `CONFIG_MODULES_GYRO_FFT=y`, and bidirectional DShot if the ESCs support it. The
dynamic notch also cleans the gyro VIO gets.

Build with the board's usual target, `make <vendor>_<model>_default`, and flash the `.px4` in
QGroundControl (Vehicle Setup > Firmware > Advanced > custom file). Check flash use in the build
output: the client is ~100-150 kB and the H743 has 2 MB.

## 2. Parameters

Load `real/params/uxrce_dds_telem2.params` and reboot. TELEM2 switches from MAVLink to DDS at
921600 baud. Anything on the Jetson that used MAVLink on TELEM2 moves to the FC's USB port
(`/dev/ttyACM0`), which still starts MAVLink by itself. Keep `imu_notch.params` loaded and
`IMU_ACCEL_CUTOFF` at 30 Hz or lower.

## 3. Jetson

From the laptop, `real/jetson/sync.sh` (copies `scripts/px4_imu_to_ros.py` to
`~/drone_ws/scripts`, mounted at `/scripts`). Then on the Jetson:

```bash
~/drone_ws/run.sh MicroXRCEAgent serial --dev /dev/ttyTHS1 -b 921600
```

and in a second shell:

```bash
docker exec -it drone-ros bash -c 'source /ws/install/setup.bash && python3 /scripts/px4_imu_to_ros.py'
```

No `--offset-from-clock`: with `UXRCE_DDS_SYNCT 1` the client already moves `timestamp_sample`
onto the Jetson's clock.

## 4. Checks before flying VIO

- PX4 console (MAVLink shell): `uxrce_dds_client status` shows a session and a time offset.
- `ros2 topic hz /fmu_imu` about 200 Hz. The converter logs `publishing /fmu_imu, N Hz` after
  10 s, or a warning naming the missing topic.
- Drone still, motors off: `/fmu_imu` z accel about +9.8 and gyro near zero. Armed on the bench
  or in hover, the accel should wobble by tenths of m/s2, not the 2-4 m/s2 of `sensor_combined`.
- The serial link has room for ~90 kB/s. The default topic list plus the IMU pair should fit,
  but if `/fmu_imu` runs well under 200 Hz, take unneeded topics out of `dds_topics.yaml`
  (e.g. `sensor_combined`, which VIO no longer uses).

Still to do for the real drone, separate from the firmware: a Kalibr camera-IMU calibration of
the D403L against the FC (`sim/openvins_fc/kalibr_imucam_chain.yaml` holds the sim's
transform), and an Allan-variance run of the FC IMU for the noise values.
