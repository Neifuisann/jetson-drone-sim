#!/bin/bash
# Test-bench VIO on the Jetson: bench FC's IMU (ArduPilot, USB MAVLink) + D430 IR pair -> OpenVINS,
# all in the drone-ros:vio container. Run on the Jetson from ~/drone_ws (sync.sh --vio puts it there):
#   ./vio_bench.sh [--calib kalibr|factory] [--imu-rot ...] [--timeshift S] [--rs "..."] [--record SECONDS] [--to-fc]
#                  [--view "..."]
#
# --to-fc     the drone (MicoAir743v2 on the Jetson's USB, 2026-11-20; docs/vio-flow-fusion.md): also
#             feed the FC. fc_mavlink_imu.py becomes the MAVLink router (UDP 14600, on all
#             interfaces so a GCS on the laptop can connect over Wi-Fi) and records the FC's
#             DataFlash log to data/fclog/ (SD card dead); vio_mavlink.py sends the VIO pose as
#             ODOMETRY with a quality score (CSV in data/vio_fc/); depth_obstacle.py sends the depth
#             as OBSTACLE_DISTANCE (not with --rs "--no-depth"). FC side: real/params/ap_vio_flow.param.
#             Implies --calib factory --imu-rot fwd unless given: the Kalibr file is the bench's
#             (Omnibus F4 Pro, camera on top), not the drone's. Re-run Kalibr on the drone.
# --calib     kalibr (default): camera intrinsics + distortion and the camera-IMU rotation AND
#             translation from Kalibr, 2026-11-20 (openvins_bench/imucam_kalibr_20261120.yaml; fx ~394
#             where the factory says 385). 640x480 only. Replays: bounded on the recent recordings,
#             in-place run ended 0.07 m from the start vs 0.29 m with factory (docs/calibration.md).
#             factory: the D430's factory intrinsics (no distortion) + --imu-rot rotation + zero
#             translation, written by rs_ir_pub.py. Do not mix the two (Kalibr's intrinsics with the
#             old rotation replayed worse than either).
# --imu-rot   (factory only) bench (default): the camera-IMU rotation measured on 2026-11-18 (rs_ir_pub.py
#             ROTATIONS_FLU, from cam_imu_check.py --solve-rotation). Or, for a new mounting,
#             where the FC's forward arrow points, seen from behind the camera (FC and camera
#             both level). Sets the camera-IMU rotation OpenVINS starts from; it refines it
#             online, but only by a few degrees, so a wrong quadrant makes it diverge.
# --timeshift camera-IMU time offset, s (t_imu = t_cam + shift). Default: from the --exposure in --rs,
#             0.0148 - E/2 (the D430 stamps at the end of the exposure; 15 fps on USB 2, 2026-11-20:
#             Kalibr +13.8 ms and targetless +13.3/13.4 ms at 3000 us, +3.4 ms at 20000 us), so 0.0108 at
#             the default 8000 us. Auto exposure (--exposure 0) or no --exposure: 0.0133. OpenVINS uses it
#             fixed (calib_cam_timeoffset false). Re-measure (docs/calibration.md) after changing the FC, its filters or
#             the IMU message.
# --rs "..."  extra rs_ir_pub.py options; default fixed "--exposure 8000 --gain 160" (2026-11-20, school
#             work area, big dim room): 3000 us there gave mean grey 24, KLT kept a median of 78 corners
#             while walking and VIO climbed ~2.5 m per loop; 8000 us: mean 61, a closed 56 m walking loop
#             ended 0.6-0.9 m from the start (docs/bench-vio.md). Blur ~1.4 px at walking
#             turn rates. For bright places (daylit hall, sun through windows: 3000 us gave mean 69 on
#             2026-11-18) use --rs "--exposure 3000 --gain 160" and check for clipping
#             (realsense_ir_check.py). Auto exposure changes brightness under the tracker and the offset.
#             The camera runs 640x480 @ 15 fps native, IR pair + depth (/camera/depth/image_rect_raw),
#             sized for USB 2 next to Wi-Fi (docs/jetson.md); --rs "--no-depth" for IR only.
# --view "..." extra vio_view.py options. bench_ctl.py (field walks, docs/wfb-field.md) passes
#             "--reset-dist 0": the default restarts OpenVINS 30 m from the start.
# --record N  record-only: FC IMU + IR pair for N seconds to ~/drone_ws/data/rec_<time> (plus the
#             camera file), no OpenVINS; replay it offline. ~9 MB/s (two 640x480 streams at
#             15 Hz): an open-ended bag next to live OpenVINS wrote 5 GB in 10 min and stalled the
#             Jetson (SSH and Wi-Fi unresponsive, 2026-11-17), hence the fixed length.
#
# Keep the bench still for the first ~2 s (OpenVINS initialises from stillness), then move it.
# Output (namespace /ov_msckf): odomimu, poseimu, pathimu, trackhist (image with tracks).
# Browser view (camera + tracked features + path): on the laptop
#   ssh -N -L 8091:localhost:8091 jetson-wifi    then open http://localhost:8091
# Or the raw pose from a second shell:
#   docker exec -it drone-ros-vio bash -c 'ros2 topic echo /ov_msckf/odomimu --field pose.pose.position'
set -e
cd "$(dirname "$0")"
ROT=bench  # measured 2026-11-18; the FC arrow points to the camera's right (4 deg off nominal)
CALIB=kalibr
TIMESHIFT=
REC=0
RS_ARGS="--exposure 8000 --gain 160"
TOFC=0
VIEW_ARGS=
CALIB_SET=0
ROT_SET=0
while [ $# -gt 0 ]; do
	case "$1" in
	--calib) CALIB=$2; CALIB_SET=1; shift 2 ;;
	--imu-rot) ROT=$2; ROT_SET=1; shift 2 ;;
	--to-fc) TOFC=1; shift ;;
	--timeshift) TIMESHIFT=$2; shift 2 ;;
	--record) REC=$2; shift 2 ;;
	--rs) RS_ARGS=$2; shift 2 ;;
	--view) VIEW_ARGS=$2; shift 2 ;;
	*) echo "unknown option $1"; exit 1 ;;
	esac
done
if [ "$TOFC" = 1 ]; then
	[ "$CALIB_SET" = 1 ] || CALIB=factory
	[ "$ROT_SET" = 1 ] || ROT=fwd
fi
KALIBR_FILE=imucam_kalibr_20261120.yaml
case "$CALIB" in
kalibr)
	[ -f "openvins_bench/$KALIBR_FILE" ] || { echo "missing openvins_bench/$KALIBR_FILE (sync.sh)"; exit 1; }
	case " $RS_ARGS " in *" --width "*|*" --height "*) echo "--calib kalibr is for 640x480 only"; exit 1 ;; esac
	;;
factory) ;;
*) echo "--calib kalibr|factory"; exit 1 ;;
esac
if [ -z "$TIMESHIFT" ]; then
	# offset from the exposure: 14.8 ms - E/2 (docs/calibration.md)
	EXP=$(echo " $RS_ARGS " | sed -n 's/.* --exposure \([0-9.]*\) .*/\1/p')
	if [ -n "$EXP" ] && [ "${EXP%.*}" -gt 0 ] 2>/dev/null; then
		TIMESHIFT=$(awk -v e="$EXP" 'BEGIN { printf "%.4f", 0.0148 - e * 1e-6 / 2 }')
	else
		TIMESHIFT=0.0133
	fi
fi

# The boot depth supervisor (~/ps4cam-drone-depth) owns the camera: stop it until next reboot.
if [ -f ~/.cache/ps4cam/startup.lock ]; then kill "$(cat ~/.cache/ps4cam/startup.lock)" 2>/dev/null || true; fi
pkill -f "ps4cam-drone-depth/realsense_depth" 2>/dev/null || true

RS_LIB=$HOME/rs-build/librealsense/build/Release        # host librealsense 2.55.1 (pyrealsense2 rpath)
RS_PY=$HOME/.local/lib/python3.6/site-packages/pyrealsense2
mkdir -p data
# ROS_LOCALHOST_ONLY: all nodes run in this container (the laptop only sees the HTTP viewer), so keep
# DDS on lo. Otherwise Cyclone binds to one network interface at start; on 2026-11-17 it picked the
# USB-cable link (l4tbr0), the cable was unplugged mid-run, every IMU/image message then failed to
# send ("ddsi_udp_conn_write ... failed"), OpenVINS starved for 80 s and its position jumped to km.
TTY=; [ -t 0 ] && TTY=-it   # interactive when run from a terminal, plain when logged/backgrounded
exec docker run $TTY --init --rm --name drone-ros-vio \
	--network host --ipc host --privileged -v /dev:/dev \
	-v "$RS_LIB:$RS_LIB:ro" -v "$RS_PY:/opt/rs/pyrealsense2:ro" -e PYTHONPATH=/opt/rs \
	-v "$PWD/scripts:/scripts" -v "$PWD/openvins_bench:/config" -v "$PWD/data:/data" \
	-e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" -e ROS_LOCALHOST_ONLY=1 -e ROT="$ROT" -e TIMESHIFT="$TIMESHIFT" -e REC="$REC" -e RS_ARGS="$RS_ARGS" -e VIEW_ARGS="$VIEW_ARGS" \
	-e CALIB="$CALIB" -e KALIBR_FILE="$KALIBR_FILE" -e TOFC="$TOFC" \
	drone-ros:vio bash -c '
set -e
# always: resets the camera and checks it; writes the factory calibration file
python3 /scripts/rs_ir_pub.py --imu-rot "$ROT" --timeshift "$TIMESHIFT" --write-calib /config/kalibr_imucam_chain.yaml
if [ "$CALIB" = kalibr ]; then
	sed "s/^  timeshift_cam_imu: .*/  timeshift_cam_imu: $TIMESHIFT/" "/config/$KALIBR_FILE" > /config/kalibr_imucam_chain.yaml
	echo "calibration: Kalibr ($KALIBR_FILE), timeshift $TIMESHIFT s"
else
	echo "calibration: factory, --imu-rot $ROT, timeshift $TIMESHIFT s"
fi
if [ "$TOFC" = 1 ]; then
	python3 /scripts/fc_mavlink_imu.py --ros --quiet --udp 14600 --udp-bind 0.0.0.0 --dflog /data/fclog &
else
	python3 /scripts/fc_mavlink_imu.py --ros --quiet &
fi
python3 /scripts/rs_ir_pub.py --no-reset $RS_ARGS &
python3 /scripts/vio_view.py $VIEW_ARGS &
python3 /scripts/ir_tap.py &   # live IR to the hardware encoder in bench_ctl.py, then the laptop (docs/wfb-field.md)
if [ "$TOFC" = 1 ] && [ "$REC" -eq 0 ]; then
	python3 /scripts/vio_mavlink.py --log /data/vio_fc &
	case " $RS_ARGS " in *" --no-depth "*) ;; *) python3 /scripts/depth_obstacle.py & ;; esac
fi
trap "kill 0" EXIT
sleep 3
if [ "$REC" -gt 0 ]; then
	out=/data/rec_$(date +%Y%m%d_%H%M%S)
	echo "RECORDING $REC s to $out (no OpenVINS)"
	# < /dev/null: timeout puts the recorder in a background process group; from a terminal
	# (ssh -t) it touched the tty, got SIGTTIN and sat stopped, writing nothing (2026-11-20).
	timeout -s INT "$REC" ros2 bag record -o "$out" /fmu_imu \
		/camera/infra1/image_rect_raw /camera/infra2/image_rect_raw < /dev/null > /dev/null 2>&1 || true
	cp /config/*.yaml "$out/"
	echo "RECORDING DONE: $out"
	exit 0
fi
# bench: ZUPT whenever still (estimator_config.yaml). Drone (--to-fc): only at the start, as in the sim:
# hovering can pass the disparity-only ZUPT test while drifting. Same directory, so the
# kalibr_*.yaml files next to it are found.
OVCFG=/config/estimator_config.yaml
if [ "$TOFC" = 1 ]; then
	sed "s/^zupt_only_at_beginning: false/zupt_only_at_beginning: true/" /config/estimator_config.yaml > /config/estimator_config_fc.yaml
	OVCFG=/config/estimator_config_fc.yaml
fi
# in a loop: vio_view.py kills the node when it diverges (see its --reset-speed), and a fresh one
# re-initialises once the bench is held still
while true; do
	ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
		-p config_path:="$OVCFG" -p verbosity:=INFO \
		-p use_stereo:=true -p max_cameras:=2 || true
	echo "OPENVINS EXITED - restarting (hold the bench still)"
	sleep 1
done
'
