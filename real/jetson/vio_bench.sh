#!/bin/bash
# Test-bench VIO on the Jetson: bench FC's IMU (ArduPilot, USB MAVLink) + D430 IR pair -> OpenVINS,
# all in the drone-ros:vio container. Run on the Jetson from ~/drone_ws (sync.sh --vio puts it there):
#   ./vio_bench.sh [--imu-rot fwd|back|left|right] [--rs "..."] [--record SECONDS]
#
# --imu-rot   where the FC's forward arrow points, seen from behind the camera (FC and camera
#             both level). Sets the camera-IMU rotation OpenVINS starts from; it refines it
#             online, but only by a few degrees, so a wrong quadrant makes it diverge.
# --rs "..."  extra rs_ir_pub.py options; default "--exposure 0" = auto exposure. At night under
#             room light the D430 IR is nearly black at the daylight 4 ms / gain 64 (mean 17 of
#             255, ~5 grey levels: OpenVINS tracks noise and never initialises, 2026-11-17); auto
#             went to 30 ms / gain 200 (mean 80). Long exposures blur fast motion: in daylight or
#             with more light try --rs "--exposure 8000 --gain 64".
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
ROT=right  # bench 2026-11-16: FC arrow points to the camera's right
REC=0
RS_ARGS="--exposure 0"
while [ $# -gt 0 ]; do
	case "$1" in
	--imu-rot) ROT=$2; shift 2 ;;
	--record) REC=$2; shift 2 ;;
	--rs) RS_ARGS=$2; shift 2 ;;
	*) echo "unknown option $1"; exit 1 ;;
	esac
done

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
	-e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" -e ROS_LOCALHOST_ONLY=1 -e ROT="$ROT" -e REC="$REC" -e RS_ARGS="$RS_ARGS" \
	drone-ros:vio bash -c '
set -e
python3 /scripts/rs_ir_pub.py --imu-rot "$ROT" --write-calib /config/kalibr_imucam_chain.yaml
python3 /scripts/fc_mavlink_imu.py --ros --quiet &
python3 /scripts/rs_ir_pub.py --no-reset $RS_ARGS &
python3 /scripts/vio_view.py &
trap "kill 0" EXIT
sleep 3
if [ "$REC" -gt 0 ]; then
	out=/data/rec_$(date +%Y%m%d_%H%M%S)
	echo "RECORDING $REC s to $out (no OpenVINS)"
	timeout -s INT "$REC" ros2 bag record -o "$out" /fmu_imu \
		/camera/infra1/image_rect_raw /camera/infra2/image_rect_raw > /dev/null 2>&1 || true
	cp /config/*.yaml "$out/"
	echo "RECORDING DONE: $out"
	exit 0
fi
# in a loop: vio_view.py kills the node when it diverges (see its --reset-speed), and a fresh one
# re-initialises once the bench is held still
while true; do
	ros2 run ov_msckf run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
		-p config_path:=/config/estimator_config.yaml -p verbosity:=INFO \
		-p use_stereo:=true -p max_cameras:=2 || true
	echo "OPENVINS EXITED - restarting (hold the bench still)"
	sleep 1
done
'
