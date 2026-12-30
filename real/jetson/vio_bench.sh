#!/bin/bash
# Test-bench VIO on the Jetson: bench FC's IMU (ArduPilot, USB MAVLink) + D430 IR pair -> OpenVINS,
# all in the drone-ros:vio container. Run on the Jetson from ~/drone_ws (sync.sh --vio puts it there):
#   ./vio_bench.sh [--calib kalibr|factory] [--imu-rot ...] [--timeshift S] [--rs "..."] [--record SECONDS] [--lidar] [--to-fc]
#                  [--view "..."] [--px4 [--px4-dev DEV] [--obstacles] [--lidar-map FILE]]
#
# --px4       the Kakute H7 drone on PX4 v1.17 (docs/vio-px4.md): the FC's IMU and state arrive over
#             uXRCE-DDS from TEL1 (T1/R1) through a USB-TTL adapter on the Jetson (2026-12-02; the
#             Kakute's USB-C stays free for the laptop). MicroXRCEAgent runs here (log data/xrce_agent.log),
#             px4_imu_to_ros.py turns the filtered gyro + accel into /fmu_imu, vio_px4.py sends OpenVINS's
#             pose to /fmu/in/vehicle_visual_odometry (CSV in data/vio_px4/) and the FC state to
#             /ov_msckf/init_state, which OpenVINS (drone-ros:vio with sim/patches/openvins-init-state.patch)
#             uses to restart in the air. FC side: UXRCE_DDS_CFG 101,
#             SER_TEL1_BAUD 921600 (real/params/kakuteh7_px4_uxrce_tel1.params), EKF2_EV_* last
#             (docs/vio-px4.md). Implies --calib kalibr with the drone's own Kalibr file
#             (openvins_bench/imucam_kalibr_drone_20261202.yaml) and --timeshift 0.0098 unless given:
#             on loop rec_20261202_111348 it drifted xy 0.18-0.46 m / z <0.1 m / yaw ~3 deg in 4 runs
#             vs 0.25-0.63 m / z 0.21 m / yaw -0.2..+9.5 deg with factory + fwd_down12 (docs/calibration.md).
#             --calib factory gives the factory intrinsics + --imu-rot (default fwd_down12).
#             CYCLONEDDS_URI raises MaxAutoParticipantIndex to 32 for every run: with
#             ROS_LOCALHOST_ONLY Cyclone discovers by unicast over participant indices 0-9 only, so
#             the 11th DDS participant on the Jetson fails ("Failed to find a free participant
#             index"); --px4 --lidar --lidar-map runs 10 nodes before any ros2 tool (2026-12-02:
#             13 nodes, 4 failed without it, 0 with it).
#             It also asks for socket receive buffers up to 8 MB (SocketReceiveBufferSize max, soft: Cyclone
#             keeps what the kernel gives). With the kernel cap net.core.rmem_max at its 212992 default a
#             614 KB depth frame (42 UDP datagrams of 14.7 KB) does not fit: 2026-12-12 flight mode, load
#             5.7-7.9, rs_ir_pub published depth at 15 Hz, obstacle_px4 got 4.5 Hz and later 0 Hz, an idle
#             test subscriber 9.6 Hz; UDP RcvbufErrors 80/s (obstacle_px4 51/s, OpenVINS 15/s). The cap is
#             raised once per Jetson: /etc/sysctl.d/60-dds-rmem.conf net.core.rmem_max=8388608 (docs/jetson.md).
#             Never use the "min" attribute: below the kernel cap every node then fails to start.
# --obstacles (on by default with --px4; --no-obstacles to drop it) obstacle_px4.py: depth (+ lidar with
#             --lidar) as obstacle_distance for PX4 collision prevention. The FC has CP_DIST 0.8 since
#             2026-12-02, and PX4 then holds instead of moving sideways in Position mode once the
#             obstacle data stops, so a flight needs it. CPU: 47 % of a Nano core; with
#             --px4 --lidar and this, OpenVINS 13.6 Hz, vio_px4.py 15 Hz at 70-115 ms, load 6.4 (still
#             drone, 2026-12-02 evening). The first such run that afternoon gave load 7 and OpenVINS
#             7-9 Hz (cause of the difference not known); watch the OpenVINS rate in flight logs.
# --no-offboard  (--px4 starts offboard_node.py, the Mission / RTH executive, by default since 2026-12-19)
#             leave it out. offboard_node runs DRY-RUN unless --offboard-args contains --enable-live: it reads
#             /fmu/out and the /dev/shm state files, computes the RTH / mission commands, logs them
#             (data/offboard/offboard_<t>.jsonl, one line per tick while a task is active) and publishes
#             nothing to the FC. It answers the console's Home / RTH buttons (bench_ctl.py -> 127.0.0.1:14680).
#             The console's "RTH mode" button (POST /live/set) makes ONE flight live: only disarmed and idle,
#             back to dry-run at the next disarm (2026-12-19), so the stack never has to be restarted for it.
#             Default --shadow-follow: in dry-run the sticks do not cancel the shadow task, so a hand-flown
#             return can be compared with what RTH would have commanded. Idle cost 9 % of a Nano core at
#             load 8 (2026-12-19); RTH A* runs on its own thread (rth.py async_plan), 20 Hz tick p95 13 ms.
# --offboard-args "..."  options for offboard_node.py instead of "--shadow-follow" (e.g. "--enable-live"
#             for live on every flight; never by default).
# --px4-dev   the adapter, default the one /dev/serial/by-id/*-port0 entry (CP210x, FTDI and CH34x
#             adapters end in -port0; the Kakute's own USB and the RealSense do not).
# --lidar-map (with --px4 --lidar) a map from real/loopclose/scan_loc.py map, in ~/drone_ws/data:
#             with --supervisor, pos_supervisor.py runs scan-to-map ICP directly and uses VIO as backup;
#             without --supervisor, lidar_loc.py takes the drift out of VIO before vio_px4.py (legacy).
#             --lidar-mount "x y z" = lidar in the IMU frame, m (default 0 0 0.23).
#             With --supervisor --lidar and NO map, pos_supervisor.py builds the map in flight from the first
#             20 s of steady hover (--self-map, 2026-12-11): lidar holds position wherever the drone is,
#             including yaw turns in place, where VIO drops. VIO alone flies those first 20 s.
# --supervisor (with --px4) run real/jetson/pos_supervisor.py as the sole /fmu/in/vehicle_visual_odometry
#             publisher (slow 10 Hz rate-limited position+yaw correction, lidar > VIO > none, hover-hold
#             mode; replaces lidar_loc.py + vio_px4.py, keeps obstacle_px4.py running for CP_DIST > 0).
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
#             With --px4 the drone file instead (imucam_kalibr_drone_20261202.yaml, fx ~373).
#             factory: the D430's factory intrinsics (no distortion) + --imu-rot rotation + zero
#             translation, written by rs_ir_pub.py. Do not mix the two (Kalibr's intrinsics with the
#             old rotation replayed worse than either).
# --imu-rot   (factory only) bench (default): the camera-IMU rotation measured on 2026-11-18 (rs_ir_pub.py
#             ROTATIONS_FLU, from cam_imu_check.py --solve-rotation). Or, for a new mounting,
#             where the FC's forward arrow points, seen from behind the camera (FC and camera
#             both level). Sets the camera-IMU rotation OpenVINS starts from; it refines it
#             online, but only by a few degrees, so a wrong quadrant makes it diverge.
# --timeshift camera-IMU time offset, s (t_imu = t_cam + shift). Default 0.0148 for every exposure:
#             since 2026-11-21 rs_ir_pub.py stamps each frame at the middle of its exposure (from the
#             camera's per-frame exposure metadata). Kalibr measured 14.8 ms - E/2 on the old
#             end-of-exposure stamps (+13.8 ms and targetless +13.3/13.4 ms at 3000 us, +3.4 ms at
#             20000 us; 15 fps on USB 2, 2026-11-20). Recordings without /camera/infra1/exposure have
#             the old stamps: replay those with 0.0148 - E/2. OpenVINS uses it fixed
#             (calib_cam_timeoffset false). Re-measure (docs/calibration.md) after changing the FC, its
#             filters or the IMU message.
# CUDA sm_53 IR backend is ON by default whenever gpu/ir/libdrone_gpu_cuda.so is readable.
# Write 0 to data/.ir_cuda before Apply to revert to CPU. Set NO_RD_TECH=1 to disable the
# Flight #13 default-on R&D flags (--adaptive-clahe, --online-cal, --fusion-ekf, --depth-vlidar,
# --floor-ransac, --bat-sag-comp; --enable-pad-guidance is opt-in via --offboard-args).
# --rs "..."  extra rs_ir_pub.py options; default "--exposure 0 --alternate" (updated 2026-12-04):
#             30 fps on USB 3 with the projector on every other frame; OpenVINS gets 15 Hz of clean
#             exposure-compensated log tone-mapped IR (--tone-map, default on), depth comes from the
#             dotted frames (active stereo, 15 Hz). Exposure uses rs_ir_pub.py's clean-frame ROI
#             controller (--alt-ae own, capped at 14 ms, gain base 16, clean-write sequence because
#             fw 5.17.0.10 freezes hardware AE when emitter_on_off=1). Mid-exposure stamps keep the
#             time shift constant across exposure changes.
#             Opt-outs: passive 15 fps (USB 2 / A/B): --rs "--exposure 0 --no-alternate" (gain 16 ->
#             exp 12 ms -> gain 248 -> exp 16 ms); IR only: --rs "--no-depth"; raw linear Y8: add
#             "--no-tone-map"; fixed exposure: --rs "--exposure 8000 --gain 160".
# --profile-ir  Log IR worker queue, tone-map and publish wall times every 5 s.
# --full-pics  640x480 pictures on every topic, as before 2026-12-30. The default gives the nodes 320x240 IR and
#             160x120 depth (rs_ir_pub.py): the pixels they used anyway, a quarter and a sixteenth of the DDS traffic.
# --warm-map-backend  Load the self-map numerical backend at supervisor startup.
#                     Use with --px4 --supervisor --lidar and no saved map for timing comparisons.
# --clean30   Disarmed USB 3 benchmark only. Passive 30 Hz IR, passive depth at most 15 Hz,
#             OpenVINS track_frequency 32 Hz (16 Hz would discard half). Replaces --rs.
# --clean30-lut-only  Same benchmark with post-LUT CLAHE disabled. Keeps the exposure-normalising LUT.
# --fusion-shadow  With --px4 --supervisor, log continuous XY next to the existing EV output.
# --view "..." extra vio_view.py options. bench_ctl.py (field walks, docs/wfb-field.md) passes
#             "--reset-dist 0": the default restarts OpenVINS 30 m from the start.
# --lidar     also run the YDLIDAR S2 Pro node (ydlidar_s2.py, /scan, ~6 Hz, docs/lidar.md) in this
#             container, and with --record also record /scan (~6 KB/s). For testing the lidar as a
#             map-relative position fix (real/loopclose/scan_loc.py, docs/lidar-loc.md): walk a loop
#             twice, map one recording, localise the other. Needs setup_lidar_pins.sh done once.
# --record N  (with --px4 also the FC's own estimate over DDS: vehicle_attitude, vehicle_local_position_v1,
#             vehicle_odometry, ~10 KB/s, so a replay can be compared with what the FC flew on; needs
#             px4_msgs on the laptop to read: ros2_ws)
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
RS_ARGS="--exposure 0 --alternate"
TOFC=0
VIEW_ARGS=
LIDAR=0
PX4=0
PX4_DEV=
OBSTACLES=
LIDAR_MAP=
LIDAR_MOUNT="0 0 0.23"
LIDAR_MOUNT_SET=0
SUPERVISOR=0
SHADOW=
CLEAN30=0
CLEAN30_TONE=
PROFILE_IR=0
WARM_MAP=
SMALL_PICS=1
OFFBOARD=1
OFFBOARD_ARGS="--shadow-follow"
CALIB_SET=0
ROT_SET=0
while [ $# -gt 0 ]; do
	case "$1" in
	--calib) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; CALIB=$2; CALIB_SET=1; shift 2 ;;
	--imu-rot) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; ROT=$2; ROT_SET=1; shift 2 ;;
	--to-fc) TOFC=1; shift ;;
	--timeshift) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; TIMESHIFT=$2; shift 2 ;;
	--record) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; REC=$2; shift 2 ;;
	--rs) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; RS_ARGS=$2; shift 2 ;;
	--view) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; VIEW_ARGS=$2; shift 2 ;;
	--lidar) LIDAR=1; shift ;;
	--px4) PX4=1; shift ;;
	--px4-dev) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; PX4_DEV=$2; shift 2 ;;
	--obstacles) OBSTACLES=1; shift ;;
	--no-obstacles) OBSTACLES=0; shift ;;
	--no-offboard) OFFBOARD=0; shift ;;
	--offboard-args) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; OFFBOARD_ARGS=$2; shift 2 ;;
	--lidar-map) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; LIDAR_MAP=$2; shift 2 ;;
	--lidar-mount) [ $# -ge 2 ] || { echo "missing value for $1" >&2; exit 1; }; LIDAR_MOUNT=$2; LIDAR_MOUNT_SET=1; shift 2 ;;
	--supervisor) SUPERVISOR=1; shift ;;
	--fusion-shadow) SHADOW=--fusion-shadow; shift ;;
	--clean30) CLEAN30=1; shift ;;
	--clean30-lut-only) CLEAN30=1; CLEAN30_TONE=" --tm-clahe 0"; shift ;;
	--profile-ir) PROFILE_IR=1; shift ;;
	--full-pics) SMALL_PICS=0; shift ;;
	--warm-map-backend) WARM_MAP=--warm-map-backend; shift ;;
	*) echo "unknown option $1" >&2; exit 1 ;;
	esac
done
case "$REC" in
''|*[!0-9]*) echo "--record expects non-negative integer seconds (got: $REC)" >&2; exit 1 ;;
esac
if [ -n "$LIDAR_MAP" ]; then
	case "$LIDAR_MAP" in
	/*|*..*) echo "invalid --lidar-map: $LIDAR_MAP" >&2; exit 1 ;;
	esac
fi
if [ -n "$SHADOW" ] && [ "$PX4:$SUPERVISOR:$REC" != "1:1:0" ]; then
	echo "--fusion-shadow requires --px4 --supervisor without --record" >&2; exit 1
fi
if [ -n "$WARM_MAP" ] && [ "$PX4:$SUPERVISOR:$LIDAR:$REC:$LIDAR_MAP" != "1:1:1:0:" ]; then
	echo "--warm-map-backend requires --px4 --supervisor --lidar without --lidar-map or --record" >&2; exit 1
fi
if [ "$CLEAN30" = 1 ]; then
	RS_ARGS="--exposure 0 --ae-exp-max 14000 --no-alternate --fps 30 --half-depth$CLEAN30_TONE"
fi
case " $RS_ARGS " in *" --width "*|*" --height "*|*" --full-pics "*) SMALL_PICS=0 ;; esac
if [ "$PROFILE_IR" = 1 ]; then RS_ARGS="$RS_ARGS --profile-ir"; fi
if [ "$PX4" = 1 ] && [ "$LIDAR_MOUNT_SET" = 0 ]; then
	# T810 layout (docs/drone-layout.md): S2 Pro axis 10 mm behind plate centre, scan plane +74.5 mm vs FC IMU ~+4.5 mm
	LIDAR_MOUNT="-0.01 0 0.07"
fi
if [ "$TOFC" = 1 ] && [ "$PX4" = 1 ]; then echo "--to-fc (ArduPilot) or --px4, not both"; exit 1; fi
if [ "$PX4" = 1 ]; then
	if [ -z "$PX4_DEV" ]; then
		set -- /dev/serial/by-id/*-port0
		[ "$#" = 1 ] && [ -e "$1" ] || { echo "--px4: need exactly one USB-TTL adapter (/dev/serial/by-id/*-port0), found: $*; give --px4-dev"; exit 1; }
		PX4_DEV=$1
	fi
	[ -e "$PX4_DEV" ] || { echo "--px4-dev $PX4_DEV: no such device"; exit 1; }
	if [ -n "$LIDAR_MAP" ]; then
		[ "$LIDAR" = 1 ] || { echo "--lidar-map needs --lidar"; exit 1; }
		[ -f "data/$LIDAR_MAP" ] || { echo "no map data/$LIDAR_MAP"; exit 1; }
	fi
	echo "PX4 over uXRCE-DDS on $PX4_DEV"
fi
if [ "$TOFC" = 1 ] || [ "$PX4" = 1 ]; then
	[ "$CALIB_SET" = 1 ] || CALIB=factory
	[ "$ROT_SET" = 1 ] || ROT=fwd
	[ "$PX4" = 1 ] && [ "$ROT_SET" = 0 ] && ROT=fwd_down12
fi
# drone: obstacles on unless --no-obstacles: with CP_DIST > 0 (0.8 since 2026-12-02) PX4 holds instead of
# moving sideways in Position mode when obstacle_distance stops
[ -n "$OBSTACLES" ] || { [ "$PX4" = 1 ] && OBSTACLES=1 || OBSTACLES=0; }
# drone: restart a diverging OpenVINS after 0.5 s above 2.5 m/s (vio_view.py default 5 m/s, for the bench).
# vio_px4.py drops poses above the same speed (its --speed-max; rec_20261202_121922, docs/vio-px4.md)
if [ "$PX4" = 1 ]; then case " $VIEW_ARGS " in *" --reset-speed "*) ;; *) VIEW_ARGS="$VIEW_ARGS --reset-speed 2.5" ;; esac; fi
KALIBR_FILE=imucam_kalibr_20261120.yaml
if [ "$PX4" = 1 ]; then
	# the drone (Kakute H7) has its own Kalibr set; the 2026-11-20 one is the bench FC's
	KALIBR_FILE=imucam_kalibr_drone_20261202.yaml
	[ "$CALIB_SET" = 1 ] || CALIB=kalibr
	[ -n "$TIMESHIFT" ] || TIMESHIFT=0.0098
fi
case "$CALIB" in
kalibr)
	[ -f "openvins_bench/$KALIBR_FILE" ] || { echo "missing openvins_bench/$KALIBR_FILE (sync.sh)"; exit 1; }
	case " $RS_ARGS " in *" --width "*|*" --height "*) echo "--calib kalibr is for 640x480 only"; exit 1 ;; esac
	;;
factory) ;;
*) echo "--calib kalibr|factory"; exit 1 ;;
esac
# mid-exposure stamps (rs_ir_pub.py): one offset for every exposure (docs/calibration.md)
[ -n "$TIMESHIFT" ] || TIMESHIFT=0.0148
case "$TIMESHIFT" in
''|*[!0-9.eE+-]*) echo "invalid --timeshift: $TIMESHIFT" >&2; exit 1 ;;
esac

# The boot depth supervisor (~/ps4cam-drone-depth) owns the camera: stop it until next reboot.
# FRESH_CAM: in the first 2 min after boot with no supervisor and no VIO run before, the D430 has only
# been enumerated, so the publisher skips its start-up hardware reset (~3 s; it still resets if no frames
# arrive). The cron line skips the supervisor while vio-autostart is on (docs/jetson.md "Boot").
FRESH_CAM=0
UP_S=$(cut -d. -f1 /proc/uptime 2>/dev/null || echo 999)
case "$UP_S" in ''|*[!0-9]*) UP_S=999 ;; esac
if [ "$UP_S" -lt 120 ] && ! pgrep -f "[r]ealsense_depth.py|[r]ealsense_start.py" >/dev/null \
	&& [ ! -e /dev/shm/drone_vio/.camera_ready ]; then FRESH_CAM=1; fi
if [ -f ~/.cache/ps4cam/startup.lock ]; then
	SUP_PID=$(tr -d "[:space:]" < ~/.cache/ps4cam/startup.lock 2>/dev/null || true)
	case "$SUP_PID" in
	''|*[!0-9]*|0) ;;
	*) kill "$SUP_PID" 2>/dev/null || true ;;
	esac
fi
pkill -f "[p]s4cam-drone-depth/realsense_depth" 2>/dev/null || true

RS_LIB=$HOME/rs-build/librealsense/build/Release        # host librealsense 2.55.1 (pyrealsense2 rpath)
RS_PY=$HOME/.local/lib/python3.6/site-packages/pyrealsense2
mkdir -p data
# ROS_LOCALHOST_ONLY: all nodes run in this container (the laptop only sees the HTTP viewer), so keep
# DDS on lo. Otherwise Cyclone binds to one network interface at start; on 2026-11-17 it picked the
# USB-cable link (l4tbr0), the cable was unplugged mid-run, every IMU/image message then failed to
# send ("ddsi_udp_conn_write ... failed"), OpenVINS starved for 80 s and its position jumped to km.
# A sudden power cut can leave a dead "drone-ros-vio" record behind (--rm never ran), and then every
# docker run --name below fails. Plain "docker rm" refuses a running container, so a live VIO is safe.
# After a docker stop, --rm removes the old container a moment later: wait up to 10 s for the name.
for i in $(seq 20); do
	r=$(docker inspect -f "{{.State.Running}}" drone-ros-vio 2>/dev/null) || break
	[ "$r" = true ] && break
	docker rm "drone-ros-vio" >/dev/null 2>&1 || sleep 0.5
done
TTY=; [ -t 0 ] && TTY=-it   # interactive when run from a terminal, plain when logged/backgrounded
# ROS environment cached per image: /ros_entrypoint.sh sources three setup.bash files, 3.7 s of every start
# on the Nano (boot 2026-12-08; a bare container starts in 1.4 s). The cache is the env that entrypoint
# produces (with PYTHONPATH=/opt/rs, as below), minus what this script sets itself. A failed dump falls
# back to the entrypoint. Rebuilding the image changes its id and so the cache file.
IMG_ID=$(docker image inspect -f "{{.Id}}" drone-ros:vio 2>/dev/null | sed "s/^sha256://" | cut -c1-12)
ENVF=data/.ros_env_$IMG_ID
if [ -n "$IMG_ID" ] && [ ! -s "$ENVF" ]; then
	ENVF_TMP="$ENVF.$$.tmp"
	docker run --rm -e PYTHONPATH=/opt/rs drone-ros:vio env 2>/dev/null | grep "^[A-Z_][A-Z0-9_]*=" \
		| grep -v -E "^(HOSTNAME|PWD|HOME|SHLVL|SHELL|_|ROS_LOCALHOST_ONLY|ROS_DOMAIN_ID)=" > "$ENVF_TMP" || true
	if grep -q "^AMENT_PREFIX_PATH=.*ov_msckf" "$ENVF_TMP"; then mv "$ENVF_TMP" "$ENVF"; else rm -f "$ENVF_TMP"; fi
fi
if [ -s "$ENVF" ]; then ENTRY=(--env-file "$ENVF" --entrypoint /bin/bash); else ENTRY=(-e PYTHONPATH=/opt/rs); fi
GPU_MOUNT=()
if [ -d "$PWD/gpu" ]; then
	GPU_MOUNT=(-v "$PWD/gpu:/opt/drone_gpu:ro")
fi
exec docker run $TTY --init --rm --name drone-ros-vio "${ENTRY[@]}" \
	--network host --ipc host --privileged -v /dev:/dev \
	-v "$RS_LIB:$RS_LIB:ro" -v "$RS_PY:/opt/rs/pyrealsense2:ro" \
	-v "$PWD/scripts:/scripts" -v "$PWD/openvins_bench:/config" -v "$PWD/data:/data" \
	${GPU_MOUNT[@]+"${GPU_MOUNT[@]}"} \
	-e CYCLONEDDS_URI="<CycloneDDS><Domain><Discovery><MaxAutoParticipantIndex>32</MaxAutoParticipantIndex></Discovery><Internal><SocketReceiveBufferSize max=\"8MB\"/></Internal></Domain></CycloneDDS>" \
	-e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
	-e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" -e ROS_LOCALHOST_ONLY=1 -e ROT="$ROT" -e TIMESHIFT="$TIMESHIFT" -e REC="$REC" -e RS_ARGS="$RS_ARGS" -e VIEW_ARGS="$VIEW_ARGS" \
	-e CALIB="$CALIB" -e KALIBR_FILE="$KALIBR_FILE" -e TOFC="$TOFC" -e LIDAR="$LIDAR" \
	-e WARM_MAP="$WARM_MAP" -e SMALL_PICS="$SMALL_PICS" \
	-e CLEAN30="$CLEAN30" -e SHADOW="$SHADOW" -e PX4="$PX4" -e PX4_DEV="$PX4_DEV" -e OBSTACLES="$OBSTACLES" -e LIDAR_MAP="$LIDAR_MAP" -e LIDAR_MOUNT="$LIDAR_MOUNT" -e SUPERVISOR="$SUPERVISOR" -e FRESH_CAM="$FRESH_CAM" \
	-e OFFBOARD="$OFFBOARD" -e OFFBOARD_ARGS="$OFFBOARD_ARGS" \
	drone-ros:vio $([ -s "$ENVF" ] || echo bash) -c '
set -e
# keep CMD...: runs a helper node and starts it again 1 s after it dies (10 s after 5 quick deaths: a start costs ~2 s of a core).
# Without the lidar or the obstacle feed the drone stops in the air. Ends with the stack: cleanup() below sends TERM to the whole group,
# so to the node as well; a second one from here could cut the lidar short while it parks its motor.
keep() {
	(set +e; pid=; quick=0; trap "wait \$pid; exit 0" TERM INT
	while true; do
		t0=$SECONDS
		"$@" & pid=$!
		wait "$pid"
		if [ $((SECONDS - t0)) -lt 10 ]; then quick=$((quick + 1)); else quick=0; fi
		echo "NODE EXITED: $1 ${2:-} - restarting"
		if [ "$quick" -ge 5 ]; then sleep 10; else sleep 1; fi
	done) &
}
# The FC link (uXRCE agent / MAVLink) starts first, then the camera: the agent needs ~1 s for its
# session and used to wait ~17 s behind the camera reset + calibration pass (boot 2026-12-08).
if [ "$PX4" = 1 ]; then
	# the DDS participant of the agent (Fast-DDS) stays on lo like the nodes here only with UXRCE_DDS_PTCFG 1 on the FC
	# watchdog: no "session established" 15 s after a start = restart the agent (5 times, then it is left waiting for the FC). 2026-12-03:
	# one start sat 150 s with no session while the FC client was sending create_client (92 B in 4 s
	# on the adapter); the next start connected at once. No IMU from the FC = OpenVINS never starts.
	stty -F "$PX4_DEV" raw -echo 921600 2>/dev/null || true
	RT=; chrt -f 50 true 2>/dev/null && RT="chrt -f 50"
	: > /data/xrce_agent.log
	(set +e; try=0; while true; do
		try=$((try + 1)); t0=$SECONDS
		seen=$(stat -c %s /data/xrce_agent.log 2>/dev/null || echo 0)      # only what this agent writes counts
		# real-time priority: before it creates any topic, the PX4 client waits for 500 timesync replies
		# that each came back in < 10 ms (uxrce_dds_client.cpp + Timesync MAX_RTT_SAMPLE). With the camera,
		# lidar and Python nodes all starting, a normal-priority agent took 46 s to get them (boot 2026-12-08).
		$RT MicroXRCEAgent serial --dev "$PX4_DEV" -b 921600 >> /data/xrce_agent.log 2>&1 &
		apid=$!
		for i in $(seq 15); do
			sleep 1
			tail -c +$((seen + 1)) /data/xrce_agent.log | grep -q "session established" && break
			kill -0 "$apid" 2>/dev/null || break
		done
		# With a session, or after 5 tries without one (FC off), it is left alone until it ends by itself; then the next one starts.
		# Until 2026-12-24 the loop ended here: an agent that died in flight took position, setpoints and IMU away for good.
		ok=0; tail -c +$((seen + 1)) /data/xrce_agent.log | grep -q "session established" && ok=1
		if [ "$ok" = 1 ] || [ "$try" -ge 6 ]; then
			wait "$apid"
			echo "xrce agent: ended, starting it again" | tee -a /data/xrce_agent.log
			[ "$ok" = 1 ] && try=0
			[ $((SECONDS - t0)) -lt 5 ] && sleep 5
			continue
		fi
		echo "xrce agent: no session after 15 s (or exited), restarting (try $try)" | tee -a /data/xrce_agent.log
		kill -TERM "$apid" 2>/dev/null || true
		for _w in 1 2 3 4; do kill -0 "$apid" 2>/dev/null || break; sleep 0.5; done
		kill -KILL "$apid" 2>/dev/null || true
		wait "$apid" 2>/dev/null || true
	done) &
	if [ -x /usr/local/bin/px4_imu_to_ros ]; then
		keep /usr/local/bin/px4_imu_to_ros --source filtered
	else
		keep python3 /scripts/px4_imu_to_ros.py --source filtered
	fi
elif [ "$TOFC" = 1 ]; then
	python3 /scripts/fc_mavlink_imu.py --ros --quiet --udp 14600 --udp-bind 0.0.0.0 --dflog /data/fclog &
else
	python3 /scripts/fc_mavlink_imu.py --ros --quiet &
fi
# Kalibr: the calibration file is the Kalibr one, so the separate factory-calibration pass (a second
# camera open, ~8 s) is skipped and the publisher does the start-up hardware reset itself.
# Factory: that pass resets the camera, checks it and writes the factory intrinsics, as before.
if [ "$CALIB" = kalibr ]; then
	sed "s|^  timeshift_cam_imu: .*|  timeshift_cam_imu: $TIMESHIFT|" "/config/$KALIBR_FILE" > /config/kalibr_imucam_chain.yaml.tmp
	mv /config/kalibr_imucam_chain.yaml.tmp /config/kalibr_imucam_chain.yaml
	echo "calibration: Kalibr ($KALIBR_FILE), timeshift $TIMESHIFT s"
	RS_RESET=(); [ "$FRESH_CAM" = 1 ] && RS_RESET=(--no-reset)
else
	python3 /scripts/rs_ir_pub.py --imu-rot "$ROT" --timeshift "$TIMESHIFT" --write-calib /config/kalibr_imucam_chain.yaml
	echo "calibration: factory, --imu-rot $ROT, timeshift $TIMESHIFT s"
	RS_RESET=(--no-reset)
fi
RS_ARR=()
[ -n "$RS_ARGS" ] && read -ra RS_ARR <<< "$RS_ARGS"
VIEW_ARR=()
[ -n "$VIEW_ARGS" ] && read -ra VIEW_ARR <<< "$VIEW_ARGS"
# Small pictures on DDS (rs_ir_pub.py docstring): on unless --full-pics or a camera size other than 640x480.
DEPTH_TOPIC=()
if [ "${SMALL_PICS:-0}" = 1 ]; then
	VIEW_ARR+=(--cam-topic /camera/infra1/half)
	DEPTH_TOPIC=(--depth-topic /camera/depth/small)
else
	RS_ARR+=(--full-pics)
fi
MOUNT_ARR=()
[ -n "$LIDAR_MOUNT" ] && read -ra MOUNT_ARR <<< "$LIDAR_MOUNT"
CAM_READY=/dev/shm/drone_vio/.camera_ready
mkdir -p /dev/shm/drone_vio; rm -f "$CAM_READY"
IR_LIB_DIR=
IR_NICE=()
if [ "$(cat /data/.ir_cuda 2>/dev/null)" != 0 ] && [ -r /opt/drone_gpu/ir/libdrone_gpu_cuda.so ]; then
    IR_LIB_DIR=/opt/drone_gpu/ir
    RS_ARR+=(--profile-ir)
    # Keep the 66.7 ms clean frame deadline during bag discovery. Normal CFS
    # scheduling only, below the real-time DDS agent. No host priority change.
    IR_NICE=(nice -n -3)
fi
RD_TECH=1
[ "${NO_RD_TECH:-0}" = 1 ] && RD_TECH=0
if [ "$RD_TECH" = 1 ]; then
    case " $RS_ARGS " in
        *[[:space:]]--no-tone-map[[:space:]]*|*[[:space:]]--no-adaptive-clahe[[:space:]]*|*[[:space:]]--adaptive-clahe[[:space:]]*) ;;
        *) RS_ARR+=(--adaptive-clahe) ;;
    esac
fi
DRONE_GPU_LIB_DIR="$IR_LIB_DIR" ${IR_NICE[@]+"${IR_NICE[@]}"} python3 /scripts/rs_ir_pub.py ${RS_RESET[@]+"${RS_RESET[@]}"} --ready-file "$CAM_READY" ${RS_ARR[@]+"${RS_ARR[@]}"} &
RS_PID=$!
# A private directory in this disposable container, not the host-shared /dev/shm.
if [ "$REC" -eq 0 ]; then
	VIO_RESET_FIFO=$(mktemp -d)/reset
	export VIO_RESET_FIFO
fi
python3 /scripts/vio_view.py ${VIEW_ARR[@]+"${VIEW_ARR[@]}"} &
SCAN_TOPIC=()
FC_TOPICS=()
if [ "$PX4" = 1 ]; then FC_TOPICS=(/fmu/out/vehicle_attitude /fmu/out/vehicle_local_position_v1 /fmu/out/vehicle_odometry); fi
if [ "$LIDAR" = 1 ]; then
	keep python3 /scripts/ydlidar_s2.py
	SCAN_TOPIC=(/scan)
fi
# rs_ir_pub.py publishes exposure-compensated log tone-mapped IR by default (2026-12-04), so ir_tap
# passes it straight to the hardware encoder (--raw, saving ~8 % of a Nano core); keep CLAHE only
# when --no-tone-map is passed in RS_ARGS.
IR_TAP_ARGS=(--raw)
case " $RS_ARGS " in *[[:space:]]--no-tone-map[[:space:]]*) IR_TAP_ARGS=() ;; esac
[ "${SMALL_PICS:-0}" = 1 ] && IR_TAP_ARGS+=(--topic /camera/infra1/half --src-width 320 --src-height 240)
python3 /scripts/ir_tap.py ${IR_TAP_ARGS[@]+"${IR_TAP_ARGS[@]}"} &   # live IR to the hardware encoder in bench_ctl.py, then the laptop (docs/wfb-field.md)
# images of the flight for offline vision work, in RAM until landing. On only with ~/drone_ws/data/.ir_ram (ir_ram_rec.py)
if [ -f /data/.ir_ram ]; then nice -n 10 python3 /scripts/ir_ram_rec.py > /dev/shm/drone_vio/ir_rec.log 2>&1 & fi
if [ "$PX4" = 1 ] && [ "$REC" -eq 0 ]; then
	# Live state JSONs live in /dev/shm (tmpfs RAM, shared with host via --ipc host -v /dev:/dev):
	# writing /data/.obstacles.json synchronously on the SD card stalled obstacle_px4.py up to 2.05 s
	# (57 gaps > 1 s, 11x Hold) whenever Linux flushed dirty bag pages in log85 (2026-12-04).
	mkdir -p /dev/shm/drone_vio
	rm -f /dev/shm/drone_vio/.vio_px4.json /dev/shm/drone_vio/.obstacles.json /dev/shm/drone_vio/.offboard.json /data/.vio_px4.json /data/.obstacles.json
	if [ "$SUPERVISOR" = 1 ]; then
		SUP_MAP=()
		if [ -n "$LIDAR_MAP" ]; then
			SUP_MAP=(--lidar-map "/data/$LIDAR_MAP" --lidar-mount "${MOUNT_ARR[@]}")
		elif [ "$LIDAR" = 1 ]; then
			# no map picked: pos_supervisor builds one from the first 20 s of steady hover (--self-map)
			SUP_MAP=(--lidar-mount "${MOUNT_ARR[@]}")
		else
			SUP_MAP=(--no-lidar)
		fi
		SUP_TECH=()
		if [ "$RD_TECH" = 1 ]; then
			SUP_TECH=(--online-cal --fusion-ekf)
			case " $RS_ARGS " in *[[:space:]]--no-depth[[:space:]]*) ;; *) SUP_TECH+=(--depth-vlidar ${DEPTH_TOPIC[@]+"${DEPTH_TOPIC[@]}"}) ;; esac
		fi
		# Lidar odometry that takes the slow drift out of VIO (gauss_odom.py). Off until flown: no real flight has used it
		# yet. Switch: touch / rm ~/drone_ws/data/.lidar_drift, then restart VIO.
		if [ -f /data/.lidar_drift ]; then SUP_TECH+=(--lidar-drift); fi
		# Belly camera speed mixed into the position while VIO carries it. Off until flown. Switch: touch / rm ~/drone_ws/data/.belly_drift.
		if [ -f /data/.belly_drift ]; then SUP_TECH+=(--belly-drift); fi
		# Lidar pictures on the way out, matched on the way back (trail_anchor.py): RTH in places without a map. Off until flown.
		# Switch: touch / rm ~/drone_ws/data/.trail_anchor, then restart VIO.
		if [ -f /data/.trail_anchor ]; then SUP_TECH+=(--trail-anchor); fi
		keep python3 /scripts/pos_supervisor.py ${SUP_MAP[@]+"${SUP_MAP[@]}"} ${SUP_TECH[@]+"${SUP_TECH[@]}"} ${SHADOW:+"$SHADOW"} ${WARM_MAP:+"$WARM_MAP"} --init-topic /ov_msckf/init_state --log /data/vio_px4 --state-file /dev/shm/drone_vio/.vio_px4.json
	else
		POSE_TOPIC=/ov_msckf/poseimu
		if [ -n "$LIDAR_MAP" ]; then
			python3 /scripts/lidar_loc.py --map "/data/$LIDAR_MAP" --mount "${MOUNT_ARR[@]}" --log "/data/lidar_loc_$(date +%Y%m%d_%H%M%S).csv" &
			POSE_TOPIC=/lidar_loc/poseimu
		fi
		python3 /scripts/vio_px4.py --pose-topic "$POSE_TOPIC" --init-topic /ov_msckf/init_state --log /data/vio_px4 --state-file /dev/shm/drone_vio/.vio_px4.json &
	fi
	if [ "$OBSTACLES" = 1 ]; then
		OBST=()
		[ "$LIDAR" = 1 ] || OBST+=(--no-lidar)
		case " $RS_ARGS " in *[[:space:]]--no-depth[[:space:]]*) OBST+=(--no-depth) ;; esac
		if [ "${#OBST[@]}" -lt 2 ]; then
			if [ "$RD_TECH" = 1 ]; then
				case " $RS_ARGS " in *[[:space:]]--no-depth[[:space:]]*) ;; *) OBST+=(--floor-ransac) ;; esac
			fi
			keep python3 /scripts/obstacle_px4.py ${OBST[@]+"${OBST[@]}"} ${DEPTH_TOPIC[@]+"${DEPTH_TOPIC[@]}"} --state-file /dev/shm/drone_vio/.obstacles.json
		fi
	fi
	if [ "$OFFBOARD" = 1 ]; then
		# Dry-run unless OFFBOARD_ARGS has --enable-live (header). Word-split on purpose: plain options only.
		OFF_TECH=()
		[ "$RD_TECH" = 1 ] && OFF_TECH=(--bat-sag-comp)
		# shellcheck disable=SC2086
		# Starts again idle: no mission or RTH goes on by itself, home comes back from .offboard_flight.json (join_flight()).
		keep python3 /scripts/offboard_node.py $OFFBOARD_ARGS ${OFF_TECH[@]+"${OFF_TECH[@]}"} --log /data/offboard --state-file /dev/shm/drone_vio/.offboard.json
	fi
fi
if [ "$TOFC" = 1 ] && [ "$REC" -eq 0 ]; then
	python3 /scripts/vio_mavlink.py --log /data/vio_fc &
	case " $RS_ARGS " in *[[:space:]]--no-depth[[:space:]]*) ;; *) python3 /scripts/depth_obstacle.py & ;; esac
fi
# --- cleanup trap: forward SIGTERM to child nodes cleanly without self-killing exit 0 ---
SHUTDOWN=0
cleanup() {
	local rc=$?
	trap "" EXIT INT TERM
	kill -TERM 0 2>/dev/null || true
	exit "$rc"
}
trap cleanup EXIT
trap "SHUTDOWN=1; exit 130" INT
trap "SHUTDOWN=1; exit 143" TERM
# OpenVINS starts once the camera delivers frames, + 2 s for librealsense global time to settle. Started
# before that (2026-12-08, 0 s wait after the publisher) it sat in "unable to select window of IMU readings"
# and crashed ~13 s in; the restart then initialised in 1.5 s. Up to 30 s, then it starts anyway.
for i in $(seq 60); do [ -f "$CAM_READY" ] && break; kill -0 "$RS_PID" 2>/dev/null || break; sleep 0.5; done
sleep 2
if [ "$REC" -gt 0 ]; then
	out=/data/rec_$(date +%Y%m%d_%H%M%S)
	echo "RECORDING $REC s to $out (no OpenVINS)"
	# < /dev/null: timeout puts the recorder in a background process group; from a terminal
	# (ssh -t) it touched the tty, got SIGTTIN and sat stopped, writing nothing (2026-11-20).
	timeout -s INT "$REC" ros2 bag record -o "$out" /fmu_imu \
		/camera/infra1/image_rect_raw /camera/infra2/image_rect_raw /camera/infra1/exposure \
		${SCAN_TOPIC[@]+"${SCAN_TOPIC[@]}"} ${FC_TOPICS[@]+"${FC_TOPICS[@]}"} < /dev/null > /dev/null 2>&1 || true
	cp /config/*.yaml "$out/"
	echo "RECORDING DONE: $out"
	exit 0
fi
# bench: ZUPT whenever still (estimator_config.yaml). Drone (--to-fc / --px4): only at the start.
# ToneMapper (--tone-map, default on in rs_ir_pub.py) already applies log-LUT + mild CLAHE(1.2) + glare soft-clamp with a dark
# noise toe; leaving OpenVINS histogram_method CLAHE(10.0) on top inflated FAST(10) corners 20.6x (195 -> 4084)
# and starved the Nano CPU in log85 (2026-12-04). Keep CLAHE in OpenVINS only when --no-tone-map is passed.
# With --px4, also point OpenVINS at imu_kakute_20261204.yaml (245 Hz, BMI088 acc_rw 0.00025, gravity 9.81).
OVCFG=/config/estimator_config_run.yaml
cp /config/estimator_config.yaml "$OVCFG.tmp"
if [ "${CLEAN30:-0}" = 1 ]; then
	sed -i "s/^track_frequency:.*/track_frequency: 32.0/" "$OVCFG.tmp"
fi
case " $RS_ARGS " in
*[[:space:]]--no-tone-map[[:space:]]*) ;;
*) sed -i -E "s/^([[:space:]]*histogram_method:[[:space:]]*)[^#[:space:]]+/\1\"NONE\"/" "$OVCFG.tmp" ;;
esac
INIT_ARGS=()
if [ "$PX4" = 1 ]; then
	INIT_ARGS=(-p topic_init_state:=/ov_msckf/init_state)
	if [ -f /config/imu_kakute_20261204.yaml ]; then
		sed -i "s/^relative_config_imu: .*/relative_config_imu: \"imu_kakute_20261204.yaml\"/" "$OVCFG.tmp"
	fi
	sed -i "s/^gravity_mag: .*/gravity_mag: 9.81/" "$OVCFG.tmp"
fi
if [ "$TOFC" = 1 ] || [ "$PX4" = 1 ]; then
	sed -i "s/^zupt_only_at_beginning: false/zupt_only_at_beginning: true/" "$OVCFG.tmp"
fi
if [ "${SMALL_PICS:-0}" = 1 ]; then
	# the pictures come at half size already: same pixels, same intrinsics (test_lean_pipeline.py)
	if python3 /scripts/rs_ir_pub.py --halve-calib /config/kalibr_imucam_chain.yaml /config/kalibr_imucam_half.yaml; then
		sed -i "s/^relative_config_imucam: .*/relative_config_imucam: \"kalibr_imucam_half.yaml\"/; s/^downsample_cameras: .*/downsample_cameras: false/" "$OVCFG.tmp"
	else
		echo "WARNING: no half-size camera file, OpenVINS takes the 640x480 topics"
	fi
fi
mv "$OVCFG.tmp" "$OVCFG"
# vio_view.py requests a reset on divergence. vio_watchdog.py owns one child,
# gives it 3 s after SIGINT and reaps it before this loop can launch another.
# publish_*_tf:=false: stops 245 Hz x 3 unused /tf broadcasts in ROS2Visualizer::visualize_odometry.
# max_camera_queue:=2: with sim/patches/openvins-low-latency.patch, drops stale queued stereo frames
# instead of letting CPU spikes snowball into 500-1000 ms pose lag (harmless before image rebuild).
# The state file of pos_supervisor.py is under 5 s old and says the FC is armed, and the FC said so itself less than 10 s ago
fc_armed() {
	local f=/dev/shm/drone_vio/.vio_px4.json
	[ $(($(date +%s) - $(stat -c %Y "$f" 2>/dev/null || echo 0))) -lt 5 ] && python3 -c "
import json, sys
s = (json.load(open(sys.argv[1])).get(\"fc\") or {}).get(\"status\") or {}
sys.exit(0 if s.get(\"arming_state\") == 2 and s.get(\"age\", 0) < 10 else 1)" "$f" 2>/dev/null
}
OV_RAPID=0
while [ "$SHUTDOWN" = 0 ]; do
	OV_T0=$SECONDS
	# the binary itself, not "ros2 run": the Python launcher costs ~1.5 s per start on the Nano and its
	# exit handler crashes on Python 3.6 (signal.valid_signals) every time OpenVINS is restarted
	OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 /scripts/vio_watchdog.py \
		/ov_ws/install/ov_msckf/lib/ov_msckf/run_subscribe_msckf --ros-args -r __ns:=/ov_msckf \
		-p config_path:="$OVCFG" -p verbosity:=INFO \
		-p use_stereo:=true -p max_cameras:=2 \
		-p publish_global_to_imu_tf:=false -p publish_calibration_tf:=false \
		-p max_camera_queue:=2 ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} &
	OV_PID=$!
	wait "$OV_PID" || true
	[ "$SHUTDOWN" = 0 ] || break
	# no camera publisher = nothing to restart for: end the container, so vio-autostart starts it again. Not in flight:
	# lidar, belly velocity, obstacles and RTH live here too, and the drone comes home without the camera.
	if ! kill -0 "$RS_PID" 2>/dev/null; then
		if fc_armed; then
			echo "rs_ir_pub.py exited in flight: going on without the camera until disarmed"
			while fc_armed; do sleep 2; done
		fi
		echo "rs_ir_pub.py exited: stopping"
		exit 1
	fi
	if [ $((SECONDS - OV_T0)) -lt 3 ]; then
		OV_RAPID=$((OV_RAPID + 1))
	else
		OV_RAPID=0
	fi
	OV_SLEEP=1
	if [ "$OV_RAPID" -ge 5 ]; then
		OV_SLEEP=5
	elif [ "$OV_RAPID" -ge 3 ]; then
		OV_SLEEP=2
	fi
	echo "OPENVINS EXITED - restarting in ${OV_SLEEP} s (hold the bench still)"
	sleep "$OV_SLEEP"
done
'
