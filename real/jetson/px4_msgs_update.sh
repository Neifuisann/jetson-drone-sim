#!/bin/bash
# Make the Jetson's px4_msgs match the firmware on the FC. Run on the laptop after EVERY firmware flash:
#   real/jetson/px4_msgs_update.sh <PX4 source tree that built the flashed .px4>      e.g. ~/src/px4_v118_test
#   real/jetson/px4_msgs_update.sh --status        what the Jetson's drone-ros:vio carries now
#   real/jetson/px4_msgs_update.sh --rollback      drone-ros:vio back to the image without the layer
#
# Why: the uXRCE-DDS bridge sends each PX4 message as raw CDR. A ROS node whose px4_msgs definition differs
# from the firmware's reads garbage or fails ("rmw_serialize: invalid data size"): on 2026-12-08 the FC went to
# PX4 v1.18.0-12-g0cda9a8 while the image had release/1.17, and pos_supervisor.py died on estimator_status_flags
# (VehicleStatus, FailsafeFlags, EstimatorStatusFlags changed; odometry, IMU, attitude, local position,
# obstacle_distance did not). Matching the tree that built the firmware is exact; a px4_msgs release branch
# is only close.
#
# What it does:
#   1. builds a px4_msgs package from the tree's msg/*.msg + msg/versioned/*.msg + srv/*.srv inside the
#      release/1.17 package skeleton (ros2_ws/src/px4_msgs: CMakeLists globs msg/ and srv/), and writes
#      PX4_MSGS_VERSION (git describe, hash, date). The tree's msg/ and srv/ must be clean (git status).
#   2. copies it to ~/drone_ws/px4_msgs_fw on the Jetson with Dockerfile.px4msgs and the IMU bridge source
#   3. builds drone-ros:vio-msgs-<hash> FROM drone-ros:vio-base (the OpenVINS image as sync.sh --vio made it;
#      tagged from drone-ros:vio the first time, i.e. when drone-ros:vio has no px4_msgs_fw label), then
#      tags it drone-ros:vio. Detached on the Jetson (survives the cable), ~20-40 min, log
#      ~/drone_ws/px4_msgs_fw/build.log. VIO keeps running on the old image until the next start.
#   4. --rollback: docker tag drone-ros:vio-base drone-ros:vio
# After sync.sh --vio (a new OpenVINS image without the layer) run this again: it re-tags the base.
# The VERSION also goes to ~/drone_ws/px4_msgs_fw/PX4_MSGS_VERSION and into the image (/px4msgs_ws/).
set -e
J=${JETSON_HOST:-jetson}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
case "$1" in
--status)
	ssh "$J" 'docker image inspect -f "drone-ros:vio {{.Id}} px4_msgs_fw={{index .Config.Labels \"px4_msgs_fw\"}}" drone-ros:vio
		docker images drone-ros --format "{{.Tag}} {{.ID}} {{.CreatedSince}}"; cat ~/drone_ws/px4_msgs_fw/PX4_MSGS_VERSION 2>/dev/null
		tail -3 ~/drone_ws/px4_msgs_fw/build.log 2>/dev/null'
	exit 0 ;;
--rollback)
	ssh "$J" 'docker image inspect drone-ros:vio-base >/dev/null && docker tag drone-ros:vio-base drone-ros:vio && echo "drone-ros:vio = vio-base again (restart VIO to use it)"'
	exit 0 ;;
""|-*) sed -n 2,5p "$0"; exit 1 ;;
esac
T=$(cd "$1" && pwd)
[ -d "$T/msg" ] && [ -f "$T/msg/VehicleOdometry.msg" -o -f "$T/msg/versioned/VehicleOdometry.msg" ] || { echo "$T is not a PX4 tree"; exit 1; }
if [ -n "$(git -C "$T" status --porcelain -- msg srv)" ]; then echo "$T: msg/ or srv/ has local changes; the firmware may not match. Commit or check first."; exit 1; fi
DESC=$(git -C "$T" describe --tags --always --dirty)
HASH=$(git -C "$T" rev-parse --short=10 HEAD)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
P=$TMP/src/px4_msgs
mkdir -p "$P/msg" "$P/srv"
cp "$REPO/ros2_ws/src/px4_msgs/CMakeLists.txt" "$REPO/ros2_ws/src/px4_msgs/package.xml" "$P/"
cp "$T"/msg/*.msg "$P/msg/"
[ -d "$T/msg/versioned" ] && cp "$T"/msg/versioned/*.msg "$P/msg/"
[ -d "$T/srv" ] && cp "$T"/srv/*.srv "$P/srv/"
printf 'firmware tree %s\ngit %s (%s)\nmsgs %s, srvs %s\nmade %s by real/jetson/px4_msgs_update.sh\n' \
	"$T" "$DESC" "$(git -C "$T" rev-parse HEAD)" "$(ls "$P/msg" | wc -l)" "$(ls "$P/srv" | wc -l)" "$(date -u +%Y-%m-%dT%H:%MZ)" > "$TMP/PX4_MSGS_VERSION"
cat "$TMP/PX4_MSGS_VERSION"
cp "$REPO/real/jetson/Dockerfile.px4msgs" "$TMP/"
ssh "$J" 'mkdir -p ~/drone_ws/px4_msgs_fw'
rsync -a --delete --exclude build.log "$TMP/" "$J":~/drone_ws/px4_msgs_fw/
ssh "$J" "cp -r ~/drone_ws/px4_imu_cpp ~/drone_ws/px4_msgs_fw/ && cd ~/drone_ws/px4_msgs_fw && cat > build.sh << 'EOF'
#!/bin/bash
# written by px4_msgs_update.sh: base tag, build, tag drone-ros:vio
set -e
cd ~/drone_ws/px4_msgs_fw
if [ -z \"\$(docker image inspect -f '{{index .Config.Labels \"px4_msgs_fw\"}}' drone-ros:vio 2>/dev/null)\" ]; then
	docker tag drone-ros:vio drone-ros:vio-base && echo \"drone-ros:vio-base = \$(docker image inspect -f '{{.Id}}' drone-ros:vio)\"
fi
docker build -f Dockerfile.px4msgs --build-arg BASE=drone-ros:vio-base --build-arg FW='$DESC' -t drone-ros:vio-msgs-$HASH .
docker tag drone-ros:vio-msgs-$HASH drone-ros:vio
echo \"BUILD OK: drone-ros:vio = drone-ros:vio-msgs-$HASH ($DESC); restart VIO to use it\"
EOF
chmod +x build.sh && (setsid sh -c './build.sh > build.log 2>&1 || echo BUILD FAILED >> build.log' </dev/null >/dev/null 2>&1 &) && echo 'building on the Jetson, log ~/drone_ws/px4_msgs_fw/build.log'"
