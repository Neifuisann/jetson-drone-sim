#!/bin/bash
# Start the drone ROS 2 container on the Jetson.
#   ./run.sh                    interactive shell
#   ./run.sh <command...>       run one command, e.g.
#   ./run.sh MicroXRCEAgent serial --dev /dev/ttyTHS1 -b 921600
#
# --network host : DDS discovery with the laptop / sim works like native
# --ipc host     : shared-memory transport between local nodes
# --privileged + /dev : flight controller serial, RealSense, YDLidar, camera
# ~/drone_ws/data -> /data : rosbags and logs on the host filesystem
# ~/drone_ws/scripts -> /scripts : repo scripts copied by sync.sh (px4_imu_to_ros.py, ydlidar_s2.py)
# A second shell in the running container: docker exec -it drone-ros bash
mkdir -p ~/drone_ws/data ~/drone_ws/scripts
exec docker run -it --rm \
	--network host --ipc host \
	--privileged -v /dev:/dev \
	-v ~/drone_ws/data:/data \
	-v ~/drone_ws/scripts:/scripts \
	-e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" \
	--name drone-ros \
	drone-ros:humble "${@:-bash}"
