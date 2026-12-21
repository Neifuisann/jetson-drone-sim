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
# ~/drone_ws/gpu -> /opt/drone_gpu (ro, when present) : host-built libdrone_gpu_*.so for gpu/accel.py
# A second shell in the running container: docker exec -it drone-ros bash
mkdir -p ~/drone_ws/data ~/drone_ws/scripts
GPU_MOUNT=()
if [ -d "$PWD/gpu" ]; then
	GPU_MOUNT=(-v "$PWD/gpu:/opt/drone_gpu:ro")
elif [ -d ~/drone_ws/gpu ]; then
	GPU_MOUNT=(-v ~/drone_ws/gpu:/opt/drone_gpu:ro)
fi
exec docker run -it --rm \
	--network host --ipc host \
	--privileged -v /dev:/dev \
	-v ~/drone_ws/data:/data \
	-v ~/drone_ws/scripts:/scripts \
	${GPU_MOUNT[@]+"${GPU_MOUNT[@]}"} \
	-e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" \
	--name drone-ros \
	drone-ros:humble "${@:-bash}"
