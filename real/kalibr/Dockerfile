# Kalibr (ethz-asl, ROS 1 Noetic) for the camera-IMU calibration of the Jetson test bench.
# Slimmer than Kalibr's own Dockerfile_ros1_20_04 (that starts from the 3.5 GB desktop-full image;
# the laptop had 10 GB free): ros-base plus only what Kalibr imports.
#   git clone --depth 1 https://github.com/ethz-asl/kalibr.git ~/src/kalibr
#   docker build -t kalibr -f real/kalibr/Dockerfile ~/src/kalibr      (~15 min, 12 cores)
# Run: real/kalibr/kalibr.sh <command> ...  (mounts real/kalibr/work at /data)
FROM ros:noetic-ros-base-focal

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
	git wget autoconf automake \
	python3-dev python3-pip python3-scipy python3-matplotlib python3-tk python3-igraph python3-pyx \
	python3-pil python3-catkin-tools python3-osrf-pycommon \
	libeigen3-dev libboost-all-dev libsuitesparse-dev libopencv-dev \
	libpoco-dev libtbb-dev libblas-dev liblapack-dev libv4l-dev \
	ros-noetic-cv-bridge ros-noetic-rosbag ros-noetic-sensor-msgs ros-noetic-image-transport \
	&& rm -rf /var/lib/apt/lists/*

ENV WORKSPACE=/catkin_ws
RUN mkdir -p $WORKSPACE/src && cd $WORKSPACE && catkin init && \
	catkin config --extend /opt/ros/noetic && catkin config --cmake-args -DCMAKE_BUILD_TYPE=Release
ADD . $WORKSPACE/src/kalibr
RUN cd $WORKSPACE && catkin build -j$(nproc) && rm -rf build logs

# wx: kalibr_calibrate_cameras / _imu_camera import it (sm.PlotCollection) even with
# --dont-show-report; cairo: igraph needs it for the camera report (else "plotting not available").
# Own layer after the build so adding it did not invalidate the catkin layer.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
	python3-wxgtk4.0 python3-cairo && rm -rf /var/lib/apt/lists/*

# KALIBR_MANUAL_FOCAL_LENGTH_INIT: Kalibr asks for a focal length instead of failing when its
# automatic init fails (https://github.com/ethz-asl/kalibr/pull/346); MPLBACKEND: no display.
ENV KALIBR_MANUAL_FOCAL_LENGTH_INIT=1 MPLBACKEND=Agg
WORKDIR /data
ENTRYPOINT ["/bin/bash", "-c", "source /catkin_ws/devel/setup.bash && exec \"$@\"", "--"]
