# ROS 2 Humble for the original Jetson Nano (L4T R32.7.1 / JetPack 4.6.1),
# with the PX4 v1.17 bridge pieces matched to the sim workspace:
#   - Micro-XRCE-DDS-Agent v2.4.3  (talks to the flight controller)
#   - px4_msgs release/1.17        (message definitions ROS nodes use)
#
# Build context is ~/drone_ws on the Jetson (see sync.sh):
#   ~/drone_ws/Micro-XRCE-DDS-Agent   ~/drone_ws/src/px4_msgs
FROM dustynv/ros:humble-ros-base-l4t-r32.7.1
SHELL ["/bin/bash", "-c"]

# XRCE agent: the superbuild also builds its own Fast-CDR / Fast-DDS.
# 18.04's libasio-dev (1.10, no asio::io_context) would shadow Fast-DDS's
# bundled asio and break the build; nothing else in the image needs it.
COPY Micro-XRCE-DDS-Agent /tmp/xrce
RUN apt-get purge -y libasio-dev \
 && cd /tmp/xrce && mkdir build && cd build \
 && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
 && make -j3 && make install && ldconfig \
 && rm -rf /tmp/xrce

# px4_msgs: ~250 messages; 2 jobs keeps the 4 GB Nano out of OOM.
COPY src /ws/src
RUN source /opt/ros/humble/install/setup.bash && cd /ws \
 && MAKEFLAGS=-j2 colcon build --parallel-workers 1 \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
 && rm -rf build log

# Source the overlay in every container shell and `docker run ... <cmd>`.
RUN sed -i 's|^exec "\$@"|source /ws/install/setup.bash\nexec "$@"|' /ros_entrypoint.sh \
 && echo 'source /ws/install/setup.bash' >> /root/.bashrc
WORKDIR /ws
