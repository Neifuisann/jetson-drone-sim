# VINS-Fusion (HKUST, ROS 1) on ROS Noetic for offline comparison with OpenVINS on bench bags.
# Built on the laptop: real/vins/vins.sh build. Upstream source is cloned inside the image (not in git).
FROM ros:noetic-ros-base-focal
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git libceres-dev libeigen3-dev ros-noetic-cv-bridge ros-noetic-image-transport \
      ros-noetic-tf ros-noetic-message-filters python3-pip python3-catkin-tools \
    && rm -rf /var/lib/apt/lists/* && pip3 install rosbags==0.9.22
WORKDIR /catkin_ws/src
# Pinned upstream commit; OpenCV 4 renames patched with sed (focal ships OpenCV 4.2).
RUN git clone https://github.com/HKUST-Aerial-Robotics/VINS-Fusion.git && cd VINS-Fusion && \
    git checkout be55a93 && \
    grep -rl --include=*.cpp --include=*.cc --include=*.h -E 'CV_(LOAD_IMAGE_GRAYSCALE|GRAY2RGB|BGR2GRAY|RGB2GRAY|FONT_HERSHEY_SIMPLEX|AA|CALIB_CB_|TERMCRIT)' . | \
      xargs sed -i -e 's/CV_LOAD_IMAGE_GRAYSCALE/cv::IMREAD_GRAYSCALE/g' -e 's/CV_GRAY2RGB/cv::COLOR_GRAY2RGB/g' \
        -e 's/CV_BGR2GRAY/cv::COLOR_BGR2GRAY/g' -e 's/CV_RGB2GRAY/cv::COLOR_RGB2GRAY/g' \
        -e 's/CV_FONT_HERSHEY_SIMPLEX/cv::FONT_HERSHEY_SIMPLEX/g' -e 's/\bCV_AA\b/cv::LINE_AA/g' \
        -e 's/CV_CALIB_CB_ADAPTIVE_THRESH/cv::CALIB_CB_ADAPTIVE_THRESH/g' -e 's/CV_CALIB_CB_NORMALIZE_IMAGE/cv::CALIB_CB_NORMALIZE_IMAGE/g' \
        -e 's/CV_CALIB_CB_FILTER_QUADS/cv::CALIB_CB_FILTER_QUADS/g' -e 's/CV_CALIB_CB_FAST_CHECK/cv::CALIB_CB_FAST_CHECK/g' \
        -e 's/CV_TERMCRIT_EPS/cv::TermCriteria::EPS/g' -e 's/CV_TERMCRIT_ITER/cv::TermCriteria::MAX_ITER/g' && \
    grep -rl 'include <opencv2/opencv.hpp>' . | xargs sed -i 's|#include <opencv2/opencv.hpp>|#include <opencv2/opencv.hpp>\n#include <opencv2/imgproc/types_c.h>\n#include <opencv2/calib3d/calib3d_c.h>|' ; \
    sed -i 's/-std=c++11/-std=c++14/' */CMakeLists.txt camera_models/CMakeLists.txt && \
    find . -path ./global_fusion -prune -o \( -name '*.cc' -o -name '*.cpp' \) -print | xargs sed -i '1i #include <opencv2/imgproc/imgproc_c.h>\n#include <opencv2/calib3d/calib3d_c.h>'
WORKDIR /catkin_ws
RUN . /opt/ros/noetic/setup.sh && catkin_make -DCMAKE_BUILD_TYPE=Release -j8
# Log loop candidates and accepted loops (upstream prints nothing without DEBUG_IMAGE).
RUN cd src/VINS-Fusion/loop_fusion/src && \
    sed -i '103s|if (loop_index != -1)|if (loop_index != -1 \&\& printf("LOOP_CAND %d -> %d\\n", cur_kf->index, loop_index) > 0)|' pose_graph.cpp && \
    sed -i '108s|if (cur_kf->findConnection(old_kf))|if (cur_kf->findConnection(old_kf) \&\& printf("LOOP_ACCEPT %d -> %d\\n", cur_kf->index, loop_index) > 0)|' pose_graph.cpp && \
    sed -n '103p;108p' pose_graph.cpp && cd /catkin_ws && . /opt/ros/noetic/setup.sh && catkin_make -DCMAKE_BUILD_TYPE=Release -j8
# Log match counts in the loop geometric check (BRIEF + fundamental RANSAC, then PnP RANSAC, need > 25).
RUN cd src/VINS-Fusion/loop_fusion/src && \
    sed -i '419i printf("LOOP_MATCH f %d\\n", (int)matched_2d_cur.size());' keyframe.cpp && \
    sed -i 's|^\(\s*\)if (abs(relative_yaw) < 30.0 \&\& relative_t.norm() < 20.0)|\1printf("LOOP_PNP n %d yaw %.1f t %.2f\\n", (int)matched_2d_cur.size(), relative_yaw, relative_t.norm());\n&|' keyframe.cpp && \
    grep -n "LOOP_" keyframe.cpp && cd /catkin_ws && . /opt/ros/noetic/setup.sh && catkin_make -DCMAKE_BUILD_TYPE=Release -j8
# Log PnP RANSAC inliers.
RUN cd src/VINS-Fusion/loop_fusion/src && \
    sed -i 's|^    for (int i = 0; i < (int)matched_2d_old_norm.size(); i++)$|    printf("LOOP_RANSAC in %d of %d\\n", inliers.rows, (int)matched_2d_old_norm.size());\n&|' keyframe.cpp && \
    grep -n "LOOP_RANSAC" keyframe.cpp && cd /catkin_ws && . /opt/ros/noetic/setup.sh && catkin_make -DCMAKE_BUILD_TYPE=Release -j8
# Optional relaxed loop acceptance for experiments: docker build --build-arg MIN_LOOP=10 -t vins:relaxed .
# Upstream needs > 25 PnP inliers; on the bench loops the true revisit got only 5-11 (2026-11-23).
ARG MIN_LOOP=25
RUN cd src/VINS-Fusion/loop_fusion/src && sed -i "s/#define MIN_LOOP_NUM 25/#define MIN_LOOP_NUM ${MIN_LOOP}/" keyframe.h && \
    cd /catkin_ws && . /opt/ros/noetic/setup.sh && catkin_make -DCMAKE_BUILD_TYPE=Release -j8
