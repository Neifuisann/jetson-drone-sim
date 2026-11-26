# ORB-SLAM3 v1.0 (UZ-SLAMLab) on Ubuntu 20.04 (the local ros:noetic-ros-base-focal image as base; ROS is
# not used). Headless: our driver orb_run.cc passes bUseViewer=false. Upstream trees live in the image only.
#   real/orbslam3/orb.sh build
FROM ros:noetic-ros-base-focal
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git cmake build-essential libopencv-dev libeigen3-dev libglew-dev libgl1-mesa-dev libegl1-mesa-dev \
      libwayland-dev libxkbcommon-dev wayland-protocols libboost-serialization-dev libssl-dev python3-numpy \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git clone https://github.com/stevenlovegrove/Pangolin.git && cd Pangolin && git checkout 1c620ff && \
    sed -i '1i #include <limits>' include/pangolin/gl/colour.h 2>/dev/null; \
    mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF \
      -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PANGOLIN_FFMPEG=OFF && make -j8 && make install && ldconfig
RUN git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git && cd ORB_SLAM3 && git checkout 4452a3c && \
    sed -i 's/find_package(OpenCV 4.4)/find_package(OpenCV 4)/' CMakeLists.txt && \
    sed -i 's/-std=c++11/-std=c++14/g; s/CXX_STANDARD 11/CXX_STANDARD 14/' CMakeLists.txt && \
    sed -i 's/COMPILER_SUPPORTS_CXX11/COMPILER_SUPPORTS_CXX14/; s/CHECK_CXX_COMPILER_FLAG("-std=c++11"/CHECK_CXX_COMPILER_FLAG("-std=c++14"/' CMakeLists.txt && \
    cd Thirdparty/DBoW2 && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j8 && \
    cd ../../g2o && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j8 && \
    cd ../../Sophus && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF && make -j8 && \
    cd /src/ORB_SLAM3/Vocabulary && tar -xf ORBvoc.txt.tar.gz
# Map::PreSave erased observations while iterating mspMapPoints; EraseObservation can drop the point from
# that set, and Shutdown -> SaveAtlas segfaulted on every run after a merge (2026-11-23). Iterate a copy.
RUN cd /src/ORB_SLAM3/src && sed -i '362s|for(MapPoint\* pMPi : mspMapPoints)|std::set<MapPoint*> spMPsCopy = mspMapPoints; for(MapPoint* pMPi : spMPsCopy)|; 393s|for(MapPoint\* pMPi : mspMapPoints)|for(MapPoint* pMPi : std::set<MapPoint*>(mspMapPoints))|' Map.cc && sed -n '362p;393p' Map.cc
# Localization against a saved Atlas (test B). Upstream creates a new empty map right after loading, and in
# localization mode a failed relocalisation reaches CreateMapInAtlas(), so the loaded map is never used.
# With ORB_KEEP_LOADED_MAP set: keep the largest loaded map current, never create maps in localization
# mode, and expose the tracker so orb_run can force a relocalisation (mState = LOST) per frame.
RUN cd /src/ORB_SLAM3 && \
    sed -i '171s|        mpAtlas->CreateNewMap();|        if(getenv("ORB_KEEP_LOADED_MAP")) { Map* best = nullptr; for(Map* m : mpAtlas->GetAllMaps()) if(!best \|\| m->KeyFramesInMap() > best->KeyFramesInMap()) best = m; cout << "Keeping loaded map " << best->GetId() << " with " << best->KeyFramesInMap() << " KFs" << endl; mpAtlas->ChangeMap(best); } else mpAtlas->CreateNewMap();|' src/System.cc && \
    sed -i '2271s|        if(mState==LOST)|        if(mState==LOST \&\& !(mbOnlyTracking \&\& getenv("ORB_KEEP_LOADED_MAP")))|' src/Tracking.cc && \
    sed -i 's|^\(\s*\)void ActivateLocalizationMode();|&\n\1Tracking* GetTracker() { return mpTracker; }|' include/System.h && \
    sed -n '171p' src/System.cc && sed -n '2271p' src/Tracking.cc && grep -n GetTracker include/System.h
# Also for test B: Track() treats a first frame against a loaded inertial map as a "timestamp jump" (the
# previous frame's stamp is 0, and 1 Hz keyframes are 1 s apart) and calls CreateMapInAtlas(), so every
# relocalisation then searched an empty new map (0 of 2739 frames against the recording's own map,
# 2026-11-23). Skip that check when localizing in the loaded map. ORB_RELOC_DEBUG=1 prints
# "@R <candidate KFs> <best BoW matches> <relocalised 0/1>" per relocalisation attempt.
RUN cd /src/ORB_SLAM3/src && \
    sed -i 's|else if(mCurrentFrame.mTimeStamp>mLastFrame.mTimeStamp+1.0)|else if(mCurrentFrame.mTimeStamp>mLastFrame.mTimeStamp+1.0 \&\& !(mbOnlyTracking \&\& getenv("ORB_KEEP_LOADED_MAP")))|' Tracking.cc && \
    sed -i '/^bool Tracking::Relocalization()/,/^}/{s|^    const int nKFs = vpCandidateKFs.size();|&\n    int dbgBest = 0;|; s|^\(\s*\)int nmatches = matcher.SearchByBoW(pKF,mCurrentFrame,vvpMapPointMatches\[i\]);|&\n\1if(nmatches > dbgBest) dbgBest = nmatches;|; s|^    if(vpCandidateKFs.empty()) {|&\n        if(getenv("ORB_RELOC_DEBUG")) cout << "@R 0 0 0" << endl;|; s|^    if(!bMatch)$|    if(getenv("ORB_RELOC_DEBUG")) cout << "@R " << nKFs << " " << dbgBest << " " << bMatch << endl;\n&|}' Tracking.cc && \
    grep -n -E 'ORB_KEEP_LOADED_MAP|dbgBest|ORB_RELOC_DEBUG' Tracking.cc
COPY orb_run.cc /src/ORB_SLAM3/Examples/orb_run.cc
RUN cd /src/ORB_SLAM3 && \
    printf '\nadd_executable(orb_run Examples/orb_run.cc)\ntarget_link_libraries(orb_run ${PROJECT_NAME})\n' >> CMakeLists.txt && \
    mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j8 ORB_SLAM3 orb_run
RUN apt-get update && apt-get install -y --no-install-recommends gdb && rm -rf /var/lib/apt/lists/*
