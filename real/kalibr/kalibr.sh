#!/bin/bash
# Run a Kalibr command in the kalibr image with real/kalibr/work mounted at /data (paths relative to it).
#   real/kalibr/kalibr.sh kalibr_bagcreater --folder rec1 --output-bag rec1.bag
#   real/kalibr/kalibr.sh kalibr_calibrate_imu_camera --bag rec1.bag --target aprilgrid.yaml \
#       --cam camchain_d430.yaml --imu imu_fc.yaml --dont-show-report
# Built with: docker build -t kalibr -f real/kalibr/Dockerfile ~/src/kalibr  (see the Dockerfile)
cd "$(dirname "$0")"
mkdir -p work
cp -n imu_fc.yaml camchain_d430.yaml aprilgrid.yaml work/ 2>/dev/null
cp export_corners.py work/
exec docker run --rm -i -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/work:/data" kalibr "$@"
