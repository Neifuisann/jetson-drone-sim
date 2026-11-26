#!/bin/bash
# VINS-Fusion replay of a bench recording (offline comparison with OpenVINS; docs/bench-vio.md).
#   real/vins/vins.sh build                                   # docker image "vins" (~15 min)
#   real/vins/vins.sh <rec dir> <cfg dir> <out dir> [loop]    # loop = also run loop_fusion
# VINS_IMAGE=vins:relaxed selects the image built with --build-arg MIN_LOOP=10.
# <cfg dir> from real/vins/make_config.py. Real-time playback, so runs vary like OpenVINS replays:
# run each config twice. ROS 1 bags are cached in data_bench/vins_cache/ (git-ignored with data_bench).
# Score: python3 real/laptop/ov_loop_score.py <out dir>.
set -e
D=$(cd "$(dirname "$0")" && pwd)
if [ "$1" = build ]; then exec sg docker -c "docker build -t vins $D"; fi
REC=$(cd "$1" && pwd); CFG=$(cd "$2" && pwd); mkdir -p "$3"; OUT=$(cd "$3" && pwd)
LOOP=0; [ "$4" = loop ] && LOOP=1
CACHE=$D/../../data_bench/vins_cache; mkdir -p $CACHE; rm -f $OUT/est.txt $OUT/vio*.csv
sg docker -c "docker run --rm --net=none -e LOOP=$LOOP -e REC_NAME=$(basename $REC) -v $REC:/rec_src:ro -v $CFG:/cfg:ro -v $OUT:/out \
  -v $(cd $CACHE && pwd):/rec_cache -v $D/run_in_docker.sh:/run.sh:ro --user $(id -u):$(id -g) -e HOME=/tmp \
  -e ROS_LOG_DIR=/tmp -e ROS_HOSTNAME=localhost -e ROS_MASTER_URI=http://localhost:11311 ${VINS_IMAGE:-vins} bash /run.sh"
