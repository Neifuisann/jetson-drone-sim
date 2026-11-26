#!/bin/bash
# ORB-SLAM3 replay of an exported bench recording (headless, real-time pacing).
#   real/orbslam3/orb.sh build
#   real/orbslam3/orb.sh <euroc dir> <settings.yaml> <out dir> si|s [loc]
#   ORB_ENV="ORB_KEEP_LOADED_MAP=1 [RELOC_EVERY_FRAME=1]" real/orbslam3/orb.sh ... s loc   (test B, see orb_run.cc)
# <euroc dir> from export_euroc.py, settings from make_settings.py. The container runs in <out dir>,
# so a saved Atlas (System.SaveAtlasToFile) lands there; for loc mode put the map's .osa next to the
# settings or give an absolute /out-relative name. Writes log.txt, frames.txt, traj.txt.
set -e
D=$(cd "$(dirname "$0")" && pwd)
if [ "$1" = build ]; then exec sg docker -c "docker build -t orbslam3 $D"; fi
E=$(cd "$1" && pwd); S=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); mkdir -p "$3"; OUT=$(cd "$3" && pwd)
cp "$S" $OUT/settings.yaml
ENVS=""; for kv in $ORB_ENV; do ENVS="$ENVS -e $kv"; done   # e.g. ORB_ENV="ORB_KEEP_LOADED_MAP=1 RELOC_EVERY_FRAME=1"
sg docker -c "docker run --rm --net=none -v $E:/euroc:ro -v $OUT:/out -w /out --user $(id -u):$(id -g) -e HOME=/tmp $ENVS \
  orbslam3 /src/ORB_SLAM3/Examples_old/Stereo-Inertial/orb_run /src/ORB_SLAM3/Vocabulary/ORBvoc.txt /out/settings.yaml /euroc /out $4 $5" > $OUT/log.txt 2>&1 || echo "exit $?" >> $OUT/log.txt
