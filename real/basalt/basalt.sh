#!/bin/bash
# Basalt VIO replay of a bench recording (offline comparison with OpenVINS; docs/bench-vio.md).
#   real/basalt/basalt.sh <euroc dir> <cfg dir> <out dir>
# Uses upstream's official Linux release 0.1.7 (2026-03-21, built on Ubuntu 22.04, sha256 8ab56b2a...),
# unpacked in ~/src/basalt_bin/release (not in git; BASALT_REL overrides). Not built here: upstream
# master now builds every dependency (OpenCV, Pangolin, librealsense) from source through vcpkg,
# hours over the slow Wi-Fi (~65 KB/s on 2026-11-29). Source for reading: ~/src/basalt (0f3b2b52).
# <euroc dir> from real/basalt/bag_to_euroc.py (data_bench/basalt_cache/rec_<t>, git-ignored);
# <cfg dir> from real/basalt/make_calib.py (calib.json + config.json).
# Basalt runs as fast as it can, not real time (backpressured queues), with 4 threads.
# Writes <out>/est.txt in OpenVINS's est.txt column order (t, q xyzw IMU->world, p), so
# real/laptop/ov_loop_score.py scores it unchanged; trajectory.txt (TUM) and vio.log beside it.
set -e
D=$(cd "$(dirname "$0")" && pwd)
B=${BASALT_REL:-$HOME/src/basalt_bin/release}
DS=$(cd "$1" && pwd); CFG=$(cd "$2" && pwd); mkdir -p "$3"; OUT=$(cd "$3" && pwd)
rm -f $OUT/est.txt $OUT/trajectory.txt
(cd $OUT && LD_LIBRARY_PATH=$B/lib $B/bin/basalt_vio --dataset-path $DS --dataset-type euroc --cam-calib $CFG/calib.json \
  --config-path $CFG/config.json --show-gui 0 --use-imu 1 --num-threads ${BASALT_THREADS:-4} --save-trajectory tum) > $OUT/vio.log 2>&1
python3 - "$OUT" <<'PY'
import sys
d = sys.argv[1]; rows = []
for line in open(d + "/trajectory.txt"):
    if line.startswith("#"): continue
    t, px, py, pz, qx, qy, qz, qw = [float(x) for x in line.split()]
    rows.append("%.9f %.9f %.9f %.9f %.9f %.6f %.6f %.6f" % (t, qx, qy, qz, qw, px, py, pz))
open(d + "/est.txt", "w").write("# from trajectory.txt (Basalt T_w_i): t q_xyzw p\n" + "\n".join(rows) + "\n")
print(d, len(rows), "poses")
PY
