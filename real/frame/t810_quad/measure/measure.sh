#!/bin/bash
# Measure the two Tarot TL9604 plates from the 2026-11-26 photos -> ../top_model.json, ../bot_model.json
#
# Usage: measure/measure.sh [work dir]      (needs PYLIB, see docs/frame-t810-quad.md)
#
# Why these steps:
#  - rectify.py fits homography + radial lens distortion to every visible 5 mm grid crossing
#    (0.09-0.10 mm rms). The hand-picked grid corners below must be within ~2 mm: with a looser
#    start the fit slipped one 5 mm cell under the plate and still looked fine (2026-11-26).
#  - The plate top is 2 mm above the paper: features are scaled about the camera nadir
#    (image centre, camera ~370 mm up), ~0.5 mm at the plate edge.
#  - The plates are mirror-symmetric about both axes, so each photo is aligned to the plate's own
#    symmetry axes and the 4 mirror copies are averaged (shadows and carbon weave average out).
#  - build_plate.py writes outline + cutouts; the round-hole table in ../plates.py was checked
#    by eye on colour crops (gold/silver nuts, which holes exist in which plate).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
PHOTOS=${PHOTOS:-$HOME/Downloads}
WORK=${1:-/tmp/t810_measure}
mkdir -p "$WORK"; cd "$WORK"
export PYTHONPATH="$HERE:$PYLIB"
python3 "$HERE/rectify.py" "$PHOTOS/IMG_20261126_165523.jpg" '{"0,0":[73,2988],"38,0":[1637,3064],"0,54":[142,802],"38,54":[1711,818]}' topP 0
python3 "$HERE/rectify.py" "$PHOTOS/IMG_20261126_165608.jpg" '{"0,0":[1150,234],"0,54":[3305,210],"38,0":[1122,1751],"38,54":[3339,1775]}' botA 0
python3 "$HERE/rectify.py" "$PHOTOS/IMG_20261126_165618.jpg" '{"0,0":[1217,144],"0,54":[3399,151],"38,0":[1173,1689],"38,54":[3421,1724]}' botB 0
declare -A N
for p in topP botA botB; do N[$p]=$(python3 "$HERE/nadir.py" $p); python3 "$HERE/smallholes.py" $p; done
python3 "$HERE/plate_frame.py" top topP:${N[topP]}
python3 "$HERE/plate_frame.py" bot botA:${N[botA]} botB:${N[botB]}
python3 "$HERE/gray_sym.py" top topP:${N[topP]}
python3 "$HERE/gray_sym.py" bot botA:${N[botA]} botB:${N[botB]}
python3 "$HERE/holes2.py" top bot
python3 "$HERE/build_plate.py" top
python3 "$HERE/build_plate.py" bot
cp top_model.json bot_model.json "$HERE/.."
echo "models written to $HERE/.. ; check $WORK/*_vec.jpg and *_symcheck.png"
