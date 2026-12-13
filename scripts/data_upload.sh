#!/bin/bash
# Upload the git-ignored data (recordings, flight ulogs) as assets of one GitHub release,
# so a cloud machine can fetch it with scripts/data_fetch.sh.
#
#   scripts/data_upload.sh --flights    # real flight ulogs only: data_bench/fclog + log_bay *.ulg (~1.4 GB)
#   scripts/data_upload.sh --useful     # USEFUL below: flights, crash, small bench bags, maps (~0.8 GB raw, ~0.2 GB compressed)
#   scripts/data_upload.sh belly fclog  # only these data_bench entries
#
# Already uploaded assets are skipped, so re-running after an interruption is safe.
# Why a release and not git: the data is ~20 GB (2026-12-13). GitHub rejects files over
# 100 MB and pushes over 2 GB, and git-lfs is not installed here. Release assets may be up
# to 2 GB each and do not bloat clones.
# Each entry becomes <prefix>__<name>.tar.zst; anything over PART (1900 MB) is split into
# .partNN pieces. zstd -3 because the db3 bags are images that barely compress further.
# One entry is staged at a time: the laptop disk had only 17 GB free.
# Sources: data_bench/<entry> (bags, ulogs), logs/ (sim ulogs), ~/Documents/log_bay
# (real flight ulogs; only its *.ulg go up, not the SD card image).
# Videos (mkv, mp4, webm) are never uploaded: large, and the belly flow is already in npz/csv.
# The repo is PUBLIC since 2026-12-13: never upload jetson_backup (holds wifi.env).
# 2026-12-13: --flights and --useful uploaded. Left out: the 2026-12-02/04 bench bags
# (122 MB-5 GB), opt_*/runs_drone_* tuning output, replay_*.log, cfg_A-F, logs/ (sim, regenerable).
set -e
cd "$(dirname "$0")/.."
REPO=Neifuisann/jetson-drone-sim
TAG=data-bench
PART=1900m
USEFUL="flight_20261212_1831 flight_20261212_2000 flight_20261212_jetson flight_sessions belly
 crash_20261209_1740 belly_vel_check jetson_20261205_091851 vio_px4 yaw_study sim_tko_20261212 sim_lidar
 cfg_drone_20261202 flight_map_20261211_log140.npz hall_flight_map_20261205_r11.npz hall_flight_map_20261204.npz
 rec_20261205_091851 rec_20261207_112145 rec_20261207_132547 rec_20261208_122709 rec_20261209_103712
 rec_20261209_104149 rec_20261211_130008"
STAGE=${STAGE:-/tmp/data_upload_stage}
LOG_BAY=${LOG_BAY:-$HOME/Documents/log_bay}

gh release view "$TAG" -R "$REPO" >/dev/null 2>&1 ||
    gh release create "$TAG" -R "$REPO" --title "Data: recordings and flight logs" \
        --notes "Git-ignored data. Fetch with scripts/data_fetch.sh. See docs/cloud-data.md." --latest=false
have=$(gh release view "$TAG" -R "$REPO" --json assets -q '.assets[].name')

pack() {  # pack <asset base name> <dir containing it> <entry> [only files matching this name]
    local base=$1 dir=$2 entry=$3 only=${4:-*}
    if echo "$have" | grep -qxE "${base}(\.part[0-9]+)?"; then echo "skip $base (uploaded)"; return; fi
    rm -rf "$STAGE"; mkdir -p "$STAGE"
    echo "pack $base ($(du -sh "$dir/$entry" | cut -f1))"
    (cd "$dir" && find "$entry" -type f -name "$only" ! -name "*.mkv" ! -name "*.mp4" ! -name "*.webm" -print0 | tar --null -T - -cf -) | zstd -3 -T0 -q | split -b $PART -d -a 2 - "$STAGE/$base.part"
    if [ "$(ls "$STAGE" | wc -l)" = 1 ]; then mv "$STAGE/$base.part00" "$STAGE/$base"; fi
    (cd "$STAGE" && sha256sum *) >> "$STAGE.sha256"
    gh release upload "$TAG" -R "$REPO" "$STAGE"/* --clobber
    rm -rf "$STAGE"
}

: > "$STAGE.sha256"
if [ "$1" = --flights ]; then
    pack data_bench__fclog.tar.zst data_bench fclog
    pack log_bay.tar.zst "$(dirname "$LOG_BAY")" "$(basename "$LOG_BAY")" "*.ulg"
    entries=()
elif [ "$1" = --useful ]; then
    read -r -a entries <<< "$(echo $USEFUL)"
elif [ $# -gt 0 ] && [ "$1" != --all ]; then entries=("$@"); else echo "give --flights, --useful or entry names"; exit 1; fi
for e in "${entries[@]}"; do pack "data_bench__$e.tar.zst" data_bench "$e"; done
# Checksums of this run's assets, merged with the list already on the release.
sums=$(mktemp -d)
gh release download "$TAG" -R "$REPO" -p SHA256SUMS -D "$sums" 2>/dev/null || true
cat "$STAGE.sha256" "$sums/SHA256SUMS" 2>/dev/null | sort -u -k2 > "$sums/new"
mv "$sums/new" "$sums/SHA256SUMS"
gh release upload "$TAG" -R "$REPO" "$sums/SHA256SUMS" --clobber
rm -rf "$sums" "$STAGE.sha256"
echo done
