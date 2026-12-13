#!/bin/bash
# Fetch the data that scripts/data_upload.sh put on the GitHub release "data-bench"
# (recordings, flight ulogs) into this checkout, e.g. on a cloud machine.
#
#   scripts/data_fetch.sh --list                     # asset names and sizes
#   scripts/data_fetch.sh flight_20261212_2000 fclog # only these data_bench entries
#   scripts/data_fetch.sh fclog log_bay              # real flight ulogs
#   scripts/data_fetch.sh --all                      # everything on the release, 785 MB on 2026-12-13
#
# data_bench/<entry> lands in data_bench/, logs in logs/, log_bay in ./log_bay
# (the laptop keeps it in ~/Documents/log_bay). Needs zstd, and curl + python3: the repo is
# public since 2026-12-13, so plain HTTPS works without a token (gh is not needed).
set -e
cd "$(dirname "$0")/.."
REPO=Neifuisann/jetson-drone-sim
TAG=data-bench
command -v zstd >/dev/null || { echo "install zstd first (apt-get install -y zstd)"; exit 1; }

URL=https://github.com/$REPO/releases/download/$TAG
assets() {  # name<TAB>size of every asset
    curl -fsSL "https://api.github.com/repos/$REPO/releases/tags/$TAG" |
        python3 -c 'import json,sys; [print("%s\t%d" % (a["name"], a["size"])) for a in json.load(sys.stdin)["assets"]]'
}
if [ "$1" = --list ] || [ $# = 0 ]; then
    assets | awk -F'\t' '{printf "%6d MB  %s\n", $2/1e6, $1}'
    [ $# = 0 ] && echo "usage: $0 --list | --all | <entry>..."
    exit 0
fi
all=$(assets | cut -f1)
if [ "$1" = --all ]; then
    mapfile -t names < <(echo "$all" | grep -v SHA256SUMS | sed -E 's/\.part[0-9]+$//' | sort -u)
else
    names=()
    for e in "$@"; do
        case $e in logs|log_bay) names+=("$e.tar.zst") ;; *) names+=("data_bench__$e.tar.zst") ;; esac
    done
fi

tmp=$(mktemp -d -p .)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL -o "$tmp/SHA256SUMS" "$URL/SHA256SUMS" || rm -f "$tmp/SHA256SUMS"
mkdir -p data_bench
for n in "${names[@]}"; do
    echo "fetch $n"
    files=$(echo "$all" | grep -xE "$(echo "$n" | sed 's/\./\\./g')(\.part[0-9]+)?" || true)
    [ -n "$files" ] || { echo "not on the release: $n (see --list)"; exit 1; }
    for f in $files; do curl -fL --retry 3 -o "$tmp/$f" "$URL/$f"; done
    if [ -f "$tmp/SHA256SUMS" ]; then
        (cd "$tmp" && grep -F " $n" SHA256SUMS | sha256sum -c --quiet -) || { echo "checksum failed: $n"; exit 1; }
    fi
    case $n in data_bench__*) dest=data_bench ;; *) dest=. ;; esac
    cat $(ls "$tmp/$n" "$tmp/$n".part* 2>/dev/null | sort) | zstd -dc | tar -C "$dest" -xf -
    rm -f "$tmp/$n" "$tmp/$n".part*
done
echo done
