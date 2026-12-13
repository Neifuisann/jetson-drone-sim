#!/bin/bash
# Fetch the data that scripts/data_upload.sh put on the GitHub release "data-bench"
# (recordings, flight ulogs) into this checkout, e.g. on a cloud machine.
#
#   scripts/data_fetch.sh --list                     # asset names and sizes
#   scripts/data_fetch.sh flight_20261212_2000 fclog # only these data_bench entries
#   scripts/data_fetch.sh logs log_bay               # sim ulogs, real flight logs
#   scripts/data_fetch.sh --all                      # everything, ~20 GB on 2026-12-13
#
# data_bench/<entry> lands in data_bench/, logs in logs/, log_bay in ./log_bay
# (the laptop keeps it in ~/Documents/log_bay). Needs gh with access to the private repo
# (gh auth login, or GH_TOKEN set) and zstd. Fetch only what the task needs: the
# largest entry, rec_20261204_131232, is 5 GB.
set -e
cd "$(dirname "$0")/.."
REPO=Neifuisann/jetson-drone-sim
TAG=data-bench
command -v zstd >/dev/null || { echo "install zstd first (apt-get install -y zstd)"; exit 1; }

if [ "$1" = --list ] || [ $# = 0 ]; then
    gh release view "$TAG" -R "$REPO" --json assets -q '.assets[] | "\(.size/1e6|floor) MB\t\(.name)"'
    [ $# = 0 ] && echo "usage: $0 --list | --all | <entry>..."
    exit 0
fi
if [ "$1" = --all ]; then
    mapfile -t names < <(gh release view "$TAG" -R "$REPO" --json assets -q '.assets[].name' |
        grep -v SHA256SUMS | sed -E 's/\.part[0-9]+$//' | sort -u)
else
    names=()
    for e in "$@"; do
        case $e in logs|log_bay) names+=("$e.tar.zst") ;; *) names+=("data_bench__$e.tar.zst") ;; esac
    done
fi

tmp=$(mktemp -d -p .)
trap 'rm -rf "$tmp"' EXIT
gh release download "$TAG" -R "$REPO" -p SHA256SUMS -D "$tmp" 2>/dev/null || true
mkdir -p data_bench
for n in "${names[@]}"; do
    echo "fetch $n"
    gh release download "$TAG" -R "$REPO" -p "$n" -p "$n.part*" -D "$tmp" --clobber
    if [ -f "$tmp/SHA256SUMS" ]; then
        (cd "$tmp" && grep -F " $n" SHA256SUMS | sha256sum -c --quiet -) || { echo "checksum failed: $n"; exit 1; }
    fi
    case $n in data_bench__*) dest=data_bench ;; *) dest=. ;; esac
    cat $(ls "$tmp/$n" "$tmp/$n".part* 2>/dev/null | sort) | zstd -dc | tar -C "$dest" -xf -
    rm -f "$tmp/$n" "$tmp/$n".part*
done
echo done
