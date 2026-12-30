#!/usr/bin/env bash
# Laptop test of PX4's real clock filter (src/lib/timesync/Timesync.cpp) with the gains uxrce_dds_client uses. Why: docs/journal/2026-12-30_vio-first.md
# Usage: real/firmware/px4_kakuteh7/timesync_test/run.sh [PX4 tree, default ~/src/px4_v118_test] [alpha beta]
#   Without gains it takes them from the tree: uxrce_dds_client.h, or the stock 0.003. PASS = never more than 3 ms wrong in 7 cases x 40 runs.
set -e
T=${1:-$HOME/src/px4_v118_test}; H=$(cd "$(dirname "$0")" && pwd); B=$(mktemp -d); trap 'rm -rf "$B"' EXIT
mkdir -p "$B"/{drivers,uORB/topics}; cp "$T"/src/lib/timesync/Timesync.{cpp,hpp} "$H/clock_sync.cpp" "$B"
cat > "$B/drivers/drv_hrt.h" <<'H'
#pragma once
#include <cstdint>
#include <cmath>
#include <ctime>
using hrt_abstime = uint64_t;
hrt_abstime hrt_absolute_time();
namespace time_literals { constexpr uint64_t operator""_ms(unsigned long long x) { return x * 1000; } }
#define PX4_DEBUG(...)
#define ORB_ID(x) 0
H
printf '#pragma once\nnamespace uORB { template<class T> struct PublicationMulti { PublicationMulti(int) {} void publish(const T &) {} }; }\n' > "$B/uORB/PublicationMulti.hpp"
cat > "$B/uORB/topics/timesync_status.h" <<'H'
#pragma once
#include <cstdint>
struct timesync_status_s { static constexpr uint8_t SOURCE_PROTOCOL_UNKNOWN = 0, SOURCE_PROTOCOL_DDS = 2; uint64_t timestamp, remote_timestamp; int64_t observed_offset, estimated_offset; uint32_t round_trip_time; uint8_t source_protocol; };
H
g++ -std=c++17 -O2 -w -I"$B" "$B/clock_sync.cpp" "$B/Timesync.cpp" -o "$B/t"
if [ $# -ge 3 ]; then "$B/t" "$2" "$3" 0; exit; fi
g=$(sed -n 's/.*Timesync _timesync{[^,}]*, *\([0-9.]*\), *\([0-9.]*\)}.*/\1 \2/p' "$T/src/modules/uxrce_dds_client/uxrce_dds_client.h")
echo "gains: ${g:=0.003 0.003}"; "$B/t" $g 1
