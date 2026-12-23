#!/bin/bash
# Laptop test of PX4's real CRSF parser (src/lib/rc/crsf.cpp) against lost UART bytes. Why: docs/kakute-h7.md "Receiver bytes lost".
# Usage: real/firmware/px4_kakuteh7/crsf_rx_test/run.sh [PX4 tree, default ~/src/px4_v118_test]
#   link_rate      a clean ELRS stream through the 600 B UART queue and one read per 4 ms, 37 B (stock) or 300 B at most.
#                  Pass with the patch: "wrong 0.000 %" everywhere and "dropped 0.0 %" on every 300 B line.
#   joined_frames  frames cut at a random byte and joined to the next. Unpatched: wrong channels in about 1 of 270 joins,
#                  patched: about 1 of 5400 (the join falls inside the header). A real frame holding the header bytes still gets in.
set -e
T=${1:-$HOME/src/px4_v118_test}; H=$(cd "$(dirname "$0")" && pwd); B=$(mktemp -d); trap 'rm -rf "$B"' EXIT
cp "$T"/src/lib/rc/{crsf.cpp,crsf.h,common_rc.cpp} "$B"; mkdir -p "$B"/inc/{drivers,px4_platform_common}
printf '#pragma once\n#include <stdint.h>\n' > "$B/inc/drivers/drv_hrt.h"
printf '#pragma once\n#define __EXPORT\n#define __BEGIN_DECLS extern "C" {\n#define __END_DECLS }\n' > "$B/inc/px4_platform_common/defines.h"
cat > "$B/common_rc.h" <<'H'
#pragma once
#include <stdint.h>
#include "crsf.h"
struct rc_decode_buf_t { crsf_frame_t crsf_frame; };
extern rc_decode_buf_t rc_decode_buf;
uint8_t crc8_dvb_s2(uint8_t crc, uint8_t a);
uint8_t crc8_dvb_s2_buf(uint8_t *buf, int len);
H
cd "$B"
for t in link_rate joined_frames; do
  g++ -O2 -w -fpermissive -include cstddef -I inc -I . -o $t "$H/$t.cpp" crsf.cpp common_rc.cpp
  echo "== $t"; ./$t
done
