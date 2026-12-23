#!/usr/bin/env bash
# Usage: real/firmware/px4_kakuteh7/param_flash_test/run.sh [<PX4 tree>]    (test_param_flash.c says what it checks)
# Builds with stand-in NuttX headers in a temporary folder; the PX4 tree is only read. 32-bit addresses, so -no-pie and MAP_FIXED.
set -e
T="${1:-$HOME/src/px4_v118_test}"; HERE="$(cd "$(dirname "$0")" && pwd)"; W="$(mktemp -d)"; trap 'rm -r "$W"' EXIT
mkdir -p "$W/px4_platform_common" "$W/nuttx"
printf '#pragma once\n#define __EXPORT\n#define __BEGIN_DECLS\n#define __END_DECLS\n#define OK 0\n' > "$W/px4_platform_common/defines.h"
printf '#pragma once\n' | tee "$W/px4_platform_common/posix.h" "$W/nuttx/progmem.h" > "$W/board_config.h"
printf '#pragma once\n#define begin_packed_struct\n#define end_packed_struct __attribute__((packed))\n' > "$W/nuttx/compiler.h"
cat > "$W/crc32.h" <<'H'
#pragma once
#include <stdint.h>
#include <stddef.h>
static inline uint32_t crc32(const uint8_t *p, size_t n) { uint32_t c = 0; while (n--) { c ^= *p++; for (int i = 0; i < 8; i++) { c = c >> 1 ^ (c & 1 ? 0xEDB88320u : 0); } } return c; }
H
cp "$T/src/lib/parameters/flashparams/flashfs32.c" "$T/src/lib/parameters/flashparams/flashfs.h" "$HERE/test_param_flash.c" "$W/"
gcc -O1 -w -DCONFIG_ARCH_HAVE_PROGMEM -I"$W" "$W/test_param_flash.c" -o "$W/t"
"$W/t"
