#!/usr/bin/env bash
# Reproducible build of patched AM32 v2.22 for MicoAir 70A 4-in-1 (target F4A_4IN1_F421, AT32F421).
#
# Usage:
#   real/firmware/am32_micoair_f421/build.sh [--target F4A_4IN1_F421] [--src /dev/shm/am32_src] [--out /tmp/am32_out]
#
# Why each default is what it is:
# - UPSTREAM_COMMIT=3863f9dfd9132cc0f6d42dce5dede49faa72c8ca (tag v2.22): matches the exact
#   AM32 v2.22 firmware currently on the MicoAir 70A 4-in-1 ESC (2026-12-15 log13) and keeps
#   the build deterministic.
# - SRC_DIR=/dev/shm/am32_src: builds in RAM tmpfs because NVMe / is ~96% full (~6 GiB free)
#   and upstream trees are gitignored (never committed to this repo).
# - OUT_DIR=/tmp/am32_out: keeps compiled .hex/.bin artifacts outside the git working tree
#   (firmware binaries are gitignored).
# - TARGET=F4A_4IN1_F421: official AM32 target for MicoAir 55A/70A 4-in-1 AT32F421 ESCs.
# - ARM_SDK_PREFIX: auto-detected from PATH or ~/opt/gcc-arm-none-eabi-*/bin/arm-none-eabi-
#   (verified with gcc-arm-none-eabi-10-2020-q4-major).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${SCRIPT_DIR}/am32_v2.22_f4a_4in1_f421_adc_fix.patch"

UPSTREAM_URL="https://github.com/am32-firmware/AM32.git"
UPSTREAM_TAG="v2.22"
UPSTREAM_COMMIT="3863f9dfd9132cc0f6d42dce5dede49faa72c8ca"

TARGET="F4A_4IN1_F421"
SRC_DIR="/dev/shm/am32_src"
OUT_DIR="/tmp/am32_out"
ARM_PREFIX="${ARM_SDK_PREFIX:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="$2"; shift 2 ;;
        --src)    SRC_DIR="$2"; shift 2 ;;
        --out)    OUT_DIR="$2"; shift 2 ;;
        --prefix) ARM_PREFIX="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ ! -f "$PATCH_FILE" ]]; then
    echo "ERROR: patch not found: $PATCH_FILE" >&2
    exit 1
fi

# Locate arm-none-eabi-gcc toolchain
if [[ -z "$ARM_PREFIX" ]]; then
    if command -v arm-none-eabi-gcc >/dev/null 2>&1; then
        ARM_PREFIX="$(dirname "$(command -v arm-none-eabi-gcc)")/arm-none-eabi-"
    else
        for cand in "$HOME"/opt/gcc-arm-none-eabi-*/bin/arm-none-eabi-gcc /opt/gcc-arm-none-eabi-*/bin/arm-none-eabi-gcc; do
            if [[ -x "$cand" ]]; then
                ARM_PREFIX="${cand%gcc}"
                break
            fi
        done
    fi
fi

if [[ -z "$ARM_PREFIX" || ! -x "${ARM_PREFIX}gcc" ]]; then
    echo "ERROR: arm-none-eabi-gcc not found. Install it or pass --prefix /path/to/arm-none-eabi-" >&2
    exit 1
fi

echo "Toolchain : ${ARM_PREFIX}gcc ($("${ARM_PREFIX}gcc" --version | head -n 1))"
echo "Source dir: ${SRC_DIR}"
echo "Output dir: ${OUT_DIR}"
echo "Target    : ${TARGET}"
echo "Base      : AM32 ${UPSTREAM_TAG} (${UPSTREAM_COMMIT})"

# Clone upstream AM32 if absent, then reset cleanly to pinned v2.22 commit
if [[ ! -d "${SRC_DIR}/.git" ]]; then
    mkdir -p "$(dirname "$SRC_DIR")"
    git clone --filter=blob:none "$UPSTREAM_URL" "$SRC_DIR"
fi

git -C "$SRC_DIR" reset --hard -q
git -C "$SRC_DIR" clean -fdq
git -C "$SRC_DIR" checkout -q "$UPSTREAM_COMMIT"

ACTUAL_COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_COMMIT" != "$UPSTREAM_COMMIT" ]]; then
    echo "ERROR: expected commit ${UPSTREAM_COMMIT}, got ${ACTUAL_COMMIT}" >&2
    exit 1
fi

echo "Applying patch: $(basename "$PATCH_FILE")"
git -C "$SRC_DIR" apply --check "$PATCH_FILE"
git -C "$SRC_DIR" apply "$PATCH_FILE"

echo "Building ${TARGET}..."
make -C "$SRC_DIR" clean >/dev/null
make -C "$SRC_DIR" ARM_SDK_PREFIX="$ARM_PREFIX" "$TARGET"

mkdir -p "$OUT_DIR"
HEX_SRC="${SRC_DIR}/obj/AM32_${TARGET}_2.22.hex"
BIN_SRC="${SRC_DIR}/obj/AM32_${TARGET}_2.22.bin"
ELF_SRC="${SRC_DIR}/obj/AM32_${TARGET}_2.22.elf"

if [[ ! -f "$HEX_SRC" || ! -f "$BIN_SRC" ]]; then
    echo "ERROR: expected outputs not found: $HEX_SRC" >&2
    exit 1
fi

cp -f "$HEX_SRC" "$BIN_SRC" "$OUT_DIR/"
echo
echo "=== Build complete ==="
ls -lh "${OUT_DIR}/AM32_${TARGET}_2.22.hex" "${OUT_DIR}/AM32_${TARGET}_2.22.bin"
sha256sum "${OUT_DIR}/AM32_${TARGET}_2.22.hex" "${OUT_DIR}/AM32_${TARGET}_2.22.bin"
echo
echo "FILE_NAME header in ELF (must match bootloader target):"
"${ARM_PREFIX}objdump" -s -j .file_name "$ELF_SRC" | tail -n +4
