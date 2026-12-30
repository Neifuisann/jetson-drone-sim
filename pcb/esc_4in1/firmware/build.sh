#!/usr/bin/env bash
# Build a matched pair from pinned AM32 sources. Uses isolated work copies to leave the
# two checkouts (including any local changes) alone. Never programs a device.
# Usage: firmware/build.sh AM32_checkout bootloader_checkout empty_output_dir
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?supply AM32 v2.22 checkout}
loader=${2:?supply AM32-bootloader checkout}
out=${3:?supply new output directory outside this repo}
tool=${ARM_SDK_PREFIX:-arm-none-eabi-}
apprev=3863f9dfd9132cc0f6d42dce5dede49faa72c8ca
blrev=a9f0672d694c0c23545d93bda97911f1d03dee22
command -v "${tool}gcc"
mkdir "$out"
out=$(realpath "$out")
mkdir "$out/app"
git -C "$src" archive "$apprev" | tar -x -C "$out/app"
git clone -q --no-checkout "$loader" "$out/bl"
git -C "$out/bl" checkout -q --detach "$blrev"
cd "$out/app"
git apply "$here/../../../real/firmware/am32_micoair_f421/am32_v2.22_f4a_4in1_f421_adc_fix.patch"
git apply "$here/esc.patch"
make -j4 ARM_SDK_PREFIX="$tool" MACHIMITO_F421
make -C "$out/bl" -j4 ARM_SDK_PREFIX="$tool" AM32_F421_BOOTLOADER_PA2
cp obj/AM32_MACHIMITO_F421_2.22.hex "$out/"
cp "$out/bl/obj/AM32_F421_BOOTLOADER_PA2_V20.hex" "$out/"
cd "$out"
python3 "$here/check_hex.py" "$out"
sha256sum ./*.hex | tee SHA256SUMS
