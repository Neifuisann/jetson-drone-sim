#!/usr/bin/env bash
# Build libdrone_gpu_cpu.so (C++ versions of the hot NumPy loops, no CUDA) on this machine, check it, then put it in place.
#   ~/drone_ws/scripts/gpu/build_native.sh          sync.sh calls it after every sync; nothing happens while the sources are unchanged
#   touch ~/drone_ws/scripts/gpu/.no_native         back to NumPy (the library is removed), rm to allow it again
# Built and tested in a copy: running nodes keep the library they loaded, and one that fails selftest.py never gets here.
set -e
cd "$(dirname "$0")"
LIB=libdrone_gpu_cpu.so
if [ -e .no_native ]; then rm -f "$LIB"; echo "native kernels: off (.no_native)"; exit 0; fi
if [ -e "$LIB" ] && make -q cpu 2>/dev/null; then echo "native kernels: up to date"; exit 0; fi
T=$(mktemp -d ../.gpu_build.XXXXXX)
trap 'rm -rf "$T"' EXIT
mkdir "$T/gpu"
cp -r Makefile include src ./*.py "$T/gpu/"
if ! nice -n 10 make -s -C "$T/gpu" cpu; then
	rm -f "$LIB"          # the old one belongs to older sources
	echo "native kernels: BUILD FAILED, the nodes stay on NumPy" >&2
	exit 1
fi
if PYTHONPATH="$PWD/.." nice -n 5 python3 "$T/gpu/selftest.py"; then
	mv "$T/gpu/$LIB" "$LIB"
	echo "native kernels: installed, used from the next start of the nodes"
else
	rm -f "$LIB"
	echo "native kernels: SELF-TEST FAILED, the nodes stay on NumPy" >&2
	exit 1
fi
