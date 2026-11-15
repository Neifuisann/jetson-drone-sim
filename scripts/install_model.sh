#!/usr/bin/env bash
# Link the custom drone model, world and PX4 settings file from sim/ into the PX4 tree, apply
# the PX4 patches in sim/patches, then rebuild so PX4 picks them up. Safe to re-run (for example after re-cloning or updating PX4).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4="$ROOT/PX4-Autopilot"
GZ="$PX4/Tools/simulation/gz"
AIRFRAMES="$PX4/ROMFS/px4fmu_common/init.d-posix/airframes"

link() { # link <source> <destination>
	if [[ -e "$2" && ! -L "$2" ]]; then
		echo "refusing to replace $2: it exists and is not a link" >&2
		exit 1
	fi
	ln -sfn "$1" "$2"
	echo "linked ${2#"$PX4"/} -> ${1#"$ROOT"/}"
}

for model in "$ROOT"/sim/models/*/; do
	link "${model%/}" "$GZ/models/$(basename "$model")"
done
for world in "$ROOT"/sim/worlds/*.sdf; do
	link "$world" "$GZ/worlds/$(basename "$world")"
done
for airframe in "$ROOT"/sim/airframes/*_gz_*; do
	name="$(basename "$airframe")"
	link "$airframe" "$AIRFRAMES/$name"
	if ! grep -qx "[[:space:]]*$name" "$AIRFRAMES/CMakeLists.txt"; then
		# PX4 only installs airframes listed in this file; add ours after the last stock gz quad.
		sed -i "/^\t4021_gz_x500_flow\$/a\\	$name" "$AIRFRAMES/CMakeLists.txt"
		grep -qx "[[:space:]]*$name" "$AIRFRAMES/CMakeLists.txt" \
			|| { echo "could not add $name to airframes/CMakeLists.txt" >&2; exit 1; }
		echo "registered $name in airframes/CMakeLists.txt"
	fi
done

for patch in "$ROOT"/sim/patches/px4-*.patch; do
	[[ -e "$patch" ]] || continue
	if git -C "$PX4" apply --reverse --check "$patch" 2>/dev/null; then
		echo "patch already applied: ${patch#"$ROOT"/}"
	else
		git -C "$PX4" apply "$patch"
		echo "applied ${patch#"$ROOT"/}"
	fi
done

if [[ "${1:-}" != "--no-build" ]]; then
	# Build without ROS in the environment (see scripts/sim.sh for why).
	env -u ROS_DISTRO -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH \
		PATH="$(printf '%s' "$PATH" | tr ':' '\n' | { grep -v '^/opt/ros/' || true; } | paste -sd: -)" \
		make -C "$PX4" px4_sitl_default
fi
