#!/bin/bash
# One time on the Jetson: let the laptop set the clock without a password (drone_set_clock.sh says why and what it may do).
#   ssh -t jetson 'sudo bash ~/drone_ws/scripts/install_clock.sh'            undo: ... install_clock.sh --undo
set -euo pipefail
BIN=/usr/local/sbin/drone-set-clock; RULE=/etc/sudoers.d/drone-clock; U=${SUDO_USER:-neifui}
[ "$(id -u)" = 0 ] || { echo "needs root: sudo bash $0" >&2; exit 1; }
if [ "${1:-}" = --undo ]; then rm -f "$BIN" "$RULE"; echo "removed $BIN and $RULE"; exit 0; fi
install -o root -g root -m 755 "$(cd "$(dirname "$0")" && pwd)/drone_set_clock.sh" "$BIN"
T=$(mktemp); trap 'rm -f "$T"' EXIT
echo "$U ALL=(root) NOPASSWD: $BIN" > "$T"
visudo -cf "$T" >/dev/null || { echo "sudoers rule not valid, nothing changed" >&2; exit 1; }
install -o root -g root -m 440 "$T" "$RULE"
echo "installed: $BIN can run without a password (only this program)"
