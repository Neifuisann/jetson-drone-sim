#!/bin/bash
# Move the Jetson's clock by a number of seconds. install_clock.sh copies this to /usr/local/sbin/drone-set-clock (root-owned) and
# allows exactly that program without a password, so the laptop can set the clock at every connect (real/laptop/field_start.sh --clock).
# Usage: sudo -n /usr/local/sbin/drone-set-clock <seconds to add, e.g. 1198699.05 or -3.2>
#   - an offset, not a date: the time the ssh call takes does not count
#   - only accepts a result between 2026-12-01 and 2036
#   - refreshes systemd-timesyncd's saved time. Without that every boot started at 2026-12-09 17:36 again (no RTC battery) and files of
#     different days got the same names; now a boot starts at the last sync
#   - restarts belly-cam after a jump over 5 s: its recorder stalls at 0 B (2026-12-16)
# OpenVINS resets on a clock jump: stop VIO first (field_start.sh does, and only while the FC is disarmed).
set -eu
PATH=/usr/sbin:/usr/bin:/sbin:/bin
OFF=${1:-}
[ $# -eq 1 ] && [[ "$OFF" =~ ^-?[0-9]{1,10}(\.[0-9]{1,6})?$ ]] || { echo "usage: drone-set-clock <seconds to add>" >&2; exit 2; }
T=$(awk -v t="$(date +%s.%N)" -v o="$OFF" 'BEGIN { v = t + o; if (v < 1796058000 || v > 2082758400) exit 1; printf "%.3f", v }') || { echo "refused: the result is not between 2026-12-01 and 2036" >&2; exit 3; }
date -u -s "@$T" >/dev/null
[ -e /var/lib/systemd/timesync/clock ] && touch /var/lib/systemd/timesync/clock
if awk -v o="$OFF" 'BEGIN { exit !(o > 5 || o < -5) }'; then systemctl try-restart belly-cam 2>/dev/null || true; fi
echo "clock set: $(date '+%Y-%m-%d %H:%M:%S')"
