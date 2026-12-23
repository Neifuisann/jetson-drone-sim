#!/usr/bin/env bash
# The regression tests, with everything they need set up.
#   scripts/test.sh                     all of real/laptop and rl/tests (1001 tests, 5-6 min at nice)
#   scripts/test.sh quick               the ones closest to the flight code (about 1 min): run them after every small change
#   scripts/test.sh -k map_lock         any pytest arguments: a name, a file, --durations=10 ...
#   scripts/test.sh real/laptop/test_map_lock.py -x
# Sets up:
#   - ROS 2 and our workspace (scripts/env.sh); QT_QPA_PLATFORM=offscreen, so console tests open no window
#   - FLIGHT_NO_AUTO_AP=1: a console built in a test must not switch the laptop's Wi-Fi to the drone
#   - rl/.torch on the path if it is there: rl/tests/test_obs.py and the GRU tests need torch. Without it they are left out, and
#     this script says so. Install: docs/rl-policy.md
# Runs from any folder. Real-time tests can fail on a laptop busy with a simulation: run the failed file again on its own.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
source scripts/env.sh
export QT_QPA_PLATFORM=offscreen FLIGHT_NO_AUTO_AP=1 MAVLINK20=1
SKIP=()
if [ -d rl/.torch/torch ]; then
	export PYTHONPATH="$PWD/rl/.torch${PYTHONPATH:+:$PYTHONPATH}"
elif ! python3 -c "import torch" 2>/dev/null; then
	echo "no torch (rl/.torch): rl/tests/test_obs.py left out, some tests will be skipped"
	SKIP=(--ignore=rl/tests/test_obs.py)
fi
L=real/laptop
if [ "$1" = quick ]; then
	shift
	set -- $L/test_map_lock.py $L/test_rth_hardening.py $L/test_supervisor_*.py $L/test_gauss_odom.py $L/test_long_route.py $L/test_position_status.py "$@"
else
	have=0
	for a in "$@"; do [[ "$a" == *.py* || -d "$a" ]] && have=1; done
	[ $have = 1 ] || set -- $L rl/tests "$@"
fi
exec python3 -m pytest -q "${SKIP[@]}" "$@"
