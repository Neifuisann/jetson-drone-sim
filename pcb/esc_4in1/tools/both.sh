#!/bin/bash
set -eu
tools/run.sh esc "$@" & a=$!
tools/run.sh power "$@" & b=$!
wait $a
wait $b
python3 tools/issues.py esc power|head -45
