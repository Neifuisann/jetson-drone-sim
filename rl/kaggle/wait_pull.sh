#!/bin/bash
# Wait for a Kaggle kernel run to end, then pull its output and print the GPU quota used.
#   rl/kaggle/wait_pull.sh <slug> <out dir> [check every s, default 600]
# Meant to run in the background (one status call per interval, nothing else), so a multi-hour
# run needs no attention until it ends. The quota line gives the hours this account has used.
set -e
slug=$1; out=$2; every=${3:-600}
user=neifuisan
mkdir -p "$out"
while true; do
	s=$(kaggle kernels status "$user/$slug" 2>&1 | tail -1)
	case "$s" in
	*COMPLETE*|*ERROR*|*CANCEL*|*complete*|*error*|*cancel*) break ;;
	esac
	sleep "$every"
done
echo "$(date -Is) $s"
kaggle kernels output "$user/$slug" -p "$out" -o > "$out/pull.log" 2>&1 || true
# outputs land under run/ (the kernel's /kaggle/working/run)
ls -la "$out" "$out/run" 2>/dev/null | head -40
kaggle quota 2>&1 | head -4
