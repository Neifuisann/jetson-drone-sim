#!/usr/bin/env python3
"""Where does a node's CPU time go, over ALL its threads? A sampling profiler for cpu_bench.py --wrap (cProfile sees one thread only).

  scripts/ros.sh python3 real/laptop/analysis/cpu_bench.py --src new=real/jetson --repeat 1 --wrap real/laptop/analysis/thread_prof.py --nodes sup
  -> <folder of this file>/<node>.threads.txt, or $THREAD_PROF_DIR/<node>.threads.txt

Every 4 ms each thread's CPU clock is read and what it used since the last look is booked on the Python line it is at now. That is rough for
a single call and good over a minute. The profiler itself costs about 2 % of a core, booked under "thread_prof".
"""
import collections
import os
import runpy
import signal
import sys
import threading
import time

out = os.path.join(os.environ.get("THREAD_PROF_DIR") or os.path.dirname(os.path.abspath(sys.argv[1])), os.path.basename(sys.argv[1]) + ".threads.txt")
sys.argv = sys.argv[2:]
leaf, cum, per = collections.Counter(), collections.Counter(), collections.Counter()
T0 = time.time()


def sample():
    last = {}
    while True:
        time.sleep(0.004)
        fr = sys._current_frames()
        for t in threading.enumerate():
            f = fr.get(t.ident)
            if f is None:
                continue
            try:
                c = time.clock_gettime(time.pthread_getcpuclockid(t.ident))
            except (OSError, OverflowError):
                continue
            d, last[t.ident] = c - last.get(t.ident, c), c
            if d <= 0:
                continue
            tgt = getattr(getattr(t, "_target", None), "__name__", "") or t.name
            per[tgt] += d
            seen = set()
            leaf[(tgt, "%s:%d %s" % (os.path.basename(f.f_code.co_filename), f.f_lineno, f.f_code.co_name))] += d
            while f is not None:
                k = (tgt, "%s %s" % (os.path.basename(f.f_code.co_filename), f.f_code.co_name))
                if k not in seen:
                    seen.add(k)
                    cum[k] += d
                f = f.f_back


def bye(*_a):
    w = time.time() - T0
    with open(out, "w") as fo:
        fo.write("%.0f s, %% of a core by thread\n" % w)
        for k, v in per.most_common(12):
            fo.write("  %6.2f  %s\n" % (100 * v / w, k))
        for name, c in (("functions, with what they call", cum), ("lines", leaf)):
            fo.write("\n%s\n" % name)
            for (t, k), v in c.most_common(60):
                fo.write("  %6.2f  %-18s %s\n" % (100 * v / w, t[:18], k))
    os._exit(0)


signal.signal(signal.SIGUSR1, bye)
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
threading.Thread(target=sample, name="thread_prof", daemon=True).start()
runpy.run_path(sys.argv[0], run_name="__main__")
