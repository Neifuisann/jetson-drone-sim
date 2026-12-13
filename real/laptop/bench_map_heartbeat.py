#!/usr/bin/env python3
"""Offline first-map heartbeat benchmark, no ROS, flight data link or hardware.

  python3 real/laptop/bench_map_heartbeat.py data_bench/flight_*/vio_px4/selfmap_*.npz \
      --backend opencv --repeat 4 > results.csv

Each trial is a fresh interpreter, not a cold filesystem. scan_loc and NumPy
are already imported like the live supervisor. Modes: current build thread,
backend imports moved to startup, tiny four-point GridMap.build at startup,
and a fresh spawned child returning the whole indexed map to a worker thread.
Prewarm time is separate. Ready time includes launch, compressed save to local
temporary storage, indexing and any process return/shutdown but not checks.

Saved maps have cell means, not original scans. Replay one point per singleton
and two per occupied cell. Reject fixtures that fail to reproduce the geometry.
Or pass an NPZ with pts[N,2] in map coordinates, n[K] integer scan lengths
and poses[K,4] (stamp,x,y,yaw). The periodic Python wakeup measures only
scheduling, not EV or ROS performance.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from pos_supervisor import SelfMap, _thick_wall_tables_of  # noqa: E402
from scan_loc import GridMap  # noqa: E402

MODES = ("cold", "imports", "tiny", "spawn")
FIELDS = ("origin", "res", "occ", "cellpt", "dist", "near", "normal", "linear")
clock = time.monotonic


def from_archive(ref):
    poses = ref["poses"]
    if poses.ndim != 2 or poses.shape[1] != 4 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("expected one (stamp,x,y,yaw) row per scan")
    model = SelfMap()
    model.poses = list(map(tuple, poses))
    if "pts" in ref:
        points, n = ref["pts"], ref["n"]
        if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
                or n.shape != (len(poses),) or n.dtype.kind not in "iu"
                or np.any(n <= 0) or n.sum() != len(points)):
            raise ValueError("expected finite XY points and matching positive scan lengths")
        model.pts = np.split(points, np.cumsum(n)[:-1])
        return model
    cells, occ = ref["cellpt"], ref["occ"]
    if not occ.any() or float(ref["res"]) != 0.05:
        raise ValueError("need a nonempty 5 cm self-map and poses")
    hits = cells[occ]
    single = cells[~occ & np.any(cells != 0, axis=-1)]
    points = np.concatenate((hits, hits, single))
    # GridMap pads the data minima by 2 m. If the extreme was averaged
    # away, reflect one pair about its mean to restore that axis minimum.
    for axis, low in enumerate(ref["origin"] + 2.0):
        if points[:, axis].min() > low:
            i = hits[:, axis].argmin()
            points[i, axis] = low
            points[i + len(hits), axis] = 2 * hits[i, axis] - low
    model.pts = np.array_split(points, len(poses))
    return model


def backend_setup(backend):
    # Hide unavailable options in this one-use interpreter, preserving the
    # production GridMap.build selection order. Never label a fallback as cv2.
    if backend in ("numpy", "opencv"):
        sys.modules["scipy"] = None
    if backend == "numpy":
        sys.modules["cv2"] = None


def prewarm(backend, mode):
    if mode == "tiny":
        GridMap.build(np.array([[0., 0.], [0., 0.], [.1, .1], [.1, .1]]))
    elif mode == "imports":
        if backend == "scipy":
            from scipy import ndimage  # noqa: F401
        elif backend == "opencv":
            import cv2  # noqa: F401


def build(model, filename, backend):
    start = clock()
    backend_setup(backend)
    g = model.build()
    built = clock()
    if g is None:
        raise RuntimeError(model.info)
    g.save(filename, **g.extra)
    saved = clock()
    _thick_wall_tables_of(g)
    indexed = clock()
    actual = "scipy" if sys.modules.get("scipy.ndimage") else "opencv" if sys.modules.get("cv2") else "numpy"
    if actual != backend:
        raise RuntimeError("requested %s but used %s; check dependencies" % (backend, actual))
    version = sys.modules[{"opencv": "cv2"}.get(actual, actual)].__version__
    return g, (start, built, saved, indexed), version


def send_map(tx, *args):
    with tx:
        tx.send(build(*args))


def work(mode, *args):
    if mode != "spawn":
        return build(*args) + (clock(),)
    ctx = mp.get_context("spawn")
    rx, tx = ctx.Pipe(duplex=False)
    child = ctx.Process(target=send_map, args=(tx,) + args)
    with rx, tx:
        child.start()
        tx.close()
        try:
            result = rx.recv()
        finally:
            child.join()
    return result + (clock(),)


def fingerprint(g):
    h = hashlib.sha256()
    values = [getattr(g, k) for k in FIELDS] + [g.extra["poses"], g.extra["rmax"]] + list(g._thick_tables)
    for value in values:
        a = np.asarray(value)
        h.update(str((a.shape, a.dtype.str)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def trial(path, mode, backend, period):
    with np.load(path, allow_pickle=False) as ref:
        model = from_archive(ref)
        expected = {} if "pts" in ref else {k: ref[k] for k in FIELDS}
    point_count = sum(map(len, model.pts))
    backend_setup(backend)
    before = clock()
    prewarm(backend, mode)
    warm = clock() - before
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(max_workers=1) as pool:
        start = clock()
        future = pool.submit(work, mode, model, os.path.join(d, "map.npz"), backend)
        ticks = [start]
        deadline = start + period
        skipped = 0
        while True:
            time.sleep(max(0., deadline - clock()))
            now = clock()
            ticks.append(now)
            missed = max(0, int((now - deadline) / period))
            skipped += missed
            deadline += (missed + 1) * period
            if future.done():
                break
        g, stages, version, ready = future.result()
    for key in ("origin", "res", "occ", "cellpt"):
        if expected and not np.array_equal(getattr(g, key), expected[key]):
            raise ValueError("%s: centroid replay did not reproduce %s" % (path, key))
    row = dict(map=Path(path).name, backend=backend, version=version, mode=mode,
               cells=int(g.occ.sum()), points=point_count,
               tick_ms=period * 1000, ticks=len(ticks) - 1, skipped=skipped,
               max_gap_ms=round(max(np.diff(ticks)) * 1000, 3), prewarm_ms=round(1000 * warm, 3))
    for name, delta in zip(("launch", "build", "save", "index"), np.diff((start,) + stages)):
        row[name + "_ms"] = round(1000 * delta, 3)
    row["return_ms"] = round(1000 * (ready - stages[-1]), 3)
    row["ready_ms"] = round(1000 * (ready - start), 3)
    row["saved_fields_equal"] = all(np.array_equal(getattr(g, k), v) for k, v in expected.items()) if expected else None
    row["sha256"] = fingerprint(g)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("maps", nargs="+")
    p.add_argument("--backend", choices=("numpy", "scipy", "opencv"), default="numpy")
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--tick-ms", type=float, default=5.)
    p.add_argument("--trial", choices=MODES, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.repeat < 1 or not 0 < a.tick_ms <= 1000:
        p.error("need repeat >= 1 and tick-ms in (0, 1000]")
    if a.trial:
        print(json.dumps(trial(a.maps[0], a.trial, a.backend, a.tick_ms / 1000)))
        return
    writer = None
    for path in a.maps:
        digest = None
        for i in range(a.repeat):
            # Rotate first/last positions to spread unrelated host load.
            for j in range(len(MODES)):
                mode = MODES[(i + j) % len(MODES)]
                cmd = [sys.executable, __file__, path, "--backend", a.backend, "--trial", mode,
                       "--tick-ms", str(a.tick_ms)]
                row = json.loads(subprocess.check_output(cmd))
                if digest is not None and digest != row["sha256"]:
                    raise RuntimeError("different output map in %s/%s" % (path, mode))
                digest = row["sha256"]
                row["repeat"] = i + 1
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
