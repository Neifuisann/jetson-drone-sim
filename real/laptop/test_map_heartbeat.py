"""python3 -m unittest real.laptop.test_map_heartbeat (NumPy only; no ROS)."""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_map_heartbeat as bench


class MapHeartbeatTest(unittest.TestCase):
    def setUp(self):
        # One occupied cell whose lower extreme was lost in the mean; one singleton.
        self.pts = np.array([[0., .25], [.015625, .265625], [.5, .5]], np.float32)
        self.poses = np.zeros((1, 4))

    def test_centroid_replay(self):
        g = bench.GridMap.build(self.pts.astype(float))
        replay = bench.from_archive(dict(vars(g), poses=self.poses)).build()
        for name in bench.FIELDS:
            np.testing.assert_array_equal(getattr(g, name), getattr(replay, name))

    def test_invalid_scan_sizes(self):
        with self.assertRaises(ValueError):
            bench.from_archive(dict(pts=self.pts, n=np.array([2]), poses=self.poses))

    def test_full_return_includes_wall_index(self):
        g = bench.from_archive(dict(pts=self.pts, n=np.array([3]), poses=self.poses)).build()
        bench._thick_wall_tables_of(g)
        before = bench.fingerprint(g)
        g._thick_tables[1][0, 0] ^= True
        self.assertNotEqual(before, bench.fingerprint(g))

    def test_all_modes_match_with_numpy(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.npz"
            np.savez(path, pts=self.pts, n=np.array([3]), poses=self.poses)
            out = subprocess.check_output([sys.executable, bench.__file__, str(path),
                                           "--repeat", "1", "--backend", "numpy"])
        rows = list(csv.DictReader(out.decode().splitlines()))
        self.assertEqual([r["mode"] for r in rows], list(bench.MODES))
        self.assertEqual(len({r["sha256"] for r in rows}), 1)
        for r in rows:
            self.assertEqual(r["saved_fields_equal"], "")
            self.assertGreater(int(r["ticks"]), 0)
            self.assertGreaterEqual(float(r["ready_ms"]), float(r["build_ms"]))
