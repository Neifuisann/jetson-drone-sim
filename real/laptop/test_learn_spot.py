"""learn_spot.py: a new take-off spot goes into the map only when it is sure and not where the hall repeats itself (2026-12-25)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learn_spot as ls  # noqa: E402
from test_home_spot import make_map, scan  # noqa: E402

HOME = [[0.0, 0.0]]


def test_when_a_spot_is_learned():
    p = lambda s, x, *o: [(s, (x, 0.0, 0.0))] + [(q, (30.0, 0.0, 0.0)) for q in o]  # noqa: E731
    assert ls.judge(p(0.5, 4.0, 0.2), 9, HOME)[0] == "new"
    assert ls.judge(p(0.5, 0.6, 0.2), 9, HOME)[0] == "known"
    for places, n in ((p(0.5, 4.0, 0.4), 9), (p(0.3, 4.0, 0.0), 9), (p(0.5, 4.0, 0.2), 3), (p(0.5, 7.0, 0.2), 9), (p(0.5, 14.0, 0.2), 9), ([], 9)):
        assert ls.judge(places, n, HOME)[0] == "ask", (places, n)
    assert ls.judge(p(0.5, 7.0, 0.2), 9, [])[0] == "new"


def flight():
    X = np.arange(0.0, 1.8, 0.05)
    return 10.0 + 0.1 * np.arange(len(X)), [scan(x, 0.0, 0.0) for x in X], np.column_stack([X, 0 * X, 0 * X]), np.full(len(X), 1.1)


def test_two_equal_bays_are_never_sure(tmp_path):
    v, e0 = ls.views_of(*flight())
    places = ls.find(ls.sl.GridMap.load(make_map(tmp_path / "m.npz")), v, e0)
    assert len(places) >= 2 and not ls.verdict(places)[0]


def test_the_spot_is_added_and_the_old_map_kept(tmp_path):
    p = make_map(tmp_path / "m.npz", [(0.0, 0.0)])
    before = dict(np.load(p))
    ls.add_spot(p, (4.0, -1.0, 0.3))
    after = np.load(p)
    assert after["start"].tolist() == [[0.0, 0.0], [4.0, -1.0]]
    assert all(np.array_equal(before[k], after[k]) for k in before if k != "start")
    kept = [f for f in os.listdir(str(tmp_path)) if ".before_" in f]
    assert len(kept) == 1 and not kept[0].endswith(".npz")      # Auto-Map takes *.npz only
