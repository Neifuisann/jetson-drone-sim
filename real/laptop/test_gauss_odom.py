"""gauss_odom.GaussOdom / LidarDrift and the way pos_supervisor.py uses them (2026-12-22)."""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "real", "loopclose"), os.path.join(ROOT, "real", "jetson")]
import gauss_odom as go  # noqa: E402
import pos_supervisor as ps  # noqa: E402


def hall(length=60.0):
    """Long hall, 6 m wide, with pillars and side rooms so 'along' is visible. Segments ((x0, y0), (x1, y1))."""
    s = [((-3, -3), (length, -3)), ((-3, 3), (length, 3)), ((-3, -3), (-3, 3)), ((length, -3), (length, 3))]
    for i, x in enumerate(np.arange(1.0, length, 4.3)):
        y = 3.0 if i % 2 else -3.0
        d = -0.6 if i % 2 else 0.6
        s += [((x, y), (x, y + d)), ((x, y + d), (x + 0.5, y + d)), ((x + 0.5, y + d), (x + 0.5, y))]
    return np.array(s, float)


def scan(segs, pose, rng, n=120, rmax=11.0, noise=0.03):
    """Body points (FLU) of n beams from pose, with the S2's range noise (grows with range)."""
    a = np.linspace(-math.pi, math.pi, n, endpoint=False) + pose[2]
    d = np.column_stack([np.cos(a), np.sin(a)])
    p, q = segs[:, 0], segs[:, 1] - segs[:, 0]
    w = p[None] - np.array(pose[:2])
    den = d[:, None, 0] * q[None, :, 1] - d[:, None, 1] * q[None, :, 0]
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    r = (w[..., 0] * q[None, :, 1] - w[..., 1] * q[None, :, 0]) / den
    u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    r = np.where((r > 0.35) & (u >= 0) & (u <= 1), r, np.inf).min(1)
    k = r < rmax
    r = r[k] + rng.normal(0, noise + 0.007 * r[k])
    b = a[k] - pose[2]
    return np.column_stack([r * np.cos(b), r * np.sin(b)])


def person(x, y, i, t, r=0.25):
    """Someone walking along 2-3 m from the drone."""
    a = 2.4 * i + 0.05 * t
    px, py = x + 2.5 * math.cos(a), min(2.6, max(-2.6, y + 2.0 * math.sin(a)))
    c = [(px - r, py - r), (px + r, py - r), (px + r, py + r), (px - r, py + r)]
    return np.array([(c[k], c[(k + 1) % 4]) for k in range(4)], float)


def fly(length=50.0, speed_err=1.0, speed=0.7, seed=0, use=None, t0=0.0, people=0, **kw):
    """One-way flight down the hall; the speed source reads speed_err x the truth. Returns final error and distance."""
    rng, segs = np.random.default_rng(seed), hall(length + 12)
    dr = go.LidarDrift(**kw)
    t, x, out, okn, n = 0.0, 0.0, None, 0, 0
    while x < length:
        yaw = 0.15 * math.sin(0.2 * t)
        y = 0.5 * math.sin(0.1 * t)
        v = (speed * speed_err, 0.05 * math.cos(0.1 * t) * speed_err, 0.2)
        s = np.concatenate([segs] + [person(x, y, i, t) for i in range(people)]) if people else segs
        out = dr.step(t0 + t, scan(s, (x, y, yaw), rng), (0.0, 0.0, 0.0) if t == 0 else (x, y, yaw), yaw,
                      [v] if use is None or use(t) else [])
        okn, n = okn + (out is not None), n + 1
        t += 0.1
        x += speed * 0.1
    x -= speed * 0.1
    return out, (x, y), okn / float(n), dr


def test_one_way_50_m_takes_out_a_biased_speed():
    # 6 % speed error alone would end 3 m off; the walls have to take most of it out
    out, xy, ok, _ = fly(speed_err=1.06)
    assert ok > 0.9
    assert math.hypot(out[0] - xy[0], out[1] - xy[1]) < 1.0


def test_old_submap_odometry_gets_lost_where_this_one_does_not():
    """The reason for the module: LocalSubmapOdom stops adding to its map after its first few metres."""
    import scan_loc as sl
    rng, segs = np.random.default_rng(1), hall(42)
    lo = sl.LocalSubmapOdom()
    lost = 0
    for i in range(400):
        p = np.array([0.07 * i, 0.0, 0.0])
        L = scan(segs, p, rng)
        if i == 0:
            lo.anchor(0.0, p, p, L_body=L)
        else:
            r = lo.step(0.1 * i, L, p * np.array([1.06, 1, 1]))
            lost += r is None or r["rank"] < 2
    out, xy, ok, _ = fly(length=28.0, speed_err=1.06, seed=1)
    assert ok > 0.9 and math.hypot(out[0] - xy[0], out[1] - xy[1]) < 0.8, (lost, out, xy)


def test_says_nothing_without_a_speed_source():
    # lidar + gyro alone ran away by hundreds of metres in the replays, so the answer must be None
    _, _, _, dr = fly(length=10.0, use=lambda t: t < 5.0)
    assert dr.t - dr.t_speed > 1.5
    assert fly(length=10.0, use=lambda t: t < 5.0)[0] is None


def test_ekf_jump_moves_the_tie_not_the_walls():
    rng, segs = np.random.default_rng(2), hall(30)
    dr = go.LidarDrift()
    for i in range(40):
        out = dr.step(0.1 * i, scan(segs, (0.05 * i, 0, 0), rng), (0.05 * i, 0, 0), 0.0, [(0.5, 0, 0.2)], epoch=0)
    cells = float(dr.g.N.sum())
    out = dr.step(4.0, scan(segs, (2.0, 0, 0), rng), (7.0, 1.0, 0.0), 0.0, [(0.5, 0, 0.2)], epoch=1)
    assert dr.g.N.sum() >= cells
    assert out == pytest.approx((7.0, 1.0, 0.0), abs=1e-6)


def test_bad_input_is_ignored():
    dr = go.LidarDrift()
    L = np.ones((20, 2))
    assert dr.step(0.0, np.zeros((3, 2)), (0, 0, 0), 0.0, []) is None
    assert dr.step(0.0, L, (float("nan"), 0, 0), 0.0, []) is None
    assert dr.step(0.0, L, (0, 0, 0), 0.0, [(float("nan"), 0.0, 0.2)]) is None


def _sup(source="vio", off=(0.0, 0.0, -1.0)):
    s = ps.PositionSupervisor()
    s.active_source, s.vio_off = source, list(off)
    s.vio_state = {"stamp": 1.0, "x": 0.0, "y": 0.0, "yaw": 0.0, "q": 100, "usable": True}
    s.ekf_at = lambda t: (0.0,) * 10
    s.on_lidar_drift(0.9, 0.0, 0.0)
    return s


def test_supervisor_moves_vio_slowly():
    s = _sup()
    assert s.on_lidar_drift(1.0, 1.0, 0.0) == "ok"
    assert 0.0 < s.vio_off[0] <= 0.10 * 0.1 + 1e-9 and s.vio_off[1] == 0.0


@pytest.mark.parametrize("src", ["lidar", "none", "holdover", "land"])
def test_supervisor_leaves_other_sources_alone(src):
    s = _sup(src)
    assert s.on_lidar_drift(1.0, 1.0, 0.0) == "idle" and s.vio_off[0] == 0.0


def test_supervisor_ignores_a_far_answer():
    s = _sup()
    assert s.on_lidar_drift(1.0, 5.0, 0.0) == "far" and s.vio_off[0] == 0.0


def test_lidar_drift_alone_subscribes_to_the_scan():
    """2026-12-23: with no saved map and no self-map the node never subscribed to /scan, so --lidar-drift did nothing, silently."""
    import re
    src = open(os.path.join(ROOT, "real", "jetson", "pos_supervisor.py"), encoding="utf-8").read()
    expr = re.search(r"\n    lidar_enabled = (.*)\n", src).group(1)

    class A(object):
        no_lidar, lidar_drift, trail_anchor = False, True, False
    env = {"a": A, "gmap": None, "self_map": None, "auto_mode": "none"}
    assert eval(expr, env)
    A.lidar_drift = False
    assert not eval(expr, env)
    A.trail_anchor = True           # trail_anchor.py needs the scan too (2026-12-24)
    assert eval(expr, env)


def test_small_ekf_reset_keeps_the_tie():
    """An EKF reset of 1 m corrects the EKF; the lidar must not take the EKF's error over."""
    rng, segs = np.random.default_rng(3), hall(30)
    dr = go.LidarDrift()
    for i in range(40):
        dr.step(0.1 * i, scan(segs, (0.05 * i, 0, 0), rng), (0.05 * i, 0, 0), 0.0, [(0.5, 0, 0.2)], epoch=0)
    out = dr.step(4.0, scan(segs, (2.0, 0, 0), rng), (3.0, 0.0, 0.0), 0.0, [(0.5, 0, 0.2)], epoch=1)
    assert math.hypot(out[0] - 2.0, out[1]) < 0.15


def test_heading_survives_a_lidar_outage():
    """SITL 2026-12-23: after 8 s without lidar the odometry started again from the EKF's drifted heading, 3 m off 110 m later."""
    rng, segs = np.random.default_rng(3), hall(40)
    dr, drift = go.LidarDrift(), math.radians(4.0)
    for i in [k for k in range(320) if not 100 <= k < 180]:
        t, x = 0.1 * i, 0.05 * i
        yaw = 0.1 * math.sin(0.2 * t)                       # the gyro runs on through the outage
        e = drift * min(1.0, t / 8.0)                       # the EKF takes over VIO's heading drift
        out = dr.step(t, scan(segs, (x, 0, yaw), rng), (x, 0.0, yaw + e), yaw, [(0.5, 0, 0.2)])
    assert abs(math.degrees(out[2] - yaw)) < 0.7 and math.hypot(out[0] - x, out[1]) < 0.3, (out, x, yaw)


FLIGHT_CLOCK = 1.8e9   # the Jetson's scans carry Unix time


def test_answers_beyond_80_m():
    """2026-12-23: the wall map was a fixed square around take-off, so the lidar went silent for good at 86 m."""
    out, xy, ok, dr = fly(length=130.0, speed=1.4, speed_err=1.03, t0=FLIGHT_CLOCK)
    assert ok > 0.95 and out is not None
    assert math.hypot(out[0] - xy[0], out[1] - xy[1]) < 3.0


def test_people_walking_along_do_not_drag_the_answer():
    """6 people around the drone pulled it 10-12 m off over 110 m before patches had to stand still for settle_s."""
    out, xy, _, _ = fly(length=45.0, speed_err=1.03, people=6, t0=FLIGHT_CLOCK)
    bad, xyb, _, _ = fly(length=45.0, speed_err=1.03, people=6, t0=FLIGHT_CLOCK, settle_s=0.0)
    assert math.hypot(out[0] - xy[0], out[1] - xy[1]) < 1.2
    assert math.hypot(bad[0] - xyb[0], bad[1] - xyb[1]) > 2.0


def test_scroll_keeps_the_walls_in_place():
    g = go.GaussOdom(half=40.0)
    g.reset(0.0, (0.0, 0.0, 0.0))
    g.add(np.array([[12.1, 3.2]] * 5), (0.0, 0.0, 0.0))
    org = g.org.copy()
    g.x[:2] = (15.0, 4.0)
    g._scroll()
    assert not np.allclose(org, g.org)
    k = int(np.argmax(g.N))
    c = g.org + (np.array([k % g.n, k // g.n]) + 0.5) * g.res + g.S[k] / g.N[k]
    assert np.allclose(c, (12.1, 3.2), atol=1e-3) and (g.N > 0).sum() == 1


def test_limit_alone_covers_a_110_m_delivery_and_back():
    """2026-12-23: VIO lost before take-off, 150 m limit, the drone stopped for good 58 m from home and 1.1 m off."""
    f = None
    for name in dir(go):
        c = getattr(go, name)
        if hasattr(c, "ALONE_MAX_M"):
            f = c()
    assert f is not None
    f.t, f.g.x, f.g.dist = 400.0, np.zeros(8), 230.0
    f.lost_t, f.lost_dist = 0.0, 0.0
    fix = f.bridge_fix((0.0, 0.0, 0.0))
    assert fix["age_s"] <= fix["max_s"] and fix["dist_m"] <= fix["max_dist"] and fix["sigma_xy"] <= 1.10
