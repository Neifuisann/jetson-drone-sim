"""MissionNav on a 110 m one-way route whose waypoints are off by the position drift (2026-12-23).

Before: the grid stayed at home, so nothing was remembered beyond 20 m, and a waypoint that drift had put in a wall ended the
mission with "waypoint unreachable". docs/journal/2026-12-22_map-lock-and-vio.md, section 6.
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/loopclose", "scripts", "sim/tools")]
import mission_nav as mn  # noqa: E402
import mission_test as mt  # noqa: E402
from obstacle_px4 import lidar_bins  # noqa: E402

B = (38.0, 40.0)


def building(w):
    """Hall, 40 m corridor, bend, 30 m corridor, hall as [n, e, half_n, half_e, height] (sim/tools/make_long_route.py, no crates)."""
    h, x = w / 2, 56.5
    lines = [(-5, -6, 15, -6), (-5, 6, 15, 6), (-5, -6, -5, 6), (15, -6, 15, -h), (15, h, 15, 6), (15, -h, x + h, -h),
             (15, h, x - h, h), (x + h, -h, x + h, 31.5), (x - h, h, x - h, 31.5), (36, 31.5, x - h, 31.5),
             (x + h, 31.5, 63, 31.5), (36, 45.5, 63, 45.5), (36, 31.5, 36, 45.5), (63, 31.5, 63, 45.5)]
    return np.array([((a[1] + a[3]) / 2, (a[0] + a[2]) / 2, abs(a[3] - a[1]) / 2 + .1, abs(a[2] - a[0]) / 2 + .1, 3.) for a in lines])


def fly(width, scale):
    """Kinematic drone; its position estimate grows by (1 + scale) x the way flown."""
    obs, rng, ang = building(width), np.random.RandomState(1), np.radians(np.arange(360))
    m = {"name": "d", "frame": "home_ned", "geofence": {"radius_m": 50.0}, "defaults": {"timeout_s": 300, "accept_radius_m": .5},
         "tasks": [{"type": "goto", "n": n, "e": e, "agl": 1.2} for n, e in ((0, 56.5), (38, 56.5), B)]}
    nav, p, v, yaw, yr, clr, ev = mn.MissionNav(m), np.zeros(2), np.zeros(2), math.pi / 2, 0.0, 9.0, []
    for k in range(6000):
        if k % 4 == 0:
            r = mt.ray_scan(p, yaw, obs, ang)
            bins = lidar_bins(np.where(r < 8, r + rng.normal(0, .02, 360), 8.), 0., -math.pi / 180, 0., 0., 1.2)
        est = p * (1 + scale)
        q = nav.step_exec({"t": k * .05, "dt": .05, "pos_ned": (est[0], est[1], -1.2), "vel_ned": (v[0], v[1], 0.), "yaw": yaw, "h": 1.2,
                           "h_valid": True, "home": {"n": 0., "e": 0., "d": 0., "yaw": 0., "valid": True}, "bins": bins,
                           "bins_fresh": True, "vio_required": False})
        ev += q["events"]
        if q["done"] or q["request_rth"]:
            return q, p, clr, ev, nav
        v += .25 * (np.array([q["vn"], q["ve"]]) - v)
        yr += .25 * (q["yaw_rate"] - yr)
        p = p + .05 * v
        yaw = mn.wrap_pi(yaw + .05 * yr)
        clr = min(clr, mt.clearance_m(p, obs))
    raise AssertionError("still flying after 300 s: %s" % ev[-3:])


@pytest.mark.parametrize("width,scale", [(3., 0.), (3., .02), (3., -.02), (5., .04)])
def test_drifting_110m_mission_arrives(width, scale):
    q, p, clr, ev, _ = fly(width, scale)
    assert q["done"], ev
    assert clr > 0.4
    assert np.hypot(p[0] - B[0], p[1] - B[1]) < 0.6 + 1.1 * abs(scale) * 57


def grid(half=12.0):
    c = mn.PlannerConfig()
    c.grid_half_m = half
    return mn.LocalOccupancyGrid(c)


def wall(g, pts):
    for n, e in pts:
        g.occ[g.world_to_cell(n, e)] = g.seen[g.world_to_cell(n, e)] = 5.0
    g._dirty = g._dirty_carve = True
    g._inflated_once = False


def test_grid_moves_with_the_drone_and_keeps_the_walls():
    g = grid()
    wall(g, [(3.0, e) for e in np.arange(4.0, 9.0, .1)])
    assert g.recenter((0.0, 5.0)) is None                  # not near the edge yet
    extra = g.occ > 0
    moved = g.recenter((0.0, 7.0), extra)
    assert abs(g.origin[1] - 7.0) < g.res
    assert (moved == (g.occ > 0)).all() and moved.sum() == extra.sum()
    assert g.occ[g.world_to_cell(3.0, 6.0)] == 5.0 and g._occ_flat.base is not None
    assert not g.segment_clear((0.0, 6.0), (6.0, 6.0))     # still sees the wall after the move
    g.recenter((500.0, 500.0))                             # a jump: everything forgotten, no crash
    assert not g.occ.any()


def test_waypoint_moves_only_within_the_slack_and_in_sight():
    g = grid()
    wall(g, [(3.0, e) for e in np.arange(-11.0, 11.0, .1)])
    q = g.free_near((3.0, 0.0), (0.0, 0.0), 1.5)
    assert q is not None and q[0] < 3.0 and not g.blocked[g.world_to_cell(*q)]
    assert g.free_near((3.0, 0.0), (0.0, 0.0), 0.5) is None        # would need ~1 m
    q = g.free_near((3.6, 0.0), (0.0, 0.0), 1.5)                   # nearest free spot is behind the wall
    assert q is None or q[0] < 3.0


def crate(g):
    wall(g, [(n, e) for n in np.arange(2.5, 3.51, .1) for e in np.arange(-0.5, 0.51, .1)])


def test_waypoint_close_behind_a_crate_moves_away_from_it():
    """SITL 2026-12-30: point 0.4 m behind a crate, nothing beside it in sight from in front. Hovered 30 s, then flew home."""
    g = grid()
    crate(g)
    goal = (4.05, 0.0)
    assert g.free_near(goal, (0.0, 0.0), 0.6) is None                       # the rule until then
    q = g.free_near(goal, (0.0, 0.0), 0.6, 0.2)
    assert q is not None and q[0] > goal[0] and np.hypot(q[0] - goal[0], q[1] - goal[1]) <= 0.6
    assert not g.blocked[g.world_to_cell(*q)]
    s = mn.AStarSearch(g, (0.0, 0.0), q, 0.25)
    while s.advance(2000) == "running":
        pass
    assert s.status == "found" and not s.dead_end


def test_waypoint_stays_unreachable_when_its_side_is_not_known():
    g = grid()
    crate(g)
    assert g.free_near((3.4, 0.0), (0.0, 0.0), 0.6, 0.0) is None            # inside the crate
    assert g.free_near((4.05, 0.0), (0.0, 0.0), 0.6, 0.6) is None           # 20 m flown, 0.6 m drift: it may be in front of it
    g = grid()
    wall(g, [(n, e) for n in (3.0, 4.2) for e in np.arange(-11.0, 11.0, .1)])   # between two walls, nowhere free
    q = g.free_near((3.6, 0.0), (0.0, 0.0), 1.7, 0.1)
    assert q is None or q[0] < 3.0                                          # never through a wall


def test_goal_beyond_the_grid_is_approached():
    g = grid()
    path = g.plan_astar((0.0, 0.0), (0.0, 40.0))
    assert path and 8.0 < path[-1][1] <= 12.1


def test_short_missions_keep_the_fixed_grid():
    m = {"name": "s", "frame": "home_ned", "tasks": [{"type": "goto", "n": 4.0, "e": 0.0, "agl": 1.0}]}
    nav = mn.MissionNav(m)
    nav.step_exec({"t": 0., "dt": .05, "pos_ned": (0., 0., -1.), "vel_ned": (0., 0., 0.), "yaw": 0., "h": 1., "h_valid": True,
                   "home": {"n": 0., "e": 0., "d": 0., "yaw": 0., "valid": True}, "bins": np.full(72, 800), "vio_required": False})
    assert not nav._grid_rolls and nav.grid.half == 10.0


# ---- the way back (rth.py) ----

def crumbs(shift=0.0):
    pts = [(0.0, e) for e in np.arange(0, 56.5, .45)] + [(n, 56.5) for n in np.arange(0, 38, .45)] + [(38.0, e) for e in np.arange(56.5, 40, -.45)]
    return [pts[0]] + [(n + shift, e + shift) for n, e in pts[1:]]


def controller(shift=0.0):
    import rth
    return rth.Return(0.0, breadcrumbs=crumbs(shift))


def test_going_round_a_corner_counts_as_progress():
    c = controller()
    k = len(c._rel_crumbs) - 1
    a = np.array([38.0, 40.0])
    c._crumb_idx = k
    left_b = c._way_left(a, float(np.hypot(*a)))
    corner = np.array([38.0, 56.5])
    c._crumb_idx = int(np.argmin([np.hypot(*(p - corner)) for p in c._rel_crumbs]))
    left_corner = c._way_left(corner, float(np.hypot(*corner)))
    assert np.hypot(*corner) > np.hypot(*a) + 10       # further from home in a straight line ...
    assert left_corner < left_b - 15                   # ... yet that much less to fly
    assert abs(left_b - 111) < 2
    c._crumb_idx = 0
    assert c._way_left(a, 55.2) == 55.2


def target(k, off, shift=0.0):
    """Crumb the return aims at from crumb k, `off` metres away from it, with no room for a shortcut."""
    c = controller(shift)
    c._crumb_idx = k
    cur = c._rel_crumbs[k] + np.array(off)
    ang = np.radians(np.arange(72) * 5.0)
    bins = np.full(72, 40)
    c._select_breadcrumb_target(cur, np.zeros(2), np.column_stack([np.cos(ang), np.sin(ang)]), bins, bins * .01, 1.2)
    return c, c._crumb_idx


def test_return_aims_along_the_way_not_sideways_into_the_wall():
    n = len(crumbs())
    assert target(n - 1, (0.5, 0.0))[1] == n - 1       # just laid: go to the crumb itself, as before
    c, k = target(60, (1.22, 0.0))                     # drift put the line 1.2 m to the side (hung here until 2026-12-23)
    assert 1.5 < c._crumb_way[60] - c._crumb_way[k] < 2.5
    assert target(60, (6.0, 0.0))[1] == 60             # 6 m off is not drift


def test_short_returns_are_unchanged():
    import rth
    c = rth.Return(0.0, breadcrumbs=[(0.0, e) for e in np.arange(0, 8.5, .45)])
    ang = np.radians(np.arange(72) * 5.0)
    dirs, bins = np.column_stack([np.cos(ang), np.sin(ang)]), np.full(72, 40)
    for k in range(1, len(c._rel_crumbs)):
        c._crumb_idx = k
        c._select_breadcrumb_target(c._rel_crumbs[k] + [0.36, 0.0], np.zeros(2), dirs, bins, bins * .01, 1.2)
        assert c._crumb_idx == k


def _corridor_with_smeared_walls(g, half_w, smear, e0=2.0, e1=6.0):
    """Walls at +-half_w; between e0 and e1 marked `smear` further inside, as far walls are at a shallow angle."""
    for e in np.arange(-3.0, 9.0, g.res):
        w = half_w - (smear if e0 <= e <= e1 else 0.0)
        for n in (-w, w):
            g.occ[g.world_to_cell(n, e)] = 5.0
    g._dirty = g._dirty_carve = True


def _nav_in_corridor(smear, **cfg):
    nav = mn.MissionNav({"name": "r", "frame": "home_ned", "defaults": {"speed_ms": 0.7},
                         "tasks": [{"type": "goto", "n": 0.0, "e": 7.5, "agl": 1.5}]}, planner_cfg=cfg or None)
    home = {"n": 0.0, "e": 0.0, "d": 0.0, "yaw": 0.0, "valid": True}

    def step(t, e=0.0):
        return nav.step_exec({"t": t, "dt": 0.05, "pos_ned": (0.0, e, -1.5), "vel_ned": (0.0, 0.0, 0.0), "yaw": math.pi / 2,
                              "h": 1.5, "h_valid": True, "bins": np.full(72, 801, np.uint16), "bins_fresh": True,
                              "vio_required": False, "home": home, "fresh": True})
    step(0.0)
    _corridor_with_smeared_walls(nav.grid, 1.5, smear)
    nav.grid.update_from_bins = lambda *a, **k: None     # keep the drawn walls
    return nav, step


def test_smeared_corridor_walls_do_not_end_the_mission():
    # SITL 2026-12-23 (3 m corridor, offboard_node.py): "waypoint unreachable" 48 m out, in an open corridor
    nav, step = _nav_in_corridor(0.6)
    q = [step(0.05 * k) for k in range(1, 100)]
    ev = [e for r in q for e in r["events"]]
    assert q[-1]["ve"] > 0.4 and not any("unreachable" in str(r["reason"]) for r in q)
    assert any("trying 0.80 m" in e for e in ev)
    old, step = _nav_in_corridor(0.6, squeeze_margins_m=())
    q = [step(0.05 * k) for k in range(1, 700)]
    assert any("unreachable" in str(r["reason"]) for r in q)    # what it did before


def test_a_really_shut_corridor_still_ends_the_mission():
    nav, step = _nav_in_corridor(0.95)      # 1.1 m between the marks: less than 2 x 0.70 m
    assert any("unreachable" in str(step(0.05 * k)["reason"]) for k in range(1, 700))


def test_full_margin_comes_back_after_two_metres():
    nav, step = _nav_in_corridor(0.6)
    for k in range(1, 10):
        step(0.05 * k)
    assert nav.grid.margin_m < 0.55
    nav.grid.occ[:] = 0.0
    for k in range(10, 110):
        step(0.05 * k, e=0.03 * (k - 9))
    assert nav.grid.margin_m == 0.55 and nav._squeeze_end_m is None


def test_somebody_in_the_way_does_not_send_the_box_home():
    # until 2026-12-23 the mission was over after 3.5 s
    nav, step = _nav_in_corridor(0.95)
    assert not any(step(0.05 * k).get("request_rth") for k in range(1, 400))      # 20 s
    nav.grid.occ[:] = 0.0                                                         # the person has gone
    nav.grid._dirty = nav.grid._dirty_carve = True
    q = [step(0.05 * k) for k in range(400, 500)]
    assert q[-1]["ve"] > 0.4 and not any(r.get("request_rth") for r in q)


def test_blocked_drone_looks_to_both_sides():
    nav, step = _nav_in_corridor(0.95)
    q = [step(0.05 * k)["yaw_rate"] for k in range(1, 400)]
    assert max(q) > 0.2 and min(q) < -0.2 and max(map(abs, q)) <= math.radians(20.5)


def test_giving_way_to_a_person_never_costs_the_wall_distance():
    import nav_primitives as npr
    f = npr.CbfQpSafetyFilter()
    ang = np.radians(np.arange(72) * 5.0)
    rng = np.random.RandomState(3)
    worst = 9.0
    for _ in range(300):                                  # nose along the 3 m corridor, drone off its middle
        off = rng.uniform(-0.8, 0.8)
        s = np.sin(ang)
        with np.errstate(divide="ignore"):
            r = np.where(s > 1e-6, (1.5 - off) / s, np.where(s < -1e-6, (1.5 + off) / -s, 8.0))
        bins = (np.minimum(r, 8.0) * 100).astype(np.uint16)
        d, a = rng.uniform(0.7, 1.6), rng.uniform(-math.pi, math.pi)
        person = {"pn": d * math.cos(a), "pe": d * math.sin(a), "vn": -math.cos(a) * 1.2, "ve": -math.sin(a) * 1.2, "r": 0.3}
        lines = npr.OrcaDynamicFilter().build_lines((0.0, 0.0), (0.0, 0.0), [person], v_nom_ne=(0.6, 0.0))
        v = f.filter_vel_ned((0.6, 0.0), 0.0, bins, 1.0, extra_lines=lines, dynamic_obs=[person], pos_ne=(0.0, 0.0))[0]
        to_wall = (1.5 - off) if v[1] > 0 else (1.5 + off)
        worst = min(worst, to_wall - abs(float(v[1])) * 0.5)       # half a second later
    assert worst > 0.60


def _rth_through_a_door(patience_s, opens_at_s=20.0):
    """3 m corridor with a wall across it at n 2 that opens later; RTH from n 5 to home. Returns (controller, position, wall m)."""
    import rth
    c = rth.Return(0.0, height=1.05, params={"dead_end_patience_s": patience_s})
    sides = [[1.0, 1.7, 5.0, 0.2, 3.0], [1.0, -1.7, 5.0, 0.2, 3.0], [6.2, 0.0, 0.2, 1.9, 3.0]]
    pos, yaw, h, wall = np.array([5.0, 0.0]), math.pi, 1.05, 9.0
    for k in range(int(80 / 0.05)):
        t = 0.05 * k
        obs = np.array(sides + ([[2.0, 0.0, 0.1, 1.9, 3.0]] if t < opens_at_s else []))
        r = mt.ray_scan(pos, yaw, obs, np.radians(np.arange(72) * 5.0))
        v = c.step(t, -pos, yaw, h, (r * 100).astype(np.int64), fresh=True)
        wall = min(wall, mt.clearance_m(pos, obs) + mt.RADIUS)
        if c.phase in ("land", "hold", "cancel"):
            break
        pos, h, yaw = pos + v[:2] * 0.05, max(0.15, h - v[2] * 0.05), rth.wrap(yaw + v[3] * 0.05)
    return c, pos, wall


def test_rth_waits_at_a_shut_way_and_goes_on_when_it_opens():
    # SITL 2026-12-23: a bend looked shut for a few seconds and RTH hovered for ever, 57 m from home
    c, pos, wall = _rth_through_a_door(34.0)
    assert c.phase == "land" and np.linalg.norm(pos) < 0.3 and wall > 0.9, (c.phase, c.reason, pos, wall)
    c, pos, _ = _rth_through_a_door(2.0)      # what it did before
    assert c.phase == "hold" and np.linalg.norm(pos) > 2.0, (c.phase, c.reason, pos)


def _rth_beside_its_route(side_m, seconds=240):
    """3 m corridor along north, flown 110 m out; on the way back the breadcrumbs drift sideways, up to side_m. Returns (controller, pos, wall m)."""
    import rth
    way = np.arange(110.0, -0.1, -0.45)[::-1]
    crumbs = [(n, min(side_m, 0.029 * 2.0 * (110.0 - n))) for n in way]
    crumbs[0] = (0.0, 0.0)
    c = rth.Return(0.0, height=1.05, breadcrumbs=crumbs)
    walls = np.array([[55.0, 1.6, 60.0, 0.1, 3.0], [55.0, -1.6, 60.0, 0.1, 3.0], [112.0, 0.0, 0.1, 1.7, 3.0]])
    pos, yaw, h, wall = np.array([110.0, 0.0]), math.pi, 1.05, 9.0
    for k in range(int(seconds / 0.05)):
        r = mt.ray_scan(pos, yaw, walls, np.radians(np.arange(72) * 5.0))
        v = c.step(0.05 * k, -pos, yaw, h, (r * 100).astype(np.int64), fresh=True)
        wall = min(wall, mt.clearance_m(pos, walls) + mt.RADIUS)
        if c.phase in ("land", "hold", "cancel") or pos[0] < 45.0:
            break
        pos, h, yaw = pos + v[:2] * 0.05, max(0.15, h - v[2] * 0.05), rth.wrap(yaw + v[3] * 0.05)
    return c, pos, wall


@pytest.mark.parametrize("side_m", [1.5, 3.5])
def test_rth_follows_a_route_that_drifted_into_the_wall(side_m):
    # SITL 2026-12-23: 2.8 m beside its breadcrumbs after 190 m, RTH turned round, then held 28 m from home
    c, pos, wall = _rth_beside_its_route(side_m)
    assert pos[0] < 45.0 and wall > 0.9, (c.phase, c.reason, pos, wall)


def _tilted_corridor_map(tilt_deg):
    """What RTH sees 5 m into a 3 m corridor that a heading error has turned by tilt_deg: walls 8 m ahead, 2 m behind."""
    import rth
    m, a = rth._ObstacleMap(), math.radians(tilt_deg)
    walls = np.array([[3.0, 1.5, 6.0, 0.05, 3.0], [3.0, -1.5, 6.0, 0.05, 3.0]])
    for x in np.arange(-0.6, 0.7, 0.2):                    # a few places, as on the way in
        r = mt.ray_scan(np.array([x, 0.0]), 0.0, walls, np.radians(np.arange(72) * 5.0))
        bins = np.where(r > 7.9, rth.UNKNOWN_CM, r * 100).astype(np.int64)
        m.update(10.0 + x, np.array([math.cos(a) * x, math.sin(a) * x]), a, bins, bins * 0.01)   # it thinks it looks a off
    return m, a


def test_rth_follows_the_corridor_it_sees_not_the_line_through_its_wall():
    # SITL 2026-12-23: heading 5 deg off, breadcrumb behind the wall; RTH planned 13 m round the outside and gave up
    import rth
    m, a = _tilted_corridor_map(18.0)
    q = rth._in_sight_beside(m, np.zeros(2), np.array([5.5, -0.4]), 0.8, 2.0, 2.4)
    assert q is not None
    along, side = math.cos(a) * q[0] + math.sin(a) * q[1], -math.sin(a) * q[0] + math.cos(a) * q[1]
    assert along > 4.0 and abs(side) < 1.0, (q, along, side)           # inside the corridor (walls at 1.5), not behind its wall
    assert rth._in_sight_beside(m, np.zeros(2), np.array([0.0, 5.0]), 0.7, 2.0, 1.2) is None    # straight at the wall: nothing


def test_a_much_shorter_way_replaces_a_detour_that_is_still_clear():
    # SITL 2026-12-23, last bend: one plan went 13 m round the outside; the right ones after it were refused for 25 s
    import rth
    cur, tgt = np.array([-0.4, 56.2]), np.array([-0.1, 51.2])
    round_outside = [np.array(p) for p in ([1.0, 57.2], [3.4, 57.0], [4.4, 55.2], [1.0, 48.8])]
    assert rth._swap_plan(cur, round_outside, [np.array([-0.2, 52.2]), np.array([0.0, 51.4])], tgt)
    # the two sides of a box are about as long: stay with the one being flown
    left, right = [np.array([-1.6, 54.0]), np.array([-0.1, 51.4])], [np.array([1.2, 54.5]), np.array([-0.1, 51.4])]
    assert not rth._swap_plan(np.array([-0.2, 55.0]), left, right, tgt)
    assert not rth._swap_plan(np.array([-0.2, 55.0]), right, left, tgt)
