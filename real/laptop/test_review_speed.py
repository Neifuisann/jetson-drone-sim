"""The speed-ups of 2026-12-24 change no result: every rewritten function against the one before it, exactly, on recorded lidar scans.

Why: the flight programs fight OpenVINS and the lidar matching for 4 slow cores. RTH ticks of offboard_node.py took 45-76 ms (median) of the
50 ms they have (flights of 2026-12-23). These functions were made cheaper without touching what they return. The code before the change is
kept here as the reference (old_*), or as a digest of its output where it is long.
Scans: fixtures/flight12_home_anchor.npz, 309 levelled scans with the EKF pose for each of the three RTHs of flight #12.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("real/jetson", "real/laptop")]
import depth_obstacle as do  # noqa: E402
import nav_primitives as npr  # noqa: E402
import obstacle_px4 as op  # noqa: E402
import offboard_exec as oe  # noqa: E402
import rth  # noqa: E402
import xy_fusion  # noqa: E402
from test_rth_hardening import _enter_active_rth, _seed_flying_exec  # noqa: E402

UNK = rth.UNKNOWN_CM


def scans(k):
    """(t, (n, e), yaw, height, 72 bins in cm) of every scan of RTH k. Sectors without an echo: clear, and unknown in every third scan."""
    z = np.load(os.path.join(ROOT, "real/laptop/fixtures/flight12_home_anchor.npz"))
    rows, pts, i0, out = z["f%d_rows" % k], z["f%d_pts" % k].astype(np.float64), 0, []
    for j, r in enumerate(rows):
        L = pts[i0:i0 + int(r[7])]
        i0 += int(r[7])
        b = np.full(72, UNK if j % 3 == 0 else 801, np.int64)
        d = np.hypot(L[:, 0], L[:, 1])
        s = np.floor((-np.degrees(np.arctan2(L[:, 1], L[:, 0])) % 360.0) / 5.0 + 0.5).astype(int) % 72
        near = np.full(72, np.inf)
        np.minimum.at(near, s, d)
        hit = near < 8.0
        b[hit] = np.rint(near[hit] * 100.0).astype(np.int64)
        out.append((float(r[0]), (float(r[1]), float(r[2])), float(r[3]), float(r[4]), b.astype(np.uint16)))
    return out


def clear_of(b):
    return np.where(b == UNK, 0.0, b * 0.01)


# ---- rth.py ----
def old_corridor_clearance(dirs, bins, clear, u, standoff):
    along = dirs.dot(u)
    unk = (bins == UNK)
    if np.any(unk & (along > 0.85)):
        return 0.0, True
    known = (~unk) & (along > 0.01)
    if not np.any(known):
        return 8.0, False
    d = clear[known]
    a = along[known]
    perp = np.abs(dirs[known, 0] * u[1] - dirs[known, 1] * u[0]) * d
    in_tube = perp < standoff
    if not np.any(in_tube):
        return 8.0, False
    dt = d[in_tube]
    at = a[in_tube]
    pt = perp[in_tube]
    s_vals = dt * at - np.sqrt(np.maximum(0.0, standoff * standoff - pt * pt))
    return float(np.min(s_vals)), False


def test_corridor_clearance_is_the_same_on_recorded_scans():
    n, blocked = 0, 0
    for k in (1, 2, 3):
        for t, _p, yaw, _h, b in scans(k)[::4]:
            a = yaw + rth._BIN_ANGLES
            dirs, c = np.column_stack((np.cos(a), np.sin(a))), clear_of(b)
            for ang in np.arange(0.0, 6.28, 0.41):
                u = np.array([math.cos(ang), math.sin(ang)])
                for st in (0.65, 1.04, 1.20):
                    want = old_corridor_clearance(dirs, b, c, u, st)
                    assert rth.corridor_clearance(dirs, b, c, u, st) == want
                    assert rth.unknown_ahead(dirs, b, u) == want[1]
                    n, blocked = n + 1, blocked + want[1]
    assert 0 < blocked < n
    full = np.full(72, UNK, np.uint16)
    assert rth.corridor_clearance(dirs, full, clear_of(full), u, 1.0) == (0.0, True)


class OldMap(rth._ObstacleMap):
    """update() and drop_near() as they were."""

    def update(self, t, pos, yaw, bins, clear):
        t = float(t)
        if t < self.last_t:
            self.cells = {k: v for k, v in self.cells.items() if v[0] <= t}
            self.last_t = t - 1.0
        if t - self.last_t < 0.08:
            return
        self.last_t = t
        res = self.res
        cone = np.array(rth._DEPTH_CONE_MASK)
        px, py = float(pos[0]), float(pos[1])
        rad_to_bin = 36.0 / math.pi
        if self.cells:
            cut = t - self.ttl
            cut_sh = t - min(self.ttl, 15.0)
            drop = []
            for key, info in self.cells.items():
                t_seen, depth_seen, is_shadow, hits = info[:4]
                if t_seen < (cut_sh if is_shadow else cut):
                    drop.append(key)
                    continue
                if t - t_seen <= 0.12:
                    continue
                dx = key[0] * res - px
                dy = key[1] * res - py
                dc = math.hypot(dx, dy)
                if dc < 0.15 or dc > 7.5:
                    continue
                ang_rel = rth.wrap(math.atan2(dy, dx) - yaw)
                k = int(round((ang_rel % (2.0 * math.pi)) * rad_to_bin)) % 72
                if bins[k] == UNK:
                    continue
                if dc < float(clear[k]) - 0.25:
                    if bool(cone[k]) or not depth_seen:
                        drop.append(key)
            for key in drop:
                del self.cells[key]
        angles = yaw + rth._BIN_ANGLES
        ca = np.cos(angles)
        sa = np.sin(angles)
        for k in range(72):
            if bins[k] == UNK:
                continue
            d = float(clear[k])
            if not (0.15 < d < 7.85):
                continue
            cn, ce = float(ca[k]), float(sa[k])
            in_depth = bool(cone[k])
            hx = px + d * cn
            hy = py + d * ce
            c = (int(round(hx / res)), int(round(hy / res)))
            prev = self.cells.get(c)
            depth_seen = in_depth or (prev[1] if prev is not None else False)
            prev_hits = prev[3] if (prev is not None and not prev[2]) else 0
            hits = max(2 if d <= 2.2 else 1, prev_hits + 1)
            self.cells[c] = [t, depth_seen, False, hits, hx, hy]
            if in_depth and 0.30 < d < 3.00 and hits >= 2:
                for extra in (0.20, 0.40, 0.60, 0.80, 1.00):
                    rs = d + extra
                    sx = px + rs * cn
                    sy = py + rs * ce
                    cs = (int(round(sx / res)), int(round(sy / res)))
                    ps = self.cells.get(cs)
                    if ps is None or ps[2]:
                        self.cells[cs] = [t, True, True, 2, sx, sy]

    def drop_near(self, p, r):
        x0, y0, r2 = float(p[0]), float(p[1]), float(r) * float(r)
        for c in [c for c, v in self.cells.items()
                  if ((v[4] if len(v) >= 6 else c[0] * self.res) - x0) ** 2
                  + ((v[5] if len(v) >= 6 else c[1] * self.res) - y0) ** 2 < r2]:
            del self.cells[c]


def test_obstacle_map_holds_the_same_cells_after_every_recorded_scan():
    for k in (1, 2, 3):
        a, b, dropped = OldMap(), rth._ObstacleMap(), 0
        for j, (t, p, yaw, _h, bins) in enumerate(scans(k)):
            if j == 200:
                t -= 60.0            # the clock goes back once
            for m in (a, b):
                m.update(t, p, yaw, bins, clear_of(bins))
            n = len(a.cells)
            if j % 10 == 9 and a.cells:
                c = list(a.cells)[j % len(a.cells)]
                for m in (a, b):
                    m.drop_near((c[0] * 0.2 + 0.3, c[1] * 0.2), 1.24)
            dropped += n - len(a.cells)
            assert list(a.cells.items()) == list(b.cells.items())      # also in the same order: A* and hit lists follow it
            assert all(type(v) is float for c in b.cells.values() for v in c[4:])
        assert dropped > 100 and len(a.cells) > 20


# ---- small vectors ----
def test_vec_norm_is_numpys_norm_to_the_bit():
    rng = np.random.RandomState(1)
    for n in (2, 3):
        for v in rng.randn(3000, n) * 10.0 ** rng.randint(-8, 6, (3000, 1)):
            assert npr.vec_norm(v) == float(np.linalg.norm(v))
            assert npr.vec_norm(v[:2]) == float(np.linalg.norm(v[:2]))
    for v in ([3.0, 4.1], (1, 2), np.array([1, 5]), np.array([0.1, 0.7], np.float32), np.ones((2, 2)), np.zeros(2), np.array([np.inf, 1.0])):
        got = npr.vec_norm(v)
        assert type(got) is float and got == float(np.linalg.norm(v))
    assert math.isnan(npr.vec_norm(np.array([np.nan, 1.0])))


# ---- offboard_exec.py ----
def test_tick_flies_exactly_like_step():
    """offboard_node.py calls tick(); step() builds the status as well. Same commands, same status, over an RTH on recorded obstacles."""
    runs = []
    for use_tick in (False, True):
        ex, tr = _seed_flying_exec(pos_ned=(4.0, 0.5, -1.5), yaw=0.3)
        t = _enter_active_rth(ex, tr)
        n, e, yaw, seen, S = 4.0, 0.5, 0.3, [], scans(2)
        for i in range(400):
            t += 0.05
            sp = tr.setpoints[-1]
            v = sp["vel_ned"] if sp.get("vel_ned") is not None else (0.0, 0.0, 0.0)
            v = [float(x) if x is not None and math.isfinite(x) else 0.0 for x in v]
            yr = sp.get("yawspeed")
            yaw = rth.wrap(yaw + 0.05 * (float(yr) if yr is not None and math.isfinite(yr) else 0.0))
            n, e = n + 0.05 * v[0], e + 0.05 * v[1]
            b = np.maximum(S[i // 3][4].astype(int), 150).astype(np.uint16)      # as near as 1.5 m: it slows down but goes on
            b[b == UNK] = 801
            ex.update_local_position(t, x=n, y=e, z=-1.5, vx=v[0], vy=v[1], vz=0.0, heading=yaw, dist_bottom=1.5, dist_bottom_valid=True)
            ex.update_status(t, oe.ARMING_STATE_ARMED, oe.NAV_OFFBOARD, pre_flight_checks_pass=True)
            ex.update_rc(t, 0.0, 0.0, 0.0, 0.0, aux=(0.0,) * 6, valid=True)
            ex.update_battery(t, voltage_v=15.6, remaining=0.75, cell_count=4, current_a=18.0, connected=True)
            ex.update_vio(t, quality=92, lag_ms=25.0, source="vio", vio_q=92, n_feat=20)
            ex.update_attitude(t, roll=0.02, pitch=-0.01)
            ex.update_obstacles(t, b)
            if use_tick:
                assert ex.tick(t) is None
            else:
                assert ex.step(t)["state"] == ex.state
            seen.append((list(ex._pub_hist), ex._way_cache))        # what a tick leaves behind for the next one
            if i % 4 == 0:
                seen.append(dict(ex.status(t), t=0))
        for bad in (float("nan"), None):
            (ex.tick if use_tick else ex.step)(bad)
            seen.append(dict(ex.status(t), t=0))
        runs.append((repr(tr.setpoints), repr(tr.commands), repr(seen), list(ex._pub_hist), ex._way_cache, (n, e, yaw)))
    assert runs[0] == runs[1]
    assert math.hypot(n - 4.0, e - 0.5) > 1.0, "it has to fly for this to mean anything"


def test_nearest_obstacle_is_the_same():
    ex, _ = _seed_flying_exec()
    for _t, _p, _y, _h, b in scans(1) + [(0, 0, 0, 0, np.full(72, UNK, np.uint16)), (0, 0, 0, 0, np.zeros(72, np.uint16))]:
        ex.update_obstacles(11.0, b)
        known = b[b < UNK]
        assert ex.min_obstacle_m(11.0) == (float(np.min(known)) * 0.01 if len(known) else None)


def test_state_files_keep_their_text(tmp_path):
    ex, _ = _seed_flying_exec()
    st, f = ex.status(10.0), str(tmp_path / "x.json")
    assert oe.write_status_atomic(f, st)
    with open(str(tmp_path / "ref.json"), "w") as g:
        json.dump(st, g, allow_nan=False)
    assert open(f).read() == open(str(tmp_path / "ref.json")).read()
    assert oe.write_status_atomic(f, dict(st, bad=float("nan"))) is False       # still refused, the old file stays
    assert open(f).read() == open(str(tmp_path / "ref.json")).read()
    for name in ("offboard_exec.py", "obstacle_px4.py", "pos_supervisor.py"):
        with open(os.path.join(ROOT, "real/jetson", name)) as g:
            assert "json.dump(o" not in g.read(), name + ": json.dump() uses the slow pure-Python encoder, write json.dumps() instead"


# ---- obstacle_px4.py ----
def old_cluster_widths(bins, clear_val=op.CLEAR, agree_cm=35, agree_frac=0.25):
    n = len(bins)
    vals = np.array([int(v) for v in bins], np.int64)
    w = np.zeros(n, dtype=np.int32)
    is_obs = (vals > 0) & (vals < clear_val)
    if not is_obs.any():
        return w
    adj = np.zeros(n, dtype=bool)
    for i in range(n):
        j = (i + 1) % n
        if is_obs[i] and is_obs[j]:
            mn = vals[i] if vals[i] < vals[j] else vals[j]
            adj[i] = abs(vals[i] - vals[j]) <= max(int(agree_cm), int(float(agree_frac) * float(mn)))
    if adj.all():
        w[:] = n
        return w
    start = next(i for i in range(n) if not adj[(i - 1) % n])
    i = 0
    while i < n:
        if not is_obs[(start + i) % n]:
            i += 1
            continue
        run = 1
        while run < n and adj[(start + i + run - 1) % n]:
            run += 1
        for k in range(run):
            w[(start + i + k) % n] = run
        i += run
    return w


def test_cluster_widths_are_the_same():
    cases = [b.astype(np.int64) for k in (1, 2, 3) for _t, _p, _y, _h, b in scans(k)]
    cases += [np.full(72, 200), np.full(72, UNK), np.full(72, op.CLEAR), np.zeros(72, int)]
    for b in cases:
        b = np.where(b == 801, op.CLEAR, b)
        w = op._cluster_widths(b)
        assert w.dtype == np.int32 and np.array_equal(w, old_cluster_widths(b)) and np.array_equal(w, op._cluster_widths(b.tolist()))


def old_rebin_depth(d2, off_deg, inc_deg, n, rmax_cm):
    out = np.full(72, op.UNKNOWN, np.int64)
    v = np.asarray(d2[:n], np.int64)
    b = np.floor(((off_deg + np.arange(len(v), dtype=np.float64) * inc_deg) % 360.0) / 5.0 + 0.5).astype(np.int64) % 72
    unk = v == op.UNKNOWN
    clr = ~unk & (v > rmax_cm)
    obs = ~unk & ~clr
    np.minimum.at(out, b[obs], v[obs])
    n_sub, n_unk, n_clr = [np.bincount(b[m], minlength=72) for m in (unk | ~unk, unk, clr)]
    need = 1 if inc_deg >= 5.0 - 1e-6 else max(2, int(5.0 // inc_deg))
    out[(out == op.UNKNOWN) & (n_sub >= need) & (n_unk == 0) & (n_clr > 0)] = op.CLEAR
    return out


def test_rebin_depth_is_the_same_for_cameras_in_turn():
    rng = np.random.RandomState(4)
    for i in range(300):                                    # field of view and bin width change from call to call
        n, inc, off = ((39, 2.0, -38.0), (43, 2.0, -42.0), (15, 5.0, -35.0), (30, 2.5, 100.0))[i % 4]
        d2 = np.full(72, op.UNKNOWN, np.uint16)
        d2[:n] = np.where(rng.rand(n) < 0.4, rng.randint(40, 600, n), np.where(rng.rand(n) < 0.8, 601, op.UNKNOWN))
        assert np.array_equal(op.rebin_depth(d2, off, inc, n, 600), old_rebin_depth(d2, off, inc, n, 600))


def guard_run(op_mod):
    """The doorway guard over all recorded scans, their bins used as depth with false near values in some frames. -> (digest, bins rejected)"""
    rng, h, n = np.random.RandomState(3), hashlib.sha256(), 0
    for k in (1, 2, 3):
        g, prev, yaw0 = op_mod.DepthDoorwayGuard(), None, None
        for t, _p, yaw, _h, b in scans(k):
            raw = np.where(b == 801, op_mod.CLEAR, b).astype(np.int64)
            hop = rng.rand(72) < 0.15
            raw[hop] = rng.randint(70, 320, int(hop.sum()))
            lidar = np.where(rng.rand(72) < 0.7, op_mod.CLEAR, raw)
            dyaw = 0.0 if yaw0 is None else math.degrees(rth.wrap(yaw - yaw0))
            out = op_mod.persist_depth(raw, prev, dyaw, guard=g, t=t, lidar=lidar, vert_cont=rng.rand(72) < 0.5, vel_body=(0.6, 0.1))
            assert out.dtype == np.int64
            h.update(out.astype("<i8").tobytes())
            h.update(repr((g.last_rejected, [round(x, 6) for x in g.ego_adv], g.steady_cnt, g.prev_raw)).encode())
            n += g.last_rejected
            prev, yaw0 = raw, yaw
    return h.hexdigest()[:16], n


def test_doorway_guard_gives_the_output_it_gave_before():
    assert guard_run(op) == ("eef9df1ca8e90ed5", 1466)       # from the code before 2026-12-24


# ---- depth_obstacle.py ----
def old_spans(vy, dl, bins, nb, min_rows, min_z_span):
    r_min, r_max = np.full(nb, 1000000, np.int32), np.full(nb, -1, np.int32)
    z_min, z_max = np.full(nb, np.float32(1e6), np.float32), np.full(nb, np.float32(-1e6), np.float32)
    np.minimum.at(r_min, bins, vy.astype(np.int32))
    np.maximum.at(r_max, bins, vy.astype(np.int32))
    np.minimum.at(z_min, bins, dl)
    np.maximum.at(z_max, bins, dl)
    return (r_max >= r_min) & ((r_max - r_min + 1 >= int(min_rows)) | (z_max - z_min >= np.float32(min_z_span)))


def old_vertical_continuity(ob, du, roll, pitch, hagl, nb=72, inc=5.0, min_rows=3, min_z_span=0.10):
    """bin_vertical_continuity() as it was, for uint16 depth without an infrared picture and without a flying-pixel filter."""
    if du.shape != (ob._cur_h, ob._cur_w):
        ob._build_grid(du.shape[1], du.shape[0])
    sub, scale = du[::ob.step, ::ob.step], np.float32(ob.scale)
    z = sub.astype(np.float32)
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    dl_y = (np.float32(-sp) * ob._fb_y + np.float32(cp * cr) * ob._db_y) * scale
    u_dl = (dl_y[:, None] + (np.float32(cp * sr) * scale * ob._rb_x)[None, :]) if sr != 0.0 else dl_y[:, None]
    d_l = z * u_dl
    h_cam = (hagl + sp * ob.cam_dx + cp * cr * ob.cam_dz) if ob.cam_dx else (hagl + ob.cam_dz)
    h_lim = np.float32(h_cam - ob.floor_margin)
    vy, vx = np.nonzero((sub > 0) & (d_l > np.float32(-ob.above)) & (d_l < h_lim))
    if not vy.size:
        return np.zeros(nb, bool)
    zv = z[vy, vx] * scale
    fl_y = np.float32(cp) * ob._fb_y + np.float32(sp * cr) * ob._db_y
    u_fl = (fl_y[vy] + np.float32(sp * sr) * ob._rb_x[vx]) if sp * sr != 0.0 else fl_y[vy]
    u_r1 = (np.float32(cr) * ob._rb_x[vx] - np.float32(sr) * ob._db_y[vy]) if sr != 0.0 else np.float32(cr) * ob._rb_x[vx]
    rng = zv * np.hypot(u_fl, u_r1)
    dl_v = d_l[vy, vx]
    keep = (rng > ob.rmin) & (rng < ob.rmax)
    if ob.floor_slope > 0.0:
        keep &= dl_v < (h_lim - np.float32(ob.floor_slope) * rng)
    if not keep.any():
        return np.zeros(nb, bool)
    az = np.degrees(np.arctan2(u_r1[keep], u_fl[keep])) % 360.0
    bins = np.floor(az / float(inc) + 0.5).astype(np.int32) % nb
    return old_spans(vy[keep], dl_v[keep], bins, nb, min_rows, min_z_span)


def depth_pictures():
    """Bars and boards in front of a wall, thin enough that both ways of the rule (rows and height) decide something; then recorded ones."""
    rng = np.random.RandomState(5)
    for _ in range(40):
        du = np.zeros((480, 640), np.uint16)
        if rng.rand() < 0.7:
            du[:] = rng.randint(2500, 5500)
        for _k in range(rng.randint(1, 9)):
            r, c = rng.randint(0, 470), rng.randint(0, 600)
            du[r:r + rng.randint(1, 40), c:c + rng.randint(5, 300)] = rng.randint(400, 5000)
        du[rng.rand(480, 640) < 0.2] = 0
        yield du
    yield np.zeros((480, 640), np.uint16)
    f = os.path.join(ROOT, "data_bench/depth_cap/depth_cap_desk.npz")       # git-ignored: only where the recording is
    if os.path.exists(f):
        for du in np.load(f)["depth"][::6]:
            yield du


def test_vertical_continuity_is_the_same():
    ob, n = do.Obstacles(mount_pitch_deg=8.6, cam_dz=0.05, cam_dx=0.1), np.zeros(2, int)
    for i, du in enumerate(depth_pictures()):
        for roll, pitch in ((0.0, 0.0), (0.04, -0.06), (-0.10, 0.08)):
            for kw in ({}, {"min_rows": 12, "min_z_span": 0.25}):
                want = old_vertical_continuity(ob, du, roll, pitch, 1.2 + 0.01 * i, **kw)
                assert np.array_equal(ob.bin_vertical_continuity(du, roll, pitch, 1.2 + 0.01 * i, **kw), want)
                n += (want.sum(), (~want).sum())
    assert n.min() > 1000


def test_floor_plane_is_the_same(monkeypatch):
    """np.cross() written out: with the old call put back every number of the result has to be equal."""
    src = open(do.__file__).read()
    new = src[src.index("    ea, eb = p1 - p0, p2 - p0"):src.index("    lens = np.linalg.norm(ns, axis=1)")]
    ns = dict(vars(do))
    exec(compile(src.replace(new, "    ns = np.cross(p1 - p0, p2 - p0)\n").replace("from __future__", "# "), do.__file__, "exec"), ns)
    h, found = 1.2, 0
    ob = do.Obstacles(mount_pitch_deg=8.6)
    rng = np.random.RandomState(8)
    for roll, pitch in ((0.0, 0.0), (0.03, 0.02), (-0.04, -0.03)):
        u = math.cos(roll) * math.cos(pitch) * ob._db_y - math.sin(pitch) * ob._fb_y
        z = np.where(u > 0.05, h / np.maximum(u, 0.05), 0.0)[:, None] * (1.0 + 0.004 * rng.randn(120, 160))
        du = np.repeat(np.repeat(np.where(z < 6.0, z * 1000.0, 0.0), 4, 0), 4, 1).astype(np.uint16)
        kw = dict(roll=roll, pitch=pitch, hagl=h, mount_pitch_deg=8.6)
        a, b = do.estimate_floor_plane_ransac(du, **kw), ns["estimate_floor_plane_ransac"](du, **kw)
        assert a == b
        found += a is not None
    assert found


# ---- xy_fusion.py ----
def old_enforce_pd(self):
    if not np.all(np.isfinite(self.P)):
        self.P = np.diag([self.p0_xy ** 2, self.p0_xy ** 2, self.p0_yaw ** 2, self.p0_belly ** 2, self.p0_belly ** 2])
        return
    P = 0.5 * (self.P + self.P.T)
    diag_min = float(min(P[0, 0], P[1, 1], P[2, 2], P[3, 3], P[4, 4]))
    diag_max = float(max(P[0, 0], P[1, 1], P[2, 2], P[3, 3], P[4, 4]))
    need_repair = (diag_min < 1e-8 or diag_max > 100.0)
    if not need_repair:
        try:
            np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            need_repair = True
    if need_repair:
        w, V = np.linalg.eigh(P)
        w = np.clip(w, 1e-8, 100.0)
        P = (V * w[None, :]).dot(V.T)
        P = 0.5 * (P + P.T)
    self.P = P


def test_covariance_guard_is_the_same():
    f, rng = xy_fusion.FusionEKF(), np.random.RandomState(2)
    for i in range(400):
        A = rng.randn(5, 5) * 10.0 ** rng.uniform(-4, 1)
        P = A.dot(A.T) if i % 2 else A + A.T                # good ones, and ones that need the repair
        if i % 10 == 3:                                     # just inside and just outside the limits 1e-8 and 100
            P = P / P.max() * (99.0, 101.0)[i // 10 % 2]
        if i % 10 == 7:
            P = P / P.diagonal().min() * (0.9e-8, 1.1e-8)[i // 10 % 2]
        if i % 50 == 0:
            P[rng.randint(5), rng.randint(5)] = (np.nan, np.inf)[i // 50 % 2]
        out = []
        for fn in (old_enforce_pd, type(f)._enforce_pd):
            f.P = P.copy()
            fn(f)
            out.append(f.P)
        assert np.array_equal(out[0], out[1])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
