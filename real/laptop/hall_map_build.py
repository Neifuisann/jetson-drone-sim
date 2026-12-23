#!/usr/bin/env python3
"""Build one sharp lidar map from several flights by moving all scans of all flights together (bundle adjustment).

Usage:
  source /opt/ros/jazzy/setup.bash; source ros2_ws/install/setup.bash
  python3 real/laptop/hall_map_build.py solve <out.npz> <lidar_truth.npz ...>       # one per flight (lidar_truth.py)
  python3 real/laptop/hall_map_build.py refine <solved.npz> <out.npz>             # new tracks, kept only per flight that gets sharper
  python3 real/laptop/hall_map_build.py map <solved.npz> <map.npz> [--only rec_a rec_b] [--skip rec_c]
  python3 real/laptop/hall_map_build.py thick <map.npz ...>                         # wall thickness of saved maps

Why: `scan_loc.py merge` lines flights up one after another and never goes back, so what the first flight's EKF drifted
stays in the map. In hall_merged_20261220.npz one wall is 0.5-1 m thick, and a scan matches it equally well anywhere in
that band: the localiser cannot be better than that. Here every 0.5 s of every flight is a keyframe with its own pose:
  - EKF motion between neighbouring keyframes holds a flight together (it is good over 0.5 s, it drifts over minutes)
  - a point is pulled along the wall's normal to *random* points of other keyframes near it. The nearest point would
    not do: inside a thick wall the nearest point is always a few cm away and nothing moves
  - the gate shrinks from 0.8 m to 0.25 m, so that a box in front of a wall is not pulled into the wall
The S2's own range noise makes walls thick too: single scans of 12 flights scatter 0.05-0.06 m (1 sigma) at 4-6 m, 0.10 m
at 10.5 m and 0.14 m at 12 m (sigma_r below). So the map stores the middle of the wall, weighted by that noise, and not
every cell that was ever hit. Cells that beams mostly pass through (people, the pilot walking behind) are dropped.
The lidar_truth.py track is only the start. `solve` writes the poses of all keyframes, which are also the reference
track for replay_bag_supervisor.py (a held-out flight can be left out of the map with --skip).
"""
import argparse
import math
import multiprocessing as mp
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lidar_truth import load, retrack, sl, window  # noqa: E402

wrap = sl.wrap


def sigma_r(r):
    """Range noise of the YDLIDAR S2 in this hall, m."""
    return np.maximum(0.05, 0.012 * np.asarray(r))


def world(P, pts, k):
    c, s = np.cos(P[k, 2]), np.sin(P[k, 2])
    return np.column_stack((P[k, 0] + c * pts[:, 0] - s * pts[:, 1], P[k, 1] + s * pts[:, 0] + c * pts[:, 1]))


class Normal:
    """Sparse Gauss-Newton system over (K, 3) poses, solved by conjugate gradients. The walls tie every flight to every
    other, so a direct factorisation fills up (minutes with the laptop's plain BLAS); the part near the diagonal (EKF
    motion + each keyframe's own terms) factorises in ms and is the preconditioner."""

    def __init__(self, K):
        self.K, self.i, self.j, self.v, self.b = K, [], [], [], np.zeros(3 * K)

    def add(self, ks, Js, r, w):
        """Residuals r (N,) with weights w; ks: list of (N,) pose indices, Js: list of (N, 3)."""
        for ka, Ja in zip(ks, Js):
            for u in range(3):
                self.b += np.bincount(3 * ka + u, -w * Ja[:, u] * r, minlength=len(self.b))
                for kb, Jb in zip(ks, Js):
                    for v in range(3):
                        self.i.append(3 * ka + u)
                        self.j.append(3 * kb + v)
                        self.v.append(w * Ja[:, u] * Jb[:, v])

    def solve(self, damp=1e-3):
        n = 3 * self.K
        H = coo_matrix((np.concatenate(self.v), (np.concatenate(self.i), np.concatenate(self.j))), (n, n)).tocsr()
        H = H + coo_matrix((np.full(n, damp), (np.arange(n), np.arange(n))), (n, n)).tocsr()
        c = H.tocoo()
        m = np.abs(c.row - c.col) <= 14
        M = splu(coo_matrix((c.data[m], (c.row[m], c.col[m])), (n, n)).tocsc(), permc_spec="NATURAL")
        x, _ = cg(H, self.b, maxiter=300, tol=1e-4, atol=0.0, M=LinearOperator((n, n), M.solve))
        return x.reshape(-1, 3)


def add_odom(N, P, E, a, b, s_xy=0.015, s_k=0.06, s_yaw=math.radians(0.4)):
    """EKF motion a -> b, Huber (the EKF jumps when it takes a correction)."""
    ce, se = np.cos(E[a, 2]), np.sin(E[a, 2])
    d = E[b, :2] - E[a, :2]
    m = np.column_stack((ce * d[:, 0] + se * d[:, 1], -se * d[:, 0] + ce * d[:, 1]))
    c, s = np.cos(P[a, 2]), np.sin(P[a, 2])
    D = P[b, :2] - P[a, :2]
    sig = s_xy + s_k * np.hypot(*d.T)
    o, z = np.ones(len(a)), np.zeros(len(a))
    rx = c * D[:, 0] + s * D[:, 1] - m[:, 0]
    ry = -s * D[:, 0] + c * D[:, 1] - m[:, 1]
    h = 1 / np.maximum(1.0, np.hypot(rx, ry) / sig / 2.0) / sig ** 2
    N.add([a, b], [np.column_stack((-c, -s, -s * D[:, 0] + c * D[:, 1])), np.column_stack((c, s, z))], rx, h)
    N.add([a, b], [np.column_stack((s, -c, -c * D[:, 0] - s * D[:, 1])), np.column_stack((-s, c, z))], ry, h)
    ra = wrap(P[b, 2] - P[a, 2] - (E[b, 2] - E[a, 2]))
    N.add([a, b], [np.column_stack((z, z, -o)), np.column_stack((z, z, o))], ra,
          1 / np.maximum(1.0, np.abs(ra) / s_yaw / 2.0) / s_yaw ** 2)


def add_prior(N, P, X, k, s_xy, s_yaw, c_gm=None):
    o, z = np.ones(len(k)), np.zeros(len(k))
    d = P[k] - X
    d[:, 2] = wrap(d[:, 2])
    e2 = (d[:, 0] ** 2 + d[:, 1] ** 2) / s_xy ** 2 + d[:, 2] ** 2 / s_yaw ** 2
    w = np.ones(len(k)) if c_gm is None else 1 / (1 + e2 / c_gm ** 2) ** 2
    for u, s in ((0, s_xy), (1, s_xy), (2, s_yaw)):
        J = np.column_stack([o if v == u else z for v in range(3)])
        N.add([k], [J], d[:, u], w / s ** 2)


def add_walls(N, P, pts, kid, gate, rng, per=6, tang=0.35):
    """Point-to-line pulls between points of different keyframes. Returns the RMS of the normal distances."""
    # a fresh random part of the points each time: 30 per keyframe pull, 12 per keyframe are pulled towards. Few enough
    # that "all points within the gate" really is all of them, not the nearest few hundred
    rk = rng.random(len(pts))
    cnt_k = np.bincount(kid, minlength=len(P))[kid]
    sel = np.nonzero(rk < 30.0 / cnt_k)[0]
    ref = rk[sel] < 12.0 / cnt_k[sel]
    kid = kid[sel]
    W = world(P, pts[sel], kid)
    var = sigma_r(np.hypot(*pts[sel].T)) ** 2
    ridx = np.nonzero(ref)[0]
    tree = cKDTree(W[ridx])
    # line direction from everything near the point: wide enough to see past the thickness of the wall
    rn = max(0.40, 1.5 * gate)
    _, nb = tree.query(W, k=256, distance_upper_bound=rn, workers=-1)
    ok = nb < len(ridx)
    X = np.where(ok[..., None], W[ridx[np.minimum(nb, len(ridx) - 1)]], 0.0)
    cnt = np.maximum(ok.sum(1), 1)
    mu = X.sum(1) / cnt[:, None]
    D = np.where(ok[..., None], X - mu[:, None], 0.0)
    C = np.einsum("nki,nkj->nij", D, D) / cnt[:, None, None]
    lam, vec = np.linalg.eigh(C)
    n = vec[:, :, 0]
    line = (cnt >= 8) & (lam[:, 0] < 0.35 * lam[:, 1])
    inr = ok & (np.linalg.norm(X - W[:, None], axis=2) < math.hypot(gate, tang))
    c = inr.sum(1)
    base = np.nonzero(line & (c > 0))[0]
    order = np.argsort(~inr[base], axis=1, kind="stable")  # neighbours in range first
    I, J = [], []
    for _ in range(per):
        q = order[np.arange(len(base)), (rng.random(len(base)) * c[base]).astype(int)]
        I.append(base)
        J.append(ridx[nb[base, q]])
    I, J = np.concatenate(I), np.concatenate(J)
    d = W[I] - W[J]
    nI = n[I]
    r = np.einsum("ij,ij->i", d, nI)
    t = np.abs(d[:, 0] * -nI[:, 1] + d[:, 1] * nI[:, 0])
    keep = (np.abs(kid[I] - kid[J]) > 6) & (np.abs(r) < gate) & (t < tang)
    keep &= np.abs(np.einsum("ij,ij->i", n[J], nI)) > 0.8
    I, J, r, nI = I[keep], J[keep], r[keep], nI[keep]
    c_gm = 0.6 * gate
    w = 1 / (1 + (r / c_gm) ** 2) ** 2 / (var[I] + var[J] + (0.2 * gate) ** 2)
    # random partners are many and correlated: a keyframe's walls together weigh as ~30 independent points
    w = w * 30.0 / np.maximum(30.0, np.bincount(kid[I], minlength=len(P))[kid[I]])

    def jac(idx, sgn):
        a = W[idx] - P[kid[idx], :2]
        return sgn * np.column_stack((nI[:, 0], nI[:, 1], -a[:, 1] * nI[:, 0] + a[:, 0] * nI[:, 1]))
    N.add([kid[I], kid[J]], [jac(I, 1.0), jac(J, -1.0)], r, w)
    return math.sqrt(float(np.mean(r ** 2))), len(I)


def gather(truths):
    """Keyframes of all flights from their lidar_truth.py files."""
    P, E, X, G, T, S, pts, kid, names, bags = [], [], [], [], [], [], [], [], [], []
    k0 = 0
    for s, f in enumerate(truths):
        z = np.load(f)
        run = load(str(z["bag"]))
        names.append(os.path.basename(f)[:-4])
        bags.append(str(z["bag"]))
        T0 = z["T0"]
        for q, t in enumerate(z["t"]):
            i = int(np.argmin(np.abs(run["t"] - t)))
            L = window(run, i, 0.35)
            e = run["ekf"][i, :3]
            c, sn = math.cos(T0[2]), math.sin(T0[2])
            P.append([T0[0] + c * e[0] - sn * e[1], T0[1] + sn * e[0] + c * e[1], T0[2] + e[2]])
            E.append(e)
            X.append(z["pose"][q])
            G.append(z["good"][q])
            T.append(t)
            S.append(s)
            pts.append(L)
            kid.append(np.full(len(L), k0))
            k0 += 1
        print("  %s: %d keyframes" % (names[-1], len(z["t"])), flush=True)
    P, E, X, G, T, S = map(np.array, (P, E, X, G, T, S))
    return dict(pose=P, ekf=E, t=T, sess=S, names=np.array(names), bags=np.array(bags), pts=np.concatenate(pts),
                kid=np.concatenate(kid), ref=X, ref_good=G)


def adjust(z, iters=60, gate0=0.8, seed=0, shake=0.0, settle=25):
    """Move all keyframes together, from the tracks in z["ref"]. Changes z["pose"].
    shake: m, moves every flight's start by up to this much (and 8 deg per m), to see if the answer depends on it."""
    rng = np.random.default_rng(seed)
    P, E, X, G, T, S, pts, kid = (z[k] for k in ("pose", "ekf", "ref", "ref_good", "t", "sess", "pts", "kid"))
    if shake:
        for s in range(len(z["names"])):
            q = np.append(rng.uniform(-shake, shake, 2), math.radians(8) * rng.uniform(-shake, shake))
            ctr = X[S == s, :2].mean(0)
            for A in (X, P):
                d, c, sn = A[S == s, :2] - ctr, math.cos(q[2]), math.sin(q[2])
                A[S == s, :2] = ctr + q[:2] + d @ np.array([[c, sn], [-sn, c]])
                A[S == s, 2] += q[2]
    a = np.nonzero((S[1:] == S[:-1]) & (np.diff(T) < 3.0))[0]
    a2 = np.nonzero((S[4:] == S[:-4]) & (T[4:] - T[:-4] < 4.0))[0]
    g = np.nonzero(G)[0]
    print("  %d keyframes, %d points" % (len(P), len(pts)))

    def odom(N):
        add_odom(N, P, E, a, a + 1)
        add_odom(N, P, E, a2, a2 + 4, s_xy=0.03)
    for it in range(settle):  # a smooth track near the reference
        N = Normal(len(P))
        odom(N)
        add_prior(N, P, X[g], g, 0.4, math.radians(4), c_gm=max(1.5, 6.0 * 0.85 ** it))
        P = P + N.solve()
    for it in range(iters):
        f = min(1.0, it / (0.75 * iters))
        gate = gate0 * (0.25 / gate0) ** f
        N = Normal(len(P))
        odom(N)
        rms, n = add_walls(N, P, pts, kid, gate, rng)
        # the frame itself: keep the old map's frame (weak, on all keyframes together)
        add_prior(N, P, X[g], g, 3.0, math.radians(30), c_gm=1.0)
        d = N.solve()
        P = P + np.clip(d, -0.3, 0.3)
        if settle and (it % 5 == 0 or it == iters - 1):
            print("  it %2d gate %.2f m, %d pulls, rms %.3f m, step max %.3f m" % (
                it, gate, n, rms, np.abs(d[:, :2]).max()), flush=True)
    P[:, 2] = wrap(P[:, 2])
    z["pose"] = P
    return z


def sharpness(z):
    """How well flights agree: mean log density of the *other* flights' points (0.1 m blur) at each flight's points.
    Higher is better; compares two solutions of the same flights (the RMS of the pulls does not, it depends on the gate)."""
    W, s = world(z["pose"], z["pts"], z["kid"]), z["sess"][z["kid"]]
    w = (0.05 / sigma_r(np.hypot(*z["pts"].T))) ** 2
    ij = ((W - W.min(0) + 1.0) / 0.05).astype(int)
    D = []
    for k in range(len(z["names"])):
        H, m = np.zeros(ij.max(0) + 20), s == k
        np.add.at(H, (ij[m, 0], ij[m, 1]), w[m])
        D.append(gaussian_filter(H, 2) / math.sqrt(m.sum()))
    A = sum(D)
    return np.array([np.average(np.log(np.maximum((A - D[k])[ij[s == k, 0], ij[s == k, 1]], 0) + 1e-3), weights=w[s == k])
                     for k in range(len(D))])


def _retrack(a):
    """Track one flight again in a map made of the other flights."""
    z, k = a
    g, _, _ = build(z, skip=[str(z["names"][k])], n_max=50000)
    q = np.nonzero(z["sess"] == k)[0]
    run = load(str(z["bags"][k]))
    kf = [int(np.argmin(np.abs(run["t"] - t))) for t in z["t"][q]]
    r = retrack(run, g, kf, z["pose"][q], 1.0)
    return q, r["pose"], r["good"]


def refine(z, rounds=5, procs=6):
    """Pulls alone stop in the nearest minimum. So every flight is also searched again (+-1 m) in the map of the others,
    smoothed with its own EKF motion, and takes the new track only if it then agrees better with the others. Then all are
    adjusted together with a small gate. Stops when nothing gets better."""
    sb = sharpness(z)
    print("  start: sharpness %.3f" % sb.mean(), flush=True)
    for r in range(rounds):
        with mp.Pool(procs) as pool:
            new = pool.map(_retrack, [(z, k) for k in range(len(z["names"]))], chunksize=1)
        took = []
        for k, (q, p, g) in enumerate(new):
            if g.sum() < 10:
                continue
            n = dict(z)
            n["pose"] = z["pose"].copy()
            n["pose"][q] = smooth(z["ekf"][q], z["t"][q], z["pose"][q], p, g)
            v = sharpness(n)[k]
            if v > sb[k] + 0.02:
                took.append("%s %.2f>%.2f" % (z["names"][k][-6:], sb[k], v))
                z, sb = n, sharpness(n)
        n = dict(z)
        n["pose"] = z["pose"].copy()
        n = adjust(n, 25, gate0=0.35, seed=r + 1, settle=0)
        sn = sharpness(n)
        print("  round %d: new tracks: %s; sharpness %.3f, adjusted %.3f" % (r + 1, ", ".join(took) or "none", sb.mean(),
                                                                           sn.mean()), flush=True)
        better = sn.mean() > sb.mean() + 0.005
        if better:
            z, sb = n, sn
        if not took and not better:
            break
    print("  per flight: " + " ".join("%s %.2f" % (a[-6:], v) for a, v in zip(z["names"], sb)))
    return z


def smooth(E, T, P, X, good):
    """One flight's EKF motion bent onto the good poses X, starting from P."""
    P = P.copy()
    a = np.nonzero(np.diff(T) < 3.0)[0]
    a2 = np.nonzero(T[4:] - T[:-4] < 4.0)[0]
    g = np.nonzero(good)[0]
    for it in range(25):
        N = Normal(len(P))
        add_odom(N, P, E, a, a + 1)
        add_odom(N, P, E, a2, a2 + 4, s_xy=0.03)
        add_prior(N, P, X[g], g, 0.2, math.radians(2), c_gm=max(1.5, 8.0 * 0.85 ** it))
        P = P + N.solve()
    return P


def ridge(W, r, kid, rad=0.35, it=12):
    """Slide points across their wall to its middle: mean shift along the normal, weighted by the range noise.
    Returns points (only those on something line-like or dense) and how many keyframes support each."""
    w = 1 / sigma_r(r) ** 2
    tree = cKDTree(W)
    Q = W.copy()
    n = np.zeros_like(W)
    sup = np.zeros(len(W), int)
    keep = np.zeros(len(W), bool)
    for s0 in range(0, len(W), 4000):
        ix = np.arange(s0, min(s0 + 4000, len(W)))
        for a, nb in zip(ix, tree.query_ball_point(W[ix], 0.6, workers=-1)):
            nb = np.asarray(nb)
            if len(nb) < 6:
                continue
            X, wx = W[nb], w[nb]
            mu = np.average(X, axis=0, weights=wx)
            D = (X - mu) * np.sqrt(wx)[:, None]
            lam, v = np.linalg.eigh(D.T @ D / wx.sum())
            d = X - W[a]
            if lam[0] < 0.35 * lam[1]:
                nn, tt = v[:, 0], v[:, 1]
                near = np.abs(d @ tt) < 0.30
                e, we, z = d[near] @ nn, wx[near], 0.0
                for q in range(it):
                    h = 0.30 if q < 3 else 0.15
                    g = we * np.exp(-0.5 * ((e - z) / h) ** 2)
                    z2 = float(np.dot(g, e) / g.sum())
                    if abs(z2 - z) < 1e-3:
                        break
                    z = z2
                if abs(z) > rad:
                    continue
                Q[a] = W[a] + z * nn
                sup[a] = len(np.unique(kid[nb[near][np.abs(e - z) < 0.15]]))
            else:
                near = np.hypot(*d.T) < 0.15
                Q[a] = np.average(X[near], axis=0, weights=wx[near])
                sup[a] = len(np.unique(kid[nb[near]]))
            keep[a] = True
    return Q[keep], sup[keep]


def pass_ratio(P, z, flights, cell=0.10, short=0.45):
    """How solid the map is at points P (N, 2): the share of looks that ended there and did not go on, averaged over the
    flights that looked there >= 4 times. Per flight, because someone standing in one place is solid for a whole flight:
    in the 2026-12-19..21 bags people 3-5 m from home hid the walls from the next flight's match."""
    m = np.isin(z["sess"][z["kid"]], flights)
    kid, L = z["kid"][m], z["pts"][m]
    fl = z["sess"][kid]
    W = world(z["pose"], L, kid)
    org = W.min(0) - 1.0
    nx, ny = ((W.max(0) - org) / cell).astype(int) + 12
    r = np.hypot(*L.T)
    d = (W - z["pose"][kid, :2]) / r[:, None]
    lim = r - np.maximum(short, 3 * sigma_r(r))

    def count(X, k):
        ij = ((X - org) / cell).astype(int)
        u = np.unique((k.astype(np.int64) * nx + ij[:, 0]) * ny + ij[:, 1])
        return np.bincount(u % (nx * ny), minlength=nx * ny).reshape(nx, ny).astype(float)
    num, den = np.zeros((nx, ny)), np.zeros((nx, ny))
    for f in flights:
        q = fl == f
        H = count(W[q], kid[q])
        X, K = [], []
        for s in np.arange(0.3, 12.5, cell):
            g = q & (s < lim)
            X.append(W[g] - (r[g] - s)[:, None] * d[g])
            K.append(kid[g])
        F = count(np.concatenate(X), np.concatenate(K))
        H3 = sum(np.roll(np.roll(H, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1))
        seen = (H3 + F) >= 4
        num += np.where(seen, H3 / np.maximum(H3 + F, 1), 0.0)
        den += seen
    ij = ((P - org) / cell).astype(int)
    return (num / np.maximum(den, 1))[ij[:, 0], ij[:, 1]]


def build(z, only=None, skip=(), min_kf=5, res=0.05, solid=0.55, n_max=120000):
    """GridMap from the solved poses: middle of each wall, seen by >= min_kf keyframes, not mostly looked through."""
    names = [str(n) for n in z["names"]]
    use = np.array([(not only or n in only) and n not in skip for n in names])
    ku = np.nonzero(use[z["sess"]])[0]
    r = np.hypot(*z["pts"].T)
    m = use[z["sess"][z["kid"]]] & (r < 12.5)
    W, kid, r = world(z["pose"], z["pts"][m], z["kid"][m]), z["kid"][m], r[m]
    if len(W) > n_max:  # enough for the middle of a wall, and the ridge search is a Python loop
        q = np.random.default_rng(0).permutation(len(W))[:n_max]
        W, kid, r = W[q], kid[q], r[q]
    q = pass_ratio(W, z, np.nonzero(use)[0]) >= solid
    W, kid, r = W[q], kid[q], r[q]
    Q, sup = ridge(W, r, kid)
    Q = Q[sup >= min_kf]
    g = sl.GridMap.build(Q, res=res, min_hits=2)
    poses = np.column_stack((z["t"][ku], z["pose"][ku]))
    if len(poses) > 2000:
        poses = poses[np.linspace(0, len(poses) - 1, 2000, dtype=int)]
    return g, poses, int(use.sum())


def thickness(g):
    """(p50, p90) of how thick straight walls are, m: spread across the wall of the occupied cells within 0.6 m along it
    and 0.6 m across it. Corners and clutter are left out."""
    P = sl._grid_occ_pts(g, dtype=np.float64)
    t = cKDTree(P)
    out = []
    for p, nb in zip(P, t.query_ball_point(P, 1.0)):
        if len(nb) < 12:
            continue
        D = P[nb] - P[nb].mean(0)
        lam, v = np.linalg.eigh(D.T @ D / len(nb))
        if lam[0] < 0.25 * lam[1]:
            d = np.abs(D @ v[:, 1]) < 0.6
            if d.sum() >= 8:
                out.append(np.ptp(D[d] @ v[:, 0]))
    return np.percentile(out, [50, 90]) if out else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("solve")
    p.add_argument("out")
    p.add_argument("truth", nargs="+")
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shake", type=float, default=0.0)
    p.add_argument("--rounds", type=int, default=5)
    p = sp.add_parser("refine")
    p.add_argument("solved")
    p.add_argument("out")
    p.add_argument("--rounds", type=int, default=5)
    p = sp.add_parser("map")
    p.add_argument("solved")
    p.add_argument("out")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--min-kf", type=int, default=5)
    p.add_argument("--solid", type=float, default=0.55, help="share of beams that must stop in a cell; 0.45 kept people, 0.65 lost walls (2026-12-22)")
    p = sp.add_parser("thick")
    p.add_argument("maps", nargs="+")
    a = ap.parse_args()
    if a.cmd == "solve":
        z = adjust(gather(a.truth), a.iters, seed=a.seed, shake=a.shake)
        np.savez_compressed(a.out, **refine(z, a.rounds))
    elif a.cmd == "refine":
        np.savez_compressed(a.out, **refine(dict(np.load(a.solved)), a.rounds))
    elif a.cmd == "map":
        g, poses, n = build(np.load(a.solved), a.only, a.skip, a.min_kf, solid=a.solid)
        g.save(a.out, poses=poses, rmax=np.array(12.5), n_sessions=np.array(n))
        print("%s: %d flights, %d cells, walls %.2f / %.2f m thick (p50 / p90)" % (
            (a.out, n, int(g.occ.sum())) + tuple(thickness(g))))
    else:
        for f in a.maps:
            print("%s: walls %.2f / %.2f m thick (p50 / p90)" % ((f,) + tuple(thickness(sl.GridMap.load(f)))))


if __name__ == "__main__":
    main()
