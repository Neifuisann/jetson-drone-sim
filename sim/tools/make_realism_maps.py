#!/usr/bin/env python3
"""Exact SDF 2D lidar raycaster and deterministic prior-map generator for the 6-mode SITL realism suite.

Parses `<link>` collision geometry (`<box>` and `<cylinder>`) directly from Gazebo model SDFs,
raycasts 360-beam 2D YDLidar S2 Pro scans (`rmin=0.12 m`, `rmax=8.0 m`) at the true lidar height
(`z = 1.73 m` = 1.5 m flight altitude + 0.23 m mount), and builds deterministic `scan_loc.GridMap`
`.npz` maps:

  python3 sim/tools/make_realism_maps.py --out-dir /tmp/realism_maps

Outputs in `--out-dir`:
  corridor_alias_map.npz          Exact raycast map of indoor_corridor_alias_room (Mode 3)
  white_floor_map.npz             Exact raycast map of indoor_white_floor_room (Modes 1 & 5)
  multizone_mode4b/               5 prior .npz maps for Mode 4b warm-start testing:
    prior_distractor_1.npz          Distinct narrow gallery (rotated)
    prior_distractor_2.npz          Distinct L-shaped lab (rotated)
    prior_distractor_3.npz          Distinct small workshop (rotated)
    prior_distractor_4.npz          Distinct wide multi-pillar depot (rotated)
    prior_multizone_rot_clutter.npz Exact indoor_multizone_room Takeoff Hall rotated +127 deg
                                    with temporary occluding prior clutter -> live scans yield
                                    inl ~ 0.68-0.74 (passes AutoMap min_inl=0.68, max_res<=0.06 m).

Also imported by `real/laptop/test_sim_worlds.py` for offline SDF verification.
"""
import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOOPCLOSE_DIR = ROOT / "real" / "loopclose"
if str(LOOPCLOSE_DIR) not in sys.path:
    sys.path.insert(0, str(LOOPCLOSE_DIR))

from scan_loc import GridMap, _thick_wall_tables, wrap  # noqa: E402

# Default YDLidar S2 Pro params matching sim/models/x500_full/model.sdf
LIDAR_SAMPLES = 360
LIDAR_ANGLE_MIN = -math.pi
LIDAR_ANGLE_INC = 2.0 * math.pi / LIDAR_SAMPLES
LIDAR_RMIN = 0.12
LIDAR_RMAX = 8.0
LIDAR_Z_SLICE = 1.73  # 1.50 m cruise altitude + 0.23 m lidar mount above base_link

MODELS_DIR = ROOT / "sim" / "models"


def _parse_pose(elem):
    if elem is None or not elem.text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    vals = [float(v) for v in elem.text.strip().split()]
    while len(vals) < 6:
        vals.append(0.0)
    return tuple(vals[:6])


def parse_sdf_obstacles(sdf_path, z_slice=LIDAR_Z_SLICE):
    """Parse 2D cross-section obstacles (boxes & cylinders) intersecting height `z_slice` from a static model SDF.

    Returns dict(boxes=[...], cylinders=[...], links=[...], white_patches=[...]) where:
      - box:       dict(name, cx, cy, hx, hy, yaw, zmin, zmax)
      - cylinder:  dict(name, cx, cy, r, zmin, zmax)
      - white_patches: visual-only links named containing 'white_floor' with (x0, x1, y0, y1)
    """
    tree = ET.parse(str(sdf_path))
    root = tree.getroot()
    model = root.find("model")
    if model is None:
        raise ValueError("No <model> element in %s" % sdf_path)

    boxes = []
    cylinders = []
    white_patches = []
    all_links = []

    for link in model.findall("link"):
        name = link.attrib.get("name", "")
        lx, ly, lz, _lr, _lp, lyaw = _parse_pose(link.find("pose"))
        all_links.append(name)

        # Track visual-only white floor patches
        if "white_floor" in name:
            vis = link.find("visual")
            if vis is not None:
                b = vis.find("geometry/box/size")
                if b is not None and b.text:
                    sx, sy, _sz = [float(v) for v in b.text.strip().split()]
                    vx, vy, _vz, _, _, _ = _parse_pose(vis.find("pose"))
                    cx, cy = lx + vx, ly + vy
                    white_patches.append({
                        "name": name,
                        "x0": cx - 0.5 * sx,
                        "x1": cx + 0.5 * sx,
                        "y0": cy - 0.5 * sy,
                        "y1": cy + 0.5 * sy,
                    })

        for col in link.findall("collision"):
            cx0, cy0, cz0, _cr, _cp, cyaw0 = _parse_pose(col.find("pose"))
            c_l, s_l = math.cos(lyaw), math.sin(lyaw)
            wx = lx + c_l * cx0 - s_l * cy0
            wy = ly + s_l * cx0 + c_l * cy0
            wz = lz + cz0
            wyaw = lyaw + cyaw0

            box = col.find("geometry/box/size")
            if box is not None and box.text:
                sx, sy, sz = [float(v) for v in box.text.strip().split()]
                zmin, zmax = wz - 0.5 * sz, wz + 0.5 * sz
                if zmin <= z_slice <= zmax:
                    boxes.append({
                        "name": name,
                        "cx": wx,
                        "cy": wy,
                        "hx": 0.5 * sx,
                        "hy": 0.5 * sy,
                        "yaw": wyaw,
                        "zmin": zmin,
                        "zmax": zmax,
                    })
            cyl = col.find("geometry/cylinder")
            if cyl is not None:
                r = float(cyl.findtext("radius", "0"))
                length = float(cyl.findtext("length", "0"))
                zmin, zmax = wz - 0.5 * length, wz + 0.5 * length
                if r > 0.0 and zmin <= z_slice <= zmax:
                    cylinders.append({
                        "name": name,
                        "cx": wx,
                        "cy": wy,
                        "r": r,
                        "zmin": zmin,
                        "zmax": zmax,
                    })

    return {
        "model_name": model.attrib.get("name", ""),
        "boxes": boxes,
        "cylinders": cylinders,
        "links": all_links,
        "white_patches": white_patches,
    }


def min_obstacle_clearance(geom, px, py):
    """Exact 2D signed distance from point (px, py) to nearest obstacle boundary (> 0 means free space)."""
    best = float("inf")
    for b in geom["boxes"]:
        dx = px - b["cx"]
        dy = py - b["cy"]
        c, s = math.cos(-b["yaw"]), math.sin(-b["yaw"])
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        qx = abs(lx) - b["hx"]
        qy = abs(ly) - b["hy"]
        if qx > 0.0 or qy > 0.0:
            dist = math.hypot(max(qx, 0.0), max(qy, 0.0))
        else:
            dist = max(qx, qy)  # negative inside obstacle
        if dist < best:
            best = dist
    for cy in geom["cylinders"]:
        dist = math.hypot(px - cy["cx"], py - cy["cy"]) - cy["r"]
        if dist < best:
            best = dist
    return best


def raycast_scan(geom, pose_xyyaw, samples=LIDAR_SAMPLES, angle_min=LIDAR_ANGLE_MIN,
                 angle_inc=LIDAR_ANGLE_INC, rmin=LIDAR_RMIN, rmax=LIDAR_RMAX,
                 noise_std=0.0, rng=None, extra_boxes=None):
    """Exact vectorized 2D raycast against parsed SDF obstacles.

    Returns:
      L_body: (M, 2) float64 valid hit points in body FLU frame (x fwd, y left)
      ranges: (samples,) float64 array of beam ranges (np.inf for no hit)
    """
    px, py, pyaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    ang = angle_min + angle_inc * np.arange(samples, dtype=np.float64)
    w_ang = ang + pyaw
    dx = np.cos(w_ang)
    dy = np.sin(w_ang)
    best_t = np.full(samples, np.inf, dtype=np.float64)

    boxes = list(geom["boxes"]) + (list(extra_boxes) if extra_boxes else [])
    for b in boxes:
        c, s = math.cos(-b["yaw"]), math.sin(-b["yaw"])
        ox = px - b["cx"]
        oy = py - b["cy"]
        # Ray origin & direction in box local frame
        ro_x = c * ox - s * oy
        ro_y = s * ox + c * oy
        rd_x = c * dx - s * dy
        rd_y = s * dx + c * dy
        hx, hy = b["hx"], b["hy"]

        # X slab
        with np.errstate(divide="ignore", invalid="ignore"):
            tx1 = (-hx - ro_x) / rd_x
            tx2 = (hx - ro_x) / rd_x
            ty1 = (-hy - ro_y) / rd_y
            ty2 = (hy - ro_y) / rd_y

        par_x = np.abs(rd_x) < 1e-12
        par_y = np.abs(rd_y) < 1e-12
        tmin_x = np.where(par_x, np.where(abs(ro_x) <= hx, -np.inf, np.inf), np.minimum(tx1, tx2))
        tmax_x = np.where(par_x, np.where(abs(ro_x) <= hx, np.inf, -np.inf), np.maximum(tx1, tx2))
        tmin_y = np.where(par_y, np.where(abs(ro_y) <= hy, -np.inf, np.inf), np.minimum(ty1, ty2))
        tmax_y = np.where(par_y, np.where(abs(ro_y) <= hy, np.inf, -np.inf), np.maximum(ty1, ty2))

        t_enter = np.maximum(tmin_x, tmin_y)
        t_exit = np.minimum(tmax_x, tmax_y)
        hit = (t_exit >= np.maximum(t_enter, 0.0)) & (t_enter >= 0.0)
        best_t = np.where(hit & (t_enter < best_t), t_enter, best_t)

    for cy in geom["cylinders"]:
        ox = px - cy["cx"]
        oy = py - cy["cy"]
        r = cy["r"]
        b_coef = ox * dx + oy * dy
        c_coef = ox * ox + oy * oy - r * r
        disc = b_coef * b_coef - c_coef
        valid = disc >= 0.0
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1 = -b_coef - sq
        t2 = -b_coef + sq
        t_hit = np.where(t1 >= 0.0, t1, t2)
        hit = valid & (t_hit >= 0.0)
        best_t = np.where(hit & (t_hit < best_t), t_hit, best_t)

    ranges = best_t.copy()
    ok = np.isfinite(ranges) & (ranges >= rmin) & (ranges <= rmax)
    if noise_std > 0.0:
        if rng is None:
            rng = np.random.default_rng(0)
        ranges = np.where(ok, ranges + rng.normal(0.0, noise_std, size=samples), np.inf)
        ok = np.isfinite(ranges) & (ranges >= rmin) & (ranges <= rmax)
    ranges = np.where(ok, ranges, np.inf)

    L_body = np.column_stack([ranges[ok] * np.cos(ang[ok]), ranges[ok] * np.sin(ang[ok])])
    return L_body, ranges


def _transform_points_2d(pts, dx, dy, dyaw):
    c, s = math.cos(dyaw), math.sin(dyaw)
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1] + dx
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1] + dy
    return out


def build_sdf_gridmap(geom, poses_xyyaw, res=0.05, min_hits=2, rmax=LIDAR_RMAX,
                      noise_std=0.01, seed=7, extra_boxes=None,
                      frame_rot_deg=0.0, frame_shift_xy=(0.0, 0.0)):
    """Raycast `geom` from `poses_xyyaw` (in world ENU) and build a GridMap (optionally rotated/shifted)."""
    rng = np.random.default_rng(seed)
    all_pts = []
    poses_rows = []
    dyaw = math.radians(frame_rot_deg)
    sx, sy = float(frame_shift_xy[0]), float(frame_shift_xy[1])
    c_f, s_f = math.cos(dyaw), math.sin(dyaw)

    for idx, (px, py, pyaw) in enumerate(poses_xyyaw):
        L, _ = raycast_scan(geom, (px, py, pyaw), rmax=rmax, noise_std=noise_std, rng=rng,
                            extra_boxes=extra_boxes)
        if len(L) == 0:
            continue
        c, s = math.cos(pyaw), math.sin(pyaw)
        W = np.empty((len(L), 2), dtype=np.float64)
        W[:, 0] = c * L[:, 0] - s * L[:, 1] + px
        W[:, 1] = s * L[:, 0] + c * L[:, 1] + py
        if frame_rot_deg != 0.0 or sx != 0.0 or sy != 0.0:
            W = _transform_points_2d(W, sx, sy, dyaw)
        all_pts.append(W)
        mx = c_f * px - s_f * py + sx
        my = s_f * px + c_f * py + sy
        myaw = float(wrap(pyaw + dyaw))
        poses_rows.append((float(idx) * 0.2, mx, my, myaw))

    pts = np.vstack(all_pts)
    g = GridMap.build(pts, res=res, min_hits=min_hits)
    _thick_wall_tables(g)
    poses_arr = np.asarray(poses_rows, dtype=np.float64)
    g.extra = {"poses": poses_arr, "rmax": np.array(float(rmax))}
    return g, poses_arr


def _save_grid(g, path, poses_arr, rmax=LIDAR_RMAX):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    g.save(str(path), poses=poses_arr, rmax=np.array(float(rmax)))


def _make_synthetic_room_geom(boxes, cylinders=None):
    return {"model_name": "synthetic_distractor", "boxes": boxes, "cylinders": cylinders or [], "links": [], "white_patches": []}


def _box(cx, cy, sx, sy, yaw=0.0, name="b"):
    return {"name": name, "cx": cx, "cy": cy, "hx": 0.5 * sx, "hy": 0.5 * sy, "yaw": yaw, "zmin": 0.0, "zmax": 3.0}


def _cyl(cx, cy, r, name="c"):
    return {"name": name, "cx": cx, "cy": cy, "r": r, "zmin": 0.0, "zmax": 3.0}


def generate_corridor_alias_map(out_path, seed=11):
    """Build exact dual-section corridor map covering both Section A (rank=3 pilasters x in [-10, +7])
    and Section B (smooth parallel-wall rank=2 zone x in [+7.5, +30]) with poses[0] at spawn (0, 0, 0)."""
    geom = parse_sdf_obstacles(MODELS_DIR / "indoor_corridor_alias_room" / "model.sdf")
    poses = [(0.0, 0.0, 0.0)]
    for x in np.linspace(-8.5, 28.5, 95):
        for y in (-0.4, 0.0, 0.4):
            poses.append((float(x), float(y), 0.0))
    g, poses_arr = build_sdf_gridmap(geom, poses, noise_std=0.008, seed=seed)
    _save_grid(g, out_path, poses_arr)
    return g


def generate_white_floor_map(out_path, seed=13):
    """Build exact Mode 1 / Mode 2 / Mode 5 / Mode 8 room map (incl. X-facing wing partitions)
    with poses[0] at spawn (0, 0, 0)."""
    geom = parse_sdf_obstacles(MODELS_DIR / "indoor_white_floor_room" / "model.sdf")
    poses = [(0.0, 0.0, 0.0)]
    for x in np.linspace(-7.5, 8.0, 20):
        for y in (-2.0, -1.0, 0.0, 1.0, 2.0):
            if min_obstacle_clearance(geom, float(x), float(y)) > 0.8:
                poses.append((float(x), float(y), 0.0))
    g, poses_arr = build_sdf_gridmap(geom, poses, noise_std=0.008, seed=seed)
    _save_grid(g, out_path, poses_arr)
    return g


def generate_mode4b_map_set(out_dir, rot_deg=127.0, shift_xy=(0.35, -0.25), seed=42):
    """Generate 5 deterministic prior .npz maps for Mode 4b warm-start testing in `out_dir`.

    Includes:
      - 4 distinct rotated distractor rooms (different dimensions & interior layouts)
      - 1 rotated (+127 deg) & cluttered Takeoff Hall map of `indoor_multizone_room`:
        temporary occluding furniture/crates during the prior mapping flight occluded ~27-29%
        of the Takeoff Hall's wall azimuth from takeoff, so live scans of the clean room match
        the rotated prior at `inl ~ 0.68-0.74` with `med_res <= 0.04 m`.

    File mtimes are set deterministically so `prior_multizone_rot_clutter.npz` sits at candidate
    index 2 of 5 (forcing AutoMap to evaluate and reject distractors before locking the true map).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Matching Takeoff Hall map (rotated + temporary occluding clutter boxes during prior flight)
    mz_geom = parse_sdf_obstacles(MODELS_DIR / "indoor_multizone_room" / "model.sdf")
    # Temporary clutter boxes standing in front of ~28% of Takeoff Hall walls during the prior hover
    # mapping flight (removed before the live flight -> live scans see the real walls behind them,
    # giving ~28% non-inliers and ~72% exact wall inliers -> inl in [0.68, 0.74] and med_res <= 0.03 m).
    prior_clutter = [
        _box(0.50, -2.50, 2.10, 0.40, yaw=0.05, name="clutter_south_rack"),
        _box(-2.60, -0.60, 0.40, 1.80, yaw=-0.08, name="clutter_west_pallet"),
        _box(0.50, 2.80, 1.50, 0.40, yaw=-0.05, name="clutter_north_cart"),
    ]
    # Hover around takeoff (radius 0.35 m, like a real SelfMap takeoff build)
    takeoff_poses = [(0.0, 0.0, 0.0)] + [
        (0.35 * math.cos(a), 0.35 * math.sin(a), 0.0)
        for a in np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
    ]
    g_match, p_match = build_sdf_gridmap(
        mz_geom, takeoff_poses, noise_std=0.010, seed=seed,
        extra_boxes=prior_clutter, frame_rot_deg=rot_deg, frame_shift_xy=shift_xy,
    )
    match_path = out / "prior_multizone_rot_clutter.npz"
    _save_grid(g_match, match_path, p_match)

    # 2. Distractor 1: Narrow rotated gallery (14 m x 5.2 m with asymmetric booths)
    d1_geom = _make_synthetic_room_geom(
        [
            _box(0.0, 2.7, 14.4, 0.2), _box(0.0, -2.7, 14.4, 0.2),
            _box(7.1, 0.0, 0.2, 5.6), _box(-7.1, 0.0, 0.2, 5.6),
            _box(-3.2, 1.6, 0.4, 2.0), _box(2.5, -1.5, 0.4, 2.2),
            _box(4.8, 1.5, 1.6, 0.5, yaw=0.3),
        ],
        [_cyl(-1.0, -1.3, 0.35)],
    )
    d1_poses = [(float(x), 0.0, 0.0) for x in np.linspace(-4.5, 4.5, 21)]
    g1, p1 = build_sdf_gridmap(d1_geom, d1_poses, noise_std=0.01, seed=seed + 1, frame_rot_deg=41.0)
    p_d1 = out / "prior_distractor_1.npz"
    _save_grid(g1, p_d1, p1)

    # 3. Distractor 2: L-shaped laboratory (asymmetric wings)
    d2_geom = _make_synthetic_room_geom(
        [
            _box(0.0, -3.6, 12.4, 0.2), _box(-6.1, 0.0, 0.2, 7.4),
            _box(-3.0, 3.6, 6.4, 0.2), _box(0.1, 5.4, 0.2, 3.8),
            _box(3.1, 7.2, 6.4, 0.2), _box(6.1, 1.8, 0.2, 11.0),
            _box(-2.8, -1.6, 1.8, 0.6, yaw=-0.4), _box(3.2, 2.5, 0.8, 2.4),
        ],
        [_cyl(2.8, -1.4, 0.45)],
    )
    d2_poses = ([(float(x), -1.0, 0.0) for x in np.linspace(-4.0, 4.0, 15)]
                + [(3.0, float(y), 0.0) for y in np.linspace(-1.0, 5.0, 11)])
    g2, p2 = build_sdf_gridmap(d2_geom, d2_poses, noise_std=0.01, seed=seed + 2, frame_rot_deg=-73.0)
    p_d2 = out / "prior_distractor_2.npz"
    _save_grid(g2, p_d2, p2)

    # 4. Distractor 3: Compact 8 m x 7 m workshop with central workbench & columns
    d3_geom = _make_synthetic_room_geom(
        [
            _box(0.0, 3.6, 8.4, 0.2), _box(0.0, -3.6, 8.4, 0.2),
            _box(4.1, 0.0, 0.2, 7.4), _box(-4.1, 0.0, 0.2, 7.4),
            _box(1.8, 1.6, 1.2, 1.2, yaw=0.2), _box(-2.0, -1.8, 1.5, 0.7),
            _box(-2.1, 1.9, 0.6, 1.4),
        ],
        [_cyl(2.1, -1.7, 0.35)],
    )
    d3_poses = [(float(x), float(y), 0.0) for x in np.linspace(-1.5, 1.5, 5) for y in np.linspace(-1.0, 1.0, 4)]
    g3, p3 = build_sdf_gridmap(d3_geom, d3_poses, noise_std=0.01, seed=seed + 3, frame_rot_deg=155.0)
    p_d3 = out / "prior_distractor_3.npz"
    _save_grid(g3, p_d3, p3)

    # 5. Distractor 4: Wide 16 m x 10 m multi-pillar depot
    d4_geom = _make_synthetic_room_geom(
        [
            _box(0.0, 5.1, 16.4, 0.2), _box(0.0, -5.1, 16.4, 0.2),
            _box(8.1, 0.0, 0.2, 10.4), _box(-8.1, 0.0, 0.2, 10.4),
            _box(-5.0, 2.5, 2.4, 0.8), _box(4.5, -2.5, 2.6, 0.8, yaw=0.15),
        ],
        [
            _cyl(-2.5, -2.2, 0.45), _cyl(2.2, 2.4, 0.45),
            _cyl(5.5, 2.2, 0.40), _cyl(-5.2, -2.4, 0.40),
        ],
    )
    d4_poses = [(float(x), float(y), 0.0) for x in np.linspace(-4.0, 4.0, 9) for y in (-1.5, 0.0, 1.5)]
    g4, p4 = build_sdf_gridmap(d4_geom, d4_poses, noise_std=0.01, seed=seed + 4, frame_rot_deg=-28.0)
    p_d4 = out / "prior_distractor_4.npz"
    _save_grid(g4, p_d4, p4)

    # Deterministic mtime ordering (newest first in discover_candidate_maps):
    # [distractor_1, distractor_2, prior_multizone_rot_clutter, distractor_3, distractor_4]
    ordered_newest_first = [p_d1, p_d2, match_path, p_d3, p_d4]
    base_ts = 1765800000.0
    for rank_i, p in enumerate(ordered_newest_first):
        ts = base_ts + (len(ordered_newest_first) - rank_i) * 60.0
        os.utime(str(p), (ts, ts))

    return {
        "dir": out,
        "match_path": match_path,
        "distractors": [p_d1, p_d2, p_d3, p_d4],
        "rot_deg": rot_deg,
        "shift_xy": shift_xy,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True, help="output directory for generated realism .npz maps")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    gc = generate_corridor_alias_map(out / "corridor_alias_map.npz", seed=args.seed)
    gw = generate_white_floor_map(out / "white_floor_map.npz", seed=args.seed + 10)
    m4 = generate_mode4b_map_set(out / "multizone_mode4b", seed=args.seed + 20)
    print("Generated realism maps in %s:" % out)
    print("  corridor_alias_map.npz: %dx%d (%d occ)" % (gc.nx, gc.ny, int(gc.occ.sum())))
    print("  white_floor_map.npz:    %dx%d (%d occ)" % (gw.nx, gw.ny, int(gw.occ.sum())))
    print("  multizone_mode4b/:      5 maps (match=%s, rot=%.1f deg)" % (m4["match_path"].name, m4["rot_deg"]))


if __name__ == "__main__":
    main()
