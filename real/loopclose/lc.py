#!/usr/bin/env python3
"""Learned place recognition + relocalisation for the bench VIO (laptop side, offline test first).

The idea: the Jetson sends one IR keyframe per second over wfb-ng; the laptop finds it in a map of
earlier keyframes and sends back a pose fix (latency-tolerant, like the ArUco fixes). The ORB-SLAM3
version of this (2026-11-23, docs/journal/2026-11_jetson-bench-vio.md) failed at place recognition:
BoW found a median of 6 matches across sessions, 15 needed, so only 7-11 % of walking frames
relocalised at 1 Hz. Here: DINOv2 global descriptor -> top-k map keyframes -> SuperPoint + LightGlue
matches -> PnP RANSAC against points triangulated from the D430 IR pair.

  PY="env PYTHONPATH=$PYTHONPATH:rl/.torch:$HOME/src/lc_deps python3 -W ignore"   # torch CPU + lightglue/kornia
  $PY real/loopclose/lc.py map   <rec> <OpenVINS est.txt> <map dir> [--every 5] [--td 0.0148]
  $PY real/loopclose/lc.py query <rec> <map dir> <run dir> [--every 15 --offset 0 --jpeg 90 --exclude 0 --prior <est.txt>]
  $PY real/loopclose/lc.py close <map dir> <self-query run dir> <OpenVINS est.txt> <out dir>
  python3 real/orbslam3/reloc_score.py --ref <query rec's est.txt> <run dir>     # same score as ORB test B

map: every 5th left/right pair (3 Hz) of a recording, CLAHE (clip 10, 8x8 as OpenVINS), SuperPoint
  (1024 points) on both, LightGlue left-right, triangulated with the Kalibr stereo extrinsics (kept if
  0.2-20 m deep and < 1.5 px reprojection in both cameras). Keyframe pose = OpenVINS's IMU pose at the
  image time + td (OpenVINS stamps are in IMU time) times T_imu_cam0. Frames before OpenVINS
  initialised (bench still on the mark) take its first pose.
query: every 15th left frame (1 Hz), JPEG q90 before CLAHE (what a wfb keyframe would be). Top-k
  (5) map keyframes by DINOv2 ViT-S/14 descriptor (CLS + GeM of patch tokens), LightGlue each, PnP
  RANSAC (3 px) with all candidates' 2D-3D matches in the map frame; a fix needs >= --min-inliers (30).
  --exclude S skips map keyframes within S seconds of the query (for a session against its own map).
  Writes frames.txt (t, state 2 = fixed / 0, left camera position + quaternion xyzw in the map frame:
  the format of real/orbslam3/reloc_score.py) and matches.txt (per query: candidates, matches, inliers).
workers: map and query run --workers processes (default 3) of --threads torch threads (default 2). Measured
  2026-11-30 on the laptop (Ryzen 5 7530U, 6 cores / 12 threads, 15 GB): 1 x 6 threads 1.72 s per query,
  3 x 2 1.27 s, 6 x 1 1.23 s (same fixes). Threads past 4-6 add nothing, and each worker holds its own nets +
  the whole map (~1 GB): 12 workers ran the laptop out of memory (OOM killer). Keep workers x 1 GB well
  under free RAM.
--sp-resize (map only, saved in map.json, query follows the map): SuperPoint's input edge. LightGlue's
  default 1024 upscales the 640 x 480 IR image 2.6x; 0 = native is 2.8x faster (0.33 vs 0.91 s at 6
  threads) with ~12 % fewer keypoints. Maps before 2026-11-30 evening were built at 1024.
--prior <query recording's OpenVINS est.txt> (query): what live use has, the drone's own VIO. Fixes of the
  last 20 s give the map <- VIO yaw + translation (medians); the next keyframe's VIO pose is mapped across
  and only the --prior-k (2) best-DINOv2 map keyframes within --prior-r (1.5 m, + 0.1 m per s since the
  newest fix) facing within 60 deg are matched. Under 3 fixes or nothing near: global top-k. Causal, so
  one process, frames in order. 2026-11-30, native maps, 6 threads: 0.65 s median / 0.72 s p90 per query
  (global top 5 ~0.9-1.05 s), walking fixes 76 / 68 vs 81 / 72, fix pairs p99 0.93 / 0.69 m vs
  1.20 / 0.92 m. k 1 loses 30 % of fixes. matches.txt marks each query P (prior) or G (global).
--rank geo / --matcher nn (query, with --prior): the Jetson-sized twin (docs/reloc-twin.md). geo ranks the
  near keyframes by distance + heading (no DINOv2 while the prior holds), nn = mutual nearest neighbour of the
  SuperPoint descriptors at cosine >= --nn-cos 0.75 (no LightGlue). 2026-12-01: geo + nn, k 3: 75 / 64
  walking fixes vs 76 / 68 for the full version, fix pairs p99 0.84 / 0.67 m.
close: closes the map's own loop. Takes the fixes of a self-query run (--exclude 30), builds a 4-DoF
  pose graph over the map keyframes (x, y, z, yaw; roll/pitch from OpenVINS), odometry edges from
  OpenVINS (sigma 2 % of the step + 5 mm, yaw 0.1 deg + 1 %), and one m -> j loop edge per fix
  (j = the query's node, m = the keyframe with most PnP inliers; sigma 5 cm / 1 deg). Solved plainly, then
  loop edges with residual > --gate (5) sigma are dropped and it is solved again;
  writes <out>/est.txt (OpenVINS's est.txt columns, dense, corrected) and a closed copy of the map.
"""
import argparse, glob, json, os, sqlite3, struct, sys, time

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
KALIBR = os.path.join(HERE, "../openvins_bench/imucam_kalibr_20261120.yaml")
LEFT, RIGHT = "/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw"


# ---------------------------------------------------------------- calibration, poses, images
def kalibr(path=KALIBR):
    k = yaml.safe_load(open(path).read().replace("%YAML:1.0", ""))
    out = {}
    for i in (0, 1):
        c = k["cam%d" % i]
        fx, fy, cx, cy = c["intrinsics"]
        out["K%d" % i] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        out["D%d" % i] = np.array(c["distortion_coeffs"], float)
        out["T_c%d_i" % i] = np.array(c["T_cam_imu"], float)
    out["T_i_c0"] = np.linalg.inv(out["T_c0_i"])
    out["T_c1_c0"] = out["T_c1_i"] @ out["T_i_c0"]
    return out


def load_est(path):
    """OpenVINS est.txt -> t, Rotation R_w_i (JPL q_GtoI xyzw == Hamilton R_ItoG), p_w_i."""
    e = np.loadtxt(path, comments="#", usecols=range(8), ndmin=2)
    return e[:, 0], R.from_quat(e[:, 1:5]), e[:, 5:8]


def pose_at(est, t):
    """4x4 T_w_i at time t (clamped to the estimate's span)."""
    te, Re, pe = est
    t = np.clip(t, te[0], te[-1])
    T = np.eye(4)
    T[:3, :3] = Slerp(te, Re)([t]).as_matrix()[0]
    T[:3, 3] = [np.interp(t, te, pe[:, j]) for j in range(3)]
    return T


def iter_frames(rec, every, offset, right, tone_map=False, tm_kw=None):
    """Stream selected `offset::every` frames without buffering the whole bag in RAM.
    Returns (n_selected, generator of (ns, left, right))."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    dbs = sorted(glob.glob(os.path.join(rec, "*.db3")))
    left_idx, right_idx = {}, {}
    exp_stamps, exp_vals = [], []
    EXP_TOPIC = "/camera/infra1/exposure"
    for db_i, db in enumerate(dbs):
        con = sqlite3.connect(db)
        topics = {n: tid for tid, n in con.execute("SELECT id, name FROM topics")}
        want_tids = [topics[LEFT]] if LEFT in topics else []
        if right and RIGHT in topics:
            want_tids.append(topics[RIGHT])
        if want_tids:
            q = "SELECT id, topic_id, substr(data, 5, 8) FROM messages WHERE topic_id IN (%s) ORDER BY timestamp" % ",".join(map(str, want_tids))
            tid_l = topics.get(LEFT)
            tid_r = topics.get(RIGHT)
            for row_id, tid, hdr in con.execute(q):
                sec, nsec = struct.unpack_from("<iI", hdr, 0)
                ns = sec * 1000000000 + nsec
                if tid == tid_l:
                    left_idx[ns] = (db_i, row_id)
                elif tid == tid_r:
                    right_idx[ns] = (db_i, row_id)
        if tone_map and EXP_TOPIC in topics:
            from geometry_msgs.msg import Vector3Stamped
            for (data,) in con.execute("SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp", (topics[EXP_TOPIC],)):
                m = deserialize_message(data, Vector3Stamped)
                exp_stamps.append(m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec)
                exp_vals.append((float(m.vector.x), float(m.vector.y)))
        con.close()
    stamps = sorted(left_idx)
    if right:
        stamps = [s for s in stamps if s in right_idx]
    sel = stamps[offset::every]
    n_sel = len(sel)

    def _gen():
        cons = [sqlite3.connect(db) for db in dbs]

        def _dec(db_i, row_id):
            raw = cons[db_i].execute("SELECT data FROM messages WHERE id=?", (row_id,)).fetchone()[0]
            m = deserialize_message(raw, Image)
            return np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()

        try:
            if not tone_map:
                for s in sel:
                    L = _dec(*left_idx[s])
                    Rr = _dec(*right_idx[s]) if right else None
                    yield (s, L, Rr)
            else:
                jetson_dir = os.path.join(HERE, "../jetson")
                if jetson_dir not in sys.path:
                    sys.path.insert(0, jetson_dir)
                from rs_ir_pub import ToneMapper, parse_roi, roi_stats
                tm = ToneMapper(**(tm_kw or {}))
                roi = None
                exp_arr = np.array(exp_stamps, np.int64) if exp_stamps else None
                sel_set = set(sel)
                for s in stamps:
                    L = _dec(*left_idx[s])
                    if roi is None:
                        roi = parse_roi("0.10,0.25,0.90,0.875", L.shape[1], L.shape[0])
                    p50, _, _ = roi_stats(L, roi)
                    if exp_arr is not None and len(exp_arr):
                        idx = int(np.searchsorted(exp_arr, s))
                        if idx >= len(exp_arr):
                            idx = len(exp_arr) - 1
                        elif idx > 0 and abs(int(exp_arr[idx - 1]) - s) <= abs(int(exp_arr[idx]) - s):
                            idx -= 1
                        exp_us, gain = exp_vals[idx]
                        lut = tm.lut(p50, exp_us, gain, have_md=True)
                    else:
                        lut = tm.lut(p50, 1.0, 1.0, have_md=False)
                    if s in sel_set:
                        L_tm = tm.process(L, lut)
                        Rr_tm = tm.process(_dec(*right_idx[s]), lut) if right else None
                        yield (s, L_tm, Rr_tm)
        finally:
            for c in cons:
                c.close()

    return n_sel, _gen()


def read_frames(rec, every, offset, right, tone_map=False, tm_kw=None):
    """Every `every`-th left frame (starting at `offset`) with its right partner: [(ns, left, right)]."""
    _, gen = iter_frames(rec, every, offset, right, tone_map=tone_map, tm_kw=tm_kw)
    return list(gen)


CLAHE = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))
_UNSET = object()


def prep(img, jpeg=0, clahe=_UNSET):
    if jpeg:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_GRAYSCALE)
    c = CLAHE if clahe is _UNSET else clahe
    return c.apply(img) if c is not None else img


# ---------------------------------------------------------------- networks
class Nets:
    def __init__(self, max_kp=1024, threads=2, sp_resize=None):
        import torch
        from lightglue import LightGlue, SuperPoint
        torch.set_num_threads(threads)
        cv2.setNumThreads(threads)
        self.torch, self.sp_resize, self.max_kp, self.spnet = torch, sp_resize, max_kp, None
        self.sp = SuperPoint(max_num_keypoints=max_kp).eval()
        self.lg = LightGlue(features="superpoint").eval()
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()

    def feats(self, img):
        if getattr(self, "spnet", None) is not None:   # sp_onnx.py path (the Jetson twin's SuperPoint)
            k, sc, d = self.spnet.extract(img, self.max_kp)
            T = self.torch.from_numpy
            return {"keypoints": T(k)[None], "keypoint_scores": T(sc)[None], "descriptors": T(d)[None],
                    "image_size": self.torch.tensor([[img.shape[1], img.shape[0]]], dtype=self.torch.float32)}
        t = self.torch.from_numpy(img).float()[None, None] / 255.0
        with self.torch.inference_mode():
            f = self.sp.extract(t, resize=self.sp_resize)
        return {k: v for k, v in f.items()}   # batch dim kept (LightGlue wants it)

    def match(self, f0, f1):
        with self.torch.inference_mode():
            m = self.lg({"image0": f0, "image1": f1})
        return m["matches"][0].numpy()   # (n, 2) indices into f0, f1

    def gdesc(self, img):
        x = cv2.resize(img, (448, 336), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (np.repeat(x[None], 3, 0) - np.array([0.485, 0.456, 0.406])[:, None, None]) / np.array([0.229, 0.224, 0.225])[:, None, None]
        with self.torch.inference_mode():
            o = self.dino.forward_features(self.torch.from_numpy(x.astype(np.float32))[None])
        cls = o["x_norm_clstoken"][0].numpy()
        pt = np.clip(o["x_norm_patchtokens"][0].numpy(), 1e-6, None)
        gem = (pt ** 3).mean(0) ** (1 / 3.0)
        d = np.r_[cls / np.linalg.norm(cls), gem / np.linalg.norm(gem)]
        return d / np.linalg.norm(d)


def nn_match(d0, d1, min_cos):
    """Mutual nearest neighbours of unit SuperPoint descriptors with cosine >= min_cos: (n, 2) indices."""
    S = d0 @ d1.T
    i1 = S.argmax(1)
    i0 = S.argmax(0)
    ok = (i0[i1] == np.arange(len(d0))) & (S[np.arange(len(d0)), i1] >= min_cos)
    return np.stack([np.where(ok)[0], i1[ok]], 1)


def to_np(f):
    return {k: v[0].numpy() for k, v in f.items()}


def to_t(torch, f):
    return {k: torch.from_numpy(v)[None] for k, v in f.items()}


# ---------------------------------------------------------------- map
def triangulate(cal, k0, k1):
    n0 = cv2.undistortPoints(k0.reshape(-1, 1, 2), cal["K0"], cal["D0"]).reshape(-1, 2)
    n1 = cv2.undistortPoints(k1.reshape(-1, 1, 2), cal["K1"], cal["D1"]).reshape(-1, 2)
    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = cal["T_c1_c0"][:3]
    X = cv2.triangulatePoints(P0, P1, n0.T, n1.T)
    X = (X[:3] / X[3]).T
    X1 = (cal["T_c1_c0"][:3, :3] @ X.T).T + cal["T_c1_c0"][:3, 3]
    ok = (X[:, 2] > 0.2) & (X[:, 2] < 20) & (X1[:, 2] > 0.2)
    f = cal["K0"][0, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        e0 = np.linalg.norm(X[:, :2] / X[:, 2:] - n0, axis=1) * f
        e1 = np.linalg.norm(X1[:, :2] / X1[:, 2:] - n1, axis=1) * f
    return X, ok & (e0 < 1.5) & (e1 < 1.5)


def _pool(a, init, initargs):
    """Spawned worker pool (fork after torch init can deadlock in OpenMP); each worker loads its own nets."""
    import multiprocessing as mp
    return mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=initargs)


W = {}   # per-worker state


def _make_clahe(clip):
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8)) if clip and float(clip) > 0 else None


def _map_init(a):
    W.update(a=a, cal=kalibr(a.kalibr), est=load_est(a.est), nets=Nets(a.max_kp, a.threads, a.sp_resize),
             clahe=_make_clahe(a.clahe))


def _map_one(job):
    i, ns, L, Rr = job
    a, cal, est, nets, cl = W["a"], W["cal"], W["est"], W["nets"], W["clahe"]
    L, Rr = prep(L, clahe=cl), prep(Rr, clahe=cl)
    f0, f1 = nets.feats(L), nets.feats(Rr)
    m = nets.match(f0, f1)
    k0, k1 = f0["keypoints"][0].numpy(), f1["keypoints"][0].numpy()
    P = np.full((len(k0), 3), np.nan, np.float32)
    if len(m):
        X, ok = triangulate(cal, k0[m[:, 0]], k1[m[:, 1]])
        P[m[ok, 0]] = X[ok]
    T_w_c = pose_at(est, ns * 1e-9 + a.td) @ cal["T_i_c0"]
    np.savez(os.path.join(a.map, "kf_%05d.npz" % i), ns=ns, T_w_c=T_w_c, P=P, **to_np(f0))
    return nets.gdesc(L), (ns, int(np.isfinite(P[:, 0]).sum()), len(k0))


def cmd_map(a):
    a.kalibr = _resolve_kalibr(a.kalibr)
    os.makedirs(a.map, exist_ok=True)
    n_frames, frame_gen = iter_frames(a.rec, a.every, 0, True, tone_map=a.tone_map)
    G, meta = [], []
    t0 = time.time()
    jobs = ((i, ns, L, Rr) for i, (ns, L, Rr) in enumerate(frame_gen))
    pool = _pool(a, _map_init, (a,))
    for i, (g, mt) in enumerate(pool.imap(_map_one, jobs)):
        G.append(g); meta.append(mt)
        if i % 50 == 0:
            print("map %d/%d: %d kp, %d 3D, %.2f s/kf (wall)" % (i, n_frames, mt[2], mt[1], (time.time() - t0) / (i + 1)), flush=True)
    pool.close(); pool.join()
    np.save(os.path.join(a.map, "gdesc.npy"), np.array(G, np.float32))
    np.savetxt(os.path.join(a.map, "kfs.txt"), np.array(meta), fmt="%d", header="ns n3d nkp")
    json.dump(dict(rec=os.path.abspath(a.rec), est=os.path.abspath(a.est), every=a.every, td=a.td, max_kp=a.max_kp,
                   sp_resize=a.sp_resize, kalibr=os.path.basename(a.kalibr),
                   kalibr_path=os.path.abspath(a.kalibr), clahe=a.clahe, tone_map=a.tone_map),
              open(os.path.join(a.map, "map.json"), "w"), indent=1)
    print("map: %d keyframes, median %d 3D points, %.0f s" % (len(meta), np.median([m[1] for m in meta]), time.time() - t0))


def load_map(d):
    kfs = sorted(glob.glob(os.path.join(d, "kf_*.npz")))
    return [dict(np.load(f)) for f in kfs], np.load(os.path.join(d, "gdesc.npy"))


# ---------------------------------------------------------------- query
def _resolve_kalibr(arg_kalibr, map_dir=None):
    if arg_kalibr:
        if os.path.isfile(arg_kalibr):
            return arg_kalibr
        cand = os.path.join(HERE, "../openvins_bench", arg_kalibr)
        if os.path.isfile(cand):
            return cand
        raise FileNotFoundError(arg_kalibr)
    if map_dir:
        mj_path = os.path.join(map_dir, "map.json")
        if not os.path.isfile(mj_path):
            print("WARNING: map.json not found in %s; falling back to %s" % (map_dir, KALIBR), file=sys.stderr)
            return KALIBR
        mj = json.load(open(mj_path))
        kp = mj.get("kalibr_path")
        if kp and os.path.isfile(kp):
            return kp
        mk = mj.get("kalibr")
        if mk:
            for cand in (os.path.join(map_dir, mk), os.path.join(HERE, "../openvins_bench", os.path.basename(mk)), mk):
                if os.path.isfile(cand):
                    return cand
        if kp or mk:
            print("WARNING: kalibr yaml %r from map.json not found; falling back to %s" % (mk or kp, KALIBR), file=sys.stderr)
    return KALIBR


def _query_init(a):
    kfs, G = load_map(a.map)
    nets = Nets(a.max_kp, a.threads, a.sp_resize)
    if a.sp_backend != "lg":
        if a.sp_resize:
            raise SystemExit("--sp-backend needs a native-size map (lc.py map --sp-resize 0)")
        from sp_onnx import SPNet
        be, _, onnx = a.sp_backend.partition(":")
        if be == "cv2" and not onnx:
            cand = os.path.join(HERE, "../../data_bench/opt_lc/superpoint_480x640.onnx")
            if not os.path.exists(cand):
                raise SystemExit("--sp-backend cv2 requires :<onnx_path> (default %s not found)" % cand)
            onnx = cand
        nets.spnet = SPNet(be, onnx or None, a.threads)
    W.update(nets=nets, clahe=_make_clahe(a.clahe))
    W.update(a=a, cal=kalibr(a.kalibr), kfs=kfs, G=G, kf_t=np.array([k["ns"] for k in kfs]) * 1e-9,
             kf_p=np.array([k["T_w_c"][:3, 3] for k in kfs]), kf_fwd=np.array([fwd_xy(k["T_w_c"][:3, :3]) for k in kfs]))


def fwd_xy(Rwc):
    """Unit horizontal viewing direction of a camera (its z axis projected on x-y)."""
    v = Rwc[:2, 2]
    return np.r_[v / max(np.linalg.norm(v), 1e-9), 0.0]


class VioPrior:
    """Map <- VIO transform from recent fixes, to predict where the next keyframe is in the map.

    Both frames are gravity-aligned, so the transform is 4-DoF: yaw + translation. Each fix gives one
    (fix camera pose in the map, VIO camera pose at the same time); yaw = circular median of the per-fix yaw
    offsets, translation = per-axis median, over fixes of the last `win` s (VIO drifts a few cm in 20 s;
    the median throws out the wrong fixes, 6-11 % of pairs > 0.5 m). Needs `nmin` fixes, else None (the
    query then uses the global top-k). The search radius grows with the age of the newest fix (VIO drift
    + walking off), and is the floor `r` plus `grow` m/s.
    """
    def __init__(self, est, cal, td, win, nmin, r, grow, k):
        self.est, self.cal, self.td, self.win, self.nmin, self.r, self.grow, self.k = est, cal, td, win, nmin, r, grow, k
        self.fixes = []   # (t, yaw offset, p_map, p_vio)

    def vio_cam(self, t):
        T = pose_at(self.est, t + self.td) @ self.cal["T_i_c0"]
        return T[:3, :3], T[:3, 3]

    def add(self, t, p_m, R_m):
        Rv, pv = self.vio_cam(t)
        dy = yaw_of(R_m) - yaw_of(Rv)   # camera x axis is ~horizontal, so this is the frame yaw offset
        self.fixes.append((t, np.arctan2(np.sin(dy), np.cos(dy)), np.asarray(p_m), pv))

    def predict(self, t):
        f = [x for x in self.fixes if t - self.win <= x[0] < t]
        if len(f) < self.nmin:
            return None
        dys = np.array([x[1] for x in f])
        ref = dys[0]
        dy = ref + np.median(np.arctan2(np.sin(dys - ref), np.cos(dys - ref)))
        Rz = rz(dy)
        tr = np.median([x[2] - Rz @ x[3] for x in f], axis=0)
        Rv, pv = self.vio_cam(t)
        return dict(p=Rz @ pv + tr, fwd=fwd_xy(Rz @ Rv), r=self.r + self.grow * (t - f[-1][0]), k=self.k)


def _query_one(job):
    ns, L = job[:2]
    sel = job[2] if len(job) > 2 else None   # VIO prior: dict(p, fwd, r, k) in the map frame, or None
    a, cal, kfs, G, kf_t, nets = W["a"], W["cal"], W["kfs"], W["G"], W["kf_t"], W["nets"]
    t1 = time.time()
    img = prep(L, a.jpeg, clahe=W["clahe"])
    f = nets.feats(img)
    T = {"sp": time.time() - t1}
    t2 = time.time()
    if sel is not None and a.rank == "geo":
        # Jetson-sized: no global descriptor while the prior holds; rank near keyframes by distance + heading
        sims = -np.linalg.norm(W["kf_p"] - sel["p"], axis=1) / max(sel["r"], 1e-3) + (W["kf_fwd"] @ sel["fwd"]) * 0.5
        sims = sims - sims.min()   # >= 0, so the "not excluded" tests below hold
    else:
        sims = G @ nets.gdesc(img)
    if a.exclude > 0:
        sims[np.abs(kf_t - ns * 1e-9) < a.exclude] = -1
    T["gd"] = time.time() - t2
    mode = "G"
    if sel is not None:
        near = (np.linalg.norm(W["kf_p"] - sel["p"], axis=1) < sel["r"]) & (W["kf_fwd"] @ sel["fwd"] > np.cos(np.radians(60)))
        near &= sims > -1
        if near.any():
            s2 = np.where(near, sims, -1e9)
            cand = np.argsort(-s2)[:min(sel["k"], int(near.sum()))]
            mode = "P"
    if mode == "G":
        cand = np.argsort(-sims)[:a.topk]
    kq = f["keypoints"][0].numpy()
    X, x, src, info = [], [], [], []
    for c in cand:
        if sims[c] < 0:
            continue
        k = kfs[c]
        t3 = time.time()
        if a.matcher == "nn":
            m = nn_match(f["descriptors"][0].numpy(), k["descriptors"], a.nn_cos)
        else:
            m = nets.match(f, to_t(nets.torch, {kk: k[kk] for kk in ("keypoints", "keypoint_scores", "descriptors", "image_size")}))
        T["m"] = T.get("m", 0) + time.time() - t3
        P = k["P"][m[:, 1]] if len(m) else np.zeros((0, 3))
        ok = np.isfinite(P[:, 0])
        Pw = (k["T_w_c"][:3, :3] @ P[ok].T).T + k["T_w_c"][:3, 3]
        X.append(Pw); x.append(kq[m[ok, 0]]); src += [c] * int(ok.sum())
        info.append("%d:%d/%d" % (c, len(m), ok.sum()))
    t4 = time.time()
    state, row, ninl, best, Rwc = 0, None, 0, -1, None
    if X and sum(len(v) for v in X) >= 6:
        X, x, src = np.vstack(X), np.vstack(x), np.array(src)
        okp, rvec, tvec, inl = cv2.solvePnPRansac(X.astype(np.float64), x.astype(np.float64), cal["K0"], cal["D0"],
                                                  iterationsCount=500, reprojectionError=3.0, confidence=0.999,
                                                  flags=cv2.SOLVEPNP_EPNP)
        if okp and inl is not None and len(inl) >= 6:
            inl = inl[:, 0]
            rvec, tvec = cv2.solvePnPRefineLM(X[inl], x[inl].astype(np.float64), cal["K0"], cal["D0"], rvec, tvec)
            ninl = len(inl)
            if ninl >= a.min_inliers:
                Rcw = cv2.Rodrigues(rvec)[0]
                pw = -Rcw.T @ tvec[:, 0]
                q = R.from_matrix(Rcw.T).as_quat()
                state, row, Rwc = 2, (pw, q), Rcw.T
                best = int(np.bincount(src[inl]).argmax())
    T["pnp"] = time.time() - t4
    W.setdefault("times", []).append((mode, T["sp"], T["gd"], T.get("m", 0), T["pnp"]))
    if row is None:
        row = (np.zeros(3), np.array([0, 0, 0, 1.0]))
    return (state, "%.6f %d %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n" % ((ns * 1e-9, state) + tuple(row[0]) + tuple(row[1])),
            "%.6f %s:%s %d %d %d %.2f\n" % (ns * 1e-9, mode, " ".join(info) or "-", best, ninl, state, time.time() - t1),
            (row[0], Rwc, ninl) if state == 2 else None)


def cmd_query(a):
    mj = json.load(open(os.path.join(a.map, "map.json")))
    a.sp_resize = mj.get("sp_resize", 1024)   # must match the map
    if a.clahe is None:
        a.clahe = mj.get("clahe", 10.0)
    if a.td is None:
        a.td = mj.get("td", 0.0148)
    mj_tm = bool(mj.get("tone_map", False))
    if a.tone_map is None:
        a.tone_map = mj_tm
    elif a.tone_map != mj_tm:
        print("WARNING: query tone_map=%s differs from map.json tone_map=%s" % (a.tone_map, mj_tm), file=sys.stderr)
    a.kalibr = _resolve_kalibr(a.kalibr, a.map)
    os.makedirs(a.out, exist_ok=True)
    n_frames, frame_gen = iter_frames(a.rec, a.every, a.offset, False, tone_map=a.tone_map)
    fo, mo = open(os.path.join(a.out, "frames.txt"), "w"), open(os.path.join(a.out, "matches.txt"), "w")
    mo.write("# t  candidates(kf:matches/with3D)  best_kf  inliers  state  seconds\n")
    n_ok, t0 = 0, time.time()
    if a.prior:
        # causal: each prediction uses the fixes before it, so one process, frames in order (as live)
        _query_init(a)
        pr = VioPrior(load_est(a.prior), W["cal"], a.td, a.prior_win, a.prior_nmin, a.prior_r, a.prior_grow, a.prior_k)
        for ns, L, _ in frame_gen:
            t = ns * 1e-9
            state, fl, ml, fix = _query_one((ns, L, pr.predict(t)))
            if fix is not None:
                pr.add(t, fix[0], fix[1])
            n_ok += state == 2
            fo.write(fl); mo.write(ml)
            fo.flush(); mo.flush()
        tm = np.array([r[1:] for r in W["times"] if r[0] == "P"])
        if len(tm):
            print("prior queries %d: SuperPoint %.3f, global desc %.3f, matching %.3f, PnP %.3f s (median)" % ((len(tm),) + tuple(np.median(tm, 0))))
    else:
        pool = _pool(a, _query_init, (a,))
        for state, fl, ml, _ in pool.imap(_query_one, ((ns, L) for ns, L, _ in frame_gen)):
            n_ok += state == 2
            fo.write(fl); mo.write(ml)
            fo.flush(); mo.flush()
        pool.close(); pool.join()
    print("query %s: %d/%d fixed, %.2f s per frame per worker, %.2f s per frame wall" % (a.out, n_ok, n_frames, np.mean([float(l.split()[-1]) for l in open(os.path.join(a.out, "matches.txt")) if l.strip() and not l.lstrip().startswith("#")]), (time.time() - t0) / max(n_frames, 1)))


# ---------------------------------------------------------------- close the map's own loop (4-DoF pose graph)
def yaw_of(Rm):
    return np.arctan2(Rm[1, 0], Rm[0, 0])


def rz(y):
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def cmd_close(a):
    mj = json.load(open(os.path.join(a.map, "map.json")))
    if a.td is None:
        a.td = mj.get("td", 0.0148)
    cal = kalibr(_resolve_kalibr(a.kalibr, a.map))
    kfs, _ = load_map(a.map)
    if not kfs:
        raise ValueError("close: empty map (0 keyframes): %s" % a.map)
    est = load_est(a.est)
    Tc = np.array([k["T_w_c"] for k in kfs])
    Ti = Tc @ np.linalg.inv(cal["T_i_c0"])          # IMU poses (gravity-aligned frame)
    kt = np.array([k["ns"] for k in kfs]) * 1e-9
    n = len(kfs)
    yaw0 = np.array([yaw_of(T[:3, :3]) for T in Ti])
    Rrp = [rz(-yaw0[i]) @ Ti[i][:3, :3] for i in range(n)]   # roll/pitch part, kept fixed
    # loop edges from the self-query fixes: node j's IMU pose as PnP put it against the 3D points of
    # (mostly) keyframe m, i.e. a measurement of j relative to m: rel(T_m, T_fix)
    fr = [l.split() for l in open(os.path.join(a.run, "frames.txt")) if l.strip() and not l.lstrip().startswith("#")]
    mt = [l.split() for l in open(os.path.join(a.run, "matches.txt")) if l.strip() and not l.lstrip().startswith("#")]
    dt_kf = float(np.median(np.diff(kt))) if n > 1 else 0.4
    max_dt = max(0.2, 0.55 * dt_kf)
    loops = []
    for r, mrow in zip(fr, mt):
        t, st = float(r[0]), int(r[1])
        if st != 2:
            continue
        j, m = int(np.argmin(np.abs(kt - t))), int(mrow[-4])
        if abs(kt[j] - t) > max_dt or m < 0:
            continue
        T = np.eye(4); T[:3, :3] = R.from_quat([float(v) for v in r[5:9]]).as_matrix(); T[:3, 3] = [float(v) for v in r[2:5]]
        # the query frame is not a map frame (self runs are offset): carry the fix to node j with
        # OpenVINS's own motion between the two image times
        Tq = pose_at(est, t + a.td)
        carry_dist = float(np.linalg.norm(Ti[j, :3, 3] - Tq[:3, 3]))
        loops.append((m, j, T @ np.linalg.inv(cal["T_i_c0"]) @ np.linalg.inv(Tq) @ Ti[j], carry_dist))
    print("close: %d nodes, %d loop fixes (max_dt=%.2fs)" % (n, len(loops), max_dt))

    def rel(Ta, Tb):   # 4-DoF relative of b in a's yaw frame: dp (3), dyaw
        dp = rz(-yaw_of(Ta[:3, :3])) @ (Tb[:3, 3] - Ta[:3, 3])
        return dp, np.arctan2(np.sin(yaw_of(Tb[:3, :3]) - yaw_of(Ta[:3, :3])), np.cos(yaw_of(Tb[:3, :3]) - yaw_of(Ta[:3, :3])))

    odo = [rel(Ti[i], Ti[i + 1]) for i in range(n - 1)]
    lrel = [(m, j) + rel(Ti[m], T) for m, j, T, _ in loops]
    x0 = np.c_[Ti[:, :3, 3], yaw0].ravel()

    # edges as arrays (a -> b, measured dp, dyaw, sigma_t, sigma_yaw), vectorised residual, sparse Jacobian
    ea = np.r_[np.arange(n - 1), [l[0] for l in lrel]].astype(int)
    eb = np.r_[np.arange(1, n), [l[1] for l in lrel]].astype(int)
    edp = np.array([o[0] for o in odo] + [l[2] for l in lrel]).reshape(-1, 3)
    edy = np.array([o[1] for o in odo] + [l[3] for l in lrel])
    loop_sig = np.array([0.05 + 0.02 * l[3] for l in loops]) if loops else np.zeros(0)
    est_ = np.r_[0.02 * np.linalg.norm(edp[:n - 1], axis=1) + 0.005, loop_sig]
    esy = np.r_[np.radians(0.1) + 0.01 * np.abs(edy[:n - 1]), np.full(len(lrel), np.radians(1.0))]

    def resid(x):
        X = x.reshape(n, 4)
        d = X[eb, :3] - X[ea, :3]
        c, s_ = np.cos(X[ea, 3]), np.sin(X[ea, 3])
        pr = np.c_[c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], d[:, 2]]
        dy = X[eb, 3] - X[ea, 3] - edy
        ey = np.arctan2(np.sin(dy), np.cos(dy))
        r = np.c_[(pr - edp) / est_[:, None], ey / esy]
        return np.r_[(X[0] - x0[:4]) * 1e3, r.ravel()]

    from scipy.sparse import lil_matrix

    def sparsity():
        S = lil_matrix((4 + 4 * len(ea), 4 * n), dtype=int)
        S[0:4, 0:4] = 1
        for k, (ia, ib) in enumerate(zip(ea, eb)):
            S[4 + 4 * k:8 + 4 * k, 4 * ia:4 * ia + 4] = 1
            S[4 + 4 * k:8 + 4 * k, 4 * ib:4 * ib + 4] = 1
        return S
    S = sparsity()
    # two passes: plain least squares (a robust kernel at a few sigma would throw away the true closure
    # when the drift is metres), then drop loop edges whose residual is > a.gate sigma and solve again
    sol = least_squares(resid, x0, jac_sparsity=S, max_nfev=100, x_scale="jac")
    rl = np.linalg.norm(resid(sol.x)[4 + 4 * (n - 1):].reshape(-1, 4), axis=1)
    keep = rl < a.gate
    print("close: pass 1 loop residual median %.1f p90 %.1f max %.1f sigma; %d of %d loops kept (< %.0f sigma)"
          % (np.median(rl), np.percentile(rl, 90), rl.max(), keep.sum(), len(rl), a.gate) if len(rl) else "close: no loops")
    if len(rl) and not keep.all():
        ea, eb = np.r_[ea[:n - 1], ea[n - 1:][keep]], np.r_[eb[:n - 1], eb[n - 1:][keep]]
        edp, edy = np.r_[edp[:n - 1], edp[n - 1:][keep]], np.r_[edy[:n - 1], edy[n - 1:][keep]]
        est_, esy = np.r_[est_[:n - 1], est_[n - 1:][keep]], np.r_[esy[:n - 1], esy[n - 1:][keep]]
        S = sparsity()
        sol = least_squares(resid, sol.x, jac_sparsity=S, max_nfev=100, x_scale="jac")
    X = sol.x.reshape(n, 4)
    Tn = np.array([np.r_[np.c_[rz(X[i, 3]) @ Rrp[i], X[i, :3]], [[0, 0, 0, 1]]] for i in range(n)])
    # correction per node, smoothly interpolated across [ct[j], ct[j+1]] (exact at keyframes)
    C = np.array([Tn[i] @ np.linalg.inv(Ti[i]) for i in range(n)])
    os.makedirs(a.out, exist_ok=True)
    e = np.loadtxt(a.est, comments="#", ndmin=2)
    ct = kt + a.td
    if n >= 2:
        t_cl = np.clip(e[:, 0], ct[0], ct[-1])
        j = np.clip(np.searchsorted(ct, t_cl, side="right") - 1, 0, n - 2)
        alpha = (t_cl - ct[j]) / np.maximum(ct[j + 1] - ct[j], 1e-9)
        yaw_c = np.array([yaw_of(C[i, :3, :3]) for i in range(n)])
        dy = np.arctan2(np.sin(yaw_c[j + 1] - yaw_c[j]), np.cos(yaw_c[j + 1] - yaw_c[j]))
        R_int = R.from_euler("z", yaw_c[j] + alpha * dy)
        t_int = (1.0 - alpha)[:, None] * C[j, :3, 3] + alpha[:, None] * C[j + 1, :3, 3]
    else:
        R_int = R.from_matrix(np.repeat(C[0:1, :3, :3], len(e), axis=0))
        t_int = np.repeat(C[0:1, :3, 3], len(e), axis=0)
    e[:, 1:5] = (R_int * R.from_quat(e[:, 1:5])).as_quat()
    e[:, 5:8] = R_int.apply(e[:, 5:8]) + t_int
    np.savetxt(os.path.join(a.out, "est.txt"), e[:, :8], fmt="%.9f", header="loop-closed OpenVINS (real/loopclose/lc.py close)")
    md = os.path.join(a.out, "map")
    os.makedirs(md, exist_ok=True)
    for i, k in enumerate(kfs):
        k = dict(k); k["T_w_c"] = Tn[i] @ cal["T_i_c0"]
        np.savez(os.path.join(md, "kf_%05d.npz" % i), **k)
    for f in ("gdesc.npy", "kfs.txt", "map.json"):
        os.system("cp %s %s/" % (os.path.join(a.map, f), md))
    shift = np.linalg.norm(Tn[:, :3, 3] - Ti[:, :3, 3], axis=1)
    print("close: cost %.1f -> %.1f, node shift max %.2f m, last node %.2f m; map -> %s"
          % (np.sum(resid(x0) ** 2), np.sum(resid(sol.x) ** 2), shift.max(), shift[-1], md))


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    m = s.add_parser("map"); m.add_argument("rec"); m.add_argument("est"); m.add_argument("map")
    m.add_argument("--every", type=int, default=5); m.add_argument("--td", type=float, default=0.0148)
    m.add_argument("--kalibr", default=KALIBR, help="Kalibr imucam yaml (use imucam_kalibr_drone_20261202.yaml on Kakute drone)")
    m.add_argument("--clahe", type=float, default=10.0, help="CLAHE clip limit (0 = off)")
    m.add_argument("--tone-map", action="store_true", help="apply rs_ir_pub.ToneMapper v2 using /camera/infra1/exposure")
    m.add_argument("--max-kp", type=int, default=1024)
    m.add_argument("--sp-resize", type=int, default=0, help="SuperPoint input edge (0 = native 640 px)")
    q = s.add_parser("query"); q.add_argument("rec"); q.add_argument("map"); q.add_argument("out")
    q.add_argument("--every", type=int, default=15); q.add_argument("--offset", type=int, default=0)
    q.add_argument("--jpeg", type=int, default=90); q.add_argument("--exclude", type=float, default=0)
    q.add_argument("--topk", type=int, default=5); q.add_argument("--min-inliers", type=int, default=30)
    q.add_argument("--max-kp", type=int, default=1024)
    q.add_argument("--prior", help="query recording's OpenVINS est.txt: pick candidates near the VIO-predicted position")
    q.add_argument("--prior-k", type=int, default=2); q.add_argument("--prior-r", type=float, default=1.5)
    q.add_argument("--prior-grow", type=float, default=0.1); q.add_argument("--prior-win", type=float, default=20.0)
    q.add_argument("--prior-nmin", type=int, default=3); q.add_argument("--td", type=float, default=None)
    q.add_argument("--kalibr", default=None, help="override map.json Kalibr yaml")
    q.add_argument("--clahe", type=float, default=None, help="override map.json CLAHE clip limit")
    q.add_argument("--tone-map", dest="tone_map", action="store_true", default=None,
                   help="apply rs_ir_pub.ToneMapper v2 using /camera/infra1/exposure (default: inherit map.json)")
    q.add_argument("--no-tone-map", dest="tone_map", action="store_false",
                   help="disable ToneMapper v2 even if map.json has tone_map=true")
    q.add_argument("--rank", choices=("dino", "geo"), default="dino", help="with --prior: geo skips DINOv2 while the prior holds")
    q.add_argument("--matcher", choices=("lg", "nn"), default="lg", help="nn = mutual nearest neighbour, no LightGlue")
    q.add_argument("--nn-cos", type=float, default=0.75)
    q.add_argument("--sp-backend", default="lg", help="lg | torch | torch16 (fp16 emulated) | cv2:<onnx>: query SuperPoint via sp_onnx.py")
    c = s.add_parser("close"); c.add_argument("map"); c.add_argument("run"); c.add_argument("est"); c.add_argument("out")
    c.add_argument("--td", type=float, default=None); c.add_argument("--gate", type=float, default=5.0)
    c.add_argument("--kalibr", default=None, help="override map.json Kalibr yaml")
    for sp in (m, q):
        sp.add_argument("--workers", type=int, default=3); sp.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.cmd == "map":
        a.sp_resize = a.sp_resize or None
    {"map": cmd_map, "query": cmd_query, "close": cmd_close}[a.cmd](a)


if __name__ == "__main__":
    main()
