#!/usr/bin/env python3
"""Score an ORB-SLAM3 localization-only run (test B) against a map from another recording of the route.

  python3 real/orbslam3/reloc_score.py --ref <OpenVINS est.txt of the same recording> <run dir> [...]
      [--self <run of the map's own recording against the map> --self-ref <its OpenVINS est.txt>]

Reads <run>/frames.txt (orb_run.cc: t, state, left-camera position + quaternion in the map frame).
A frame counts as localized when state is 2 (OK). Prints:
- loc %: share of frames localized, over all frames and over the moving part only (still at the start and
  end excluded: the moving part is where the drone would need fixes);
- first: seconds from the first frame to the first localized frame;
- mark: the camera position while standing on the taped mark at the start and at the end (medians of the
  localized frames in those still spans) -> |end - start| (both on the mark, so ~0 if the map is right,
  whatever the drift of the run) and, with --self, |start - map's start| (the map recording's own
  start-on-mark position as localized in the map; both recordings started on the same mark). The map
  origin is not usable for this: it is the first keyframe, and a map whose loop never closed holds the
  start area a second time, shifted by the map run's drift;
- vs OV: the OpenVINS trajectory of the same recording fitted (SE3, all localized frames) to the
  localized poses; median / 90th pct / max of the residual. OpenVINS drifts 1-3 % of the path, so this is
  agreement to within ~1-2 m, not ground truth; residuals far beyond that are wrong relocalisations
  (counted as > 3 m).
The still spans come from the OpenVINS trajectory (first / last frames within 0.10 m of its first / last
position). ORB stamps carry the export shift (+10-15 ms); that is ignored (< 1 cm at walking speed).
"""
import argparse, os
import numpy as np


def ref_pos(path):
    e = np.loadtxt(path, comments="#", usecols=range(8))
    return e[:, 0], e[:, 5:8]


def interp(t, tr, pr):
    return np.stack([np.interp(t, tr, pr[:, i]) for i in range(3)], 1)


def se3_fit(x, y):
    mx, my = x.mean(0), y.mean(0)
    U, _, Vt = np.linalg.svd((y - my).T @ (x - mx))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return R, my - R @ mx


def start_mark(run, ref):
    f = np.array([r for r in (l.split() for l in open(run + "/frames.txt")) if len(r) == 9], float)
    tr, pr = ref_pos(ref)
    q = interp(f[:, 0], tr, pr)
    i0 = np.argmax(np.linalg.norm(q - pr[0], axis=1) > 0.10)
    s = f[:i0][f[:i0, 1] == 2]
    return np.median(s[:, 2:5], 0) if len(s) >= 3 else None


def score(run, ref, mark0=None):
    f = np.array([r for r in (l.split() for l in open(run + "/frames.txt")) if len(r) == 9], float)
    t, ok, p = f[:, 0], f[:, 1] == 2, f[:, 2:5]
    tr, pr = ref_pos(ref)
    # ORB stamps = camera stamp + shift; OpenVINS stamps = camera stamp. Close enough for still spans.
    q = interp(t, tr, pr)
    moved0 = np.linalg.norm(q - pr[0], axis=1) > 0.10
    moved1 = np.linalg.norm(q - pr[-1], axis=1) > 0.10
    i0 = np.argmax(moved0)                       # first moving frame
    i1 = len(t) - np.argmax(moved1[::-1])        # one past the last moving frame
    start, end = np.zeros(len(t), bool), np.zeros(len(t), bool)
    start[:i0] = True; end[i1:] = True
    moving = ~start & ~end
    name = os.path.basename(run.rstrip("/"))
    out = "%-24s loc %3.0f %% (moving %3.0f %%)" % (name, 100 * ok.mean(), 100 * ok[moving].mean())
    out += "  first %s" % ("%.1f s" % (t[np.argmax(ok)] - t[0]) if ok.any() else "never")
    s, e = ok & start, ok & end
    if s.sum() >= 3 and e.sum() >= 3:
        ps, pe = np.median(p[s], 0), np.median(p[e], 0)
        out += "  mark |end-start| %.2f m (xy %.2f)" % (np.linalg.norm(pe - ps), np.linalg.norm((pe - ps)[:2]))
        if mark0 is not None:
            out += " |start-map start| %.2f m" % np.linalg.norm(ps - mark0)
    else:
        out += "  mark: %d / %d localized frames on the mark at start / end" % (s.sum(), e.sum())
    if ok.sum() >= 10:
        R, tt = se3_fit(q[ok], p[ok])
        r = np.linalg.norm((R @ q[ok].T).T + tt - p[ok], axis=1)
        good = r < 3                             # refit without wrong relocalisations
        if good.sum() >= 10:
            R, tt = se3_fit(q[ok][good], p[ok][good])
            r = np.linalg.norm((R @ q[ok].T).T + tt - p[ok], axis=1)
        out += "  vs OV med %.2f p90 %.2f max %.2f m, >3 m %d" % (np.median(r), np.percentile(r, 90), r.max(), (r > 3).sum())
        tok = t[ok & moving]
        if len(tok):
            g = np.diff(np.r_[t[moving][0], tok, t[moving][-1]])
            out += "  walking: %d fixes, gap med %.1f max %.1f s" % (len(tok), np.median(g), g.max())
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--ref", required=True); a.add_argument("runs", nargs="+")
    a.add_argument("--self", default=""); a.add_argument("--self-ref", default="")
    a = a.parse_args()
    m0 = start_mark(a.self, a.self_ref) if a.self else None
    for r in a.runs:
        print(score(r, a.ref, m0))
