"""Offline handoff A/B: python3 real/laptop/handoff_study.py > handoffs.csv

Only the initial residual pairs and intervals are from flights. EKF motion,
VIO, subsequent scans and dropouts are synthetic. Compare XY innovation, not
physical tracking accuracy. No ROS, PX4, scan matcher or feedback into EKF.

Step = innovation after switch minus before, north/east (m). Score 4 s at
10 Hz, left rectangles. gap_m and raw_m_s use the *uncapped* supplied lidar
reference, never the supervisor's clipped output. In gaps the synthetic
reference persists for scoring only. t_raw_s/t_cap_s require staying within
1 cm of the raw/radially lead-limited reference with lidar active through the
end; blank = not reached. opposed_s counts published innovations pointing
against the supplied reference, not proof that the latter is correct. Only
false-fix controls have a known synthetic truth (old VIO residual); oracle
columns are blank otherwise. No scalar winner or deployment recommendation.
"""
import csv
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetson"))
from pos_supervisor import PositionSupervisor


class Case(NamedTuple):
    label: str
    dt: float
    old: tuple
    target: tuple
    observed: float = 0.
    resume_tick: int = 2  # 5 Hz lidar; tick 0 is always supplied
    false_ticks: int = 0  # if nonzero, true residual is old throughout


# 2026-12-12 pos_supervisor_{113022,125944}.csv (145,146):
# VIO row t, dt to lidar, pub-EKF before, ref-EKF after, norm of measured step.
RECORDED = (
    Case("1797075176.655", .118, (-.0875, .0099), (.1338, .0066), .08691),
    Case("1797075179.780", .077, (-.0135, -.1431), (-.0017, .0462), .14250),
    Case("1797075384.153", .104, (-.0927, -.0147), (1.4006, 1.2286), .07943),
    Case("1797080523.552", .122, (-.1072, .0623), (.1116, -.0352), .12100),
    Case("1797080567.868", .100, (.1190, .0011), (-.3600, .0004), .11900),
)
CONTROLS = (
    Case("same side", .1, (.08, .05), (.16, .10)),
    Case("orthogonal", .1, (.10, 0.), (0., .12)),
)
STRESS = (
    Case("opposite", .1, (.10, 0.), (-.20, 0.)),
    Case("zero", .1, (.10, 0.), (0., 0.)),
    Case("dropout", .1, (.10, 0.), (-.20, 0.), resume_tick=26),
    Case("no return", .1, (.10, 0.), (-.20, 0.), resume_tick=42),
    Case("false pair", .1, (.10, 0.), (-.20, 0.), false_ticks=2),
    Case("false lock", .1, (.10, 0.), (-.20, 0.), false_ticks=42),
)
MODES = ("current", "carry", "bounded")


def frame(s, t, residual=(0., 0.), quality=100):
    """Feed fresh EKF and prealigned VIO, returning the EKF north coordinate."""
    x = .25 * t
    s.on_ekf_att(t, (1., 0., 0., 0.))
    s.on_ekf_lpos(t, x, 0., -1., .25, 0., 0.)
    s.on_vio_pose(t, (x + residual[0], residual[1], -1.), (0., 0., 0., 1.),
                  None, t, prealigned_ned=True, ext_quality=quality)
    return x


def innovation(out):
    return np.subtract(out["pos"][:2], out["ekf_xy"])


def shadow_handoff(s, out, previous, dt, mode):
    """Change only the XY anchor in this isolated replay, not the production code.

    Carry the prior residual unchanged, or approach the current projection by
    at most the existing maximum slew speed times dt. Both endpoints are
    inside the same lead cap. The next step() uses last_pub_xy and corr_xy.
    """
    delta = innovation(out) - previous
    scale = 0. if mode == "carry" else min(1., s.v_nudge_max * dt / max(np.linalg.norm(delta), 1e-12))
    value = previous + scale * delta
    s.last_pub_xy = np.add(out["ekf_xy"], value).tolist()
    s.corr_xy = np.subtract(out["ref_xy"], s.last_pub_xy).tolist()
    return value


def replay(case, mode):
    if mode not in MODES:
        raise ValueError(mode)
    # Match the 2026-12-12 flight 147 lidar expiry window (0.9 s, no drop grace) so the VIO ramp starts after expiry.
    s = PositionSupervisor(lidar_stale_s=0.9, lidar_drop_grace_s=0.0)
    # Anchor map, let it expire, ramp the VIO residual inside the normal slew.
    for i in range(33):
        t = i / 10.
        x = frame(s, t, np.multiply(case.old, max(0, i - 12) / 20.))
        if i in (0, 2):
            s.on_lidar_fix(t, (x, 0., 0.), 3, .9, 40)
        if i == 32:
            pose = (x + case.target[0], -case.target[1], 0.)
            if s.on_lidar_fix(t, pose, 3, .9, 40) != "relock_wait":
                raise RuntimeError("first candidate must wait for confirmation")
        before = s.step(t)
    previous = innovation(before)
    if before["source"] != "vio" or not np.allclose(previous, case.old, atol=1e-8, rtol=0.):
        raise RuntimeError("failed to reconstruct VIO innovation")

    values, targets, active = [], [], []
    start = t + case.dt
    for i in range(41):
        t = start + i / 10.
        x = frame(s, t, case.old)
        target = case.old if case.false_ticks and i >= case.false_ticks else case.target
        if i == 0 or (i >= case.resume_tick and i % 2 == 0):
            status = s.on_lidar_fix(t, (x + target[0], -target[1], 0.), 3, .9, 40)
            if status not in ("relock", "ok", "relock_wait"):
                raise RuntimeError("unexpected scan status: " + status)
        out = s.step(t)
        lidar = out["source"] == "lidar"
        if lidar and not np.allclose(np.subtract(out["ref_xy"], out["ekf_xy"]), target, atol=1e-8, rtol=0.):
            raise RuntimeError("reference differs from input target")
        if i == 0 and not lidar:
            raise RuntimeError("missing handoff")
        value = innovation(out)
        if lidar and before["source"] == "vio" and mode != "current":
            value = shadow_handoff(s, out, previous, t - before["t"], mode)
        values.append(value)
        targets.append(target)
        active.append(lidar)
        previous, before = value, out
    return score(case, mode, np.array(values), np.array(targets), np.array(active), s.max_lead)


def score(case, mode, values, targets, active, lead):
    def norm(rows):
        return np.linalg.norm(rows, axis=1)

    def settle(errors):
        missed = np.flatnonzero((errors > .01) | ~active)
        if not len(missed):
            return 0.
        return None if missed[-1] == len(errors) - 1 else (missed[-1] + 1) / 10.

    if not (np.isfinite(values).all() and np.isfinite(targets).all()) or np.any(norm(values) > lead + 1e-8):
        raise ValueError("invalid innovation or lead cap exceeded")
    raw = norm(targets - values)
    capped = targets * (lead / np.maximum(lead, norm(targets)))[:, None]
    steps = np.diff(np.vstack((case.old, values)), axis=0)
    opposed = (targets * values).sum(axis=1) < -1e-10
    truth_error = norm(values - case.old) if case.false_ticks else None
    return dict(case=case.label, mode=mode, dt_s=case.dt, gap_m=np.linalg.norm(targets[0] - case.old),
                step_n_m=steps[0, 0], step_e_m=steps[0, 1], first_m=norm(steps)[0],
                peak_m=max(norm(steps)), opposed_s=opposed[:-1].sum() / 10.,
                off_lidar_s=(~active[:-1]).sum() / 10., t_cap_s=settle(norm(capped - values)),
                t_raw_s=settle(raw), raw_m_s=raw[:-1].sum() / 10., end_raw_m=raw[-1],
                oracle_m_s=None if truth_error is None else truth_error[:-1].sum() / 10.,
                oracle_peak_m=None if truth_error is None else max(truth_error))


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    first = True
    for case in RECORDED + CONTROLS + STRESS:
        for mode in MODES:
            row = replay(case, mode)
            if first:
                writer.writerow(row.keys())
                first = False
            writer.writerow(round(v, 6) if isinstance(v, (float, np.floating)) else v for v in row.values())


if __name__ == "__main__":
    main()
