"""belly_angle.py finds a camera that was turned on its mount, from the gyro and the logged belly velocity alone."""
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "real", "laptop", "analysis"))
import belly_angle as ba  # noqa: E402

CAL = json.load(open(os.path.join(ROOT, "real", "jetson", "belly_calib.json")))


@pytest.mark.parametrize("turn", [-9.0, 0.0, 9.0])
def test_finds_the_turn(turn):
    rng = np.random.RandomState(3)
    t = np.arange(0, 80, 1 / 15.0)
    Ag, Q, k = np.array(CAL["Ag"]), np.array(CAL["Q"]), CAL["k"]
    f = lambda a, w, p: a * np.sin(w * t + p)  # noqa: E731
    w = np.c_[f(.05, 5, 0) + f(.03, 9, 1), f(.05, 6.1, 2) + f(.03, 11, 0)]
    ve = np.c_[f(.4, .5, 0) + f(.05, 4, 1), f(.4, .7, 1) + f(.05, 3, 0)]
    h = np.full(len(t), 1.2)
    # what the turned camera sees, then what the drone logs with the unturned calibration
    R = ba.rot(turn)
    d = w.dot((R.dot(Ag)).T) + (ve / h[:, None]).dot((R.dot(Q)).T) * k
    v = (d - w.dot(Ag.T)).dot(Q) / k * h[:, None] + rng.normal(0, .02, (len(t), 2))
    ang, sec = ba.camera_angle(t, v, w, np.zeros(len(t)), h, np.full(len(t), 80), ve, Ag, Q, k)
    assert sec > 60 and abs(ang - turn) < 2.0


def test_calibration_matrices_were_turned_together():
    """Q (velocity) and Ag (gyro) describe one camera: the 2026-12-12 fit had 87.6 deg between them, turning only one breaks that."""
    ang = lambda M: math.degrees(math.atan2(M[1][0] - M[0][1], M[0][0] + M[1][1]))  # noqa: E731
    assert abs(ang(CAL["Q"]) - ang(CAL["Ag"]) - 87.6) < 1.0


@pytest.mark.parametrize("deg,level", [(0.4, "OK"), (-1.0, "OK"), (-4.9, "OK"), (6.0, "WARN"), (-9.2, "WARN"), (None, "OK")])
def test_preflight_says_when_the_camera_has_turned(deg, level):
    """The camera is on O-rings; it learned -10.0 to -11.0 deg in 5 VIO starts, 2026-12-21 to 23, and no check read that number."""
    sys.path.insert(0, os.path.join(ROOT, "real", "laptop"))
    import preflight as pf
    b = {"on": True, "why": "ok", "sent": 50, "cal_deg": deg}
    c = pf.belly_check({"belly": b}, {})
    assert c["level"] == getattr(pf, level), c
    assert ("O-ring" in c["detail"]) == (level == "WARN")
