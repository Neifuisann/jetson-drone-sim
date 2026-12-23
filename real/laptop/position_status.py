"""Presentation only: interpret /flight position aiding, not vehicle control.

Run python3 -m unittest real.laptop.test_position_status. A propagated output
can have q=55 and zero publication lag without a new position measurement.
"""
import math
from collections import namedtuple


PositionStatus = namedtuple("PositionStatus", "state label detail")


def _nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def status_age(v):
    """Invalid/missing file age is stale, never zero."""
    age = v.get("age") if isinstance(v, dict) else None
    return age if _nonnegative(age) else math.inf


def waiting_on_ground(v, cam):
    """Preserve the console's still-on-ground exception, not a tracking fix."""
    if not isinstance(v, dict) or not isinstance(cam, dict):
        return False
    if v.get("source") != "none" or not cam.get("ov_alive"):
        return False
    hz = cam.get("pub_hz")
    if hz is not None and (not _nonnegative(hz) or hz < 5):
        return False
    fc = v.get("fc") if isinstance(v.get("fc"), dict) else {}
    land, ekf, rng = (fc.get(k) if isinstance(fc.get(k), dict) else {} for k in ("land", "ekf", "rng"))
    h = rng.get("dist_bottom")
    return bool((land.get("landed") and status_age(land) < 5)
                or (ekf.get("cs_vehicle_at_rest") and status_age(ekf) < 5)
                or (_nonnegative(h) and h < .35 and status_age(rng) < 5))


def position_status(v, cam=None):
    """Classify a single supervisor snapshot, without inventing a fix timestamp."""
    if not isinstance(v, dict) or status_age(v) >= 2.0:
        return PositionStatus("stale", "EV STALE", "no fresh position telemetry")
    if v.get("waiting_fc"):
        return PositionStatus("lost", "EV WAITING", "waiting for FC link")
    # Legacy vio_px4 has no source key. An explicit but unfamiliar value
    # must not silently inherit its q-only interpretation.
    src = v.get("source")
    legacy = ("source" not in v and "vio_pos" in v and "reanchors" not in v and "vio_q" not in v)
    if src == "holdover":
        return PositionStatus("holdover", "HOLDOVER", "EKF propagation only; last fix age unknown")
    if src == "land":
        return PositionStatus("land", "LAND LATCH", "latched position; last fix age unknown")
    if src == "none":
        if waiting_on_ground(v, cam) and not v.get("session") and v.get("why") == "no vio":
            return PositionStatus("standby", "EV STANDBY", "still on ground; waiting for motion")
        return PositionStatus("lost", "NO POSITION AID", "no active position source")
    if not legacy and src not in ("vio", "lidar", "lidar_r2", "lidar_odom"):
        return PositionStatus("unknown", "EV UNKNOWN", "unrecognized position source")
    if not _nonnegative(v.get("q")) or v["q"] < 50:
        return PositionStatus("lost", "NO POSITION AID", "quality low or unavailable")
    if not _nonnegative(v.get("rate_hz")) or v["rate_hz"] == 0:
        return PositionStatus("lost", "NO POSITION AID", "no reported publications")
    # vio_age_ms is the input age at the supervisor update, not now, and
    # may refer to an old output for a different source. lag_ms, ekf_age
    # and the status-file age cannot substitute for measurement age.
    age = v.get("vio_age_ms")
    detail = "fix age unknown"
    if src in ("vio", "lidar_r2") and _nonnegative(age):
        detail = "VIO input age %.0f ms at update" % age
    label = "VIO" if legacy else {"vio": "VIO", "lidar": "LIDAR", "lidar_r2": "LIDAR R2",
                                       "lidar_odom": "LIDAR ODOM"}[src]
    if src == "lidar_odom":  # a real position measured from scan to scan, but its error only grows (2026-12-23)
        detail = "scan to scan only, no VIO or map: error grows"
    return PositionStatus("tracking", label, detail)


def position_announcement(previous, current):
    """Announce changes once. A lidar recovery does not imply VIO recovered."""
    if previous is None or previous == current:
        return None
    if current == "holdover":
        return "Position holdover."
    if current == "tracking" and previous in ("holdover", "lost", "unknown"):
        return "Position aid restored."
    if current in ("lost", "unknown") and previous in ("tracking", "holdover"):
        return "Position aid lost."
    return None
