#!/usr/bin/env python3
"""The heading must survive a gap in the FC data (flight #16: gaps of 0.4-0.67 s, up to 18 deg of turn lost in one flight).

Run: scripts/test.sh real/laptop/test_gyro_gap.py
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jetson"))
import pos_supervisor as ps  # noqa: E402


def test_turn_in_a_gap_comes_from_the_attitude():
    # turning at 40 deg/s, stopped at the end of the gap: the mean rate says 12 deg, the attitude the true 20
    d = ps.yaw_over_gap(0.6, math.radians(170), math.radians(-170), math.radians(40), 0.0, False)
    assert math.degrees(d) == pytest.approx(20.0, abs=1e-6)


def test_heading_reset_in_a_gap_is_not_a_turn():
    d = ps.yaw_over_gap(0.6, 0.0, math.radians(95), math.radians(10), math.radians(10), True)
    assert math.degrees(d) == pytest.approx(6.0, abs=1e-6)
    # a reset that left the heading alone (all 28 in 8 flights): keep the attitude
    d = ps.yaw_over_gap(0.6, 0.0, math.radians(8), math.radians(10), math.radians(10), True)
    assert math.degrees(d) == pytest.approx(8.0, abs=1e-6)


def test_supervisor_keeps_a_long_step():
    s = ps.PositionSupervisor()
    s.on_ekf_gyro(10.0, 0.0, 0.0)
    s.on_ekf_gyro(10.7, math.radians(15), 0.0)
    assert math.degrees(s.gyro_yaw_at(10.7)) == pytest.approx(15.0, abs=0.01)


def test_reset_counter_is_read_from_the_raw_message():
    pytest.importorskip("px4_msgs")
    from px4_msgs.msg import VehicleOdometry
    from rclpy.serialization import serialize_message
    import px4_cdr
    p = px4_cdr.OdometryParser(VehicleOdometry)
    m = VehicleOdometry()
    m.q = [1.0, 0.0, 0.0, 0.0]
    m.reset_counter = 203
    raw = serialize_message(m)
    p.unpack(raw)
    assert p.reset_counter(raw) == 203
