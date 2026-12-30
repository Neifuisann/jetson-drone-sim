"""ClockTrim of real/jetson/px4_imu_to_ros.cpp: PX4's slow time sync must not reach the IMU stamps VIO uses."""
import math
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = open(os.path.join(ROOT, "real", "jetson", "px4_imu_to_ros.cpp")).read()
CLS = re.search(r"^class ClockTrim \{.*?^\};", SRC, re.S | re.M).group(0)
MAIN = """
#include <cstdint>
#include <cstdio>
#include <deque>
%s
int main() { ClockTrim c; long long a, s; while (scanf("%%lld %%lld", &a, &s) == 2) printf("%%lld\\n", (long long)c.update(a, s)); }
"""
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")


@pytest.fixture(scope="module")
def trim(tmp_path_factory):
    d = tmp_path_factory.mktemp("trim")
    (d / "t.cpp").write_text(MAIN % CLS)
    subprocess.run(["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", str(d / "t.cpp"), "-o", str(d / "t")], check=True)

    def run(arrival, stamp):
        q = "\n".join("%d %d" % x for x in zip(arrival, stamp))
        return np.array(subprocess.run([str(d / "t")], input=q, capture_output=True, text=True, check=True).stdout.split(), float)
    return run


def px4_offset_error_ms(t, ppm=-60.0):
    """Timesync.cpp: 500 quick samples, then one per second; error of its offset against a crystal `ppm` off."""
    off = skew = now = 0.0
    seq, T, E = 0, [], []
    while now < t[-1] + 2:
        true = ppm * 1e-3 * now
        a = 0.003
        if seq < 500:
            p = 1 - math.exp(0.5 * (1 - 1 / (1 - seq / 500.0)))
            a = p * 0.003 + (1 - p) * 0.05
        if seq:
            prev = off
            off = a * true + (1 - a) * (off + skew)
            skew = a * (off - prev) + (1 - a) * skew
        else:
            off = true
        seq += 1
        now += 0.004 if seq < 500 else 1.0
        T.append(now)
        E.append(off - ppm * 1e-3 * now)
    return np.interp(t, T, E)


def flight(rng, minutes, load=1.0):
    t = np.arange(0.0, 60.0 * minutes, 0.01) + 1.7e9
    err = px4_offset_error_ms(t - t[0])
    lat = 3.0 + rng.gamma(2.0, 2.0 * load, len(t))          # ms: 3 ms of transport, then queues
    return t, err, (t * 1e6 + lat * 1e3).astype(np.int64), (t * 1e6 + err * 1e3).astype(np.int64)


@pytest.mark.parametrize("load,limit", [(1.0, 1.0), (4.0, 2.5)])      # median latency 6 ms and 16 ms
def test_px4_clock_error_is_taken_out(trim, load, limit):
    t, err, arr, st = flight(np.random.default_rng(1), 12, load)
    assert err.max() > 9.0                                   # what the drone flew with
    left = err + trim(arr, st) * 1e-3
    assert np.abs(left[t - t[0] > 20]).max() < limit


def test_stamps_stay_in_order_and_do_not_step(trim):
    _t, _e, arr, st = flight(np.random.default_rng(2), 8)
    out = st + trim(arr, st)
    assert (np.diff(out) > 0).all()
    assert np.abs(np.diff(trim(arr, st))).max() <= 200       # 2 ms/s at 100 Hz is 20 us; a late message may bring more


def test_started_again_in_the_air_finds_the_error(trim):
    t, err, arr, st = flight(np.random.default_rng(3), 8)
    k = t - t[0] > 300.0                                     # OpenVINS container restarted 5 min after boot
    left = err[k] + trim(arr[k], st[k]) * 1e-3
    assert np.abs(left[2000:]).max() < 1.5


def test_a_clock_that_was_set_is_not_drift(trim):
    t = np.arange(0.0, 60.0, 0.01) + 1.7e9
    arr = (t * 1e6).astype(np.int64)
    st = arr - 3000
    st[3000:] -= 400000                                      # FC clock 0.4 s off
    assert np.abs(trim(arr, st)).max() <= 100


def test_trim_is_on_on_the_drone_only():
    assert "clock_trim_(clock_trim && !offset_from_clock)" in SRC       # never against the simulator's clock
    bench = open(os.path.join(ROOT, "real", "jetson", "vio_bench.sh")).read()
    assert "--no-clock-trim" not in bench
