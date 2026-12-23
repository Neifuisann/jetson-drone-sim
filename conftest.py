"""Shared pytest guard for real/laptop/ and rl/tests/.

os._exit() inside a test ends pytest at once with that exit code. On 2026-12-22 a console test did so with code 0
after 762 of 908 tests: no summary, no failure, and the last 146 tests had silently stopped running.
Here it raises in the pytest process instead. Forked children still exit normally.
"""
import os

import pytest

_PID = os.getpid()
_REAL_EXIT = os._exit


@pytest.fixture(autouse=True)
def _no_silent_exit(monkeypatch):
    def guarded(code=0):
        if os.getpid() != _PID:
            _REAL_EXIT(code)
        raise AssertionError("os._exit(%r) called inside a test: it would end the whole pytest run" % (code,))

    monkeypatch.setattr(os, "_exit", guarded)


def pytest_collection_modifyitems(session, config, items):
    """The console opens a log folder as soon as it is built. Without this every test run left empty folders in
    data_bench/flight_sessions, next to the real flights (over 60 by 2026-12-23)."""
    import atexit
    import shutil
    import sys
    import tempfile
    pf = sys.modules.get("preflight")
    if pf is not None and getattr(pf, "SESS_DIR", "").endswith(os.path.join("data_bench", "flight_sessions")):
        pf.SESS_DIR = tempfile.mkdtemp(prefix="console_sessions_")
        atexit.register(shutil.rmtree, pf.SESS_DIR, True)
