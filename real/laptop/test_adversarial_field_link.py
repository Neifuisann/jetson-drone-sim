#!/usr/bin/env python3
"""Adversarial test suite for field link, deploy sync, and shell safety.

Covers:
  - real/jetson/sync.sh (completeness matrix, Py3.6 + bash + JSON pre-sync validation, atomic --delay-updates)
  - real/jetson/wfb_drone.sh (wait -n under set -e, decimal validation, root check, quoting)
  - real/jetson/wifi_watchdog.sh (wfb mode race before driver reload, fallback roam cadence, SIGTERM handling)
  - real/jetson/harden_boot.sh (atomic /etc/fstab apply & undo, CLI validation, root check)
  - real/laptop/wfb_gs.sh (decimal validation, CH/MCS collision, stop/status under set -e, quoting)
  - real/laptop/field_start.sh (SSH clock/service rc validation, stale vio_px4 armed bypass, failed vio_stop)
  - real/laptop/jetson_link.py (ResourceWarning leaks, IP validation, atomic cache, failover, monotonic TTL)

Run with:
  python3 -W error::ResourceWarning -m unittest -v real/laptop/test_adversarial_field_link.py
"""
import ast
import gc
import http.server
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LAPTOP_DIR = os.path.join(REPO, "real", "laptop")
JETSON_DIR = os.path.join(REPO, "real", "jetson")
if LAPTOP_DIR not in sys.path:
    sys.path.insert(0, LAPTOP_DIR)

import jetson_link as jl  # noqa: E402
import preflight as pf  # noqa: E402

TARGET_SHELL_SCRIPTS = [
    os.path.join(JETSON_DIR, "sync.sh"),
    os.path.join(JETSON_DIR, "wfb_drone.sh"),
    os.path.join(JETSON_DIR, "wifi_watchdog.sh"),
    os.path.join(JETSON_DIR, "harden_boot.sh"),
    os.path.join(LAPTOP_DIR, "field_start.sh"),
    os.path.join(LAPTOP_DIR, "wfb_gs.sh"),
    os.path.join(LAPTOP_DIR, "wifi_ap.sh"),
]


_SAFE_TOOLS = (
    "awk", "basename", "bash", "cat", "chmod", "cp", "cut", "date", "dirname",
    "env", "getent", "grep", "head", "id", "mkdir", "mv", "pgrep", "ps", "python3",
    "readlink", "rm", "sed", "seq", "sh", "sleep", "stat", "stty", "tail",
    "tr", "wc", "xargs",
)


def _make_safe_bin_dir(parent):
    """Create a sandboxed PATH directory containing only benign utilities (NEVER ssh/rsync/sudo/nmcli/iw/ip/systemctl)."""
    bdir = os.path.join(parent, "safe_bin")
    os.makedirs(bdir, exist_ok=True)
    for tool in _SAFE_TOOLS:
        src = shutil.which(tool)
        if src:
            dst = os.path.join(bdir, tool)
            if not os.path.exists(dst):
                os.symlink(src, dst)
    return bdir


def _run_shell_sandboxed(args, extra_env=None, timeout=5):
    """Run a shell script with a stripped PATH so unpatched scripts can never call ssh/sudo/nmcli/iw/ip."""
    with tempfile.TemporaryDirectory() as tmp:
        safe_bin = _make_safe_bin_dir(tmp)
        env = {
            "PATH": safe_bin,
            "HOME": tmp,
            "USER": os.environ.get("USER", "testuser"),
            "LANG": "C.UTF-8",
        }
        if extra_env:
            env.update(extra_env)
        try:
            return subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(
                args=args,
                returncode=124,
                stdout=(exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                stderr="TIMEOUT after %ss" % timeout,
            )


def _read_text(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _non_comment_lines(path):
    out = []
    for lineno, line in enumerate(_read_text(path).splitlines(), 1):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        out.append((lineno, line))
    return out


class TestShellSyntaxAndStaticLints(unittest.TestCase):
    def test_bash_n_all_target_scripts(self):
        for script in TARGET_SHELL_SCRIPTS:
            p = subprocess.run(["bash", "-n", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(p.returncode, 0, "bash -n failed on %s: %s" % (script, p.stderr))

    def test_shellcheck_no_warnings_or_errors(self):
        if shutil.which("shellcheck") is None:
            self.skipTest("shellcheck not installed")
        for script in TARGET_SHELL_SCRIPTS:
            p = subprocess.run(
                ["shellcheck", "-S", "info", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertEqual(p.returncode, 0, "shellcheck diagnostic in %s:\n%s" % (script, p.stdout + p.stderr))

    def test_all_target_shell_scripts_executable(self):
        for script in TARGET_SHELL_SCRIPTS:
            self.assertTrue(os.access(script, os.X_OK), "%s lost executable permission (+x)" % script)

    def test_no_self_kill_pkill_or_unbracketed_pgrep_f(self):
        """docs/gotchas.md: never use bare pkill -f or unbracketed/unanchored pgrep -f."""
        for script in TARGET_SHELL_SCRIPTS:
            for lineno, line in _non_comment_lines(script):
                self.assertNotRegex(
                    line,
                    r"\bpkill\b[^\n]*-f\b",
                    "%s:%d uses pkill -f (self-kill hazard)" % (os.path.basename(script), lineno),
                )
                if re.search(r"\bpgrep\b[^\n]*-f\b", line):
                    # Must use bracket trick [x] or anchor ^
                    self.assertTrue(
                        ("[" in line and "]" in line) or ("^" in line),
                        "%s:%d uses unbracketed/unanchored pgrep -f: %s" % (os.path.basename(script), lineno, line),
                    )

    def test_wfb_scripts_decimal_ports_and_symmetric_config(self):
        """docs/gotchas.md: wfb-ng parses -p/-i with atoi -> hex literals silently become 0."""
        drone_txt = _read_text(os.path.join(JETSON_DIR, "wfb_drone.sh"))
        gs_txt = _read_text(os.path.join(LAPTOP_DIR, "wfb_gs.sh"))
        for name, path in (("wfb_drone.sh", os.path.join(JETSON_DIR, "wfb_drone.sh")),
                           ("wfb_gs.sh", os.path.join(LAPTOP_DIR, "wfb_gs.sh"))):
            for lineno, line in _non_comment_lines(path):
                if "wfb_tx" in line or "wfb_rx" in line:
                    self.assertNotRegex(
                        line,
                        r"(?:^|\s)-[pi]\s+0[xX][0-9a-fA-F]+",
                        "%s:%d passes hex to wfb -p/-i (atoi trap): %s" % (name, lineno, line),
                    )
        # Verify ports and tunnel subnets match across drone and ground ends
        for port in ("-p 0 ", "-p 32 ", "-p 160 "):
            self.assertIn(port, drone_txt)
            self.assertIn(port, gs_txt)
        self.assertIn("10.5.0.2/24", drone_txt)
        self.assertIn("10.5.0.1/24", gs_txt)
        self.assertIn("7669", drone_txt)
        self.assertIn("7669", gs_txt)


class TestSyncCompletenessAndSafety(unittest.TestCase):
    def test_sync_covers_all_preflight_synced_entries(self):
        sync_txt = _read_text(os.path.join(JETSON_DIR, "sync.sh"))
        missing = []
        for loc, _rem in pf.SYNCED:
            if loc.startswith("real/openvins_bench/"):
                ok = "real/openvins_bench" in sync_txt
            else:
                ok = loc in sync_txt
            if not ok:
                missing.append(loc)
        self.assertEqual(missing, [], "sync.sh misses preflight.SYNCED entries: %s" % missing)

    def test_sync_covers_all_jetson_python_and_runtime_files(self):
        """Every Jetson-side Python script (incl. landing_vision.py, pad_check.py, realsense_ir_check.py)
        and runtime dependency referenced by vio_bench.sh/bench_ctl.py/belly_cam.sh/harden_boot.sh
        must be synced by real/jetson/sync.sh."""
        sync_txt = _read_text(os.path.join(JETSON_DIR, "sync.sh"))
        required = set()
        for fn in os.listdir(JETSON_DIR):
            if fn.endswith(".py"):
                required.add("real/jetson/" + fn)
        required.update({
            "real/jetson/belly_calib.json",
            "real/jetson/belly_cam.sh",
            "real/jetson/harden_boot.sh",
            "real/jetson/install_wfb.sh",
            "real/jetson/replay_jetson.sh",
            "real/jetson/run.sh",
            "real/jetson/setup_lidar_pins.sh",
            "real/jetson/vio-autostart.service",
            "real/jetson/vio_bench.sh",
            "real/jetson/wfb_drone.sh",
            "real/jetson/wifi_cap.sh",
            "real/jetson/wifi_mode.sh",
            "real/jetson/wifi_watchdog.sh",
            "real/loopclose/scan_loc.py",
            "scripts/px4_imu_to_ros.py",
        })
        # Also scrape every /scripts/<file> referenced in vio_bench.sh
        vio_txt = _read_text(os.path.join(JETSON_DIR, "vio_bench.sh"))
        for m in re.finditer(r"/scripts/([A-Za-z0-9_.-]+\.(?:py|sh|json))", vio_txt):
            fn = m.group(1)
            if fn == "px4_imu_to_ros.py":
                required.add("scripts/" + fn)
            elif fn == "scan_loc.py":
                required.add("real/loopclose/" + fn)
            else:
                required.add("real/jetson/" + fn)

        missing = sorted(f for f in required if f not in sync_txt)
        self.assertEqual(missing, [], "sync.sh misses Jetson runtime files: %s" % missing)

    def test_sync_uses_delay_updates_safe_ssh_opts_and_guards_serial(self):
        sync_txt = _read_text(os.path.join(JETSON_DIR, "sync.sh"))
        self.assertIn("--delay-updates", sync_txt, "sync.sh must use rsync --delay-updates for atomic script updates")
        # Must not use unquoted `ssh $SO`
        for lineno, line in _non_comment_lines(os.path.join(JETSON_DIR, "sync.sh")):
            self.assertNotRegex(
                line,
                r"\bssh\s+\$SO\b",
                "sync.sh:%d uses unquoted ssh $SO: %s" % (lineno, line),
            )
        # /usr/lib/python3/dist-packages/serial must be guarded by [ -d ... ]
        self.assertRegex(
            sync_txt,
            r"if\s+\[\s+-d\s+/usr/lib/python3/dist-packages/serial\s+\]",
            "sync.sh must guard optional /usr/lib/python3/dist-packages/serial",
        )
        # curl in --vio must fail on HTTP errors (-f / --fail)
        for lineno, line in _non_comment_lines(os.path.join(JETSON_DIR, "sync.sh")):
            if "curl " in line:
                self.assertRegex(line, r"curl\s+[^|;]*(-[a-zA-Z]*f|--fail)", "sync.sh:%d curl missing -f" % lineno)

    def test_sync_check_mode_passes_on_repo(self):
        p = _run_shell_sandboxed(["bash", os.path.join(JETSON_DIR, "sync.sh"), "--check"], timeout=20)
        self.assertEqual(p.returncode, 0, "sync.sh --check failed:\nSTDOUT:\n%s\nSTDERR:\n%s" % (p.stdout, p.stderr))

    def test_sync_rejects_unknown_cli_flag(self):
        p = _run_shell_sandboxed(["bash", os.path.join(JETSON_DIR, "sync.sh"), "--unknown-flag"], timeout=5)
        self.assertNotEqual(p.returncode, 0, "sync.sh silently accepted unknown flag")
        self.assertIn("usage", (p.stdout + p.stderr).lower(), "sync.sh should reject unknown flag with usage error")

    def test_sync_check_rejects_py36_incompatible_and_broken_files(self):
        """sync.sh --check must reject SyntaxError, Python 3.8 walrus, future annotations,
        f-string debug '=', broken bash syntax, and broken JSON BEFORE touching SSH."""
        with tempfile.TemporaryDirectory() as tmp:
            # Build a minimal mirrored repo containing sync.sh and symlinks to all synced files
            os.makedirs(os.path.join(tmp, "real", "jetson"))
            os.makedirs(os.path.join(tmp, "real", "loopclose"))
            os.makedirs(os.path.join(tmp, "real", "openvins_bench"))
            os.makedirs(os.path.join(tmp, "scripts"))
            shutil.copy2(os.path.join(JETSON_DIR, "sync.sh"), os.path.join(tmp, "real", "jetson", "sync.sh"))
            for fn in os.listdir(JETSON_DIR):
                if fn in ("sync.sh", "__pycache__"):
                    continue
                src = os.path.join(JETSON_DIR, fn)
                if os.path.isfile(src):
                    os.symlink(src, os.path.join(tmp, "real", "jetson", fn))
            gpu_src = os.path.join(JETSON_DIR, "gpu")
            gpu_dst = os.path.join(tmp, "real", "jetson", "gpu")
            os.makedirs(gpu_dst)
            for fn in os.listdir(gpu_src):
                if fn == "__pycache__":
                    continue
                os.symlink(os.path.join(gpu_src, fn), os.path.join(gpu_dst, fn))
            for fn in ("scan_loc.py", "gauss_odom.py"):
                os.symlink(os.path.join(REPO, "real", "loopclose", fn), os.path.join(tmp, "real", "loopclose", fn))
            os.symlink(os.path.join(REPO, "scripts", "px4_imu_to_ros.py"),
                       os.path.join(tmp, "scripts", "px4_imu_to_ros.py"))
            for fn in os.listdir(os.path.join(REPO, "real", "openvins_bench")):
                src = os.path.join(REPO, "real", "openvins_bench", fn)
                if os.path.isfile(src):
                    os.symlink(src, os.path.join(tmp, "real", "openvins_bench", fn))

            sync_copy = os.path.join(tmp, "real", "jetson", "sync.sh")
            # Baseline passes
            p0 = _run_shell_sandboxed(["bash", sync_copy, "--check"], timeout=20)
            self.assertEqual(p0.returncode, 0, p0.stdout + p0.stderr)

            bad_cases = [
                ("real/jetson/pad.py", "def broken(:\n    pass\n", "SyntaxError"),
                ("real/jetson/pad.py", "def f(xs):\n    if (n := len(xs)) > 0:\n        return n\n", "Py3.8 walrus"),
                ("real/jetson/pad.py", "from __future__ import annotations\ndef f(x: int) -> int:\n    return x\n", "future annotations"),
                ("real/jetson/pad.py", "def f(x):\n    return f'{x=}'\n", "f-string debug ="),
                ("real/jetson/gpu/vpi_backend.py", "def g(xs):\n    if (n := len(xs)) > 0:\n        return n\n", "Py3.8 walrus in gpu/"),
                ("real/jetson/wfb_drone.sh", "#!/bin/bash\nif [ 1 = 1 ]; then\n  echo missing_fi\n", "broken bash"),
                ("real/jetson/belly_calib.json", "{not valid json", "broken json"),
            ]
            for rel, content, label in bad_cases:
                target = os.path.join(tmp, rel)
                orig_link = os.readlink(target)
                os.unlink(target)
                try:
                    with open(target, "w", encoding="utf-8") as fh:
                        fh.write(content)
                    p = _run_shell_sandboxed(["bash", sync_copy, "--check"], timeout=20)
                    self.assertNotEqual(
                        p.returncode, 0,
                        "sync.sh --check FAILED to reject %s in %s" % (label, rel),
                    )
                finally:
                    os.unlink(target)
                    os.symlink(orig_link, target)

    def test_all_jetson_python_scripts_py36_and_no_pymavlink(self):
        files = [os.path.join(JETSON_DIR, fn) for fn in sorted(os.listdir(JETSON_DIR)) if fn.endswith(".py")]
        files += [os.path.join(REPO, "scripts", "px4_imu_to_ros.py"), os.path.join(REPO, "real", "loopclose", "scan_loc.py")]
        for path in files:
            src = _read_text(path)
            tree = ast.parse(src, filename=path, feature_version=(3, 6))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "annotations", "%s uses Py3.7+ future annotations" % path)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name.split(".")[0], "pymavlink", "%s imports pymavlink on Jetson" % path)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotEqual(node.module.split(".")[0], "pymavlink", "%s imports pymavlink on Jetson" % path)

    def test_docker_launchers_mount_host_gpu_dir_and_sync_refs(self):
        """MF-1 / MF-2: vio_bench.sh & run.sh mount host gpu dir at /opt/drone_gpu:ro and pass bash -n."""
        for name in ("vio_bench.sh", "run.sh"):
            script = os.path.join(JETSON_DIR, name)
            p = subprocess.run(["bash", "-n", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(p.returncode, 0, "bash -n failed on %s: %s" % (name, p.stderr))
            txt = _read_text(script)
            self.assertIn('-v "$PWD/gpu:/opt/drone_gpu:ro"', txt, "%s missing host gpu mount" % name)
        sync_txt = _read_text(os.path.join(JETSON_DIR, "sync.sh"))
        self.assertIn("real/jetson/flight_physics.py", sync_txt)
        self.assertIn("real/jetson/gpu/Dockerfile.gpu", sync_txt)


class TestWfbScriptsSafety(unittest.TestCase):
    def test_wfb_drone_wait_n_does_not_abort_before_cleanup(self):
        """P0 bug: bare `wait -n` under `set -e` exits immediately when any child returns non-zero,
        skipping cleanup `kill` of the remaining 3 wfb processes + log trimmer."""
        path = os.path.join(JETSON_DIR, "wfb_drone.sh")
        lines = _non_comment_lines(path)
        wait_n_lines = [(ln, s) for ln, s in lines if re.search(r"\bwait\s+-n\b", s)]
        self.assertTrue(wait_n_lines, "expected wait -n supervisor loop in wfb_drone.sh")
        for ln, s in wait_n_lines:
            self.assertRegex(
                s,
                r"wait\s+-n\b.*\|\|",
                "wfb_drone.sh:%d bare `wait -n` under `set -e` skips sibling kill on non-zero child exit: %s" % (ln, s),
            )
        txt = _read_text(path)
        self.assertRegex(txt, r"wait\s+\"\$\{pids\[@\]\}\"", "wfb_drone.sh must reap killed children")
        # Behavioral verification of the exact wait -n || rc=$? + cleanup pattern under set -euo pipefail
        probe = (
            "set -euo pipefail\n"
            "pids=()\n"
            "(sleep 0.1; exit 7) & pids+=(\"$!\")\n"
            "sleep 30 & sp=$!; pids+=(\"$sp\")\n"
            "rc=0; wait -n || rc=$?\n"
            "kill \"${pids[@]}\" 2>/dev/null || true\n"
            "wait \"${pids[@]}\" 2>/dev/null || true\n"
            "echo \"CLEANUP_RAN rc=$rc alive=$(kill -0 $sp 2>/dev/null && echo yes || echo no)\"\n"
        )
        p = _run_shell_sandboxed(["bash", "-c", probe], timeout=5)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("CLEANUP_RAN rc=7 alive=no", p.stdout)

    def test_wfb_drone_rejects_hex_env_vars_and_requires_root(self):
        script = os.path.join(JETSON_DIR, "wfb_drone.sh")
        for var, val in (("WFB_LINK_ID", "0x1df5"), ("WFB_CHANNEL", "0xa5"),
                         ("WFB_MCS", "0x1"), ("WFB_TXPOWER", "0x3e8")):
            p = _run_shell_sandboxed(["bash", script], extra_env={var: val})
            self.assertNotEqual(p.returncode, 0, "wfb_drone.sh accepted hex %s=%s" % (var, val))
            combined = (p.stdout + p.stderr).lower()
            self.assertIn("decimal", combined, "wfb_drone.sh did not reject hex %s=%s with decimal error: %r" % (var, val, combined))

        # Non-root with valid defaults must fail root check
        if os.geteuid() != 0:
            p = _run_shell_sandboxed(["bash", script])
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("root", (p.stdout + p.stderr).lower())

    def test_wfb_gs_rejects_hex_flags_and_missing_flag_values(self):
        script = os.path.join(LAPTOP_DIR, "wfb_gs.sh")
        bad_invocations = [
            (["status", "--channel", "0xa5"], {}),
            (["status", "--mcs", "0x1"], {}),
            (["status", "--channel"], {}),
            (["status", "--mcs"], {}),
            (["status", "--bogus"], {}),
            (["status"], {"WFB_LINK_ID": "0x1df5"}),
        ]
        for args, extra_env in bad_invocations:
            p = _run_shell_sandboxed(["bash", script] + args, extra_env=extra_env)
            self.assertNotEqual(p.returncode, 0, "wfb_gs.sh accepted invalid invocation %s env=%s" % (args, extra_env))

    def test_wfb_gs_no_ch_mcs_concatenation_collision(self):
        txt = _read_text(os.path.join(LAPTOP_DIR, "wfb_gs.sh"))
        self.assertNotIn('"$CH$MCS"', txt, "wfb_gs.sh concatenates $CH$MCS (collision e.g. CH=16 MCS=51)")

    def test_wfb_gs_status_exits_zero_without_logs(self):
        """wfb_gs.sh status must exit 0 even when /run/wfb-gs/supervisor.log does not exist."""
        with tempfile.TemporaryDirectory() as tmp:
            p = _run_shell_sandboxed(
                ["bash", os.path.join(LAPTOP_DIR, "wfb_gs.sh"), "status"],
                extra_env={"WFB_GS_LOG": os.path.join(tmp, "empty_wfb_gs")},
            )
            self.assertEqual(p.returncode, 0, "wfb_gs.sh status failed without logs: %s %s" % (p.stdout, p.stderr))

    def test_wfb_gs_stop_guards_set_e_and_resolves_bins_once(self):
        txt = _read_text(os.path.join(LAPTOP_DIR, "wfb_gs.sh"))
        # Must not leave unquoted $(bin ...) inside launch calls
        self.assertNotRegex(txt, r"launch\s+\w+\s+\$\(bin\s+", "wfb_gs.sh calls unquoted $(bin ...) in run loop")
        # In stop), xargs -r kill must not abort set -e on race (exit 123)
        stop_sec = txt.split("\nstop)", 1)[1].split("\nstatus)", 1)[0]
        self.assertRegex(stop_sec, r"xargs\s+-r\s+kill[^\n]*\|\|\s*true", "wfb_gs.sh stop lacks || true on xargs kill")


class TestWifiWatchdogAndHardenBootSafety(unittest.TestCase):
    def test_wifi_watchdog_checks_wfb_mode_before_driver_reload(self):
        """When /etc/drone-wifi.mode is 'wfb' and IF vanishes briefly, wifi_watchdog.sh must skip
        before reloading 8812eu without wfb power options."""
        txt = _read_text(os.path.join(JETSON_DIR, "wifi_watchdog.sh"))
        idx_mode_wfb = txt.find('= wfb')
        idx_if_empty = txt.find('if [ -z "$IF" ]')
        self.assertGreater(idx_mode_wfb, 0, "wifi_watchdog.sh does not check MODE_FILE == wfb")
        self.assertGreater(idx_if_empty, 0)
        self.assertLess(
            idx_mode_wfb,
            idx_if_empty,
            "wifi_watchdog.sh must check MODE_FILE == wfb BEFORE reloading driver on empty IF",
        )

    def test_wifi_watchdog_fallback_roam_uses_fast_period(self):
        """Header documents FAST_PERIOD while parked on fallback network waiting for PREF_SSID."""
        txt = _read_text(os.path.join(JETSON_DIR, "wifi_watchdog.sh"))
        # Inside case 100), after the `if have_pref_profile && ! vio_running; then ... fi` block,
        # an unconditional `next_sleep=$PERIOD` must not clobber FAST_PERIOD.
        sec = txt.split("100)", 1)[1].split("40|50|60", 1)[0]
        self.assertNotRegex(
            sec,
            r"\bfi\s*\n\s*next_sleep=\$PERIOD\s*\n\s*continue",
            "wifi_watchdog.sh unconditionally overwrites next_sleep=$PERIOD after fallback roam check",
        )

    def test_wifi_watchdog_sigterm_responsive_sleep(self):
        txt = _read_text(os.path.join(JETSON_DIR, "wifi_watchdog.sh"))
        self.assertIn("trap ", txt, "wifi_watchdog.sh should install INT/TERM trap")
        self.assertRegex(txt, r'sleep\s+"\$next_sleep"\s*&[^\n]*wait\s+\$!', "wifi_watchdog.sh sleep must be interruptible")

    def test_harden_boot_atomic_fstab_and_cli_validation(self):
        script = os.path.join(JETSON_DIR, "harden_boot.sh")
        txt = _read_text(script)
        # Never redirect directly onto /etc/fstab (power-cut brick hazard)
        self.assertNotRegex(txt, r">\s*/etc/fstab\b", "harden_boot.sh writes directly > /etc/fstab (non-atomic)")
        # Invalid & extra CLI arguments rejected
        for args in (["--bogus"], ["--dry-run", "--undo"], ["apply", "extra"]):
            p = _run_shell_sandboxed(["bash", script] + args)
            self.assertNotEqual(p.returncode, 0, "harden_boot.sh accepted bad args %s" % args)
        if os.geteuid() != 0:
            for args in ([], ["--undo"]):
                p = _run_shell_sandboxed(["bash", script] + args)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("root", (p.stdout + p.stderr).lower())


class TestFieldStartSafety(unittest.TestCase):
    def test_field_start_rejects_unknown_flag(self):
        script = os.path.join(LAPTOP_DIR, "field_start.sh")
        p = _run_shell_sandboxed(["bash", script, "--flgiht"], timeout=3)
        self.assertNotEqual(p.returncode, 0, "field_start.sh silently ignored unknown flag --flgiht")
        self.assertNotEqual(p.returncode, 124, "field_start.sh fell through and hung on unknown flag --flgiht")
        self.assertIn("usage", (p.stdout + p.stderr).lower())

    def test_field_start_validates_ssh_clock_and_services_and_sudo_rc(self):
        txt = _read_text(os.path.join(LAPTOP_DIR, "field_start.sh"))
        # Must validate jt is numeric before awk OFF calculation (prevents empty jt -> +57 years clock corruption!)
        self.assertRegex(
            txt,
            r"jt=\$\(\"\$\{SSH\[@\]\}\"\s+date\s+\+%s\.%N\)\s*\|\|",
            "field_start.sh must fail if reading Jetson clock over SSH fails",
        )
        # Must not swallow sudo date / systemctl start errors with `; true`
        self.assertNotRegex(
            txt,
            r"sudo systemctl start \$DOWN;\s*true",
            "field_start.sh swallows Jetson sudo date/systemctl start failures with '; true'",
        )
        # Must check SSH failure when querying DOWN services (avoid false OK on SSH drop)
        self.assertRegex(
            txt,
            r"DOWN=\$\(\"\$\{SSH\[@\]\}\"[^\n]+\)\s*\|\|",
            "field_start.sh treats failed SSH service check as empty DOWN (false OK)",
        )
        # Must not jump clock if /vio_stop failed while VIO is running
        self.assertIn("FIXCLOCK=0", txt.split("/vio_stop", 1)[1].split("Jetson sudo password", 1)[0])

    def test_field_start_armed_check_rejects_stale_vio_px4_json(self):
        """P0 flight-safety bug: field_start.sh checked fc.status.age < 3 without checking
        outer vio_px4.age < 3, so a crashed pos_supervisor left stale arming_state=1 forever."""
        txt = _read_text(os.path.join(LAPTOP_DIR, "field_start.sh"))
        m = re.search(r'ARM=\$\("\$\{SSH\[@\]\}" "python3 -c \\"(.*?)\\"" 2>/dev/null\)', txt, re.S)
        self.assertIsNotNone(m, "could not locate embedded ARM python snippet in field_start.sh")
        snippet = m.group(1)

        # Serve synthetic /flight payloads from a local ephemeral HTTP server
        payloads = [
            # Stale outer vio_px4 (age=120 s), fresh-looking inner status (age=0.1 s, disarmed=1) -> MUST be unknown!
            ({"vio_px4": {"age": 120.0, "fc": {"status": {"arming_state": 1, "age": 0.1}}}}, "unknown"),
            # Fresh outer vio_px4 (age=0.5 s), fresh disarmed status (age=0.2 s, arming_state=1) -> "1"
            ({"vio_px4": {"age": 0.5, "fc": {"status": {"arming_state": 1, "age": 0.2}}}}, "1"),
            # Fresh outer vio_px4, ARMED (arming_state=2) -> "2"
            ({"vio_px4": {"age": 0.5, "fc": {"status": {"arming_state": 2, "age": 0.2}}}}, "2"),
            # Missing outer age -> MUST be unknown!
            ({"vio_px4": {"fc": {"status": {"arming_state": 1, "age": 0.1}}}}, "unknown"),
        ]
        state = {"body": b"{}"}

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(state["body"])

            def log_message(self, *args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            test_code = snippet.replace("127.0.0.1:8093", "127.0.0.1:%d" % port)
            for obj, want in payloads:
                state["body"] = json.dumps(obj).encode("utf-8")
                p = subprocess.run(
                    [sys.executable, "-W", "error::ResourceWarning", "-c", test_code],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=5,
                )
                self.assertEqual(p.returncode, 0, "ARM snippet crashed / warned: %s" % p.stderr)
                self.assertEqual(p.stdout.strip(), want, "ARM snippet returned %r for %r (want %r)" % (p.stdout.strip(), obj, want))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)


    def test_field_start_apply_restart_detects_ok_false(self):
        """After clock change, /apply returning HTTP 200 with {'ok': false} must exit non-zero."""
        txt = _read_text(os.path.join(LAPTOP_DIR, "field_start.sh"))
        m = re.search(r'if "\$\{SSH\[@\]\}" "python3 -c \\"(.*?)\\""; then', txt, re.S)
        self.assertIsNotNone(m, "could not locate embedded /apply python snippet in field_start.sh")
        snippet = m.group(1)
        state = {"body": b'{"ok": false, "msg": "recording: stop it first"}'}

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                if n > 0:
                    self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(state["body"])

            def log_message(self, *args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ddir = os.path.join(tmp, "drone_ws", "data")
                os.makedirs(ddir)
                with open(os.path.join(ddir, ".vio_args.json"), "w", encoding="utf-8") as fh:
                    json.dump({"mode": "flight"}, fh)
                code = snippet.replace("127.0.0.1:8093", "127.0.0.1:%d" % port)
                env = dict(os.environ, HOME=tmp)
                p_bad = subprocess.run(
                    [sys.executable, "-W", "error::ResourceWarning", "-c", code],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=5,
                )
                self.assertNotEqual(p_bad.returncode, 0, "failed to detect ok=false from /apply")
                state["body"] = b'{"ok": true, "msg": "started"}'
                p_ok = subprocess.run(
                    [sys.executable, "-W", "error::ResourceWarning", "-c", code],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=5,
                )
                self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)


    def test_field_start_never_starts_legacy_laptop_hotspot(self):
        """User policy (#107): laptop must NEVER auto-start legacy DroneLink5G hotspot."""
        txt = _read_text(os.path.join(LAPTOP_DIR, "field_start.sh"))
        self.assertNotRegex(
            txt,
            r"wifi_ap\.sh[\"']?\s+start\b",
            "field_start.sh must never fall back to `wifi_ap.sh start` (DroneLink5G hotspot)",
        )

    def test_wifi_ap_auto_never_starts_legacy_laptop_hotspot(self):
        """User policy (#107): `wifi_ap.sh auto` must ONLY join DroneJetson5G and never start DroneLink5G."""
        script = os.path.join(LAPTOP_DIR, "wifi_ap.sh")
        txt = _read_text(script)
        auto_sec = txt.split("\nauto)", 1)[1].split("\njoin)", 1)[0]
        self.assertNotRegex(auto_sec, r"\bstart\b", "wifi_ap.sh auto) still references start fallback:\n%s" % auto_sec)
        self.assertNotIn("ap_healthy", auto_sec, "wifi_ap.sh auto) should not treat legacy laptop AP as auto target")

        # Behavioral test with mocked nmcli/ip/iw reporting DroneJetson5G not visible
        with tempfile.TemporaryDirectory() as tmp:
            safe_bin = _make_safe_bin_dir(tmp)
            log_path = os.path.join(tmp, "calls.log")
            for cmd in ("nmcli", "ip", "iw"):
                stub = os.path.join(safe_bin, cmd)
                with open(stub, "w", encoding="utf-8") as fh:
                    fh.write("#!/bin/sh\necho \"%s $*\" >> %r\nexit 0\n" % (cmd, log_path))
                os.chmod(stub, 0o755)
            # Make sleep instant in test
            sleep_stub = os.path.join(safe_bin, "sleep")
            if os.path.lexists(sleep_stub):
                os.unlink(sleep_stub)
            with open(sleep_stub, "w", encoding="utf-8") as fh:
                fh.write("#!/bin/sh\nexit 0\n")
            os.chmod(sleep_stub, 0o755)
            env = {
                "PATH": safe_bin,
                "HOME": tmp,
                "USER": "testuser",
                "LANG": "C.UTF-8",
                "AP_IF": "lo",
                "DUAL_IF": "nonexistent_dual_if",
            }
            p = subprocess.run(
                ["bash", script, "auto"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                timeout=5,
            )
            self.assertNotEqual(p.returncode, 0, "wifi_ap.sh auto succeeded even though DroneJetson5G was absent")
            calls = _read_text(log_path) if os.path.exists(log_path) else ""
            self.assertNotIn("DroneLink5G", calls, "wifi_ap.sh auto touched legacy DroneLink5G profile:\n%s" % calls)
            self.assertNotIn("con add", calls, "wifi_ap.sh auto created an NM profile when DroneJetson5G absent:\n%s" % calls)

    def test_wifi_ap_legacy_start_never_enables_autoconnect(self):
        """User policy (#107): even manual `wifi_ap.sh start` must set autoconnect=no and never priority 100."""
        txt = _read_text(os.path.join(LAPTOP_DIR, "wifi_ap.sh"))
        cfg_sec = txt.split("configure_ap_profile()", 1)[1].split("jap_connected()", 1)[0]
        self.assertNotRegex(cfg_sec, r"autoconnect\s+yes", "configure_ap_profile() still sets autoconnect yes")
        self.assertNotRegex(cfg_sec, r"autoconnect-priority\s+100", "configure_ap_profile() still sets priority 100")
        self.assertRegex(cfg_sec, r"connection\.autoconnect\s+no", "configure_ap_profile() must set connection.autoconnect no")


class TestJetsonLinkAdversarial(unittest.TestCase):
    def setUp(self):
        self._orig_cache = jl.CACHE
        self._orig_env = {k: os.environ.get(k) for k in ("JETSON_WIFI", "JETSON_AP_IF")}
        self._tmp = tempfile.TemporaryDirectory()
        jl.CACHE = os.path.join(self._tmp.name, "jetson_wifi")
        os.environ.pop("JETSON_WIFI", None)
        os.environ.pop("JETSON_AP_IF", None)
        self._reset_caches()

    def tearDown(self):
        jl.CACHE = self._orig_cache
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._reset_caches()
        self._tmp.cleanup()

    @staticmethod
    def _reset_caches():
        jl._ADDR_CACHE["t"] = None if jl._ADDR_CACHE["t"] is None else 0.0
        jl._ADDR_CACHE["ifs"] = []
        jl._AP_CACHE["t"] = None if jl._AP_CACHE["t"] is None else 0.0
        jl._AP_CACHE["ip"] = None
        if "key" in jl._AP_CACHE:
            jl._AP_CACHE["key"] = None

    def test_no_resource_warnings_wifi_ip_leases_arp_and_port_open(self):
        """Under -W error::ResourceWarning and catch_warnings + gc.collect, zero unclosed file/socket warnings."""
        with open(jl.CACHE, "w", encoding="utf-8") as fh:
            fh.write("192.168.1.42\n")
        lease_dir = os.path.join(self._tmp.name, "leases")
        os.makedirs(lease_dir)
        with open(os.path.join(lease_dir, "dnsmasq-wlp1s0.leases"), "w", encoding="utf-8") as fh:
            fh.write("1800000000 fc:23:cd:11:22:33 10.42.0.55 neifui-desktop *\n")
        arp_path = os.path.join(self._tmp.name, "arp")
        with open(arp_path, "w", encoding="utf-8") as fh:
            fh.write("IP address HW type Flags HW address Mask Device\n")
            fh.write("10.42.0.55 0x1 0x2 fc:23:cd:11:22:33 * wlp1s0\n")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            self.assertEqual(jl.wifi_ip(), "192.168.1.42")
            with mock.patch.object(jl, "ap_local_if", return_value=("wlp1s0", "10.42.0.1")):
                self.assertEqual(jl.ap_client_ip(lease_dir=lease_dir, arp_path=arp_path), "10.42.0.55")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
                srv.bind(("127.0.0.1", 0))
                srv.listen(4)
                port = srv.getsockname()[1]
                self.assertTrue(jl.port_open("127.0.0.1", port, timeout=0.5))
            gc.collect()
        rw = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(rw, [], "ResourceWarnings leaked: %s" % [str(w.message) for w in rw])

    def test_remember_wifi_and_wifi_ip_reject_malformed_and_injection(self):
        bad_inputs = [
            None,
            12345,
            {"ip": "10.43.0.1"},
            "",
            "   ",
            "not-an-ip",
            "10.42.0.999",
            "10.42.0.5 -o ProxyCommand=id",
            "10.42.0.5\n10.42.0.6",
            "10.42.0.5;rm -rf /",
            "0.0.0.0",
            "127.0.0.1",
            "224.0.0.1",
            "255.255.255.255",
            jl.CABLE,
            jl.RADIO,
        ]
        for bad in bad_inputs:
            res = jl.remember_wifi(bad)
            self.assertFalse(res, "remember_wifi accepted invalid input %r" % (bad,))
            self.assertFalse(os.path.exists(jl.CACHE), "remember_wifi wrote cache for %r" % (bad,))

        # Corrupted cache file on disk must return None
        with open(jl.CACHE, "w", encoding="utf-8") as fh:
            fh.write("10.42.0.5 -o ProxyCommand=evil\n")
        self.assertIsNone(jl.wifi_ip())

        # Corrupted JETSON_WIFI env var must be ignored (not returned verbatim)
        os.environ["JETSON_WIFI"] = "evil host; id"
        self.assertIsNone(jl.wifi_ip())

    def test_remember_wifi_atomic_and_not_masked_by_env(self):
        os.environ["JETSON_WIFI"] = "10.43.0.1"
        ok = jl.remember_wifi("  10.43.0.1  ")
        self.assertTrue(ok)
        self.assertTrue(os.path.exists(jl.CACHE), "remember_wifi skipped writing cache when JETSON_WIFI matched")
        self.assertEqual(_read_text(jl.CACHE).strip(), "10.43.0.1")
        # No leftover .tmp files
        leftovers = [f for f in os.listdir(self._tmp.name) if ".tmp." in f]
        self.assertEqual(leftovers, [])

    def test_hosts_priority_dedup_and_isolated_jetson_ap(self):
        # 1. All links active: cable > radio > wifi_ap (10.43.0.1) > wifi (only if same_sub)
        ifs = [("usb0", "192.168.55.100"), ("wlp1s0d", "10.43.0.42"), ("wlp1s0", "192.168.1.10")]
        jl.remember_wifi("192.168.1.50")
        with mock.patch.object(jl, "_local_if_addrs", return_value=ifs), \
             mock.patch.object(jl, "_is_wifi_if", side_effect=lambda n: n.startswith("wl")), \
             mock.patch("os.path.exists", side_effect=lambda p: p == "/sys/class/net/wfb-gs"):
            hs = jl.hosts()
        self.assertEqual(
            hs,
            [("cable", "192.168.55.1"), ("radio", "10.5.0.2"), ("wifi_ap", "10.43.0.1"), ("wifi", "192.168.1.50")],
        )

        # 2. Isolated Jetson AP (no 192.168.1.x on laptop): stale cached 192.168.1.50 must be skipped!
        ifs_jap_only = [("lo", "127.0.0.1"), ("wlp1s0", "10.43.0.42")]
        with mock.patch.object(jl, "_local_if_addrs", return_value=ifs_jap_only), \
             mock.patch.object(jl, "_is_wifi_if", side_effect=lambda n: n.startswith("wl")), \
             mock.patch("os.path.exists", return_value=False), \
             mock.patch.object(jl, "ap_client_ip", side_effect=AssertionError("should not probe 10.42 when on 10.43")):
            hs2 = jl.hosts()
        self.assertEqual(hs2, [("wifi_ap", "10.43.0.1")])

        # 3. No duplicate IP even when JETSON_WIFI matches wifi_ap or another already-listed IP
        os.environ["JETSON_WIFI"] = "192.168.1.50"
        with mock.patch.object(jl, "_local_if_addrs", return_value=ifs_jap_only), \
             mock.patch.object(jl, "_is_wifi_if", side_effect=lambda n: n.startswith("wl")), \
             mock.patch("os.path.exists", return_value=False):
            hs3 = jl.hosts()
        self.assertEqual(hs3, [("wifi_ap", "10.43.0.1"), ("wifi", "192.168.1.50")])

    def test_caches_immune_to_backward_wall_clock_jump_and_ip_error(self):
        """A backward wall-clock jump (NTP -60 s) must NOT freeze _local_if_addrs cache."""
        fake_ip_1 = mock.Mock(returncode=0, stdout="2: wlp1s0 inet 10.43.0.20/24 brd 10.43.0.255 scope global\n")
        fake_ip_2 = mock.Mock(returncode=0, stdout="2: usb0 inet 192.168.55.100/24 scope global\n")

        mono = [100.0]
        wall = [1700000100.0]
        with mock.patch.object(jl.time, "monotonic", side_effect=lambda: mono[0]), \
             mock.patch.object(jl.time, "time", side_effect=lambda: wall[0]), \
             mock.patch.object(jl.subprocess, "run", side_effect=[fake_ip_1, fake_ip_2]) as mrun:
            r1 = jl._local_if_addrs(ttl=2.0)
            self.assertEqual(r1, [("wlp1s0", "10.43.0.20")])
            # Jump wall clock BACKWARD by 60 s, advance monotonic by 3 s -> cache MUST expire!
            wall[0] -= 60.0
            mono[0] += 3.0
            r2 = jl._local_if_addrs(ttl=2.0)
            self.assertEqual(r2, [("usb0", "192.168.55.100")])
            self.assertEqual(mrun.call_count, 2)

        # Failed subprocess must NOT poison cache for 2 s
        self._reset_caches()
        with mock.patch.object(jl.time, "monotonic", return_value=200.0), \
             mock.patch.object(jl.subprocess, "run", side_effect=[subprocess.TimeoutExpired("ip", 2), fake_ip_2]) as mrun:
            self.assertEqual(jl._local_if_addrs(ttl=2.0), [])
            self.assertEqual(jl._local_if_addrs(ttl=2.0), [("usb0", "192.168.55.100")])
            self.assertEqual(mrun.call_count, 2)

    def test_ap_client_ip_preference_promotion_and_malformed_entries(self):
        lease_dir = os.path.join(self._tmp.name, "leases2")
        os.makedirs(lease_dir)
        # First line has unknown host (*), second line has Jetson MAC/hostname for same IP,
        # plus malformed/non-IPv4 garbage lines that must be safely ignored.
        with open(os.path.join(lease_dir, "dnsmasq-wlp1s0.leases"), "w", encoding="utf-8") as fh:
            fh.write("short line\n")
            fh.write("1800000000 aa:bb:cc:dd:ee:ff 10.42.0.999 bad-ip *\n")
            fh.write("1800000000 11:22:33:44:55:66 10.42.0.10 phone *\n")
            fh.write("1800000000 aa:bb:cc:00:00:01 10.42.0.77 * *\n")
            fh.write("1800000000 fc:23:cd:00:00:02 10.42.0.77 neifui-desktop *\n")
        arp_path = os.path.join(self._tmp.name, "arp2")
        with open(arp_path, "w", encoding="utf-8") as fh:
            fh.write("IP address HW type Flags HW address Mask Device\n")
            fh.write("malformed_arp_line\n")
            fh.write("10.42.0.10 0x1 0x2 11:22:33:44:55:66 * wlp1s0\n")
            fh.write("10.42.0.77 0x1 0x2 fc:23:cd:00:00:02 * wlp1s0\n")

        # When neither responds on port_open, promoted preferred candidate (10.42.0.77) must win over 10.42.0.10!
        with mock.patch.object(jl, "ap_local_if", return_value=("wlp1s0", "10.42.0.1")), \
             mock.patch.object(jl, "port_open", return_value=False):
            chosen = jl.ap_client_ip(lease_dir=lease_dir, arp_path=arp_path)
        self.assertEqual(chosen, "10.42.0.77")

    def test_port_open_edge_cases_never_probe_localhost_or_raise(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(8)
            port = srv.getsockname()[1]
            # Empty string / None must NEVER fall through to localhost!
            self.assertFalse(jl.port_open("", port, timeout=0.2))
            self.assertFalse(jl.port_open(None, port, timeout=0.2))
            self.assertFalse(jl.port_open("not-an-ip", port, timeout=0.2))
            # Bad ports and timeouts must return False / not raise ValueError
            self.assertFalse(jl.port_open("127.0.0.1", 0, timeout=0.2))
            self.assertFalse(jl.port_open("127.0.0.1", 70000, timeout=0.2))
            self.assertFalse(jl.port_open("127.0.0.1", "22", timeout=0.2))
            self.assertTrue(jl.port_open("127.0.0.1", port, timeout=-1.0))
            self.assertTrue(jl.port_open("127.0.0.1", port, timeout=float("nan")))
            self.assertTrue(jl.port_open("127.0.0.1", port, timeout=0.2))

        # Closed port returns False cleanly
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            closed_port = s.getsockname()[1]
        self.assertFalse(jl.port_open("127.0.0.1", closed_port, timeout=0.2))

    def test_ap_client_ip_cache_key_invalidation_and_multi_cand_probe(self):
        d1 = os.path.join(self._tmp.name, "ld1")
        d2 = os.path.join(self._tmp.name, "ld2")
        os.makedirs(d1)
        os.makedirs(d2)
        with open(os.path.join(d1, "dnsmasq-wlp1s0.leases"), "w", encoding="utf-8") as fh:
            fh.write("1800000000 11:11:11:11:11:11 10.42.0.21 host1 *\n")
            fh.write("1800000000 22:22:22:22:22:22 10.42.0.22 host2 *\n")
        with open(os.path.join(d2, "dnsmasq-wlp1s0.leases"), "w", encoding="utf-8") as fh:
            fh.write("1800000000 fc:23:cd:aa:bb:cc 10.42.0.88 neifui *\n")
        empty_arp = os.path.join(self._tmp.name, "empty_arp")
        with open(empty_arp, "w", encoding="utf-8") as fh:
            fh.write("IP address HW type Flags HW address Mask Device\n")

        live_ip = ["10.42.0.22"]
        with mock.patch.object(jl, "ap_local_if", return_value=("wlp1s0", "10.42.0.1")), \
             mock.patch.object(jl, "port_open", side_effect=lambda ip, port, timeout=0.25: ip == live_ip[0] and port == 22):
            self.assertEqual(jl.ap_client_ip(lease_dir=d1, arp_path=empty_arp), "10.42.0.22")
            # Changing lease_dir within 3 s TTL must invalidate _AP_CACHE and discover 10.42.0.88!
            live_ip[0] = "10.42.0.88"
            self.assertEqual(jl.ap_client_ip(lease_dir=d2, arp_path=empty_arp), "10.42.0.88")

    def test_concurrent_remember_wifi_and_hosts_thread_safety(self):
        errs = []
        ifs = [("usb0", "192.168.55.100"), ("wlp1s0", "192.168.1.10")]

        def writer(i):
            try:
                for k in range(15):
                    jl.remember_wifi("192.168.1.%d" % (20 + (i + k) % 10))
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        def reader():
            try:
                for _ in range(20):
                    w = jl.wifi_ip()
                    if w is not None:
                        self.assertTrue(w.startswith("192.168.1."))
                    hs = jl.hosts()
                    self.assertTrue(any(n == "cable" for n, _ in hs))
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        with mock.patch.object(jl, "_local_if_addrs", return_value=ifs), \
             mock.patch("os.path.exists", return_value=False):
            threads = [threading.Thread(target=writer, args=(i,)) for i in range(3)] + \
                      [threading.Thread(target=reader) for _ in range(3)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5)
        self.assertEqual(errs, [], "concurrent jetson_link access failed: %s" % errs)

    def test_ssh_args_failover_and_ssh_link_name_boundary(self):
        all_hosts = [
            ("cable", "192.168.55.1"),
            ("radio", "10.5.0.2"),
            ("wifi_ap", "10.43.0.1"),
            ("wifi", "192.168.1.50"),
        ]
        # Cable dead, radio dead -> fail over to wifi_ap
        with mock.patch.object(jl, "hosts", return_value=all_hosts), \
             mock.patch.object(jl, "port_open", side_effect=lambda ip, port, timeout=1.5: ip == "10.43.0.1"):
            args = jl.ssh_args()
        self.assertEqual(args, ["-o", "HostKeyAlias=192.168.55.1", "neifui@10.43.0.1"])
        self.assertEqual(jl.ssh_link_name(args), "wifi_ap")

        # All dead -> None
        with mock.patch.object(jl, "hosts", return_value=all_hosts), \
             mock.patch.object(jl, "port_open", return_value=False):
            self.assertIsNone(jl.ssh_args())

        # Boundary check: 110.5.0.2 must NOT match RADIO ("10.5.0.2")!
        self.assertEqual(jl.ssh_link_name(["jetson"]), "cable")
        self.assertEqual(jl.ssh_link_name(["-o", "HostKeyAlias=192.168.55.1", "neifui@10.5.0.2"]), "radio")
        self.assertEqual(jl.ssh_link_name(["-o", "HostKeyAlias=192.168.55.1", "neifui@110.5.0.2"]), "wifi")
        self.assertIsNone(jl.ssh_link_name(None))
        self.assertIsNone(jl.ssh_link_name([]))

    def test_cli_main_dispatch_and_error_codes(self):
        # Valid --remember
        self.assertEqual(jl.main(["--remember", "10.43.0.1"]), 0)
        self.assertEqual(jl.wifi_ip(), "10.43.0.1")
        # Invalid --remember IP / missing arg
        with mock.patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(jl.main(["--remember", "bad;ip"]), 1)
            self.assertNotEqual(jl.main(["--remember"]), 0)
            self.assertEqual(jl.main(["--bogus"]), 2)
        # --ssh unreachable returns 1, reachable returns 0 and prints args
        with mock.patch.object(jl, "ssh_args", return_value=None):
            self.assertEqual(jl.main(["--ssh"]), 1)
        buf = io.StringIO()
        with mock.patch.object(jl, "ssh_args", return_value=["jetson"]), mock.patch("sys.stdout", buf):
            self.assertEqual(jl.main(["--ssh"]), 0)
        self.assertEqual(buf.getvalue().strip(), "jetson")


class TestTrack5ImuNotchAndPackAging(unittest.TestCase):
    """Wave-4 Track 5 hardware-safety regressions (#205/#208):
    - preflight.py never recommends IMU_GYRO_FFT_EN=0 (warns when FFT notch is OFF, points to SPI1 DMA)
    - flight_report.py & px4_log_metrics.py surface dual-IMU vib ratio (ICM42688P vs BMI088)
      and battery pack aging (R_int + steady V/min slope + endurance to 3.60 V/cell).
    """

    @staticmethod
    def _mock_fc(params_map, cpu_load_pct=72.0):
        import types
        mav = types.SimpleNamespace(
            MAV_SYS_STATUS_PREARM_CHECK=1,
            MAV_MODE_FLAG_SAFETY_ARMED=128,
            ESTIMATOR_ATTITUDE=1, ESTIMATOR_VELOCITY_HORIZ=2, ESTIMATOR_VELOCITY_VERT=4,
            ESTIMATOR_POS_HORIZ_REL=8, ESTIMATOR_ACCEL_ERROR=16,
            MAV_CMD_REQUEST_MESSAGE=512, MAVLINK_MSG_ID_AUTOPILOT_VERSION=148,
        )
        av = types.SimpleNamespace(
            flight_sw_version=(1 << 24) | (18 << 16) | (0 << 8) | 0xFF,
            flight_custom_version=b"\x01\x02\x03\x04",
        )
        ss = types.SimpleNamespace(
            onboard_control_sensors_enabled=0,
            onboard_control_sensors_health=1,
            load=int(round(cpu_load_pct * 10.0)),
            voltage_battery=16400,
        )

        class _Fc:
            def __init__(self):
                self.port = "/dev/fake"
                self.mavutil = types.SimpleNamespace(mavlink=mav)
                self.last = {"AUTOPILOT_VERSION": av, "SYS_STATUS": ss}

            def request_rates(self):
                pass

            def pump(self, _secs):
                pass

            def armed(self):
                return False

            def params(self, names):
                return {n: params_map.get(n) for n in names}

        return _Fc()

    @staticmethod
    def _fake_ulog(topics, params=None, start_us=0, last_us=220_000_000):
        import types
        data_list = [
            types.SimpleNamespace(name=nm, multi_id=mid, data=d)
            for (nm, mid), d in topics.items()
        ]
        return types.SimpleNamespace(
            data_list=data_list,
            initial_parameters=dict(params or {}),
            start_timestamp=start_us,
            last_timestamp=last_us,
            dropouts=[],
            logged_messages=[],
        )

    def test_preflight_never_recommends_disabling_fft_and_warns_when_off(self):
        base = {
            "SENS_FLOW_ROT": 0, "EKF2_BARO_CTRL": 1, "EKF2_EV_QMIN": 50,
            "EKF2_OF_N_MIN": 0.30, "EKF2_OF_N_MAX": 0.50, "EKF2_OF_GATE": 1.5,
            "COM_FLTMODE2": 1, "UXRCE_DDS_CFG": 101, "SER_TEL1_BAUD": 921600,
            "UXRCE_DDS_PTCFG": 1, "CBRK_USB_CHK": 197848,
        }
        with mock.patch.object(pf, "save_usb_snapshot"), \
             mock.patch.object(pf, "read_params_file", return_value={}), \
             mock.patch.object(pf, "motor_test_check", return_value=pf.check("fc", "Motor test", pf.OK, "ok")):
            # 1. Safe active config: DNF=3 + FFT=1 -> NO WARN on DNF/FFT, points to SPI1 DMA, never cites dec15_opt
            p_on = dict(base, IMU_GYRO_DNF_EN=3, IMU_GYRO_FFT_EN=1)
            res_on = pf.fc_checks(self._mock_fc(p_on, cpu_load_pct=73.0))
            fft_chks = [c for c in res_on if "IMU_GYRO_" in c["name"]]
            self.assertEqual(len(fft_chks), 1)
            self.assertEqual(fft_chks[0]["level"], pf.INFO)
            self.assertIn("SPI1 DMA", fft_chks[0]["detail"])
            self.assertNotIn("dec15_opt", fft_chks[0]["detail"])
            cpu_chk = [c for c in res_on if c["name"] == "FC CPU load"][0]
            self.assertEqual(cpu_chk["level"], pf.WARN)
            self.assertIn("SPI1 DMA", cpu_chk["detail"])
            self.assertIn("IMU_GYRO_FFT_EN=1", cpu_chk["detail"])

            # 2. Unsafe log19/20 config: DNF=1, FFT=0 -> WARN citing 41-46 / 61-67 Hz and SPI1 DMA
            for bad_pair in ((1, 0), (3, 0), (1, 1)):
                p_off = dict(base, IMU_GYRO_DNF_EN=bad_pair[0], IMU_GYRO_FFT_EN=bad_pair[1])
                res_off = pf.fc_checks(self._mock_fc(p_off, cpu_load_pct=65.0))
                bad_chks = [c for c in res_off if c["name"] == "Param IMU_GYRO_FFT_EN"]
                self.assertEqual(len(bad_chks), 1, "expected WARN for DNF=%s FFT=%s" % bad_pair)
                self.assertEqual(bad_chks[0]["level"], pf.WARN)
                self.assertIn("41-46 / 61-67 Hz", bad_chks[0]["detail"])
                self.assertIn("SPI1 DMA", bad_chks[0]["detail"])

    def test_synthetic_dual_imu_ratio_and_pack_aging_reports(self):
        import numpy as np
        import flight_report as fr
        import px4_log_metrics as pm

        # 200 s airborne [20..220 s], pre-arm [0..20 s]
        t_bat = np.linspace(0.0, 225.0, 451)
        v_bat = np.where(t_bat < 20.0, 16.70, 16.00 - (0.300 / 60.0) * (t_bat - 20.0))
        i_bat = np.where(t_bat < 20.0, 2.0, 22.0)  # dV=0.70 V / dI=20.0 A => R_int = 0.0350 ohm (8.8 mOhm/c)
        t_imu = np.linspace(10.0, 225.0, 216)
        t_cpu = np.linspace(20.0, 220.0, 50)

        def _make_topics(a0, a1, g0, g1, i_air=None, t_end=220.0):
            tb = np.linspace(0.0, t_end + 5.0, int(2 * (t_end + 5.0)) + 1)
            vb = np.where(tb < 20.0, 16.70, 16.00 - (0.300 / 60.0) * (tb - 20.0))
            ib = np.where(tb < 20.0, 2.0, 22.0 if i_air is None else i_air)
            ti = np.linspace(10.0, t_end + 5.0, max(20, int(t_end)))
            return {
                ("vehicle_land_detected", 0): {
                    "timestamp": np.array([0.0, 20.0, t_end]) * 1e6,
                    "landed": np.array([1, 0, 1]),
                },
                ("vehicle_imu_status", 0): {
                    "timestamp": ti * 1e6,
                    "accel_device_id": np.full(len(ti), 2490402),  # ICM42688P
                    "gyro_device_id": np.full(len(ti), 2490402),
                    "accel_vibration_metric": np.full(len(ti), a0),
                    "gyro_vibration_metric": np.full(len(ti), g0),
                    "accel_clipping[0]": np.zeros(len(ti), dtype=int),
                    "accel_clipping[1]": np.zeros(len(ti), dtype=int),
                    "accel_clipping[2]": np.zeros(len(ti), dtype=int),
                },
                ("vehicle_imu_status", 1): {
                    "timestamp": ti * 1e6,
                    "accel_device_id": np.full(len(ti), 6953225),  # BMI088
                    "gyro_device_id": np.full(len(ti), 6711561),
                    "accel_vibration_metric": np.full(len(ti), a1),
                    "gyro_vibration_metric": np.full(len(ti), g1),
                    "accel_clipping[0]": np.zeros(len(ti), dtype=int),
                    "accel_clipping[1]": np.zeros(len(ti), dtype=int),
                    "accel_clipping[2]": np.zeros(len(ti), dtype=int),
                },
                ("battery_status", 0): {
                    "timestamp": tb * 1e6,
                    "voltage_v": vb,
                    "current_a": ib,
                },
                ("cpuload", 0): {
                    "timestamp": t_cpu * 1e6,
                    "load": np.full(len(t_cpu), 0.76),
                    "ram_usage": np.full(len(t_cpu), 0.31),
                },
            }

        # Case A: Healthy dual-IMU + FFT=1 + valid R_int & 3.60 V/c endurance + high CPU points to SPI1 DMA
        u_ok = self._fake_ulog(
            _make_topics(1.20, 0.35, 0.060, 0.008),
            params={"BAT1_N_CELLS": 4, "BAT1_A_PER_V": 84.0, "IMU_GYRO_DNF_EN": 3, "IMU_GYRO_FFT_EN": 1},
            last_us=225_000_000,
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            rep = fr.analyze_ulog_obj(u_ok, "healthy.ulg")
            rep["findings"] = fr.build_findings(rep)
            txt = fr.format_report(rep)
            json.dumps(rep, allow_nan=False)
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                pm.analyze_ulog_obj(u_ok, "healthy.ulg")
        self.assertEqual([x for x in w if issubclass(x.category, RuntimeWarning)], [])
        self.assertEqual(rep["imu"]["imu0"]["label"], "ICM42688P")
        self.assertEqual(rep["imu"]["imu1"]["label"], "BMI088")
        self.assertAlmostEqual(rep["imu"]["accel_vib_ratio_0_1"], 1.20 / 0.35, places=2)
        self.assertAlmostEqual(rep["imu"]["gyro_vib_ratio_0_1"], 0.060 / 0.008, places=2)
        self.assertAlmostEqual(rep["battery"]["r_int_ohm"], 0.0372, delta=0.004)  # includes 9 s slope from t=20->29
        self.assertAlmostEqual(rep["battery"]["v_slope_v_per_min"], -0.300, places=2)
        # V(20s)=16.00 -> crosses 14.40 (3.60 V/c) in 1.60 / 0.300 = 5.33 min
        self.assertAlmostEqual(rep["battery"]["est_endurance_3_60v_min"], 5.33, delta=0.05)
        self.assertIn("SPI1 DMA", txt)
        self.assertNotIn("redundant", txt)
        self.assertIn("ICM42688P/BMI088", buf.getvalue())
        self.assertIn("pack aging:", buf.getvalue())
        self.assertIn("3.60 V/cell", buf.getvalue())

        # Case B: Resonant log20-like IMU + FFT=0 -> WARN on FFT OFF and dual-IMU vib
        u_bad = self._fake_ulog(
            _make_topics(4.50, 0.68, 0.210, 0.009),
            params={"BAT1_N_CELLS": 4, "BAT1_A_PER_V": 84.0, "IMU_GYRO_DNF_EN": 1, "IMU_GYRO_FFT_EN": 0},
            last_us=225_000_000,
        )
        rep_bad = fr.analyze_ulog_obj(u_bad, "fft_off.ulg")
        rep_bad["findings"] = fr.build_findings(rep_bad)
        imu_warns = [f for f in rep_bad["findings"] if f["area"] == "imu" and f["severity"] == "WARN"]
        self.assertEqual(len(imu_warns), 2)
        buf_bad = io.StringIO()
        with mock.patch("sys.stdout", buf_bad):
            pm.analyze_ulog_obj(u_bad, "fft_off.ulg")
        self.assertIn("HIGH VIB", buf_bad.getvalue())
        self.assertIn("WARNING: IMU_GYRO_FFT_EN=0", buf_bad.getvalue())

        # Case C: Miscalibrated current sensor (6 A hover) + zero BMI vib + short 45 s flight -> no fake R_int/endurance/div0
        u_edge = self._fake_ulog(
            _make_topics(1.1, 0.0, 0.05, float("nan"), i_air=6.0, t_end=65.0),
            params={"BAT1_N_CELLS": 4, "BAT1_A_PER_V": 19.8, "IMU_GYRO_DNF_EN": 3, "IMU_GYRO_FFT_EN": 1},
            last_us=70_000_000,
        )
        rep_e = fr.analyze_ulog_obj(u_edge, "edge.ulg")
        rep_e["findings"] = fr.build_findings(rep_e)
        json.dumps(rep_e, allow_nan=False)
        self.assertIsNone(rep_e["imu"]["accel_vib_ratio_0_1"])
        self.assertIsNone(rep_e["imu"]["gyro_vib_ratio_0_1"])
        self.assertNotIn("r_int_ohm", rep_e["battery"])
        self.assertNotIn("est_endurance_3_60v_min", rep_e["battery"])

    def test_real_dec16_ulogs_dual_imu_ratio_and_pack_aging(self):
        import flight_report as fr

        p19 = os.path.join(REPO, "data_bench/fclog/fc_20261216_2/log19_20000101_070430.ulg")
        p20 = os.path.join(REPO, "data_bench/fclog/fc_20261216_3/log20_20000101_070404.ulg")
        p25 = os.path.join(REPO, "data_bench/fclog/fc_20261216_4/log25_20000101_070206.ulg")
        p27 = os.path.join(REPO, "data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg")
        if not all(os.path.isfile(p) for p in (p19, p20, p25, p27)):
            self.skipTest("Dec-16 ULogs not present in data_bench/fclog")

        r19 = fr.analyze_flight(p19)
        r20 = fr.analyze_flight(p20)
        r25 = fr.analyze_flight(p25)
        r27 = fr.analyze_flight(p27)

        # log19 & log20 (FFT=0) must flag both FFT OFF and elevated dual-IMU resonance
        for nm, r in (("log19", r19), ("log20", r20)):
            imu_w = [f for f in r["findings"] if f["area"] == "imu" and f["severity"] == "WARN"]
            self.assertEqual(len(imu_w), 2, "%s expected 2 IMU WARNs: %s" % (nm, imu_w))
            self.assertGreater(r["imu"]["gyro_vib_ratio_0_1"], 15.0)
            self.assertGreater(r["battery"]["r_int_per_cell_mohm"], 8.0)
            self.assertLess(r["battery"]["est_endurance_3_60v_min"], 4.6)

        # log25 (48 s short flight) must NOT extrapolate bogus endurance, keeps R_int & clean IMU
        self.assertNotIn("est_endurance_3_60v_min", r25["battery"])
        self.assertGreater(r25["battery"]["r_int_per_cell_mohm"], 8.0)

        # log27 (FFT=1 healthy) -> PASS dual-IMU, real pack aging R_int ~10.4 mOhm/c & ~4.71 min, CPU points to SPI1 DMA
        self.assertTrue(any(f["area"] == "imu" and f["severity"] == "PASS" for f in r27["findings"]))
        self.assertFalse(any(f["area"] == "imu" and f["severity"] == "WARN" for f in r27["findings"]))
        self.assertAlmostEqual(r27["battery"]["r_int_per_cell_mohm"], 10.4, delta=1.0)
        self.assertAlmostEqual(r27["battery"]["est_endurance_3_60v_min"], 4.71, delta=0.25)
        cpu_f = [f for f in r27["findings"] if f["area"] == "cpu"][0]
        self.assertIn("SPI1 DMA", cpu_f["message"])
        self.assertNotIn("redundant", cpu_f["message"])

    def test_synthetic_bldc_prop_slip_and_goertzel_report_wiring(self):
        import numpy as np
        import flight_report as fr
        import px4_log_metrics as pm
        if JETSON_DIR not in sys.path:
            sys.path.insert(0, JETSON_DIR)
        import imu_health as ih

        # 1. Synthetic flight with Kakute H7 permuted ESC slots [104, 102, 103, 101] -> M4, M2, M3, M1:
        #    - M2 (slot 1) suffers BDShot error-rate link loss at t=26 s
        #    - M3 (slot 2) suffers unloaded CW prop slip (+3500 RPM) at t=30 s
        #    - 41.0 Hz sustained pitch resonance (0.14 rad/s) in vehicle_angular_velocity
        t_es = np.arange(10.0, 40.0, 0.02)  # 50 Hz, 1500 samples
        n_es = len(t_es)
        u_hover = 0.48
        v_nom = 15.6
        bmon_ref = ih.BldcPropSlipMonitor()
        rpm_nom = bmon_ref.predict_rpm(u_hover, v_nom)

        # True per-motor arrays indexed k=0..3 (M1..M4)
        rpm_m = np.full((4, n_es), rpm_nom, dtype=np.float64)
        err_m = np.zeros((4, n_es), dtype=np.float64)
        onl_m = np.full(n_es, 0x0F, dtype=np.int64)
        # Inject M2 (k=1) link loss via error burst (400 Hz) + offline bit at t >= 26.0 s
        m_lnk = t_es >= 26.0
        err_m[1, m_lnk] = np.cumsum(np.full(int(np.sum(m_lnk)), 8.0))
        onl_m[m_lnk] &= ~(1 << 1)
        # Inject M3 (k=2) CW prop slip (+3500 RPM overspeed) at t >= 30.0 s
        rpm_m[2, t_es >= 30.0] += 3500.0

        # Pack into permuted PX4 slots j -> motor k via actuator_function [104, 102, 103, 101]
        slot_fns = [104, 102, 103, 101]
        esc_d = {"timestamp": t_es * 1e6}
        onl_raw = np.zeros(n_es, dtype=np.int64)
        for j, fn in enumerate(slot_fns):
            k = fn - 101
            esc_d["esc[%d].actuator_function" % j] = np.full(n_es, fn, dtype=np.int32)
            esc_d["esc[%d].esc_rpm" % j] = rpm_m[k]
            esc_d["esc[%d].esc_errorcount" % j] = err_m[k]
            esc_d["esc[%d].esc_temperature" % j] = np.full(n_es, 55.0)
            onl_raw |= (((onl_m >> k) & 1) << j)
        esc_d["esc_online_flags"] = onl_raw

        t_g = np.arange(10.0, 40.0, 0.01)  # 100 Hz gyro
        wx = 0.005 * np.sin(2.0 * np.pi * 12.0 * t_g)
        wy = np.where(t_g >= 15.0, 0.14 * np.sin(2.0 * np.pi * 41.0 * t_g), 0.004 * np.sin(2.0 * np.pi * 9.0 * t_g))

        topics = {
            ("vehicle_land_detected", 0): {
                "timestamp": np.array([0.0, 10.0, 40.0]) * 1e6,
                "landed": np.array([1, 0, 1]),
            },
            ("actuator_motors", 0): {
                "timestamp": t_es * 1e6,
                "control[0]": np.full(n_es, u_hover),
                "control[1]": np.full(n_es, u_hover),
                "control[2]": np.full(n_es, u_hover),
                "control[3]": np.full(n_es, u_hover),
            },
            ("battery_status", 0): {
                "timestamp": t_es * 1e6,
                "voltage_v": np.full(n_es, v_nom),
                "current_a": np.full(n_es, 20.5),
            },
            ("esc_status", 0): esc_d,
            ("vehicle_angular_velocity", 0): {
                "timestamp": t_g * 1e6,
                "xyz[0]": wx,
                "xyz[1]": wy,
                "xyz[2]": np.zeros(len(t_g)),
            },
        }
        u_fault = self._fake_ulog(topics, params={"BAT1_N_CELLS": 4, "IMU_GYRO_FFT_EN": 0, "IMU_GYRO_DNF_EN": 1},
                                  last_us=42_000_000)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            rep = fr.analyze_ulog_obj(u_fault, "synth_prop_res.ulg")
            rep["findings"] = fr.build_findings(rep)
            txt = fr.format_report(rep)
            json.dumps(rep, allow_nan=False)
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                pm.analyze_ulog_obj(u_fault, "synth_prop_res.ulg")
        self.assertEqual([x for x in w if issubclass(x.category, RuntimeWarning)], [])

        self.assertEqual(rep["propulsion"]["status"], "fault")
        self.assertIn(2, rep["propulsion"]["link_loss_motors"])
        self.assertIn(3, rep["propulsion"]["prop_slip_motors"])
        self.assertTrue(any(f["area"] == "propulsion" and f["severity"] == "FAIL" for f in rep["findings"]))
        self.assertTrue(rep["resonance"]["resonance_detected"])
        self.assertAlmostEqual(rep["resonance"]["resonance_peak_hz"], 41.0, delta=2.0)
        self.assertTrue(any(f["area"] == "resonance" and f["severity"] == "WARN" for f in rep["findings"]))
        self.assertIn("Propulsion (BLDC): status=fault", txt)
        self.assertIn("Resonance (Goertzel): status=resonance", txt)
        self.assertIn("bldc prop-slip: fault", buf.getvalue())
        self.assertIn("goertzel resonance: resonance", buf.getvalue())

        # 2. Disarmed 15% motor-test bench log & all-NaN RPM -> cleanly empty {}, zero RuntimeWarning
        bench_topics = {
            ("vehicle_land_detected", 0): {"timestamp": np.array([0.0, 20.0]) * 1e6, "landed": np.array([1, 1])},
            ("actuator_motors", 0): {
                "timestamp": t_es[:100] * 1e6,
                "control[0]": np.full(100, 0.15), "control[1]": np.zeros(100),
                "control[2]": np.zeros(100), "control[3]": np.zeros(100),
            },
            ("battery_status", 0): {"timestamp": t_es[:100] * 1e6, "voltage_v": np.full(100, 16.2)},
            ("esc_status", 0): {
                "timestamp": t_es[:100] * 1e6,
                "esc[0].esc_rpm": np.full(100, np.nan), "esc[1].esc_rpm": np.full(100, np.nan),
                "esc[2].esc_rpm": np.full(100, np.nan), "esc[3].esc_rpm": np.full(100, np.nan),
            },
            ("vehicle_angular_velocity", 0): {
                "timestamp": t_g[:200] * 1e6,
                "xyz[0]": np.zeros(200), "xyz[1]": np.zeros(200), "xyz[2]": np.zeros(200),
            },
        }
        u_bench = self._fake_ulog(bench_topics, last_us=20_000_000)
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter("always", RuntimeWarning)
            rep_b = fr.analyze_ulog_obj(u_bench, "bench.ulg")
            rep_b["findings"] = fr.build_findings(rep_b)
            json.dumps(rep_b, allow_nan=False)
        self.assertEqual([x for x in w2 if issubclass(x.category, RuntimeWarning)], [])
        self.assertEqual(rep_b["propulsion"], {})
        self.assertEqual(rep_b["resonance"], {})

        # 3. RT4-03a/b adversarial: truncated arrays, partial/all-NaN esc_online_flags, unsorted timestamps
        esc_part_nan = dict(esc_d)
        onl_f = onl_raw.astype(np.float64)
        onl_f[:10] = np.nan
        esc_part_nan["esc_online_flags"] = onl_f
        esc_part_nan["esc[0].esc_rpm"] = esc_d["esc[0].esc_rpm"][:20]
        with warnings.catch_warnings(record=True) as w3:
            warnings.simplefilter("always", RuntimeWarning)
            r_trunc = fr._run_bldc_prop_slip(esc_part_nan, topics[("actuator_motors", 0)], topics[("battery_status", 0)])
            r_rev_b = fr._run_bldc_prop_slip(
                {k: (v[::-1].copy() if hasattr(v, "__getitem__") else v) for k, v in esc_d.items()},
                topics[("actuator_motors", 0)], topics[("battery_status", 0)],
            )
            r_rev_g = fr._run_goertzel_resonance(
                {k: v[::-1].copy() for k, v in topics[("vehicle_angular_velocity", 0)].items()},
                air=[(10.0, 40.0)],
            )
        self.assertEqual([x for x in w3 if issubclass(x.category, RuntimeWarning)], [])
        self.assertIsInstance(r_trunc, dict)
        self.assertEqual(r_rev_b.get("status"), "fault")
        self.assertIn(2, r_rev_b.get("link_loss_motors", []))
        self.assertIn(3, r_rev_b.get("prop_slip_motors", []))
        self.assertTrue(r_rev_g.get("resonance_detected"))

    def test_real_ulogs_bldc_prop_slip_and_goertzel_report_wiring(self):
        import flight_report as fr
        import px4_log_metrics as pm

        logs = {
            "log134": os.path.join(REPO, "data_bench/fclog/log134_20000101_070402.ulg"),
            "log17": os.path.join(REPO, "data_bench/fclog/fc_20261216/log17_20000101_070604.ulg"),
            "log19": os.path.join(REPO, "data_bench/fclog/fc_20261216_2/log19_20000101_070430.ulg"),
            "log20": os.path.join(REPO, "data_bench/fclog/fc_20261216_3/log20_20000101_070404.ulg"),
            "log24": os.path.join(REPO, "data_bench/fclog/fc_20261216_4/log24_20261216_171426.ulg"),
            "log27": os.path.join(REPO, "data_bench/fclog/fc_20261216_7/log27_20000101_070510.ulg"),
            "log77": os.path.join(REPO, "data_bench/fclog/log77_20000101_071044.ulg"),
        }
        if not all(os.path.isfile(p) for p in logs.values()):
            self.skipTest("real Kakute H7 ULogs not present in data_bench/fclog")

        # 1. log134: M2 link_loss + M3 prop_slip FAIL in flight_report & px4_log_metrics
        r134 = fr.analyze_flight(logs["log134"])
        json.dumps(r134, allow_nan=False)
        self.assertEqual(r134["propulsion"]["status"], "fault")
        self.assertIn(2, r134["propulsion"]["link_loss_motors"])
        self.assertIn(3, r134["propulsion"]["prop_slip_motors"])
        self.assertTrue(any(f["area"] == "propulsion" and f["severity"] == "FAIL" for f in r134["findings"]))
        buf134 = io.StringIO()
        with mock.patch("sys.stdout", buf134):
            pm.analyze(logs["log134"])
        self.assertIn("FAULT slip=[3] desync=[] link_loss=[2]", buf134.getvalue())

        # 2. log17 & log27: clean propulsion & clean resonance (0 FP)
        for tag in ("log17", "log27"):
            r = fr.analyze_flight(logs[tag])
            self.assertEqual(r["propulsion"]["status"], "ok")
            self.assertEqual(r["propulsion"]["events"], [])
            self.assertEqual(r["resonance"]["status"], "ok")
            self.assertFalse(r["resonance"]["resonance_detected"])

        # 3. log19 & log20: Goertzel structural resonance WARN + 0 motor FP
        for tag in ("log19", "log20"):
            r = fr.analyze_flight(logs[tag])
            self.assertEqual(r["propulsion"]["status"], "ok")
            self.assertEqual(r["propulsion"]["events"], [])
            self.assertTrue(r["resonance"]["resonance_detected"])
            self.assertLessEqual(r["resonance"]["resonance_latency_s"], 4.5)
            self.assertTrue(any(f["area"] == "resonance" and f["severity"] == "WARN" for f in r["findings"]))

        # 4. log24 (disarmed 15% motor test): must omit airborne propulsion & resonance verdicts
        r24 = fr.analyze_flight(logs["log24"])
        self.assertEqual(r24["propulsion"], {})
        self.assertEqual(r24["resonance"], {})

        # 5. log77 (1.66 g transient bump): shock WARN, resonance=False
        r77 = fr.analyze_flight(logs["log77"])
        self.assertTrue(r77["resonance"]["shock_detected"])
        self.assertFalse(r77["resonance"]["resonance_detected"])
        self.assertTrue(any(f["area"] == "resonance" and f["severity"] == "WARN" for f in r77["findings"]))


if __name__ == "__main__":
    unittest.main()
