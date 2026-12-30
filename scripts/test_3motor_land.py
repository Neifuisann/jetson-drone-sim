#!/usr/bin/env python3
"""Automated E2E test harness & offline ULog scorer for PX4 3-motor emergency landing.

Usage:
  python3 scripts/test_3motor_land.py --list [--tier tier4]
  python3 scripts/test_3motor_land.py --dry-run --tier tier4
  python3 scripts/test_3motor_land.py --offline-only --out-dir logs/3motor_land/m4_dryrun
  python3 scripts/test_3motor_land.py --offline-ulog data_bench/fclog/log86_20000101_070604.ulg@350.0,354.0 \
      --t-fail 351.65 --fail-motor 1 --out-dir logs/3motor_land/m4_dryrun
  python3 scripts/test_3motor_land.py --unit-test
"""
import argparse
import gc
import glob
import io
import json
import math
import os
import re
import subprocess
import sys
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image as PilImage

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from e2e_3motor.catalog import (  # noqa: E402
    TestCase,
    build_catalog,
    expand_sitl_dependencies,
    filter_cases,
    format_dry_run_plan,
)
from e2e_3motor.sitl_driver import (  # noqa: E402
    build_logger_topics_text,
    decode_gz_image,
    run_sitl_case,
)
from e2e_3motor.ulog_metrics import (  # noqa: E402
    _is_finite_num,
    extract_ulog_metrics,
    parse_ulog_spec,
)
from plot_3motor_diag import plot_batch_summary, plot_single_diag  # noqa: E402

MAIN_REPO = "/home/neifui/Desktop/jetson"
LOG67_BASELINE_SPEC = os.path.join(ROOT, "data_bench/fclog/log67_flight.ulg@1434.0,1438.0")
LOG85_SPEC = os.path.join(ROOT, "data_bench/fclog/log85_20000101_070920.ulg")
LOG86_FAIL_SPEC = os.path.join(ROOT, "data_bench/fclog/log86_20000101_070604.ulg@350.0,354.0")

FORBIDDEN_3MOT_RE = re.compile(
    r"(3mot|3motor|e2e_3motor|test_3motor|plot_3motor|TEST_INFRA|TEST_READY|"
    r"\.agents/teamwork|scripts/sysid|SIM_GZ_FAIL|DETECTOR_CPP|failure_detector|"
    r"control_allocator|mc_att_control|mc_rate_control|GZMixingInterfaceESC|"
    r"(?:^|/)batch_[^/]*\.(?:json|png)$|(?:^|/)[^/]*_diag\.png$|"
    r"(?:^|/)montage_[^/]*\.(?:png|json)$|"
    r"(?:^|/)(?:summary|run_meta|schema_probe|batch_input)\.json$)",
    re.I,
)

FORBIDDEN_CONTENT_RE = re.compile(
    r"(cut_to_touchdown_ms|is_baseline|stabilized_spinning_tilt|ground_prop_strike_spin|"
    r"ground_active_cmd_max|ground_active_ao_max|min_moment_balance_spin|"
    r"max_braking_decel_mps2|detection_latency_ms|res_detect_latency_ms|"
    r"phys_detection_latency_ms|touchdown_vz_mps|xy_drift_m|final_tilt_deg|"
    r"res_false_positives|ekf_resets_during_3mot|PRE_M3_PARAM_MISSING|"
    r"3-Motor FTC|3-Motor Emergency|FT_3MOT|SIM_GZ_FAIL|"
    r"GZMixingInterfaceESC|T4_HOVER_|T1_F1_01|T1_F10_05)"
)
_AUDIT_TEXT_EXTS = (
    ".json", ".md", ".txt", ".py", ".sh", ".patch", ".diff",
    ".yaml", ".yml", ".csv", ".log", ".c", ".cpp", ".h", ".hpp", ".cmake", ".sdf",
)
_AUDIT_ROOT_STRAY_EXTS = (".json", ".png", ".ulg", ".patch", ".csv")
_AUDIT_MAX_TEXT_BYTES = 2 * 1024 * 1024

REQUIRED_ULOG_SCHEMA_KEYS = (
    "case_id",
    "tier",
    "feature",
    "mode",
    "firmware_mode",
    "injection_method",
    "expected_motor",
    "detected_motor",
    "t_fail_s",
    "t_detect_s",
    "detection_latency_ms",
    "res_detected_motor",
    "res_detect_latency_ms",
    "t_touchdown_s",
    "t_disarm_s",
    "disarm_latency_ms",
    "t_motors_cutoff_s",
    "motors_cutoff_latency_ms",
    "t_cut_s",
    "cut_to_touchdown_ms",
    "cut_alt_m",
    "cut_vz_mps",
    "ground_active_cmd_max",
    "ground_spin_rad_s",
    "ground_prop_strike_spin",
    "z_agl_at_disarm_m",
    "final_tilt_deg",
    "max_tilt_deg",
    "stabilized_spinning_tilt_deg",
    "peak_yaw_rate_rad_s",
    "steady_yaw_rate_rad_s",
    "min_moment_balance_spin_rad_s",
    "max_braking_decel_mps2",
    "flip_detected",
    "touchdown_vz_mps",
    "touchdown_impact_g",
    "xy_drift_m",
    "final_xy_drift_m",
    "ekf_resets_during_3mot",
    "false_positives",
    "res_false_positives",
    "status",
    "passed",
    "failure_reasons",
)


def _strict_json_load(path: str) -> Any:
    def _bad_const(c: str) -> None:
        raise ValueError(f"Non-standard JSON constant {c!r} in {path}")

    with open(path) as f:
        return json.loads(f.read(), parse_constant=_bad_const)


def _validate_finite_tree(obj: Any, path_prefix: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_validate_finite_tree(v, f"{path_prefix}.{k}" if path_prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_validate_finite_tree(v, f"{path_prefix}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"{path_prefix}={obj!r}")
    return bad


def _resolve_ulog_spec(spec: str) -> str:
    path, t0, t1 = parse_ulog_spec(spec)
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    if t0 is not None or t1 is not None:
        s0 = "" if t0 is None else f"{t0}"
        s1 = "" if t1 is None else f"{t1}"
        return f"{path}@{s0},{s1}"
    return path


def _assert_not_in_main_repo(path: str, label: str = "output path") -> str:
    real_target = os.path.realpath(path)
    real_main = os.path.realpath(MAIN_REPO)
    real_root = os.path.realpath(ROOT)
    in_root = (real_target == real_root) or real_target.startswith(real_root + os.sep)
    in_main = (real_target == real_main) or real_target.startswith(real_main + os.sep)
    if in_main and not in_root:
        raise ValueError(
            f"Refusing to write {label} inside MAIN_REPO ({MAIN_REPO}): {path!r} -> {real_target!r}"
        )
    return path


def _unquote_git_path(p: str) -> str:
    if len(p) >= 2 and p.startswith('"') and p.endswith('"'):
        return p[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return p


def _parse_porcelain_line(line: str) -> Tuple[str, List[str], str]:
    code = line[:2]
    raw_rel = line[3:] if len(line) > 3 else ""
    if (code[0] in ("R", "C") or code[1] in ("R", "C")) and " -> " in raw_rel:
        parts = [_unquote_git_path(p) for p in raw_rel.split(" -> ")]
        return code, parts, parts[-1]
    rel = _unquote_git_path(raw_rel)
    return code, [rel], rel


def _safe_utf8(s: str) -> str:
    return s.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def _audit_main_repo() -> Tuple[bool, str]:
    px4_repo = os.path.join(MAIN_REPO, "PX4-Autopilot")
    res_main = subprocess.run(
        ["git", "-C", MAIN_REPO, "-c", "core.quotePath=false", "status", "--porcelain", "--untracked-files=all"],
        capture_output=True, text=True, encoding="utf-8", errors="surrogateescape", check=False,
    )
    res_px4 = subprocess.run(
        ["git", "-C", px4_repo, "-c", "core.quotePath=false", "status", "--porcelain", "--untracked-files=all"],
        capture_output=True, text=True, encoding="utf-8", errors="surrogateescape", check=False,
    )
    br_main = subprocess.run(
        ["git", "-C", MAIN_REPO, "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    br_px4 = subprocess.run(
        ["git", "-C", px4_repo, "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )

    main_lines = [l for l in res_main.stdout.splitlines() if len(l) >= 4]
    px4_lines = [l for l in res_px4.stdout.splitlines() if len(l) >= 4]
    forbidden_hits: List[str] = []

    for repo_tag, repo_dir, lines, check_root_stray in (
        ("main", MAIN_REPO, main_lines, True),
        ("px4", px4_repo, px4_lines, False),
    ):
        for line in lines:
            code, all_rels, target_rel = _parse_porcelain_line(line)
            if any(FORBIDDEN_3MOT_RE.search(p) for p in all_rels):
                forbidden_hits.append(f"{repo_tag}_git:{_safe_utf8(line)}")
            if check_root_stray and code == "??" and "/" not in target_rel:
                if target_rel.lower().endswith(_AUDIT_ROOT_STRAY_EXTS):
                    forbidden_hits.append(f"main_root_stray:{_safe_utf8(target_rel)}")
            if code == "??":
                fp = os.path.join(repo_dir, target_rel)
                if (
                    os.path.isfile(fp)
                    and not os.path.islink(fp)
                    and target_rel.lower().endswith(_AUDIT_TEXT_EXTS)
                    and os.path.getsize(fp) <= _AUDIT_MAX_TEXT_BYTES
                ):
                    with open(fp, encoding="utf-8", errors="ignore") as f:
                        txt = f.read()
                    m = FORBIDDEN_CONTENT_RE.search(txt)
                    if m:
                        forbidden_hits.append(f"{repo_tag}_untracked_content:{_safe_utf8(target_rel)}:{m.group(0)}")

    for repo_tag, repo_dir in (("main", MAIN_REPO), ("px4", px4_repo)):
        for diff_kind, diff_args in (("diff", ["diff"]), ("cached", ["diff", "--cached"])):
            proc = subprocess.run(
                ["git", "-C", repo_dir, *diff_args],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            if proc.returncode != 0:
                forbidden_hits.append(f"{repo_tag}_{diff_kind}_rc:{proc.returncode}")
                continue
            for dline in proc.stdout.splitlines():
                if dline.startswith("+") and not dline.startswith("+++"):
                    added = dline[1:]
                    m = FORBIDDEN_CONTENT_RE.search(added)
                    if m:
                        forbidden_hits.append(f"{repo_tag}_{diff_kind}:{m.group(0)}")
                        break
                    if "SIM_GZ_FAIL" in added or "FT_3MOT" in added:
                        forbidden_hits.append(f"{repo_tag}_{diff_kind}:FT_3MOT_OR_SIM_GZ_FAIL")
                        break

    rel_forbidden = [
        ".agents/teamwork",
        "logs/3motor_land",
        "scripts/sysid",
        "scripts/e2e_3motor",
        "scripts/test_3motor_land.py",
        "scripts/test_3motor_land.sh",
        "scripts/plot_3motor_diag.py",
    ]
    for rel in rel_forbidden:
        if os.path.exists(os.path.join(MAIN_REPO, rel)):
            forbidden_hits.append(f"fs:{rel}")

    scoped_globs = [
        "real/firmware/px4_kakuteh7/*3mot*",
        "real/firmware/px4_kakuteh7/*3motor*",
        "logs/*3mot*",
        "logs/*3motor*",
        "logs/m4*",
        "logs/batch_*.json",
        "logs/batch_*.png",
        "diag_plots/*3mot*",
        "diag_plots/*3motor*",
        "diag_plots/*_diag.png",
        "diag_plots/batch_summary.png",
        "*.ulg",
    ]
    for pat in scoped_globs:
        for p in sorted(glob.glob(os.path.join(MAIN_REPO, pat))):
            forbidden_hits.append(f"fs:{os.path.relpath(p, MAIN_REPO)}")

    for p in sorted(glob.glob(os.path.join(MAIN_REPO, "real/firmware/px4_kakuteh7/*.patch"))):
        if os.path.isfile(p) and not os.path.islink(p) and os.path.getsize(p) <= _AUDIT_MAX_TEXT_BYTES:
            with open(p, encoding="utf-8", errors="ignore") as pf:
                ptxt = pf.read()
            m = FORBIDDEN_CONTENT_RE.search(ptxt)
            if m:
                forbidden_hits.append(f"fs_patch_content:{os.path.relpath(p, MAIN_REPO)}:{m.group(0)}")

    for target in ("px4_sitl_default", "holybro_kakuteh7_default"):
        pjson = os.path.join(px4_repo, "build", target, "parameters.json")
        if os.path.isfile(pjson) and not os.path.islink(pjson):
            with open(pjson, encoding="utf-8", errors="ignore") as jf:
                jtxt = jf.read()
            if re.search(r"FT_3MOT|SIM_GZ_FAIL", jtxt):
                forbidden_hits.append(f"px4_build_params:{target}")

    head_ok = (
        br_main.returncode == 0
        and br_main.stdout.strip() != "feat/px4-3motor-land"
        and br_px4.returncode == 0
        and br_px4.stdout.strip() != "feat/px4-3motor-land"
    )
    passed = (
        res_main.returncode == 0
        and res_px4.returncode == 0
        and head_ok
        and len(forbidden_hits) == 0
    )
    detail = (
        f"main_rc={res_main.returncode}, px4_rc={res_px4.returncode}, head={br_main.stdout.strip()}, "
        f"px4_head={br_px4.stdout.strip()}, main_dirty_lines={len(main_lines)}, px4_dirty_lines={len(px4_lines)}, "
        f"forbidden_hits_count={len(forbidden_hits)}, forbidden_hits={forbidden_hits[:10]}"
    )
    return passed, detail


def _find_existing_ulog_run(out_dir: str) -> Optional[Tuple[str, Optional[str]]]:
    if not os.path.isdir(out_dir):
        return None
    for entry in sorted(os.listdir(out_dir)):
        cdir = os.path.join(out_dir, entry)
        sp = os.path.join(cdir, "summary.json")
        if not os.path.isfile(sp):
            continue
        try:
            data = _strict_json_load(sp)
        except Exception:
            continue
        if data.get("mode") in ("offline_ulog", "sitl"):
            pngs = sorted(glob.glob(os.path.join(cdir, "*_diag.png")))
            return sp, (pngs[0] if pngs else None)
    return None


def _ensure_diag_png_and_json(case_dir: str, out_dir: str, require_montage: bool = False) -> Tuple[str, str]:
    if not require_montage:
        found = _find_existing_ulog_run(out_dir)
        if found and found[1] and os.path.isfile(found[1]):
            return found[1], found[0]
    else:
        for cand in sorted(glob.glob(os.path.join(out_dir, "**/*montage*.png"), recursive=True)):
            if os.path.isfile(cand):
                ex = _find_existing_ulog_run(out_dir)
                if ex:
                    return cand, ex[0]

    os.makedirs(case_dir, exist_ok=True)
    if require_montage:
        snap_dir = os.path.join(case_dir, "snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        snaps: List[str] = []
        for idx in range(5):
            sp = os.path.join(snap_dir, f"0{idx+1}_snap.png")
            if not os.path.exists(sp):
                yy, xx = np.mgrid[0:120, 0:160]
                rgb = np.stack([
                    ((xx * (idx + 2)) % 255).astype(np.uint8),
                    ((yy * (idx + 3)) % 255).astype(np.uint8),
                    (((xx + yy) * (idx + 1)) % 255).astype(np.uint8),
                ], axis=-1)
                PilImage.fromarray(rgb).save(sp)
            snaps.append(sp)
        png_path = os.path.join(case_dir, "montage_check.png")
        json_path = os.path.join(case_dir, "montage_metrics.json")
        m = plot_single_diag(
            LOG86_FAIL_SPEC,
            png_path,
            t_fail_hint=351.65,
            fail_motor=1,
            baseline_log67_spec=LOG67_BASELINE_SPEC,
            snapshots=snaps,
            title="Host Check: Snapshot Montage",
        )
        with open(json_path, "w") as f:
            json.dump(m, f, indent=2, allow_nan=False)
        return png_path, json_path

    png_path = os.path.join(case_dir, "baseline_log67_check_diag.png")
    json_path = os.path.join(case_dir, "baseline_log67_check.json")
    if not (os.path.isfile(png_path) and os.path.isfile(json_path)):
        m = plot_single_diag(
            LOG67_BASELINE_SPEC,
            png_path,
            t_fail_hint=1435.622,
            fail_motor=1,
            title="Host Check: Baseline log67 Diagnostic",
        )
        with open(json_path, "w") as f:
            json.dump(m, f, indent=2, allow_nan=False)
    return png_path, json_path


def _validate_diag_png_panels(png_path: str, mode: str) -> Tuple[bool, str]:
    if not os.path.isfile(png_path) or os.path.getsize(png_path) <= 50_000:
        return False, f"missing_or_small_png={png_path}"
    with PilImage.open(png_path) as im:
        arr = np.asarray(im.convert("RGB"))
    h, w, _ = arr.shape
    global_std = float(arr.std())
    if w < 1600 or h < (1500 if mode == "montage" else 1200) or global_std <= 15.0:
        return False, f"shape=({w},{h}), global_std={global_std:.2f}"

    if mode == "panels_1_to_4":
        regions = [
            ("p1", arr[int(0.08 * h) : int(0.28 * h), int(0.05 * w) : int(0.47 * w)]),
            ("p2", arr[int(0.08 * h) : int(0.28 * h), int(0.52 * w) : int(0.95 * w)]),
            ("p3", arr[int(0.30 * h) : int(0.50 * h), int(0.05 * w) : int(0.47 * w)]),
            ("p4", arr[int(0.30 * h) : int(0.50 * h), int(0.52 * w) : int(0.95 * w)]),
        ]
        stds = {name: float(reg.std()) for name, reg in regions}
        ok = all(v > 8.0 for v in stds.values())
        return ok, f"shape=({w},{h}), panel_stds={ {k: round(v, 1) for k, v in stds.items()} }"

    if mode == "panels_5_to_7":
        regions = [
            ("p5", arr[int(0.52 * h) : int(0.72 * h), int(0.05 * w) : int(0.47 * w)]),
            ("p6", arr[int(0.52 * h) : int(0.72 * h), int(0.52 * w) : int(0.95 * w)]),
            ("p7", arr[int(0.74 * h) : int(0.94 * h), int(0.05 * w) : int(0.95 * w)]),
        ]
        stds = {name: float(reg.std()) for name, reg in regions}
        ok = all(v > 8.0 for v in stds.values())
        return ok, f"shape=({w},{h}), panel_stds={ {k: round(v, 1) for k, v in stds.items()} }"

    if mode == "montage":
        strip = arr[int(0.80 * h) : int(0.95 * h), int(0.05 * w) : int(0.95 * w)]
        sw = strip.shape[1] // 5
        slice_stds = [float(strip[:, i * sw : (i + 1) * sw].std()) for i in range(5)]
        ok = all(v > 10.0 for v in slice_stds)
        return ok, f"shape=({w},{h}), montage_slice_stds={[round(v, 1) for v in slice_stds]}"

    if mode == "no_nan_clipping":
        top_min = int(arr[:2, :, :].min())
        bot_min = int(arr[-2:, :, :].min())
        left_min = int(arr[:, :2, :].min())
        right_min = int(arr[:, -2:, :].min())
        border_min = min(top_min, bot_min, left_min, right_min)
        ok = border_min >= 240
        return ok, f"shape=({w},{h}), size={os.path.getsize(png_path)}, border_min={border_min}"

    # baseline_png_check: check all 4 rows
    q_stds = [
        float(arr[int(r0 * h) : int(r1 * h), int(0.06 * w) : int(0.94 * w)].std())
        for r0, r1 in ((0.08, 0.28), (0.30, 0.50), (0.52, 0.72), (0.74, 0.94))
    ]
    ok = all(v > 8.0 for v in q_stds)
    return ok, f"shape=({w},{h}), row_stds={[round(v, 1) for v in q_stds]}"


def run_host_check(case: TestCase, out_dir: str) -> Dict[str, Any]:
    """Execute genuine host/static/artifact verification checks without launching SITL."""
    _assert_not_in_main_repo(out_dir, "out_dir")
    chk = case.host_check_name or ""
    case_dir = os.path.join(out_dir, case.case_id)
    os.makedirs(case_dir, exist_ok=True)
    passed = False
    detail = ""

    if chk in ("main_repo_clean", "main_repo_untouched"):
        passed, detail = _audit_main_repo()
    elif chk == "worktree_symlinks":
        br = subprocess.run(["git", "-C", ROOT, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=False)
        dirs_to_scan = [
            os.path.join(ROOT, "PX4-Autopilot/Tools/simulation/gz/models"),
            os.path.join(ROOT, "PX4-Autopilot/Tools/simulation/gz/worlds"),
        ]
        airframe_dir = os.path.join(ROOT, "PX4-Autopilot/ROMFS/px4fmu_common/init.d-posix/airframes")
        broken: List[str] = []
        outside_root: List[str] = []
        valid_links = 0
        for d in dirs_to_scan:
            if os.path.isdir(d):
                for e in os.listdir(d):
                    ep = os.path.join(d, e)
                    if os.path.islink(ep):
                        if not os.path.exists(ep):
                            broken.append(e)
                        else:
                            rp = os.path.realpath(ep)
                            if not rp.startswith(ROOT + os.sep):
                                outside_root.append(f"{e}->{rp}")
                            else:
                                valid_links += 1
        if os.path.isdir(airframe_dir):
            for e in os.listdir(airframe_dir):
                if e.startswith(("4050_", "4052_")):
                    ep = os.path.join(airframe_dir, e)
                    if os.path.islink(ep):
                        if not os.path.exists(ep):
                            broken.append(e)
                        else:
                            rp = os.path.realpath(ep)
                            if not rp.startswith(ROOT + os.sep):
                                outside_root.append(f"{e}->{rp}")
                            else:
                                valid_links += 1
        passed = (
            br.stdout.strip() == "feat/px4-3motor-land"
            and len(broken) == 0
            and len(outside_root) == 0
            and valid_links >= 18
        )
        detail = f"branch={br.stdout.strip()}, valid_links={valid_links}, broken={broken}, outside_root={outside_root}"
    elif chk in ("isolated_env_vars", "ros_strip_hygiene", "single_sitl_ram_guard", "partition_cleanup_check"):
        sh_path = os.path.join(SCRIPTS_DIR, "test_3motor_land.sh")
        txt = ""
        if os.path.exists(sh_path):
            with open(sh_path) as f:
                txt = f.read()
        if chk == "isolated_env_vars":
            passed = all(k in txt for k in ("ROS_DOMAIN_ID:-44", "GZ_PARTITION:-px4_3mot", "UXRCE_PORT:-8894"))
            detail = f"env_defaults_present={passed}"
        elif chk == "single_sitl_ram_guard":
            passed = ('pgrep -f "[g]z sim"' in txt) and ('px4_sitl_default/bin/[p]x4' in txt)
            detail = f"ram_guard_present={passed}"
        elif chk == "partition_cleanup_check":
            passed = ("GZ_PARTITION=$GZ_PARTITION" in txt) and ("/proc/$pid/environ" in txt)
            detail = f"partition_cleanup_present={passed}"
        else:
            # Execute strip_ros directly in bash to prove it strips /opt/ros and */ros2_ws/
            m_fn = re.search(r"strip_ros\(\)\s*\{.*?\n\}", txt, re.S)
            fn_ok = bool(m_fn) and "unset ROS_DISTRO" in txt
            if m_fn:
                test_in = "/opt/ros/jazzy/bin:/home/neifui/Desktop/jetson/ros2_ws/install/bin:/home/neifui/Desktop/jetson_wt_3motor/ros2_ws/install/bin:/usr/bin"
                cmd = f"{m_fn.group(0)}\nstrip_ros {json.dumps(test_in)}"
                res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
                stripped = res.stdout.strip()
                passed = fn_ok and res.returncode == 0 and stripped == "/usr/bin"
                detail = f"strip_ros_out={stripped!r}, rc={res.returncode}"
            else:
                passed = False
                detail = "strip_ros function missing"
    elif chk == "t810_sdf_params":
        sdf = os.path.join(ROOT, "sim/models/t810_loaded_frame/model.sdf")
        text = ""
        if os.path.exists(sdf):
            with open(sdf) as f:
                text = f.read()
        passed = ("2.972" in text or "3.0" in text) and "0.037" in text and "0.0328" in text and "0.0551" in text
        detail = f"sdf_present={os.path.exists(sdf)}"
    elif chk == "sitl_binary_exists":
        px4_bin = os.path.join(ROOT, "PX4-Autopilot/build/px4_sitl_default/bin/px4")
        px4_param = os.path.join(ROOT, "PX4-Autopilot/build/px4_sitl_default/bin/px4-param")
        passed = os.path.exists(px4_bin) and os.path.exists(px4_param)
        detail = f"px4={os.path.exists(px4_bin)}, px4-param={os.path.exists(px4_param)}"
    elif chk == "logger_topics_linelen":
        txt = build_logger_topics_text()
        lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
        max_len = max(len(l) for l in lines)
        passed = len(lines) >= 18 and max_len < 75
        detail = f"topics={len(lines)}, max_line_len={max_len}"
    elif chk == "catalog_list_dryrun":
        all_c = build_catalog()
        t4_primary = [c for c in all_c if c.tier == "tier4"]
        passed = len(all_c) >= 134 and len(t4_primary) == 39
        detail = f"total_cases={len(all_c)}, tier4_primary={len(t4_primary)}"
    elif chk == "pre_m3_guard_check":
        suite = unittest.defaultTestLoader.loadTestsFromName(
            "e2e_3motor.test_e2e_3motor_unit.TestE2E3MotorUnit.test_pre_m3_param_probe_returns_missing_status"
        )
        buf = io.StringIO()
        res = unittest.TextTestRunner(stream=buf, verbosity=1).run(suite)
        passed = res.wasSuccessful() and res.testsRun == 1
        detail = f"testsRun={res.testsRun}, ok={res.wasSuccessful()}"
    elif chk == "summary_schema_check":
        found = _find_existing_ulog_run(out_dir)
        if found:
            sp = found[0]
        else:
            sp = os.path.join(case_dir, "schema_probe.json")
            m = extract_ulog_metrics(
                LOG67_BASELINE_SPEC.split("@")[0],
                case_id="SCHEMA_PROBE_LOG67",
                tier="tier1",
                feature="F8",
                mode="offline_ulog",
                fail_motor_1based=1,
                t_fail_hint=1435.622,
                t0=1434.0,
                t1=1438.0,
                expect_fault=True,
                is_baseline=True,
            )
            with open(sp, "w") as f:
                json.dump(m, f, indent=2, allow_nan=False)
        data = _strict_json_load(sp)
        missing_keys = [k for k in REQUIRED_ULOG_SCHEMA_KEYS if k not in data]
        bad_floats = _validate_finite_tree(data)
        status_ok = data.get("status") in ("PASS", "FAIL", "PRE_M3_PARAM_MISSING")
        passed_ok = isinstance(data.get("passed"), bool)
        passed = (len(missing_keys) == 0) and (len(bad_floats) == 0) and status_ok and passed_ok
        detail = f"source={os.path.relpath(sp, out_dir) if sp.startswith(out_dir) else sp}, missing_keys={missing_keys}, bad_floats={bad_floats}"
    elif chk in ("baseline_png_check", "png_panels_1_to_4", "png_panels_5_to_7", "png_no_nan_clipping"):
        png_path, json_path = _ensure_diag_png_and_json(case_dir, out_dir, require_montage=False)
        sub_mode = {
            "baseline_png_check": "baseline",
            "png_panels_1_to_4": "panels_1_to_4",
            "png_panels_5_to_7": "panels_5_to_7",
            "png_no_nan_clipping": "no_nan_clipping",
        }[chk]
        png_ok, png_det = _validate_diag_png_panels(png_path, sub_mode)
        if chk == "png_no_nan_clipping":
            data = _strict_json_load(json_path)
            bad_floats = _validate_finite_tree(data)
            passed = png_ok and len(bad_floats) == 0
            detail = f"{png_det}, bad_floats={bad_floats}"
        else:
            passed = png_ok
            detail = png_det
    elif chk in ("snapshot_montage_check", "png_panel_8_montage"):
        # Verify decode_gz_image across pixel formats 1, 3, 4, 5, 8 + short-buffer rejection
        fmt_ok = True
        for pf, ch in ((1, 1), (3, 3), (8, 3), (4, 4), (5, 4)):
            arr = decode_gz_image(SimpleNamespace(width=8, height=6, pixel_format_type=pf, data=bytes(range(8 * 6 * ch))))
            if arr is None or arr.shape != (6, 8, 3):
                fmt_ok = False
        short_rej = decode_gz_image(SimpleNamespace(width=8, height=6, pixel_format_type=3, data=b"\x01\x02\x03")) is None
        png_path, _ = _ensure_diag_png_and_json(case_dir, out_dir, require_montage=True)
        mon_ok, mon_det = _validate_diag_png_panels(png_path, "montage")
        passed = fmt_ok and short_rej and mon_ok
        detail = f"fmt_ok={fmt_ok}, short_rej={short_rej}, {mon_det}"
    elif chk == "png_batch_summary":
        batch_png = os.path.join(out_dir, "batch_summary.png")
        batch_json = os.path.join(out_dir, "summary.json")
        use_existing = False
        if os.path.isfile(batch_json) and os.path.isfile(batch_png):
            try:
                bdata = _strict_json_load(batch_json)
                if len(bdata.get("runs", [])) >= 2:
                    use_existing = True
            except Exception:
                use_existing = False
        if not use_existing:
            batch_json = os.path.join(case_dir, "batch_input.json")
            batch_png = os.path.join(case_dir, "batch_summary.png")
            m85 = extract_ulog_metrics(
                LOG85_SPEC, case_id="LOG85_CLEAN", tier="tier1", feature="F9",
                mode="offline_ulog", expect_fault=False,
            )
            m67 = extract_ulog_metrics(
                LOG67_BASELINE_SPEC.split("@")[0], case_id="LOG67_FAIL", tier="tier1", feature="F9",
                mode="offline_ulog", fail_motor_1based=1, t_fail_hint=1435.622,
                t0=1434.0, t1=1438.0, expect_fault=True, is_baseline=True,
            )
            with open(batch_json, "w") as f:
                json.dump({"runs": [m85, m67]}, f, indent=2, allow_nan=False)
            plot_batch_summary(batch_json, batch_png)
        with PilImage.open(batch_png) as im:
            arr = np.asarray(im.convert("RGB"))
        bh, bw, _ = arr.shape
        g_std = float(arr.std())
        cell_stds: List[float] = []
        for r in range(4):
            y0, y1 = int((0.08 + r * 0.22) * bh), int((0.26 + r * 0.22) * bh)
            for c_i in range(2):
                x0, x1 = (int(0.06 * bw), int(0.47 * bw)) if c_i == 0 else (int(0.54 * bw), int(0.95 * bw))
                cell_stds.append(float(arr[y0:y1, x0:x1].std()))
        passed = bw >= 1400 and bh >= 1200 and g_std > 15.0 and all(v > 8.0 for v in cell_stds)
        detail = f"shape=({bw},{bh}), global_std={g_std:.1f}, cell_stds={[round(v, 1) for v in cell_stds]}"
    elif chk == "probe_sim_gz_fail":
        pjson = os.path.join(ROOT, "PX4-Autopilot/build/px4_sitl_default/parameters.json")
        px4_bin = os.path.join(ROOT, "PX4-Autopilot/build/px4_sitl_default/bin/px4")
        req = {"SIM_GZ_FAIL_MOT", "SIM_GZ_FAIL_LVL", "SIM_GZ_FAIL_TAU", "SIM_GZ_FAIL_TEL"}
        found_p: set = set()
        if os.path.isfile(pjson):
            with open(pjson) as f:
                pdata = json.load(f)
            for item in pdata.get("parameters", []):
                if item.get("name") in req:
                    found_p.add(item["name"])
        bin_has = False
        if os.path.isfile(px4_bin):
            with open(px4_bin, "rb") as bf:
                bin_has = b"SIM_GZ_FAIL_MOT" in bf.read()
        passed = (found_p == req) and bin_has
        detail = f"found={sorted(found_p)}, missing={sorted(req - found_p)}, bin_has_symbol={bin_has}"
    elif chk in ("probe_ft_3mot_en", "kakute_fw_size", "export_patch_exists", "export_px4_exists",
                 "topic_doc_exists", "journal_entry_exists"):
        if chk == "probe_ft_3mot_en":
            pjson = os.path.join(ROOT, "PX4-Autopilot/build/px4_sitl_default/parameters.json")
            names = set()
            if os.path.isfile(pjson):
                with open(pjson) as f:
                    names = {item.get("name") for item in json.load(f).get("parameters", [])}
            has_en = "FT_3MOT_EN" in names
            opt = [p for p in ("FT_3MOT_CUT_H", "FT_3MOT_CUT_VZ") if p in names]
            passed = has_en
            detail = f"FT_3MOT_EN={has_en}, optional_cut_params={opt}"
        elif chk == "kakute_fw_size":
            bin_p = os.path.join(ROOT, "PX4-Autopilot/build/holybro_kakuteh7_default/holybro_kakuteh7_default.bin")
            px4_p = os.path.join(ROOT, "PX4-Autopilot/build/holybro_kakuteh7_default/holybro_kakuteh7_default.px4")
            pjson = os.path.join(ROOT, "PX4-Autopilot/build/holybro_kakuteh7_default/parameters.json")
            names = set()
            if os.path.isfile(pjson):
                with open(pjson) as f:
                    names = {item.get("name") for item in json.load(f).get("parameters", [])}
            bin_sz = os.path.getsize(bin_p) if os.path.isfile(bin_p) else -1
            passed = (0 < bin_sz <= 1703936) and os.path.isfile(px4_p) and ("FT_3MOT_EN" in names)
            detail = f"bin_size={bin_sz}, px4_exists={os.path.isfile(px4_p)}, FT_3MOT_EN={'FT_3MOT_EN' in names}"
        elif chk == "export_patch_exists":
            fw_dir = os.path.join(ROOT, "real/firmware/px4_kakuteh7")
            matches: List[str] = []
            if os.path.isdir(fw_dir):
                for f in os.listdir(fw_dir):
                    if f.endswith(".patch") and ("3mot" in f.lower()):
                        fp = os.path.join(fw_dir, f)
                        with open(fp, errors="ignore") as pf:
                            if "FT_3MOT_EN" in pf.read():
                                matches.append(f)
            passed = len(matches) > 0
            detail = f"matching_3mot_patches={matches}"
        elif chk == "export_px4_exists":
            fw_dir = os.path.join(ROOT, "real/firmware/px4_kakuteh7")
            matches = [
                f for f in (os.listdir(fw_dir) if os.path.isdir(fw_dir) else [])
                if f.endswith(".px4") and os.path.getsize(os.path.join(fw_dir, f)) > 100_000
            ]
            passed = len(matches) > 0
            detail = f"px4_images={matches}"
        elif chk == "topic_doc_exists":
            docs_dir = os.path.join(ROOT, "docs")
            matches = []
            if os.path.isdir(docs_dir):
                for f in sorted(os.listdir(docs_dir)):
                    if f.endswith(".md") and f != "README.md":
                        fp = os.path.join(docs_dir, f)
                        if os.path.isfile(fp) and os.path.getsize(fp) >= 500:
                            with open(fp, errors="ignore") as df:
                                txt = df.read()
                            if "FT_3MOT_EN" in txt and ("3-motor" in txt.lower() or "3mot" in f.lower() or "3-motor" in f.lower()):
                                matches.append(f)
            passed = len(matches) > 0
            detail = f"matching_topic_docs={matches}"
        elif chk == "journal_entry_exists":
            jdir = os.path.join(ROOT, "docs/journal")
            matches = []
            if os.path.isdir(jdir):
                for f in sorted(os.listdir(jdir)):
                    if f.endswith(".md"):
                        fp = os.path.join(jdir, f)
                        if os.path.isfile(fp) and os.path.getsize(fp) >= 500:
                            with open(fp, errors="ignore") as jf:
                                txt = jf.read()
                            if "FT_3MOT_EN" in txt and "3-motor" in txt.lower():
                                matches.append(f)
            passed = len(matches) > 0
            detail = f"matching_journal_entries={matches}"

        if not passed:
            return {
                "case_id": case.case_id,
                "tier": case.tier,
                "feature": case.feature,
                "mode": case.mode,
                "firmware_mode": "host",
                "status": "PRE_M3_PARAM_MISSING",
                "passed": False,
                "detail": detail,
                "false_positives": 0,
                "res_false_positives": 0,
                "failure_reasons": [f"PRE_M3_PARAM_MISSING: pending M3/M5 artifact for {chk} ({detail})"],
            }

    return {
        "case_id": case.case_id,
        "tier": case.tier,
        "feature": case.feature,
        "mode": case.mode,
        "firmware_mode": "host",
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "detail": detail,
        "false_positives": 0,
        "res_false_positives": 0,
        "failure_reasons": [] if passed else [f"{chk} failed: {detail}"],
    }


def write_batch_outputs(runs: List[Dict[str, Any]], out_dir: str) -> str:
    _assert_not_in_main_repo(out_dir, "out_dir")
    os.makedirs(out_dir, exist_ok=True)
    n_pass = sum(1 for r in runs if r.get("passed"))
    n_pre_m3 = sum(1 for r in runs if r.get("status") == "PRE_M3_PARAM_MISSING")
    summary = {
        "total": len(runs),
        "passed": n_pass,
        "failed": len(runs) - n_pass - n_pre_m3,
        "pre_m3_pending": n_pre_m3,
        "runs": runs,
    }
    json_path = os.path.join(out_dir, "summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    md_path = os.path.join(out_dir, "report.md")
    lines = [
        "# 3-Motor Emergency Landing Test Report",
        "",
        f"- Total: `{summary['total']}` | Passed: `{summary['passed']}` | Failed: `{summary['failed']}` | Pre-M3 Pending: `{summary['pre_m3_pending']}`",
        "",
        "| Case ID | Tier | Mode | Status | Det (ms) | Res Det (ms) | Cut/Disarm (ms) | Cut Alt (m) | Final Tilt (deg) | Vz (m/s) | XY Drift (m) | FP |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        det = r.get("detection_latency_ms")
        rdet = r.get("res_detect_latency_ms")
        dis = r.get("cut_to_touchdown_ms") if _is_finite_num(r.get("cut_to_touchdown_ms")) else r.get("disarm_latency_ms")
        calt = r.get("cut_alt_m")
        tilt = r.get("final_tilt_deg")
        vz = r.get("touchdown_vz_mps")
        xyd = r.get("xy_drift_m")
        fp = r.get("false_positives", 0) + r.get("res_false_positives", 0)
        lines.append(
            f"| {r.get('case_id')} | {r.get('tier')} | {r.get('mode')} | {r.get('status')} | "
            f"{f'{det:.1f}' if _is_finite_num(det) else '-'} | "
            f"{f'{rdet:.1f}' if _is_finite_num(rdet) else '-'} | "
            f"{f'{dis:.1f}' if _is_finite_num(dis) else '-'} | "
            f"{f'{calt:.2f}' if _is_finite_num(calt) else '-'} | "
            f"{f'{tilt:.1f}' if _is_finite_num(tilt) else '-'} | "
            f"{f'{vz:.2f}' if _is_finite_num(vz) else '-'} | "
            f"{f'{xyd:.2f}' if _is_finite_num(xyd) else '-'} | {fp} |"
        )
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return json_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", action="append", default=None, help="Filter tier (tier1, tier2, tier3, tier4, tier4_legacy, all)")
    ap.add_argument("--case", action="append", default=None, help="Specific case_id(s) to run")
    ap.add_argument("--list", action="store_true", help="List matching test cases")
    ap.add_argument("--dry-run", action="store_true", help="Print exact command/param/wrench plan without running SITL")
    ap.add_argument("--offline-only", action="store_true", help="Run only offline_ulog & host_check cases")
    ap.add_argument("--offline-ulog", default=None, help="Score and plot a single ULog spec (path[@t0,t1])")
    ap.add_argument("--t-fail", type=float, default=None, help="Failure time hint for --offline-ulog")
    ap.add_argument("--fail-motor", type=int, default=0, help="Failed motor 1..4 for --offline-ulog")
    ap.add_argument("--unit-test", action="store_true", help="Run E2E harness unit tests")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "logs/3motor_land/latest"), help="Output directory")
    ap.add_argument("--allow-pre-m3-fallback", action="store_true", help="Allow MAV_CMD_INJECT_FAILURE fallback on pre-M3")
    ap.add_argument("--world", default=None, help="Override Gazebo world (e.g. indoor, indoor_1k)")
    ap.add_argument("--no-observer-cam", action="store_true", help="Disable spawned third-person Gazebo camera")
    ap.add_argument("--run-live-case", default=None, help="Internal: execute one live SITL case (PX4 already booted)")
    ap.add_argument("--score-case", default=None, help="Internal: score a completed SITL ULog for case_id")
    ap.add_argument("--record-live-failure", default=None, help="Internal: record FAIL summary for crashed/empty live case")
    ap.add_argument("--flight-rc", type=int, default=1, help="Exit code from live runner for --record-live-failure")
    ap.add_argument("--reason", default=None, help="Failure reason string for --record-live-failure")
    ap.add_argument("--ulog", default=None, help="Completed .ulg path for --score-case or --record-live-failure")
    ap.add_argument("--mav-url", default="udpin:0.0.0.0:14540", help="MAVLink URL")
    ap.add_argument("--instance", type=int, default=0, help="PX4 instance id")
    ap.add_argument("--print-logger-topics", action="store_true", help="Print custom logger_topics.txt to stdout")
    ap.add_argument("--print-live-case-ids", action="store_true", help="Print matching SITL case_ids one per line (dependency-ordered)")
    ap.add_argument("--print-case-world", default=None, help="Print Gazebo world name for a specific case_id")
    ap.add_argument("--merge-summaries", action="store_true", help="Merge per-case summary.json files in --out-dir")
    args = ap.parse_args()

    if args.print_logger_topics:
        sys.stdout.write(build_logger_topics_text())
        return 0

    all_cases = build_catalog()

    if args.print_case_world:
        match = [c for c in all_cases if c.case_id == args.print_case_world]
        if not match:
            raise SystemExit(f"Unknown case_id: {args.print_case_world}")
        print(match[0].world)
        return 0

    if args.record_live_failure:
        _assert_not_in_main_repo(args.out_dir, "--out-dir")
        match = [c for c in all_cases if c.case_id == args.record_live_failure]
        c = match[0] if match else None
        case_dir = os.path.join(args.out_dir, args.record_live_failure)
        os.makedirs(case_dir, exist_ok=True)
        reason = args.reason or f"live SITL runner exited with rc={args.flight_rc}"
        fail_summary: Dict[str, Any] = {
            "case_id": args.record_live_failure,
            "tier": c.tier if c else "unknown",
            "feature": c.feature if c else "unknown",
            "mode": c.mode if c else "sitl",
            "ulog_path": args.ulog,
            "firmware_mode": "unknown",
            "status": "FAIL",
            "passed": False,
            "false_positives": 0,
            "res_false_positives": 0,
            "failure_reasons": [reason],
        }
        with open(os.path.join(case_dir, "summary.json"), "w") as f:
            json.dump(fail_summary, f, indent=2, allow_nan=False)
        print(f"[{args.record_live_failure}] FAIL recorded: {reason}")
        return 1

    if args.merge_summaries:
        _assert_not_in_main_repo(args.out_dir, "--out-dir")
        runs: List[Dict[str, Any]] = []
        if os.path.isdir(args.out_dir):
            for entry in sorted(os.listdir(args.out_dir)):
                sp = os.path.join(args.out_dir, entry, "summary.json")
                if os.path.isfile(sp):
                    with open(sp) as f:
                        runs.append(json.load(f))
        summary_json = write_batch_outputs(runs, args.out_dir)
        if runs:
            plot_batch_summary(summary_json, os.path.join(args.out_dir, "batch_summary.png"))
        n_fail = sum(1 for r in runs if not r.get("passed") and r.get("status") != "PRE_M3_PARAM_MISSING")
        print(f"[merge] merged {len(runs)} run summaries (failed={n_fail}) -> {summary_json}")
        return 1 if n_fail > 0 else 0

    if args.unit_test:
        suite = unittest.defaultTestLoader.discover(
            start_dir=os.path.join(SCRIPTS_DIR, "e2e_3motor"),
            pattern="test_*_unit.py",
        )
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    tiers: Optional[List[str]] = None
    if args.tier:
        tiers = [t.strip() for item in args.tier for t in item.split(",") if t.strip()]
    case_ids: Optional[List[str]] = None
    if args.case:
        case_ids = [c.strip() for item in args.case for c in item.split(",") if c.strip()]

    selected = filter_cases(all_cases, tiers=tiers, case_ids=case_ids, offline_only=args.offline_only)

    if args.print_live_case_ids:
        for c in expand_sitl_dependencies(selected, all_cases):
            print(c.case_id)
        return 0

    if args.list:
        for c in selected:
            print(f"{c.case_id:24s} | {c.tier:12s} | {c.feature:3s} | {c.mode:12s} | {c.description}")
        print(f"Total: {len(selected)} cases")
        return 0

    if args.dry_run:
        for c in selected:
            print(format_dry_run_plan(c, world_override=args.world))
            print()
        print(f"Dry-run plan complete: {len(selected)} cases (0 SITL processes launched)")
        return 0

    if args.offline_ulog:
        _assert_not_in_main_repo(args.out_dir, "--out-dir")
        spec = _resolve_ulog_spec(args.offline_ulog)
        path, t0, t1 = parse_ulog_spec(spec)
        os.makedirs(args.out_dir, exist_ok=True)
        m = extract_ulog_metrics(
            path,
            case_id=os.path.basename(path),
            tier="offline",
            feature="F4",
            mode="offline_ulog",
            fail_motor_1based=args.fail_motor,
            t_fail_hint=args.t_fail,
            t0=t0,
            t1=t1,
            expect_fault=(args.fail_motor > 0 or args.t_fail is not None),
            is_baseline=(args.fail_motor > 0),
        )
        base_spec = LOG67_BASELINE_SPEC if ("log67" not in os.path.basename(path) and os.path.exists(LOG67_BASELINE_SPEC.split("@")[0])) else None
        png_out = os.path.join(args.out_dir, f"{os.path.splitext(os.path.basename(path))[0]}_diag.png")
        plot_single_diag(
            spec,
            png_out,
            t_fail_hint=args.t_fail,
            fail_motor=args.fail_motor,
            baseline_log67_spec=base_spec,
            metrics_override=m,
        )
        summary_p = write_batch_outputs([m], args.out_dir)
        print(f"[offline-ulog] status={m['status']} res_lat_ms={m.get('res_detect_latency_ms')} fp={m.get('res_false_positives')} png={png_out} summary={summary_p}")
        return 0 if m["passed"] else 1

    if args.run_live_case:
        _assert_not_in_main_repo(args.out_dir, "--out-dir")
        match = [c for c in all_cases if c.case_id == args.run_live_case]
        if not match:
            raise SystemExit(f"Unknown case_id: {args.run_live_case}")
        c = match[0]
        res = run_sitl_case(
            c,
            out_dir=args.out_dir,
            mav_url=args.mav_url,
            instance=args.instance,
            world=args.world,
            allow_pre_m3_fallback=args.allow_pre_m3_fallback,
            spawn_observer_cam=not args.no_observer_cam,
        )
        case_dir = os.path.join(args.out_dir, c.case_id)
        os.makedirs(case_dir, exist_ok=True)
        with open(os.path.join(case_dir, "run_meta.json"), "w") as f:
            json.dump(res, f, indent=2, allow_nan=False)
        if res.get("status") == "PRE_M3_PARAM_MISSING":
            with open(os.path.join(case_dir, "summary.json"), "w") as f:
                json.dump(res, f, indent=2, allow_nan=False)
            print(f"[{c.case_id}] PRE_M3_PARAM_MISSING: {res.get('missing_params')}")
            gc.collect()
            return 2
        gc.collect()
        return 0

    if args.score_case:
        _assert_not_in_main_repo(args.out_dir, "--out-dir")
        match = [c for c in all_cases if c.case_id == args.score_case]
        if not match:
            raise SystemExit(f"Unknown case_id: {args.score_case}")
        c = match[0]
        case_dir = os.path.join(args.out_dir, c.case_id)
        os.makedirs(case_dir, exist_ok=True)
        meta_path = os.path.join(case_dir, "run_meta.json")
        meta: Dict[str, Any] = {}
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
        base_m: Optional[Dict[str, Any]] = None
        if c.pair_baseline_id:
            bp = os.path.join(args.out_dir, c.pair_baseline_id, "summary.json")
            base_m = {}
            if os.path.exists(bp):
                with open(bp) as f:
                    base_m = json.load(f)
        m = extract_ulog_metrics(
            args.ulog,
            case_id=c.case_id,
            tier=c.tier,
            feature=c.feature,
            mode="sitl",
            fail_motor_1based=c.fail_motor,
            t_fail_hint=meta.get("t_fail_hint"),
            expect_fault=c.expect_fault,
            is_baseline=c.is_baseline,
            max_detect_ms=c.max_detect_ms,
            max_phys_detect_ms=c.max_phys_detect_ms,
            max_disarm_ms=c.max_disarm_ms,
            max_final_tilt_deg=c.max_final_tilt_deg,
            max_spin_tilt_deg=c.max_spin_tilt_deg,
            max_touchdown_vz_mps=c.max_touchdown_vz_mps,
            max_xy_drift_m=c.max_xy_drift_m,
            max_cut_alt_m=c.max_cut_alt_m,
            max_cut_vz_mps=c.max_cut_vz_mps,
            baseline_metrics=base_m,
        )
        with open(os.path.join(case_dir, "summary.json"), "w") as f:
            json.dump(m, f, indent=2, allow_nan=False)
        png_out = os.path.join(case_dir, f"{c.case_id}_diag.png")
        plot_single_diag(
            args.ulog,
            png_out,
            t_fail_hint=m.get("t_fail_s"),
            fail_motor=c.fail_motor,
            baseline_log67_spec=LOG67_BASELINE_SPEC if c.fail_motor > 0 else None,
            snapshots=meta.get("snapshots"),
            title=f"{c.case_id}: {c.description}",
            metrics_override=m,
        )
        print(f"[{c.case_id}] status={m['status']} reasons={m['failure_reasons']} png={png_out}")
        return 0 if m["passed"] else 1

    # Default / --offline-only batch execution of offline_ulog and host_check cases
    _assert_not_in_main_repo(args.out_dir, "--out-dir")
    runs: List[Dict[str, Any]] = []
    for c in selected:
        case_dir = os.path.join(args.out_dir, c.case_id)
        os.makedirs(case_dir, exist_ok=True)
        if c.mode == "host_check":
            m = run_host_check(c, args.out_dir)
        elif c.mode == "offline_ulog":
            spec = _resolve_ulog_spec(c.ulog_spec or "")
            path, t0, t1 = parse_ulog_spec(spec)
            m = extract_ulog_metrics(
                path,
                case_id=c.case_id,
                tier=c.tier,
                feature=c.feature,
                mode="offline_ulog",
                fail_motor_1based=c.fail_motor,
                t_fail_hint=c.t_fail_hint,
                t0=t0,
                t1=t1,
                expect_fault=c.expect_fault,
                is_baseline=c.is_baseline,
                max_detect_ms=c.max_detect_ms,
                max_phys_detect_ms=c.max_phys_detect_ms,
                max_disarm_ms=c.max_disarm_ms,
                max_final_tilt_deg=c.max_final_tilt_deg,
                max_spin_tilt_deg=c.max_spin_tilt_deg,
                max_touchdown_vz_mps=c.max_touchdown_vz_mps,
                max_xy_drift_m=c.max_xy_drift_m,
                max_cut_alt_m=c.max_cut_alt_m,
                max_cut_vz_mps=c.max_cut_vz_mps,
            )
            png_out = os.path.join(case_dir, f"{c.case_id}_diag.png")
            base_spec = LOG67_BASELINE_SPEC if (c.fail_motor > 0 and "log67" not in c.case_id.lower()) else None
            plot_single_diag(
                spec,
                png_out,
                t_fail_hint=c.t_fail_hint,
                fail_motor=c.fail_motor,
                baseline_log67_spec=base_spec,
                title=f"{c.case_id}: {c.description}",
                metrics_override=m,
            )
        else:
            continue
        with open(os.path.join(case_dir, "summary.json"), "w") as f:
            json.dump(m, f, indent=2, allow_nan=False)
        runs.append(m)

    summary_json = write_batch_outputs(runs, args.out_dir)
    if runs:
        plot_batch_summary(summary_json, os.path.join(args.out_dir, "batch_summary.png"))
    n_fail = sum(1 for r in runs if not r.get("passed") and r.get("status") != "PRE_M3_PARAM_MISSING")
    print(f"[batch] complete: {len(runs)} runs (failed={n_fail}) -> {summary_json}")
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
