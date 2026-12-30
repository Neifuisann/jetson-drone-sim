#!/usr/bin/env python3
"""Opaque-box Tiers 1-4 test catalog and dry-run plan generator for 3-motor emergency landing."""
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

MASS_KG_SITL = 3.0973
MASS_KG_REAL = 3.087


@dataclass
class TestCase:
    case_id: str
    tier: str               # tier1 | tier2 | tier3 | tier4 | tier4_legacy
    feature: str            # F1..F10
    mode: str               # sitl | offline_ulog | host_check
    description: str
    world: str = "indoor"
    target_alt_m: float = 1.8
    seed: int = 1
    ft_3mot_en: int = 1
    fail_motor: int = 0     # 0=none, 1..4=M1..M4
    fail_lvl: float = 0.0   # 0.0=100% loss, 0.2=20% remaining thrust
    fail_tau: float = 0.175
    flight_profile: str = "hover"  # hover | move | yaw_turn | aggressive_healthy | none
    move_speed_mps: float = 0.0
    yaw_rate_dps: float = 0.0
    wind_accel_mps2: float = 0.0
    wind_dir_deg: float = 90.0
    slew_rates: Optional[List[float]] = None  # [R0, R1, R2, R3] or None
    extra_params: Dict[str, float] = field(default_factory=dict)
    expect_fault: bool = True
    is_baseline: bool = False
    pair_baseline_id: Optional[str] = None
    ulog_spec: Optional[str] = None
    t_fail_hint: Optional[float] = None
    host_check_name: Optional[str] = None
    max_detect_ms: float = 120.0
    max_phys_detect_ms: Optional[float] = None
    max_disarm_ms: float = 30.0
    max_final_tilt_deg: float = 20.0
    max_spin_tilt_deg: float = 30.0
    max_touchdown_vz_mps: float = 1.2
    max_xy_drift_m: Optional[float] = 3.0
    max_cut_alt_m: float = 0.30
    max_cut_vz_mps: float = 1.1
    requires_m3: bool = True

    def wind_force_n(self, mass_kg: float = MASS_KG_SITL) -> float:
        return self.wind_accel_mps2 * mass_kg

    def to_dict(self) -> dict:
        d = asdict(self)
        d["wind_force_n"] = round(self.wind_force_n(), 3)
        return d


def build_catalog() -> List[TestCase]:
    cases: List[TestCase] = []

    # =========================================================================
    # TIER 1: Isolated Happy-Path Smoke (>= 5 cases per feature F1..F10 = 50)
    # =========================================================================
    # F1: Worktree & PX4 isolation (5)
    f1_checks = [
        ("T1_F1_01", "main_repo_clean", "Verify /home/neifui/Desktop/jetson has zero 3-motor/M4 modifications"),
        ("T1_F1_02", "worktree_symlinks", "Verify /home/neifui/Desktop/jetson_wt_3motor branch & >=18 sim symlinks valid"),
        ("T1_F1_03", "isolated_env_vars", "Verify isolated defaults ROS_DOMAIN_ID=44, GZ_PARTITION=px4_3mot, UXRCE_PORT=8894"),
        ("T1_F1_04", "ros_strip_hygiene", "Verify ROS paths stripped cleanly before PX4/MicroXRCEAgent launch"),
        ("T1_F1_05", "single_sitl_ram_guard", "Verify global 1-SITL-at-a-time guard refuses launch if gz/px4 already active"),
    ]
    for cid, chk, desc in f1_checks:
        cases.append(TestCase(cid, "tier1", "F1", "host_check", desc, host_check_name=chk, expect_fault=False, requires_m3=False))

    # F2: Real ULog System ID (5)
    cases.extend([
        TestCase("T1_F2_01", "tier1", "F2", "offline_ulog", "Extract HTE (~0.454) & yaw trim (-0.056) from log85",
                 ulog_spec="data_bench/fclog/log85_20000101_070920.ulg", expect_fault=False, requires_m3=False),
        TestCase("T1_F2_02", "tier1", "F2", "offline_ulog", "Extract HTE (~0.436) & clean noise floor from log86 [140.7, 351.55 s]",
                 ulog_spec="data_bench/fclog/log86_20000101_070604.ulg@140.7,351.55", expect_fault=False, requires_m3=False),
        TestCase("T1_F2_03", "tier1", "F2", "offline_ulog", "Identify log86 Motor-1 thrust loss at 351.65 s",
                 ulog_spec="data_bench/fclog/log86_20000101_070604.ulg@350.0,354.0", fail_motor=1, t_fail_hint=351.65,
                 is_baseline=True, requires_m3=False),
        TestCase("T1_F2_04", "tier1", "F2", "offline_ulog", "Extract log67 Motor-1 failure signature at 1435.622 s",
                 ulog_spec="data_bench/fclog/log67_flight.ulg@1434.0,1438.0", fail_motor=1, t_fail_hint=1435.622,
                 is_baseline=True, requires_m3=False),
        TestCase("T1_F2_05", "tier1", "F2", "offline_ulog", "Verify log82 clean [39.75, 306.40 s] & Motor-1 event 306.46 s schema",
                 ulog_spec="data_bench/fclog/log82_20000101_070514.ulg@306.0,308.0", fail_motor=1, t_fail_hint=306.46,
                 is_baseline=True, requires_m3=False),
    ])

    # F3: Gazebo t810_loaded_full calibration & log67 baseline (5)
    cases.extend([
        TestCase("T1_F3_01", "tier1", "F3", "host_check", "Verify t810_loaded_full SDF mass (3.097 kg) & inertia (0.0370,0.0328,0.0551)",
                 host_check_name="t810_sdf_params", expect_fault=False, requires_m3=False),
        TestCase("T1_F3_02", "tier1", "F3", "sitl", "Clean 1.8 m hover with FT_3MOT_EN=0 and no fault",
                 target_alt_m=1.8, ft_3mot_en=0, fail_motor=0, expect_fault=False, requires_m3=False),
        TestCase("T1_F3_03", "tier1", "F3", "sitl", "Unpatched M1 kill at 1.8 m reproduces rapid crash / flip baseline",
                 target_alt_m=1.8, ft_3mot_en=0, fail_motor=1, is_baseline=True, requires_m3=False),
        TestCase("T1_F3_04", "tier1", "F3", "sitl", "Unpatched M1 kill at 1.05 m (log67 twin) reproduces ~3.4 m/s crash + flip",
                 target_alt_m=1.05, ft_3mot_en=0, fail_motor=1, is_baseline=True, requires_m3=False),
        TestCase("T1_F3_05", "tier1", "F3", "host_check", "Verify baseline log67 diagnostic PNG plots cleanly without NaN panels",
                 host_check_name="baseline_png_check", expect_fault=False, requires_m3=False),
    ])

    # F4: Sensorless motor-failure detector & offline replay (5)
    cases.extend([
        TestCase("T1_F4_01", "tier1", "F4", "offline_ulog", "Offline replay on healthy log85 -> 0 FP",
                 ulog_spec="data_bench/fclog/log85_20000101_070920.ulg", expect_fault=False, requires_m3=False),
        TestCase("T1_F4_02", "tier1", "F4", "offline_ulog", "Offline replay on log86 [140.7, 351.55 s] -> 0 FP",
                 ulog_spec="data_bench/fclog/log86_20000101_070604.ulg@140.7,351.55", expect_fault=False, requires_m3=False),
        TestCase("T1_F4_03", "tier1", "F4", "offline_ulog", "Offline replay on log67@1435.622 -> M1 detected <= 120 ms",
                 ulog_spec="data_bench/fclog/log67_flight.ulg@1434.0,1438.0", fail_motor=1, t_fail_hint=1435.622,
                 is_baseline=True, requires_m3=False),
        TestCase("T1_F4_04", "tier1", "F4", "offline_ulog", "Offline replay on log82 clean [39.75, 306.40 s] -> 0 FP",
                 ulog_spec="data_bench/fclog/log82_20000101_070514.ulg@39.75,306.40", expect_fault=False, requires_m3=False),
        TestCase("T1_F4_05", "tier1", "F4", "sitl", "SITL silent M1 kill (SIM_GZ_FAIL_MOT=1, FT_3MOT_EN=1) at 1.8 m -> fd_motor=1 <= 120 ms",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1),
    ])

    # F5: Gated PX4 3-motor FTC allocation & attitude/rate control (5)
    for idx, mot in enumerate((1, 2, 3, 4), start=1):
        cases.append(TestCase(
            f"T1_F5_0{idx}", "tier1", "F5", "sitl",
            f"M{mot} kill at 1.8 m (FT_3MOT_EN=1) -> control[{mot-1}]=NaN, upright landing < 20 deg, drift < 3.0 m",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=mot,
        ))
    cases.append(TestCase(
        "T1_F5_05", "tier1", "F5", "sitl",
        "Healthy 4-motor hover at 1.8 m with FT_3MOT_EN=1 -> 0 FP, 0 yaw spin regression",
        target_alt_m=1.8, ft_3mot_en=1, fail_motor=0, expect_fault=False,
    ))

    # F6: Low-alt braking descent, EKF2 spin guard & proactive near-ground cut (5)
    cases.extend([
        TestCase("T1_F6_01", "tier1", "F6", "sitl", "4.0 m ceiling M1 kill: vertical braking vz < 1.2 m/s, drift < 3.0 m, upright",
                 target_alt_m=4.0, ft_3mot_en=1, fail_motor=1),
        TestCase("T1_F6_02", "tier1", "F6", "sitl", "4.0 m ceiling M3 kill: low-spin EKF2 stability (0 resets, tilt < 30 deg, drift < 3.0 m)",
                 target_alt_m=4.0, ft_3mot_en=1, fail_motor=3),
        TestCase("T1_F6_03", "tier1", "F6", "sitl", "1.8 m M2 kill: proactive cut (<=0.30 m, <=1.1 m/s) or <30 ms disarm, 0 ground spin",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=2),
        TestCase("T1_F6_04", "tier1", "F6", "sitl", "4.0 m M4 kill with rangefinder tracking (EKF2_RNG_A_HMAX=12.0)",
                 target_alt_m=4.0, ft_3mot_en=1, fail_motor=4, extra_params={"EKF2_RNG_A_HMAX": 12.0}),
        TestCase("T1_F6_05", "tier1", "F6", "sitl", "ApplyLinkWrench 1.5 m/s^2 (4.646 N) gust during 1.8 m M1 3-motor descent (< 3.0 m drift)",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, wind_accel_mps2=1.5, wind_dir_deg=90.0),
    ])

    # F7: Firmware builds & param probing (5)
    f7_checks = [
        ("T1_F7_01", "sitl_binary_exists", "Verify px4_sitl_default binary & px4-param tool exist", False),
        ("T1_F7_02", "kakute_fw_size", "Verify holybro_kakuteh7_default .px4/.bin (with FT_3MOT_EN) <= 1,703,936 B", True),
        ("T1_F7_03", "probe_ft_3mot_en", "Verify FT_3MOT_EN parameter registered in SITL", True),
        ("T1_F7_04", "probe_sim_gz_fail", "Verify SIM_GZ_FAIL_MOT/LVL/TAU/TEL parameters registered in SITL", False),
        ("T1_F7_05", "pre_m3_guard_check", "Verify pre-M3 probe returns explicit PRE_M3_PARAM_MISSING without fallback", False),
    ]
    for cid, chk, desc, req_m3 in f7_checks:
        cases.append(TestCase(cid, "tier1", "F7", "host_check", desc, host_check_name=chk,
                              expect_fault=False, requires_m3=req_m3))

    # F8: E2E Harness & Plotter (5)
    f8_checks = [
        ("T1_F8_01", "catalog_list_dryrun", "Verify --list and --dry-run enumerate Tiers 1-4 without SITL launch"),
        ("T1_F8_02", "summary_schema_check", "Verify summary.json schema & strict non-NaN validation on real/mock logs"),
        ("T1_F8_03", "logger_topics_linelen", "Verify custom logger_topics.txt lines are all < 75 chars at 0 0 rate"),
        ("T1_F8_04", "partition_cleanup_check", "Verify partition-scoped cleanup logic targets only GZ_PARTITION=px4_3mot"),
        ("T1_F8_05", "snapshot_montage_check", "Verify decode_gz_image & Gazebo camera snapshot montage Panel 8 rendering"),
    ]
    for cid, chk, desc in f8_checks:
        cases.append(TestCase(cid, "tier1", "F8", "host_check", desc, host_check_name=chk,
                              expect_fault=False, requires_m3=False))

    # F9: Visual Loop & Hardening (5)
    f9_checks = [
        ("T1_F9_01", "png_panels_1_to_4", "Verify PNG Panels 1-4 (motors, residual, tilt gates, angular rates + MB ref)"),
        ("T1_F9_02", "png_panels_5_to_7", "Verify PNG Panels 5-7 (alt/vz + cut marker, XY 3.0m circle, impact g + disarm)"),
        ("T1_F9_03", "png_panel_8_montage", "Verify PNG Panel 8 Gazebo camera snapshot montage layout"),
        ("T1_F9_04", "png_batch_summary", "Verify 4x2 batch-summary comparison PNG renders cleanly across runs"),
        ("T1_F9_05", "png_no_nan_clipping", "Verify zero text clipping, legible labels/units, and non-NaN JSON/PNG bounds"),
    ]
    for cid, chk, desc in f9_checks:
        cases.append(TestCase(cid, "tier1", "F9", "host_check", desc, host_check_name=chk,
                              expect_fault=False, requires_m3=False))

    # F10: Packaging, Docs & Main-Repo Audit (5)
    f10_checks = [
        ("T1_F10_01", "export_patch_exists", "Verify exported 3-motor PX4 .patch (with FT_3MOT_EN) exists under real/firmware/px4_kakuteh7/", True),
        ("T1_F10_02", "export_px4_exists", "Verify exported Kakute H7 .px4 binary exists under real/firmware/px4_kakuteh7/", True),
        ("T1_F10_03", "topic_doc_exists", "Verify 3-motor landing topic doc (with FT_3MOT_EN) exists under worktree docs/", True),
        ("T1_F10_04", "journal_entry_exists", "Verify dated experiment journal entry (with FT_3MOT_EN) exists under worktree docs/journal/", True),
        ("T1_F10_05", "main_repo_untouched", "Verify /home/neifui/Desktop/jetson git status & tree contain zero 3-motor artifacts", False),
    ]
    for cid, chk, desc, req_m3 in f10_checks:
        cases.append(TestCase(cid, "tier1", "F10", "host_check", desc, host_check_name=chk,
                              expect_fault=False, requires_m3=req_m3))

    # =========================================================================
    # TIER 2: Boundary & Corner Cases (28 cases across ALT, PARTIAL, SLEW, PAR, REAL)
    # =========================================================================
    # T2-ALT (7): 1.05 m paired baseline + 1.5 m / 2.0 m primary bounds + 4.0 m EKF2_RNG_A_HMAX=5.0 boundary
    for mot in (1, 2, 3, 4):
        cases.append(TestCase(
            f"T2_ALT_0{mot}", "tier2", "F6", "sitl",
            f"1.05 m ultra-low hover (log67 twin) M{mot} kill vs T4_BASE_M{mot}_1p05m -> 0 flips, final_tilt < 20 deg, drift < 3.0 m",
            target_alt_m=1.05, ft_3mot_en=1, fail_motor=mot,
            pair_baseline_id=f"T4_BASE_M{mot}_1p05m",
        ))
    cases.extend([
        TestCase("T2_ALT_05", "tier2", "F6", "sitl",
                 "1.5 m lower primary envelope M1 kill -> vz < 1.2 m/s, drift < 3.0 m, proactive cut",
                 target_alt_m=1.5, ft_3mot_en=1, fail_motor=1),
        TestCase("T2_ALT_06", "tier2", "F6", "sitl",
                 "2.0 m upper primary envelope M3 kill -> vz < 1.2 m/s, drift < 3.0 m, proactive cut",
                 target_alt_m=2.0, ft_3mot_en=1, fail_motor=3),
        TestCase("T2_ALT_07", "tier2", "F6", "sitl",
                 "4.0 m ceiling at default EKF2_RNG_A_HMAX=5.0 boundary (rangefinder re-acquisition during descent)",
                 target_alt_m=4.0, ft_3mot_en=1, fail_motor=1, extra_params={"EKF2_RNG_A_HMAX": 5.0}),
    ])

    # T2-PARTIAL (6)
    cases.extend([
        TestCase("T2_PART_01", "tier2", "F6", "sitl", "20% partial thrust (SIM_GZ_FAIL_LVL=0.20) on M1 at 1.8 m",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, fail_lvl=0.20,
                 max_detect_ms=180.0, max_phys_detect_ms=120.0),
        TestCase("T2_PART_02", "tier2", "F6", "sitl", "20% partial thrust (SIM_GZ_FAIL_LVL=0.20) on M3 (CW) at 1.8 m",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=3, fail_lvl=0.20,
                 max_detect_ms=180.0, max_phys_detect_ms=120.0),
        TestCase("T2_PART_03", "tier2", "F4", "sitl", "15% mild thrust drop non-trigger boundary (SIM_GZ_FAIL_LVL=0.85, expect_fault=False)",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, fail_lvl=0.85, expect_fault=False),
        TestCase("T2_PART_04", "tier2", "F4", "sitl", "Slow rotor spin-down boundary (SIM_GZ_FAIL_TAU=0.250 s) on M1 at 1.8 m",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, fail_tau=0.250),
        TestCase("T2_PART_05", "tier2", "F4", "sitl", "Near-instant prop loss boundary (SIM_GZ_FAIL_TAU=0.010 s) on M1 at 1.8 m",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, fail_tau=0.010),
        TestCase("T2_PART_06", "tier2", "F6", "sitl", "50% partial thrust loss trigger (SIM_GZ_FAIL_LVL=0.50, expect_fault=True) on M1 at 1.8 m",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, fail_lvl=0.50, expect_fault=True,
                 max_detect_ms=250.0, max_phys_detect_ms=200.0),
    ])

    # T2-SLEW (5)
    cases.extend([
        TestCase("T2_SLEW_01", "tier2", "F5", "sitl", "CA_R0..3_SLEW=0.00 s + aggressive healthy 4-motor flight at 1.8 m -> 0 FP",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=0, flight_profile="aggressive_healthy",
                 move_speed_mps=1.0, yaw_rate_dps=90.0, wind_accel_mps2=2.0, slew_rates=[0.0, 0.0, 0.0, 0.0],
                 expect_fault=False),
        TestCase("T2_SLEW_02", "tier2", "F5", "sitl", "CA_R0..3_SLEW=0.05 s + M1 kill at 1.8 m",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, slew_rates=[0.05, 0.05, 0.05, 0.05]),
        TestCase("T2_SLEW_03", "tier2", "F5", "sitl", "CA_R0..3_SLEW=0.15 s + M1 kill at 1.8 m (slew stabilization margin)",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, slew_rates=[0.15, 0.15, 0.15, 0.15]),
        TestCase("T2_SLEW_04", "tier2", "F5", "sitl", "CA_R0..3_SLEW=0.15 s + healthy 90 deg/s yaw + 1.0 m/s move at 1.8 m -> 0 FP",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=0, flight_profile="aggressive_healthy",
                 move_speed_mps=1.0, yaw_rate_dps=90.0, slew_rates=[0.15, 0.15, 0.15, 0.15], expect_fault=False),
        TestCase("T2_SLEW_05", "tier2", "F5", "sitl", "Asymmetric CA_R0_SLEW=0.10 s, R1..3=0.0 + M2 kill at 1.8 m -> 0 pre-fault FP & land",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=2, slew_rates=[0.10, 0.0, 0.0, 0.0]),
    ])

    # T2-PARAM (5)
    cases.extend([
        TestCase("T2_PAR_01", "tier2", "F5", "sitl", "Out-of-range SIM_GZ_FAIL_MOT=5 ignored cleanly at 1.8 m -> 0 FP",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=0, extra_params={"SIM_GZ_FAIL_MOT": 5}, expect_fault=False),
        TestCase("T2_PAR_02", "tier2", "F5", "sitl", "Clamped SIM_GZ_FAIL_LVL=-0.2 -> treated as >= 0.0 (100% loss) on M1 at 1.8 m",
                 target_alt_m=1.8, ft_3mot_en=1, fail_motor=1, fail_lvl=-0.2),
        TestCase("T2_PAR_03", "tier2", "F5", "sitl", "FT_3MOT_EN=0 disable gate -> M1 kill at 1.8 m behaves as unpatched stock",
                 target_alt_m=1.8, ft_3mot_en=0, fail_motor=1, is_baseline=True),
        TestCase("T2_PAR_04", "tier2", "F6", "sitl", "FD_FAIL_R/P=60 deg margin check during M4 low-spin 4.0 m ceiling descent",
                 target_alt_m=4.0, ft_3mot_en=1, fail_motor=4),
        TestCase("T2_PAR_05", "tier2", "F6", "sitl", "GF_MAX_VER_DIST=0 & EKF2_RNG_A_HMAX=12.0 verify 4.0 m climb clearance",
                 target_alt_m=4.0, ft_3mot_en=1, fail_motor=0, expect_fault=False,
                 extra_params={"GF_MAX_VER_DIST": 0.0, "EKF2_RNG_A_HMAX": 12.0}),
    ])

    # T2-REAL (5)
    cases.extend([
        TestCase("T2_REAL_01", "tier2", "F4", "offline_ulog", "log86 clean segment [140.7, 351.55 s] -> 0 FP",
                 ulog_spec="data_bench/fclog/log86_20000101_070604.ulg@140.7,351.55", expect_fault=False, requires_m3=False),
        TestCase("T2_REAL_02", "tier2", "F4", "offline_ulog", "log86 fault segment [350.0, 354.0 s] -> M1 detected <= 120 ms at 351.65 s",
                 ulog_spec="data_bench/fclog/log86_20000101_070604.ulg@350.0,354.0", fail_motor=1, t_fail_hint=351.65,
                 is_baseline=True, requires_m3=False),
        TestCase("T2_REAL_03", "tier2", "F4", "offline_ulog", "log82 clean segment [39.75, 306.40 s] -> 0 FP",
                 ulog_spec="data_bench/fclog/log82_20000101_070514.ulg@39.75,306.40", expect_fault=False, requires_m3=False),
        TestCase("T2_REAL_04", "tier2", "F4", "offline_ulog", "log82 fault segment [306.0, 308.0 s] -> M1 detected <= 120 ms at 306.46 s",
                 ulog_spec="data_bench/fclog/log82_20000101_070514.ulg@306.0,308.0", fail_motor=1, t_fail_hint=306.46,
                 is_baseline=True, requires_m3=False),
        TestCase("T2_REAL_05", "tier2", "F4", "offline_ulog", "log67 clean pre-event [1420.0, 1435.55 s] -> 0 FP",
                 ulog_spec="data_bench/fclog/log67_flight.ulg@1420.0,1435.55", expect_fault=False, requires_m3=False),
    ])

    # =========================================================================
    # TIER 3: Pairwise Combinations (20 cases)
    # =========================================================================
    for idx, mot in enumerate((1, 2, 3, 4), start=1):
        cases.append(TestCase(
            f"T3_0{idx}", "tier3", "F6", "sitl",
            f"1.0 m/s forward motion + 1.5 m/s^2 headwind gust + M{mot} kill at 1.8 m (drift measured)",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=mot, flight_profile="move",
            move_speed_mps=1.0, wind_accel_mps2=1.5, wind_dir_deg=270.0, max_xy_drift_m=None,
        ))
    for idx, mot in enumerate((1, 2, 3, 4), start=5):
        cases.append(TestCase(
            f"T3_0{idx}", "tier3", "F5", "sitl",
            f"+90 deg/s yaw turn + M{mot} kill at 1.8 m (log67 yaw-turn trigger)",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=mot, flight_profile="yaw_turn",
            yaw_rate_dps=90.0,
        ))
    for idx, mot in enumerate((1, 2, 3, 4), start=9):
        cases.append(TestCase(
            f"T3_{idx:02d}", "tier3", "F5", "sitl",
            f"CA_R0..3_SLEW=0.08 s + M{mot} kill at 1.8 m",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=mot, slew_rates=[0.08, 0.08, 0.08, 0.08],
        ))
    cases.extend([
        TestCase("T3_13", "tier3", "F3", "sitl", "Paired baseline: 1.05 m M1 kill with FT_3MOT_EN=0",
                 target_alt_m=1.05, ft_3mot_en=0, fail_motor=1, is_baseline=True, requires_m3=False),
        TestCase("T3_14", "tier3", "F6", "sitl", "Paired FTC: 1.05 m M1 kill with FT_3MOT_EN=1 vs T3_13",
                 target_alt_m=1.05, ft_3mot_en=1, fail_motor=1, pair_baseline_id="T3_13"),
    ])
    tau_pairs = [(15, 1, 0.05), (16, 2, 0.20), (17, 3, 0.05), (18, 4, 0.20)]
    for idx, mot, tau in tau_pairs:
        cases.append(TestCase(
            f"T3_{idx:02d}", "tier3", "F6", "sitl",
            f"M{mot} kill with rotor spin-down tau={tau:.2f} s at 1.8 m",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=mot, fail_tau=tau,
        ))
    cases.extend([
        TestCase("T3_19", "tier3", "F4", "sitl", "indoor_1k + Kakute prop vibration + M1 kill at 1.8 m",
                 world="indoor_1k", target_alt_m=1.8, ft_3mot_en=1, fail_motor=1),
        TestCase("T3_20", "tier3", "F4", "sitl", "indoor_1k + Kakute prop vibration + M3 kill at 1.8 m",
                 world="indoor_1k", target_alt_m=1.8, ft_3mot_en=1, fail_motor=3),
    ])

    # =========================================================================
    # TIER 4: Full Benchmark Matrix & Real-World Scenarios (39 primary cases)
    # =========================================================================
    # 1. M1..M4 x {1.8m (1.5-2.0m primary envelope), 4.0m (hard ceiling)} x 2 seeds = 16 runs
    for alt, alt_tag in ((1.8, "1p8m"), (4.0, "4p0m")):
        for mot in (1, 2, 3, 4):
            for seed in (1, 2):
                cases.append(TestCase(
                    f"T4_HOVER_M{mot}_{alt_tag}_s{seed}", "tier4", "F6", "sitl",
                    f"Benchmark hover M{mot} kill at {alt:.1f} m (seed {seed})",
                    target_alt_m=alt, seed=seed, ft_3mot_en=1, fail_motor=mot,
                ))

    # 2. 1.05 m log67-twin M1..M4 (4 baseline + 4 FTC = 8 runs)
    for mot in (1, 2, 3, 4):
        base_id = f"T4_BASE_M{mot}_1p05m"
        cases.append(TestCase(
            base_id, "tier4", "F3", "sitl",
            f"Unpatched baseline 1.05 m hover M{mot} kill (FT_3MOT_EN=0)",
            target_alt_m=1.05, ft_3mot_en=0, fail_motor=mot, is_baseline=True, requires_m3=False,
        ))
        cases.append(TestCase(
            f"T4_LOW_M{mot}_1p05m", "tier4", "F6", "sitl",
            f"3-motor FTC 1.05 m log67-twin M{mot} kill vs {base_id}",
            target_alt_m=1.05, ft_3mot_en=1, fail_motor=mot, pair_baseline_id=base_id,
        ))

    # 3. 1.0 m/s motion + 1.5 m/s^2 wind gust at 1.8 m (2 runs; drift measured & minimized)
    for mot in (1, 3):
        cases.append(TestCase(
            f"T4_WIND_MOVE_M{mot}", "tier4", "F6", "sitl",
            f"1.0 m/s forward motion + 1.5 m/s^2 (4.646 N) gust + M{mot} kill at 1.8 m (drift measured)",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=mot, flight_profile="move",
            move_speed_mps=1.0, wind_accel_mps2=1.5, wind_dir_deg=270.0, max_xy_drift_m=None,
        ))

    # 4. 20% partial thrust loss at 1.8 m (2 runs)
    for mot in (1, 3):
        cases.append(TestCase(
            f"T4_PARTIAL_M{mot}_20pct", "tier4", "F6", "sitl",
            f"20% remaining thrust (SIM_GZ_FAIL_LVL=0.20) on M{mot} at 1.8 m",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=mot, fail_lvl=0.20,
            max_detect_ms=180.0, max_phys_detect_ms=120.0,
        ))

    # 5. Healthy aggressive 4-motor flight regression at 1.8 m (2 runs -> 0 FP)
    cases.extend([
        TestCase(
            "T4_HEALTHY_AGGR_DEF", "tier4", "F4", "sitl",
            "Healthy aggressive 4-motor flight at 1.8 m (FT_3MOT_EN=1, 1 m/s, 90 deg/s yaw, 2.0 m/s^2 gust) -> 0 FP",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=0, flight_profile="aggressive_healthy",
            move_speed_mps=1.0, yaw_rate_dps=90.0, wind_accel_mps2=2.0, expect_fault=False,
        ),
        TestCase(
            "T4_HEALTHY_AGGR_SLEW", "tier4", "F5", "sitl",
            "Healthy aggressive 4-motor flight at 1.8 m with CA_R0..3_SLEW=0.08 s -> 0 FP",
            target_alt_m=1.8, ft_3mot_en=1, fail_motor=0, flight_profile="aggressive_healthy",
            move_speed_mps=1.0, yaw_rate_dps=90.0, wind_accel_mps2=2.0,
            slew_rates=[0.08, 0.08, 0.08, 0.08], expect_fault=False,
        ),
    ])

    # 6. Full real-flight offline ULog suite (9 checks covering log67/79/80/82/83/85/86)
    cases.extend([
        TestCase("T4_OFFLINE_LOG79", "tier4", "F4", "offline_ulog", "Real ULog log79 healthy flight -> 0 FP",
                 ulog_spec="data_bench/fclog/log79_20000101_000158.ulg", expect_fault=False, requires_m3=False),
        TestCase("T4_OFFLINE_LOG80", "tier4", "F4", "offline_ulog", "Real ULog log80 healthy pre-kill flight -> 0 FP",
                 ulog_spec="data_bench/fclog/log80_20000101_000226.ulg", expect_fault=False, requires_m3=False),
        TestCase("T4_OFFLINE_LOG82_CLEAN", "tier4", "F4", "offline_ulog", "Real ULog log82 clean [39.75, 306.40 s] -> 0 FP",
                 ulog_spec="data_bench/fclog/log82_20000101_070514.ulg@39.75,306.40", expect_fault=False, requires_m3=False),
        TestCase("T4_OFFLINE_LOG82_FAIL", "tier4", "F4", "offline_ulog", "Real ULog log82 M1 failure at 306.46 s -> <= 120 ms",
                 ulog_spec="data_bench/fclog/log82_20000101_070514.ulg@306.0,308.0", fail_motor=1, t_fail_hint=306.46,
                 is_baseline=True, requires_m3=False),
        TestCase("T4_OFFLINE_LOG83", "tier4", "F4", "offline_ulog", "Real ULog log83 bench log -> 0 FP",
                 ulog_spec="data_bench/fclog/log83_20000101_070650.ulg", expect_fault=False, requires_m3=False),
        TestCase("T4_OFFLINE_LOG85", "tier4", "F4", "offline_ulog", "Real ULog log85 clean flight (yaw trim -0.056) -> 0 FP",
                 ulog_spec="data_bench/fclog/log85_20000101_070920.ulg", expect_fault=False, requires_m3=False),
        TestCase("T4_OFFLINE_LOG86_CLEAN", "tier4", "F4", "offline_ulog", "Real ULog log86 clean [140.70, 351.55 s] (yaw trim -0.0446) -> 0 FP",
                 ulog_spec="data_bench/fclog/log86_20000101_070604.ulg@140.7,351.55", expect_fault=False, requires_m3=False),
        TestCase("T4_OFFLINE_LOG86_FAIL", "tier4", "F4", "offline_ulog", "Real ULog log86 M1 failure at 351.65 s -> <= 120 ms",
                 ulog_spec="data_bench/fclog/log86_20000101_070604.ulg@350.0,354.0", fail_motor=1, t_fail_hint=351.65,
                 is_baseline=True, requires_m3=False),
        TestCase("T4_OFFLINE_LOG67", "tier4", "F4", "offline_ulog", "Real ULog log67 M1 failure at 1435.622 s -> <= 120 ms",
                 ulog_spec="data_bench/fclog/log67_flight.ulg@1434.0,1438.0", fail_motor=1, t_fail_hint=1435.622,
                 is_baseline=True, requires_m3=False),
    ])

    # Optional legacy reference altitudes (2.5 m / 5.0 m) runnable via --tier tier4_legacy or --tier all
    for alt, alt_tag in ((2.5, "2p5m"), (5.0, "5p0m")):
        for mot in (1, 3):
            cases.append(TestCase(
                f"T4_LEGACY_M{mot}_{alt_tag}", "tier4_legacy", "F6", "sitl",
                f"Legacy altitude hover M{mot} kill at {alt:.1f} m",
                target_alt_m=alt, ft_3mot_en=1, fail_motor=mot,
            ))

    return cases


def filter_cases(
    cases: List[TestCase],
    tiers: Optional[List[str]] = None,
    case_ids: Optional[List[str]] = None,
    offline_only: bool = False,
) -> List[TestCase]:
    out = cases
    if tiers:
        tset = {t.lower() for t in tiers}
        if "all" not in tset:
            out = [c for c in out if c.tier.lower() in tset]
    if case_ids:
        cset = set(case_ids)
        out = [c for c in out if c.case_id in cset]
    if offline_only:
        out = [c for c in out if c.mode in ("offline_ulog", "host_check")]
    return out


def expand_sitl_dependencies(selected: List[TestCase], all_cases: List[TestCase]) -> List[TestCase]:
    """Ensure any SITL case with pair_baseline_id has its baseline dependency ordered before it."""
    by_id = {c.case_id: c for c in all_cases}
    seen = set()
    ordered: List[TestCase] = []

    def add_case(c: TestCase) -> None:
        if c.case_id in seen:
            return
        if c.pair_baseline_id and c.pair_baseline_id in by_id:
            add_case(by_id[c.pair_baseline_id])
        seen.add(c.case_id)
        ordered.append(c)

    for c in selected:
        if c.mode == "sitl":
            add_case(c)
    return ordered


def format_dry_run_plan(case: TestCase, world_override: Optional[str] = None) -> str:
    world = world_override or case.world
    lines = [
        f"[{case.case_id}] tier={case.tier} feature={case.feature} mode={case.mode} world={world}",
        f"  desc: {case.description}",
    ]
    if case.mode == "sitl":
        params = {
            "FT_3MOT_EN": case.ft_3mot_en,
            "SDLOG_PROFILE": 139,
            "UXRCE_DDS_SYNCT": 0,
            "NAV_DLL_ACT": 0,
            "COM_RC_IN_MODE": 1,
            "COM_RCL_EXCEPT": 4,
            "COM_OF_LOSS_T": 10.0,
            "MPC_THR_HOVER": 0.44,
            "EKF2_OF_POS_X": -0.20,
            "EKF2_RNG_POS_X": -0.20,
            "GF_MAX_VER_DIST": 0.0 if case.target_alt_m > 1.4 else 1.5,
            "EKF2_RNG_A_HMAX": 12.0 if case.target_alt_m >= 3.5 else 5.0,
        }
        if world == "indoor":
            params["SIM_VIB_ACC"] = 0.0
            params["SIM_VIB_GYR"] = 0.0
        if case.slew_rates:
            for idx, val in enumerate(case.slew_rates):
                params[f"CA_R{idx}_SLEW"] = val
        params.update(case.extra_params)
        lines.append(f"  px4_params: {params}")
        lines.append(
            f"  flight: profile={case.flight_profile} alt={case.target_alt_m:.2f}m "
            f"move={case.move_speed_mps:.2f}m/s yaw={case.yaw_rate_dps:.1f}deg/s seed={case.seed}"
        )
        if case.fail_motor > 0:
            lines.append(
                f"  fault: SIM_GZ_FAIL_MOT={case.fail_motor} SIM_GZ_FAIL_LVL={case.fail_lvl:.2f} "
                f"SIM_GZ_FAIL_TAU={case.fail_tau:.3f}s SIM_GZ_FAIL_TEL=0"
            )
        else:
            lines.append("  fault: none (healthy flight regression)")
        if case.wind_accel_mps2 > 0.0:
            lines.append(
                f"  wrench: ApplyLinkWrench /world/{world}/wrench/persistent on t810_loaded_full_0 "
                f"{case.wind_force_n():.3f}N ({case.wind_accel_mps2:.2f} m/s^2 @ {case.wind_dir_deg:.0f} deg)"
            )
        drift_str = f"xy_drift<{case.max_xy_drift_m:.1f}m" if case.max_xy_drift_m is not None else "xy_drift=measured"
        phys_str = f" phys_detect<={case.max_phys_detect_ms:.0f}ms" if case.max_phys_detect_ms is not None else ""
        lines.append(
            f"  gates: expect_fault={case.expect_fault} is_baseline={case.is_baseline} "
            f"detect<={case.max_detect_ms:.0f}ms{phys_str} cut/disarm<{case.max_disarm_ms:.0f}ms "
            f"cut_alt<={case.max_cut_alt_m:.2f}m cut_vz<={case.max_cut_vz_mps:.1f}m/s "
            f"final_tilt<{case.max_final_tilt_deg:.0f}deg vz<{case.max_touchdown_vz_mps:.1f}m/s {drift_str}"
        )
    elif case.mode == "offline_ulog":
        lines.append(f"  ulog: {case.ulog_spec} t_fail_hint={case.t_fail_hint} fail_motor={case.fail_motor}")
    else:
        lines.append(f"  host_check: {case.host_check_name}")
    return "\n".join(lines)
