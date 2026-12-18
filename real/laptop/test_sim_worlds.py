#!/usr/bin/env python3
"""Offline verification tests for Mission 2 Gazebo worlds, models, textures, airframes & realism maps.

Run:
  python3 -m unittest -v real/laptop/test_sim_worlds.py

Verifies:
  1. Airframes (4050_gz_x500_full & 4051_gz_x500_full_pitch11): POSIX sh syntax, MTF-01P SIM_OF_*
     defaults with silent -s flag for unpatched v1.18 compatibility, conditional SENS_FLOW_SCALE,
     and EKF2_OF_* overrideability.
  2. Pitched D430 model (x500_full_pitch11) + OpenVINS calibration (sim/openvins_fc_pitch11):
     backward-compat untouched x500_full, exact 11 deg pitch-down SDF, exact SE(3) T_cam_imu match
     (< 1e-6), orthogonality, 50 mm stereo baseline, and horizon-above-center projection.
  3. Smooth/shiny white floor texture (sim/tools/make_textures.py): near-zero contrast / zero KLT
     corners on shiny_white vs rich corners on concrete, plus backward compatibility for all styles.
  4. XML/SDF well-formedness, model/world naming, texture URI resolution, collision/visual bounds,
     spawn clearance, and white floor patch bounds across all 3 realism worlds.
  5. Mode 3 periodic corridor (indoor_corridor_alias & indoor_multizone corridor zone): 0.70 m
     pilaster periodicity (within 0.5-0.8 m), continuous rank=3 local ICP, strong +-0.70 m wide-search
     periodic aliases, and pos_supervisor locked-search alias rejection.
  6. Mode 4 multi-zone world (indoor_multizone): > 25 m span (28.5 x 12.0 m), collision-free > 10 m
     (18.0 m) excursion path at 1.5 m altitude, AutoMap cold-start frontier extension (updates >= 1,
     0 lidar outages), and AutoMap warm-start match across 5 rotated/cluttered prior maps
     (inl in [0.68, 0.74], 0 distractor false locks, exact 127 deg pose recovery).
"""
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
SIM_DIR = REPO / "sim"
MODELS_DIR = SIM_DIR / "models"
WORLDS_DIR = SIM_DIR / "worlds"
AIRFRAMES_DIR = SIM_DIR / "airframes"
TOOLS_DIR = SIM_DIR / "tools"
LOOPCLOSE_DIR = REPO / "real" / "loopclose"
JETSON_DIR = REPO / "real" / "jetson"

for _d in (TOOLS_DIR, LOOPCLOSE_DIR, JETSON_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import make_realism_maps as mrm  # noqa: E402
import make_textures as mtex  # noqa: E402
import pos_supervisor as ps  # noqa: E402
import scan_loc as sl  # noqa: E402


def _parse_yaml_t_cam_imu(path):
    """Minimal dependency-free parser for cam0/cam1 T_cam_imu 4x4 matrices in Kalibr YAML."""
    text = Path(path).read_text(encoding="utf-8")
    mats = {}
    cur_cam = None
    in_t = False
    rows = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if re.match(r"^cam\d+:\s*$", line):
            if cur_cam and len(rows) == 4:
                mats[cur_cam] = np.asarray(rows, dtype=np.float64)
            cur_cam = line.strip().rstrip(":")
            in_t = False
            rows = []
        elif cur_cam and "T_cam_imu:" in line:
            in_t = True
            rows = []
        elif in_t:
            m = re.match(r"^\s*-\s*\[([^\]]+)\]", line)
            if m:
                rows.append([float(v.strip()) for v in m.group(1).split(",")])
                if len(rows) == 4:
                    mats[cur_cam] = np.asarray(rows, dtype=np.float64)
                    in_t = False
            else:
                in_t = False
    return mats


class TestAirframesAndModels(unittest.TestCase):
    def test_airframes_syntax_and_mtf01p_sim_of_defaults(self):
        af4050 = AIRFRAMES_DIR / "4050_gz_x500_full"
        af4051 = AIRFRAMES_DIR / "4051_gz_x500_full_pitch11"
        self.assertTrue(af4050.is_file())
        self.assertTrue(af4051.is_file())
        for af in (af4050, af4051):
            p = subprocess.run(["sh", "-n", str(af)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, f"sh -n failed on {af}: {p.stderr}")

        txt = af4050.read_text(encoding="utf-8")
        # All 6 MTF-01P SIM_OF_* params must be present with silent -s default flag
        expected_sim_of = {
            "SIM_OF_GYRO": "0",
            "SIM_OF_IDLY": "20",
            "SIM_OF_GDLY": "0",
            "SIM_OF_QUANT": "0.00213",
            "SIM_OF_NOISE": "0.075",
            "SIM_OF_SCALE": "1.11",
        }
        for name, val in expected_sim_of.items():
            self.assertRegex(
                txt,
                rf"param set-default -s\s+{name}\s+{re.escape(val)}\b",
                f"Missing or malformed MTF-01P default for {name} in 4050_gz_x500_full",
            )
        # SENS_FLOW_SCALE 0.90 must be conditional on SIM_OF_SCALE so unpatched v1.18 stays 1.0x
        self.assertIn("if param set-default -s SIM_OF_SCALE 1.11", txt)
        self.assertIn("param set-default SENS_FLOW_SCALE 0.90", txt)
        # Must NEVER use hard `param set EKF2_OF_*` (preserve vio_px4_test.sh --px4-params overrideability)
        self.assertNotRegex(txt, r"^\s*param set\s+EKF2_OF_", "Hard param set would break EKF2_OF_* overrides")

        txt51 = af4051.read_text(encoding="utf-8")
        self.assertIn("x500_full_pitch11", txt51)
        self.assertIn("4050_gz_x500_full", txt51)

    def test_x500_full_untouched_and_pitch11_extrinsics_match(self):
        # 1. Verify original x500_full stays level (backward compatibility; strip comments because
        # upstream x500_full has '--vibration' in an XML comment which TinyXML2 allows but ElementTree flags)
        sdf0_txt = re.sub(r"<!--.*?-->", "", (MODELS_DIR / "x500_full" / "model.sdf").read_text(encoding="utf-8"), flags=re.S)
        root0 = ET.fromstring(sdf0_txt)
        cam0_pose = None
        for link in root0.findall(".//link"):
            if link.attrib.get("name") == "camera_link":
                cam0_pose = [float(v) for v in link.findtext("pose", "").split()]
        self.assertIsNotNone(cam0_pose)
        self.assertAlmostEqual(cam0_pose[4], 0.0, places=6, msg="x500_full camera_link pitch must remain 0")

        # 2. Verify x500_full_pitch11 SDF & model.config
        m_dir = MODELS_DIR / "x500_full_pitch11"
        self.assertTrue((m_dir / "model.config").is_file())
        cfg_root = ET.parse(str(m_dir / "model.config")).getroot()
        self.assertEqual(cfg_root.findtext("name"), "x500_full_pitch11")

        sdf11 = m_dir / "model.sdf"
        root11 = ET.parse(str(sdf11)).getroot()
        model11 = root11.find("model")
        self.assertEqual(model11.attrib.get("name"), "x500_full_pitch11")

        cam_link = None
        sensor_names = set()
        for link in model11.findall("link"):
            if link.attrib.get("name") == "camera_link":
                cam_link = link
            for s in link.findall("sensor"):
                sensor_names.add(s.attrib.get("name"))
        self.assertIsNotNone(cam_link)
        for req in ("lidar", "lidar_2d_v2", "depth", "infra1", "infra2", "camera_imu"):
            self.assertIn(req, sensor_names)

        pose11 = [float(v) for v in cam_link.findtext("pose", "").split()]
        pitch_rad = pose11[4]
        pitch_deg = math.degrees(pitch_rad)
        self.assertTrue(10.0 <= pitch_deg <= 12.0, f"Expected 10-12 deg pitch down, got {pitch_deg:.3f} deg")
        self.assertAlmostEqual(pitch_deg, 11.0, places=3)

        # 3. Verify sim/openvins_fc_pitch11 config & exact SE(3) T_cam_imu consistency
        ov_dir = SIM_DIR / "openvins_fc_pitch11"
        self.assertTrue((ov_dir / "estimator_config.yaml").is_file())
        self.assertTrue((ov_dir / "kalibr_imu_chain.yaml").is_file())
        chain_path = ov_dir / "kalibr_imucam_chain.yaml"
        self.assertTrue(chain_path.is_file())

        mats = _parse_yaml_t_cam_imu(chain_path)
        self.assertIn("cam0", mats)
        self.assertIn("cam1", mats)

        c, s = math.cos(pitch_rad), math.sin(pitch_rad)
        R_cam_camlink = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        R_exp = R_cam_camlink @ Ry.T

        p_link = np.array(pose11[:3], dtype=np.float64)
        for cam_name, sensor_name in (("cam0", "infra1"), ("cam1", "infra2")):
            T = mats[cam_name]
            R = T[:3, :3]
            t = T[:3, 3]
            self.assertTrue(np.allclose(R @ R.T, np.eye(3), atol=1e-6))
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)
            self.assertTrue(np.allclose(R, R_exp, atol=1e-6), f"{cam_name} R mismatch:\n{R}\nvs\n{R_exp}")

            # Extract sensor offset inside camera_link
            s_pose = None
            for s_el in cam_link.findall("sensor"):
                if s_el.attrib.get("name") == sensor_name:
                    s_pose = [float(v) for v in s_el.findtext("pose", "0 0 0 0 0 0").split()]
            p_cam_imu = p_link + Ry @ np.array(s_pose[:3], dtype=np.float64)
            t_exp = -R_exp @ p_cam_imu
            self.assertTrue(np.allclose(t, t_exp, atol=1e-6), f"{cam_name} t mismatch: {t} vs {t_exp}")

            # Physical sanity: forward level horizon ray [1, 0, 0] in IMU must project ABOVE image center (y < 0)
            v_hor = R @ np.array([1.0, 0.0, 0.0])
            self.assertLess(v_hor[1], -0.15)
            self.assertGreater(v_hor[2], 0.95)

        # Stereo baseline between cam0 and cam1 optical centers in IMU frame must be 50.0 mm
        c0_imu = -mats["cam0"][:3, :3].T @ mats["cam0"][:3, 3]
        c1_imu = -mats["cam1"][:3, :3].T @ mats["cam1"][:3, 3]
        self.assertAlmostEqual(float(np.linalg.norm(c0_imu - c1_imu)), 0.050, places=6)


class TestTextures(unittest.TestCase):
    def test_shiny_white_texture_featureless_and_compat(self):
        sw_path = MODELS_DIR / "indoor_room" / "materials" / "textures" / "shiny_white.png"
        self.assertTrue(sw_path.is_file(), "shiny_white.png missing")
        arr = np.asarray(Image.open(sw_path).convert("L"), dtype=np.float32)
        self.assertGreaterEqual(float(arr.mean()), 240.0)
        self.assertLess(float(arr.std()), 3.5)

        # Verify KLT / Shi-Tomasi corner starvation on shiny_white vs rich features on concrete
        rng = np.random.default_rng(7)
        sw = mtex.shiny_white(rng, size=512)
        conc = mtex.floor("concrete", np.random.default_rng(7), size=512)
        self.assertGreater(float(conc.std()), 20.0)
        self.assertLess(float(sw.std()), 3.5)
        self.assertGreater(float(conc.std()), 8.0 * float(sw.std()))
        try:
            import cv2
            c_sw = cv2.goodFeaturesToTrack(sw, maxCorners=200, qualityLevel=0.05, minDistance=8)
            c_conc = cv2.goodFeaturesToTrack(conc, maxCorners=200, qualityLevel=0.05, minDistance=8)
            n_sw = 0 if c_sw is None else len(c_sw)
            n_conc = 0 if c_conc is None else len(c_conc)
            self.assertEqual(n_sw, 0, f"Expected 0 Shi-Tomasi corners on shiny_white, got {n_sw}")
            self.assertGreater(n_conc, 100, f"Expected >100 Shi-Tomasi corners on concrete, got {n_conc}")
            fast = cv2.FastFeatureDetector_create(threshold=10)
            self.assertEqual(len(fast.detect(sw, None)), 0, "Expected 0 FAST corners on shiny_white")
            self.assertGreater(len(fast.detect(conc, None)), 100, "Expected >100 FAST corners on concrete")
        except ImportError:
            pass

        # All legacy & new styles still generate valid uint8 arrays
        for fstyle in ("concrete", "dark", "plain", "shiny_white"):
            im = mtex.floor(fstyle, np.random.default_rng(1), size=256)
            self.assertEqual(im.shape, (256, 256))
            self.assertEqual(im.dtype, np.uint8)
        for wstyle in ("brick", "painted", "dark"):
            im = mtex.wall(wstyle, np.random.default_rng(1), w=256, h=128)
            self.assertEqual(im.shape, (128, 256))
            self.assertEqual(im.dtype, np.uint8)


class TestWorldsAndGeometry(unittest.TestCase):
    REALISM_WORLDS = [
        ("indoor_white_floor", "indoor_white_floor_room"),
        ("indoor_corridor_alias", "indoor_corridor_alias_room"),
        ("indoor_multizone", "indoor_multizone_room"),
    ]

    def test_xml_well_formed_uris_and_bounds(self):
        for wname, mname in self.REALISM_WORLDS:
            wpath = WORLDS_DIR / f"{wname}.sdf"
            mpath = MODELS_DIR / mname / "model.sdf"
            cpath = MODELS_DIR / mname / "model.config"
            self.assertTrue(wpath.is_file(), f"Missing world {wpath}")
            self.assertTrue(mpath.is_file(), f"Missing model {mpath}")
            self.assertTrue(cpath.is_file(), f"Missing model.config {cpath}")

            wroot = ET.parse(str(wpath)).getroot()
            world = wroot.find("world")
            self.assertIsNotNone(world)
            self.assertEqual(world.attrib.get("name"), wname)
            inc_uris = [el.text.strip() for el in world.findall(".//include/uri") if el.text]
            self.assertIn(f"model://{mname}", inc_uris)

            croot = ET.parse(str(cpath)).getroot()
            self.assertEqual(croot.findtext("name"), mname)

            mroot = ET.parse(str(mpath)).getroot()
            model = mroot.find("model")
            self.assertIsNotNone(model)
            self.assertEqual(model.attrib.get("name"), mname)

            # Every referenced model:// texture must exist under sim/models/
            for amap in model.findall(".//albedo_map"):
                uri = (amap.text or "").strip()
                self.assertTrue(uri.startswith("model://"), f"Unexpected URI {uri}")
                rel = uri[len("model://"):]
                self.assertTrue((MODELS_DIR / rel).is_file(), f"Missing texture asset {rel} referenced by {mname}")

            # Every collision geometry must have positive dimensions and finite poses
            geom = mrm.parse_sdf_obstacles(mpath)
            self.assertGreater(len(geom["boxes"]) + len(geom["cylinders"]), 0)
            for b in geom["boxes"]:
                self.assertGreater(b["hx"], 0.0)
                self.assertGreater(b["hy"], 0.0)
                self.assertTrue(all(math.isfinite(b[k]) for k in ("cx", "cy", "hx", "hy", "yaw")))
            for cy in geom["cylinders"]:
                self.assertGreater(cy["r"], 0.0)
                self.assertTrue(all(math.isfinite(cy[k]) for k in ("cx", "cy", "r")))

            # Spawn (0, 0) must be clear of obstacles by >= 1.5 m
            self.assertGreaterEqual(
                mrm.min_obstacle_clearance(geom, 0.0, 0.0), 1.5,
                f"Spawn (0,0) in {mname} too close to obstacle",
            )

    def test_white_floor_patch_bounds_and_cruise_clearance(self):
        mpath = MODELS_DIR / "indoor_white_floor_room" / "model.sdf"
        geom = mrm.parse_sdf_obstacles(mpath)
        self.assertEqual(len(geom["white_patches"]), 1)
        wp = geom["white_patches"][0]
        self.assertAlmostEqual(wp["x0"], 1.8, places=3)
        self.assertAlmostEqual(wp["x1"], 8.8, places=3)
        self.assertAlmostEqual(wp["y0"], -3.2, places=3)
        self.assertAlmostEqual(wp["y1"], 3.2, places=3)
        # White floor patch must NOT have a collision volume (so downward rangefinder doesn't step)
        mroot = ET.parse(str(mpath)).getroot()
        for link in mroot.findall(".//link"):
            if link.attrib.get("name") == "white_floor_patch":
                self.assertIsNone(link.find("collision"))
        # Spawn (0,0) is outside white floor patch (on textured concrete)
        self.assertLess(0.0, wp["x0"] - 1.0)
        # Entire Mode 1 cruise lane x in [-7.0, 8.5], y=0 has >= 1.4 m clearance
        min_cl = min(mrm.min_obstacle_clearance(geom, float(x), 0.0) for x in np.linspace(-7.0, 8.5, 160))
        self.assertGreaterEqual(min_cl, 1.4, f"Mode 1 cruise lane clearance too small: {min_cl:.2f} m")

        # Mode 2 SITL regression (#93): 8.0 m lidar at spawn (0, 0) and along Mode 1/2/5 cruise lane
        # must have strong 2D conditioning (lxy0 >= 40 and lxy0 >= 2.0 * thr, well above
        # lidar_relock_min_cond=1.5 so pos_supervisor locks lidar instead of relock_weak).
        with tempfile.TemporaryDirectory() as td:
            gw = mrm.generate_white_floor_map(os.path.join(td, "wf.npz"))
            rng = np.random.default_rng(93)
            for x in (-2.0, 0.0, 0.5, 2.0, 4.5, 7.0):
                L, _ = mrm.raycast_scan(geom, (x, 0.0, 0.0), noise_std=0.02, rng=rng)
                fx = sl.icp(gw, L, (x + 0.04, -0.02, 0.02))
                self.assertIsNotNone(fx, f"white_floor ICP failed at x={x}")
                self.assertEqual(fx["rank"], 3, f"white_floor lost rank=3 at x={x}")
                self.assertGreaterEqual(fx["inl"], 0.90)
                l0 = float(fx["lxy"][0])
                thr = float(fx["thr"])
                self.assertGreaterEqual(l0, 40.0, f"white_floor lxy0={l0:.1f} < 40 at x={x}")
                self.assertGreaterEqual(
                    l0, 2.0 * thr,
                    f"white_floor lxy0={l0:.1f} < 2.0*thr ({2.0 * thr:.1f}) at x={x} (relock_weak risk)",
                )

    def test_floor_visual_tiling_prevents_optical_flow_stretch(self):
        """SITL Mode 3 regression (#100): floor.png visual planes must stay near-isotropic (aspect <= 1.5)
        and <= 8.0 m per tile on extended arenas (<= 20.0 m on stock 20x14 room), seamlessly partitioning
        the single collision plane with zero gaps or overlaps so Ogre2 mipmapping never blurs X-flow."""
        max_tile_dim = {
            "indoor_white_floor_room": 20.0,
            "indoor_corridor_alias_room": 8.0,
            "indoor_multizone_room": 8.0,
        }
        for _wname, mname in self.REALISM_WORLDS:
            mpath = MODELS_DIR / mname / "model.sdf"
            mroot = ET.parse(str(mpath)).getroot()
            floor_links = [lk for lk in mroot.findall(".//link") if lk.attrib.get("name") == "floor"]
            self.assertEqual(len(floor_links), 1, f"{mname}: expected 1 floor link")
            floor = floor_links[0]

            cols = floor.findall("collision")
            self.assertEqual(len(cols), 1, f"{mname}: expected single floor collision plane")
            col_sz_el = cols[0].find("geometry/plane/size")
            self.assertIsNotNone(col_sz_el)
            col_sx, col_sy = [float(v) for v in col_sz_el.text.strip().split()]

            visuals = floor.findall("visual")
            self.assertGreaterEqual(len(visuals), 1)
            if max_tile_dim[mname] <= 8.0:
                self.assertGreaterEqual(len(visuals), 2, f"{mname}: large floor must be tiled")

            rects = []
            seen_names = set()
            for vis in visuals:
                vname = vis.attrib.get("name", "")
                self.assertTrue(vname and vname not in seen_names, f"{mname}: duplicate visual name {vname!r}")
                seen_names.add(vname)
                sz_el = vis.find("geometry/plane/size")
                self.assertIsNotNone(sz_el, f"{mname}/{vname}: floor visual must be a plane")
                sx, sy = [float(v) for v in sz_el.text.strip().split()]
                aspect = max(sx / sy, sy / sx)
                self.assertLessEqual(
                    aspect, 1.50,
                    f"{mname}/{vname}: floor tile {sx}x{sy} m has aspect {aspect:.2f} > 1.50 (OF mipmap blur risk)",
                )
                self.assertLessEqual(
                    max(sx, sy), max_tile_dim[mname] + 1e-6,
                    f"{mname}/{vname}: floor tile dim {max(sx, sy):.3f} m > {max_tile_dim[mname]:.1f} m",
                )
                vx, vy, vz, vr, vp, vyaw = mrm._parse_pose(vis.find("pose"))
                self.assertAlmostEqual(vz, 0.0, places=6)
                self.assertAlmostEqual(vr, 0.0, places=6)
                self.assertAlmostEqual(vp, 0.0, places=6)
                self.assertAlmostEqual(vyaw, 0.0, places=6)
                rects.append((vx - 0.5 * sx, vx + 0.5 * sx, vy - 0.5 * sy, vy + 0.5 * sy))

            # Exact partition of [-col_sx/2, +col_sx/2] x [-col_sy/2, +col_sy/2]: zero gaps, zero overlaps
            self.assertAlmostEqual(min(r[0] for r in rects), -0.5 * col_sx, places=5)
            self.assertAlmostEqual(max(r[1] for r in rects), 0.5 * col_sx, places=5)
            self.assertAlmostEqual(min(r[2] for r in rects), -0.5 * col_sy, places=5)
            self.assertAlmostEqual(max(r[3] for r in rects), 0.5 * col_sy, places=5)
            total_area = sum((r[1] - r[0]) * (r[3] - r[2]) for r in rects)
            self.assertAlmostEqual(total_area, col_sx * col_sy, places=5)
            for i in range(len(rects)):
                for j in range(i + 1, len(rects)):
                    ox = max(0.0, min(rects[i][1], rects[j][1]) - max(rects[i][0], rects[j][0]))
                    oy = max(0.0, min(rects[i][3], rects[j][3]) - max(rects[i][2], rects[j][2]))
                    self.assertLessEqual(ox * oy, 1e-9, f"{mname}: floor visual tiles {i} and {j} overlap")


class TestMode3CorridorAlias(unittest.TestCase):
    def test_corridor_periodicity_rank3_and_wide_search_aliases(self):
        mpath = MODELS_DIR / "indoor_corridor_alias_room" / "model.sdf"
        geom = mrm.parse_sdf_obstacles(mpath)

        # Verify 0.5-0.8 m pilaster periodicity on both north & south walls
        north_xs = sorted(b["cx"] for b in geom["boxes"] if b["name"].startswith("pilaster_n_"))
        south_xs = sorted(b["cx"] for b in geom["boxes"] if b["name"].startswith("pilaster_s_"))
        self.assertGreaterEqual(len(north_xs), 20)
        self.assertEqual(len(north_xs), len(south_xs))
        diffs = np.diff(north_xs)
        period = float(np.median(diffs))
        self.assertTrue(0.5 <= period <= 0.8, f"Pilaster period {period:.3f} m outside [0.5, 0.8] m")
        self.assertLess(float(np.max(np.abs(diffs - period))), 1e-3)

        # Clear central flight channel >= 3.5 m wide
        self.assertGreaterEqual(mrm.min_obstacle_clearance(geom, 0.0, 0.0), 1.75)

        with tempfile.TemporaryDirectory() as td:
            gc = mrm.generate_corridor_alias_map(os.path.join(td, "corr.npz"))
            rng = np.random.default_rng(101)
            for x in (-2.1, -0.7, 0.0, 0.35, 1.4, 2.8):
                L, _ = mrm.raycast_scan(geom, (x, 0.0, 0.0), noise_std=0.015, rng=rng)
                prior = (x + 0.04, -0.02, 0.02)
                fx = sl.icp(gc, L, prior)
                self.assertIsNotNone(fx, f"ICP failed at x={x}")
                self.assertEqual(fx["rank"], 3, f"Expected rank=3 in periodic corridor at x={x}, got {fx['rank']}")
                self.assertGreaterEqual(fx["inl"], 0.90)
                self.assertGreaterEqual(float(fx["lxy"][0]), 50.0)
                self.assertLess(math.hypot(fx["pose"][0] - x, fx["pose"][1]), 0.05)

                # Wide search sees strong periodic aliases at +-period vs mid-period trough
                sc0 = sl.score(gc, L, (x, 0.0, 0.0), sigma=0.15)
                sc_p = sl.score(gc, L, (x + period, 0.0, 0.0), sigma=0.15)
                sc_m = sl.score(gc, L, (x - period, 0.0, 0.0), sigma=0.15)
                sc_mid = sl.score(gc, L, (x + 0.5 * period, 0.0, 0.0), sigma=0.15)
                self.assertGreater(sc_p, 0.85, f"Alias +period weak at x={x}: {sc_p:.3f}")
                self.assertGreater(sc_m, 0.85, f"Alias -period weak at x={x}: {sc_m:.3f}")
                self.assertGreater(min(sc_p, sc_m) - sc_mid, 0.15, "Periodic alias peak not distinct from trough")

            # Verify pos_supervisor locked-search guards reject the +-0.70 m corridor alias
            L0, _ = mrm.raycast_scan(geom, (0.0, 0.0, 0.0), noise_std=0.015, rng=rng)
            fx_local = sl.icp(gc, L0, (0.0, 0.0, 0.0))
            fx_alias = sl.icp(gc, L0, (period, 0.0, 0.0))
            self.assertEqual(fx_alias["rank"], 3)
            self.assertGreater(fx_alias["inl"], 0.90)
            self.assertFalse(ps._should_lidar_search(False, fx_local, False, 0.50, 24))
            self.assertFalse(ps._accept_search_fix(False, fx_local, fx_alias, (0.0, 0.0, 0.0), 0.50))

    def test_corridor_rank2_yaw_spin_and_slide_zone(self):
        """Flight #7 (log27) dual-section corridor: smooth parallel-wall Section B (x in [12, 24], pure core
        [15, 22]) genuinely triggers rank==2 ambiguity, valid cross-wall u_perp across a full +353 deg
        yaw-in-place spin at (16.0, 0.0), and rank=3 <-> rank=2 transitions."""
        mpath = MODELS_DIR / "indoor_corridor_alias_room" / "model.sdf"
        geom = mrm.parse_sdf_obstacles(mpath)

        # Entire dual-section corridor centerline x in [-8.2, +28.2], y=0 must be unobstructed (>= 1.75 m)
        min_cl_all = min(mrm.min_obstacle_clearance(geom, float(x), 0.0) for x in np.linspace(-8.2, 28.2, 365))
        self.assertGreaterEqual(min_cl_all, 1.75, f"Corridor clearance too narrow: {min_cl_all:.2f} m")
        # Smooth parallel-wall Section B (x in [10.0, 26.0]) has full 2.2 m half-width clearance
        min_cl_r2 = min(mrm.min_obstacle_clearance(geom, float(x), 0.0) for x in np.linspace(10.0, 26.0, 161))
        self.assertGreaterEqual(min_cl_r2, 2.15, f"Section B rank=2 wall clearance too narrow: {min_cl_r2:.2f} m")

        with tempfile.TemporaryDirectory() as td:
            gc = mrm.generate_corridor_alias_map(os.path.join(td, "corr_dual.npz"))
            rng = np.random.default_rng(207)

            # 1. Transition check: Section A (x=0.0, 5.6) is rank=3; Section B (x in [12.0, 24.0]) is pure rank=2
            for x_r3 in (0.0, 5.6):
                L, _ = mrm.raycast_scan(geom, (x_r3, 0.0, 0.0), noise_std=0.015, rng=rng)
                fx = sl.icp(gc, L, (x_r3 + 0.05, 0.02, 0.01))
                self.assertIsNotNone(fx)
                self.assertEqual(fx["rank"], 3, f"Expected rank=3 in Section A at x={x_r3}")
                self.assertLess(abs(fx["pose"][0] - x_r3), 0.05)

            for x_r2 in (12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0):
                L, _ = mrm.raycast_scan(geom, (x_r2, 0.0, 0.0), noise_std=0.015, rng=rng)
                # Inject +0.25 m longitudinal prior error + 0.08 m lateral prior error
                fx = sl.icp(gc, L, (x_r2 + 0.25, 0.08, 0.03))
                self.assertIsNotNone(fx, f"ICP returned None in Section B at x={x_r2}")
                self.assertEqual(fx["rank"], 2, f"Expected rank=2 at x={x_r2}, got {fx['rank']}")
                self.assertGreaterEqual(fx["inl"], 0.85, f"Low inl at x={x_r2}: {fx['inl']:.3f}")
                self.assertLess(float(fx["lxy"][0]), 5.0, f"Unexpected longitudinal constraint at x={x_r2}")
                self.assertIsNotNone(fx["u_perp"], f"Expected valid u_perp at x={x_r2}")
                self.assertGreater(abs(float(fx["u_perp"][1])), 0.98, f"u_perp not cross-wall Y: {fx['u_perp']}")
                # Lateral error tightly corrected while longitudinal prior offset stays unconstrained
                self.assertLess(abs(fx["pose"][1] - 0.0), 0.03, f"Lateral error too large at x={x_r2}")
                self.assertAlmostEqual(
                    fx["pose"][0] - x_r2, 0.25, delta=0.04,
                    msg=f"Longitudinal axis should stay unconstrained in rank=2 at x={x_r2}",
                )

            # 2. Full +353 deg yaw-in-place spin at spin point (16.0, 0.0) in pure rank=2 core
            for deg in np.linspace(0.0, 353.0, 24):
                yaw = float(sl.wrap(math.radians(float(deg))))
                L, _ = mrm.raycast_scan(geom, (16.0, 0.0, yaw), noise_std=0.015, rng=rng)
                fx = sl.icp(gc, L, (16.15, -0.06, sl.wrap(yaw + 0.03)))
                self.assertIsNotNone(fx, f"ICP failed during yaw spin at {deg:.1f} deg")
                self.assertEqual(fx["rank"], 2, f"Expected rank=2 at {deg:.1f} deg, got {fx['rank']}")
                self.assertGreaterEqual(fx["inl"], 0.95)
                self.assertIsNotNone(fx["u_perp"], f"u_perp=None during yaw spin at {deg:.1f} deg")
                self.assertGreater(abs(float(fx["u_perp"][1])), 0.98)
                self.assertLess(abs(fx["pose"][1] - 0.0), 0.03)
                self.assertLess(abs(sl.wrap(fx["pose"][2] - yaw)), math.radians(1.5))

            # 3. East end-wall re-establishes rank=3 near x=28.0 m
            L_end, _ = mrm.raycast_scan(geom, (28.0, 0.0, 0.0), noise_std=0.015, rng=rng)
            fx_end = sl.icp(gc, L_end, (28.05, 0.02, 0.01))
            self.assertIsNotNone(fx_end)
            self.assertEqual(fx_end["rank"], 3)
            self.assertLess(abs(fx_end["pose"][0] - 28.0), 0.05)


class TestMode4MultizoneAndAutoMap(unittest.TestCase):
    def test_multizone_span_corridor_and_collision_free_excursion(self):
        mpath = MODELS_DIR / "indoor_multizone_room" / "model.sdf"
        geom = mrm.parse_sdf_obstacles(mpath)

        # Total span must be > 25 m
        xs = [b["cx"] - b["hx"] for b in geom["boxes"]] + [b["cx"] + b["hx"] for b in geom["boxes"]]
        ys = [b["cy"] - b["hy"] for b in geom["boxes"]] + [b["cy"] + b["hy"] for b in geom["boxes"]]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        self.assertGreater(span_x, 25.0, f"World span_x {span_x:.2f} m must exceed 25 m")
        self.assertGreaterEqual(span_y, 11.5)

        # Connecting corridor pilasters spaced in 0.5-0.8 m
        corr_n = sorted(b["cx"] for b in geom["boxes"] if b["name"].startswith("corr_pilaster_n_"))
        self.assertGreaterEqual(len(corr_n), 8)
        period = float(np.median(np.diff(corr_n)))
        self.assertTrue(0.5 <= period <= 0.8)

        # White floor apron present inside Takeoff Hall South wing
        self.assertEqual(len(geom["white_patches"]), 1)

        # Collision-free > 10 m excursion path: (0,0) -> (18,0) at z=1.5 m (18.0 m > 10 m)
        path_xs = np.linspace(0.0, 18.0, 361)
        min_cl = min(mrm.min_obstacle_clearance(geom, float(x), 0.0) for x in path_xs)
        self.assertGreaterEqual(min_cl, 1.80, f"Excursion clearance {min_cl:.2f} m < 1.80 m")

    def test_mode4a_cold_start_automap_frontier_extension_offline(self):
        """Offline exact-SDF raycast verification of AutoMap cold-start frontier growth across 18 m excursion."""
        mpath = MODELS_DIR / "indoor_multizone_room" / "model.sdf"
        geom = mrm.parse_sdf_obstacles(mpath)
        rng = np.random.default_rng(7)

        with tempfile.TemporaryDirectory() as td:
            sm = ps.SelfMap(seconds=5.0, max_seconds=15.0, min_scans=30, max_speed=0.5, max_tilt=10.0, min_hagl=0.5)
            t = 0.0
            for i in range(36):
                t = i / 6.0
                px = 0.15 * math.sin(i * 0.2)
                py = 0.15 * math.cos(i * 0.17)
                L, _ = mrm.raycast_scan(geom, (px, py, 0.0), noise_std=0.015, rng=rng)
                ek = (py, px, -1.5, 0.05, 0.05, 0.0, 0.01, -0.01, math.pi / 2.0, 1.5)
                self.assertTrue(sm.add(t, L.astype(np.float32), ek))
            self.assertTrue(sm.ready(t))
            save_p = os.path.join(td, "auto_map_cold.npz")
            gmap = sm.build(worker=None, save_path=save_p)
            self.assertIsNotNone(gmap)
            sl._thick_wall_tables(gmap)
            occ0 = int(gmap.occ.sum())

            am = ps.AutoMap(mode="auto", map_dir=td, extend_period_s=8.0, extend_min_scans=8, extend_min_novel_pts=40)
            am.on_self_map_built(save_p, gmap)

            # Fly unobstructed 18.0 m excursion East along y=0 at 0.30 m/s (60 s @ 6 Hz)
            t0 = t
            last_ok = t0
            max_outage = 0.0
            corridor_ranks = []
            for k in range(1, 361):
                tc = t0 + k / 6.0
                px = min(18.0, (k / 6.0) * 0.30)
                L, _ = mrm.raycast_scan(geom, (px, 0.0, 0.0), noise_std=0.015, rng=rng)
                prior = (
                    float(rng.normal(0.0, 0.02)),
                    -px + float(rng.normal(0.0, 0.02)),
                    -math.pi / 2.0 + float(rng.normal(0.0, 0.01)),
                )
                fx = sl.icp(gmap, L, prior)
                self.assertIsNotNone(fx, f"ICP failed at x={px:.2f} m")
                self.assertEqual(fx["rank"], 3, f"Lost rank=3 at x={px:.2f} m")
                self.assertGreaterEqual(fx["inl"], 0.50, f"Low inl={fx['inl']:.3f} at x={px:.2f} m")
                max_outage = max(max_outage, tc - last_ok)
                last_ok = tc
                if 6.2 <= px <= 12.6:
                    corridor_ranks.append(fx["rank"])
                if am.record_fix(tc, L, fx["pose"], prior, "ok", fx["rank"], fx["inl"], 0.30, 2.0, gmap, lxy=fx["lxy"]):
                    ok_e, g_new, info = am.run_extend(tc, gmap, worker=None)
                    self.assertTrue(ok_e and g_new is not None, f"AutoMap extend failed at x={px:.2f}: {info}")
                    gmap = g_new

            self.assertGreaterEqual(am.updates, 3, f"Expected frontier updates >= 3, got {am.updates}")
            self.assertGreater(int(gmap.occ.sum()), int(occ0 * 2.0), "Map occupied cells did not grow substantially")
            self.assertLess(max_outage, 1.0, f"Max lidar outage {max_outage:.2f} s exceeded 1.0 s")
            self.assertTrue(len(corridor_ranks) > 20 and all(r == 3 for r in corridor_ranks))

    def test_mode4b_warm_start_5_cluttered_rotated_maps_and_cli(self):
        """Offline exact-SDF verification of Mode 4b warm-start across 5 rotated/cluttered maps (inl ~ 0.68-0.74)."""
        mpath = MODELS_DIR / "indoor_multizone_room" / "model.sdf"
        geom = mrm.parse_sdf_obstacles(mpath)

        with tempfile.TemporaryDirectory() as td:
            # Run CLI end-to-end to verify it generates all expected artifacts
            p = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "make_realism_maps.py"), "--out-dir", td],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(p.returncode, 0, f"make_realism_maps.py failed:\n{p.stdout}\n{p.stderr}")
            self.assertTrue(os.path.isfile(os.path.join(td, "corridor_alias_map.npz")))
            self.assertTrue(os.path.isfile(os.path.join(td, "white_floor_map.npz")))
            m4_dir = os.path.join(td, "multizone_mode4b")
            npz_files = sorted(f for f in os.listdir(m4_dir) if f.endswith(".npz"))
            self.assertEqual(len(npz_files), 5, f"Expected 5 prior maps, found {npz_files}")

            # Run AutoMap warm-start matching with live clean Takeoff Hall probes
            am = ps.AutoMap(mode="auto", map_dir=m4_dir, max_candidates=5, probe_scans=4, probe_dt=0.3)
            self.assertEqual(len(am.candidates), 5)
            # Confirm matching map is NOT index 0 (AutoMap must genuinely reject distractors first)
            self.assertNotEqual(os.path.basename(am.candidates[0]), "prior_multizone_rot_clutter.npz")

            rng = np.random.default_rng(99)
            probe_world = [
                (0.0, 0.0, 0.0),
                (0.30, 0.10, 0.05),
                (0.60, -0.10, -0.05),
                (0.90, 0.05, 0.02),
            ]
            for i, (px, py, pyaw) in enumerate(probe_world):
                L, _ = mrm.raycast_scan(geom, (px, py, pyaw), noise_std=0.015, rng=rng)
                ek = (py, px, -1.5, 0.05, 0.05, 0.0, 0.01, -0.01, sl.wrap(math.pi / 2.0 - pyaw), 1.5)
                self.assertTrue(am.add_probe(10.0 + i * 0.5, L.astype(np.float32), ek))

            self.assertTrue(am.probe_ready(12.0))
            matched, g_hit, res = am.run_match(worker=None)
            self.assertTrue(matched and g_hit is not None, f"AutoMap warm-start failed: {res}")
            self.assertEqual(am.active_map, "prior_multizone_rot_clutter.npz")
            self.assertEqual(res.get("candidates_checked"), 5, "Expected all 5 maps evaluated when inl ~ 0.71")

            # Verify match inl lies squarely in [0.68, 0.74] and residual <= 0.04 m
            inl = float(res["match_score"])
            self.assertTrue(0.68 <= inl <= 0.74, f"Expected cluttered match inl in [0.68, 0.74], got {inl:.3f}")
            self.assertLessEqual(float(res["mean_res_m"]), 0.04)

            # Verify recovered pose0 matches true rotated (+127 deg) & shifted (+0.35, -0.25) pose
            p0 = res["pose0"]
            self.assertLess(math.hypot(p0[0] - 0.35, p0[1] - (-0.25)), 0.12)
            self.assertLess(abs(sl.wrap(p0[2] - math.radians(127.0))), math.radians(2.5))


if __name__ == "__main__":
    unittest.main()
