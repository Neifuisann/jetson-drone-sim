#!/usr/bin/env python3
"""High-res Gazebo Harmonic 3D render & capture tool for PX4 3-motor emergency landing.

Runs the compiled PX4 v1.17.0 3-motor FTC SITL (`gz_t810_loaded_full`, 3.097 kg) in the
isolated `jetson_wt_3motor` worktree (GZ_PARTITION=px4_3mot, UXRCE_PORT=8894,
ROS_DOMAIN_ID=44), spawns close-up high-resolution Gazebo Ogre2 cameras (`1280x720 @ 50 Hz`
hero + `640x360 @ 50 Hz` low-angle close-up), records synchronized Gazebo frames + PX4 ULog
telemetry, and composites:
  - 3motor_ftc_gazebo_3d.mp4          (1.0x real-time + 0.25x slow-mo with PiP & HUD)
  - 3motor_vs_baseline_gazebo_3d.mp4  (side-by-side Stock PX4 vs 3-Motor FTC)
  - 3motor_ftc_storyboard.png         (3x2 high-res Gazebo 3D keyframe sheet)
  - 3motor_vs_baseline_storyboard.png (2x4 side-by-side comparison sheet)
  - 3motor_ftc_preview.gif            (smooth 0.5x slow-mo animated GIF)

Usage:
  # Full capture + render (both FTC and baseline side-by-side):
  python3 scripts/render_3motor_gazebo.py --out-dir logs/3motor_land/render_3d

  # Launch live interactive Gazebo 3D GUI window (3-motor FTC):
  python3 scripts/render_3motor_gazebo.py --mode ftc --gui --out-dir logs/3motor_land/render_3d_gui

  # Re-render videos/storyboards from already-captured frames (no Gazebo launch):
  python3 scripts/render_3motor_gazebo.py --render-only --out-dir logs/3motor_land/render_3d
"""
import argparse
import bisect
import csv
import gc
import glob
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from e2e_3motor.sitl_driver import (  # noqa: E402
    MavlinkDriver,
    build_logger_topics_text,
    decode_gz_image,
)
from e2e_3motor.ulog_metrics import extract_ulog_metrics  # noqa: E402

PX4_BUILD = os.path.join(ROOT, "PX4-Autopilot/build/px4_sitl_default")
PX4_BIN = os.path.join(PX4_BUILD, "bin")
AGENT_BIN = os.path.join(ROOT, "install/agent/bin/MicroXRCEAgent")

GZ_PARTITION = os.environ.get("GZ_PARTITION", "px4_3mot")
GZ_IP = os.environ.get("GZ_IP", "127.0.0.1")
UXRCE_PORT = int(os.environ.get("UXRCE_PORT", "8894"))
ROS_DOMAIN_ID = int(os.environ.get("ROS_DOMAIN_ID", "44"))
PX4_INSTANCE = int(os.environ.get("PX4_INSTANCE", "0"))
PX4_SYS_AUTOSTART = int(os.environ.get("PX4_SYS_AUTOSTART", "4052"))
PX4_SIM_MODEL = os.environ.get("PX4_SIM_MODEL", "gz_t810_loaded_full")
PX4_GZ_WORLD = os.environ.get("PX4_GZ_WORLD", "indoor")

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _strip_ros_path(val: str) -> str:
    parts = [p for p in val.split(":") if p and not p.startswith("/opt/ros/") and "/ros2_ws" not in p]
    return ":".join(parts)


def _check_no_stray_sitl() -> None:
    for pat in ("[g]z sim", "px4_sitl_default/bin/[p]x4"):
        res = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            raise RuntimeError(
                f"Refusing to launch SITL: active process matches {pat!r} (pids: {res.stdout.strip()})"
            )


def _kill_partition_procs() -> None:
    def _pids_in_partition(pat: str) -> List[int]:
        res = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
        if res.returncode != 0:
            return []
        out: List[int] = []
        for tok in res.stdout.split():
            try:
                pid = int(tok)
                with open(f"/proc/{pid}/environ", "rb") as ef:
                    env_items = ef.read().split(b"\x00")
                if f"GZ_PARTITION={GZ_PARTITION}".encode() in env_items:
                    out.append(pid)
            except Exception:
                pass
        return out

    for pid in _pids_in_partition("[g]z sim"):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    for _ in range(8):
        if not _pids_in_partition("[g]z sim"):
            break
        time.sleep(0.5)
    for pat in ("[g]z sim", "px4_sitl_default/bin/[p]x4", f"[M]icroXRCEAgent udp4 -p {UXRCE_PORT}"):
        for pid in _pids_in_partition(pat):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def make_camera_sdf(
    model_name: str,
    topic: str,
    pos: Tuple[float, float, float],
    target: Tuple[float, float, float],
    width: int,
    height: int,
    hfov: float,
    rate_hz: float,
) -> str:
    dx = target[0] - pos[0]
    dy = target[1] - pos[1]
    dz = target[2] - pos[2]
    d_xy = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx)
    pitch = -math.atan2(dz, max(d_xy, 1e-6))
    return f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="{model_name}">
    <static>true</static>
    <pose>{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f} 0 {pitch:.5f} {yaw:.5f}</pose>
    <link name="link">
      <sensor name="{model_name}_sensor" type="camera">
        <always_on>true</always_on>
        <update_rate>{rate_hz}</update_rate>
        <topic>{topic}</topic>
        <camera>
          <horizontal_fov>{hfov:.4f}</horizontal_fov>
          <image>
            <width>{width}</width>
            <height>{height}</height>
            <format>R8G8B8</format>
          </image>
          <clip>
            <near>0.1</near>
            <far>40.0</far>
          </clip>
        </camera>
      </sensor>
    </link>
  </model>
</sdf>"""


class MultiCamRecorder:
    """Subscribes to Gazebo ground-truth odom + 1-2 high-res Ogre2 cameras and saves JPEG streams."""

    def __init__(self, world: str, cameras: Dict[str, Dict[str, Any]], out_dir: str):
        os.environ["GZ_PARTITION"] = GZ_PARTITION
        os.environ["GZ_IP"] = GZ_IP
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.entity_factory_pb2 import EntityFactory
        from gz.msgs10.image_pb2 import Image as GzImage
        from gz.msgs10.odometry_pb2 import Odometry
        from gz.transport13 import Node

        self.world = world
        self.out_dir = out_dir
        self.node = Node()
        self._lock = threading.Lock()
        self._closed = False
        self._recording = False
        self._latest_odom_t: float = 0.0
        self.odom_rows: List[Tuple[float, float, float, float, float, float, float, float, float, float]] = []
        self.cam_meta: Dict[str, List[Tuple[float, str]]] = {k: [] for k in cameras}
        self._cam_counts: Dict[str, int] = {k: 0 for k in cameras}
        self._seen_any: Dict[str, bool] = {k: False for k in cameras}
        self._subs: List[str] = []

        self._write_q: "queue.Queue[Optional[Tuple[str, float, np.ndarray]]]" = queue.Queue(maxsize=400)
        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

        self.node.subscribe(Odometry, "/sim/ground_truth/odom", self._on_odom)
        self._subs.append("/sim/ground_truth/odom")

        for cam_key, cfg in cameras.items():
            os.makedirs(os.path.join(out_dir, cam_key), exist_ok=True)
            req = EntityFactory()
            req.sdf = make_camera_sdf(
                model_name=cfg["model_name"],
                topic=cfg["topic"],
                pos=cfg["pos"],
                target=cfg["target"],
                width=cfg["width"],
                height=cfg["height"],
                hfov=cfg["hfov"],
                rate_hz=cfg["rate_hz"],
            )
            req.name = cfg["model_name"]
            req.allow_renaming = True
            ok, rep = self.node.request(f"/world/{world}/create", req, EntityFactory, Boolean, 4000)
            print(f"[render] Spawned {cfg['model_name']} -> ok={ok}, rep={getattr(rep, 'data', None)}", flush=True)
            self.node.subscribe(GzImage, cfg["topic"], self._make_cam_cb(cam_key))
            self._subs.append(cfg["topic"])

    def _on_odom(self, msg: Any) -> None:
        if self._closed:
            return
        t_s = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        p = msg.pose.position
        o = msg.pose.orientation
        lv = msg.twist.linear
        av = msg.twist.angular
        with self._lock:
            self._latest_odom_t = t_s
            self.odom_rows.append((t_s, p.x, p.y, p.z, o.w, o.x, o.y, o.z, lv.z, av.z))

    def _make_cam_cb(self, cam_key: str):
        def _cb(msg: Any) -> None:
            if self._closed:
                return
            self._seen_any[cam_key] = True
            if not self._recording:
                return
            t_s = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
            if t_s <= 0.0:
                with self._lock:
                    t_s = self._latest_odom_t
            arr = decode_gz_image(msg)
            if arr is None:
                return
            try:
                self._write_q.put_nowait((cam_key, float(t_s), arr.copy()))
            except queue.Full:
                pass

        return _cb

    def _writer_loop(self) -> None:
        while True:
            item = self._write_q.get()
            if item is None:
                break
            cam_key, t_s, rgb = item
            idx = self._cam_counts[cam_key]
            self._cam_counts[cam_key] = idx + 1
            rel_path = os.path.join(cam_key, f"frame_{idx:05d}.jpg")
            full_path = os.path.join(self.out_dir, rel_path)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(full_path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            with self._lock:
                self.cam_meta[cam_key].append((t_s, rel_path))

    def wait_cameras_ready(self, timeout_s: float = 15.0) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if all(self._seen_any.values()):
                return True
            time.sleep(0.2)
        return all(self._seen_any.values())

    def start_recording(self) -> None:
        self._recording = True

    def stop_recording(self) -> None:
        self._recording = False

    def close(self) -> None:
        if self._closed:
            return
        self._recording = False
        self._closed = True
        for topic in list(self._subs):
            try:
                self.node.unsubscribe(topic)
            except Exception:
                pass
        self._subs.clear()
        self._write_q.put(None)
        self._writer_thread.join(timeout=30.0)
        self.node = None

    def save_outputs(self) -> None:
        with self._lock:
            rows = list(self.odom_rows)
            meta = {k: list(v) for k, v in self.cam_meta.items()}
        with open(os.path.join(self.out_dir, "gt_odom.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "x_e", "y_n", "z_u", "qw", "qx", "qy", "qz", "vz_u", "wz"])
            w.writerows(rows)
        with open(os.path.join(self.out_dir, "frames_index.json"), "w") as f:
            json.dump(meta, f, indent=2)


def run_capture(
    case_name: str,
    ft_3mot_en: int,
    target_alt_m: float,
    fail_motor: int,
    out_dir: str,
    gui: bool = False,
) -> Dict[str, Any]:
    """Boot isolated PX4 SITL + Gazebo, fly case, record 50 Hz HD Gazebo cameras & ULog."""
    _check_no_stray_sitl()
    case_dir = os.path.join(out_dir, case_name)
    if os.path.exists(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(case_dir, exist_ok=True)

    wd = os.path.join(PX4_BUILD, "rootfs", str(PX4_INSTANCE))
    if os.path.exists(wd):
        shutil.rmtree(wd)
    os.makedirs(os.path.join(wd, "etc/logging"), exist_ok=True)
    os.makedirs(os.path.join(wd, "log"), exist_ok=True)

    etc_src = os.path.join(PX4_BUILD, "etc")
    for entry in os.listdir(etc_src):
        if entry == "logging":
            continue
        os.symlink(os.path.join(etc_src, entry), os.path.join(wd, "etc", entry))
    etc_log = os.path.join(etc_src, "logging")
    if os.path.isdir(etc_log):
        for entry in os.listdir(etc_log):
            os.symlink(os.path.join(etc_log, entry), os.path.join(wd, "etc/logging", entry))
    lt_path = os.path.join(wd, "etc/logging/logger_topics.txt")
    if os.path.lexists(lt_path):
        os.unlink(lt_path)
    with open(lt_path, "w") as f:
        f.write(build_logger_topics_text())

    # Prepare ROS-stripped environment for PX4 & MicroXRCEAgent
    clean_env = dict(os.environ)
    clean_env["PATH"] = _strip_ros_path(clean_env.get("PATH", ""))
    clean_env["LD_LIBRARY_PATH"] = _strip_ros_path(clean_env.get("LD_LIBRARY_PATH", ""))
    for k in ("ROS_DISTRO", "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "COLCON_PREFIX_PATH", "PYTHONPATH", "GZ_CONFIG_PATH"):
        clean_env.pop(k, None)
    clean_env["GZ_PARTITION"] = GZ_PARTITION
    clean_env["GZ_IP"] = GZ_IP
    clean_env["ROS_DOMAIN_ID"] = str(ROS_DOMAIN_ID)
    clean_env["ROS_LOCALHOST_ONLY"] = "1"
    clean_env["UXRCE_PORT"] = str(UXRCE_PORT)
    clean_env["PX4_UXRCE_DDS_PORT"] = str(UXRCE_PORT)
    clean_env["PX4_SYS_AUTOSTART"] = str(PX4_SYS_AUTOSTART)
    clean_env["PX4_SIM_MODEL"] = PX4_SIM_MODEL
    clean_env["PX4_GZ_WORLD"] = PX4_GZ_WORLD
    clean_env["PX4_PARAM_SDLOG_PROFILE"] = "139"
    clean_env["PX4_PARAM_UXRCE_DDS_SYNCT"] = "0"
    clean_env["PX4_PARAM_NAV_DLL_ACT"] = "0"

    if gui:
        # CRITICAL: px4-rc.gzsim checks [ -z "${HEADLESS}" ], so HEADLESS must be unset/empty for GUI!
        clean_env.pop("HEADLESS", None)
    else:
        clean_env["HEADLESS"] = "1"

    # Load gz_env.sh variables into px4_env
    gz_env_sh = os.path.join(PX4_BUILD, "rootfs/gz_env.sh")
    dump_cmd = f'set -a; source "{gz_env_sh}"; env -0'
    res = subprocess.run(["bash", "-c", dump_cmd], env=clean_env, capture_output=True, check=True)
    px4_env: Dict[str, str] = {}
    for item in res.stdout.split(b"\x00"):
        if b"=" in item:
            k_b, v_b = item.split(b"=", 1)
            px4_env[k_b.decode("utf-8", "replace")] = v_b.decode("utf-8", "replace")
    if gui:
        px4_env.pop("HEADLESS", None)
    else:
        px4_env["HEADLESS"] = "1"

    agent_env = dict(clean_env)
    agent_env["LD_LIBRARY_PATH"] = f"{ROOT}/install/agent/lib:" + agent_env.get("LD_LIBRARY_PATH", "")

    agent_log_f = open(os.path.join(case_dir, "agent.log"), "w")
    sitl_log_f = open(os.path.join(case_dir, "sitl.log"), "w")
    agent_proc: Optional[subprocess.Popen] = None
    px4_proc: Optional[subprocess.Popen] = None
    recorder: Optional[MultiCamRecorder] = None
    mav: Optional[MavlinkDriver] = None
    t_fail_cmd_s: Optional[float] = None

    try:
        print(f"[render] === Starting Gazebo 3D capture: {case_name} (FT_3MOT_EN={ft_3mot_en}, alt={target_alt_m} m, gui={gui}) ===", flush=True)
        agent_proc = subprocess.Popen([AGENT_BIN, "udp4", "-p", str(UXRCE_PORT)], env=agent_env, stdout=agent_log_f, stderr=subprocess.STDOUT)
        px4_proc = subprocess.Popen(
            [os.path.join(PX4_BIN, "px4"), "-i", str(PX4_INSTANCE), "-d"],
            cwd=os.path.join(PX4_BUILD, "rootfs"),
            env=px4_env,
            stdout=sitl_log_f,
            stderr=subprocess.STDOUT,
        )

        # Wait for PX4 boot
        ready = False
        sitl_log_path = os.path.join(case_dir, "sitl.log")
        for _ in range(90):
            if px4_proc.poll() is not None:
                break
            if os.path.isfile(sitl_log_path):
                with open(sitl_log_path, errors="ignore") as sf:
                    txt = sf.read()
                if "Startup script returned successfully" in txt:
                    pchk = subprocess.run(
                        [os.path.join(PX4_BIN, "px4-param"), "--instance", str(PX4_INSTANCE), "show", "-q", "SIM_VIB_H2"],
                        capture_output=True,
                        env=px4_env,
                    )
                    if pchk.returncode == 0:
                        ready = True
                        break
            time.sleep(1.0)
        if not ready:
            raise RuntimeError(f"PX4 SITL failed to boot for {case_name}; check {sitl_log_path}")
        time.sleep(2.0)

        mav = MavlinkDriver(f"udpin:0.0.0.0:{14540 + PX4_INSTANCE}", timeout_s=60.0)
        mav.pump(2.0)
        probe = mav.probe_m3_params()
        if not probe.get("has_ft_3mot") or not probe.get("has_sim_gz_fail"):
            raise RuntimeError(f"Missing 3-motor params in SITL build: {probe.get('missing')}")

        param_plan = {
            "SDLOG_PROFILE": 139,
            "UXRCE_DDS_SYNCT": 0,
            "NAV_DLL_ACT": 0,
            "COM_RC_IN_MODE": 1,
            "COM_RCL_EXCEPT": 4,
            "COM_OF_LOSS_T": 10.0,
            "MPC_THR_HOVER": 0.44,
            "EKF2_OF_POS_X": -0.20,
            "EKF2_RNG_POS_X": -0.20,
            "GF_MAX_VER_DIST": 0.0 if target_alt_m > 1.4 else 1.5,
            "EKF2_RNG_A_HMAX": 12.0 if target_alt_m >= 3.5 else 5.0,
            "SIM_VIB_ACC": 0.0,
            "SIM_VIB_GYR": 0.0,
            "FT_3MOT_EN": ft_3mot_en,
            "SIM_GZ_FAIL_MOT": 0,
            "SIM_GZ_FAIL_LVL": 0.0,
            "SIM_GZ_FAIL_TAU": 0.175,
            "SIM_GZ_FAIL_TEL": 0,
        }
        for k, v in param_plan.items():
            mav.param_set(k, v)

        # Spawn Gazebo 3D cameras
        if ft_3mot_en == 1:
            cameras = {
                "hero": {
                    "model_name": "render_hero_cam",
                    "topic": "/sim/render/hero/image",
                    "pos": (-2.70, -2.40, 1.45),
                    "target": (0.05, -0.02, 1.05),
                    "width": 1280,
                    "height": 720,
                    "hfov": 1.08,
                    "rate_hz": 50.0,
                },
                "closeup": {
                    "model_name": "render_closeup_cam",
                    "topic": "/sim/render/closeup/image",
                    "pos": (1.55, -1.55, 0.36),
                    "target": (0.05, -0.05, 0.50),
                    "width": 640,
                    "height": 360,
                    "hfov": 0.96,
                    "rate_hz": 50.0,
                },
            }
        else:
            cameras = {
                "hero": {
                    "model_name": "render_hero_cam",
                    "topic": "/sim/render/hero/image",
                    "pos": (-3.55, -3.15, 1.85),
                    "target": (0.0, 0.0, 0.95),
                    "width": 1280,
                    "height": 720,
                    "hfov": 1.24,
                    "rate_hz": 50.0,
                },
            }

        recorder = MultiCamRecorder(PX4_GZ_WORLD, cameras, case_dir)
        cams_ok = recorder.wait_cameras_ready(timeout_s=15.0)
        print(f"[render] Cameras ready={cams_ok}", flush=True)

        # Settle EKF2
        mav.pump(10.0)
        settle_end = (mav.boot_s or 0.0) + 12.0
        while (mav.boot_s or 0.0) < settle_end:
            p_ned = mav.pos_ned
            v_ned = mav.vel_ned
            if p_ned is not None and abs(float(p_ned[2])) < 0.35 and (v_ned is None or abs(float(v_ned[2])) < 0.15):
                break
            mav.pump(0.5)

        start_pos = mav.pos_ned or (0.0, 0.0, 0.0)
        sp_x, sp_y, sp_z = start_pos[0], start_pos[1], start_pos[2] - target_alt_m
        sp_yaw = mav.yaw_rad

        def publish_sp(_boot_s: float) -> None:
            mav.send_pos_target_ned(sp_x, sp_y, sp_z, 0.0, 0.0, 0.0, sp_yaw, 0.0, False, False)

        # Arm & climb in Offboard
        mav.pump(1.5, sp_cb=publish_sp)
        for _ in range(15):
            mav.cmd(mav.mavutil.mavlink.MAV_CMD_DO_SET_MODE, 1, 6)
            mav.cmd(mav.mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            mav.pump(1.0, sp_cb=publish_sp)
            if mav.armed:
                break
        if not mav.armed:
            raise RuntimeError(f"[{case_name}] Failed to arm")

        print(f"[render] Armed! Climbing to {target_alt_m:.2f} m...", flush=True)
        climb_deadline = (mav.boot_s or 0.0) + 35.0
        while (mav.boot_s or 0.0) < climb_deadline:
            mav.pump(0.2, sp_cb=publish_sp)
            if mav.pos_ned is not None and (start_pos[2] - mav.pos_ned[2]) >= (target_alt_m - 0.18):
                break

        # Hold 1.0 s before starting capture, then record 2.2 s of steady 4-motor hover before failure!
        mav.pump(1.0, sp_cb=publish_sp)
        print(f"[render] Recording 50 Hz Gazebo 3D cameras (steady 4-motor hover)...", flush=True)
        recorder.start_recording()
        mav.pump(2.2, sp_cb=publish_sp)

        # Inject Motor Failure!
        t_fail_cmd_s = mav.boot_s
        print(f"[render] Injecting Motor {fail_motor} failure at sim t={t_fail_cmd_s:.3f} s!", flush=True)
        mav.param_set("SIM_GZ_FAIL_MOT", fail_motor, mav.mavutil.mavlink.MAV_PARAM_TYPE_INT32)

        if ft_3mot_en == 1:
            wait_end = (mav.boot_s or 0.0) + 12.0
            while mav.armed and (mav.boot_s or 0.0) < wait_end:
                mav.pump(0.1)
            print(f"[render] Disarmed at sim t={mav.boot_s:.3f} s; holding 2.0 s settled...", flush=True)
            mav.pump(2.0)
        else:
            # Baseline unpatched: record 4.8 s after failure (full flip + impact + bounce/tumble)
            mav.pump(4.8)

        recorder.stop_recording()
        if gui:
            print("[render] GUI mode: keeping Gazebo open 8 s for live inspection...", flush=True)
            time.sleep(8.0)

        recorder.close()
        recorder.save_outputs()
        recorder = None
        if mav is not None:
            mav.m.close()
            mav = None

        # Stop PX4 logger cleanly so .ulg flushes
        subprocess.run(
            [os.path.join(PX4_BIN, "px4-logger"), "--instance", str(PX4_INSTANCE), "stop"],
            env=px4_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        time.sleep(1.0)
    finally:
        if recorder is not None:
            try:
                recorder.close()
                recorder.save_outputs()
            except Exception:
                pass
        if mav is not None:
            try:
                mav.m.close()
            except Exception:
                pass
        try:
            subprocess.run(
                [os.path.join(PX4_BIN, "px4-shutdown"), "--instance", str(PX4_INSTANCE)],
                env=px4_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            pass
        for proc in (px4_proc, agent_proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        _kill_partition_procs()
        agent_log_f.close()
        sitl_log_f.close()
        gc.collect()

    # Copy newest .ulg
    ulg_files = sorted(glob.glob(os.path.join(wd, "log/**/*.ulg"), recursive=True), key=os.path.getmtime)
    if not ulg_files:
        raise RuntimeError(f"No .ulg produced in {wd}/log")
    ulg_dst = os.path.join(case_dir, f"{case_name}.ulg")
    shutil.copy2(ulg_files[-1], ulg_dst)

    metrics = extract_ulog_metrics(
        ulg_dst,
        case_id=case_name,
        tier="render_3d",
        feature="F5",
        mode="sitl",
        fail_motor_1based=fail_motor,
        t_fail_hint=t_fail_cmd_s,
        expect_fault=True,
        is_baseline=(ft_3mot_en == 0),
    )
    metrics["t_fail_cmd_s"] = t_fail_cmd_s
    metrics["ft_3mot_en"] = ft_3mot_en
    metrics["target_alt_m"] = target_alt_m
    with open(os.path.join(case_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(
        f"[render] Done {case_name}: det={metrics.get('detection_latency_ms')} ms, "
        f"cut_vs_td={metrics.get('cut_to_touchdown_ms')} ms, td_vz={metrics.get('touchdown_vz_mps')} m/s, "
        f"final_tilt={metrics.get('final_tilt_deg')} deg, wz={metrics.get('steady_yaw_rate_rad_s')} rad/s",
        flush=True,
    )
    return metrics


# =============================================================================
# Post-Processing: Synchronized Telemetry + HD Video + Slow-Mo + Storyboards
# =============================================================================
class TelemetryTrack:
    """Fast time-indexed lookup over PX4 ULog ground truth, motors, failure status, and armed state."""

    def __init__(self, ulg_path: str, metrics: Dict[str, Any]):
        from pyulog import ULog

        u = ULog(ulg_path)
        self.metrics = metrics

        def _get(name: str):
            ds = [d for d in u.data_list if d.name == name]
            return ds[0].data if ds else None

        lpg = _get("vehicle_local_position_groundtruth")
        self.pos_t = lpg["timestamp"] * 1e-6
        self.agl = -lpg["z"]
        self.vz = lpg["vz"]  # NED (+down)
        self.pos_x = lpg["x"]
        self.pos_y = lpg["y"]

        att = _get("vehicle_attitude_groundtruth")
        self.att_t = att["timestamp"] * 1e-6
        q0, q1, q2, q3 = att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]
        # Body Z-axis in NED: cos(tilt) = 1 - 2*(q1^2 + q2^2)
        cos_tilt = np.clip(1.0 - 2.0 * (q1 * q1 + q2 * q2), -1.0, 1.0)
        self.tilt_deg = np.degrees(np.arccos(cos_tilt))

        ang = _get("vehicle_angular_velocity")
        self.ang_t = ang["timestamp"] * 1e-6
        self.wz = ang["xyz[2]"]  # rad/s

        mot = _get("actuator_motors")
        self.mot_t = mot["timestamp"] * 1e-6
        self.motors = np.vstack([
            np.nan_to_num(mot[f"control[{i}]"], nan=0.0) for i in range(4)
        ])

        fd = _get("failure_detector_status")
        if fd is not None:
            self.fd_t = fd["timestamp"] * 1e-6
            self.fd_mask = fd["motor_failure_mask"]
        else:
            self.fd_t = np.array([0.0])
            self.fd_mask = np.array([0])

        arm = _get("actuator_armed")
        if arm is not None:
            self.arm_t = arm["timestamp"] * 1e-6
            self.armed = arm["armed"]
        else:
            self.arm_t = np.array([0.0])
            self.armed = np.array([1])

    def _interp(self, ts: np.ndarray, vals: np.ndarray, t: float) -> float:
        return float(np.interp(t, ts, vals))

    def _step(self, ts: np.ndarray, vals: np.ndarray, t: float) -> int:
        idx = int(np.searchsorted(ts, t, side="right")) - 1
        idx = max(0, min(idx, len(vals) - 1))
        return int(vals[idx])

    def sample(self, t_s: float) -> Dict[str, Any]:
        agl = max(0.0, self._interp(self.pos_t, self.agl, t_s))
        vz_down = self._interp(self.pos_t, self.vz, t_s)
        tilt = self._interp(self.att_t, self.tilt_deg, t_s)
        wz = self._interp(self.ang_t, self.wz, t_s)
        m_cmds = [float(np.clip(self._interp(self.mot_t, self.motors[i], t_s), 0.0, 1.0)) for i in range(4)]
        fd_mask = self._step(self.fd_t, self.fd_mask, t_s)
        armed = self._step(self.arm_t, self.armed, t_s)
        return {
            "t_s": t_s,
            "agl_m": agl,
            "vz_down": vz_down,
            "tilt_deg": tilt,
            "wz_rad_s": wz,
            "motors": m_cmds,
            "fd_mask": fd_mask,
            "armed": armed,
        }


def _phase_info(
    t_s: float,
    tel: Dict[str, Any],
    metrics: Dict[str, Any],
    is_ftc: bool,
) -> Tuple[str, Tuple[int, int, int]]:
    t_fail = float(metrics.get("t_fail_s") or metrics.get("t_fail_cmd_s") or 0.0)
    t_det = metrics.get("t_detect_s")
    t_cut = metrics.get("t_cut_s")
    t_td = metrics.get("t_touchdown_s")

    if t_s < t_fail:
        return "4-MOTOR HOVER", (38, 166, 91)
    if not is_ftc:
        if t_td is not None and t_s >= float(t_td):
            return "CRASHED / FLIPPED", (217, 48, 37)
        return "M1 FAIL — UNCONTROLLED TUMBLE", (217, 48, 37)
    if t_td is not None and t_s >= float(t_td):
        return "UPRIGHT TOUCHDOWN — SAFE", (34, 197, 94)
    if t_cut is not None and t_s >= float(t_cut):
        return "PROACTIVE CUT (MOTORS 0%)", (245, 158, 11)
    if (t_det is not None and t_s >= float(t_det)) or tel["fd_mask"] > 0:
        return "3-MOTOR FTC SPINNING DESCENT", (14, 165, 233)
    return "M1 FAULT INJECTED (DETECTING)", (239, 68, 68)


def _lookup_frame(frames: List[Tuple[float, str]], base_dir: str, t_s: float) -> Tuple[float, Image.Image]:
    ts = [f[0] for f in frames]
    idx = bisect.bisect_left(ts, t_s)
    if idx <= 0:
        pick = 0
    elif idx >= len(frames):
        pick = len(frames) - 1
    else:
        pick = idx if abs(ts[idx] - t_s) < abs(ts[idx - 1] - t_s) else idx - 1
    ft, rel = frames[pick]
    img = Image.open(os.path.join(base_dir, rel)).convert("RGB")
    return ft, img


def draw_hero_hud(
    hero_img: Image.Image,
    closeup_img: Optional[Image.Image],
    tel: Dict[str, Any],
    metrics: Dict[str, Any],
    speed_label: str,
    is_ftc: bool = True,
) -> Image.Image:
    """Composite crisp translucent HUD + optional low-angle close-up PiP onto 1280x720 frame."""
    W, H = hero_img.size
    canvas = hero_img.convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_title = _font(FONT_BOLD, 16)
    f_badge = _font(FONT_BOLD, 14)
    f_mono = _font(FONT_MONO, 15)
    f_small = _font(FONT_BOLD, 12)
    f_tiny = _font(FONT_BOLD, 11)

    t_fail = float(metrics.get("t_fail_s") or metrics.get("t_fail_cmd_s") or 0.0)
    dt_fail = tel["t_s"] - t_fail
    phase_txt, phase_rgb = _phase_info(tel["t_s"], tel, metrics, is_ftc)

    # Top bar
    draw.rectangle([0, 0, W, 46], fill=(12, 16, 24, 195))
    title_str = (
        "GAZEBO 3D — 3-MOTOR FTC LANDING (T810 3.1 kg, PX4 v1.17.0)"
        if is_ftc
        else "GAZEBO 3D — STOCK PX4 BASELINE (T810 3.1 kg, FT_3MOT_EN=0)"
    )
    draw.text((16, 13), title_str, fill=(242, 246, 252, 255), font=f_title)

    # Speed pill
    is_slow = "SLOW" in speed_label.upper()
    sp_bg = (217, 119, 6, 235) if is_slow else (37, 99, 235, 225)
    sb_w = int(draw.textlength(speed_label, font=f_badge)) + 20
    # Phase pill
    ph_w = int(draw.textlength(phase_txt, font=f_badge)) + 22
    ph_x0 = W - 14 - ph_w
    sp_x0 = ph_x0 - 10 - sb_w
    draw.rounded_rectangle([sp_x0, 9, sp_x0 + sb_w, 37], radius=6, fill=sp_bg)
    draw.text((sp_x0 + 10, 14), speed_label, fill=(255, 255, 255, 255), font=f_badge)

    draw.rounded_rectangle([ph_x0, 9, ph_x0 + ph_w, 37], radius=6, fill=(*phase_rgb, 235))
    draw.text((ph_x0 + 11, 14), phase_txt, fill=(255, 255, 255, 255), font=f_badge)

    # Bottom-right Close-up PiP (show when drone enters low-angle camera FOV: AGL <= 1.15 m)
    if closeup_img is not None and tel["agl_m"] <= 1.15:
        pip_w, pip_h = 384, 216
        pip_x = W - pip_w - 16
        pip_y = H - 64 - pip_h - 14
        pip_resized = closeup_img.resize((pip_w, pip_h), Image.Resampling.LANCZOS).convert("RGBA")
        canvas.paste(pip_resized, (pip_x, pip_y))
        draw.rectangle([pip_x - 2, pip_y - 2, pip_x + pip_w + 2, pip_y + pip_h + 2], outline=(*phase_rgb, 235), width=2)
        draw.rectangle([pip_x, pip_y, pip_x + 210, pip_y + 22], fill=(12, 16, 24, 205))
        draw.text((pip_x + 8, pip_y + 4), "LOW-ANGLE CLOSE-UP CAM", fill=(235, 242, 252, 255), font=f_tiny)

    # Bottom telemetry bar
    bar_y0 = H - 62
    draw.rectangle([0, bar_y0, W, H], fill=(12, 16, 24, 205))

    sign_s = "+" if dt_fail >= 0 else "-"
    tele_str = (
        f"t-t_fail: {sign_s}{abs(dt_fail):5.2f} s  |  "
        f"AGL: {tel['agl_m']:4.2f} m  |  "
        f"Vz: {tel['vz_down']:+5.2f} m/s  |  "
        f"Tilt: {tel['tilt_deg']:5.1f} deg  |  "
        f"Spin wz: {tel['wz_rad_s']:+5.1f} rad/s"
    )
    draw.text((16, bar_y0 + 10), tele_str, fill=(242, 246, 252, 255), font=f_mono)

    # Second subtle line: verified summary highlights
    det_ms = metrics.get("detection_latency_ms")
    cut_ms = metrics.get("cut_to_touchdown_ms")
    td_vz = metrics.get("touchdown_vz_mps")
    ftilt = metrics.get("final_tilt_deg")
    if is_ftc:
        sub_str = (
            f"Sensorless detect: {det_ms:.0f} ms  •  Proactive cut: {abs(cut_ms):.0f} ms pre-TD ({metrics.get('cut_alt_m', 0):.2f} m)  •  "
            f"Touchdown Vz: {td_vz:.2f} m/s  •  Final tilt: {ftilt:.2f} deg  •  Ground prop spin: 0%"
            if (det_ms is not None and cut_ms is not None and td_vz is not None and ftilt is not None)
            else "3-Motor Reduced-Attitude FTC + Proactive Ground Cut"
        )
    else:
        sub_str = (
            f"Unpatched Stock PX4: Touchdown Vz: {td_vz:.2f} m/s  •  Final tilt: {ftilt:.1f} deg  •  Motors keep spinning after crash"
            if (td_vz is not None and ftilt is not None)
            else "Unpatched Stock PX4 Baseline (FT_3MOT_EN=0)"
        )
    draw.text((16, bar_y0 + 36), sub_str, fill=(176, 190, 210, 255), font=f_small)

    # 4-Motor bar widget on bottom right
    mw_x0 = W - 236
    t_cut = metrics.get("t_cut_s")
    is_cut = (is_ftc and t_cut is not None and tel["t_s"] >= float(t_cut)) or (tel["armed"] == 0)
    for i in range(4):
        bx = mw_x0 + i * 56
        by_top = bar_y0 + 8
        by_bot = H - 20
        bar_h = by_bot - by_top
        draw.rectangle([bx, by_top, bx + 44, by_bot], fill=(34, 42, 56, 230), outline=(90, 104, 126, 220), width=1)
        m1_failed = (i == 0 and tel["t_s"] >= t_fail)
        if m1_failed:
            draw.rectangle([bx + 1, by_top + 1, bx + 43, by_bot - 1], fill=(185, 28, 28, 220))
            draw.text((bx + 7, by_top + 10), "FAIL", fill=(255, 255, 255, 255), font=f_tiny)
        elif is_cut:
            draw.text((bx + 9, by_top + 10), "CUT", fill=(251, 191, 36, 255), font=f_tiny)
        else:
            val = float(tel["motors"][i])
            fill_h = int(round(val * (bar_h - 2)))
            col = (34, 197, 94, 235) if tel["t_s"] < t_fail else (56, 189, 248, 235)
            if fill_h > 0:
                draw.rectangle([bx + 1, by_bot - 1 - fill_h, bx + 43, by_bot - 1], fill=col)
            draw.text((bx + 8, by_top + 10), f"{int(round(val*100)):2d}%", fill=(255, 255, 255, 255), font=f_tiny)
        lbl_col = (248, 113, 113, 255) if m1_failed else (220, 230, 245, 255)
        draw.text((bx + 13, by_bot + 3), f"M{i+1}", fill=lbl_col, font=f_tiny)

    out = Image.alpha_composite(canvas, overlay).convert("RGB")
    return out


def _open_mp4(path: str, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w
    raise RuntimeError(f"Failed to open VideoWriter for {path}")


def render_ftc_video_and_assets(out_dir: str) -> Dict[str, str]:
    ftc_dir = os.path.join(out_dir, "ftc_1p8m_m1")
    metrics = json.load(open(os.path.join(ftc_dir, "metrics.json")))
    frames_idx = json.load(open(os.path.join(ftc_dir, "frames_index.json")))
    hero_frames: List[Tuple[float, str]] = [(float(t), p) for t, p in frames_idx["hero"]]
    close_frames: List[Tuple[float, str]] = [(float(t), p) for t, p in frames_idx.get("closeup", [])]
    tel_track = TelemetryTrack(os.path.join(ftc_dir, "ftc_1p8m_m1.ulg"), metrics)

    t_fail = float(metrics.get("t_fail_s") or metrics["t_fail_cmd_s"])
    t_td = float(metrics.get("t_touchdown_s") or (t_fail + 3.0))
    t_cut = float(metrics.get("t_cut_s") or (t_td - 0.05))
    t_det = float(metrics.get("t_detect_s") or (t_fail + 0.10))

    t_min = hero_frames[0][0]
    t_max = hero_frames[-1][0]

    # 1) Main HD Video: 1.0x Real-Time + 0.25x Slow-Motion Replay
    mp4_path = os.path.join(out_dir, "3motor_ftc_gazebo_3d.mp4")
    fps = 30.0
    writer = _open_mp4(mp4_path, fps, (1280, 720))

    # Part A: 1.0x real-time (t_fail - 1.6 s .. t_td + 1.6 s)
    rt_start = max(t_min, t_fail - 1.6)
    rt_end = min(t_max, t_td + 1.6)
    n_rt = int(round((rt_end - rt_start) * fps))
    print(f"[render] Writing FTC 1.0x real-time ({n_rt} frames, {rt_end - rt_start:.2f} s)...", flush=True)
    for k in range(n_rt + 1):
        t_cur = rt_start + k / fps
        _, h_img = _lookup_frame(hero_frames, ftc_dir, t_cur)
        c_img = _lookup_frame(close_frames, ftc_dir, t_cur)[1] if close_frames else None
        tel = tel_track.sample(t_cur)
        comp = draw_hero_hud(h_img, c_img, tel, metrics, "1.0x REAL-TIME", is_ftc=True)
        writer.write(cv2.cvtColor(np.array(comp), cv2.COLOR_RGB2BGR))

    # Brief 0.6 s title card transition into slow-mo
    card = Image.new("RGB", (1280, 720), (14, 19, 29))
    cd = ImageDraw.Draw(card)
    cd.text((310, 310), "0.25x SLOW-MOTION REPLAY", fill=(251, 191, 36), font=_font(FONT_BOLD, 44))
    cd.text(
        (255, 376),
        "Motor 1 Failure  →  Sensorless Detect  →  3-Motor FTC  →  Proactive Cut  →  Upright Landing",
        fill=(210, 224, 240),
        font=_font(FONT_REG, 19),
    )
    card_bgr = cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR)
    for _ in range(int(round(0.9 * fps))):
        writer.write(card_bgr)

    # Part B: 0.25x slow-motion (t_fail - 0.30 s .. t_td + 0.55 s)
    sm_start = max(t_min, t_fail - 0.30)
    sm_end = min(t_max, t_td + 0.55)
    slow_factor = 0.25
    n_sm = int(round(((sm_end - sm_start) / slow_factor) * fps))
    print(f"[render] Writing FTC 0.25x slow-motion ({n_sm} frames, {(sm_end - sm_start)/slow_factor:.2f} s video)...", flush=True)
    gif_frames: List[Image.Image] = []
    for k in range(n_sm + 1):
        t_cur = sm_start + (k / fps) * slow_factor
        _, h_img = _lookup_frame(hero_frames, ftc_dir, t_cur)
        c_img = _lookup_frame(close_frames, ftc_dir, t_cur)[1] if close_frames else None
        tel = tel_track.sample(t_cur)
        comp = draw_hero_hud(h_img, c_img, tel, metrics, "0.25x SLOW-MO", is_ftc=True)
        writer.write(cv2.cvtColor(np.array(comp), cv2.COLOR_RGB2BGR))
        # Sample every 4th slow-mo frame for a ~0.5x smooth compact GIF (15 fps playback)
        if k % 4 == 0:
            gif_frames.append(comp.resize((640, 360), Image.Resampling.LANCZOS).quantize(colors=160, method=Image.Quantize.MEDIANCUT))
    writer.release()

    # Save animated GIF (smooth 0.5x speed at ~15 fps)
    gif_path = os.path.join(out_dir, "3motor_ftc_preview.gif")
    if gif_frames:
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=67,
            loop=0,
            optimize=True,
        )

    # 2) High-res 3x2 Gazebo 3D Storyboard PNG
    sb_path = os.path.join(out_dir, "3motor_ftc_storyboard.png")
    key_specs = [
        ("1. Steady 4-Motor Hover", t_fail - 0.45, False),
        (f"2. M1 Fail & Detect (+{(t_det - t_fail)*1000:.0f} ms)", t_det + 0.02, False),
        ("3. 3-Motor FTC Spin Engaged", t_fail + 0.85, False),
        ("4. Controlled Braking Descent", t_fail + 2.05, True),
        (f"5. Proactive Cut ({abs(t_cut - t_td)*1000:.0f} ms pre-TD)", t_cut + 0.01, True),
        ("6. Upright Touchdown & Settled", t_td + 0.60, True),
    ]
    pw, ph = 620, 349
    pad = 16
    hdr_h = 74
    cap_h = 56
    W_sb = pad * 4 + pw * 3
    H_sb = hdr_h + pad * 3 + (ph + cap_h) * 2
    sb = Image.new("RGB", (W_sb, H_sb), (15, 20, 30))
    sd = ImageDraw.Draw(sb)

    det_ms = metrics.get("detection_latency_ms", 0.0)
    cut_ms = metrics.get("cut_to_touchdown_ms", 0.0)
    cut_alt = metrics.get("cut_alt_m", 0.0)
    td_vz = metrics.get("touchdown_vz_mps", 0.0)
    ftilt = metrics.get("final_tilt_deg", 0.0)
    wz_ss = metrics.get("steady_yaw_rate_rad_s", 0.0)
    drift = metrics.get("xy_drift_m", 0.0)
    sd.text(
        (pad, 14),
        "GAZEBO HARMONIC 3D RENDER — 3-MOTOR EMERGENCY SPINNING LANDING (T810 3.1 kg, PX4 v1.17.0)",
        fill=(244, 248, 255),
        font=_font(FONT_BOLD, 24),
    )
    sd.text(
        (pad, 46),
        f"Hover 1.80 m → M1 cut (0% thrust)  |  Detect: {det_ms:.0f} ms  |  Cut: {cut_ms:+.0f} ms pre-TD ({cut_alt:.2f} m AGL)  |  "
        f"TD Vz: {td_vz:.2f} m/s  |  Final tilt: {ftilt:.2f} deg  |  Spin wz: {wz_ss:.1f} rad/s  |  XY drift: {drift:.2f} m",
        fill=(158, 210, 255),
        font=_font(FONT_REG, 15),
    )

    for idx, (label, t_target, add_pip) in enumerate(key_specs):
        row = idx // 3
        col = idx % 3
        x0 = pad + col * (pw + pad)
        y0 = hdr_h + pad + row * (ph + cap_h + pad)
        t_clamped = max(t_min, min(t_max, t_target))
        _, h_img = _lookup_frame(hero_frames, ftc_dir, t_clamped)
        tile = h_img.resize((pw, ph), Image.Resampling.LANCZOS)
        if add_pip and close_frames:
            _, c_img = _lookup_frame(close_frames, ftc_dir, t_clamped)
            pip = c_img.resize((224, 126), Image.Resampling.LANCZOS)
            tile.paste(pip, (pw - 224 - 8, ph - 126 - 8))
            tdraw = ImageDraw.Draw(tile)
            tdraw.rectangle([pw - 224 - 9, ph - 126 - 9, pw - 7, ph - 7], outline=(245, 158, 11), width=2)
            tdraw.rectangle([pw - 224 - 8, ph - 126 - 8, pw - 96, ph - 126 + 10], fill=(12, 16, 24))
            tdraw.text((pw - 220, ph - 125), "CLOSE-UP CAM", fill=(255, 220, 140), font=_font(FONT_BOLD, 10))

        tel = tel_track.sample(t_clamped)
        _, phase_rgb = _phase_info(t_clamped, tel, metrics, is_ftc=True)
        sb.paste(tile, (x0, y0))
        sd.rectangle([x0 - 1, y0 - 1, x0 + pw + 1, y0 + ph + cap_h], outline=phase_rgb, width=2)
        sd.rectangle([x0, y0 + ph, x0 + pw, y0 + ph + cap_h], fill=(22, 29, 43))
        dt_s = t_clamped - t_fail
        sign_s = "+" if dt_s >= 0 else "-"
        sd.text((x0 + 10, y0 + ph + 7), f"{label}   [t_fail {sign_s}{abs(dt_s):.2f} s]", fill=(245, 248, 255), font=_font(FONT_BOLD, 15))
        m_parts = []
        for i in range(4):
            if i == 0 and t_clamped >= t_fail:
                m_parts.append(f"M{i+1}:FAIL")
            else:
                pct = int(round(tel["motors"][i] * 100))
                m_parts.append(f"M{i+1}:{pct:d}%")
        m_str = " ".join(m_parts)
        sd.text(
            (x0 + 10, y0 + ph + 30),
            f"AGL {tel['agl_m']:.2f} m | Vz {tel['vz_down']:+.2f} m/s | Tilt {tel['tilt_deg']:.1f}° | wz {tel['wz_rad_s']:+.1f} r/s | {m_str}",
            fill=(185, 200, 222),
            font=_font(FONT_MONO, 11),
        )

    sb.save(sb_path, optimize=True)
    return {
        "ftc_mp4": mp4_path,
        "ftc_gif": gif_path,
        "ftc_storyboard": sb_path,
    }


def _center_crop_half(img: Image.Image, out_w: int, out_h: int) -> Image.Image:
    """Crop a 16:9 image around its center to match target aspect ratio cleanly."""
    sw, sh = img.size
    target_ar = out_w / out_h
    cur_ar = sw / sh
    if cur_ar > target_ar:
        new_w = int(round(sh * target_ar))
        x0 = (sw - new_w) // 2
        crop = img.crop((x0, 0, x0 + new_w, sh))
    else:
        new_h = int(round(sw / target_ar))
        y0 = (sh - new_h) // 2
        crop = img.crop((0, y0, sw, y0 + new_h))
    return crop.resize((out_w, out_h), Image.Resampling.LANCZOS)


def render_comparison_assets(out_dir: str) -> Dict[str, str]:
    base_dir = os.path.join(out_dir, "base_1p8m_m1")
    ftc_dir = os.path.join(out_dir, "ftc_1p8m_m1")
    if not (os.path.isdir(base_dir) and os.path.isdir(ftc_dir)):
        return {}

    m_base = json.load(open(os.path.join(base_dir, "metrics.json")))
    m_ftc = json.load(open(os.path.join(ftc_dir, "metrics.json")))
    f_base = [(float(t), p) for t, p in json.load(open(os.path.join(base_dir, "frames_index.json")))["hero"]]
    f_ftc = [(float(t), p) for t, p in json.load(open(os.path.join(ftc_dir, "frames_index.json")))["hero"]]
    tel_base = TelemetryTrack(os.path.join(base_dir, "base_1p8m_m1.ulg"), m_base)
    tel_ftc = TelemetryTrack(os.path.join(ftc_dir, "ftc_1p8m_m1.ulg"), m_ftc)

    tf_base = float(m_base.get("t_fail_s") or m_base["t_fail_cmd_s"])
    tf_ftc = float(m_ftc.get("t_fail_s") or m_ftc["t_fail_cmd_s"])

    def _compose_split(dt_s: float, speed_label: str) -> Image.Image:
        W, H = 1280, 720
        top_h = 48
        bot_h = 68
        pane_h = H - top_h - bot_h
        pane_w = 638

        tb = max(f_base[0][0], min(f_base[-1][0], tf_base + dt_s))
        tf = max(f_ftc[0][0], min(f_ftc[-1][0], tf_ftc + dt_s))
        _, ib = _lookup_frame(f_base, base_dir, tb)
        _, it = _lookup_frame(f_ftc, ftc_dir, tf)
        lb = _center_crop_half(ib, pane_w, pane_h)
        rt = _center_crop_half(it, pane_w, pane_h)

        tel_b = tel_base.sample(tb)
        tel_f = tel_ftc.sample(tf)

        canvas = Image.new("RGB", (W, H), (14, 18, 28))
        canvas.paste(lb, (0, top_h))
        canvas.paste(rt, (pane_w + 4, top_h))
        d = ImageDraw.Draw(canvas)
        d.rectangle([pane_w, top_h, pane_w + 4, H - bot_h], fill=(240, 244, 252))

        sign_s = "+" if dt_s >= 0 else "-"
        d.text(
            (16, 12),
            f"GAZEBO 3D COMPARISON (1.8 m HOVER, MOTOR 1 CUT)   |   t - t_fail = {sign_s}{abs(dt_s):4.2f} s",
            fill=(244, 248, 255),
            font=_font(FONT_BOLD, 20),
        )
        sp_col = (217, 119, 6) if "SLOW" in speed_label else (37, 99, 235)
        d.rounded_rectangle([W - 190, 9, W - 14, 39], radius=6, fill=sp_col)
        d.text((W - 176, 15), speed_label, fill=(255, 255, 255), font=_font(FONT_BOLD, 15))

        # Left label pill (dynamic width)
        f_pill = _font(FONT_BOLD, 12)
        pb_txt, pb_col = _phase_info(tb, tel_b, m_base, is_ftc=False)
        lb_str = f"STOCK PX4 (FT_3MOT_EN=0) — {pb_txt}"
        lb_w = int(d.textlength(lb_str, font=f_pill)) + 20
        d.rounded_rectangle([12, top_h + 10, 12 + lb_w, top_h + 38], radius=5, fill=(185, 28, 28))
        d.text((22, top_h + 16), lb_str, fill=(255, 255, 255), font=f_pill)

        # Right label pill (dynamic width)
        pf_txt, pf_col = _phase_info(tf, tel_f, m_ftc, is_ftc=True)
        rt_str = f"3-MOTOR FTC (FT_3MOT_EN=1) — {pf_txt}"
        rt_w = int(d.textlength(rt_str, font=f_pill)) + 20
        d.rounded_rectangle([pane_w + 16, top_h + 10, pane_w + 16 + rt_w, top_h + 38], radius=5, fill=pf_col)
        d.text((pane_w + 26, top_h + 16), rt_str, fill=(255, 255, 255), font=f_pill)

        # Bottom telemetry left & right
        by = H - bot_h
        d.text(
            (14, by + 10),
            f"AGL: {tel_b['agl_m']:4.2f} m | Vz: {tel_b['vz_down']:+5.2f} m/s | Tilt: {tel_b['tilt_deg']:5.1f}° | wz: {tel_b['wz_rad_s']:+5.1f} r/s",
            fill=(254, 202, 202),
            font=_font(FONT_MONO, 13),
        )
        d.text(
            (14, by + 36),
            f"Outcome: FLIP / CRASH (TD Vz {m_base.get('touchdown_vz_mps', 0):.2f} m/s, final tilt {m_base.get('final_tilt_deg', 0):.1f}°)",
            fill=(248, 113, 113),
            font=_font(FONT_BOLD, 13),
        )
        d.text(
            (pane_w + 16, by + 10),
            f"AGL: {tel_f['agl_m']:4.2f} m | Vz: {tel_f['vz_down']:+5.2f} m/s | Tilt: {tel_f['tilt_deg']:5.1f}° | wz: {tel_f['wz_rad_s']:+5.1f} r/s",
            fill=(187, 247, 208),
            font=_font(FONT_MONO, 13),
        )
        d.text(
            (pane_w + 16, by + 36),
            f"Outcome: SAFE UPRIGHT (TD Vz {m_ftc.get('touchdown_vz_mps', 0):.2f} m/s, final tilt {m_ftc.get('final_tilt_deg', 0):.2f}°, cut {m_ftc.get('cut_to_touchdown_ms', 0):+.0f} ms)",
            fill=(74, 222, 128),
            font=_font(FONT_BOLD, 13),
        )
        return canvas

    mp4_path = os.path.join(out_dir, "3motor_vs_baseline_gazebo_3d.mp4")
    fps = 30.0
    writer = _open_mp4(mp4_path, fps, (1280, 720))

    # 1.0x real-time (-1.0 s .. +4.2 s)
    for k in range(int(round(5.2 * fps)) + 1):
        dt_s = -1.0 + k / fps
        frame = _compose_split(dt_s, "1.0x REAL-TIME")
        writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))

    # 0.25x slow-mo (-0.25 s .. +3.20 s)
    for k in range(int(round((3.45 / 0.25) * fps)) + 1):
        dt_s = -0.25 + (k / fps) * 0.25
        frame = _compose_split(dt_s, "0.25x SLOW-MO")
        writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
    writer.release()

    # 2x4 Comparison Storyboard PNG
    sb_path = os.path.join(out_dir, "3motor_vs_baseline_storyboard.png")
    t_td_ftc = float(m_ftc.get("t_touchdown_s") or (tf_ftc + 2.8))
    dts = [0.0, 0.55, 0.85, max(3.2, (t_td_ftc - tf_ftc) + 0.55)]
    dt_labels = ["t_fail + 0.00 s (M1 Cut)", "t_fail + 0.55 s (Diverge vs Spin)", "t_fail + 0.85 s (Stock Crash vs FTC)", f"t_fail + {dts[3]:.2f} s (Settled)"]

    pw, ph = 460, 290
    pad = 14
    hdr_h = 68
    cap_h = 44
    W_sb = pad * 5 + pw * 4
    H_sb = hdr_h + pad * 3 + (ph + cap_h) * 2
    sb = Image.new("RGB", (W_sb, H_sb), (15, 20, 30))
    sd = ImageDraw.Draw(sb)
    sd.text(
        (pad, 14),
        "GAZEBO 3D SIDE-BY-SIDE: STOCK PX4 (TOP) vs 3-MOTOR FTC (BOTTOM) — 1.8 m HOVER, MOTOR 1 FAILURE",
        fill=(244, 248, 255),
        font=_font(FONT_BOLD, 22),
    )
    sd.text(
        (pad, 43),
        f"Stock PX4: TD Vz {m_base.get('touchdown_vz_mps', 0):.2f} m/s, final tilt {m_base.get('final_tilt_deg', 0):.1f}° (CRASH)   |   "
        f"3-Motor FTC: detect {m_ftc.get('detection_latency_ms', 0):.0f} ms, cut {m_ftc.get('cut_to_touchdown_ms', 0):+.0f} ms pre-TD, TD Vz {m_ftc.get('touchdown_vz_mps', 0):.2f} m/s, final tilt {m_ftc.get('final_tilt_deg', 0):.2f}° (UPRIGHT)",
        fill=(185, 210, 245),
        font=_font(FONT_REG, 15),
    )

    rows_cfg = [
        ("STOCK PX4 (FT_3MOT_EN=0)", base_dir, f_base, tf_base, tel_base, (220, 38, 38)),
        ("3-MOTOR FTC (FT_3MOT_EN=1)", ftc_dir, f_ftc, tf_ftc, tel_ftc, (34, 197, 94)),
    ]
    for r_idx, (r_label, r_dir, r_frames, r_tf, r_tel, r_col) in enumerate(rows_cfg):
        for c_idx, (dt_s, dt_lbl) in enumerate(zip(dts, dt_labels)):
            x0 = pad + c_idx * (pw + pad)
            y0 = hdr_h + pad + r_idx * (ph + cap_h + pad)
            t_q = max(r_frames[0][0], min(r_frames[-1][0], r_tf + dt_s))
            _, img = _lookup_frame(r_frames, r_dir, t_q)
            tile = _center_crop_half(img, pw, ph)
            sb.paste(tile, (x0, y0))
            sd.rectangle([x0 - 1, y0 - 1, x0 + pw + 1, y0 + ph + cap_h], outline=r_col, width=2)
            sd.rectangle([x0, y0 + ph, x0 + pw, y0 + ph + cap_h], fill=(22, 29, 43))
            if c_idx == 0:
                f_row = _font(FONT_BOLD, 12)
                rw = int(sd.textlength(r_label, font=f_row)) + 16
                sd.rounded_rectangle([x0 + 8, y0 + ph - 30, x0 + 8 + rw, y0 + ph - 8], radius=4, fill=r_col)
                sd.text((x0 + 16, y0 + ph - 26), r_label, fill=(255, 255, 255), font=f_row)
            if r_idx == 0 and c_idx == 3:
                f_oob = _font(FONT_BOLD, 12)
                oob_txt = f"CRASHED / TUMBLING {m_base.get('xy_drift_m', 0):.1f} m AWAY"
                ow = int(sd.textlength(oob_txt, font=f_oob)) + 18
                sd.rounded_rectangle([x0 + (pw - ow) // 2, y0 + ph // 2 - 14, x0 + (pw + ow) // 2, y0 + ph // 2 + 14], radius=5, fill=(185, 28, 28))
                sd.text((x0 + (pw - ow) // 2 + 9, y0 + ph // 2 - 7), oob_txt, fill=(255, 255, 255), font=f_oob)
            s = r_tel.sample(t_q)
            sd.text((x0 + 8, y0 + ph + 5), dt_lbl, fill=(242, 246, 255), font=_font(FONT_BOLD, 13))
            sd.text(
                (x0 + 8, y0 + ph + 23),
                f"AGL {s['agl_m']:.2f} m | Vz {s['vz_down']:+.2f} m/s | Tilt {s['tilt_deg']:.1f}° | wz {s['wz_rad_s']:+.1f} r/s",
                fill=(185, 200, 222),
                font=_font(FONT_MONO, 11),
            )

    sb.save(sb_path, optimize=True)
    return {
        "cmp_mp4": mp4_path,
        "cmp_storyboard": sb_path,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gazebo Harmonic 3D render & capture for 3-motor emergency landing")
    ap.add_argument("--mode", choices=("both", "ftc", "baseline"), default="both")
    ap.add_argument("--alt", type=float, default=1.8, help="Hover altitude before motor cut (m)")
    ap.add_argument("--fail-motor", type=int, default=1, choices=(1, 2, 3, 4))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "logs/3motor_land/render_3d"))
    ap.add_argument("--gui", action="store_true", help="Launch live Gazebo 3D GUI window instead of headless")
    ap.add_argument("--render-only", action="store_true", help="Skip SITL capture and re-render videos/storyboards")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not args.render_only:
        if args.mode in ("both", "ftc"):
            run_capture("ftc_1p8m_m1", ft_3mot_en=1, target_alt_m=args.alt, fail_motor=args.fail_motor, out_dir=args.out_dir, gui=args.gui)
        if args.mode in ("both", "baseline"):
            run_capture("base_1p8m_m1", ft_3mot_en=0, target_alt_m=args.alt, fail_motor=args.fail_motor, out_dir=args.out_dir, gui=args.gui)

    outputs: Dict[str, str] = {}
    if os.path.isdir(os.path.join(args.out_dir, "ftc_1p8m_m1")):
        outputs.update(render_ftc_video_and_assets(args.out_dir))
    if os.path.isdir(os.path.join(args.out_dir, "base_1p8m_m1")) and os.path.isdir(os.path.join(args.out_dir, "ftc_1p8m_m1")):
        outputs.update(render_comparison_assets(args.out_dir))

    print("[render] Generated outputs:", json.dumps(outputs, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
