#!/usr/bin/env python3
"""Live SITL flight, fault-injection, Gazebo ApplyLinkWrench, and camera snapshot driver."""
import csv
import gc
import math
import os
import random
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

M3_CORE_PARAMS = ("FT_3MOT_EN",)
SIM_FAIL_PARAMS = ("SIM_GZ_FAIL_MOT", "SIM_GZ_FAIL_LVL", "SIM_GZ_FAIL_TAU", "SIM_GZ_FAIL_TEL")
M3_OPT_PARAMS = ("FT_3MOT_CUT_H", "FT_3MOT_CUT_VZ")
M3_REQUIRED_PARAMS = M3_CORE_PARAMS + SIM_FAIL_PARAMS

LOGGER_TOPICS = (
    "failure_detector_status 0 0",
    "actuator_motors 0 0",
    "actuator_outputs 0 0",
    "vehicle_land_detected 0 0",
    "vehicle_status 0 0",
    "vehicle_angular_velocity 0 0",
    "vehicle_acceleration 0 0",
    "vehicle_attitude 0 0",
    "vehicle_local_position 0 0",
    "vehicle_local_position_groundtruth 0 0",
    "vehicle_attitude_groundtruth 0 0",
    "esc_status 0 0",
    "distance_sensor 0 0",
    "hover_thrust_estimate 0 0",
    "control_allocator_status 0 0",
    "vehicle_thrust_setpoint 0 0",
    "vehicle_torque_setpoint 0 0",
    "sensor_combined 0 0",
    "actuator_armed 0 0",
)


def build_logger_topics_text() -> str:
    lines = ["# M4 sitl-stress full-rate logger topics (each line < 75 chars)"]
    for line in LOGGER_TOPICS:
        if len(line) >= 75:
            raise ValueError(f"logger_topics line exceeds 74 chars: {line!r}")
        lines.append(line)
    return "\n".join(lines) + "\n"


def observer_camera_sdf(topic: str = "/sim/observer/image") -> str:
    return f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="m4_observer_cam">
    <static>true</static>
    <pose>-4.2 -3.8 2.6 0 0.42 0.72</pose>
    <link name="link">
      <sensor name="observer_camera" type="camera">
        <always_on>true</always_on>
        <update_rate>10</update_rate>
        <topic>{topic}</topic>
        <camera>
          <horizontal_fov>1.15</horizontal_fov>
          <image>
            <width>640</width>
            <height>360</height>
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


def decode_gz_image(msg: Any) -> Optional[np.ndarray]:
    """Decode gz.msgs10.Image into uint8 RGB/grayscale numpy array."""
    w, h = int(msg.width), int(msg.height)
    if w <= 0 or h <= 0 or not msg.data:
        return None
    pf = int(msg.pixel_format_type)
    channels = {1: 1, 3: 3, 8: 3, 4: 4, 5: 4}.get(pf)
    if channels is None:
        return None
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    need = w * h * channels
    if buf.size < need:
        return None
    if pf == 1:  # L_INT8
        arr = buf[:need].reshape((h, w))
        return np.stack([arr, arr, arr], axis=-1)
    if pf == 3:  # RGB_INT8
        return buf[:need].reshape((h, w, 3))
    if pf == 8:  # BGR_INT8
        arr = buf[:need].reshape((h, w, 3))
        return arr[:, :, ::-1]
    if pf in (4, 5):  # RGBA / BGRA
        arr = buf[:need].reshape((h, w, 4))[:, :, :3]
        return arr[:, :, ::-1] if pf == 5 else arr
    return None


class GazeboTransportHelper:
    """Direct gz.transport13 client for ground-truth odom, ApplyLinkWrench gusts, and snapshots."""

    def __init__(self, world: str, model_entity: str, spawn_observer: bool = True):
        os.environ.setdefault("GZ_IP", "127.0.0.1")
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.entity_factory_pb2 import EntityFactory
        from gz.msgs10.entity_pb2 import Entity
        from gz.msgs10.entity_wrench_pb2 import EntityWrench
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.odometry_pb2 import Odometry
        from gz.transport13 import Node

        self.Entity = Entity
        self.EntityWrench = EntityWrench
        self.EntityFactory = EntityFactory
        self.Boolean = Boolean
        self.world = world
        self.model_entity = model_entity
        self.node = Node()
        self.pub_wrench = self.node.advertise(f"/world/{world}/wrench/persistent", EntityWrench)
        self.clr_wrench = self.node.advertise(f"/world/{world}/wrench/clear", Entity)

        self._lock = threading.Lock()
        self._closed: bool = False
        self._subscribed_topics: List[str] = []
        self._latest_odom_vel_xy: Optional[Tuple[float, float]] = None
        self.odom_rows: List[Tuple[float, float, float, float, float, float, float, float, float, float]] = []
        self.latest_infra1: Optional[np.ndarray] = None
        self.latest_observer: Optional[np.ndarray] = None

        self.node.subscribe(Odometry, "/sim/ground_truth/odom", self._on_odom)
        self._subscribed_topics.append("/sim/ground_truth/odom")
        self.node.subscribe(Image, "/camera/infra1/image", self._on_infra1)
        self._subscribed_topics.append("/camera/infra1/image")
        if spawn_observer:
            self._spawn_observer_cam()
            self.node.subscribe(Image, "/sim/observer/image", self._on_observer)
            self._subscribed_topics.append("/sim/observer/image")

    def _spawn_observer_cam(self) -> None:
        req = self.EntityFactory()
        req.sdf = observer_camera_sdf("/sim/observer/image")
        req.name = "m4_observer_cam"
        req.allow_renaming = True
        try:
            self.node.request(f"/world/{self.world}/create", req, self.EntityFactory, self.Boolean, 2000)
        except Exception:
            pass

    def _on_odom(self, msg: Any) -> None:
        if self._closed:
            return
        t_s = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        p = msg.pose.position
        o = msg.pose.orientation
        lv = msg.twist.linear
        av = msg.twist.angular
        with self._lock:
            self._latest_odom_vel_xy = (float(lv.x), float(lv.y))
            self.odom_rows.append((t_s, p.x, p.y, p.z, o.w, o.x, o.y, o.z, lv.z, av.z))

    def _on_infra1(self, msg: Any) -> None:
        if self._closed:
            return
        arr = decode_gz_image(msg)
        if arr is not None:
            with self._lock:
                self.latest_infra1 = arr

    def _on_observer(self, msg: Any) -> None:
        if self._closed:
            return
        arr = decode_gz_image(msg)
        if arr is not None:
            with self._lock:
                self.latest_observer = arr

    def get_latest_odom_vel_xy(self) -> Optional[Tuple[float, float]]:
        with self._lock:
            return self._latest_odom_vel_xy

    def wait_wrench_connected(self, timeout_s: float = 10.0, settle_s: float = 0.5) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self.pub_wrench.has_connections() and self.clr_wrench.has_connections():
                if settle_s > 0.0:
                    time.sleep(settle_s)
                return True
            time.sleep(0.2)
        return False

    def clear_wrench(self) -> None:
        if self._closed or self.clr_wrench is None:
            return
        e = self.Entity()
        e.name = self.model_entity
        e.type = self.Entity.MODEL
        self.clr_wrench.publish(e)

    def set_wrench(self, fx_enu: float, fy_enu: float, fz_enu: float = 0.0) -> None:
        if self._closed or self.pub_wrench is None:
            return
        m = self.EntityWrench()
        m.entity.name = self.model_entity
        m.entity.type = self.Entity.MODEL
        m.wrench.force.x = float(fx_enu)
        m.wrench.force.y = float(fy_enu)
        m.wrench.force.z = float(fz_enu)
        self.pub_wrench.publish(m)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for topic in list(self._subscribed_topics):
            try:
                if self.node is not None:
                    self.node.unsubscribe(topic)
            except Exception:
                pass
        self._subscribed_topics.clear()
        time.sleep(0.05)
        self.pub_wrench = None
        self.clr_wrench = None
        self.node = None

    def save_snapshot(self, out_path: str) -> Optional[str]:
        from PIL import Image as PilImage

        with self._lock:
            obs = None if self.latest_observer is None else self.latest_observer.copy()
            inf = None if self.latest_infra1 is None else self.latest_infra1.copy()
        img = obs if obs is not None else inf
        if img is None:
            return None
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        PilImage.fromarray(img).save(out_path)
        return out_path

    def save_odom_csv(self, out_path: str) -> None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with self._lock:
            rows = list(self.odom_rows)
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "x_e", "y_n", "z_u", "qw", "qx", "qy", "qz", "vz_u", "wz"])
            w.writerows(rows)


class MavlinkDriver:
    """MAVLink flight, parameter-set (with INT32 packing), and Offboard setpoint driver."""

    def __init__(self, url: str = "udpin:0.0.0.0:14540", timeout_s: float = 60.0):
        from pymavlink import mavutil

        self.mavutil = mavutil
        self.m = mavutil.mavlink_connection(url, source_system=255, source_component=190)
        hb = self.m.wait_heartbeat(timeout=timeout_s)
        if hb is None:
            raise TimeoutError(f"No MAVLink heartbeat on {url} within {timeout_s}s")
        self.boot_s: Optional[float] = None
        self.armed: bool = False
        self.rng_m: Optional[float] = None
        self.pos_ned: Optional[Tuple[float, float, float]] = None
        self.vel_ned: Optional[Tuple[float, float, float]] = None
        self.yaw_rad: float = 0.0
        self.att_rp_deg: Optional[Tuple[float, float]] = None
        self.imu_acc_xy: Optional[Tuple[float, float]] = None
        self.nav_state_custom: Optional[int] = None

    def _process_msg(self, msg: Any) -> None:
        if hasattr(msg, "time_boot_ms"):
            ts = msg.time_boot_ms / 1000.0
            self.boot_s = ts if self.boot_s is None else max(self.boot_s, ts)
        t = msg.get_type()
        if t == "DISTANCE_SENSOR":
            self.rng_m = msg.current_distance / 100.0
        elif t == "LOCAL_POSITION_NED":
            self.pos_ned = (msg.x, msg.y, msg.z)
            self.vel_ned = (msg.vx, msg.vy, msg.vz)
        elif t == "ATTITUDE":
            self.yaw_rad = msg.yaw
            self.att_rp_deg = (math.degrees(msg.roll), math.degrees(msg.pitch))
        elif t == "HIGHRES_IMU":
            self.imu_acc_xy = (float(msg.xacc), float(msg.yacc))
        elif t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system and msg.type != self.mavutil.mavlink.MAV_TYPE_GCS:
            self.armed = bool(msg.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            self.nav_state_custom = msg.custom_mode

    def pump(self, sim_seconds: float = 0.0, sp_cb: Optional[Any] = None, wall_timeout_s: Optional[float] = None) -> None:
        if wall_timeout_s is None:
            wall_timeout_s = max(20.0, float(sim_seconds) * 6.0 + 15.0)
        t_wall0 = time.monotonic()

        # Drain already-buffered UDP packets so boot_s reflects live sim time before setting end
        while True:
            if (time.monotonic() - t_wall0) > wall_timeout_s:
                raise TimeoutError(f"MavlinkDriver.pump timed out draining UDP queue after {wall_timeout_s:.1f}s")
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                break
            self._process_msg(msg)

        while self.boot_s is None:
            if (time.monotonic() - t_wall0) > wall_timeout_s:
                raise TimeoutError(f"MavlinkDriver.pump waiting for time_boot_ms timed out after {wall_timeout_s:.1f}s")
            msg = self.m.recv_match(blocking=True, timeout=0.5)
            if msg is not None:
                self._process_msg(msg)

        end = self.boot_s + sim_seconds
        last_sp = 0.0
        while True:
            now = time.monotonic()
            if (now - t_wall0) > wall_timeout_s:
                raise TimeoutError(f"MavlinkDriver.pump timed out after {wall_timeout_s:.1f}s wall-clock (sim_target={sim_seconds:.1f}s)")
            if sp_cb is not None and (now - last_sp) >= 0.05:
                sp_cb(self.boot_s)
                last_sp = now
            msg = self.m.recv_match(blocking=True, timeout=0.02)
            if msg is not None:
                self._process_msg(msg)
            if self.boot_s >= end:
                return

    def param_get(self, name: str, tries: int = 2) -> Tuple[Optional[Any], Optional[int]]:
        for _ in range(tries):
            self.m.mav.param_request_read_send(self.m.target_system, self.m.target_component, name.encode(), -1)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.0:
                p = self.m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.3)
                if p is not None and p.param_id.rstrip("\x00") == name:
                    if p.param_type == self.mavutil.mavlink.MAV_PARAM_TYPE_INT32:
                        val = struct.unpack("<i", struct.pack("<f", p.param_value))[0]
                    else:
                        val = float(p.param_value)
                    return val, int(p.param_type)
        return None, None

    def param_set(self, name: str, value: Any, ptype: Optional[int] = None) -> Optional[Any]:
        if ptype is None:
            _, ptype = self.param_get(name)
            if ptype is None:
                return None
        if ptype == self.mavutil.mavlink.MAV_PARAM_TYPE_INT32:
            raw = struct.unpack("<f", struct.pack("<i", int(round(float(value)))))[0]
        else:
            raw = float(value)
        for _ in range(3):
            self.m.mav.param_set_send(self.m.target_system, self.m.target_component, name.encode(), raw, ptype)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.5:
                p = self.m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.3)
                if p is not None and p.param_id.rstrip("\x00") == name:
                    if p.param_type == self.mavutil.mavlink.MAV_PARAM_TYPE_INT32:
                        return struct.unpack("<i", struct.pack("<f", p.param_value))[0]
                    return float(p.param_value)
        return None

    def probe_m3_params(self) -> Dict[str, Any]:
        found: Dict[str, Tuple[Any, int]] = {}
        missing: List[str] = []
        for pname in M3_REQUIRED_PARAMS:
            val, ptype = self.param_get(pname, tries=2)
            if val is None or ptype is None:
                missing.append(pname)
            else:
                found[pname] = (val, ptype)

        optional_found: Dict[str, Tuple[Any, int]] = {}
        for pname in M3_OPT_PARAMS:
            val, ptype = self.param_get(pname, tries=1)
            if val is not None and ptype is not None:
                optional_found[pname] = (val, ptype)

        has_ft_3mot = all(p in found for p in M3_CORE_PARAMS)
        has_sim_gz_fail = all(p in found for p in ("SIM_GZ_FAIL_MOT", "SIM_GZ_FAIL_LVL", "SIM_GZ_FAIL_TAU"))
        return {
            "firmware_mode": "post_m3" if has_ft_3mot else "pre_m3",
            "has_ft_3mot": has_ft_3mot,
            "has_sim_gz_fail": has_sim_gz_fail,
            "found": found,
            "optional_found": optional_found,
            "missing": missing,
        }

    def cmd(self, command: int, *params: float) -> None:
        p = list(params) + [0.0] * (7 - len(params))
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component, command, 0, *p)

    def send_pos_target_ned(self, x: float, y: float, z: float, vx: float = 0.0, vy: float = 0.0, vz: float = 0.0,
                            yaw: float = 0.0, yawspeed: float = 0.0, use_vel: bool = False, use_yawspeed: bool = False) -> None:
        # type_mask: ignore accel(64,128,256) always;
        # use_vel=True: ignore X/Y pos (1|2) while keeping Z altitude hold (matches RosOffboardBridge);
        # use_vel=False: ignore VX/VY/VZ (8|16|32) for clean position hold.
        mask = 64 | 128 | 256
        if use_vel:
            mask |= 1 | 2
        else:
            mask |= 8 | 16 | 32
        if use_yawspeed:
            mask |= 1024
        else:
            mask |= 2048
        boot_ms = int((self.boot_s or 0.0) * 1000.0)
        self.m.mav.set_position_target_local_ned_send(
            boot_ms,
            self.m.target_system,
            self.m.target_component,
            self.mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            mask,
            x, y, z, vx, vy, vz, 0.0, 0.0, 0.0, yaw, yawspeed,
        )

    def inject_failure_pre_m3(self, motor_1based: int) -> None:
        # MAV_CMD_INJECT_FAILURE (420): param1=101 (FAILURE_UNIT_SYSTEM_MOTOR), param2=1 (FAILURE_TYPE_OFF), param3=motor_1based
        self.cmd(420, 101, 1, float(motor_1based))


class RosOffboardBridge:
    """Optional rclpy/px4_msgs Offboard publisher when ROS 2 Jazzy is sourced."""

    def __init__(self) -> None:
        import rclpy
        from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        self._rclpy = rclpy
        self.OffboardControlMode = OffboardControlMode
        self.TrajectorySetpoint = TrajectorySetpoint
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("m4_3motor_offboard_sp")
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_mode = self.node.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.pub_sp = self.node.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)

    def publish(self, x: float, y: float, z: float, vx: float = 0.0, vy: float = 0.0, vz: float = 0.0,
                yaw: float = 0.0, yawspeed: float = 0.0, use_vel: bool = False) -> None:
        now_us = int(self.node.get_clock().now().nanoseconds / 1000)
        m = self.OffboardControlMode()
        m.position = not use_vel
        m.velocity = use_vel
        m.timestamp = now_us
        self.pub_mode.publish(m)
        sp = self.TrajectorySetpoint()
        sp.position = [float("nan"), float("nan"), float(z)] if use_vel else [float(x), float(y), float(z)]
        sp.velocity = [float(vx), float(vy), float(vz)]
        sp.yaw = float("nan") if abs(yawspeed) > 1e-3 else float(yaw)
        sp.yawspeed = float(yawspeed)
        sp.timestamp = now_us
        self.pub_sp.publish(sp)
        self._rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self) -> None:
        try:
            if getattr(self, "node", None) is not None:
                for attr in ("pub_mode", "pub_sp"):
                    pub = getattr(self, attr, None)
                    if pub is not None:
                        try:
                            self.node.destroy_publisher(pub)
                        except Exception:
                            pass
                        setattr(self, attr, None)
                self.node.destroy_node()
                self.node = None
            if hasattr(self._rclpy, "try_shutdown"):
                self._rclpy.try_shutdown()
            elif self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass


def apply_wrench_verified(
    gz_helper: GazeboTransportHelper,
    mav: MavlinkDriver,
    fx_enu: float,
    fy_enu: float,
    wind_accel_mps2: float,
    sp_cb: Optional[Any] = None,
    need_clear: bool = False,
    max_attempts: int = 3,
) -> None:
    """Publish persistent ApplyLinkWrench and verify engagement via gt_odom velocity, tilt, or IMU accel."""
    f_mag = math.hypot(fx_enu, fy_enu)
    if f_mag <= 1e-6 or wind_accel_mps2 <= 0.0:
        return
    fx_hat = fx_enu / f_mag
    fy_hat = fy_enu / f_mag
    min_dv = 0.4 * wind_accel_mps2 * 0.35
    min_acc = 0.35 * wind_accel_mps2
    dv_proj = 0.0
    tilt_deg = 0.0
    imu_lat = 0.0

    for attempt in range(max_attempts):
        if need_clear or attempt > 0:
            gz_helper.clear_wrench()
            time.sleep(0.15)
            mav.pump(0.15, sp_cb=sp_cb)

        v0_raw = gz_helper.get_latest_odom_vel_xy()
        v0 = v0_raw if (isinstance(v0_raw, tuple) and len(v0_raw) == 2) else None
        gz_helper.set_wrench(fx_enu, fy_enu, 0.0)
        acc_samples: List[Tuple[float, float]] = []

        def _sp_and_sample(boot_s: float) -> None:
            if sp_cb is not None:
                sp_cb(boot_s)
            imu_xy = getattr(mav, "imu_acc_xy", None)
            if isinstance(imu_xy, tuple) and len(imu_xy) == 2:
                acc_samples.append(imu_xy)

        mav.pump(0.35, sp_cb=_sp_and_sample)
        v1_raw = gz_helper.get_latest_odom_vel_xy()
        v1 = v1_raw if (isinstance(v1_raw, tuple) and len(v1_raw) == 2) else None

        dv_proj = 0.0
        if v0 is not None and v1 is not None:
            dv_proj = (float(v1[0]) - float(v0[0])) * fx_hat + (float(v1[1]) - float(v0[1])) * fy_hat
        rp = getattr(mav, "att_rp_deg", None)
        tilt_deg = math.hypot(float(rp[0]), float(rp[1])) if (isinstance(rp, tuple) and len(rp) == 2) else 0.0
        imu_lat = max((math.hypot(float(ax), float(ay)) for ax, ay in acc_samples), default=0.0)

        if dv_proj >= min_dv or tilt_deg >= 3.0 or imu_lat >= min_acc:
            return
    raise RuntimeError(
        f"ApplyLinkWrench failed to engage after {max_attempts} attempts "
        f"(fx={fx_enu:.2f}, fy={fy_enu:.2f}, dv_proj={dv_proj:.3f}, tilt={tilt_deg:.2f}, imu_lat={imu_lat:.2f})"
    )


def run_sitl_case(
    case: Any,
    out_dir: str,
    mav_url: str = "udpin:0.0.0.0:14540",
    instance: int = 0,
    world: Optional[str] = None,
    allow_pre_m3_fallback: bool = False,
    spawn_observer_cam: bool = True,
) -> Dict[str, Any]:
    """Execute one live SITL case (after PX4+Gazebo has booted cleanly) and collect telemetry/snapshots."""
    w_name = world or case.world
    case_dir = os.path.join(out_dir, case.case_id)
    snap_dir = os.path.join(case_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    mav = MavlinkDriver(mav_url, timeout_s=60.0)
    mav.pump(2.0)

    probe = mav.probe_m3_params()
    has_ft_3mot = probe.get("has_ft_3mot", probe["firmware_mode"] == "post_m3")
    has_sim_gz_fail = probe.get("has_sim_gz_fail", probe["firmware_mode"] == "post_m3")
    optional_found = probe.get("optional_found", {})

    if not has_ft_3mot and case.requires_m3 and not allow_pre_m3_fallback:
        return {
            "case_id": case.case_id,
            "tier": case.tier,
            "feature": case.feature,
            "mode": case.mode,
            "firmware_mode": "pre_m3",
            "has_ft_3mot": has_ft_3mot,
            "has_sim_gz_fail": has_sim_gz_fail,
            "status": "PRE_M3_PARAM_MISSING",
            "passed": False,
            "missing_params": probe["missing"],
            "failure_reasons": [f"PRE_M3_PARAM_MISSING: {probe['missing']}"],
        }

    # Configure run parameters safely (reproduce_log67_gz + 4052 offsets + 4.0m rangefinder ceiling)
    param_plan: Dict[str, float] = {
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
    if w_name == "indoor":
        param_plan["SIM_VIB_ACC"] = 0.0
        param_plan["SIM_VIB_GYR"] = 0.0
    if has_ft_3mot:
        param_plan["FT_3MOT_EN"] = case.ft_3mot_en
    if has_sim_gz_fail:
        param_plan["SIM_GZ_FAIL_MOT"] = 0
        param_plan["SIM_GZ_FAIL_LVL"] = case.fail_lvl
        param_plan["SIM_GZ_FAIL_TAU"] = case.fail_tau
        if "SIM_GZ_FAIL_TEL" in probe.get("found", {}):
            param_plan["SIM_GZ_FAIL_TEL"] = 0
    if case.slew_rates:
        for i, v in enumerate(case.slew_rates):
            param_plan[f"CA_R{i}_SLEW"] = v
    param_plan.update(case.extra_params)

    for k, v in param_plan.items():
        if k in M3_CORE_PARAMS and not has_ft_3mot:
            continue
        if k in SIM_FAIL_PARAMS and not has_sim_gz_fail:
            continue
        if k in M3_OPT_PARAMS and k not in optional_found:
            continue
        mav.param_set(k, v)

    gz_helper: Optional[GazeboTransportHelper] = None
    ros_ob: Optional[RosOffboardBridge] = None
    odom_saved = False
    try:
        gz_helper = GazeboTransportHelper(w_name, f"t810_loaded_full_{instance}", spawn_observer=spawn_observer_cam)
        if case.wind_accel_mps2 > 0.0:
            if not gz_helper.wait_wrench_connected(timeout_s=10.0):
                raise RuntimeError(f"[{case.case_id}] Gazebo ApplyLinkWrench topic did not connect on world={w_name}")

        try:
            ros_ob = RosOffboardBridge()
        except Exception:
            ros_ob = None

        # Settle EKF2
        mav.pump(12.0)
        if not mav.armed:
            settle_end = (mav.boot_s or 0.0) + 12.0
            while (mav.boot_s or 0.0) < settle_end:
                p_ned = getattr(mav, "pos_ned", None)
                v_ned = getattr(mav, "vel_ned", None)
                z_ok = (p_ned is not None) and (abs(float(p_ned[2])) < 0.35)
                vz_ok = (v_ned is None) or (abs(float(v_ned[2])) < 0.15)
                if z_ok and vz_ok:
                    break
                mav.pump(0.5)
            p_ned = getattr(mav, "pos_ned", None)
            v_ned = getattr(mav, "vel_ned", None)
            if p_ned is None or abs(float(p_ned[2])) >= 0.35 or (v_ned is not None and abs(float(v_ned[2])) >= 0.15):
                raise RuntimeError(f"[{case.case_id}] Pre-arm EKF2 Z failed to settle: pos_ned={p_ned}, vel_ned={v_ned}")
        start_pos = mav.pos_ned or (0.0, 0.0, 0.0)
        rng = random.Random(case.seed)
        pre_fail_hold_s = 3.0 if case.seed == 1 else round(3.0 + rng.uniform(0.4, 1.4), 3)
        yaw_offset = 0.0 if case.seed == 1 else rng.uniform(-0.35, 0.35)
        dx_seed = 0.0 if case.seed == 1 else rng.uniform(-0.15, 0.15)
        dy_seed = 0.0 if case.seed == 1 else rng.uniform(-0.15, 0.15)

        sp = {
            "x": start_pos[0] + dx_seed,
            "y": start_pos[1] + dy_seed,
            "z": start_pos[2] - case.target_alt_m,
            "vx": 0.0,
            "vy": 0.0,
            "vz": 0.0,
            "yaw": mav.yaw_rad + yaw_offset,
            "yawspeed": 0.0,
            "use_vel": False,
        }

        def publish_sp(_boot_s: float) -> None:
            if ros_ob is not None:
                ros_ob.publish(sp["x"], sp["y"], sp["z"], sp["vx"], sp["vy"], sp["vz"], sp["yaw"], sp["yawspeed"], sp["use_vel"])
            else:
                mav.send_pos_target_ned(sp["x"], sp["y"], sp["z"], sp["vx"], sp["vy"], sp["vz"], sp["yaw"], sp["yawspeed"], sp["use_vel"], abs(sp["yawspeed"]) > 1e-3)

        # Stream Offboard setpoints for 1.5s, switch to Offboard (mode 6) and arm
        mav.pump(1.5, sp_cb=publish_sp)
        for _ in range(15):
            mav.cmd(mav.mavutil.mavlink.MAV_CMD_DO_SET_MODE, 1, 6)
            mav.cmd(mav.mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            mav.pump(1.0, sp_cb=publish_sp)
            if mav.armed:
                break
        if not mav.armed:
            raise RuntimeError(f"[{case.case_id}] Failed to arm in Offboard mode")

        # Climb to target_alt_m and hold with seed-dependent jitter
        climb_deadline = (mav.boot_s or 0.0) + 35.0
        while (mav.boot_s or 0.0) < climb_deadline:
            mav.pump(0.2, sp_cb=publish_sp)
            if mav.pos_ned is not None and (start_pos[2] - mav.pos_ned[2]) >= (case.target_alt_m - 0.25):
                break
        mav.pump(pre_fail_hold_s, sp_cb=publish_sp)

        snapshots: List[str] = []
        p = gz_helper.save_snapshot(os.path.join(snap_dir, "01_pre_fail.png"))
        if p:
            snapshots.append(p)

        # Pre-failure maneuver / wind gust
        fx = 0.0
        fy = 0.0
        if case.wind_accel_mps2 > 0.0:
            f_n = case.wind_force_n()
            fx = f_n * math.sin(math.radians(case.wind_dir_deg))
            fy = f_n * math.cos(math.radians(case.wind_dir_deg))
            apply_wrench_verified(gz_helper, mav, fx, fy, case.wind_accel_mps2, sp_cb=publish_sp, need_clear=False)

        if case.flight_profile == "move":
            sp["use_vel"] = True
            sp["vx"] = case.move_speed_mps
            mav.pump(1.5, sp_cb=publish_sp)
        elif case.flight_profile == "yaw_turn":
            sp["yawspeed"] = math.radians(case.yaw_rate_dps)
            mav.pump(1.5, sp_cb=publish_sp)
        elif case.flight_profile == "aggressive_healthy":
            # Bounded out-and-back bursts keeping XY inside [-3.2, +3.2] m clear center + alternating gusts
            sp["use_vel"] = True
            sp["vx"] = case.move_speed_mps
            sp["vy"] = 0.0
            sp["yawspeed"] = math.radians(case.yaw_rate_dps)
            mav.pump(1.2, sp_cb=publish_sp)

            if case.wind_accel_mps2 > 0.0:
                sp["vx"] = 0.0
                sp["vy"] = 0.0
                sp["yawspeed"] = 0.0
                apply_wrench_verified(gz_helper, mav, -fx, -fy, case.wind_accel_mps2, sp_cb=publish_sp, need_clear=True)

            sp["vx"] = -case.move_speed_mps
            sp["vy"] = 0.0
            sp["yawspeed"] = -math.radians(case.yaw_rate_dps)
            mav.pump(1.2, sp_cb=publish_sp)

            if case.wind_accel_mps2 > 0.0:
                gz_helper.clear_wrench()

            sp["vx"] = 0.0
            sp["vy"] = 0.0
            sp["yawspeed"] = 0.0
            sp["use_vel"] = False
            sp["x"] = start_pos[0] + dx_seed
            sp["y"] = start_pos[1] + dy_seed
            mav.pump(0.8, sp_cb=publish_sp)

            sp["use_vel"] = True
            sp["vx"] = 0.0
            sp["vy"] = case.move_speed_mps
            sp["yawspeed"] = math.radians(case.yaw_rate_dps)
            mav.pump(1.0, sp_cb=publish_sp)

            sp["vx"] = 0.0
            sp["vy"] = 0.0
            sp["yawspeed"] = 0.0
            sp["use_vel"] = False
            sp["x"] = start_pos[0] + dx_seed
            sp["y"] = start_pos[1] + dy_seed
            mav.pump(0.6, sp_cb=publish_sp)

            sp["use_vel"] = True
            sp["vx"] = 0.0
            sp["vy"] = -case.move_speed_mps
            sp["yawspeed"] = -math.radians(case.yaw_rate_dps)
            mav.pump(1.0, sp_cb=publish_sp)

            sp["vx"] = 0.0
            sp["vy"] = 0.0
            sp["yawspeed"] = 0.0
            sp["use_vel"] = False
            sp["x"] = start_pos[0] + dx_seed
            sp["y"] = start_pos[1] + dy_seed
            mav.pump(2.5, sp_cb=publish_sp)

        t_fail_cmd_s = mav.boot_s
        if case.fail_motor > 0:
            if has_sim_gz_fail:
                mav.param_set("SIM_GZ_FAIL_MOT", case.fail_motor, mav.mavutil.mavlink.MAV_PARAM_TYPE_INT32)
            else:
                mav.inject_failure_pre_m3(case.fail_motor)

            if not case.expect_fault:
                # T2_PART_03 mild asymmetry non-trigger: keep flying Offboard for 3.0s, then command NAV_LAND
                mav.pump(0.5, sp_cb=publish_sp)
                p = gz_helper.save_snapshot(os.path.join(snap_dir, "02_tfail_0p5s.png"))
                if p:
                    snapshots.append(p)
                mav.pump(2.5, sp_cb=publish_sp)
                p = gz_helper.save_snapshot(os.path.join(snap_dir, "03_descent.png"))
                if p:
                    snapshots.append(p)
                mav.cmd(mav.mavutil.mavlink.MAV_CMD_NAV_LAND)
                wait_end = (mav.boot_s or 0.0) + 30.0
                while mav.armed and (mav.boot_s or 0.0) < wait_end:
                    mav.pump(0.2)
                p = gz_helper.save_snapshot(os.path.join(snap_dir, "04_touchdown.png"))
                if p:
                    snapshots.append(p)
                mav.pump(1.0)
                p = gz_helper.save_snapshot(os.path.join(snap_dir, "05_settled.png"))
                if p:
                    snapshots.append(p)
            else:
                # Capture post-fail snapshots & wait for touchdown/disarm (no setpoint override during FTC descent)
                mav.pump(0.5)
                p = gz_helper.save_snapshot(os.path.join(snap_dir, "02_tfail_0p5s.png"))
                if p:
                    snapshots.append(p)
                mav.pump(0.8)
                p = gz_helper.save_snapshot(os.path.join(snap_dir, "03_descent.png"))
                if p:
                    snapshots.append(p)

                wait_end = (mav.boot_s or 0.0) + 18.0
                while mav.armed and (mav.boot_s or 0.0) < wait_end:
                    mav.pump(0.1)
                p = gz_helper.save_snapshot(os.path.join(snap_dir, "04_touchdown.png"))
                if p:
                    snapshots.append(p)
                mav.pump(1.5)
                p = gz_helper.save_snapshot(os.path.join(snap_dir, "05_settled.png"))
                if p:
                    snapshots.append(p)
        else:
            mav.cmd(mav.mavutil.mavlink.MAV_CMD_NAV_LAND)
            wait_end = (mav.boot_s or 0.0) + 30.0
            while mav.armed and (mav.boot_s or 0.0) < wait_end:
                mav.pump(0.2)
            p = gz_helper.save_snapshot(os.path.join(snap_dir, "04_touchdown.png"))
            if p:
                snapshots.append(p)
            mav.pump(1.0)

        if case.wind_accel_mps2 > 0.0:
            gz_helper.clear_wrench()
        gz_helper.save_odom_csv(os.path.join(case_dir, "gt_odom.csv"))
        odom_saved = True
    finally:
        if case.wind_accel_mps2 > 0.0 and gz_helper is not None:
            try:
                gz_helper.clear_wrench()
            except Exception:
                pass
        if not odom_saved and gz_helper is not None and getattr(gz_helper, "odom_rows", None):
            try:
                gz_helper.save_odom_csv(os.path.join(case_dir, "gt_odom.csv"))
            except Exception:
                pass
        if ros_ob is not None:
            try:
                ros_ob.close()
            except Exception:
                pass
            ros_ob = None
        if gz_helper is not None:
            try:
                gz_helper.close()
            except Exception:
                pass
            gz_helper = None
        try:
            mav.m.close()
        except Exception:
            pass
        gc.collect()

    opt_vals = {k: param_plan.get(k, optional_found[k][0]) for k in optional_found}
    return {
        "case_id": case.case_id,
        "world": w_name,
        "seed": case.seed,
        "pre_fail_hold_s": pre_fail_hold_s,
        "firmware_mode": probe["firmware_mode"],
        "has_ft_3mot": has_ft_3mot,
        "has_sim_gz_fail": has_sim_gz_fail,
        "optional_m3_params": opt_vals,
        "t_fail_hint": t_fail_cmd_s if case.fail_motor > 0 else None,
        "snapshots": snapshots,
        "gt_odom_csv": os.path.join(case_dir, "gt_odom.csv"),
    }
