#!/usr/bin/env python3
"""Offboard hover + silent Motor-1 kill baseline reproduction in Gazebo SITL.

Flies gz_t810_loaded_full to ~1.05 m hover (dist ~ 1.15 m), holds >= 4 s for
hover_thrust_estimate convergence, optionally commands steady yaw_rate, then
sets SIM_GZ_FAIL_MOT=1 (with SIM_GZ_FAIL_TEL=0 and FT_3MOT_EN=0) and records
3.0 s of crash + post-touchdown flip dynamics from both /sim/ground_truth/odom
and PX4 ULog.

Usage:
  source scripts/env.sh && python3 scripts/sysid/reproduce_log67_gz.py \
      --px4-param PX4-Autopilot/build/px4_sitl_default/bin/px4-param \
      --out-prefix logs/3motor_land/m2/gz_log67_baseline
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy


class Log67Reproducer(Node):
    def __init__(self, px4_param_bin: str, fail_mot: int, fail_lvl: float, fail_tau: float, yaw_rate: float, out_prefix: str):
        super().__init__("reproduce_log67_gz")
        self.px4_param_bin = px4_param_bin
        self.fail_mot = fail_mot
        self.fail_lvl = fail_lvl
        self.fail_tau = fail_tau
        self.yaw_rate = yaw_rate
        self.out_prefix = out_prefix

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        qos_gz = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.pub_mode = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.pub_sp = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
        self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)

        for name in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
            self.create_subscription(VehicleLocalPosition, name, self.on_pos, qos)
        for name in ("/fmu/out/vehicle_status", "/fmu/out/vehicle_status_v1"):
            self.create_subscription(VehicleStatus, name, self.on_status, qos)
        self.create_subscription(Odometry, "/sim/ground_truth/odom", self.on_odom, qos_gz)

        self.pos = None
        self.status = None
        self.odom_rows = []
        self.start = None
        self.yaw_cmd = 0.0
        self.target_alt = 1.05
        self.phase = "wait_px4"
        self.phase_t0 = None
        self.t_inject = None
        self.ticks = 0
        self.done = False
        self.ok = False
        self.last_t = None

        self.create_timer(0.05, self.tick)  # 20 Hz

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def now_s(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_pos(self, msg):
        self.pos = msg

    def on_status(self, msg):
        self.status = msg

    def on_odom(self, msg: Odometry):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        # Compute tilt from quaternion [x, y, z, w] -> body z dot world z = 1 - 2*(qx^2 + qy^2)
        cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (q.x * q.x + q.y * q.y)))
        tilt_deg = math.degrees(math.acos(cos_t))
        self.odom_rows.append([t, p.x, p.y, p.z, v.x, v.y, v.z, w.x, w.y, w.z, q.w, q.x, q.y, q.z, tilt_deg])

    def command(self, cmd, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.command = cmd
        m.param1, m.param2 = float(p1), float(p2)
        m.target_system = m.source_system = 1
        m.target_component = m.source_component = 1
        m.from_external = True
        m.timestamp = self.now_us()
        self.pub_cmd.publish(m)

    def set_phase(self, new_phase):
        t = self.now_s()
        self.get_logger().info(f"[t={t:.2f}s] phase {self.phase} -> {new_phase}")
        self.phase = new_phase
        self.phase_t0 = t

    def tick(self):
        if self.done:
            return
        self.ticks += 1
        t = self.now_s()
        dt = 0.05 if self.last_t is None else max(0.0, min(0.2, t - self.last_t))
        self.last_t = t

        if self.ticks > 1200:  # 60s hard wall-clock timeout
            self.get_logger().error("Timed out waiting to complete sequence")
            self.done = True
            return

        if self.pos is None or self.status is None or len(self.odom_rows) < 5:
            return

        if self.start is None:
            self.start = (self.pos.x, self.pos.y, self.pos.z)
            self.set_phase("arming")

        # Continuous offboard setpoint stream
        if self.phase != "disarm":
            mode = OffboardControlMode()
            mode.position = True
            mode.timestamp = self.now_us()
            self.pub_mode.publish(mode)

            sp = TrajectorySetpoint()
            sp.position = [self.start[0], self.start[1], self.start[2] - self.target_alt]
            if self.phase in ("yaw_pre", "post_fail"):
                self.yaw_cmd = math.atan2(math.sin(self.yaw_cmd + self.yaw_rate * dt), math.cos(self.yaw_cmd + self.yaw_rate * dt))
                sp.yawspeed = float(self.yaw_rate)
            sp.yaw = float(self.yaw_cmd)
            sp.timestamp = self.now_us()
            self.pub_sp.publish(sp)

        armed = self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        offboard = self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        alt_now = self.start[2] - self.pos.z

        if self.phase == "arming":
            if armed and offboard:
                self.set_phase("climb")
            elif self.ticks % 10 == 0:
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 6)  # OFFBOARD
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1)
        elif self.phase == "climb":
            if alt_now >= self.target_alt - 0.12:
                self.set_phase("hover_settle")
        elif self.phase == "hover_settle":
            if t - self.phase_t0 >= 5.0:
                self.set_phase("yaw_pre")
        elif self.phase == "yaw_pre":
            if t - self.phase_t0 >= 1.5:
                self.t_inject = time.time()
                self.get_logger().info(
                    f"INJECTING silent motor failure: SIM_GZ_FAIL_MOT={self.fail_mot}, "
                    f"LVL={self.fail_lvl}, TAU={self.fail_tau}"
                )
                subprocess.run(
                    [self.px4_param_bin, "--instance", "0", "set", "SIM_GZ_FAIL_MOT", str(self.fail_mot)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                self.set_phase("post_fail")
        elif self.phase == "post_fail":
            if t - self.phase_t0 >= 3.2:
                self.set_phase("disarm")
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0, 21196)
        elif self.phase == "disarm":
            if t - self.phase_t0 >= 0.8:
                self.ok = True
                self.done = True

    def save_odom(self):
        if not self.odom_rows:
            return
        arr = np.asarray(self.odom_rows, dtype=float)
        npz_path = f"{self.out_prefix}_odom.npz"
        np.savez(
            npz_path,
            t=arr[:, 0],
            pos=arr[:, 1:4],
            vel=arr[:, 4:7],
            ang_vel=arr[:, 7:10],
            quat_wxyz=arr[:, 10:14],
            tilt_deg=arr[:, 14],
        )
        # Summarize ground-truth pre-fail hover & impact/flip
        # Note Gazebo ENU z: ground ~0.15 m, hover ~1.20 m
        summary = {
            "n_odom": int(len(arr)),
            "z_min_m": round(float(np.min(arr[:, 3])), 3),
            "z_max_m": round(float(np.max(arr[:, 3])), 3),
            "min_vz_enu_mps": round(float(np.min(arr[:, 6])), 3),
            "max_tilt_deg": round(float(np.max(arr[:, 14])), 2),
            "final_tilt_deg": round(float(arr[-1, 14]), 2),
            "flipped": bool(np.max(arr[:, 14]) > 90.0),
        }
        Path(f"{self.out_prefix}_odom_summary.json").write_text(json.dumps(summary, indent=2))
        print("Ground-truth odom summary:", summary, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--px4-param", required=True)
    ap.add_argument("--fail-mot", type=int, default=1)
    ap.add_argument("--fail-lvl", type=float, default=0.0)
    ap.add_argument("--fail-tau", type=float, default=0.175)
    ap.add_argument("--yaw-rate", type=float, default=0.0)
    ap.add_argument("--out-prefix", default="logs/3motor_land/m2/gz_log67_baseline")
    args = ap.parse_args()

    rclpy.init()
    node = Log67Reproducer(args.px4_param, args.fail_mot, args.fail_lvl, args.fail_tau, args.yaw_rate, args.out_prefix)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.save_odom()
        node.destroy_node()
        rclpy.shutdown()
    return 0 if node.ok else 1


if __name__ == "__main__":
    sys.exit(main())
