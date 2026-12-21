#!/usr/bin/env python3
"""RL navigation policy in SHADOW MODE: runs beside live VIO and logs what it would command.

It sends NOTHING anywhere: no MAVLink socket is opened (not even a heartbeat), no ROS topic is
published. Roll and pitch come from OpenVINS's own orientation, not the FC. Sending begins only
after the shadow logs have been reviewed, and only tethered (docs/rl-policy.md).

  on the Jetson, while ./vio_bench.sh runs (container drone-ros-vio, depth on):
  docker exec drone-ros-vio python3 /scripts/rl_shadow.py --policy /scripts/rl_policy.npz --goal 3,0
  ./rl_shadow.py --bench --policy rl_policy.npz        forward-pass timing only (host Python 3.6)

Inputs: /ov_msckf/poseimu (15 Hz; velocity = 3-point derivative of the poses, as vio_mavlink.py),
/camera/depth/image_rect_raw (rs_ir_pub.py, 16UC1 mm, 640x480, factory fx 385), /scan (lidar,
optional: --lidar). One policy step per depth frame.
Goals: --goal x,y[,kind] (repeatable) in metres in the frame of the drone when the script starts
(x forward, y left); the last one is the final goal (stop on it). kind: plane:nx:ny:hw for a gate
(pass direction in that frame, half width m), or "point". Default: one final goal 3 m ahead.
--vmax: the speed cap the policy is given (default 1.0 m/s, the indoor FC limit).
Log: --log dir (default /data/rl_shadow): one CSV per run, every policy step with the pose, the
observation's goal and nearest depth, the action and the velocity it would command (heading frame
and VIO frame), and the time of the policy step and of the whole step.
Python 3.6, numpy (no torch).
"""
import argparse
import math
import os
import queue
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_policy_np as rp  # noqa: E402

CSV_HEADER = ("t,stamp,x,y,z,vx,vy,yaw_deg,roll_deg,pitch_deg,goal_i,goal_x,goal_y,goal_dist,depth_min,lidar_min,"
              "act_x,act_y,cmd_fwd,cmd_left,cmd_x,cmd_y,policy_ms,step_ms,pose_age_ms\n")


def quat_to_R(x, y, z, w):
    """Unit quaternion (xyzw) -> 3x3 rotation matrix, or None if degenerate/non-finite."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)):
        return None
    n2 = x * x + y * y + z * z + w * w
    if not math.isfinite(n2) or n2 < 1e-12:
        return None
    inv = 1.0 / math.sqrt(n2)
    x, y, z, w = x * inv, y * inv, z * inv, w * inv
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def px4_quat_to_nwu_euler(qw, qx, qy, qz):
    """PX4 FRD->NED quaternion (wxyz) -> (roll, pitch, yaw) in rl_policy_np convention:
    roll positive right-side-down, pitch positive nose-up, yaw positive CCW from North.
    Returns None if degenerate or non-finite."""
    if not (math.isfinite(qw) and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
        return None
    n2 = qw * qw + qx * qx + qy * qy + qz * qz
    if not math.isfinite(n2) or n2 < 1e-12:
        return None
    inv = 1.0 / math.sqrt(n2)
    qw, qx, qy, qz = qw * inv, qx * inv, qy * inv, qz * inv
    roll_n = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    # FRD->NED aerospace pitch is ALREADY nose-up positive (same sign as rl_policy_np & FLU R[2,0]).
    pitch_n = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
    yaw_n = -math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return (roll_n, pitch_n, yaw_n)


def vel_3pt(pt1, pt2, pt3):
    """2nd-order 3-point velocity derivative at newest pose (t3, p3).
    Guards duplicate/backward timestamps (h1, h2 <= 1e-4) and non-finite inputs."""
    t1, p1 = pt1[0], pt1[1]
    t2, p2 = pt2[0], pt2[1]
    t3, p3 = pt3[0], pt3[1]
    if not (math.isfinite(t1) and math.isfinite(t2) and math.isfinite(t3)):
        return None
    h1, h2 = t2 - t1, t3 - t2
    if h1 <= 1e-4 or h2 <= 1e-4:
        return None
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    p3 = np.asarray(p3, dtype=np.float64)
    if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2)) and np.all(np.isfinite(p3))):
        return None
    v = (p1 * h2 / (h1 * (h1 + h2))
         - p2 * (h1 + h2) / (h1 * h2)
         + p3 * (h1 + 2.0 * h2) / (h2 * (h1 + h2)))
    if not np.all(np.isfinite(v)):
        return None
    return v


def parse_goals(specs):
    """'3,0' / '2,0,plane:1:0:1.0' / '1,1,point' in the start frame -> list of goal tuples."""
    if not specs:
        raise ValueError("at least one goal is required")
    out = []
    for k, s in enumerate(specs):
        f = s.split(",")
        if len(f) < 2:
            raise ValueError("invalid goal spec: %r" % (s,))
        x, y = float(f[0]), float(f[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("non-finite goal coordinates: %r" % (s,))
        last = k == len(specs) - 1
        kind = f[2] if len(f) > 2 else ("final" if last else "point")
        if last:
            out.append((x, y, rp.FINAL, 0.0, 0.0, 0.0))
        elif kind.startswith("plane"):
            parts = kind.split(":")
            if len(parts) != 4:
                raise ValueError("plane goal must be plane:nx:ny:hw (got %r)" % (kind,))
            _, nx_s, ny_s, hw_s = parts
            nx, ny, hw = float(nx_s), float(ny_s), float(hw_s)
            n = math.hypot(nx, ny)
            if not (math.isfinite(n) and math.isfinite(hw)) or n < 1e-9 or hw < 0.0:
                raise ValueError("invalid plane goal normal/half-width: %r" % (kind,))
            out.append((x, y, rp.PLANE, nx / n, ny / n, hw))
        else:
            out.append((x, y, rp.POINT, 0.0, 0.0, 0.0))
    return out


class _AsyncCsvWriter(object):
    """Bounded non-blocking CSV writer so SD card writeback stalls never block ROS callbacks."""

    def __init__(self, path, header="", maxsize=256):
        self.path = path
        self.dropped = 0
        self._q = queue.Queue(maxsize=max(1, int(maxsize)))
        self._closed = False
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._fp = open(path, "w")
        if header:
            self._fp.write(header)
        self._thread = threading.Thread(target=self._run, name="rl_shadow_csv", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                try:
                    self._fp.write(item)
                except OSError:
                    pass
        finally:
            try:
                self._fp.flush()
            except OSError:
                pass
            try:
                self._fp.close()
            except OSError:
                pass

    def write(self, line):
        if self._closed:
            return False
        try:
            self._q.put_nowait(line)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._q.put(None, timeout=2.0)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(None)
            except (queue.Empty, queue.Full):
                pass
        self._thread.join(timeout=3.0)
        if not self._fp.closed:
            try:
                self._fp.close()
            except OSError:
                pass


class ShadowCore(object):
    """Pure-NumPy shadow-mode state machine (no ROS publishers, no FC sockets)."""

    def __init__(self, pol, db, goals_rel, vmax=1.0, use_lidar=False, use_px4=False,
                 lidar_rmin=0.1, hagl=1.0, log_path=None,
                 use_shield=False, shield_standoff=0.92,
                 wall_clock=time.time, mono_clock=time.monotonic):
        self.pol = pol
        self.db = db
        self.goals_rel = list(goals_rel)
        self.vmax = max(0.0, float(vmax))
        self.use_lidar = bool(use_lidar)
        self.use_px4 = bool(use_px4)
        self.lidar_rmin = float(lidar_rmin)
        self.shield = rp.SafetyShield(hard_standoff=float(shield_standoff), mode="cbf_qp") if use_shield else None
        self._wall = wall_clock
        self._mono = mono_clock
        self.writer = _AsyncCsvWriter(log_path, CSV_HEADER) if log_path else None
        self.st = {
            "poses": [], "px4_state": None, "px4_att": None, "hagl": float(hagl),
            "goals": None, "act": np.zeros(2, dtype=np.float32), "scan": None,
            "n": 0, "ms": 0.0, "t_print": self._mono(),
        }

    def close(self):
        if self.writer is not None:
            self.writer.close()

    def on_vio_pose(self, t_stamp, pos_xyz, quat_xyzw):
        if not math.isfinite(t_stamp):
            return False
        p = np.asarray(pos_xyz, dtype=np.float64)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            return False
        R = quat_to_R(float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3]))
        if R is None:
            return False
        poses = self.st["poses"]
        # Backward timestamp jump resets the 3-point velocity window, recurrent hidden state & shield buffers
        if poses and t_stamp <= poses[-1][0]:
            poses = []
            if hasattr(self.pol, "reset"):
                self.pol.reset()
            if self.shield is not None and hasattr(self.shield, "reset"):
                self.shield.reset()
            self.st["act"].fill(0.0)
        poses.append((float(t_stamp), p, R, self._mono()))
        self.st["poses"] = poses[-3:]
        return True

    def on_scan_arrays(self, angles, ranges):
        self.st["scan"] = (self._mono(), np.asarray(angles, dtype=np.float64), np.asarray(ranges, dtype=np.float64))

    def on_px4_att_quat(self, qw, qx, qy, qz):
        eul = px4_quat_to_nwu_euler(qw, qx, qy, qz)
        if eul is None:
            return False
        self.st["px4_att"] = eul
        return True

    def on_px4_lpos_values(self, ts_us, xy_valid, v_xy_valid, x, y, z, vx, vy, vz, db_valid, dist_bottom):
        if db_valid and math.isfinite(dist_bottom) and 0.0 < float(dist_bottom) < 100.0:
            self.st["hagl"] = float(dist_bottom)
        if not (xy_valid and v_xy_valid):
            self.st["px4_state"] = None
            if hasattr(self.pol, "reset"):
                self.pol.reset()
            if self.shield is not None and hasattr(self.shield, "reset"):
                self.shield.reset()
            self.st["act"].fill(0.0)
            return False
        if self.st["px4_att"] is None:
            return False
        if not (math.isfinite(ts_us) and math.isfinite(x) and math.isfinite(y) and math.isfinite(z)
                and math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
            return False
        ts_s = float(ts_us) * 1e-6
        prev_ps = self.st["px4_state"]
        # Backward PX4 timestamp jump resets recurrent hidden state, shield buffers & action history
        if prev_ps is not None and ts_s < prev_ps[0]:
            if hasattr(self.pol, "reset"):
                self.pol.reset()
            if self.shield is not None and hasattr(self.shield, "reset"):
                self.shield.reset()
            self.st["act"].fill(0.0)
        roll_n, pitch_n, yaw_n = self.st["px4_att"]
        # NED -> NWU (x forward/north, y left/west, z up)
        self.st["px4_state"] = (
            ts_s,
            np.array([float(x), -float(y), -float(z)], dtype=np.float64),
            np.array([float(vx), -float(vy), -float(vz)], dtype=np.float64),
            roll_n, pitch_n, yaw_n, self._mono(),
        )
        return True

    def step_depth(self, z_m, stamp):
        t0 = time.perf_counter()
        st = self.st
        if self.use_px4:
            ps = st["px4_state"]
            if ps is None:
                return None
            _, p3, v, roll, pitch, yaw, rx = ps
        else:
            P = st["poses"]
            if len(P) < 3:
                return None
            v = vel_3pt(P[0], P[1], P[2])
            if v is None:
                return None
            _, p3, R, rx = P[2]
            yaw = math.atan2(R[1, 0], R[0, 0])
            pitch = math.asin(max(-1.0, min(1.0, R[2, 0])))   # nose up positive (FLU body)
            roll = math.atan2(R[2, 1], R[2, 2])               # right side down positive
        if not (np.all(np.isfinite(p3)) and np.all(np.isfinite(v))
                and math.isfinite(yaw) and math.isfinite(roll) and math.isfinite(pitch)):
            return None
        if st["goals"] is None:
            # goals were given in the frame of the drone now: put them in the navigation frame
            R0 = rp.rot2(yaw)
            g = []
            for (x, y, k, nx, ny, hw) in self.goals_rel:
                q = p3[:2] + R0.dot([x, y])
                n = R0.dot([nx, ny])
                g.append((q[0], q[1], k, n[0], n[1], hw))
            st["goals"] = rp.Goals(g)
            print("rl_shadow: goals in the navigation frame: %s" % ", ".join("(%.2f, %.2f)" % (q[0], q[1]) for q in g),
                  flush=True)
        G = st["goals"]
        G.update(p3[:2], v[:2])
        g1, g2 = G.current()
        if G.done or g1 is None:
            if not G.g:
                return None
            g1 = G.g[-1]
        dbins = self.db.bins(z_m, roll, pitch, st["hagl"])
        mono_now = self._mono()
        lb = None
        if self.use_lidar:
            lb = np.full(rp.N_LIDAR, np.inf)
            if st["scan"] is not None:
                scan_age = mono_now - st["scan"][0]
                if 0.0 <= scan_age < 0.5:
                    lb = rp.lidar_bins(st["scan"][1], st["scan"][2], rmin=self.lidar_rmin)
        vh_meas = rp.rot2(-yaw).dot(v[:2])
        stamp_f = float(stamp) if math.isfinite(float(stamp)) else None
        t_shield = stamp_f
        temporal = None
        arch = getattr(self.pol, "arch", "mlp")
        if self.shield is not None and arch == "circ_gru_v7":
            self.shield.observe(depth_bins=dbins, lidar_bins_m=lb, v_meas=vh_meas, t_s=stamp_f, yaw=yaw)
            t_shield = self.shield._last_t
            temporal = self.shield.get_v7_temporal_obs()
        o = rp.build_obs(p3[:2], v[:2], yaw, roll, pitch, g1, g2, self.vmax, st["act"], dbins, lb)
        tp = time.perf_counter()
        if arch == "circ_gru_v7":
            act = self.pol(o, temporal=temporal)
        else:
            act = self.pol(o)
        pms = (time.perf_counter() - tp) * 1e3
        if np.all(np.isfinite(act)):
            st["act"] = np.clip(act, -1.0, 1.0).astype(np.float32)
        else:
            act = np.zeros(rp.ACT_DIM, dtype=np.float32)
            st["act"] = act
        vh = rp.action_to_vel(act, self.vmax)
        shield_active = False
        if self.shield is not None:
            vh, _, _, shield_active = self.shield.filter_vel(
                vh, dbins, lb, vmax=self.vmax, v_meas=vh_meas, t_s=t_shield, yaw=yaw
            )
            st["act"] = np.clip(vh / max(self.vmax, 1e-6), -1.0, 1.0).astype(np.float32)
        vw = rp.rot2(yaw).dot(vh)
        sms = (time.perf_counter() - t0) * 1e3
        now_wall = self._wall()
        mono_now = self._mono()
        pose_age_ms = max(0.0, (mono_now - rx) * 1e3)
        gd = math.hypot(g1[0] - p3[0], g1[1] - p3[1])
        dmin = float(np.min(dbins))
        lmin = float(np.min(lb)) if lb is not None else float("nan")
        if self.writer is not None:
            self.writer.write(
                "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,"
                "%.3f,%.3f,%.3f,%.2f,%.0f\n" % (
                    now_wall, float(stamp), p3[0], p3[1], p3[2], v[0], v[1], math.degrees(yaw), math.degrees(roll),
                    math.degrees(pitch), G.i, g1[0], g1[1], gd, dmin, lmin,
                    act[0], act[1], vh[0], vh[1], vw[0], vw[1], pms, sms, pose_age_ms))
        st["n"] += 1
        st["ms"] += sms
        dt_print = mono_now - st["t_print"]
        if dt_print > 5.0:
            n = max(st["n"], 1)
            print("rl_shadow: %.1f Hz, step %.1f ms (policy %.2f) | goal %d/%d %.2f m%s | would command fwd %+.2f "
                  "left %+.2f m/s | nearest depth %.2f m" % (
                      st["n"] / dt_print, st["ms"] / n, pms, G.i, len(G.g), gd,
                      " (reached)" if G.done else "", vh[0], vh[1], dmin), flush=True)
            st["n"], st["ms"], st["t_print"] = 0, 0.0, mono_now
        return {
            "act": act, "vh": vh, "vw": vw, "depth_min": dmin, "lidar_min": lmin,
            "policy_ms": pms, "step_ms": sms, "pose_age_ms": pose_age_ms,
            "shield_active": shield_active, "arch": getattr(self.pol, "arch", "mlp"),
        }


def bench(a):
    pol = rp.Policy(a.policy)
    if hasattr(pol, "reset"):
        pol.reset()
    n_iter = max(1, int(a.n))
    rng = np.random.RandomState(0)
    obs = rng.uniform(-1, 1, (n_iter, rp.OBS_DIM)).astype(np.float32)
    for i in range(min(50, n_iter)):
        pol(obs[i])
    t = []
    temp_sample = None
    if getattr(pol, "arch", "") == "circ_gru_v7":
        temp_sample = (
            rng.uniform(0.1, 1.0, rp.N_LIDAR).astype(np.float32),
            rng.uniform(0.0, 0.5, rp.N_LIDAR).astype(np.float32),
            rng.uniform(0.1, 1.0, rp.N_DEPTH).astype(np.float32),
            np.array([0.0, 0.25, 0.1, 0.05], dtype=np.float32),
        )
    for i in range(n_iter):
        t0 = time.perf_counter()
        if temp_sample is not None:
            pol(obs[i], temporal=temp_sample)
        else:
            pol(obs[i])
        t.append((time.perf_counter() - t0) * 1e3)
    sh = rp.SafetyShield(hard_standoff=float(getattr(a, "standoff", 0.92)), mode="cbf_qp")
    db_sample = rng.uniform(0.7, 5.0, rp.N_DEPTH).astype(np.float32)
    lb_sample = rng.uniform(0.8, 6.0, rp.N_LIDAR).astype(np.float32)
    ts_sh = []
    for i in range(min(500, n_iter)):
        t0 = time.perf_counter()
        sh.filter_vel(np.array([0.8, 0.2], dtype=np.float32), db_sample, lb_sample, vmax=1.0)
        ts_sh.append((time.perf_counter() - t0) * 1e3)
    db = rp.DepthBins(385.0, 385.0, 320.0, 240.0, 640, 480, step=4)
    z = (rng.uniform(0.5, 8.0, (480, 640)) * (rng.uniform(0, 1, (480, 640)) > 0.2)).astype(np.float32)
    td = []
    for i in range(100):
        t0 = time.perf_counter()
        db.bins(z, 0.05, -0.1, 1.0)
        td.append((time.perf_counter() - t0) * 1e3)
    print("policy %s [arch=%s] (%s): forward pass median %.3f ms, p99 %.3f ms over %d; "
          "CBF-QP shield median %.3f ms, p99 %.3f ms; depth binning (640x480, step 4) "
          "median %.2f ms, p99 %.2f ms; numpy %s, python %s" % (
              a.policy, getattr(pol, "arch", "mlp"), pol.meta, np.median(t), np.percentile(t, 99), n_iter,
              np.median(ts_sh), np.percentile(ts_sh, 99), np.median(td), np.percentile(td, 99),
              np.__version__, sys.version.split()[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--goal", action="append", default=[])
    ap.add_argument("--vmax", type=float, default=1.0)
    ap.add_argument("--lidar", action="store_true", help="use /scan (ydlidar_s2.py) for the lidar sectors")
    ap.add_argument("--shield", action="store_true", help="apply CBF-QP SafetyShield in shadow mode")
    ap.add_argument("--standoff", type=float, default=0.92, help="m, CBF-QP SafetyShield standoff radius")
    ap.add_argument("--px4", action="store_true",
                    help="Kakute H7 PX4 shadow mode: read EKF pose/vel/att/HAGL from /fmu/out/* (still sends NOTHING)")
    ap.add_argument("--cam-pitch", type=float, default=None,
                    help="deg, D430 nose-down tilt on frame (default 8.6 with --px4, 0.0 on bench)")
    ap.add_argument("--rmin", type=float, default=None,
                    help="m, min depth/lidar range (default 0.35 with --px4 to clear arms/props, 0.20 on bench)")
    ap.add_argument("--fx", type=float, default=385.0, help="depth intrinsics (factory, 640x480)")
    ap.add_argument("--hagl", type=float, default=1.0, help="m above the floor, for the depth band (no FC link)")
    ap.add_argument("--log", default="/data/rl_shadow")
    ap.add_argument("--bench", action="store_true", help="time the forward pass and depth binning, then exit")
    ap.add_argument("-n", type=int, default=2000)
    a = ap.parse_args()
    if a.bench:
        return bench(a)
    cam_pitch_deg = (8.6 if a.px4 else 0.0) if a.cam_pitch is None else float(a.cam_pitch)
    rmin = (0.35 if a.px4 else 0.2) if a.rmin is None else float(a.rmin)
    lidar_rmin = 0.35 if a.px4 else 0.1
    goals_rel = parse_goals(a.goal or ["3,0"])
    pol = rp.Policy(a.policy)
    db = rp.DepthBins(a.fx, a.fx, 320.0, 240.0, 640, 480, step=4, rmin=rmin,
                      cam_pitch=-math.radians(cam_pitch_deg))

    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from sensor_msgs.msg import Image, LaserScan
    from depth_obstacle import parse_image

    os.makedirs(a.log, exist_ok=True)
    path = os.path.join(a.log, "shadow_%s.csv" % time.strftime("%Y%m%d_%H%M%S"))
    core = ShadowCore(pol, db, goals_rel, vmax=a.vmax, use_lidar=a.lidar, use_px4=a.px4,
                      lidar_rmin=lidar_rmin, hagl=a.hagl, log_path=path,
                      use_shield=a.shield, shield_standoff=a.standoff)
    print("rl_shadow: %s (%s), vmax %.1f m/s, cam_pitch %.1f deg, rmin %.2f m, %d goals, log %s. SHADOW: nothing is sent." % (
        a.policy, pol.meta, a.vmax, cam_pitch_deg, rmin, len(goals_rel), path), flush=True)

    node = None
    try:
        rclpy.init()
        node = rclpy.create_node("rl_shadow")

        def on_pose(m):
            p, o = m.pose.pose.position, m.pose.pose.orientation
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            core.on_vio_pose(t, (p.x, p.y, p.z), (o.x, o.y, o.z, o.w))

        def on_scan(m):
            core.on_scan_arrays(m.angle_min + m.angle_increment * np.arange(len(m.ranges)), m.ranges)

        def on_depth(raw):
            try:
                stamp, h, w, enc, data = parse_image(raw)
            except ValueError:
                return
            if enc != "16UC1" or h <= 0 or w <= 0 or data.size < h * w * 2:
                return
            z = data[:h * w * 2].view(np.uint16).reshape(h, w).astype(np.float32) * 0.001
            core.step_depth(z, stamp)

        if a.px4:
            from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
            from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition
            from px4_cdr import AttitudeParser, LocalPositionParser
            qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
            att_p = AttitudeParser(VehicleAttitude)
            lpos_p = LocalPositionParser(VehicleLocalPosition)

            def on_px4_att(raw):
                try:
                    _, _, qw, qx, qy, qz = att_p.unpack(raw)
                except ValueError:
                    return
                core.on_px4_att_quat(qw, qx, qy, qz)

            def on_px4_lpos(raw):
                try:
                    (ts, _, xy_valid, _, v_xy_valid, _, x, y, z, _, vx, vy, vz, _, _,
                     db_valid, dist_bottom) = lpos_p.unpack(raw)
                except ValueError:
                    return
                core.on_px4_lpos_values(ts, xy_valid, v_xy_valid, x, y, z, vx, vy, vz, db_valid, dist_bottom)

            node.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", on_px4_att, qos, raw=True)
            for nm in ("/fmu/out/vehicle_local_position", "/fmu/out/vehicle_local_position_v1"):
                node.create_subscription(VehicleLocalPosition, nm, on_px4_lpos, qos, raw=True)
        else:
            node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 20)
        node.create_subscription(Image, "/camera/depth/image_rect_raw", on_depth, 2, raw=True)
        if a.lidar:
            from rclpy.qos import qos_profile_sensor_data
            node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
    finally:
        core.close()
        if node is not None:
            node.destroy_node()
        print("rl_shadow: log %s" % path, flush=True)


if __name__ == "__main__":
    sys.exit(main())
