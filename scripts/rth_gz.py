#!/usr/bin/env python3
"""SITL only. Use scripts/rth_batch.sh OUT [parallel], never a hardware URL.

A dedicated Gazebo partition supplies images, lidar and scoring truth.
Exercises real PX4 v1.18 + Gazebo Harmonic SITL with:
- Persistent arming-time HomeStore (frozen at arming, never overwritten in flight).
- Full PX4 v1.18 mid-air Position -> Offboard handover via RthHandoverGate:
  20 Hz current-pose pre-stream for 2.0 s -> MAV_CMD_DO_SET_MODE (1, 6) ->
  verify COMMAND_ACK + HEARTBEAT mode==6 before RTH motion.
- Outbound BreadcrumbTrail (on blocked_crumbs) & A* detouring (on blocked,
  wall, multi_obs, table_path).
- Real PX4 v1.18 pilot takeover (stick override / Land / Takeoff-Hold) and
  companion Offboard heartbeat loss (COM_OF_LOSS_T -> Position) safety cases.
- Injects controlled position bias at the consumer outside EKF2.
"""
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from pymavlink import mavutil

from rth_test import (HomeMap, Detector, bias, boxes, clearance,
                      rotation, limit, wrap, cloud, lidar_bins, merge, route)
from rth import HomeStore, BreadcrumbTrail, RthHandoverGate
from rth_world import GZ_WORLD_MAP
from depth_obstacle import Obstacles
from obstacle_px4 import rebin_depth
from posctl_flight_test import Flight

M = mavutil.mavlink
_OB_CACHE = {}


class Sensors:
    def __init__(self, instance, case):
        from gz.transport13 import Node
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.odometry_pb2 import Odometry
        from gz.msgs10.laserscan_pb2 import LaserScan
        self.node = Node()
        self.frames = {}
        self.nearest = float('inf')
        wcase = GZ_WORLD_MAP[case]
        self.obj = boxes(wcase)
        self.origin = self.touch = None
        self.air = False
        link = '/world/rth_%s/model/rth_quad_%d/link/' % (wcase, instance)
        self.node.subscribe(Odometry, '/sim/ground_truth/odom', self.truth)
        for typ, topic, key in [(Image, '/rth/belly', 'grey'), (Image, '/camera/depth/image', 'depth'),
                                (LaserScan, link + 'link/sensor/lidar_2d_v2/scan', 'scan'),
                                (LaserScan, link + 'lidar_sensor_link/sensor/lidar/scan', 'range')]:
            self.node.subscribe(typ, topic, lambda m, k=key: self.save(k, m))

    def save(self, key, msg):
        stamp = msg.header.stamp
        self.frames[key] = (stamp.sec + stamp.nsec * 1e-9, msg)

    def truth(self, msg):
        p = msg.pose.position
        xy = np.array([p.y, p.x])
        self.nearest = min(self.nearest, clearance(xy, self.obj))
        if self.origin is None:
            self.origin = (xy, p.z)
        if p.z > self.origin[1] + .55:
            self.air = True
        if self.air and p.z <= self.origin[1] + .015 and self.touch is None:
            self.touch = float(np.linalg.norm(xy - self.origin[0]))
        self.save('truth', msg)

    def read(self):
        f = self.frames.copy()
        for k in ('truth', 'depth', 'scan', 'range', 'grey'):
            if k not in f:
                raise RuntimeError('missing Gazebo input: ' + k)
        ts = f['truth'][0]
        if any(abs(ts - f[k][0]) > .45 for k in ('depth', 'scan', 'range', 'grey')):
            raise RuntimeError('stale Gazebo input')
        return f


def perception(data, h, roll, pitch):
    scan = data['scan'][1]
    r = np.asarray(scan.ranges)
    a, da = scan.angle_min, scan.angle_step
    points = cloud(r, -a - da * np.arange(len(r)))
    lid = lidar_bins(r, a, da, roll, pitch, h)
    # Below 0.45 m AGL (final 15 cm touchdown over verified-clear home), skip
    # forward depth-camera floor grazing; 360-deg 2D lidar (0.35 m over rangefinder)
    # continues protecting all 72 bins cleanly.
    if h < 0.45:
        return points, lid.astype(np.uint16)
    depth = data['depth'][1]
    d = np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width)
    # Gazebo depth cameras emit +inf beyond far clip (clear open space), not a stereo hole.
    du = np.where(np.isposinf(d), 7500,
                  np.where(np.isfinite(d) & (d > 0), np.minimum(d * 1000, 65535), 0)).astype(np.uint16)
    key = (depth.width, depth.height)
    ob = _OB_CACHE.get(key)
    if ob is None:
        fx = depth.width / 2 / math.tan(math.radians(43.5))
        ob = Obstacles(fx, fx, depth.width / 2, depth.height / 2,
                       depth.width, depth.height, step=2, cam_dz=.22,
                       floor_margin=0.28)
        _OB_CACHE[key] = ob
    dep = rebin_depth(ob.distances(du, roll, pitch, h), ob.off, ob.inc, ob.n, 600)
    fused = merge(lid, dep)
    # Empty horizontal lidar cannot resolve a depth hole below its plane.
    forward = np.arange(-7, 8)
    blind = forward[(dep[forward] == 65535) & (lid[forward] > 800)]
    fused[blind] = 65535
    return points, fused


class Sim(Flight):
    def __init__(self, url):
        super().__init__(url)
        self.mode = None
        self.submode = None
        self.att = None
        self.local = None
        self.last_ack = None
        self.last_hb_t = 0.0

    def tick(self):
        end = (self.boot_s or 0) + .05
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            msg = self.m.recv_match(blocking=True, timeout=.05)
            if msg is None or msg.get_srcSystem() != self.m.target_system:
                continue
            kind = msg.get_type()
            if kind == 'HEARTBEAT' and msg.type != M.MAV_TYPE_GCS:
                self.armed = bool(msg.base_mode & 128)
                self.mode = (msg.custom_mode >> 16) & 255
                self.submode = (msg.custom_mode >> 24) & 255
                self.last_hb_t = self.boot_s or 0.0
            elif kind == 'COMMAND_ACK':
                self.last_ack = (msg.command, msg.result)
            elif kind == 'ATTITUDE':
                self.att = msg
            elif kind == 'LOCAL_POSITION_NED':
                self.local = msg
                self.boot_s = msg.time_boot_ms * .001
                if self.boot_s >= end:
                    self.m.mav.manual_control_send(self.m.target_system, *self.sticks, 0)
                    return
        raise RuntimeError('no recent SITL position')

    def nav_state(self):
        """Map MAVLink PX4 custom_mode main/sub to RthHandoverGate nav_state."""
        if self.mode == 3:
            return RthHandoverGate.NAV_POSCTL
        if self.mode == 6:
            return RthHandoverGate.NAV_OFFBOARD
        if self.mode == 4 and self.submode == 6:
            return RthHandoverGate.NAV_AUTO_LAND
        if self.mode == 4 and self.submode == 2:
            return RthHandoverGate.NAV_AUTO_TAKEOFF
        if self.mode == 4 and self.submode == 3:
            return RthHandoverGate.NAV_AUTO_LOITER
        return -1

    def velocity(self, cmd):
        self.m.mav.set_position_target_local_ned_send(
            int(self.boot_s * 1000), self.m.target_system, 1, M.MAV_FRAME_LOCAL_NED,
            7 | (7 << 6) | (1 << 10), 0, 0, 0, *cmd[:3], 0, 0, 0, 0, cmd[3])

    def position_hold(self, pn, pe, pd, yaw):
        # Position + yaw setpoint for 2.0 s current-pose Offboard pre-stream.
        mask = (7 << 3) | (7 << 6) | (1 << 11)  # ignore vel, accel, yaw_rate; use pos + yaw
        self.m.mav.set_position_target_local_ned_send(
            int(self.boot_s * 1000), self.m.target_system, 1, M.MAV_FRAME_LOCAL_NED,
            mask, pn, pe, pd, 0, 0, 0, 0, 0, 0, yaw, 0)

    def pos(self):
        return np.array([self.local.x, self.local.y], dtype=np.float64)

    def pos3(self):
        return np.array([self.local.x, self.local.y, self.local.z], dtype=np.float64)


def _range_hagl(data, R):
    raw_r = float(data['range'][1].ranges[0])
    if not np.isfinite(raw_r):
        return float('nan')
    return raw_r * max(0.0, float(R[2, 2]))


def _norm_sticks(sticks):
    # MAVLink manual_control: x,y,r in [-1000..1000], z in [0..1000] (500=mid).
    return [sticks[0] / 1000.0, sticks[1] / 1000.0, (sticks[2] - 500.0) / 500.0, sticks[3] / 1000.0]


def exercise(f, sensors, case, rep):
    f.mode = None
    f.tick()
    until = f.boot_s + 15
    while f.boot_s < until:
        f.tick()
    sensors.read()

    # Arm in Position mode and freeze HomeStore at arming.
    home_store = HomeStore()
    f.sticks = (0, 0, 0, 0)
    for _ in range(15):
        f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 3)
        f.cmd(M.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        for _ in range(20):
            f.tick()
        if f.armed:
            break
    if not f.armed:
        raise RuntimeError('SITL did not arm')

    data0 = sensors.read()
    R0 = rotation(f.att.roll, f.att.pitch, f.att.yaw)
    h0 = _range_hagl(data0, R0)
    home_store.update(f.boot_s, armed=True, landed=True, pos_ned=f.pos3(),
                      yaw=f.att.yaw, h=h0, pos_valid=True, h_valid=np.isfinite(h0))
    origin = np.array([home_store.record()['n'], home_store.record()['e']], dtype=np.float64)
    heading = home_store.record()['yaw']
    axes = rotation(0, 0, heading)[:2, :2]

    # Local takeoff via patched v1.18 Takeoff mode (1, 4, 2).
    f.sticks = (0, 0, 500, 0)
    f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 2)
    until = f.boot_s + 20
    while f.boot_s < until:
        f.tick()
        data = sensors.read()
        R = rotation(f.att.roll, f.att.pitch, f.att.yaw)
        if _range_hagl(data, R) > .9:
            break
    else:
        raise RuntimeError('local takeoff failed')

    # Switch to Position then Offboard to fly the outbound test trajectory.
    f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 3)
    for _ in range(45):
        f.velocity(np.zeros(4))
        f.tick()
    f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 6)
    for _ in range(40):
        f.velocity(np.zeros(4))
        f.tick()
        if f.mode == 6:
            break
    if f.mode != 6:
        raise RuntimeError('Outbound Offboard rejected')

    det = Detector('A3', pinhole=True)
    trail = BreadcrumbTrail(spacing_m=0.45, min_clearance_m=0.45, swept_radius_m=0.40)
    trail.reset(origin)
    path = [axes.dot(p) for p in route(case)]
    drift = axes.dot(bias(case, rep))
    costs = []
    grid = mapped = fix = None
    next_scan = -1.0
    bins = np.full(72, 800, dtype=np.uint16)

    # 1. Fly outbound leg, capture take-off HomeMap and optional breadcrumbs.
    end_out = f.boot_s + 60
    while path and f.boot_s < end_out:
        f.tick()
        if not f.armed or f.mode != 6:
            raise RuntimeError('unexpected mode change on outbound leg')
        t = f.boot_s
        data = sensors.read()
        a = f.att
        R = rotation(a.roll, a.pitch, a.yaw)
        h = _range_hagl(data, R)
        estimate = f.pos() - origin
        if data['scan'][0] >= next_scan:
            points, bins = perception(data, h, a.roll, a.pitch)
            next_scan = data['scan'][0] + .08
            if grid is None:
                grid = HomeMap(points.dot(R[:2, :2].T) + estimate)
            if case == 'blocked_crumbs':
                trail.record(f.pos(), h, bins, pos_valid=True, airborne=True)
        delta = path[0] - estimate
        cmd = np.r_[limit(delta, .5), np.clip(h - 1.05, -.2, .2),
                    np.clip(wrap(heading + .65 - a.yaw), -.24, .24)]
        if np.linalg.norm(delta) < .15:
            path.pop(0)
        f.velocity(cmd)
    if path:
        raise RuntimeError('outbound route timed out')

    # 2. Return to airborne Position mode (SB mid) to exercise REAL v1.18 RTH handover!
    f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 3)
    until = f.boot_s + 6
    while f.boot_s < until:
        f.tick()
        if f.mode == 3:
            break
    if f.mode != 3:
        raise RuntimeError('could not enter POSCTL before RTH handover')
    # Hover steadily in POSCTL for 1.0 s with centered sticks.
    settle_end = f.boot_s + 1.0
    while f.boot_s < settle_end:
        f.tick()

    # 3. Validate & execute RTH entry via RthHandoverGate (2.0 s prestream -> DO_SET_MODE(1,6) -> ACK+OFFBOARD).
    gate = RthHandoverGate(prestream_s=2.0, ack_timeout_s=2.0, man_override_spd=1.0)
    data = sensors.read()
    a = f.att
    R = rotation(a.roll, a.pitch, a.yaw)
    h = _range_hagl(data, R)
    crumbs = trail.points() if case == 'blocked_crumbs' else None
    ok, why = gate.request_rth(
        f.boot_s, f.armed, False, f.nav_state(), 'mid', home_store.record(),
        f.pos3(), a.yaw, h, True, True, _norm_sticks(f.sticks),
        cruise_height=1.05, breadcrumbs=crumbs)
    if not ok:
        raise RuntimeError('RTH entry rejected: ' + why)

    nav = gate.nav
    start = f.boot_s
    handover_t = None
    next_image = -1.0
    takeover_injected = False
    takeover_ok = False
    hb_dropped = False
    hb_drop_t = None
    f.last_ack = None
    end = f.boot_s + 160

    while f.boot_s < end:
        f.tick()
        t = f.boot_s
        data = sensors.read()
        a = f.att
        R = rotation(a.roll, a.pitch, a.yaw)
        h = _range_hagl(data, R)
        if not np.isfinite(h) or abs(a.time_boot_ms * .001 - t) > .4:
            raise RuntimeError('invalid range or attitude')

        # Check COMMAND_ACK for DO_SET_MODE (176).
        if f.last_ack is not None and f.last_ack[0] == M.MAV_CMD_DO_SET_MODE:
            gate.notify_mode_ack(f.last_ack[1] == M.MAV_RESULT_ACCEPTED)
            f.last_ack = None

        # Inject controlled position bias outside EKF2 once ACTIVE.
        bias_dt = 0.0 if handover_t is None else (t - handover_t)
        estimate_pos = f.pos() + drift * min(1., bias_dt / 5.)
        estimate_rel = estimate_pos - origin
        if data['scan'][0] >= next_scan:
            points, bins = perception(data, h, a.roll, a.pitch)
            next_scan = data['scan'][0] + .08
            if handover_t is not None:
                mapped = grid.offset(points, estimate_rel, a.yaw)

        # In dark case, Gazebo ambient 0.03 keeps OpticalFlow alive while belly image is darkened.
        stamp, image = data['grey']
        if nav.phase in ('acquire', 'descend') and stamp >= next_image and not nav.fallback:
            g = np.frombuffer(image.data, np.uint8).reshape(image.height, image.width, -1)
            g = g[:, :, 0] if g.shape[2] == 1 else cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
            if case == 'dark':
                g = (g // 16).astype(np.uint8)
            before = time.process_time()
            fix = det.update(g, h, R, stamp)
            costs.append(1000 * (time.process_time() - before))
            next_image = stamp + .19

        # Inject safety test faults after 5.0 s of active Offboard RTH.
        sb_pos = 'mid'
        if case == 'takeover' and handover_t is not None and (t - handover_t) >= 5.0 and not takeover_injected:
            takeover_injected = True
            if rep == 0:
                f.sticks = (650, 0, 500, 0)  # Fast pitch stick override
            elif rep == 1:
                sb_pos = 'down'
                f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)  # Land switch
            else:
                sb_pos = 'up'
                f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 2)  # Takeoff/Hold switch

        if case == 'hb_loss' and handover_t is not None and (t - handover_t) >= 5.0 and not hb_dropped:
            hb_dropped = True
            hb_drop_t = t

        if hb_dropped:
            # Companion stopped streaming Offboard setpoints! Wait for PX4 COM_OF_LOSS_T -> POSCTL.
            if f.mode == 3:
                takeover_ok = (t - hb_drop_t) <= 3.0
                nav.phase = 'cancel'
                nav.reason = 'offboard_loss_posctl_%.2fs' % (t - hb_drop_t)
                break
            if (t - hb_drop_t) > 4.0:
                nav.reason = 'px4_did_not_exit_offboard'
                break
            continue

        obs = {
            't': t,
            'pos_ned': (float(estimate_pos[0]), float(estimate_pos[1]), float(f.local.z)),
            'vel_ned': (float(f.local.vx), float(f.local.vy), float(f.local.vz)),
            'yaw': float(a.yaw),
            'h': float(h),
            'h_valid': bool(np.isfinite(h)),
            'bins': bins,
            'bins_fresh': True,
            'home': home_store.record(),
            'mapped': mapped,
            'fix': fix,
            'fresh': True,
            'pilot_override': False,
            'overhead_clear': False,
        }
        before_events = len(nav.events)
        g_out = gate.step(t, f.armed, not sensors.air, f.nav_state(), sb_pos, _norm_sticks(f.sticks), obs)
        for message in nav.events[before_events:]:
            print(message, flush=True)

        if gate.state == 'ACTIVE' and handover_t is None:
            handover_t = t

        if g_out['send_cmd'] is not None:
            _, p1, p2, p3 = g_out['send_cmd']
            f.cmd(M.MAV_CMD_DO_SET_MODE, p1, p2, p3)

        if g_out['stream_active'] and g_out['setpoint'] is not None:
            sp = g_out['setpoint']
            if g_out['control_mode'] == 'position':
                f.position_hold(sp['pn'], sp['pe'], sp['pd'], sp['yaw'])
            else:
                f.velocity(np.array([sp['vn'], sp['ve'], sp['vd'], sp['yaw_rate']], dtype=np.float64))

        if takeover_injected:
            # Verify gate cancelled & stopped streaming, then confirm PX4 exited Offboard.
            if not g_out['stream_active'] and gate.state == 'CANCELLED':
                if rep == 0:
                    f.sticks = (650, 0, 500, 0)
                    for _ in range(30):
                        f.tick()
                        if f.mode != 6:
                            break
                    f.sticks = (0, 0, 500, 0)
                else:
                    for _ in range(30):
                        f.tick()
                        if f.mode != 6:
                            break
                takeover_ok = (f.mode != 6)
                break

        if gate.state in ('HOLDING', 'ABORTED', 'CANCELLED'):
            b_arr = np.asarray(bins)
            n_unk = int(np.sum(b_arr == 65535))
            k_min = int(np.min(b_arr[b_arr != 65535])) if n_unk < 72 else -1
            m_str = None if mapped is None else np.round(mapped, 2).tolist()
            dwp_str = [np.round(w, 2).tolist() for w in nav._detour_wps[:2]]
            tp = data['truth'][1].pose.position
            print('HOLD_DIAG', gate.state, nav.phase, nav.reason, 'h=%.2f' % h,
                  'yaw=%.2f' % a.yaw,
                  'est=%s' % np.round(estimate_rel, 2).tolist(),
                  'true=%s' % [round(tp.y, 2), round(tp.x, 2)],
                  'mapped=%s' % m_str,
                  'dist=%s' % (None if nav.last_home_dist is None else round(nav.last_home_dist, 2)),
                  'dwp=%s' % dwp_str,
                  'min_cm=%d unk=%d cells=%d' % (k_min, n_unk, len(nav._map.cells)),
                  flush=True)
            break
        if gate.state == 'LANDING':
            break

    if nav.phase == 'land' and case not in ('takeover', 'hb_loss'):
        f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)
        until = f.boot_s + 30
        while f.armed and f.boot_s < until:
            f.tick()
    elif case not in ('takeover', 'hb_loss'):
        f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 3)

    landed = (nav.phase == 'land' and not f.armed and sensors.touch is not None)
    return dict(
        engine='v118-gazebo', case=case, rep=rep, drift_m=float(np.linalg.norm(drift)),
        landed=landed, error=sensors.touch if landed else None,
        clearance=sensors.nearest, contacts=int(sensors.nearest <= 0),
        phase=nav.phase, reason=nav.reason or gate.reason,
        events=nav.events, fallback=bool(nav.fallback),
        handover_s=None if handover_t is None else round(handover_t - start, 3),
        takeover_ok=takeover_ok if case in ('takeover', 'hb_loss') else None,
        home_s=None if (nav.arrival is None or handover_t is None) else nav.arrival - handover_t,
        lock_s=None if (nav.lock is None or nav.arrival is None) else nav.lock - nav.arrival,
        cpu_ms=float(np.mean(costs)) if costs else None,
    )


def _staged_px4_running(staged):
    for p in Path('/proc').glob('[0-9]*/exe'):
        try:
            if p.resolve() == staged:
                return True
        except OSError:
            continue
    return False


def main():
    cv2.setNumThreads(1)
    inst = int(os.environ['SIM_BATCH_INSTANCE'])
    name = os.environ['SIM_BATCH_CASE']
    case, rep = name.rsplit('_', 1)
    if case not in GZ_WORLD_MAP or os.environ['SIM_BATCH_MODEL'] != 'gz_rth_quad' or inst not in (1, 2):
        raise SystemExit('Only the dedicated two-slot SITL batch is supported')
    staged = Path(os.environ['SIM_BATCH_BUILD']) / 'bin/px4'
    if not _staged_px4_running(staged):
        raise SystemExit('No staged simulation')
    # Safety guard (#50/#54): refuse to run unless Gazebo was launched with a
    # no-GstCamera server config so headless SITL can never stream UDP 5600/5601.
    nogst = os.environ.get('GZ_SIM_SERVER_CONFIG_PATH', '')
    if not nogst or not Path(nogst).is_file() or 'GstCamera' in Path(nogst).read_text():
        raise SystemExit('Refusing SITL run without no-GST GZ_SIM_SERVER_CONFIG_PATH')
    os.environ.update(GZ_PARTITION='sim_batch_%d' % inst, GZ_IP='127.0.0.1')
    sensors = Sensors(inst, case)
    f = Sim('udpin:127.0.0.1:%d' % (14540 + inst))
    if f.m.target_system != inst + 1:
        raise SystemExit('Wrong simulation system')
    result = exercise(f, sensors, case, int(rep))
    print(result, flush=True)
    (Path(os.environ['SIM_BATCH_OUT']) / (name + '.json')).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
