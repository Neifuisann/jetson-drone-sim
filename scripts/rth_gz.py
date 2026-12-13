#!/usr/bin/env python3
"""SITL only. Use scripts/rth_batch.sh OUT 2, never a hardware URL.

A dedicated Gazebo partition supplies images, lidar and scoring truth.
The laptop MAVLink transport mirrors the repo's sim_batch flight tests.
Require a local staged PX4 process plus Gazebo telemetry before simulation
commands. Inject drift at the local-position consumer, outside EKF2.
"""
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from pymavlink import mavutil

from rth_test import (Return, HomeMap, Detector, CASES, bias, boxes, clearance,
                      rotation, limit, wrap, cloud, lidar_bins, merge, route)
from depth_obstacle import Obstacles
from obstacle_px4 import rebin_depth
from posctl_flight_test import Flight

M = mavutil.mavlink


class Sensors:
    def __init__(self, instance, case):
        from gz.transport13 import Node
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.odometry_pb2 import Odometry
        from gz.msgs10.laserscan_pb2 import LaserScan
        self.node = Node()
        self.frames = {}
        self.nearest = float('inf')
        self.obj = boxes(case)
        self.origin = self.touch = None
        self.air = False
        link = '/world/rth_%s/model/rth_quad_%d/link/' % (case, instance)
        self.node.subscribe(Odometry, '/sim/ground_truth/odom', self.truth)
        for typ, topic, key in [(Image, '/rth/belly', 'grey'), (Image, '/camera/depth/image', 'depth'),
                                (LaserScan, link+'link/sensor/lidar_2d_v2/scan', 'scan'),
                                (LaserScan, link+'lidar_sensor_link/sensor/lidar/scan', 'range')]:
            self.node.subscribe(typ, topic, lambda m, k=key: self.save(k, m))

    def save(self, key, msg):
        stamp = msg.header.stamp
        self.frames[key] = (stamp.sec + stamp.nsec*1e-9, msg)

    def truth(self, msg):
        p = msg.pose.position
        xy = np.array([p.y, p.x])
        self.nearest = min(self.nearest, clearance(xy, self.obj))
        if self.origin is None:
            self.origin = (xy, p.z)
        if p.z > self.origin[1]+.55:
            self.air = True
        if self.air and p.z <= self.origin[1]+.015 and self.touch is None:
            self.touch = float(np.linalg.norm(xy-self.origin[0]))
        self.save('truth', msg)

    def read(self):
        f = self.frames.copy()
        ts = f['truth'][0]
        if any(abs(ts-f[k][0]) > .45 for k in ('depth', 'scan', 'range', 'grey')):
            raise RuntimeError('stale Gazebo input')
        return f


def perception(data, h, roll, pitch):
    scan = data['scan'][1]
    r = np.asarray(scan.ranges)
    a, da = scan.angle_min, scan.angle_step
    points = cloud(r, -a-da*np.arange(len(r)))
    lid = lidar_bins(r, a, da, roll, pitch, h)
    depth = data['depth'][1]
    d = np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width)
    du = np.where(np.isfinite(d) & (d > 0), np.minimum(d*1000, 65535), 0).astype(np.uint16)
    fx = depth.width/2/math.tan(math.radians(43.5))
    ob = Obstacles(fx, fx, depth.width/2, depth.height/2, depth.width, depth.height,
                   step=2, cam_dz=.22)
    dep = rebin_depth(ob.distances(du, roll, pitch, h), ob.off, ob.inc, ob.n, 600)
    fused = merge(lid, dep)
    # Empty horizontal lidar cannot resolve a depth hole below its plane.
    forward = np.arange(-7, 8)
    blind = forward[(dep[forward] == 65535) & (lid[forward] > 800)]
    fused[blind] = 65535
    return points, fused


class Sim(Flight):
    def tick(self):
        end = (self.boot_s or 0)+.05
        deadline = time.monotonic()+8
        while time.monotonic() < deadline:
            msg = self.m.recv_match(blocking=True, timeout=.05)
            if msg is None or msg.get_srcSystem() != self.m.target_system:
                continue
            kind = msg.get_type()
            if kind == 'HEARTBEAT':
                self.armed = bool(msg.base_mode & 128)
                self.mode = (msg.custom_mode >> 16) & 255
            if kind == 'ATTITUDE':
                self.att = msg
            if kind == 'LOCAL_POSITION_NED':
                self.local = msg
                self.boot_s = msg.time_boot_ms*.001
                if self.boot_s >= end:
                    self.m.mav.manual_control_send(self.m.target_system, *self.sticks, 0)
                    return
        raise RuntimeError('no recent SITL position')

    def velocity(self, cmd):
        self.m.mav.set_position_target_local_ned_send(
            int(self.boot_s*1000), self.m.target_system, 1, M.MAV_FRAME_LOCAL_NED,
            7 | (7 << 6) | (1 << 10), 0, 0, 0, *cmd[:3], 0, 0, 0, 0, cmd[3])

    def pos(self):
        return np.array([self.local.x, self.local.y])


def exercise(f, sensors, case, rep):
    f.mode = None
    f.tick()
    until = f.boot_s+15
    while f.boot_s < until:
        f.tick()
    sensors.read()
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
    origin = f.pos()
    heading = f.att.yaw
    axes = rotation(0, 0, heading)[:2, :2]
    f.sticks = (0, 0, 500, 0)
    f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 2)
    until = f.boot_s+20
    while f.boot_s < until:
        f.tick()
        if sensors.read()['range'][1].ranges[0] > .9:
            break
    else:
        raise RuntimeError('local takeoff failed')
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
        raise RuntimeError('Offboard rejected')
    det = Detector('A3', pinhole=True)
    nav = Return(heading)
    path = [axes.dot(p) for p in route(case)]
    drift = axes.dot(bias(case, rep))
    costs = []
    start = grid = mapped = fix = None
    next_image = next_scan = -1
    end = f.boot_s+150
    while f.boot_s < end:
        f.tick()
        if not f.armed or f.mode != 6:
            raise RuntimeError('pilot or autopilot mode change')
        t = f.boot_s
        data = sensors.read()
        h = data['range'][1].ranges[0]
        a = f.att
        if not np.isfinite(h) or abs(a.time_boot_ms*.001-t) > .4:
            raise RuntimeError('invalid range or attitude')
        R = rotation(a.roll, a.pitch, a.yaw)
        estimate = f.pos()-origin
        if start is not None:
            estimate += drift*min(1., (t-start)/5.)
        if data['scan'][0] >= next_scan:
            points, bins = perception(data, h, a.roll, a.pitch)
            next_scan = data['scan'][0]+.08
            if grid is None:
                grid = HomeMap(points.dot(R[:2, :2].T)+estimate)
            if start is not None:
                mapped = grid.offset(points, estimate, a.yaw)
        if path:
            delta = path[0]-estimate
            cmd = np.r_[limit(delta, .5), np.clip(h-1.05, -.2, .2),
                        np.clip(wrap(heading+.65-a.yaw), -.24, .24)]
            if np.linalg.norm(delta) < .12:
                path.pop(0)
                if not path:
                    start = t
        else:
            stamp, image = data['grey']
            if nav.phase in ('acquire', 'descend') and stamp >= next_image and not nav.fallback:
                g = np.frombuffer(image.data, np.uint8).reshape(image.height, image.width, -1)
                g = g[:, :, 0] if g.shape[2] == 1 else cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
                before = time.process_time()
                fix = det.update(g, h, R, stamp)
                costs.append(1000*(time.process_time()-before))
                next_image = stamp+.19
            before_events = len(nav.events)
            cmd = nav.step(t, -estimate, a.yaw, h, bins, mapped, fix)
            for message in nav.events[before_events:]:
                print(message, flush=True)
            if nav.phase in ('hold', 'land'):
                break
        f.velocity(cmd)
    if nav.phase != 'land':
        f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 3)
    else:
        f.cmd(M.MAV_CMD_DO_SET_MODE, 1, 4, 6)
        until = f.boot_s+30
        while f.armed and f.boot_s < until:
            f.tick()
    landed = nav.phase == 'land' and not f.armed and sensors.touch is not None
    return dict(engine='v118-gazebo', case=case, rep=rep, landed=landed,
                error=sensors.touch if landed else None, drift_m=float(np.linalg.norm(drift)),
                clearance=sensors.nearest, contacts=int(sensors.nearest <= 0),
                reason=nav.reason, events=nav.events, fallback=nav.fallback,
                home_s=None if nav.arrival is None else nav.arrival-start,
                lock_s=None if nav.lock is None else nav.lock-nav.arrival,
                cpu_ms=float(np.mean(costs)) if costs else None)


def main():
    cv2.setNumThreads(1)
    inst = int(os.environ['SIM_BATCH_INSTANCE'])
    name = os.environ['SIM_BATCH_CASE']
    case, rep = name.split('_')
    if case not in CASES or os.environ['SIM_BATCH_MODEL'] != 'gz_rth_quad' or inst not in (1, 2):
        raise SystemExit('Only the dedicated two-slot SITL batch is supported')
    staged = Path(os.environ['SIM_BATCH_BUILD'])/'bin/px4'
    if not any(p.resolve() == staged for p in Path('/proc').glob('[0-9]*/exe')):
        raise SystemExit('No staged simulation')
    os.environ.update(GZ_PARTITION='sim_batch_%d' % inst, GZ_IP='127.0.0.1')
    sensors = Sensors(inst, case)
    f = Sim('udpin:127.0.0.1:%d' % (14540+inst))
    if f.m.target_system != inst+1:
        raise SystemExit('Wrong simulation system')
    result = exercise(f, sensors, case, int(rep))
    print(result, flush=True)
    (Path(os.environ['SIM_BATCH_OUT'])/(name+'.json')).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
