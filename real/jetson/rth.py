"""Transport-free RTH prototype. Exercise with python3 scripts/rth_test.py.

20 Hz NED velocity requests. Reserve 0.4 m around the vehicle plus 0.8 m
clearance. Turn at 14 deg/s to leave tracking margin. Latch faults and
pilot exits. A fresh instance is required for each simulated flight.
The calling transport owns timestamps, estimation and the mode handover.
"""
import math
import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def limit(v, speed):
    return v * min(1., speed/max(np.linalg.norm(v), .00001))


class Return(object):
    def __init__(self, heading, height=1.05):
        self.heading = heading
        self.height = height
        self.phase = 'face'
        self.reason = ''
        self.prev_h = None
        self.side = None
        self.fallback = False
        self.block = self.arrival = self.lock = self.lost = None
        self.events = []

    def stop(self, reason):
        self.phase, self.reason = 'hold', reason
        return np.zeros(4)

    def step(self, t, home, yaw, h, bins, mapped=None, fix=None, fresh=True,
             pilot=False, overhead=False):
        """home and mapped point from current IMU to home in N,E metres.
        bins are obstacle_px4 body centimetres. Return vn,ve,vd,yaw rate.
        """
        if pilot:
            self.phase = 'cancel'
        if self.phase in ('hold', 'land', 'cancel'):
            return np.zeros(4)
        if (not fresh or home is None or bins is None or len(bins) != 72 or
                not np.isfinite([*home, yaw, h]).all() or not np.isfinite(bins).all()
                or h < .12 or (mapped is not None and not np.isfinite(mapped).all())):
            return self.stop('stale or invalid inputs')
        if self.phase == 'recover':
            if not overhead or h >= self.target or t >= self.until:
                return self.stop('range edge')
            return np.array([0., 0., -.2, 0.])
        if self.phase == 'descend' and abs(h-self.prev_h) > .12:
            if not overhead:
                return self.stop('range edge, overhead unknown')
            self.phase, self.target, self.until = 'recover', h+.30, t+1.6
            return np.zeros(4)
        self.prev_h = h
        v = np.zeros(4)
        angles = yaw + np.arange(72)*math.pi/36
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))
        bins = np.asarray(bins)
        clear = np.where(bins == 65535, 0., bins*.01)
        nearest = int(np.argmin(np.where(bins == 65535, np.inf, clear)))
        goal = np.array(mapped if mapped is not None else home)
        distance = np.linalg.norm(goal)
        if self.phase in ('face', 'return', 'side'):
            v[2] = np.clip(h-self.height, -.2, .2)
            if distance < .12 and abs(h-self.height) < .12:
                self.phase = 'align'
            else:
                wanted = math.atan2(goal[1], goal[0])
                if self.phase == 'side':
                    goal = np.array(home)-self.side
                    wanted = self.side_yaw
                    if np.linalg.norm(goal) < .08:
                        self.phase = 'return'
                        self.block = None
                        return v
                err = wrap(wanted-yaw)
                v[3] = np.clip(err, -.244, .244)
                if abs(err) < .12 and abs(v[2]) < .08:
                    if self.phase == 'face':
                        self.phase = 'return'
                    v[:2] = limit(goal*.85, .35 if self.phase == 'side' else .55)
        if self.phase == 'align':
            err = wrap(self.heading-yaw)
            v[3] = np.clip(err, -.244, .244)
            if abs(err) < .06:
                self.phase, self.arrival = 'acquire', t
        if self.phase in ('acquire', 'descend'):
            if np.any(clear < 1.2):
                return self.stop('descent clearance unknown or obstructed')
            if not self.fallback and fix and fix['locked']:
                goal = np.array([fix['n'], fix['e']])
                if not np.isfinite(goal).all() or np.linalg.norm(goal) > .85:
                    return self.stop('implausible pad fix')
                self.lost = None
                if self.lock is None:
                    self.lock = t
            elif self.phase == 'acquire' and t-self.arrival < 4:
                return v
            elif self.lock is not None:
                if self.lost is None:
                    self.lost = t
                if t-self.lost > 2:
                    return self.stop('pad lost')
                return v
            else:
                if mapped is None:
                    return self.stop('no pad or map')
                if not self.fallback:
                    self.events.append('No pad lock. Landing at lidar-map home.')
                self.fallback = True
                goal = np.asarray(mapped)
            v[:2] = limit(goal*.9, .14)
            if np.linalg.norm(goal) < .07:
                self.phase = 'descend'
                v[2] = .16
                if h <= .30:
                    self.phase = 'land'
                    return np.zeros(4)
        if bins[nearest] != 65535 and clear[nearest] < 1.2:
            v[:2] = -dirs[nearest]*.12
            v[2] = 0.
        if np.linalg.norm(v[:2]) > .001:
            along = dirs.dot(v[:2]/np.linalg.norm(v[:2]))
            corridor = along > .92
            room = min(clear[corridor])-1.2
            # Also constrain closing speed against obstacles beside the path.
            for k in np.flatnonzero((along > .01) & (clear < 1.8) & (bins != 65535)):
                room = min(room, (clear[k]-1.2)/along[k])
            v[:2] = limit(v[:2], max(0., room*.85))
            if room < .09:
                if self.block is None:
                    self.block = t
                if t-self.block > 2:
                    if self.side is not None or self.phase != 'return':
                        return self.stop('route blocked')
                    choices = [(min(clear[dirs.dot(d) > .85]), d) for d in (dirs[18], dirs[54])]
                    space, direction = max(choices, key=lambda a: a[0])
                    if space < 2.3:
                        return self.stop('no clear sidestep')
                    self.side = np.array(home)-direction
                    self.side_yaw, self.phase, self.block = yaw, 'side', None
                    self.events.append('bounded sidestep')
            else:
                self.block = None
        return v
