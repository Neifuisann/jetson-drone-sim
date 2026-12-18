"""Shadow XY estimate for pos_supervisor.py --fusion-shadow --log DIR (no ROS outputs).

All times are seconds on the ROS clock. Keep a short FC sample history so late
measurements compare against motion at acquisition. The state is an offset
from the EKF, never an independent observation of the EKF. Only relative VIO
motion and already accepted scan matches change that offset. Python 3.6.
"""
import collections
import math


def limited(x, y, limit):
    scale = min(1.0, limit / max(math.hypot(x, y), 1e-12))
    return x * scale, y * scale


class ShadowXY:
    HEADER = "t,x,y,offset_x,offset_y,fc_age_s,vio_age_s,lidar_age_s,vio_steps,fixes,skipped\n"

    def __init__(self, stale_vio=0.5, stale_lidar=0.9, bridge=2.5):
        self.stale_vio, self.stale_lidar, self.bridge = stale_vio, stale_lidar, bridge
        self.fc = collections.deque(maxlen=160)
        self.steps = collections.deque(maxlen=80)
        self.vio_steps = self.fixes = self.skipped = 0
        self.reset()

    def reset(self):
        self.fc.clear()
        self.steps.clear()
        self.prev = None
        self.tv = self.tl = self.last_motion = -math.inf
        self.dx = self.dy = 0.0

    def position(self, now, stamp, x, y, epoch):
        """Reject foreign clock domains and old messages. Epoch changes on FC resets."""
        if not all(map(math.isfinite, (now, stamp, x, y))) or not -0.025 <= now - stamp <= 0.15:
            self.skipped += 1
            return
        if self.fc:
            t, _, _, old = self.fc[-1]
            if stamp <= t:
                self.skipped += 1
                return
            expired = math.isfinite(self.last_motion) and stamp - self.last_motion > self.bridge
            if epoch != old or stamp - t > 0.15 or expired:
                self.reset()
        self.fc.append((stamp, x, y, epoch))

    def at(self, t):
        if not self.fc or t < self.fc[0][0] or t > self.fc[-1][0]:
            return None
        b = self.fc[-1]
        for a in reversed(self.fc):
            if a[0] <= t:
                f = (t - a[0]) / max(1e-9, b[0] - a[0])
                return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])
            b = a

    def on_vio(self, now, stamp, supervisor):
        vs = supervisor.vio_state
        if vs and vs["stamp"] == stamp and vs["usable"]:
            self.vio(now, stamp, vs["p_L"], supervisor.vio_R_al, supervisor.vio_sessions, vs["q"])
        else:
            self.prev = None

    def vio(self, now, t, p, rotation, session, quality):
        """Use raw VIO increments so a translation re-anchor cannot move the estimate."""
        e = self.at(t)
        if (e is None or t <= self.tv or not 0 <= now - t <= self.stale_vio or
                not all(map(math.isfinite, (p[0], p[1], quality, rotation[0][0], rotation[1][0])))):
            self.skipped += 1
            return
        self.tv = t
        old = self.prev
        self.prev = (t, p[0], p[1], e, session) if quality >= 50 else None
        if self.prev is None or old is None or old[4] != session or t - old[0] > 0.30:
            return
        dt = t - old[0]
        x, y = p[0] - old[1], p[1] - old[2]
        c, s = rotation[0][0], rotation[1][0]
        rx = c*x - s*y - (e[0] - old[3][0])
        ry = s*x + c*y - (e[1] - old[3][1])
        if math.hypot(rx, ry) > max(0.08, 0.8 * dt):
            self.prev = None
            self.skipped += 1
            return
        # Clip disagreement to 0.35 m/s. Do not integrate motion already covered by a fix.
        if t <= self.tl:
            return
        weight = min(1.0, quality / 100.0) * min(1.0, (t - self.tl) / dt)
        u, v = limited(rx, ry, 0.35 * dt)
        self.dx += weight * u
        self.dy += weight * v
        self.steps.append((max(old[0], self.tl), t, weight*u, weight*v))
        self.vio_steps += 1
        self.last_motion = max(self.last_motion, t)

    def lidar(self, now, fix):
        """Once per supervisor-approved match, after its outlier and two-scan relock gates."""
        t = fix["t"]
        e = self.at(t)
        if (e is None or t <= self.tl or not 0 <= now - t <= self.stale_lidar or
                not all(map(math.isfinite, (fix["x"], fix["y"], fix["inl"]))) or
                fix["rank"] not in (2, 3) or not 0.5 <= fix["inl"] <= 1):
            self.skipped += 1
            return
        rx, ry = fix["x"] - e[0] - self.dx, fix["y"] - e[1] - self.dy
        # Rewind the VIO part to scan time. Older lidar corrections are already included.
        for start, end, u, v in reversed(self.steps):
            if end <= t:
                break
            fraction = min(1.0, (end - t) / (end - start))
            rx += fraction*u
            ry += fraction*v
        if fix["rank"] == 2:
            normal = fix.get("u_ned")
            if normal is None or not abs(math.hypot(*normal) - 1.0) < 1e-3:
                self.skipped += 1
                return
            nx, ny = normal
            cross = nx*rx + ny*ry
            rx, ry = nx*cross, ny*cross
        # Time-based gain, 0.35-0.70 s time constant. Bound even a confirmed distant relock.
        dt = min(0.25, t - self.tl)
        gain = 1.0 - math.exp(-dt * fix["inl"] / 0.35)
        u, v = limited(gain*rx, gain*ry, 0.30 * dt)
        self.dx += u
        self.dy += v
        self.tl = t
        self.last_motion = max(self.last_motion, t)
        self.fixes += 1

    def estimate(self, now):
        if not self.fc or not -0.025 <= now - self.fc[-1][0] <= 0.15 or now - self.last_motion > self.bridge:
            return None
        _, x, y, _ = self.fc[-1]
        return x + self.dx, y + self.dy

    def row(self, now):
        x, y = self.estimate(now) or (math.nan, math.nan)
        fc_age = now - self.fc[-1][0] if self.fc else math.nan
        return "%.6f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%d,%d,%d\n" % (
            now, x, y, self.dx, self.dy, fc_age, now - self.tv, now - self.tl,
            self.vio_steps, self.fixes, self.skipped)
