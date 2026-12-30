#!/usr/bin/env python3
"""Where a GPS point lies in the EKF's frame, for the open part of a way A -> B (docs/indoor-outdoor-route.md).

Not connected to the flight programs yet (2026-12-25): no GPS data has ever come from this drone.

GPS never moves the position the FC holds. The EKF's frame has a free heading (no compass) and drifts slowly. This works out
where north and a point on the ground lie in that frame, and the waypoint moves instead, as with points of a lidar map.

  g = GpsPlace(); g.on_ekf(t, n, e) at 5-50 Hz; g.on_gps(t, lat, lon, eph, sacc, sats, fix, vn, ve) at 1-10 Hz
  g.point(lat, lon) -> (n, e, std) in the EKF's frame, or None; g.sure(t); g.why

Why each number is what it is (none measured on this drone's GPS yet):
  BIAS_STD 1.5 m, BIAS_TAU 200 s   GPS errors change slowly, so averaging does not remove them. The filter keeps them as a state of
                     its own; without it, it would claim centimetres after a minute
  TURN_RW 0.17 deg/sqrt(s)   heading of the EKF: 1 deg median, 2.6 deg p90 in 80 s against the hall map (2026-12-25)
  WAY 0.03           the EKF's distance is off by about 2-3 % of the way
  START_M 5          metres of movement before the direction of north is taken from the GPS speed. No compass: a hovering drone cannot know
  JUMP_S 5           fixes refused for this long: not sure any more. Beside a building GPS can jump 5-15 m and still report a small error
"""
import math

import numpy as np

EARTH_M = 6378137.0
MIN_SATS, MAX_EPH, MAX_SACC = 9, 3.0, 0.7
BIAS_STD, BIAS_TAU = 1.5, 200.0
WHITE_STD = 0.4
TURN_RW = math.radians(0.17)
WAY = 0.03
START_M, START_FIT = 5.0, 0.90
GATE2 = 11.8                # chi-square, 2 values, 99.7 %
JUMP_S, OLD_S = 5.0, 2.0
SURE_M, SURE_DEG = 3.0, 3.0


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _finite(*v):
    try:
        return all(math.isfinite(float(k)) for k in v)
    except (TypeError, ValueError):
        return False


class GpsPlace(object):
    def __init__(self):
        self.origin = None      # lat, lon of the first good fix: metres north, east from there
        self.ekf = []           # (t, n, e) of the last 2 s
        self.why = "no GPS fix yet"
        self.reset()

    def reset(self):
        """The EKF's frame jumped, or the GPS was away for long: north has to be found again."""
        self.x = None           # north, east (true, m from origin), heading of the EKF frame against north, GPS error north, east
        self.P = None
        self.t = None           # time of x
        self.at = None          # EKF position at that time
        self.sum, self.way_g, self.way_e, self.t_g = 0j, 0.0, 0.0, None
        self.bad_since, self.t_ok = None, None

    def on_ekf(self, t, n, e):
        if _finite(t, n, e) and (not self.ekf or t > self.ekf[-1][0]):
            self.ekf.append((float(t), float(n), float(e)))
            while len(self.ekf) > 2 and self.ekf[0][0] < t - 2.0:
                self.ekf.pop(0)

    def _ekf_at(self, t):
        """(n, e, vn, ve) at t, or None when there is no sample within 0.3 s on either side."""
        E = self.ekf
        if len(E) < 2 or t < E[0][0] or t > E[-1][0] + 0.3:
            return None
        i = next((k for k in range(1, len(E)) if E[k][0] >= t), len(E) - 1)
        a, b = E[i - 1], E[i]
        if b[0] - a[0] > 0.6:
            return None
        u = (t - a[0]) / (b[0] - a[0])
        j = max(0, i - 1)
        while j > 0 and b[0] - E[j][0] < 0.2:       # speed over at least 0.2 s
            j -= 1
        dt = b[0] - E[j][0]
        return a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), (b[1] - E[j][1]) / dt, (b[2] - E[j][2]) / dt

    def metres(self, lat, lon):
        k = math.radians(1.0) * EARTH_M
        return (lat - self.origin[0]) * k, (lon - self.origin[1]) * k * math.cos(math.radians(self.origin[0]))

    def on_gps(self, t, lat, lon, eph, sacc, sats, fix, vn, ve):
        """-> "ok", "waiting", "refused" or "bad"."""
        if not _finite(t, lat, lon, eph, sacc, vn, ve) or fix < 3 or sats < MIN_SATS or eph > MAX_EPH or eph <= 0 or sacc > MAX_SACC:
            self.why = "GPS fix not good enough"
            return "bad"
        ek = self._ekf_at(t)
        if ek is None:
            self.why = "no FC position at the time of the GPS fix"
            return "bad"
        if self.origin is None:
            self.origin = (float(lat), float(lon))
        z = np.array(self.metres(lat, lon))
        if self.x is not None and not 0.0 < t - self.t <= 30.0:
            self.reset()
        if self.x is None:
            return self._start(t, z, ek, eph, vn, ve)
        self._move(t, ek)
        s = max(WHITE_STD, 0.2 * eph)
        H = np.zeros((2, 5))
        H[0, 0] = H[1, 1] = H[0, 3] = H[1, 4] = 1.0
        ok = self._update(z - self.x[:2] - self.x[3:], H, s * s)
        # speed: this is what shows north
        c, q = math.cos(self.x[2]), math.sin(self.x[2])
        v = np.array([c * ek[2] + q * ek[3], -q * ek[2] + c * ek[3]])
        H = np.zeros((2, 5))
        H[0, 2], H[1, 2] = v[1], -v[0]
        sv = max(0.15, sacc) + 0.05 * math.hypot(*v)
        # one fix a second counts in full; at 10 a second the errors are the same ones again
        n = max(1.0, 1.0 / max(self.dt, 0.05))
        ok_v = self._update(np.array([vn, ve]) - v, H, sv * sv * n)
        if ok and ok_v:
            self.bad_since, self.t_ok = None, t
            self.why = None if self.sure(t) else "GPS place still too rough"
            return "ok"
        if self.bad_since is None:
            self.bad_since = t
        if t - self.bad_since > JUMP_S:
            self.why = "GPS and the drone's own movement do not agree"
        return "refused"

    def _start(self, t, z, ek, eph, vn, ve):
        self.why = "north not known yet: fly %.0f m in the open" % START_M
        if self.t_g is not None and 0.0 < t - self.t_g <= 2.0:
            dt, g, e = t - self.t_g, complex(vn, ve), complex(ek[2], ek[3])
            if abs(g) > 0.4 and abs(e) > 0.4:
                self.sum += e * g.conjugate() * dt / math.sqrt(abs(e) * abs(g))
                self.way_g += abs(g) * dt
                self.way_e += abs(e) * dt
        self.t_g = t
        w = math.sqrt(self.way_g * self.way_e)
        if min(self.way_g, self.way_e) < START_M:
            return "waiting"
        if abs(self.sum) < START_FIT * w or not 0.7 < self.way_g / self.way_e < 1.4:
            self.sum, self.way_g, self.way_e = 0j, 0.0, 0.0
            self.why = "GPS and the drone's own movement do not agree"
            return "refused"
        s0 = max(BIAS_STD, float(eph))
        self.x = np.array([z[0], z[1], math.atan2(self.sum.imag, self.sum.real), 0.0, 0.0])
        self.P = np.diag([s0 ** 2 + WHITE_STD ** 2, s0 ** 2 + WHITE_STD ** 2, math.radians(6.0) ** 2, s0 ** 2, s0 ** 2])
        self.P[0, 3] = self.P[3, 0] = self.P[1, 4] = self.P[4, 1] = -s0 ** 2      # the start is only as good as this fix
        self.t, self.at, self.dt = t, ek[:2], 1.0
        self.t_ok = t
        return "ok"

    def _move(self, t, ek):
        dt, dn, de = t - self.t, ek[0] - self.at[0], ek[1] - self.at[1]
        c, s = math.cos(self.x[2]), math.sin(self.x[2])
        d = np.array([c * dn + s * de, -s * dn + c * de])
        F = np.eye(5)
        F[0, 2], F[1, 2] = d[1], -d[0]
        k = math.exp(-dt / BIAS_TAU)
        F[3, 3] = F[4, 4] = k
        self.x = np.array([self.x[0] + d[0], self.x[1] + d[1], self.x[2], k * self.x[3], k * self.x[4]])
        way = math.hypot(dn, de)
        q = (WAY * WAY) * way * 3.0 + 1e-4 * dt          # 3 % off, the same way for about 3 m
        b = BIAS_STD ** 2 * (1.0 - k * k)
        self.P = F.dot(self.P).dot(F.T) + np.diag([q, q, TURN_RW ** 2 * dt, b, b])
        self.t, self.at, self.dt = t, ek[:2], dt

    def _update(self, r, H, var):
        S = H.dot(self.P).dot(H.T) + np.eye(2) * var
        if float(r.dot(np.linalg.solve(S, r))) > GATE2:
            return False
        K = self.P.dot(H.T).dot(np.linalg.inv(S))
        self.x = self.x + K.dot(r)
        self.x[2] = _wrap(self.x[2])
        A = np.eye(5) - K.dot(H)
        self.P = A.dot(self.P).dot(A.T) + K.dot(K.T) * var
        return True

    def tf(self):
        """(n, e, angle) of the GPS origin in the EKF's frame, x north, y east: the same form as a lidar map's place."""
        if self.x is None:
            return None
        c, s = math.cos(self.x[2]), math.sin(self.x[2])
        return (self.at[0] - c * self.x[0] + s * self.x[1], self.at[1] - s * self.x[0] - c * self.x[1], self.x[2])

    def point(self, lat, lon):
        """(n, e, std m) of a GPS point in the EKF's frame. The std is that of the way still to go plus the place now."""
        if self.x is None or not _finite(lat, lon):
            return None
        g, T = self.metres(lat, lon), self.tf()
        c, s = math.cos(T[2]), math.sin(T[2])
        dn, de = g[0] - self.x[0], g[1] - self.x[1]
        J = np.array([[-1.0, 0.0, -de, 0.0, 0.0], [0.0, -1.0, dn, 0.0, 0.0]])
        C = J.dot(self.P).dot(J.T)
        return T[0] + c * g[0] - s * g[1], T[1] + s * g[0] + c * g[1], math.sqrt(max(C[0, 0] + C[1, 1], 0.0) / 2.0)

    def sure(self, t):
        return bool(self.x is not None and self.t_ok is not None and 0.0 <= t - self.t_ok <= OLD_S
                    and (self.bad_since is None or t - self.bad_since <= JUMP_S)
                    and math.sqrt(max(self.P[0, 0], self.P[1, 1])) < SURE_M and math.sqrt(self.P[2, 2]) < math.radians(SURE_DEG))
