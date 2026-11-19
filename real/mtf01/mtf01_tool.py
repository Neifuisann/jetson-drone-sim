#!/usr/bin/env python3
"""MicoAir MTF-01 / MTF-01P bench tool: read the sensor's UART, log it, calibrate it.

Needs pyserial (pip install pyserial). Close MicoAssistant first: a serial port can only be
open in one program. On this PC the sensor is on /dev/ttyACM0 (WCH-Link USB-UART, VID 1a86);
--port is picked automatically when there is only one such port.

  python3 mtf01_tool.py live                     # live values, noise summary on Ctrl+C
  python3 mtf01_tool.py log  mtf01_log.csv       # every message to CSV
  python3 mtf01_tool.py range                    # rangefinder vs tape measure -> range_cal.csv
  python3 mtf01_tool.py analyze-range range_cal.csv
  python3 mtf01_tool.py flow [--height 1.0]      # slide-a-known-distance test -> flow_cal.csv
  python3 mtf01_tool.py selftest                 # parser tests, no sensor needed

Protocols, detected automatically:
* MAVLink v1/v2: OPTICAL_FLOW (100), OPTICAL_FLOW_RAD (106), DISTANCE_SENSOR (132).
  PX4 only accepts OPTICAL_FLOW_RAD; ArduPilot uses OPTICAL_FLOW.
* Micolink (MicoAir's own, "Decoding Micolink Messages from MTF-01" on micoair.com):
  0xEF dev_id sys_id msg_id seq len payload[len] checksum, checksum = sum(head..payload) & 0xFF.
  msg 0x51, 20 bytes LE: u32 time_ms, u32 distance_mm (0 = none, min valid 10), u8 strength,
  u8 precision, u8 dis_status, u8 res, i16 flow_vel_x, i16 flow_vel_y (cm/s at 1 m height),
  u8 flow_quality, u8 flow_status, u16 res.  speed (cm/s) = flow_vel * height (m).
  Only Micolink carries the ToF signal strength.
"""
import argparse
import csv
import math
import os
import random
import statistics
import struct
import sys
import threading
import time
from collections import Counter, deque

# ----------------------------------------------------------------------------- protocol

MICO_HEAD, MAV1_HEAD, MAV2_HEAD = 0xEF, 0xFE, 0xFD
MICO_RANGE = 0x51
MICO_RANGE_FMT = struct.Struct("<IIBBBBhhBBH")

# msg id: (name, crc_extra, full payload layout incl. MAVLink 2 extensions)
MAV_MSGS = {
    0: ("HEARTBEAT", 50, struct.Struct("<IBBBBB")),
    100: ("OPTICAL_FLOW", 175, struct.Struct("<QfffhhBBff")),
    106: ("OPTICAL_FLOW_RAD", 138, struct.Struct("<QIfffffIfhBB")),
    132: ("DISTANCE_SENSOR", 85, struct.Struct("<IHHHBBBBff4fB")),
}
OPTICAL_FLOW_V1_LEN = 26  # payload without the flow_rate_x/y extensions
MAV_V1_LEN = {0: 9, 100: OPTICAL_FLOW_V1_LEN, 106: 44, 132: 14}  # MAVLink 1 has no extensions


def x25_crc(data, crc=0xFFFF):
    for b in data:
        tmp = (b ^ crc) & 0xFF
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


class Range:
    """One distance reading. d in metres or None when the sensor says invalid."""
    __slots__ = ("t", "ts", "proto", "d", "strength", "src", "status", "prec")

    def __init__(self, t, ts, proto, d, strength, src, status, prec=None):
        self.t, self.ts, self.proto, self.d = t, ts, proto, d
        self.strength, self.src, self.status, self.prec = strength, src, status, prec


class Flow:
    """One flow reading. Meaning of x/y depends on kind:
    mico  = rate, cm/s at 1 m height (= 0.01 rad/s)    rate = rate, rad/s (MAVLink 2 ext)
    rad   = angle integrated over dt, rad               count = raw OPTICAL_FLOW flow_x/y,
                                                                 per-message, unknown scale
    h is the latest distance (m) when the flow arrived."""
    __slots__ = ("t", "ts", "proto", "kind", "x", "y", "q", "dt", "status", "h")

    def __init__(self, t, ts, proto, kind, x, y, q, dt=None, status=None):
        self.t, self.ts, self.proto, self.kind = t, ts, proto, kind
        self.x, self.y, self.q, self.dt, self.status = x, y, q, dt, status
        self.h = None


class Parser:
    """Byte stream -> Range/Flow events, for Micolink and MAVLink 1/2 mixed or alone."""

    def __init__(self):
        self.buf = bytearray()
        self.counts = Counter()   # (proto, msg name) -> frames
        self.bad_crc = 0

    def feed(self, data, t):
        buf = self.buf
        buf += data
        out, i, n = [], 0, len(buf)
        while i < n:
            if buf[i] not in (MICO_HEAD, MAV1_HEAD, MAV2_HEAD):
                i += 1
                continue
            res = self._frame(buf, i, n, t)
            if res is None:          # frame not complete yet
                break
            if res is False:         # not a frame here, resync on the next byte
                i += 1
                continue
            flen, events = res
            out.extend(events)
            i += flen
        del buf[:i]
        if len(buf) > 4096:
            del buf[:-512]
        return out

    def _frame(self, buf, j, n, t):
        head = buf[j]
        if head == MICO_HEAD:
            if n - j < 6:
                return None
            # The 8-bit sum checksum passes 1 in 256 random headers, so only accept the one
            # message this sensor sends; anything else would let junk swallow real frames.
            ln = buf[j + 5]
            if buf[j + 3] != MICO_RANGE or ln != MICO_RANGE_FMT.size:
                return False
            end = j + 6 + ln
            if n <= end:
                return None
            if sum(buf[j:end]) & 0xFF != buf[end]:
                return False
            msgid = buf[j + 3]
            self.counts[("Micolink", "0x%02X" % msgid)] += 1
            return end + 1 - j, self._mico(msgid, bytes(buf[j + 6:end]), t)

        if head == MAV1_HEAD:
            if n - j < 6:
                return None
            ln, msgid, hdr, sig, proto = buf[j + 1], buf[j + 5], 6, 0, "MAVLink1"
        else:
            if n - j < 10:
                return None
            ln, incompat = buf[j + 1], buf[j + 2]
            if incompat & ~1:
                return False
            msgid = buf[j + 7] | buf[j + 8] << 8 | buf[j + 9] << 16
            hdr, sig, proto = 10, (13 if incompat & 1 else 0), "MAVLink2"
        info = MAV_MSGS.get(msgid)
        if info is None:
            return False
        name, crc_extra, layout = info
        # Reject impossible lengths now instead of waiting for up to 280 bytes of a false header.
        if (head == MAV1_HEAD and ln != MAV_V1_LEN[msgid]) or not 1 <= ln <= layout.size:
            return False
        total = hdr + ln + 2 + sig
        if n - j < total:
            return None
        crc = x25_crc(bytes(buf[j + 1:j + hdr + ln]) + bytes([crc_extra]))
        if crc != buf[j + hdr + ln] | buf[j + hdr + ln + 1] << 8:
            self.bad_crc += 1
            return False
        payload = bytes(buf[j + hdr:j + hdr + ln])
        payload = (payload + bytes(max(0, layout.size - ln)))[:layout.size]  # MAVLink 2 trims zeros
        self.counts[(proto, name)] += 1
        return total, self._mav(msgid, layout.unpack(payload), ln, proto, t)

    @staticmethod
    def _mico(msgid, p, t):
        if msgid != MICO_RANGE or len(p) != MICO_RANGE_FMT.size:
            return []
        time_ms, dist, strength, prec, status, _, fx, fy, fq, fs, _ = MICO_RANGE_FMT.unpack(p)
        ts = time_ms / 1000.0
        return [Range(t, ts, "Micolink", dist / 1000.0 if dist >= 10 else None,
                      strength, "strength", status, prec),
                Flow(t, ts, "Micolink", "mico", fx, fy, fq, status=fs)]

    @staticmethod
    def _mav(msgid, v, ln, proto, t):
        if msgid == 100:
            tu, _cx, _cy, _gd, fx, fy, _sid, q, rx, ry = v
            if ln > OPTICAL_FLOW_V1_LEN:     # sensor sent the rad/s extension fields
                return [Flow(t, tu / 1e6, proto, "rate", rx, ry, q)]
            return [Flow(t, tu / 1e6, proto, "count", fx, fy, q)]
        if msgid == 106:
            tu, it_us, ix, iy, _gx, _gy, _gz, _tdd, _dist, _temp, _sid, q = v
            return [Flow(t, tu / 1e6, proto, "rad", ix, iy, q, dt=it_us / 1e6)]
        if msgid == 132:
            tb, mn, mx, cur, _typ, _id, orient, cov = v[:8]
            sq = v[-1]
            d = cur / 100.0 if (cur > 0 and mn <= cur <= mx) else None
            if sq:
                return [Range(t, tb / 1000.0, proto, d, sq, "signal_quality", orient)]
            return [Range(t, tb / 1000.0, proto, d, cov, "covariance", orient)]
        return []


# ----------------------------------------------------------------------------- serial reader

class Reader(threading.Thread):
    def __init__(self, port, baud):
        super().__init__(daemon=True)
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.05)
        self.port = port
        self.parser = Parser()
        self.lock = threading.Lock()
        self.range = None
        self.flow = None
        self.window = None
        self.listeners = []
        self.history = deque(maxlen=3000)
        self.raw_bytes = 0
        self.error = None
        self.halt = threading.Event()

    def run(self):
        try:
            while not self.halt.is_set():
                data = self.ser.read(max(1, self.ser.in_waiting))
                if not data:
                    continue
                self.raw_bytes += len(data)
                events = self.parser.feed(data, time.time())
                if not events:
                    continue
                with self.lock:
                    for e in events:
                        if isinstance(e, Range):
                            self.range = e
                        else:
                            e.h = self.range.d if self.range else None
                            self.flow = e
                        self.history.append(e)
                        if self.window is not None:
                            self.window.append(e)
                    for cb in self.listeners:
                        for e in events:
                            cb(e)
        except Exception as ex:  # surfaced by the main thread
            self.error = ex

    def close(self):
        self.halt.set()
        self.join(1.0)
        self.ser.close()

    def start_window(self):
        with self.lock:
            self.window = []

    def stop_window(self):
        with self.lock:
            w, self.window = self.window, None
        return w or []

    def collect(self, seconds):
        self.start_window()
        time.sleep(seconds)
        return self.stop_window()

    def recent(self, seconds):
        now = time.time()
        with self.lock:
            return [e for e in self.history if now - e.t <= seconds]

    def rates(self, span=2.0):
        ev = self.recent(span)
        return (sum(isinstance(e, Range) for e in ev) / span,
                sum(isinstance(e, Flow) for e in ev) / span)


def pick_port(arg):
    if arg:
        return arg
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    wch = [p for p in ports if p.vid == 0x1A86]
    cand = wch or ports
    if len(cand) == 1:
        return cand[0].device
    names = ", ".join(p.device for p in ports) or "không có"
    sys.exit("Không tự chọn được cổng (đang có: %s). Dùng --port." % names)


def wait_for_data(r, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if r.error:
            sys.exit("Lỗi cổng serial: %s" % r.error)
        if r.range is not None and r.flow is not None:
            return
        time.sleep(0.05)
    if r.raw_bytes == 0:
        sys.exit("Không nhận được byte nào trên %s: kiểm tra nguồn 5V, TX/RX, hoặc MicoAssistant "
                 "đang giữ cổng." % r.port)
    if not r.parser.counts:
        sys.exit("Có %d byte nhưng không ra frame nào: sai baud hoặc giao thức không hỗ trợ "
                 "(MSP?)." % r.raw_bytes)
    sys.exit("Chỉ nhận được %s, thiếu flow hoặc khoảng cách." % dict(r.parser.counts))


def describe_stream(r):
    c = r.parser.counts
    print("Cổng %s | frames: %s | CRC lỗi: %d" % (
        r.port, ", ".join("%s %s=%d" % (p, m, n) for (p, m), n in sorted(c.items())),
        r.parser.bad_crc))
    if any(m == "OPTICAL_FLOW" for (_p, m) in c) and not any(m == "OPTICAL_FLOW_RAD" for (_p, m) in c):
        print("CHÚ Ý: cảm biến gửi OPTICAL_FLOW (msg 100), dạng cho ArduPilot. PX4 bỏ qua msg này,\n"
              "       chỉ nhận OPTICAL_FLOW_RAD (106). Cắm lên FC PX4 thì đổi giao thức trong "
              "MicoAssistant.")
    if any(m == "OPTICAL_FLOW_RAD" for (_p, m) in c):
        print("Ghi chú: OPTICAL_FLOW_RAD (106) là chế độ cho PX4. ArduPilot chỉ đọc OPTICAL_FLOW (100):\n"
              "         với FC ArduPilot chọn 'mav-apm' (và mav_id 200) trong MicoAssistant.")
    rs = r.range
    if rs is not None and rs.src == "covariance":
        print("Ghi chú: MAVLink không có độ mạnh tín hiệu; cột 'str' là trường covariance. "
              "Muốn có strength thật thì chuyển cảm biến sang Micolink.")
    print()


# ----------------------------------------------------------------------------- helpers

def ask_float(prompt, default=None):
    while True:
        s = input(prompt).strip().replace(",", ".")
        if not s:
            return default
        try:
            return float(s)
        except ValueError:
            print("  Nhập một số, ví dụ 0.5")


def height_fn(args):
    """Height used for flow -> metres: fixed --height, else corrected rangefinder."""
    if args.height:
        return lambda d: args.height
    off, scale = args.rng_offset, args.rng_scale
    return lambda d: None if d is None else (d - off) / scale


def fmt(v, spec, none="  --  "):
    return none if v is None else format(v, spec)


def pstdev(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


# ----------------------------------------------------------------------------- live / log

def cmd_live(r, args):
    wait_for_data(r)
    describe_stream(r)
    acc = {"sx": 0.0, "sy": 0.0, "px": 0, "py": 0}

    def on_event(e):
        if isinstance(e, Flow):
            if e.kind in ("count", "rad"):
                acc["sx"] += e.x
                acc["sy"] += e.y
            acc["px"] = max(acc["px"], abs(e.x))
            acc["py"] = max(acc["py"], abs(e.y))

    with r.lock:
        r.listeners.append(on_event)
    print("Ctrl+C để dừng. Σ = tổng flow thô từ lúc bắt đầu (đứng yên mà Σ trôi = bias/nhiễu).")
    try:
        while True:
            if r.error:
                sys.exit("Lỗi cổng serial: %s" % r.error)
            rs, fl = r.range, r.flow
            hz_r, hz_f = r.rates()
            line = "d=%s m str=%3s | flow x=%+5s y=%+5s q=%3d" % (
                fmt(rs.d, "6.3f"), rs.strength, fl.x if fl.kind != "rad" else "%.4f" % fl.x,
                fl.y if fl.kind != "rad" else "%.4f" % fl.y, fl.q)
            if fl.kind == "mico" and rs.d:
                line += " v=(%+6.1f,%+6.1f)cm/s" % (fl.x * rs.d, fl.y * rs.d)
            vf = "%.4f" if fl.kind == "rad" else "%.0f"
            if fl.kind in ("count", "rad"):
                line += (" Σ=(%s,%s)" % (vf, vf)) % (acc["sx"], acc["sy"])
            line += (" peak=(%s,%s) | %%3.0f/%%3.0f Hz" % (vf, vf)) % (
                acc["px"], acc["py"], hz_r, hz_f)
            sys.stdout.write("\r" + line.ljust(118))
            sys.stdout.flush()
            time.sleep(0.15)
    except KeyboardInterrupt:
        pass
    ev = r.recent(10.0)
    fl = [e for e in ev if isinstance(e, Flow)]
    rg = [e.d for e in ev if isinstance(e, Range) and e.d is not None]
    print("\n\n10 s cuối:")
    if fl:
        xs, ys, qs = [e.x for e in fl], [e.y for e in fl], [e.q for e in fl]
        nf, sf = ("%+.5f", "%.5f") if fl[0].kind == "rad" else ("%+.2f", "%.2f")
        print(("  flow x: mean %s std %s | y: mean %s std %s | quality %%d..%%d" % (
            nf, sf, nf, sf)) % (statistics.mean(xs), pstdev(xs), statistics.mean(ys), pstdev(ys),
                                min(qs), max(qs)))
        steps = sorted({abs(v) for v in xs + ys if v})
        if steps:
            msg = "  giá trị flow khác 0 nhỏ nhất: %g (bước lượng tử)" % steps[0]
            dts = [e.dt for e in fl if e.dt]
            if fl[0].kind == "rad" and dts:
                rate = steps[0] / statistics.mean(dts)
                msg += " = %.3f rad/s mỗi mẫu = %.0f cm/s ở 1 m" % (rate, rate * 100)
            print(msg)
    if rg:
        print("  distance: median %.3f m std %.1f cm min %.3f max %.3f (%d mẫu)" % (
            statistics.median(rg), pstdev(rg) * 100, min(rg), max(rg), len(rg)))


def cmd_log(r, args):
    wait_for_data(r)
    describe_stream(r)
    f = open(args.file, "w", newline="")
    w = csv.writer(f)
    w.writerow(["host_time", "type", "proto", "sensor_time", "distance_m", "strength",
                "strength_src", "status", "precision", "flow_kind", "flow_x", "flow_y",
                "flow_quality", "flow_dt", "height_m"])
    n = [0]

    def on_event(e):
        if isinstance(e, Range):
            w.writerow(["%.4f" % e.t, "range", e.proto, "%.4f" % e.ts, fmt(e.d, ".3f", ""),
                        e.strength, e.src, e.status, "" if e.prec is None else e.prec,
                        "", "", "", "", "", ""])
        else:
            w.writerow(["%.4f" % e.t, "flow", e.proto, "%.4f" % e.ts, "", "", "",
                        "" if e.status is None else e.status, "", e.kind, e.x, e.y, e.q,
                        "" if e.dt is None else "%.6f" % e.dt, fmt(e.h, ".3f", "")])
        n[0] += 1

    with r.lock:
        r.listeners.append(on_event)
    print("Đang ghi %s, Ctrl+C để dừng." % args.file)
    try:
        while True:
            time.sleep(1.0)
            with r.lock:
                f.flush()
            sys.stdout.write("\r%d dòng" % n[0])
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    with r.lock:
        r.listeners.remove(on_event)
        f.close()
    print("\nĐã ghi %d dòng vào %s" % (n[0], args.file))


# ----------------------------------------------------------------------------- range calibration

RANGE_COLS = ["surface", "true_m", "n", "valid_frac", "median_m", "mean_m", "std_m", "error_m",
              "strength_mean", "strength_src", "precision_mean"]


def summarize_range(events, true_m):
    rs = [e for e in events if isinstance(e, Range)]
    if not rs:
        return None
    d = [e.d for e in rs if e.d is not None]
    s = [e.strength for e in rs]
    p = [e.prec for e in rs if e.prec is not None]
    med = statistics.median(d) if d else None
    return {
        "true_m": true_m, "n": len(rs), "valid_frac": len(d) / len(rs),
        "median_m": med, "mean_m": statistics.mean(d) if d else None,
        "std_m": pstdev(d) if d else None,
        "error_m": None if med is None else med - true_m,
        "strength_mean": statistics.mean(s), "strength_src": rs[-1].src,
        "precision_mean": statistics.mean(p) if p else None,
    }


def cmd_range(r, args):
    wait_for_data(r)
    describe_stream(r)
    print("Đo khoảng cách so với thước:\n"
          "  * Tấm đích phẳng, mờ, vuông góc với tia, rộng hơn vùng chiếu (>= 40x40 cm ở 2 m).\n"
          "  * Đo thước từ MẶT ỐNG KÍNH ToF đến đích. Giữ yên trong lúc đo.\n"
          "  * Đủ ít nhất 4-5 khoảng cách (0.3 / 0.5 / 1 / 2 / 3 m) trên đích trắng, rồi lặp lại\n"
          "    một số khoảng cách trên đích tối (bìa đen, thảm) để thấy ảnh hưởng của bề mặt.\n")
    new = not os.path.exists(args.out)
    surface, rows = "trang", 0
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, RANGE_COLS)
        if new:
            w.writeheader()
        while True:
            try:
                true_m = ask_float("Khoảng cách thật (m), Enter trống để kết thúc: ")
                if true_m is None:
                    break
                surface = input("Bề mặt [%s]: " % surface).strip() or surface
            except (KeyboardInterrupt, EOFError):
                print()
                break
            print("  Đang đo %.0f s..." % args.seconds)
            time.sleep(0.3)
            st = summarize_range(r.collect(args.seconds), true_m)
            if st is None or st["median_m"] is None:
                print("  Không có số đo hợp lệ (ngoài tầm hoặc mất tín hiệu).")
                continue
            st["surface"] = surface
            print("  median %.3f m | sai %+.1f cm | std %.1f cm | hợp lệ %.0f%% | %s %.1f" % (
                st["median_m"], st["error_m"] * 100, st["std_m"] * 100, st["valid_frac"] * 100,
                st["strength_src"], st["strength_mean"]))
            w.writerow({k: ("%.4f" % v if isinstance(v, float) else v) for k, v in st.items()})
            f.flush()
            rows += 1
    print("\nĐã thêm %d điểm vào %s\n" % (rows, args.out))
    analyze_range(args.out)


def lstsq(X, y):
    """Least squares via normal equations; X is a list of rows."""
    k = len(X[0])
    A = [[sum(row[i] * row[j] for row in X) for j in range(k)] for i in range(k)]
    b = [sum(row[i] * yy for row, yy in zip(X, y)) for i in range(k)]
    for c in range(k):
        p = max(range(c, k), key=lambda rr: abs(A[rr][c]))
        if abs(A[p][c]) < 1e-12:
            return None
        A[c], A[p], b[c], b[p] = A[p], A[c], b[p], b[c]
        for rr in range(k):
            if rr != c:
                f = A[rr][c] / A[c][c]
                A[rr] = [a - f * cc for a, cc in zip(A[rr], A[c])]
                b[rr] -= f * b[c]
    return [b[i] / A[i][i] for i in range(k)]


def rms(xs):
    return math.sqrt(sum(x * x for x in xs) / len(xs)) if xs else float("nan")


def analyze_range(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("median_m")]
    if not rows:
        print("Chưa có điểm nào trong %s" % path)
        return
    for r in rows:
        for k in ("true_m", "median_m", "std_m", "strength_mean", "valid_frac"):
            r[k] = float(r[k])
    rows.sort(key=lambda r: (r["true_m"], r["surface"]))
    print("%-10s %7s %8s %8s %7s %9s %6s" % ("bề mặt", "thật", "đo", "sai cm", "std cm",
                                            "strength", "hợp lệ"))
    for r in rows:
        print("%-10s %7.3f %8.3f %+8.1f %7.1f %9.1f %5.0f%%" % (
            r["surface"], r["true_m"], r["median_m"], (r["median_m"] - r["true_m"]) * 100,
            r["std_m"] * 100, r["strength_mean"], r["valid_frac"] * 100))
    T = [r["true_m"] for r in rows]
    D = [r["median_m"] for r in rows]
    err = [d - t for d, t in zip(D, T)]
    print("\nSai số thô: trung bình %+.1f cm, RMS %.1f cm" % (statistics.mean(err) * 100,
                                                           rms(err) * 100))

    def line_fit(sel, label):
        ts, ds = [T[i] for i in sel], [D[i] for i in sel]
        if not ts:
            return None
        # A scale needs >= 3 distances over >= 0.5 m; otherwise only the offset is trustworthy.
        ab = None
        if len(set(ts)) >= 3 and max(ts) - min(ts) >= 0.5:
            ab = lstsq([[t, 1.0] for t in ts], ds)
            if ab and not 0.8 <= ab[0] <= 1.2:
                print("  %-10s fit ra a=%.3f, vô lý: số đo nhiễu hoặc sai thước. Chỉ lấy offset."
                      % (label, ab[0]))
                ab = None
        if ab is None:
            ab = (1.0, statistics.mean(d - t for t, d in zip(ts, ds)))
        a, b = ab
        res = [d - (a * t + b) for t, d in zip(ts, ds)]
        print("  %-10s d_đo = %.4f * d_thật %+.1f cm  (dư RMS %.1f cm, %d điểm)" % (
            label, a, b * 100, rms(res) * 100, len(ts)))
        return a, b

    print("\nMô hình tuyến tính d_đo = a*d_thật + b:")
    fit_all = line_fit(range(len(rows)), "tất cả")
    surfaces = sorted({r["surface"] for r in rows})
    fits = {}
    if len(surfaces) > 1:
        for s in surfaces:
            fits[s] = line_fit([i for i, r in enumerate(rows) if r["surface"] == s], s)
    # Reference = the best-reflecting surface: what the sensor reads when the return is clean.
    best = max(surfaces, key=lambda s: statistics.mean(
        r["strength_mean"] for r in rows if r["surface"] == s))
    ref = fits.get(best) if len(surfaces) > 1 else fit_all
    if ref:
        a, b = ref
        kind = "chủ yếu OFFSET (a≈1)" if abs(a - 1) < 0.02 else "có sai TỶ LỆ (a≠1)"
        print("\n=> Theo bề mặt '%s': %s. Hiệu chỉnh: d_thật = (d_đo - b) / a" % (best, kind))
        print("   Dùng cho test flow: --rng-offset %.4f --rng-scale %.4f" % (b, a))

    # same distance, different surfaces: does the weaker return read shorter?
    by_t = {}
    for r in rows:
        by_t.setdefault(round(r["true_m"], 2), []).append(r)
    diffs = []
    for t, grp in sorted(by_t.items()):
        if len({g["surface"] for g in grp}) < 2:
            continue
        lo = min(grp, key=lambda g: g["strength_mean"])
        hi = max(grp, key=lambda g: g["strength_mean"])
        if lo is hi:
            continue
        diffs.append(lo["median_m"] - hi["median_m"])
        print("   @%.2f m: %s (str %.0f) đọc %+.1f cm so với %s (str %.0f)" % (
            t, lo["surface"], lo["strength_mean"], diffs[-1] * 100, hi["surface"],
            hi["strength_mean"]))
    if diffs and statistics.mean(diffs) < -0.02:
        print("   => Bề mặt yếu đọc NGẮN hơn: dấu hiệu crosstalk (phim/kính/bụi/mép lỗ trước "
              "ống kính).\n      Sửa phần cứng trước, rồi đo lại.")

    srcs = {r["strength_src"] for r in rows}
    S = [r["strength_mean"] for r in rows]
    if srcs != {"strength"}:
        print("\n(Bỏ qua mô hình bù theo strength: số đo không có strength thật — dùng Micolink.)")
    elif len(rows) >= 5 and len(surfaces) >= 2 and max(S) - min(S) > 1:
        c = lstsq([[1.0, d, s] for d, s in zip(D, S)], err)
        if c:
            res = [e - (c[0] + c[1] * d + c[2] * s) for e, d, s in zip(err, D, S)]
            print("\nMô hình bù theo strength S:  d_sửa = d_đo - (%.4f %+.5f*d_đo %+.5f*S)" % tuple(c))
            print("   RMS: thô %.1f cm -> sau bù %.1f cm. Chỉ đúng trong dải khoảng cách/bề mặt đã đo."
                  % (rms(err) * 100, rms(res) * 100))
    else:
        print("\n(Cần >= 5 điểm trên >= 2 bề mặt để fit mô hình bù theo strength.)")


# ----------------------------------------------------------------------------- flow calibration

def integrate_flow(events, hfn):
    """Sum flow * height over a window. For absolute kinds the sum is metres; for 'count'
    it is count*metres (scale unknown until compared with the true distance)."""
    flows = [e for e in events if isinstance(e, Flow)]
    if len(flows) < 5:
        return None
    kind = flows[-1].kind
    sx = sy = 0.0
    hs, qs, peak, prev_ts, used = [], [], 0, None, 0
    for f in flows:
        h = hfn(f.h)
        ts, prev_ts = prev_ts, f.ts
        if h is None or h <= 0:
            continue
        if kind in ("count", "rad"):
            dx, dy = f.x, f.y
        else:
            if ts is None:
                continue
            dt = f.ts - ts
            if not 0 < dt < 0.5:
                continue
            k = 0.01 if kind == "mico" else 1.0
            dx, dy = f.x * k * dt, f.y * k * dt
        sx += dx * h
        sy += dy * h
        hs.append(h)
        qs.append(f.q)
        peak = max(peak, abs(f.x), abs(f.y))
        used += 1
    if not used:
        return None
    dur = flows[-1].ts - flows[0].ts
    return {"kind": kind, "n": used, "dur": dur, "hz": len(flows) / dur if dur > 0 else 0,
            "sx": sx, "sy": sy, "h": statistics.mean(hs), "h_std": pstdev(hs),
            "q_mean": statistics.mean(qs), "q_min": min(qs), "peak": peak}


FLOW_COLS = ["run", "label", "true_m", "kind", "sum_x", "sum_y", "factor", "angle_deg",
             "off_axis", "h_mean", "q_mean", "q_min", "dur_s", "peak"]


def cmd_flow(r, args):
    wait_for_data(r)
    describe_stream(r)
    hfn = height_fn(args)
    print("Test trượt một quãng đã biết:\n"
          "  * Sàn có hoa văn, đủ sáng. Giữ cảm biến ở độ cao cố định (0.5-1.5 m), hướng xuống.\n"
          "  * Trượt THẲNG, KHÔNG nghiêng/xoay (nghiêng cũng sinh flow), đều tay trong 1-3 s.\n"
          "  * Lặp 3-5 lần mỗi hướng, thử cả hướng X và Y của cảm biến.\n"
          "  * Độ cao: %s\n" % ("cố định %.3f m (--height)" % args.height if args.height else
                                "rangefinder, hiệu chỉnh offset %.3f scale %.4f" %
                                (args.rng_offset, args.rng_scale)))
    new = not os.path.exists(args.out)
    results, run, L, label = [], 0, None, "x+"
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, FLOW_COLS)
        if new:
            w.writeheader()
        while True:
            try:
                hint = "Enter = %.2f, 0 = kết thúc" % L if L else "0 = kết thúc"
                L = ask_float("\nQuãng đường sẽ trượt (m) [%s]: " % hint, L)
                if not L:
                    break
                label = input("Nhãn hướng (vd x+, y-, mui-drone) [%s]: " % label).strip() or label
                input("  Đặt ở điểm đầu, giữ yên. Enter để BẮT ĐẦU...")
                r.start_window()
                input("  Trượt %.2f m rồi Enter để DỪNG..." % L)
            except (KeyboardInterrupt, EOFError):
                r.stop_window()
                print()
                break
            res = integrate_flow(r.stop_window(), hfn)
            if res is None:
                print("  Không đủ mẫu flow có độ cao hợp lệ.")
                continue
            run += 1
            mag = math.hypot(res["sx"], res["sy"])
            factor = L / mag if mag > 0 else float("nan")
            ang = math.degrees(math.atan2(res["sy"], res["sx"]))
            major, minor = max(abs(res["sx"]), abs(res["sy"])), min(abs(res["sx"]), abs(res["sy"]))
            off_axis = minor / major if major else float("nan")
            axis = ("+X" if res["sx"] > 0 else "-X") if abs(res["sx"]) >= abs(res["sy"]) else \
                   ("+Y" if res["sy"] > 0 else "-Y")
            if res["kind"] == "count":
                print("  Σflow·h = (%+.1f, %+.1f) count·m -> hệ số %.6f rad/count" % (
                    res["sx"], res["sy"], factor))
            else:
                print("  Quãng đo được %.3f m (x %+.3f, y %+.3f) -> hệ số scale %.3f" % (
                    mag, res["sx"], res["sy"], factor))
            print("  hướng %s (%.0f°, lệch trục %.0f%%) | h %.3f±%.3f m | quality tb %.0f min %d"
                  " | %.1f s, %.0f Hz, peak %s" % (
                      axis, ang, off_axis * 100, res["h"], res["h_std"], res["q_mean"],
                      res["q_min"], res["dur"], res["hz"], res["peak"]))
            results.append(factor)
            w.writerow({"run": run, "label": label, "true_m": L, "kind": res["kind"],
                        "sum_x": "%.4f" % res["sx"], "sum_y": "%.4f" % res["sy"],
                        "factor": "%.6f" % factor, "angle_deg": "%.1f" % ang,
                        "off_axis": "%.3f" % off_axis, "h_mean": "%.3f" % res["h"],
                        "q_mean": "%.1f" % res["q_mean"], "q_min": res["q_min"],
                        "dur_s": "%.2f" % res["dur"], "peak": res["peak"]})
            f.flush()
    if results:
        m = statistics.mean(results)
        spread = pstdev(results) / m * 100 if m else float("nan")
        print("\n%d lần: hệ số trung bình %.6f, lệch chuẩn %.1f%%" % (len(results), m, spread))
        if spread > 5:
            print("  Lệch >5%%: kiểm tra hoa văn sàn, ánh sáng, độ cao và việc nghiêng tay.")
        if results and r.flow is not None and r.flow.kind in ("mico", "rad", "rate"):
            print("  Hệ số >1: cảm biến báo ít chuyển động hơn thực tế; <1: báo nhiều hơn.")
    print("Kết quả ở %s" % args.out)


# ----------------------------------------------------------------------------- self test

def _mico_frame(time_ms, dist_mm, strength, prec, st, fx, fy, fq, fs, seq=0):
    payload = MICO_RANGE_FMT.pack(time_ms, dist_mm, strength, prec, st, 0, fx, fy, fq, fs, 0)
    body = bytes([MICO_HEAD, 0x0F, 0x00, MICO_RANGE, seq & 0xFF, len(payload)]) + payload
    return body + bytes([sum(body) & 0xFF])


def _feed_chunks(parser, data):
    out, i = [], 0
    while i < len(data):
        k = random.randint(1, 40)
        out += parser.feed(data[i:i + k], 0.0)
        i += k
    return out


def cmd_selftest(_r, _args):
    random.seed(1)
    ok = True

    def check(cond, what):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + what)
        ok &= bool(cond)

    print("Micolink:")
    stream = bytearray(os.urandom(50))
    for i in range(200):
        stream += _mico_frame(1000 + 10 * i, 1234, 77, 5, 0, -20 + i % 41, 7, 150, 0, i)
        stream += bytes([MICO_HEAD, 0xFE, 0xFD, 0x55])  # junk that looks like headers
    p = Parser()
    ev = _feed_chunks(p, bytes(stream))
    rg = [e for e in ev if isinstance(e, Range)]
    fl = [e for e in ev if isinstance(e, Flow)]
    check(len(rg) == 200 and len(fl) == 200, "200 frames decoded from noisy chunked stream")
    check(all(e.d == 1.234 and e.strength == 77 for e in rg), "distance mm->m, strength")
    check(fl[5].x == -15 and fl[5].y == 7 and fl[5].q == 150, "flow fields")
    bad = bytearray(_mico_frame(0, 500, 1, 1, 0, 1, 1, 1, 0))
    bad[-1] ^= 0xFF
    check(Parser().feed(bytes(bad), 0.0) == [], "bad checksum rejected")
    check(Parser().feed(_mico_frame(0, 5, 1, 1, 0, 0, 0, 0, 0), 0.0)[0].d is None,
          "distance < 10 mm = invalid")

    try:
        from pymavlink.dialects.v10 import common as v1
        from pymavlink.dialects.v20 import common as v2
    except ImportError:
        print("MAVLink: pymavlink not installed, skipped")
    else:
        print("MAVLink (against pymavlink):")
        m1 = v1.MAVLink(None, srcSystem=1, srcComponent=88)
        m2 = v2.MAVLink(None, srcSystem=1, srcComponent=88)
        data = bytes(os.urandom(30))
        data += v1.MAVLink_optical_flow_message(123456, 0, 40, -60, 0, 0, 107, -1).pack(m1)
        data += v1.MAVLink_distance_sensor_message(5000, 2, 1200, 226, 0, 0, 25, 34).pack(m1)
        data += v2.MAVLink_optical_flow_message(1, 0, 0, 0, 0, 0, 100, 1.0, 0.5, -0.25).pack(m2)
        data += v2.MAVLink_optical_flow_rad_message(2, 0, 10000, 0.01, -0.02, 0, 0, 0, 0, 200, 0,
                                                    1.5).pack(m2)
        data += v2.MAVLink_distance_sensor_message(6000, 2, 1200, 150, 0, 0, 25, 0, 0, 0,
                                                   [0, 0, 0, 0], 88).pack(m2)
        data += v2.MAVLink_distance_sensor_message(7000, 2, 1200, 0, 0, 0, 25, 0).pack(m2)
        ev = _feed_chunks(Parser(), data)
        check(len(ev) == 6, "6 messages decoded")
        e = ev[0]
        check(e.kind == "count" and (e.x, e.y, e.q) == (40, -60, 107), "v1 OPTICAL_FLOW -> count")
        e = ev[1]
        check(e.d == 2.26 and e.strength == 34 and e.src == "covariance", "v1 DISTANCE_SENSOR")
        e = ev[2]
        check(e.kind == "rate" and e.x == 0.5 and e.y == -0.25, "v2 OPTICAL_FLOW ext -> rate")
        e = ev[3]
        check(e.kind == "rad" and abs(e.x - 0.01) < 1e-7 and e.dt == 0.01, "v2 OPTICAL_FLOW_RAD")
        e = ev[4]
        check(e.d == 1.5 and e.strength == 88 and e.src == "signal_quality",
              "v2 DISTANCE_SENSOR signal_quality (zero-trimmed payload)")
        check(ev[5].d is None, "current_distance 0 = invalid")

    print("Flow integration:")
    ev = []
    for i in range(201):                       # 2 s at 100 Hz, 50 cm/s@1m at 0.5 m = 0.5 m
        f = Flow(0, i * 0.01, "Micolink", "mico", 50, 0, 200)
        f.h = 0.5
        ev.append(f)
    res = integrate_flow(ev, lambda d: d)
    check(abs(res["sx"] - 0.5) < 1e-6 and abs(res["sy"]) < 1e-9, "mico 50 cm/s@1m, h 0.5, 2 s = 0.5 m")
    res = integrate_flow(ev, lambda d: (d - 0.1) / 1.0)
    check(abs(res["sx"] - 0.4) < 1e-6, "rangefinder offset correction applied")

    print("\nALL OK" if ok else "\nFAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", help="serial port (default: the only WCH/USB serial port)")
    ap.add_argument("--baud", type=int, default=115200)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("live", help="live values")
    p = sub.add_parser("log", help="log every message to CSV")
    p.add_argument("file", nargs="?", default="mtf01_log.csv")
    p = sub.add_parser("range", help="rangefinder vs tape measure")
    p.add_argument("--out", default="range_cal.csv")
    p.add_argument("--seconds", type=float, default=3.0)
    p = sub.add_parser("analyze-range", help="fit offset/scale/strength model to range CSV")
    p.add_argument("file", nargs="?", default="range_cal.csv")
    p = sub.add_parser("flow", help="slide a known distance, get the flow scale")
    p.add_argument("--out", default="flow_cal.csv")
    p.add_argument("--height", type=float, help="fixed height (m) instead of the rangefinder")
    p.add_argument("--rng-offset", type=float, default=0.0, help="b from analyze-range (m)")
    p.add_argument("--rng-scale", type=float, default=1.0, help="a from analyze-range")
    sub.add_parser("selftest", help="parser tests, no sensor needed")
    args = ap.parse_args()

    if args.cmd == "selftest":
        return cmd_selftest(None, args)
    if args.cmd == "analyze-range":
        analyze_range(args.file)
        return 0
    r = Reader(pick_port(args.port), args.baud)
    r.start()
    try:
        {"live": cmd_live, "log": cmd_log, "range": cmd_range, "flow": cmd_flow}[args.cmd](r, args)
    except KeyboardInterrupt:
        pass
    finally:
        r.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
