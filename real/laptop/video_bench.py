#!/usr/bin/env python3
"""Offline test of the live video path: recorded belly video -> H.264 RTP -> a bad link -> the real receiver pipe.

    python3 real/laptop/video_bench.py encode CLIP.mkv --out DIR [--start 1290 --frames 450]   # once per clip
    python3 real/laptop/video_bench.py run DIR --enc today,slices4 --pipe today,new --loss 0,1,3 [--burst 3] ...

encode  takes a recorded MJPEG segment (belly_cam.sh, 1280x720 @ 30), stamps every frame with its number (three
        rows of black and white blocks), encodes it with x264 set up like the Nano's nvv4l2h264enc (baseline,
        CAVLC, 1 reference, no B-frames, CBR with a loose buffer, no VUI in the SPS) once per entry of ENCODERS,
        and keeps the RTP packets plus a small grey copy of every decoded frame.
run     sends those packets over local UDP at 30 fps through a link model and reads them with the same
        cv2.VideoCapture(video_pipe(port)) as bench_gui.py and flight_console.py.
Link model: packets go out one after another at --mbps (so a big I-frame takes longer), --loss % of them vanish
(what is left after FEC, --burst = mean length of a loss in packets), --jitter ms = how long a Wi-Fi retry holds the
queue back (in order), --reorder % of the packets arrive 3 ms late, behind their neighbours.

Columns: lat = capture to cap.read() done, link time included (p50/p95/p99, ms; encoder and screen not included);
link = capture to the frame's last packet sent; fps = frames shown per second; freeze = longest time without a new
frame; bad = share of shown frames that differ visibly from the clean decode, area = how much of the
picture is wrong on average; age95 = 95th percentile, over
time, of the age of the newest CLEAN picture on screen, the one number to compare (lateness, freezes and
smears all raise it); rec = mean time from a lost packet's frame to the next clean picture; first = first packet to
first picture when joining in the middle of a GOP.
x264 is not NVENC: sizes and smears are similar, not equal. Nothing here measures the Nano.
"""
import argparse
import multiprocessing as mp
import os
import pickle
import queue
import random
import socket
import sys
import threading
import time

import cv2
import numpy as np

W, H, FPS = 1280, 720, 30
BITS, BLK = 10, 32
ROWS = (0, 11 * BLK, 22 * BLK - BLK // 2)
SMALL = (160, 90)
# "today" / "wifi" = belly_cam.sh before 2026-12-24, "k2000" / "wifi_s8gop8" = its defaults since. vbv = rate buffer in ms
ENCODERS = {
    "today": dict(kbps=3000, gop=15, slices=1, vbv=1300),
    "slices4": dict(kbps=3000, gop=15, slices=4, vbv=1300),
    "slices8": dict(kbps=3000, gop=15, slices=8, vbv=1300),
    "vbv100": dict(kbps=3000, gop=15, slices=1, vbv=100),
    "s4vbv100": dict(kbps=3000, gop=15, slices=4, vbv=100),
    "gop8": dict(kbps=3000, gop=8, slices=1, vbv=1300),
    "gop30": dict(kbps=3000, gop=30, slices=1, vbv=1300),
    "s4gop8": dict(kbps=3000, gop=8, slices=4, vbv=1300),
    "intra": dict(kbps=3000, gop=15, slices=1, vbv=1300, intra=True),
    "intra8": dict(kbps=3000, gop=15, slices=8, vbv=1300, intra=True),
    "s8gop8": dict(kbps=3000, gop=8, slices=8, vbv=1300),
    "s8gop10": dict(kbps=3000, gop=10, slices=8, vbv=1300),
    "s8vbv300": dict(kbps=3000, gop=15, slices=8, vbv=300),
    "k2500": dict(kbps=2500, gop=8, slices=8, vbv=1600),
    "k2000": dict(kbps=2000, gop=8, slices=8, vbv=2000),
    "s8gop8vbv100": dict(kbps=3000, gop=8, slices=8, vbv=100),
    "slices15": dict(kbps=3000, gop=15, slices=15, vbv=1300),
    "poc0": dict(kbps=3000, gop=15, slices=1, vbv=1300, poc0=True),
    "wifi": dict(kbps=1200, gop=15, slices=1, vbv=3300),
    "wifi_s4": dict(kbps=1200, gop=15, slices=4, vbv=3300),
    "wifi_s8": dict(kbps=1200, gop=15, slices=8, vbv=3300),
    "wifi_s8gop8": dict(kbps=1200, gop=8, slices=8, vbv=3300),
    "wifi_vbv100": dict(kbps=1200, gop=15, slices=1, vbv=100),
}


# ---------------------------------------------------------------- frame numbers in the picture
def stamp(y, n):
    bits = [(n >> i) & 1 for i in range(BITS)]
    bits += [1 - b for b in bits]
    for r in ROWS:
        for i, b in enumerate(bits):
            y[r:r + BLK, i * BLK:(i + 1) * BLK] = 235 if b else 16


def read_stamp(gray):
    """Newest frame number readable in any row, or None. gray = full-size luma or a channel of BGR."""
    best = None
    for r in ROWS:
        v = [gray[r + 8:r + BLK - 8, i * BLK + 8:(i + 1) * BLK - 8].mean() > 125 for i in range(2 * BITS)]
        if all(v[i] != v[i + BITS] for i in range(BITS)):
            n = sum(1 << i for i in range(BITS) if v[i])
            best = n if best is None else max(best, n)
    return best


def small(bgr):
    return cv2.cvtColor(cv2.resize(bgr, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------- make x264's headers look like NVENC's
class _Bits:
    """Bits of a NAL (without start code, emulation prevention removed), read from the front."""

    def __init__(self, nal):
        raw, i = bytearray(), 1
        while i < len(nal):
            if nal[i] == 3 and nal[i - 2:i] == b"\0\0" and i >= 3:
                i += 1
                continue
            raw.append(nal[i])
            i += 1
        self.n = 8 * len(raw)
        self.s = bin(int.from_bytes(b"\1" + bytes(raw), "big"))[3:]
        self.p = 0

    def u(self, k):
        self.p += k
        return int(self.s[self.p - k:self.p], 2)

    def ue(self):
        z = self.s.index("1", self.p) - self.p
        self.p += z
        return self.u(z + 1) - 1


def _ue(v):
    b = bin(v + 1)[2:]
    return "0" * (len(b) - 1) + b


def _nal(first, bits):
    """bits without trailing bits -> NAL with rbsp stop bit and emulation prevention."""
    bits += "1"
    bits += "0" * (-len(bits) % 8)
    body = int("1" + bits, 2).to_bytes(len(bits) // 8 + 1, "big")[1:]
    out, zeros = bytearray([first]), 0
    for b in body:
        if zeros >= 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def strip_vui(nal, poc0=False):
    """SPS with the VUI removed; x264's VUI tells the decoder not to wait for reordering, nvv4l2h264enc's
    default SPS (insert-vui=false) does not. poc0: picture order count type 0 (NVENC's default) instead of
    x264's 2; the slices then need slice_poc0(). -> (nal, poc type, log2_max_frame_num)"""
    r = _Bits(nal)
    r.p = 24
    r.ue()
    lfn = r.ue() + 4
    head = r.s[:r.p]
    t = r.ue()
    if t == 0:
        r.ue()
    elif t == 1:
        raise ValueError("poc type 1")
    a = r.p
    r.ue()                  # refs
    r.u(1)
    r.ue()
    r.ue()
    if r.u(1) == 0:
        r.u(1)
    r.u(1)
    if r.u(1):
        for _ in range(4):
            r.ue()
    if poc0:
        poc, t = _ue(0) + _ue(4), 0    # type 0, 8-bit lsb
    else:
        poc = r.s[len(head):a]
    return _nal(nal[0], head + poc + r.s[a:r.p] + "0"), t, lfn


def slice_poc0(nal, lfn, since_idr):
    r = _Bits(nal)
    r.ue()
    r.ue()
    r.ue()
    r.u(lfn)
    if nal[0] & 31 == 5:
        r.ue()
    return _nal(nal[0], r.s[:r.p] + "{:08b}".format(2 * since_idr % 256) + r.s[r.p:r.s.rindex("1")])


def _gst():
    import gi
    gi.require_version("Gst", "1.0")
    gi.require_version("GstApp", "1.0")
    from gi.repository import Gst, GstApp  # noqa: F401
    Gst.init(None)
    return Gst


def _pull(Gst, sink, timeout_ms=20000):
    s = sink.emit("try-pull-sample", timeout_ms * Gst.MSECOND)
    if s is None:
        return None, None
    b = s.get_buffer()
    ok, m = b.map(Gst.MapFlags.READ)
    d = bytes(m.data)
    b.unmap(m)
    return d, b.pts


def encode(clip, start, frames, name, cfg):
    """-> list of frames, each a list of RTP packets; and the small clean decodes."""
    Gst = _gst()
    opt = "slices=%d:ref=1" % cfg["slices"]
    if cfg.get("intra"):
        opt += ":intra-refresh=1"
    enc = Gst.parse_launch(
        "appsrc name=src format=time caps=video/x-raw,format=I420,width=%d,height=%d,framerate=%d/1 "
        "! x264enc tune=zerolatency speed-preset=superfast bitrate=%d vbv-buf-capacity=%d key-int-max=%d "
        "cabac=false dct8x8=false bframes=0 threads=4 sliced-threads=false option-string=%s "
        "! video/x-h264,profile=baseline,stream-format=byte-stream,alignment=au ! appsink name=out sync=false"
        % (W, H, FPS, cfg["kbps"], cfg["vbv"], cfg["gop"], opt))
    pay = Gst.parse_launch(
        "appsrc name=src format=time caps=video/x-h264,stream-format=byte-stream,alignment=au,width=%d,height=%d,"
        "framerate=%d/1 ! h264parse config-interval=-1 ! rtph264pay pt=96 mtu=1400 config-interval=-1 "
        "aggregate-mode=none ! appsink name=out sync=false" % (W, H, FPS))
    for p in (enc, pay):
        p.set_state(Gst.State.PLAYING)
    src, out = enc.get_by_name("src"), enc.get_by_name("out")
    cap = cv2.VideoCapture(clip, cv2.CAP_FFMPEG)
    for _ in range(start):   # frames before the clip
        cap.grab()
    dur = Gst.SECOND // FPS
    aus, orig = [], {}
    for n in range(frames):
        ok, bgr = cap.read()
        if not ok:
            break
        yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        stamp(yuv, n)
        if n % 15 in (3, 7, 11, 14):
            orig[n] = yuv[BLK * 2:H // 2].copy()      # a strip between the stamps, for the PSNR
        b = Gst.Buffer.new_wrapped(yuv.tobytes())
        b.pts, b.duration = n * dur, dur
        src.emit("push-buffer", b)
    src.emit("end-of-stream")
    while True:
        d, _pts = _pull(Gst, out)
        if d is None:
            break
        parts = d.replace(b"\0\0\0\1", b"\0\0\1").split(b"\0\0\1")
        fixed = []
        for nal in parts:
            if nal and nal[0] & 31 == 7:
                nal, poc, lfn = strip_vui(nal, cfg.get("poc0"))
            elif nal and nal[0] & 31 in (1, 5) and cfg.get("poc0"):
                nal = slice_poc0(nal, lfn, len(aus) % cfg["gop"])
            if nal and nal[0] & 31 in (7, 8, 5, 1) or (nal and nal[0] & 31 == 6 and cfg.get("intra")):
                fixed.append(b"\0\0\0\1" + nal)
        aus.append(b"".join(fixed))
    enc.set_state(Gst.State.NULL)
    src, out = pay.get_by_name("src"), pay.get_by_name("out")
    for n, au in enumerate(aus):
        b = Gst.Buffer.new_wrapped(au)
        b.pts, b.duration = n * dur, dur
        src.emit("push-buffer", b)
    src.emit("end-of-stream")
    pk = [[] for _ in aus]
    while True:
        d, pts = _pull(Gst, out)
        if d is None:
            break
        pk[min(len(aus) - 1, int(round(pts / dur)))].append(d)
    pay.set_state(Gst.State.NULL)
    # the clean decode is the reference for "bad" frames
    dec = Gst.parse_launch("appsrc name=src format=time caps=video/x-h264,stream-format=byte-stream,alignment=au "
                           "! h264parse ! avdec_h264 max-threads=2 ! videoconvert ! video/x-raw,format=BGR "
                           "! appsink name=out sync=false")
    dec.set_state(Gst.State.PLAYING)
    src, out = dec.get_by_name("src"), dec.get_by_name("out")
    ref, psnr = {}, []

    def feed():
        for n, au in enumerate(aus):
            while src.get_property("current-level-bytes") > 400000:
                time.sleep(0.002)
            b = Gst.Buffer.new_wrapped(au)
            b.pts, b.duration = n * dur, dur
            src.emit("push-buffer", b)
        src.emit("end-of-stream")
    out.set_property("max-buffers", 4)
    th = threading.Thread(target=feed)
    th.start()
    while True:
        d, _pts = _pull(Gst, out)
        if d is None:
            break
        img = np.frombuffer(d, np.uint8).reshape(H, W, 3)
        n = read_stamp(img[:, :, 1])
        if n is not None:
            ref[n] = small(img)
            if n in orig:
                y = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)[BLK * 2:H // 2]
                psnr.append(cv2.PSNR(y, orig.pop(n)))
    th.join()
    dec.set_state(Gst.State.NULL)
    sz = np.array([sum(map(len, p)) for p in pk])
    key = np.arange(len(sz)) % cfg["gop"] == 0
    print("%-12s poc %d %4d frames %4d refs  %5.0f kbit/s  I %5.1f kB (max %5.1f)  P %5.1f kB (max %5.1f)  %.1f packets/frame  PSNR %.1f dB"
          % (name, poc, len(pk), len(ref), sz.sum() * 8 * FPS / len(sz) / 1000, sz[key].mean() / 1e3, sz[key].max() / 1e3,
             sz[~key].mean() / 1e3, sz[~key].max() / 1e3, np.mean([len(p) for p in pk]), np.mean(psnr)), flush=True)
    return {"name": name, "cfg": cfg, "packets": pk, "ref": ref}


# ---------------------------------------------------------------- the link
def schedule(packets, first, mbps, loss, burst, jitter_ms, reorder, seed):
    """-> [(t_send, packet)], t_link per frame (last packet), frames that lost a packet. t = 0 is frame `first`."""
    rng = random.Random(seed)
    out, link, hurt = [], {}, []
    t_free = 0.0
    p_bad = 0.0 if loss <= 0 else loss / 100.0 / burst / max(1e-9, 1.0 - loss / 100.0)
    bad, hold = False, 0.0
    for n in range(first, len(packets)):
        t = (n - first) / float(FPS)
        for pkt in packets[n]:
            t_free = max(t_free, t) + (len(pkt) + 60) * 8 / (mbps * 1e6)
            if jitter_ms > 0 and rng.random() < 0.02:     # a retry storm holds the whole queue
                hold = max(hold, t_free + rng.uniform(0.2, 1.0) * jitter_ms / 1000.0)
            t_out = max(t_free, hold)
            t_free = max(t_free, hold)
            bad = (rng.random() < 1.0 - 1.0 / burst) if bad else (rng.random() < p_bad)
            if bad:
                if not hurt or hurt[-1] != n:
                    hurt.append(n)
                continue
            late = 0.003 if reorder > 0 and rng.random() < reorder / 100.0 else 0.0
            out.append((t_out + late, pkt))
            link[n] = t_out + late
    out.sort(key=lambda x: x[0])
    return out, link, hurt


def _sender(port, plan, t0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for t, pkt in plan:
        d = t0 + t - time.monotonic()
        if d > 0.0006:
            time.sleep(d - 0.0004)
        while time.monotonic() < t0 + t:
            pass
        s.sendto(pkt, ("127.0.0.1", port))


class Reader(threading.Thread):
    """cv2.VideoCapture on the real pipe, as in flight_console.FrameSource; frames are judged in a second thread."""

    def __init__(self, pipe, ref):
        super().__init__(daemon=True)
        self.pipe, self.ref = pipe, ref
        self.q = queue.Queue(maxsize=60)
        self.shown = []          # (t_mono, n or None, bad)
        self.area = []           # share of the picture that differs, per shown frame
        self.opened = threading.Event()
        self.stop = False
        self.judge = threading.Thread(target=self._judge, daemon=True)
        self.judge.start()

    def run(self):
        cap = cv2.VideoCapture(self.pipe, cv2.CAP_GSTREAMER)
        self.ok = cap.isOpened()
        self.opened.set()
        while self.ok and not self.stop:
            ok, a = cap.read()
            t = time.monotonic()
            if not ok:
                break
            self.q.put((t, a))
        cap.release()
        self.q.put(None)

    def _judge(self):
        while True:
            x = self.q.get()
            if x is None:
                return
            t, a = x
            n = read_stamp(a[:, :, 1])
            r = self.ref.get(n)
            area = 1.0 if r is None else float((cv2.absdiff(small(a), r) > 12).mean())
            self.area.append(area)
            self.shown.append((t, n, area > 0.005))


def run_once(enc, pipe, port, mbps=10.0, loss=0.0, burst=1.0, jitter=0.0, reorder=0.0, seed=1, first=None, frames=None):
    pk = enc["packets"][:frames] if frames else enc["packets"]
    first = enc["cfg"]["gop"] // 2 if first is None else first
    plan, link, hurt = schedule(pk, first, mbps, loss, burst, jitter, reorder, seed)
    rd = Reader(pipe, enc["ref"])
    rd.start()
    # VideoCapture blocks in open until the first picture arrives, so the sender must already be running
    time.sleep(0.6)
    t0 = time.monotonic() + 0.4
    p = mp.get_context("fork").Process(target=_sender, args=(port, plan, t0))
    p.start()
    p.join()
    time.sleep(0.4)
    rd.stop = True
    # a few more packets unblock read()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(100):
        if not rd.is_alive():
            break
        for f in pk[0:2]:
            for x in f:
                s.sendto(x, ("127.0.0.1", port))
        time.sleep(0.05)
    rd.judge.join(timeout=5)
    t_end = t0 + (len(pk) - first) / float(FPS)
    res = score(rd.shown, link, hurt, t0, t_end, first, plan)
    res["area"] = 100.0 * float(np.mean(rd.area)) if rd.area else 0.0
    return res


def score(shown, link, hurt, t0, t_end, first, plan):
    shown = [x for x in shown if x[0] <= t_end + 0.25]
    if len(shown) < 5:
        return {"fps": len(shown) / max(t_end - t0, 1e-3), "dead": True}
    cap_t = {n: t0 + (n - first) / float(FPS) for n in range(first, first + 2000)}
    lat = np.array([t - cap_t[n] for t, n, _b in shown if n is not None and n >= first]) * 1000
    pipe = np.array([t - t0 - link[n] for t, n, _b in shown if n in link]) * 1000
    ts = [t for t, _n, _b in shown]
    clean = [(t, n) for t, n, b in shown if not b and n is not None and n >= first]
    # age of the newest clean picture, sampled at 200 Hz from the first clean picture on
    age, k = [], 0
    for t in np.arange(clean[0][0], t_end, 0.005) if clean else []:
        while k + 1 < len(clean) and clean[k + 1][0] <= t:
            k += 1
        age.append(t - cap_t[clean[k][1]])
    age = np.array(age) * 1000 if age else np.array([float("nan")])
    rec, done = [], -1
    for n in hurt:
        if n <= done:
            continue
        nxt = next(((t, m) for t, m in clean if m >= n), None)
        if nxt is None:
            continue
        rec.append((nxt[0] - cap_t[n]) * 1000)
        done = nxt[1]
    return {"p50": np.percentile(lat, 50), "p95": np.percentile(lat, 95), "p99": np.percentile(lat, 99),
            "pipe50": np.percentile(pipe, 50), "pipe99": np.percentile(pipe, 99),
            "link95": np.percentile([(link[n] - (n - first) / float(FPS)) * 1000 for n in link], 95),
            "fps": (len(ts) - 1) / max(ts[-1] - ts[0], 1e-3), "freeze": max(np.diff(ts)) * 1000,
            "bad": 100.0 * sum(b for _t, _n, b in shown) / len(shown),
            "age50": np.percentile(age, 50), "age95": np.percentile(age, 95), "age99": np.percentile(age, 99),
            "rec": float(np.mean(rec)) if rec else 0.0, "first": (ts[0] - t0 - plan[0][0]) * 1000,
            "hurt": len(hurt), "clean_fps": len(clean) / max(t_end - ts[0], 1e-3)}


HEAD = ("%-11s %-12s %5s %5s %5s | %5s %5s %5s %6s %6s | %5s %6s %5s %5s | %5s %5s %5s | %5s %5s"
        % ("encoder", "pipe", "loss%", "burst", "jit", "p50", "p95", "p99", "pipe50", "pipe99", "fps", "freeze", "bad%", "area%",
           "age50", "age95", "age99", "rec", "first"))


def line(e, p, loss, burst, jit, r):
    if r.get("dead"):
        return "%-11s %-12s %5.1f %5.1f %5.0f | no picture (%.1f fps)" % (e, p, loss, burst, jit, r["fps"])
    return ("%-11s %-12s %5.1f %5.1f %5.0f | %5.0f %5.0f %5.0f %6.1f %6.1f | %5.1f %6.0f %5.1f %5.1f | %5.0f %5.0f %5.0f | %5.0f %5.0f"
            % (e, p, loss, burst, jit, r["p50"], r["p95"], r["p99"], r["pipe50"], r["pipe99"], r["fps"], r["freeze"],
               r["bad"], r["area"], r["age50"], r["age95"], r["age99"], r["rec"], r["first"]))


def _today(port):
    """bench_gui.video_pipe() as it was before 2026-12-24."""
    return ('udpsrc port=%d buffer-size=1048576 '
            'caps="application/x-rtp,media=video,clock-rate=90000,encoding-name=H264,payload=96" '
            '! rtph264depay ! h264parse ! avdec_h264 max-threads=1 output-corrupt=false '
            '! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false' % port)


def pipes(port):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bench_gui
    t = _today(port)
    jb = "! rtpjitterbuffer latency=%d %s! rtph264depay"
    return {
        "today": t,
        "new": bench_gui.video_pipe(port),
        "waitkey": t.replace("! rtph264depay", "! rtph264depay wait-for-keyframe=true"),
        "corrupt": t.replace("output-corrupt=false", "output-corrupt=true"),
        "discard": t.replace("output-corrupt=false", "output-corrupt=false discard-corrupted-frames=true"),
        "jb10": t.replace("! rtph264depay", jb % (10, "")),
        "jb20": t.replace("! rtph264depay", jb % (20, "")),
        "jb60drop": t.replace("! rtph264depay", jb % (60, "drop-on-latency=true ")),
        "thr4slice": t.replace("max-threads=1", "max-threads=4 thread-type=slice"),
        "thr4frame": t.replace("max-threads=1", "max-threads=4 thread-type=frame"),
        "thr0": t.replace("max-threads=1 ", ""),
        "conv4": t.replace("videoconvert", "videoconvert n-threads=4"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("clip")
    e.add_argument("--out", required=True)
    e.add_argument("--start", type=int, default=1290)
    e.add_argument("--frames", type=int, default=450)
    e.add_argument("--enc", default=",".join(ENCODERS))
    r = sub.add_parser("run")
    r.add_argument("dir")
    r.add_argument("--enc", default="today")
    r.add_argument("--pipe", default="today,new")
    r.add_argument("--loss", default="0")
    r.add_argument("--burst", type=float, default=1.0)
    r.add_argument("--jitter", type=float, default=0.0)
    r.add_argument("--reorder", type=float, default=0.0)
    r.add_argument("--mbps", type=float, default=10.0, help="payload rate of the link (MCS 1 with FEC 4/6: about 7)")
    r.add_argument("--seeds", type=int, default=2)
    r.add_argument("--port", type=int, default=25600)
    a = ap.parse_args()
    if a.cmd == "encode":
        if a.frames > 1 << BITS:
            ap.error("at most %d frames" % (1 << BITS))
        os.makedirs(a.out, exist_ok=True)
        for name in a.enc.split(","):
            d = encode(a.clip, a.start, a.frames, name, ENCODERS[name])
            with open(os.path.join(a.out, name + ".pkl"), "wb") as f:
                pickle.dump(d, f)
        return
    pp = pipes(a.port)
    print(HEAD)
    for name in a.enc.split(","):
        with open(os.path.join(a.dir, name + ".pkl"), "rb") as f:
            enc = pickle.load(f)
        for loss in [float(x) for x in a.loss.split(",")]:
            for pn in a.pipe.split(","):
                rs = [run_once(enc, pp[pn], a.port, a.mbps, loss, a.burst, a.jitter, a.reorder, seed=s + 1)
                      for s in range(a.seeds)]
                alive = [x for x in rs if not x.get("dead")]
                res = {k: (max if k == "freeze" else np.mean)([x[k] for x in alive]) for k in alive[0]} if alive else rs[0]
                print(line(name, pn, loss, a.burst, a.jitter, res), flush=True)


if __name__ == "__main__":
    main()
