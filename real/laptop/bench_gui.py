#!/usr/bin/env python3
"""Field-test console for the bench over wfb-ng: belly camera, live OpenVINS, and an open-ended
recording driven by buttons instead of a fixed length.

    sudo real/laptop/wfb_gs.sh start          # once: the laptop's RTL8812 joins the link
    python3 real/laptop/bench_gui.py          # this window

Stages (one button each, left to right; docs/wfb-field.md):
  1 Apply        (re)start VIO on the Jetson with the exposure/gain chosen here; "auto" (the
                 default, exposure 0) is rs_ir_pub.py's controller: it follows the light from
                 the hall to outdoors, exposure <= 12 ms. The IR picture is after CLAHE, as
                 OpenVINS sees it (the raw IR is linear and looks dark); the IR brightness line
                 is the raw image: mean grey 40-140 and < 1 % saturated. Indoors under lamps
                 the controller sits at 12 ms / gain 248 with a mean of ~45: fine.
                 Hold the bench still until "initialised".
  2 Start rec    bag of FC IMU + IR pair + the live VIO pose, until stopped (safety cap below).
                 Hold still for the 5 s countdown: the recorder starts writing ~1.5 s after the
                 button, and OpenVINS on replay initialises from stillness.
  3 Go           mark "go", walk.
  4 Stop at start  back on the taped mark: mark "back", hold still >= 3 s.
  5 Stop rec     ends the bag; marks.csv + meta.json go next to it on the Jetson.
Then "Copy to laptop" (USB cable, ~36 MB/s) puts it in data_bench/.

The Jetson side (bench_ctl.py, port 8093) owns the run: if the radio drops mid-walk, the recording
and VIO carry on and this window catches up when the link is back. The recording also stops by
itself after "max s" (default 900 s, ~8 GB) or when the Jetson's disk/memory runs low.
Control goes over the wfb tunnel (10.5.0.2) or, at the desk, the USB cable (192.168.55.1).
Video: wfb_rx -> UDP 5600 here (H.264 RTP from belly_cam.sh).
"""
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request

import cv2
from PyQt5 import QtCore, QtGui, QtWidgets

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
import jetson_link  # noqa: E402  links that exist here (radio / cable / Wi-Fi fallback), best first
PORT = 8093
WFB_LOG = "/run/wfb-gs"
def video_pipe(port):
    """H.264 RTP on a UDP port -> BGR frames. 5600: belly camera (wfb_rx). 5601: left IR from the
    Jetson's hardware encoder (bench_ctl.py ir_encoder), through the wfb tunnel."""
    return ('udpsrc port=%d caps="application/x-rtp,media=video,clock-rate=90000,encoding-name=H264,payload=96" '
            '! rtpjitterbuffer latency=60 drop-on-latency=true ! rtph264depay ! h264parse ! avdec_h264 '
            '! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false' % port)
PRESETS = [("Auto", 0, 160), ("Dim room", 8000, 160), ("Daylight indoor", 3000, 160), ("Outdoor shade", 1000, 64),
           ("Outdoor sun", 300, 32)]
STILL_S = 3.0        # hold still at "Stop at start"
STILL_START_S = 5.0  # hold still this long after the bag starts writing. The recorder itself needs
                     # 1.5-6 s to start (rec_20261121_092048: 6.0 s), so the countdown waits for bench_ctl's
                     # "writing" flag and Go stays off until it is done.


def say(text):
    try:
        subprocess.Popen(["spd-say", "-r", "-10", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


class Link:
    """HTTP to bench_ctl.py over whichever path answers (radio first: that is what is tested)."""

    def __init__(self):
        self.base = None
        self.name = "none"
        self.rtt = None
        self.lock = threading.Lock()

    def _get(self, base, path, timeout):
        t0 = time.time()
        with urllib.request.urlopen(base + path, timeout=timeout) as r:
            data = r.read()
        return data, time.time() - t0

    def get(self, path, timeout=2.0, raw=False):
        # /status always tries the radio first, so the window moves back to it from the cable
        hs = jetson_link.hosts()
        alls = ["http://%s:%d" % (h, PORT) for _, h in hs]
        bases = alls if path == "/status" else ([self.base] if self.base else []) + alls
        seen = set()
        for b in bases:
            if b in seen:
                continue
            seen.add(b)
            try:
                data, dt = self._get(b, path, timeout)
            except Exception:  # noqa: BLE001
                continue
            with self.lock:
                if b != self.base or path == "/status":
                    self.base = b
                    self.name = [n for n, h in hs if "//%s:" % h in b][0]
                    if path == "/status":
                        self.rtt = dt
            o = data if raw else json.loads(data.decode())
            if path == "/status" and isinstance(o, dict):
                jetson_link.remember_wifi(o.get("wifi_ip"))
            return o
        with self.lock:
            self.base, self.name, self.rtt = None, "none", None
        return None

    def post(self, path, obj, timeout=40.0):
        if not self.base:
            self.get("/status")
        if not self.base:
            return {"ok": False, "msg": "Jetson not reachable (radio, cable or Wi-Fi)"}
        req = urllib.request.Request(self.base + path, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "msg": "request failed: %s" % e}


def wfb_local(name):
    """Last second of a local wfb_rx log: packets, lost, FEC-recovered, best antenna RSSI."""
    path = os.path.join(WFB_LOG, name + ".log")
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 3000))
            lines = f.read().decode("utf-8", "replace").splitlines()
        age = time.time() - os.path.getmtime(path)
    except OSError:
        return None
    pkt, ants = None, {}
    for line in reversed(lines):
        p = line.split("\t")
        if len(p) < 3:
            continue
        if p[1] == "PKT" and pkt is None:
            v = [int(x) for x in p[2].split(":")]
            pkt = {"packets": v[0], "fec": v[6], "lost": v[7]}
        elif p[1] == "RX_ANT" and len(p) >= 5:
            ants.setdefault(p[3], int(p[4].split(":")[2]))
        if pkt and len(ants) >= 2:
            break
    if pkt is None:
        return None
    pkt["rssi"] = max(ants.values()) if ants else None
    pkt["age"] = age
    return pkt


class Poller(QtCore.QThread):
    status = QtCore.pyqtSignal(object)
    vio = QtCore.pyqtSignal(object)
    ir = QtCore.pyqtSignal(object)

    def __init__(self, link):
        super().__init__()
        self.link = link
        self.since = -1e18
        self.want_ir = True
        self.reset_since = False

    def run(self):
        n = 0
        while True:
            t0 = time.time()
            if n % 2 == 0:  # /status takes ~1.2 s over the radio (docker inspect, log tails)
                self.status.emit(self.link.get("/status", timeout=4.0))
            if self.reset_since:
                self.since, self.reset_since = -1e18, False
            v = self.link.get("/vio?since=%.3f" % self.since)
            if v and v.get("ok"):
                if v.get("path"):
                    self.since = v["path"][-1][0]
                self.vio.emit(v)
            elif v is not None:
                self.vio.emit(v)
            # JPEG fallback only while the IR stream (UDP 5601) is silent: 1 frame per 1.5 s over HTTP
            if self.want_ir and n % 3 == 0 and self.link.base:
                img = self.link.get("/ir.jpg", timeout=3, raw=True)
                if img:
                    self.ir.emit(img)
            n += 1
            time.sleep(max(0.05, 0.5 - (time.time() - t0)))


class Video(QtCore.QThread):
    frame = QtCore.pyqtSignal(object)

    def __init__(self, port):
        super().__init__()
        self.port = port

    def run(self):
        while True:
            cap = cv2.VideoCapture(video_pipe(self.port), cv2.CAP_GSTREAMER)
            if not cap.isOpened():
                time.sleep(2)
                continue
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                self.frame.emit(img)
            cap.release()
            time.sleep(1)


class PathView(QtWidgets.QWidget):
    """Top-down VIO path (x right, y up), start at the cross, grid in metres."""

    def __init__(self):
        super().__init__()
        self.segs = [[]]  # one list of (x, y) per OpenVINS run (a reset starts a new one)
        self.pos = None
        self.yaw = 0.0
        self.marks = []  # (x, y, label)
        self.setMinimumSize(360, 300)

    def clear(self):
        self.segs = [[]]
        self.marks = []
        self.update()

    def paintEvent(self, _):
        g = QtGui.QPainter(self)
        g.setRenderHint(QtGui.QPainter.Antialiasing)
        W, H = self.width(), self.height()
        g.fillRect(0, 0, W, H, QtGui.QColor("#15181d"))
        pts = [p for s in self.segs for p in s] + [(0.0, 0.0)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 4.0) * 1.15
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        s = min(W, H) / span

        def m(x, y):
            return QtCore.QPointF(W / 2 + (x - cx) * s, H / 2 - (y - cy) * s)

        step = next(v for v in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if v * s >= 45)
        g.setPen(QtGui.QPen(QtGui.QColor("#2a2f37"), 1))
        x0 = math.floor((cx - W / 2 / s) / step) * step
        x = x0
        while x < cx + W / 2 / s:
            p = m(x, 0)
            g.drawLine(QtCore.QPointF(p.x(), 0), QtCore.QPointF(p.x(), H))
            x += step
        y = math.floor((cy - H / 2 / s) / step) * step
        while y < cy + H / 2 / s:
            p = m(0, y)
            g.drawLine(QtCore.QPointF(0, p.y()), QtCore.QPointF(W, p.y()))
            y += step
        for i, seg in enumerate(self.segs):
            if len(seg) < 2:
                continue
            last = i == len(self.segs) - 1
            g.setPen(QtGui.QPen(QtGui.QColor("#4fc3f7" if last else "#55606e"), 2))
            g.drawPolyline(QtGui.QPolygonF([m(a, b) for a, b in seg]))
        g.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 2))
        o = m(0, 0)
        g.drawLine(o + QtCore.QPointF(-8, 0), o + QtCore.QPointF(8, 0))
        g.drawLine(o + QtCore.QPointF(0, -8), o + QtCore.QPointF(0, 8))
        for x, y, label in self.marks:
            p = m(x, y)
            g.setPen(QtGui.QColor("#ffd54f"))
            g.drawEllipse(p, 4, 4)
            g.drawText(p + QtCore.QPointF(6, -6), label)
        if self.pos:
            p = m(self.pos[0], self.pos[1])
            g.setBrush(QtGui.QColor("#ff7043"))
            g.setPen(QtCore.Qt.NoPen)
            g.drawEllipse(p, 6, 6)
            g.setPen(QtGui.QPen(QtGui.QColor("#ff7043"), 2))
            g.drawLine(p, p + QtCore.QPointF(18 * math.cos(self.yaw), -18 * math.sin(self.yaw)))
        g.setPen(QtGui.QColor("#9aa4b2"))
        g.drawText(8, H - 8, "grid %g m" % step)


def lab(text="-", bold=False):
    w = QtWidgets.QLabel(text)
    w.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
    if bold:
        f = w.font()
        f.setBold(True)
        w.setFont(f)
    return w


class Main(QtWidgets.QWidget):
    done_sig = QtCore.pyqtSignal(object)  # (callback, reply) from an action thread

    def __init__(self):
        super().__init__()
        self.done_sig.connect(self._done)
        self.setWindowTitle("Bench field test (wfb-ng)")
        self.link = Link()
        self.st = None
        self.vio = None
        self.resets = None
        self.still_until = 0.0
        self.wait_writing = False
        self.busy = False
        self.copy_proc = None
        self.last_frame_t = 0.0
        self.video_n = 0
        self.video_fps = 0.0
        self.video_t = time.time()

        self.video = QtWidgets.QLabel("no video yet: sudo real/laptop/wfb_gs.sh start")
        self.video.setAlignment(QtCore.Qt.AlignCenter)
        self.video.setMinimumSize(480, 270)
        self.video.setStyleSheet("background:#000;color:#aaa")
        self.irimg = QtWidgets.QLabel("IR")
        self.irimg.setAlignment(QtCore.Qt.AlignCenter)
        self.irimg.setFixedSize(320, 240)
        self.irimg.setStyleSheet("background:#000;color:#aaa")
        self.path = PathView()

        # --- status grid
        self.lbl = {}
        grid = QtWidgets.QGridLayout()
        rows = [("link", "Control link"), ("video", "Video (down)"), ("tun", "Tunnel (down)"), ("up", "Tunnel (up)"),
                ("jet", "Jetson"), ("cam", "D430"), ("ir", "IR brightness"), ("vio", "OpenVINS"),
                ("pos", "Position x y z"), ("home", "From start"), ("dist", "Walked"), ("rec", "Recording")]
        for i, (k, t) in enumerate(rows):
            grid.addWidget(lab(t + ":"), i, 0)
            self.lbl[k] = lab("-", bold=k in ("home", "rec"))
            self.lbl[k].setWordWrap(True)
            grid.addWidget(self.lbl[k], i, 1)
        grid.setColumnStretch(1, 1)

        # --- stage 1 settings
        self.exp = QtWidgets.QSpinBox()
        self.exp.setRange(0, 33000)  # 0 = auto (shown as "auto")
        self.exp.setSpecialValueText("auto")
        self.exp.setSingleStep(500)
        self.exp.setValue(0)
        self.exp.setSuffix(" us")
        self.gain = QtWidgets.QSpinBox()
        self.gain.setRange(16, 248)
        self.gain.setValue(160)
        self.calib = QtWidgets.QComboBox()
        self.calib.addItems(["kalibr", "factory"])
        self.depth = QtWidgets.QCheckBox("depth")
        self.depth.setChecked(True)
        self.maxs = QtWidgets.QSpinBox()
        self.maxs.setRange(30, 3600)
        self.maxs.setValue(900)
        self.maxs.setSuffix(" s max")
        pre = QtWidgets.QHBoxLayout()
        for name, e, gn in PRESETS:
            b = QtWidgets.QPushButton("%s %d/%d" % (name, e, gn) if e else name)
            b.clicked.connect(lambda _=False, e=e, gn=gn: (self.exp.setValue(e), self.gain.setValue(gn)))
            pre.addWidget(b)
        sets = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("exposure"), self.exp, QtWidgets.QLabel("gain"), self.gain, self.calib,
                  self.depth, self.maxs):
            sets.addWidget(w)
        sets.addStretch(1)

        # --- stage buttons
        self.b = {}
        stages = QtWidgets.QHBoxLayout()
        for k, t in [("apply", "1  Apply\n(start VIO)"), ("start", "2  Start\nrecording"), ("go", "3  Go"),
                     ("back", "4  Stop at\nstart"), ("stop", "5  Stop\nrecording")]:
            b = QtWidgets.QPushButton(t)
            b.setMinimumHeight(64)
            f = b.font()
            f.setPointSize(f.pointSize() + 2)
            f.setBold(True)
            b.setFont(f)
            stages.addWidget(b)
            self.b[k] = b
        self.b["apply"].clicked.connect(self.do_apply)
        self.b["start"].clicked.connect(self.do_start)
        self.b["go"].clicked.connect(lambda: self.do_mark("go"))
        self.b["back"].clicked.connect(lambda: self.do_mark("back"))
        self.b["stop"].clicked.connect(self.do_stop)
        extra = QtWidgets.QHBoxLayout()
        self.b["copy"] = QtWidgets.QPushButton("Copy last recording to laptop (USB cable)")
        self.b["copy"].clicked.connect(self.do_copy)
        self.b["viostop"] = QtWidgets.QPushButton("Stop VIO")
        self.b["viostop"].clicked.connect(self.do_vio_stop)
        self.b["clear"] = QtWidgets.QPushButton("Clear path")
        self.b["clear"].clicked.connect(self.path.clear)
        for k in ("copy", "viostop", "clear"):
            extra.addWidget(self.b[k])
        extra.addStretch(1)

        self.hint = QtWidgets.QLabel("")
        f = self.hint.font()
        f.setPointSize(f.pointSize() + 6)
        f.setBold(True)
        self.hint.setFont(f)
        self.hint.setAlignment(QtCore.Qt.AlignCenter)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFixedHeight(110)

        left = QtWidgets.QVBoxLayout()
        left.addWidget(self.video, 3)
        left.addWidget(self.path, 4)
        right = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        top.addLayout(grid, 1)
        irbox = QtWidgets.QVBoxLayout()
        irbox.addWidget(self.irimg)
        irbox.addWidget(QtWidgets.QLabel("left IR after CLAHE (as OpenVINS sees it)"))
        irbox.addStretch(1)
        top.addLayout(irbox, 0)
        right.addLayout(top)
        right.addWidget(QtWidgets.QLabel("Camera presets (exposure us / gain):"))
        right.addLayout(pre)
        right.addLayout(sets)
        right.addLayout(stages)
        right.addWidget(self.hint)
        right.addLayout(extra)
        right.addWidget(self.log)
        root = QtWidgets.QHBoxLayout(self)
        root.addLayout(left, 5)
        root.addLayout(right, 5)

        self.poller = Poller(self.link)
        self.poller.status.connect(self.on_status)
        self.poller.vio.connect(self.on_vio)
        self.poller.ir.connect(self.on_ir)
        self.poller.start()
        self.vthread = Video(5600)
        self.vthread.frame.connect(self.on_frame)
        self.vthread.start()
        self.ir_t = 0.0  # last IR stream frame
        self.irthread = Video(5601)
        self.irthread.frame.connect(self.on_ir_frame)
        self.irthread.start()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(250)
        self.update_buttons()

    # ---------- helpers
    def msg(self, text):
        self.log.appendPlainText(time.strftime("%H:%M:%S ") + text)

    def action(self, path, obj, done):
        """POST in a thread; done(reply) on the GUI thread."""
        self.busy = True
        for b in self.b.values():
            b.setEnabled(False)

        def run():
            self.done_sig.emit((done, self.link.post(path, obj)))
        threading.Thread(target=run, daemon=True).start()

    def _done(self, arg):
        done, r = arg
        self.busy = False
        self.msg(("OK  " if r.get("ok") else "FAILED  ") + str(r.get("msg")))
        done(r)
        self.update_buttons()

    def rec(self):
        return (self.st or {}).get("rec") or {}

    def update_buttons(self):
        if self.busy:
            return
        up = self.st is not None
        rec = self.rec()
        active = rec.get("active", False)
        labels = [m[1] for m in rec.get("marks", [])] if active else []
        vio_on = up and self.st.get("vio_running")
        self.b["apply"].setEnabled(up and not active)
        self.b["start"].setEnabled(vio_on and not active)
        self.b["go"].setEnabled(active and "go" not in labels and rec.get("writing", False)
                                and time.time() >= self.still_until)
        self.b["back"].setEnabled(active and "go" in labels and "back" not in labels)
        self.b["stop"].setEnabled(active)
        self.b["viostop"].setEnabled(vio_on and not active)
        self.b["copy"].setEnabled(self.copy_proc is None and bool(rec.get("last")))
        self.b["clear"].setEnabled(True)

    # ---------- stage actions
    def do_apply(self):
        o = {"exposure": self.exp.value(), "gain": self.gain.value(), "calib": self.calib.currentText(),
             "depth": self.depth.isChecked()}
        self.msg("apply %s" % o)

        def done(r):
            if r.get("ok"):
                self.path.clear()
                self.poller.reset_since = True
                self.resets = None
                self.still_until = time.time() + 20
                say("Starting V I O. Hold the bench still.")
        self.action("/apply", o, done)

    def do_start(self):
        def done(r):
            if r.get("ok"):
                self.path.marks = []
                self.still_until = 0.0
                self.wait_writing = True  # countdown starts when the Jetson says the bag has data
                say("Starting the recorder. Hold still.")
        self.action("/rec_start", {"max_s": self.maxs.value()}, done)

    def do_mark(self, label):
        if time.time() < self.still_until and label == "go":
            self.msg("note: still period not over yet (%.1f s left)" % (self.still_until - time.time()))

        def done(r):
            if r.get("ok"):
                pos = (self.vio or {}).get("pos")
                if pos:
                    self.path.marks.append((pos[0], pos[1], label))
                if label == "go":
                    say("Go.")
                else:
                    self.still_until = time.time() + STILL_S
                    say("On the mark. Hold still.")
        self.action("/mark", {"label": label}, done)

    def do_stop(self):
        if time.time() < self.still_until:
            self.msg("note: stopped %.1f s before the end of the still period" % (self.still_until - time.time()))

        def done(r):
            if r.get("ok"):
                m = r["msg"]
                say("Recording stopped.")
                self.msg("saved %s: %.0f s, %.2f GB, marks %s" % (m["name"], m["duration_s"], m["bytes"] / 1e9,
                                                                   m["marks"]))
        self.action("/rec_stop", {}, done)

    def do_vio_stop(self):
        self.action("/vio_stop", {}, lambda r: None)

    def do_copy(self):
        last = self.rec().get("last") or {}
        name = last.get("name")
        if not name:
            return
        os.makedirs(os.path.join(REPO, "data_bench"), exist_ok=True)
        self.msg("copying %s over the USB cable (ssh jetson) ..." % name)
        self.copy_proc = QtCore.QProcess(self)
        self.copy_proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.copy_proc.readyRead.connect(lambda: self.msg(
            bytes(self.copy_proc.readAll()).decode("utf-8", "replace").strip().splitlines()[-1][:120]
            if self.copy_proc else ""))
        self.copy_proc.finished.connect(lambda code, _s: self._copied(name, code))
        self.copy_proc.start("rsync", ["-a", "--info=progress2", "-e", "ssh -o ConnectTimeout=5",
                                       "jetson:drone_ws/data/%s" % name, os.path.join(REPO, "data_bench") + "/"])
        self.update_buttons()

    def _copied(self, name, code):
        self.msg("copy %s: %s" % (name, "done -> data_bench/%s" % name if code == 0 else "FAILED (cable in?)"))
        self.copy_proc = None
        self.update_buttons()

    # ---------- updates
    def on_status(self, st):
        self.st = st
        L = self.lbl
        if st is None:
            L["link"].setText("Jetson not reachable (radio 10.5.0.2 / cable 192.168.55.1 / Wi-Fi)")
            L["link"].setStyleSheet("color:#e53935")
            self.update_buttons()
            return
        L["link"].setStyleSheet("color:#43a047" if self.link.name == "radio" else "color:#fb8c00")
        L["link"].setText("%s, %.0f ms" % (self.link.name, (self.link.rtt or 0) * 1000))
        u = st.get("uplink") or {}
        if u.get("packets") is not None:
            L["up"].setText("rssi %s dBm, %s pkt/s, lost %s, fec %s" % (u.get("rssi"), u["packets"], u["lost"],
                                                                       u.get("fec")))
        else:
            L["up"].setText("no stats (wfb-link not running on the Jetson?)")
        sy = st.get("sys") or {}
        L["jet"].setText("load %.1f, %s MB free mem, %.0f C, %s GB disk, belly cam %s" % (
            sy.get("load", 0), sy.get("mem_mb"), sy.get("temp_c") or 0, sy.get("disk_free_gb"),
            "on" if st.get("belly") else "OFF"))
        cam = st.get("cam") or {}
        pub = cam.get("publisher") or "-"
        if not st.get("vio_running"):
            L["cam"].setText("VIO not running (press 1 Apply)")
        else:
            L["cam"].setText(pub[pub.find("published"):] if "published" in pub else pub)
        rec = st.get("rec") or {}
        if rec.get("active"):
            L["rec"].setText("%s  %.0f s / %d max, %.2f GB  marks: %s" % (
                rec["name"], rec["elapsed"], rec["max_s"], rec.get("bytes", 0) / 1e9,
                ", ".join("%s@%.0fs" % (m[1], m[0]) for m in rec.get("marks", []))))
            L["rec"].setStyleSheet("color:#e53935")
        else:
            last = rec.get("last")
            L["rec"].setText("idle" + ("  (last: %s, %.0f s, %.2f GB, %s)" % (
                last["name"], last["duration_s"], last["bytes"] / 1e9, last["stop"]) if last else ""))
            L["rec"].setStyleSheet("")
        self.update_buttons()

    def on_vio(self, v):
        L = self.lbl
        if not v.get("ok"):
            L["vio"].setText("viewer not up: %s" % v.get("error", ""))
            return
        self.vio = v
        if self.resets is not None and v.get("resets", 0) > self.resets:
            self.msg("VIO restarted (%s): hold still" % v.get("reset_reason"))
            say("V I O reset. Hold still.")
            self.path.segs.append([])
        self.resets = v.get("resets", 0)
        for p in v.get("path", []):
            self.path.segs[-1].append((p[1], p[2]))
        pos = v.get("pos")
        self.path.pos = pos
        self.path.yaw = v.get("yaw") or 0.0
        self.path.update()
        age = v.get("odom_age", 1e10)
        rates = v.get("rates", {})
        inited = ((self.st or {}).get("cam") or {}).get("initialised")
        if age < 1:
            state = "tracking"
        elif age > 1e9:
            # OpenVINS publishes no pose while its zero-velocity update holds the still bench
            state = "initialised, still (poses start when it moves)" if inited else "initialising: hold still"
        else:
            state = "stopped %.0f s ago" % age
        L["vio"].setText("%s, camera %.1f Hz, VIO %.1f Hz, resets %d" % (state, rates.get("cam", 0),
                                                                      rates.get("odom", 0), v.get("resets", 0)))
        L["vio"].setStyleSheet("color:#43a047" if age < 1 or (inited and age > 1e9) else "color:#fb8c00")
        if pos:
            L["pos"].setText("%+.2f  %+.2f  %+.2f m   yaw %.0f deg   %.2f m/s" % (
                pos[0], pos[1], pos[2], math.degrees(v.get("yaw") or 0), v.get("speed", 0)))
            L["home"].setText("%.2f m (horizontal %.2f m)" % (math.sqrt(sum(c * c for c in pos)),
                                                               math.hypot(pos[0], pos[1])))
            L["dist"].setText("%.1f m" % v.get("dist", 0))
        ir = v.get("ir")
        if ir:
            ok = 40 <= ir["mean"] <= 140 and ir["sat"] < 1.0
            word = "good" if ok else ("too dark" if ir["mean"] < 40 else ("clipping" if ir["sat"] >= 1.0 else "bright"))
            L["ir"].setText("mean %.0f, saturated %.2f %%, black %.0f %%  -> %s" % (ir["mean"], ir["sat"], ir["dark"], word))
            L["ir"].setStyleSheet("color:#43a047" if ok else "color:#fb8c00")

    def on_ir_frame(self, img):
        self.ir_t = time.time()
        self.poller.want_ir = False
        h, w = img.shape[:2]
        q = QtGui.QImage(img.data, w, h, 3 * w, QtGui.QImage.Format_BGR888)
        self.irimg.setPixmap(QtGui.QPixmap.fromImage(q).scaled(
            self.irimg.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))

    def on_ir(self, data):
        if time.time() - self.ir_t < 3:
            return
        img = QtGui.QImage.fromData(data)
        if not img.isNull():
            self.irimg.setPixmap(QtGui.QPixmap.fromImage(img).scaled(
                self.irimg.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def on_frame(self, img):
        self.last_frame_t = time.time()
        self.video_n += 1
        h, w = img.shape[:2]
        q = QtGui.QImage(img.data, w, h, 3 * w, QtGui.QImage.Format_BGR888)
        self.video.setPixmap(QtGui.QPixmap.fromImage(q).scaled(
            self.video.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))

    def tick(self):
        now = time.time()
        self.poller.want_ir = now - self.ir_t > 3  # stream silent: back to the JPEG fallback
        rec = self.rec()
        if self.wait_writing and rec.get("active") and rec.get("writing"):
            self.wait_writing = False
            self.still_until = now + STILL_START_S
            say("Recording. Hold still.")
        elif self.wait_writing and not rec.get("active") and rec.get("last"):
            self.wait_writing = False
        self.update_buttons()
        if now - self.video_t >= 1.0:
            self.video_fps = self.video_n / (now - self.video_t)
            self.video_n, self.video_t = 0, now
        vs = wfb_local("video_rx")
        ts = wfb_local("tun_rx")
        L = self.lbl

        def fmt(s):
            if s is None:
                return "laptop link off: sudo real/laptop/wfb_gs.sh start"
            if s["age"] > 3:
                return "no stats for %.0f s" % s["age"]
            return "rssi %s dBm, %d pkt/s, lost %d, fec %d" % (s["rssi"], s["packets"], s["lost"], s["fec"])
        L["video"].setText(fmt(vs) + ("   %.0f fps shown" % self.video_fps if now - self.last_frame_t < 2 else
                                      "   (no picture)"))
        L["tun"].setText(fmt(ts))
        if self.wait_writing:
            self.hint.setText("STARTING RECORDER - HOLD STILL")
            self.hint.setStyleSheet("color:#fb8c00")
        elif self.still_until > now:
            self.hint.setText("HOLD STILL  %.0f" % math.ceil(self.still_until - now))
            self.hint.setStyleSheet("color:#fb8c00")
        else:
            rec = self.rec()
            labels = [m[1] for m in rec.get("marks", [])] if rec.get("active") else []
            if rec.get("active") and "go" not in labels:
                self.hint.setText("ready: press 3 Go")
            elif rec.get("active") and "back" not in labels:
                self.hint.setText("walking: press 4 when back on the mark")
            elif rec.get("active"):
                self.hint.setText("still done: press 5 Stop")
            else:
                self.hint.setText("")
            self.hint.setStyleSheet("color:#43a047")

    def closeEvent(self, e):
        if self.rec().get("active"):
            r = QtWidgets.QMessageBox.question(
                self, "Recording", "A recording is running on the Jetson. Close this window anyway?\n"
                "(it keeps recording until stopped or its max time)")
            if r != QtWidgets.QMessageBox.Yes:
                e.ignore()
                return
        e.accept()
        os._exit(0)


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = Main()
    w.resize(1500, 900)
    w.show()
    os._exit(app.exec_())  # no Python teardown: the video thread sits in a blocking GStreamer read


if __name__ == "__main__":
    main()
