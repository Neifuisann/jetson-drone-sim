#!/usr/bin/env python3
"""Drone Flight Console: pre-flight checks with fixes, VIO for flight, belly camera, VIO/EKF map,
obstacles + depth, and logging, in one window. Desktop icon "Drone Flight Console"
(real/laptop/field_start.sh --flight: Jetson clock + wfb link on both ends first), or:

    python3 real/laptop/flight_console.py

Order of a flight day (docs/flight-console.md):
  1 Run checks       laptop radio end, Jetson (scripts in sync, D430, USB-TTL to the FC, services, disk),
                     FC over its USB-C on this laptop (pre-arm, sensors, battery, RC + kill switch, the
                     params that bit us, the log67 fix profile, last motor test). Each failed line that has a
                     fix gets a button. Checks are real/laptop/preflight.py (also a terminal tool).
  2 Motor test       props OFF: each motor alone at 15 % for 2 s; it must draw current (log67's motor 1
                     drew none at full command). Once per day / after any crash.
  3 Start VIO        Jetson: vio_bench.sh --px4 --lidar (OpenVINS -> vio_px4.py -> EKF2, depth + lidar ->
                     obstacle_px4.py -> collision prevention). Keep the drone still until "initialised",
                     then Run checks again: the VIO -> FC, EKF vs VIO and obstacle lines must be OK.
  4 Start flight log ros2 bag on the Jetson: FC IMU, IR pair, VIO pose, FC estimate, what was sent to the
                     FC, /scan (bench_ctl.py FLIGHT_TOPICS), max 600 s. The console also writes
                     data_bench/flight_sessions/<time>/console.jsonl (checks, actions, 1 Hz VIO/EKF/obstacle
                     state), which survives a Jetson that dies in a crash as long as the radio was up.
  5 After landing    Stop flight log, Copy last recording (cable), Download FC log (FC USB on this laptop).
The FC is never armed or changed from here except by the Fix / Motor test buttons, each after a
confirmation; parameter fixes dump a backup to real/params/fc_backup first.
"""
import base64
import math
import os
import sys
import threading
import time

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preflight as pf  # noqa: E402
from bench_gui import Link, PathView, Poller, Video, lab, say, wfb_local  # noqa: E402

REPO = pf.REPO
LEVEL_COL = {"ok": "#43a047", "warn": "#fb8c00", "fail": "#e53935", "info": "#4fc3f7"}
UNKNOWN = 65535
ALT_DEFAULT = pf.VIO_ALTERNATE  # "dots" checkbox; preflight.py's "Start VIO" fix uses the same (docs/flight-console.md)


class FlightPoller(QtCore.QThread):
    flight = QtCore.pyqtSignal(object)

    def __init__(self, link):
        super().__init__()
        self.link = link

    def run(self):
        while True:
            t0 = time.time()
            self.flight.emit(self.link.get("/flight", timeout=2.0) if self.link.base else None)
            time.sleep(max(0.1, 0.5 - (time.time() - t0)))


class FlightMap(PathView):
    """EKF track (what the FC flies on, orange) and the aligned VIO position (blue), NED shown as
    x = east, y = north. Falls back to the OpenVINS path (bench mode) when there is no /flight state."""

    def __init__(self):
        PathView.__init__(self)
        self.ekf = []
        self.viot = []

    def clear(self):
        PathView.clear(self)
        self.ekf, self.viot = [], []

    def add(self, ekf, vio):
        if ekf:
            p = (ekf[1], ekf[0])
            if not self.ekf or math.hypot(p[0] - self.ekf[-1][0], p[1] - self.ekf[-1][1]) > 0.02:
                self.ekf.append(p)
        if vio:
            p = (vio[1], vio[0])
            if not self.viot or math.hypot(p[0] - self.viot[-1][0], p[1] - self.viot[-1][1]) > 0.02:
                self.viot.append(p)
        self.ekf, self.viot = self.ekf[-6000:], self.viot[-6000:]

    def paintEvent(self, ev):
        if not self.ekf:
            return PathView.paintEvent(self, ev)
        # reuse the grid/scale code: draw through PathView with the EKF as the "current" segment
        self.segs = [self.viot, self.ekf]
        self.pos = self.ekf[-1]
        PathView.paintEvent(self, ev)
        g = QtGui.QPainter(self)
        g.setPen(QtGui.QColor("#9aa4b2"))
        g.drawText(8, 16, "EKF (orange dot, blue line)   VIO aligned (grey)   x east, y north")


class ObstacleView(QtWidgets.QWidget):
    """The 72 x 5 deg bins PX4 gets (forward up, clockwise), CP_DIST ring, plus the depth preview."""

    def __init__(self):
        super().__init__()
        self.bins = None
        self.cp = 0.7
        self.rmax = 4.0
        self.depth = None
        self.note = "no obstacle data"
        self.setMinimumSize(300, 300)

    def paintEvent(self, _):
        g = QtGui.QPainter(self)
        g.setRenderHint(QtGui.QPainter.Antialiasing)
        W, H = self.width(), self.height()
        g.fillRect(0, 0, W, H, QtGui.QColor("#15181d"))
        dh = 0
        if self.depth is not None:
            img = self.depth
            dh = min(H // 3, int(W * img.height() / max(img.width(), 1)))
            g.drawImage(QtCore.QRect(0, H - dh, int(dh * img.width() / max(img.height(), 1)), dh), img)
        cx, cy = W / 2.0, (H - dh) / 2.0
        R = min(W, H - dh) / 2.0 - 12
        s = R / self.rmax
        g.setPen(QtGui.QPen(QtGui.QColor("#2a2f37"), 1))
        for r in (1, 2, 3, 4):
            g.drawEllipse(QtCore.QPointF(cx, cy), r * s, r * s)
        g.setPen(QtGui.QPen(QtGui.QColor("#e53935"), 1, QtCore.Qt.DashLine))
        g.drawEllipse(QtCore.QPointF(cx, cy), self.cp * s, self.cp * s)
        if self.bins:
            inc = 360.0 / len(self.bins)
            for i, d in enumerate(self.bins):
                a0 = math.radians(i * inc - inc / 2)
                a1 = math.radians(i * inc + inc / 2)
                if d >= UNKNOWN:
                    col, r = QtGui.QColor(80, 80, 80, 90), self.rmax
                else:
                    r = min(d / 100.0, self.rmax)
                    col = QtGui.QColor("#e53935" if r < self.cp + 0.2 else ("#fb8c00" if r < 1.5 else "#43a047"))
                    col.setAlpha(170 if d < 790 else 35)  # >= 790 cm: nothing seen (clear to 8 m), faint
                # bin i clockwise from the nose; screen: forward = up
                pts = [QtCore.QPointF(cx, cy)]
                for a in (a0, a1):
                    pts.append(QtCore.QPointF(cx + r * s * math.sin(a), cy - r * s * math.cos(a)))
                g.setBrush(col)
                g.setPen(QtCore.Qt.NoPen)
                g.drawPolygon(QtGui.QPolygonF(pts))
        g.setBrush(QtGui.QColor("#ffffff"))
        g.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(cx, cy - 10), QtCore.QPointF(cx - 6, cy + 6),
                                       QtCore.QPointF(cx + 6, cy + 6)]))
        g.setPen(QtGui.QColor("#9aa4b2"))
        g.drawText(8, 16, "obstacles to PX4 (rings 1 m, red dash = CP_DIST)   %s" % self.note)


class Main(QtWidgets.QWidget):
    done_sig = QtCore.pyqtSignal(object)
    say_sig = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Drone Flight Console")
        self.done_sig.connect(self._done)
        self.say_sig.connect(self.msg)
        self.slog = pf.SessionLog()
        self.link = Link()
        self.st = None
        self.fl = None
        self.busy = False
        self.last_q_ok = None
        self.last_log_t = 0.0
        self.copy_proc = None
        self.checks = []

        # --- views
        self.video = QtWidgets.QLabel("belly camera: no video yet (wfb link down?)")
        self.video.setAlignment(QtCore.Qt.AlignCenter)
        self.video.setMinimumSize(480, 270)
        self.video.setStyleSheet("background:#000;color:#aaa")
        self.irimg = QtWidgets.QLabel("IR")
        self.irimg.setAlignment(QtCore.Qt.AlignCenter)
        self.irimg.setFixedSize(240, 180)
        self.irimg.setStyleSheet("background:#000;color:#aaa")
        self.map = FlightMap()
        self.obs = ObstacleView()
        views = QtWidgets.QHBoxLayout()
        views.addWidget(self.map, 1)
        views.addWidget(self.obs, 1)
        left = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.video, 3)
        top.addWidget(self.irimg, 0, QtCore.Qt.AlignTop)
        left.addLayout(top, 4)
        left.addLayout(views, 5)

        # --- status
        self.lbl = {}
        grid = QtWidgets.QGridLayout()
        rows = [("link", "Control link"), ("video", "Belly video"), ("jet", "Jetson"), ("vio", "OpenVINS"),
                ("fc", "VIO -> FC"), ("ekf", "EKF / attitude"), ("obs", "Obstacles"), ("rec", "Flight log"),
                ("sess", "Console log")]
        for i, (k, t) in enumerate(rows):
            grid.addWidget(lab(t + ":"), i, 0)
            self.lbl[k] = lab("-", bold=k in ("fc", "rec"))
            self.lbl[k].setWordWrap(True)
            grid.addWidget(self.lbl[k], i, 1)
        grid.setColumnStretch(1, 1)
        self.lbl["sess"].setText(os.path.relpath(self.slog.dir, REPO))

        # --- checks
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["", "Check", "Detail", "Fix"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        hh.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.verdict = QtWidgets.QLabel("press Run checks")
        f = self.verdict.font()
        f.setPointSize(f.pointSize() + 5)
        f.setBold(True)
        self.verdict.setFont(f)
        self.fc_chk = QtWidgets.QCheckBox("include FC (USB-C here, else over the Jetson while VIO runs)")
        self.fc_chk.setChecked(True)

        # --- buttons
        self.b = {}

        def btn(key, text, fn, tip=""):
            b = QtWidgets.QPushButton(text)
            b.setMinimumHeight(40)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            self.b[key] = b
            return b
        r1 = QtWidgets.QHBoxLayout()
        for w in (btn("checks", "Run checks", self.do_checks, "laptop + Jetson + FC, ~15 s"),
                  btn("link", "Start radio link (sudo)", lambda: self.do_fix("wfb_gs")),
                  btn("sync", "Sync Jetson scripts", lambda: self.do_fix("sync"), "real/jetson/sync.sh + restart bench_ctl"),
                  btn("motor", "Motor test (props OFF)", self.do_motor_test)):
            r1.addWidget(w)
        r2 = QtWidgets.QHBoxLayout()
        self.lidar = QtWidgets.QCheckBox("lidar")
        self.lidar.setChecked(True)
        self.alt = QtWidgets.QCheckBox("dots")
        self.alt.setToolTip("D430 at 30 fps with the projector on every other frame: active depth (15 Hz) from the "
                            "dotted frames, VIO keeps the clean ones (rs_ir_pub.py --alternate, USB 3)")
        self.alt.setChecked(ALT_DEFAULT)
        for w in (btn("vio", "Start VIO (flight)", self.do_start_vio), self.lidar, self.alt,
                  btn("viostop", "Stop VIO", self.do_stop_vio),
                  btn("rec", "Start flight log", self.do_rec_start), btn("recstop", "Stop flight log", self.do_rec_stop)):
            r2.addWidget(w)
        r3 = QtWidgets.QHBoxLayout()
        for w in (btn("copy", "Copy last recording (cable)", self.do_copy),
                  btn("fclog", "Download FC log (FC USB)", self.do_fclog),
                  btn("clear", "Clear map", self.map.clear)):
            r3.addWidget(w)
        self.rec_max = QtWidgets.QSpinBox()
        self.rec_max.setRange(30, 1800)
        self.rec_max.setValue(600)
        self.rec_max.setSuffix(" s max")
        r2.addWidget(self.rec_max)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.log.setFixedHeight(120)

        right = QtWidgets.QVBoxLayout()
        right.addLayout(grid)
        hr = QtWidgets.QHBoxLayout()
        hr.addWidget(self.verdict, 1)
        hr.addWidget(self.fc_chk)
        right.addLayout(hr)
        right.addWidget(self.table, 1)
        right.addLayout(r1)
        right.addLayout(r2)
        right.addLayout(r3)
        right.addWidget(self.log)
        root = QtWidgets.QHBoxLayout(self)
        root.addLayout(left, 5)
        root.addLayout(right, 5)

        # --- threads
        self.poller = Poller(self.link)
        self.poller.status.connect(self.on_status)
        self.poller.vio.connect(self.on_vio)
        self.poller.ir.connect(self.on_ir)
        self.poller.start()
        self.fpoll = FlightPoller(self.link)
        self.fpoll.flight.connect(self.on_flight)
        self.fpoll.start()
        self.vthread = Video(5600)
        self.vthread.frame.connect(self.on_frame)
        self.vthread.start()
        self.ir_t = 0.0
        self.irthread = Video(5601)
        self.irthread.frame.connect(self.on_ir_frame)
        self.irthread.start()
        self.last_frame_t = 0.0
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(500)
        self.msg("console log: %s" % self.slog.dir)
        self.update_buttons()

    # ---------- helpers
    def msg(self, text):
        self.log.appendPlainText(time.strftime("%H:%M:%S ") + text)

    def run_bg(self, name, fn, done=None):
        """fn() -> (ok, msg) in a thread; done(ok, msg) back on the GUI thread."""
        self.busy = True
        self.update_buttons()
        self.msg("%s ..." % name)

        def run():
            try:
                ok, m = fn()
            except Exception as e:  # noqa: BLE001
                ok, m = False, "%s: %s" % (type(e).__name__, e)
            self.slog.write("action", {"name": name, "ok": ok, "msg": m if isinstance(m, (str, dict, list)) else str(m)})
            self.done_sig.emit((name, ok, m, done))
        threading.Thread(target=run, daemon=True).start()

    def _done(self, arg):
        name, ok, m, done = arg
        self.busy = False
        if done:
            done(ok, m)
        else:
            self.msg("%s %s: %s" % (name, "OK" if ok else "FAILED", m))
        self.update_buttons()

    def confirm(self, title, text):
        return QtWidgets.QMessageBox.question(self, title, text) == QtWidgets.QMessageBox.Yes

    def rec(self):
        return (self.st or {}).get("rec") or {}

    def update_buttons(self):
        up = self.st is not None
        rec = self.rec()
        active = rec.get("active", False)
        running = up and self.st.get("vio_running")
        for k, b in self.b.items():
            b.setEnabled(not self.busy)
        if self.busy:
            return
        self.b["vio"].setEnabled(up and not active)
        self.b["viostop"].setEnabled(bool(running) and not active)
        self.b["rec"].setEnabled(bool(running) and not active)
        self.b["recstop"].setEnabled(active)
        self.b["copy"].setEnabled(self.copy_proc is None and bool(rec.get("last")))
        self.b["fclog"].setEnabled(os.path.exists(pf.FC_USB))
        self.b["motor"].setEnabled(os.path.exists(pf.FC_USB))

    # ---------- checks + fixes
    def do_checks(self):
        fc_on = self.fc_chk.isChecked()  # no FC USB here = over the Jetson (pf.fc_dds_checks)

        def fn():
            return True, pf.run_all(fc_on=fc_on, log=self.slog)
        self.run_bg("checks", fn, self.show_checks)

    def show_checks(self, ok, res):
        if not ok:
            self.msg("checks FAILED: %s" % res)
            return
        self.checks = res
        self.table.setRowCount(0)
        for c in res:
            r = self.table.rowCount()
            self.table.insertRow(r)
            it = QtWidgets.QTableWidgetItem(c["level"].upper())
            it.setForeground(QtGui.QColor(LEVEL_COL[c["level"]]))
            f = it.font()
            f.setBold(True)
            it.setFont(f)
            self.table.setItem(r, 0, it)
            self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(c["name"]))
            self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(c["detail"]))
            if c.get("fix") and c["fix"] in pf.FIXES:
                b = QtWidgets.QPushButton("Fix")
                b.setToolTip(pf.FIXES[c["fix"]][0])
                b.clicked.connect(lambda _=False, k=c["fix"]: self.do_fix(k))
                self.table.setCellWidget(r, 3, b)
        self.table.resizeRowsToContents()
        nf = sum(c["level"] == "fail" for c in res)
        nw = sum(c["level"] == "warn" for c in res)
        if nf:
            self.verdict.setText("NOT READY: %d FAIL, %d WARN" % (nf, nw))
            self.verdict.setStyleSheet("color:#e53935")
            say("Not ready. %d checks failed." % nf)
        else:
            self.verdict.setText("READY (%d WARN)" % nw if nw else "READY")
            self.verdict.setStyleSheet("color:#fb8c00" if nw else "color:#43a047")
            say("Ready." if not nw else "Ready, with %d warnings." % nw)
        self.verdict.setToolTip(time.strftime("checked %H:%M:%S"))
        self.msg("checks: %d FAIL, %d WARN, %d total" % (nf, nw, len(res)))

    def do_fix(self, key):
        title, fn = pf.FIXES[key]
        if key == "motortest":
            return self.do_motor_test()
        if key == "apply_profile":
            prof = pf.read_params_file(pf.PROFILE)
            if not self.confirm("Change FC parameters", "Dump all FC params to real/params/fc_backup, then set:\n\n%s\n\n"
                                "from %s. Drone disarmed, on the ground?" % (
                                    "\n".join("%s = %g" % kv for kv in prof.items()), os.path.basename(pf.PROFILE))):
                return
        self.run_bg(title, lambda: fn(log=self.slog))

    def do_motor_test(self):
        if not self.confirm("Motor test", "Each motor spins alone at 15 % for 2 s (motor 1, 2, 3, 4 = PX4 order).\n\n"
                            "PROPS OFF?  Battery connected, FC USB on this laptop, drone disarmed?"):
            return

        def fn():
            fc = pf.Fc()
            try:
                r = pf.motor_test(fc, self.slog.dir, say=lambda s: (say(s), self.say_sig.emit("spinning " + s)))
            finally:
                fc.close()
            return r["pass"], r["summary"]
        self.run_bg("motor test", fn, lambda ok, m: (self.msg("motor test %s: %s" % ("PASS" if ok else "FAIL", m)),
                                                     say("Motor test passed." if ok else "Motor test failed.")))

    def do_fclog(self):
        def fn():
            fc = pf.Fc()
            try:
                path, m = pf.fc_log_download(fc, progress=lambda s: self.say_sig.emit(s))
            finally:
                fc.close()
            return path is not None, (m + " -> " + os.path.relpath(path, REPO)) if path else m
        self.run_bg("FC log download", fn)

    # ---------- Jetson actions
    def do_start_vio(self):
        if self.st and self.st.get("vio_running") and not self.confirm(
                "Restart VIO", "VIO is running. Restart it in flight mode? (OpenVINS starts over: drone still on the ground)"):
            return
        o = {"mode": "flight", "lidar": self.lidar.isChecked(), "exposure": 0, "gain": 160, "depth": True,
             "alternate": self.alt.isChecked()}

        def fn():
            r = pf.http_post("/apply", o)
            return r.get("ok"), r.get("msg")
        self.map.clear()
        self.poller.reset_since = True
        say("Starting V I O. Keep the drone still.")
        self.run_bg("start VIO (flight)", fn)

    def do_stop_vio(self):
        if not self.confirm("Stop VIO", "Stop VIO? The FC loses VIO and obstacle data (CP_DIST > 0: no sideways moves)."):
            return
        self.run_bg("stop VIO", lambda: (lambda r: (r.get("ok"), r.get("msg")))(pf.http_post("/vio_stop", {})))

    def do_rec_start(self):
        self.run_bg("start flight log", lambda: (lambda r: (r.get("ok"), r.get("msg")))(
            pf.http_post("/rec_start", {"max_s": self.rec_max.value()})))

    def do_rec_stop(self):
        self.run_bg("stop flight log", lambda: (lambda r: (r.get("ok"), r.get("msg")))(pf.http_post("/rec_stop", {})))

    def do_copy(self):
        name = (self.rec().get("last") or {}).get("name")
        if not name:
            return
        os.makedirs(os.path.join(REPO, "data_bench"), exist_ok=True)
        self.msg("copying %s over the USB cable ..." % name)
        self.copy_proc = QtCore.QProcess(self)
        self.copy_proc.finished.connect(lambda code, _s: self._copied(name, code))
        self.copy_proc.start("rsync", ["-a", "-e", "ssh -o ConnectTimeout=5", "jetson:drone_ws/data/%s" % name,
                                       os.path.join(REPO, "data_bench") + "/"])
        self.update_buttons()

    def _copied(self, name, code):
        self.msg("copy %s: %s" % (name, "done -> data_bench/%s" % name if code == 0 else "FAILED (cable in?)"))
        self.slog.write("copy", {"name": name, "rc": code})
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
        L["link"].setText("%s, %.0f ms" % (self.link.name, (self.link.rtt or 0) * 1000))
        L["link"].setStyleSheet("color:#43a047" if self.link.name == "radio" else "color:#fb8c00")
        sy = st.get("sys") or {}
        L["jet"].setText("load %.1f, %s MB free, %.0f C, %s GB disk" % (
            sy.get("load", 0), sy.get("mem_mb"), sy.get("temp_c") or 0, sy.get("disk_free_gb")))
        rec = st.get("rec") or {}
        if rec.get("active"):
            L["rec"].setText("RECORDING %s  %.0f / %d s, %.2f GB" % (rec["name"], rec["elapsed"], rec["max_s"],
                                                                   rec.get("bytes", 0) / 1e9))
            L["rec"].setStyleSheet("color:#e53935")
        else:
            last = rec.get("last")
            L["rec"].setText("off" + ("  (last %s, %.0f s, %s)" % (last["name"], last["duration_s"], last["stop"]) if last else ""))
            L["rec"].setStyleSheet("")
        args = st.get("vio_args") or {}
        if not st.get("vio_running"):
            L["vio"].setText("not running: Start VIO (flight)")
            L["vio"].setStyleSheet("color:#e53935")
        else:
            inited = (st.get("cam") or {}).get("initialised")
            L["vio"].setText("%s mode, %s" % (args.get("mode", "bench"), "initialised" if inited else "initialising: keep still"))
            L["vio"].setStyleSheet("color:#43a047" if inited and args.get("mode") == "flight" else "color:#fb8c00")
        self.update_buttons()

    def on_vio(self, v):
        if not self.map.ekf and v.get("ok"):  # bench mode: OpenVINS path
            for p in v.get("path", []):
                self.map.segs[-1].append((p[1], p[2]))
            self.map.pos = v.get("pos")
            self.map.yaw = v.get("yaw") or 0.0
            self.map.update()

    def on_flight(self, fl):
        self.fl = fl
        L = self.lbl
        if not fl:
            return
        v = fl.get("vio_px4")
        if v and v["age"] < 2:
            q = v.get("q")
            ok = q is not None and q >= 50 and not v.get("waiting_fc")
            L["fc"].setText("%.1f Hz, lag %s ms, quality %s %s, session %s" % (
                v.get("rate_hz") or 0, v.get("lag_ms"), q, v.get("why") or "", v.get("session")))
            L["fc"].setStyleSheet("color:#43a047" if ok else "color:#fb8c00")
            if self.last_q_ok is not None and ok != self.last_q_ok and fl.get("running"):
                say("V I O good." if ok else "V I O lost.")
            self.last_q_ok = ok
            a = v.get("att_deg") or [0, 0, 0]
            e = v.get("ekf_pos")
            vel = v.get("ekf_vel") or [0, 0, 0]
            if e:
                L["ekf"].setText("N %+.2f E %+.2f D %+.2f m, %.2f m/s | roll %+.1f pitch %+.1f yaw %.0f" % (
                    e[0], e[1], e[2], math.hypot(vel[0], vel[1]), a[0], a[1], a[2]))
            self.map.add(e, v.get("vio_pos"))
            self.map.update()
        else:
            L["fc"].setText("no VIO -> FC state (%s)" % ("old" if v else "flight mode not running"))
            L["fc"].setStyleSheet("color:#e53935" if fl.get("running") else "")
        o = fl.get("obstacles")
        if o and o["age"] < 2:
            self.obs.bins = o["bins"]
            known = [b for b in o["bins"] if b < UNKNOWN]
            near = min(known) if known else None
            k = o["bins"].index(near) if near is not None else 0
            self.obs.note = "%.1f Hz" % o.get("rate_hz", 0)
            L["obs"].setText("%.1f Hz, lidar %s, depth %s, nearest %s" % (
                o.get("rate_hz", 0), "on" if o.get("lidar") else "OFF", "on" if o.get("depth") else "OFF",
                "%d cm at %d deg" % (near, k * o.get("inc_deg", 5)) if near is not None else "-"))
            L["obs"].setStyleSheet("color:#43a047" if o.get("rate_hz", 0) >= 8 else "color:#fb8c00")
            if o.get("depth_img"):
                try:
                    a = np.frombuffer(base64.b64decode(o["depth_img"]), np.uint8).reshape(o["depth_h"], o["depth_w"])
                    col = cv2.applyColorMap(255 - a, cv2.COLORMAP_JET)
                    col[a == 0] = 0
                    col = np.ascontiguousarray(col)
                    self.obs.depth = QtGui.QImage(col.data, col.shape[1], col.shape[0], 3 * col.shape[1],
                                                  QtGui.QImage.Format_BGR888).copy()
                except (ValueError, KeyError):
                    pass
        else:
            self.obs.bins = None
            self.obs.note = "no data"
            L["obs"].setText("no obstacle state")
            L["obs"].setStyleSheet("color:#e53935" if fl.get("running") else "")
        self.obs.update()
        now = time.time()
        if now - self.last_log_t >= 1.0:
            self.last_log_t = now
            slim = dict(fl)
            if slim.get("obstacles"):
                slim["obstacles"] = {k: v for k, v in slim["obstacles"].items() if k != "depth_img"}
            self.slog.write("flight", slim)

    def on_ir_frame(self, img):
        self.ir_t = time.time()
        self.poller.want_ir = False
        h, w = img.shape[:2]
        q = QtGui.QImage(img.data, w, h, 3 * w, QtGui.QImage.Format_BGR888)
        self.irimg.setPixmap(QtGui.QPixmap.fromImage(q).scaled(self.irimg.size(), QtCore.Qt.KeepAspectRatio))

    def on_ir(self, data):
        if time.time() - self.ir_t < 3:
            return
        img = QtGui.QImage.fromData(data)
        if not img.isNull():
            self.irimg.setPixmap(QtGui.QPixmap.fromImage(img).scaled(self.irimg.size(), QtCore.Qt.KeepAspectRatio))

    def on_frame(self, img):
        self.last_frame_t = time.time()
        h, w = img.shape[:2]
        q = QtGui.QImage(img.data, w, h, 3 * w, QtGui.QImage.Format_BGR888)
        self.video.setPixmap(QtGui.QPixmap.fromImage(q).scaled(self.video.size(), QtCore.Qt.KeepAspectRatio))

    def tick(self):
        self.poller.want_ir = time.time() - self.ir_t > 3
        s = wfb_local("video_rx")
        if s is None:
            t = "laptop link off: Start radio link"
        elif s["age"] > 3:
            t = "no stats for %.0f s" % s["age"]
        else:
            t = "rssi %s dBm, %d pkt/s, lost %d" % (s["rssi"], s["packets"], s["lost"])
        self.lbl["video"].setText(t + ("" if time.time() - self.last_frame_t < 2 else "  (no picture)"))
        self.update_buttons()

    def closeEvent(self, e):
        if self.rec().get("active") and not self.confirm(
                "Flight log", "A flight log is recording on the Jetson. Close anyway? (it stops at its max time)"):
            e.ignore()
            return
        self.slog.write("close", {})
        e.accept()
        os._exit(0)


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = Main()
    w.resize(1600, 950)
    w.show()
    os._exit(app.exec_())


if __name__ == "__main__":
    main()
