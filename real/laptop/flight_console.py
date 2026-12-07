#!/usr/bin/env python3
"""Drone Flight Console: pre-flight checks with fixes, VIO/lidar supervisor for flight, belly + IR
video, VIO/EKF map, obstacles + depth, live 5 Hz FC/Battery HUD, and logging, in one window.
Desktop icon "Drone Flight Console" (real/laptop/field_start.sh --flight: Jetson clock + link first), or:

    python3 real/laptop/flight_console.py

Order of a flight day (docs/flight-console.md):
  1 Run checks       laptop link (wfb radio or 5 GHz Hotspot), Jetson (scripts in sync, D430, USB-TTL to
                     the FC, services, disk), FC over its USB-C on this laptop (pre-arm, sensors, battery,
                     RC + kill switch, critical params, smooth_move profile, last motor test) or over DDS.
                     Each failed line that has a fix gets a button. Checks are real/laptop/preflight.py.
  2 Motor test       props OFF: each motor alone at 15 % for 2 s; it must draw current (log67's motor 1
                     drew none at full command). Once per day / after any crash.
  3 Start VIO        Jetson: vio_bench.sh --px4 --lidar --supervisor [--lidar-map <map>.npz]
                     (pos_supervisor.py / vio_px4.py -> EKF2, depth + lidar -> obstacle_px4.py -> collision
                     prevention). Keep the drone still until "initialised". Battery, FC state / RC, VIO -> FC,
                     EKF, and Obstacles auto-update live at 5 Hz over persistent HTTP/1.1 Keep-Alive (and
                     refresh live check-table rows in-place without resetting static USB parameter checks).
  4 Start flight log ros2 bag on the Jetson (bench_ctl.py FLIGHT_TOPICS, max 600 s). The console also writes
                     data_bench/flight_sessions/<time>/console.jsonl (checks, actions, 1 Hz VIO/EKF/FC/obstacle
                     state), which survives a Jetson that dies in a crash as long as the link was up.
  5 After landing    Stop flight log, Copy last recording (cable), Download FC log (FC USB on this laptop).
The FC is never armed or changed from here except by the Fix / Motor test buttons, each after a
confirmation; parameter fixes dump a backup to real/params/fc_backup first.
"""
import base64
import html
import math
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preflight as pf  # noqa: E402
from bench_gui import BELLY_PORT, IR_PORT, IrPoller, Link, PathView, Poller, Video, lab, say, wfb_local  # noqa: E402

REPO = pf.REPO
LEVEL_COL = {"ok": "#43a047", "warn": "#fb8c00", "fail": "#e53935", "info": "#0288d1"}
UNKNOWN = 65535
ALT_DEFAULT = pf.VIO_ALTERNATE  # "dots" checkbox; preflight.py's "Start VIO" fix uses the same (docs/flight-console.md)
DEFAULT_LIDAR_MAP = "hall_flight_map_20261205_r11.npz"


def _pill(text, bg, fg="#ffffff", bold=True):
    wt = "font-weight:bold;" if bold else ""
    return '<span style="background-color:%s;color:%s;%s">&nbsp;%s&nbsp;</span>' % (
        bg, fg, wt, html.escape(str(text))
    )


def wfb_sup_running(pid_path="/run/wfb-gs/supervisor.pid"):
    """True when the local wfb-ng ground-station supervisor is running."""
    try:
        pid = int(open(pid_path).read().strip())
        return pid > 0 and os.path.exists("/proc/%d" % pid)
    except (OSError, ValueError):
        return False


def wifi_ap_active(conn_name="DroneLink5G", ifname="wlp1s0"):
    """True when NetworkManager reports `conn_name` activated on `ifname`."""
    try:
        p = subprocess.run(
            ["nmcli", "-t", "-f", "NAME,DEVICE,STATE", "connection", "show", "--active"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=4,
        )
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                parts = line.strip().split(":")
                if len(parts) >= 3 and parts[0] == conn_name and parts[1] == ifname and parts[2] == "activated":
                    return True
    except (OSError, subprocess.SubprocessError):
        pass
    return False


class FlightPoller(QtCore.QThread):
    """5 Hz (0.20 s) low-latency /flight poller over Link's thread-local HTTP/1.1 Keep-Alive socket."""
    flight = QtCore.pyqtSignal(object)

    def __init__(self, link):
        super().__init__()
        self.link = link

    def run(self):
        while True:
            t0 = time.monotonic()
            self.flight.emit(self.link.get("/flight", timeout=1.2) if self.link.base else None)
            dt = time.monotonic() - t0
            if dt < 0.20:
                time.sleep(0.20 - dt)


class FlightMap(PathView):
    """EKF track (what the FC flies on, orange dot / blue line) and aligned VIO/supervisor ref (grey),
    NED shown as x = east, y = north. Falls back to OpenVINS path (bench mode) when no /flight state."""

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
        fn = g.font()
        fn.setPointSize(max(8, fn.pointSize() - 1))
        g.setFont(fn)
        g.setPen(QtGui.QColor("#9aa4b2"))
        g.drawText(8, 16, "EKF (orange/blue)  VIO/lidar (grey)  E/N")


class ObstacleView(QtWidgets.QWidget):
    """The 72 x 5 deg bins PX4 gets (forward up, clockwise), CP_DIST ring, plus the depth preview."""

    def __init__(self):
        super().__init__()
        self.bins = None
        self.cp = 0.7
        self.rmax = 4.0
        self.depth = None
        self.note = "no obstacle data"
        self.setMinimumSize(280, 260)

    def paintEvent(self, _):
        g = QtGui.QPainter(self)
        g.setRenderHint(QtGui.QPainter.Antialiasing)
        W, H = self.width(), self.height()
        g.fillRect(0, 0, W, H, QtGui.QColor("#15181d"))
        fn = g.font()
        fn.setPointSize(max(8, fn.pointSize() - 1))
        g.setFont(fn)
        dh = 0
        if self.depth is not None:
            img = self.depth
            dh = min(H // 3, int(W * img.height() / max(img.width(), 1)))
            dw = int(dh * img.width() / max(img.height(), 1))
            g.drawImage(QtCore.QRect(8, H - dh - 4, dw, dh), img)
            g.setPen(QtGui.QColor("#9aa4b2"))
            g.drawText(14 + dw, H - dh // 2 + 4, "D430 depth (80x60)")
        cx, cy = W / 2.0, (H - dh) / 2.0 + 6
        R = max(20.0, min(W, H - dh) / 2.0 - 18)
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
        g.setPen(QtCore.Qt.NoPen)
        g.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(cx, cy - 10), QtCore.QPointF(cx - 6, cy + 6),
                                       QtCore.QPointF(cx + 6, cy + 6)]))
        g.setPen(QtGui.QColor("#9aa4b2"))
        g.drawText(8, 16, "PX4 obstacles (1 m rings, CP_DIST)  %s" % self.note)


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
        self._maps_seen = None
        self._map_user_picked = False

        # --- views
        self.video = QtWidgets.QLabel("belly camera (:5600): waiting for RTP H.264 stream...")
        self.video.setAlignment(QtCore.Qt.AlignCenter)
        self.video.setMinimumSize(480, 270)
        self.video.setStyleSheet("background:#000;color:#aaa")
        self.irimg = QtWidgets.QLabel("IR (:5601)")
        self.irimg.setAlignment(QtCore.Qt.AlignCenter)
        self.irimg.setFixedSize(240, 180)
        self.irimg.setStyleSheet("background:#000;color:#aaa")
        self.ir_cap = QtWidgets.QLabel("left IR (:5601)")
        self.ir_cap.setAlignment(QtCore.Qt.AlignCenter)
        self.ir_cap.setStyleSheet("color:#666;font-size:11px")
        ir_box = QtWidgets.QVBoxLayout()
        ir_box.setSpacing(2)
        ir_box.addWidget(self.irimg, 0, QtCore.Qt.AlignTop)
        ir_box.addWidget(self.ir_cap)
        ir_box.addStretch(1)

        self.map = FlightMap()
        self.obs = ObstacleView()
        views = QtWidgets.QHBoxLayout()
        views.addWidget(self.map, 1)
        views.addWidget(self.obs, 1)
        left = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.video, 3)
        top.addLayout(ir_box, 0)
        left.addLayout(top, 4)
        left.addLayout(views, 5)

        # --- live 5 Hz status HUD
        self.lbl = {}
        grid = QtWidgets.QGridLayout()
        grid.setVerticalSpacing(4)
        grid.setHorizontalSpacing(8)
        rows = [
            ("link", "Control link"),
            ("video", "Belly / IR video"),
            ("jet", "Jetson"),
            ("bat", "Battery"),
            ("fc_state", "FC state / RC"),
            ("vio", "OpenVINS"),
            ("fc", "VIO -> FC"),
            ("ekf", "EKF / attitude"),
            ("obs", "Obstacles"),
            ("rec", "Flight log"),
            ("sess", "Console log"),
        ]
        for i, (k, t) in enumerate(rows):
            grid.addWidget(lab(t + ":"), i, 0)
            self.lbl[k] = lab("-", bold=k in ("bat", "fc_state", "fc", "rec"))
            self.lbl[k].setWordWrap(True)
            grid.addWidget(self.lbl[k], i, 1)
        self.lbl["fc_state"].setTextFormat(QtCore.Qt.RichText)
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
        f.setPointSize(f.pointSize() + 4)
        f.setBold(True)
        self.verdict.setFont(f)
        self.fc_chk = QtWidgets.QCheckBox("include FC (USB-C here, else over Jetson DDS)")
        self.fc_chk.setChecked(True)

        # --- buttons & selectors
        self.b = {}

        def btn(key, text, fn, tip=""):
            b = QtWidgets.QPushButton(text)
            b.setMinimumHeight(34)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            self.b[key] = b
            return b

        r1 = QtWidgets.QHBoxLayout()
        for w in (
            btn("checks", "Run checks", self.do_checks, "laptop + Jetson + FC, ~15 s"),
            btn("link", "Start radio link", lambda: self.do_fix("wfb_gs"), "sudo real/laptop/wfb_gs.sh start"),
            btn("wifi_ap", "5 GHz Hotspot", lambda: self.do_fix("wifi_ap"),
                "Start direct 5 GHz laptop AP (DroneLink5G, 10.42.0.1/24) + Wi-Fi power-save off"),
            btn("sync", "Sync Jetson scripts", lambda: self.do_fix("sync"),
                "real/jetson/sync.sh + restart bench_ctl"),
            btn("motor", "Motor test (props OFF)", self.do_motor_test),
        ):
            r1.addWidget(w)

        r2 = QtWidgets.QHBoxLayout()
        self.lidar = QtWidgets.QCheckBox("lidar")
        self.lidar.setChecked(True)
        self.alt = QtWidgets.QCheckBox("dots")
        self.alt.setToolTip("D430 at 30 fps with the projector on every other frame: active depth (15 Hz) from the "
                            "dotted frames, VIO keeps the clean ones (rs_ir_pub.py --alternate, USB 3)")
        self.alt.setChecked(ALT_DEFAULT)
        self.sup = QtWidgets.QCheckBox("sup")
        self.sup.setToolTip("Use pos_supervisor.py (8 Hz rate-limited lidar > VIO, no EV resets) instead of legacy vio_px4.py")
        self.sup.setChecked(True)
        self.lidar_map_lbl = QtWidgets.QLabel("Map:")
        self.lidar_map = QtWidgets.QComboBox()
        self.lidar_map.setMinimumWidth(185)
        self.lidar_map.setToolTip("2D lidar GridMap (.npz in ~/drone_ws/data on the Jetson) for scan-to-map localisation")
        self.lidar_map.addItem("none")
        self.lidar_map.activated.connect(self._on_map_activated)
        self.lidar.toggled.connect(self.lidar_map.setEnabled)
        for w in (
            btn("vio", "Start VIO (flight)", self.do_start_vio),
            self.lidar, self.alt, self.sup,
            self.lidar_map_lbl, self.lidar_map,
            btn("viostop", "Stop VIO", self.do_stop_vio),
        ):
            r2.addWidget(w, 1 if w is self.lidar_map else 0)

        r3 = QtWidgets.QHBoxLayout()
        self.rec_max = QtWidgets.QSpinBox()
        self.rec_max.setRange(30, 1800)
        self.rec_max.setValue(600)
        self.rec_max.setSuffix(" s max")
        self.rec_ir = QtWidgets.QCheckBox("+IR")
        self.rec_ir.setToolTip("Also record 9.2 MB/s raw stereo IR images (OFF by default: caused 37 s SD flush stalls "
                               "on obstacle_distance in log85; lightweight log keeps IMU, exposure, VIO, EKF, obstacles, /scan)")
        self.rec_ir.setChecked(False)
        for w in (
            btn("rec", "Start flight log", self.do_rec_start),
            btn("recstop", "Stop flight log", self.do_rec_stop),
            self.rec_max,
            self.rec_ir,
            btn("copy", "Copy rec (cable)", self.do_copy, "rsync newest rec_* from Jetson over USB cable"),
            btn("fclog", "FC log (USB)", self.do_fclog, "Download newest ULog over FC USB-C"),
            btn("clear", "Clear map", self.map.clear),
        ):
            r3.addWidget(w)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.log.setFixedHeight(100)

        right = QtWidgets.QVBoxLayout()
        right.setSpacing(6)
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
        self.vthread = Video(BELLY_PORT)
        self.vthread.frame.connect(self.on_frame)
        self.vthread.start()
        self.ir_t = 0.0
        self.ir_http_t = 0.0
        self.irthread = Video(IR_PORT)
        self.irthread.frame.connect(self.on_ir_frame)
        self.irthread.start()
        self.poller = Poller(self.link)
        self.poller.status.connect(self.on_status)
        self.poller.vio.connect(self.on_vio)
        self.poller.start()
        self.irpoller = IrPoller(self.link, self.irthread)
        self.irpoller.ir.connect(self.on_ir)
        self.irpoller.start()
        self.fpoll = FlightPoller(self.link)
        self.fpoll.flight.connect(self.on_flight)
        self.fpoll.start()
        self.last_frame_t = 0.0
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(200)
        self.msg("console log: %s" % self.slog.dir)
        self._ensure_default_link()
        self.update_buttons()

    # ---------- helpers
    def _ensure_default_link(self):
        """Auto-start DroneLink5G 5 GHz AP in a daemon thread if neither wfb nor DroneLink5G is active."""
        if os.environ.get("FLIGHT_NO_AUTO_AP") == "1" or wfb_sup_running():
            return
        ap_script = os.path.join(REPO, "real", "laptop", "wifi_ap.sh")

        def _worker():
            if wfb_sup_running() or wifi_ap_active():
                return
            if not os.path.isfile(ap_script):
                self.say_sig.emit("5 GHz Hotspot auto-start skipped: real/laptop/wifi_ap.sh not found")
                return
            self.say_sig.emit("wfb radio off & DroneLink5G inactive: starting 5 GHz Hotspot ...")
            try:
                p = subprocess.run(
                    ["bash", ap_script, "start"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=35,
                )
                lines = [ln.strip() for ln in (p.stdout or "").splitlines() if ln.strip()]
                summary = lines[-1] if lines else ("rc=%d" % p.returncode)
                ok = p.returncode == 0
                self.slog.write("auto_wifi_ap", {"ok": ok, "rc": p.returncode, "msg": summary})
                self.say_sig.emit("5 GHz Hotspot %s: %s" % (
                    "ready" if ok else "failed (click 5 GHz Hotspot for sudo)", summary))
            except Exception as e:  # noqa: BLE001
                self.slog.write("auto_wifi_ap", {"ok": False, "msg": str(e)})
                self.say_sig.emit("5 GHz Hotspot auto-start error: %s" % e)

        threading.Thread(target=_worker, daemon=True).start()
    def _on_map_activated(self, _idx):
        self._map_user_picked = True

    def _sync_lidar_maps(self, st):
        maps = [str(m).strip() for m in (st.get("lidar_maps") or []) if str(m).strip()]
        active_map = str((st.get("vio_args") or {}).get("lidar_map") or "").strip()
        if active_map and active_map not in maps and active_map != "none":
            maps.append(active_map)
        items = ["none"] + [m for m in maps if m != "none"]
        if items != self._maps_seen:
            cur = self.lidar_map.currentText()
            self._maps_seen = list(items)
            self.lidar_map.blockSignals(True)
            self.lidar_map.clear()
            self.lidar_map.addItems(items)
            if self._map_user_picked and cur in items:
                pick = cur
            elif st.get("vio_running") and active_map and active_map in items:
                pick = active_map
            elif DEFAULT_LIDAR_MAP in items:
                pick = DEFAULT_LIDAR_MAP
            else:
                pick = "none"
            self.lidar_map.setCurrentIndex(items.index(pick))
            self.lidar_map.blockSignals(False)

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

    def _update_verdict_banner(self, speak=False):
        nf = sum(c["level"] == "fail" for c in self.checks)
        nw = sum(c["level"] == "warn" for c in self.checks)
        if nf:
            self.verdict.setText("NOT READY: %d FAIL, %d WARN" % (nf, nw))
            self.verdict.setStyleSheet("color:#e53935")
            if speak:
                say("Not ready. %d checks failed." % nf)
        else:
            self.verdict.setText("READY (%d WARN)" % nw if nw else "READY")
            self.verdict.setStyleSheet("color:#fb8c00" if nw else "color:#43a047")
            if speak:
                say("Ready." if not nw else "Ready, with %d warnings." % nw)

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
        self._update_verdict_banner(speak=True)
        self.verdict.setToolTip(time.strftime("checked %H:%M:%S"))
        nf = sum(c["level"] == "fail" for c in res)
        nw = sum(c["level"] == "warn" for c in res)
        self.msg("checks: %d FAIL, %d WARN, %d total" % (nf, nw, len(res)))
        if self.fl:
            self._refresh_live_table(self.fl)

    def do_fix(self, key):
        if key == "motortest":
            return self.do_motor_test()
        if key in pf.FIXES:
            title, fn = pf.FIXES[key]
        elif key == "wifi_ap":
            ap_sh = os.path.join(REPO, "real/laptop/wifi_ap.sh")
            title = "Start 5 GHz laptop hotspot DroneLink5G"
            fn = lambda log=None: pf.in_terminal(
                "%s start || sudo %s start" % (ap_sh, ap_sh), "5 GHz Hotspot"
            )
        else:
            self.msg("unknown fix: %s" % key)
            return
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
        sel_map = self.lidar_map.currentText().strip()
        lmap = "" if (not self.lidar.isChecked() or sel_map in ("", "none")) else sel_map
        o = {
            "mode": "flight",
            "lidar": self.lidar.isChecked(),
            "exposure": 0,
            "gain": 160,
            "depth": True,
            "alternate": self.alt.isChecked(),
            "supervisor": self.sup.isChecked(),
            "lidar_map": lmap,
        }

        def fn():
            r = self.link.post("/apply", o) if self.link.base else pf.http_post("/apply", o)
            return r.get("ok"), r.get("msg")
        self.map.clear()
        self.poller.reset_since = True
        say("Starting V I O. Keep the drone still.")
        self.run_bg("start VIO (flight)", fn)

    def do_stop_vio(self):
        if not self.confirm("Stop VIO", "Stop VIO? The FC loses VIO and obstacle data (CP_DIST > 0: no sideways moves)."):
            return
        self.run_bg("stop VIO", lambda: (lambda r: (r.get("ok"), r.get("msg")))(
            self.link.post("/vio_stop", {}) if self.link.base else pf.http_post("/vio_stop", {})))

    def do_rec_start(self):
        req = {"max_s": self.rec_max.value(), "images": self.rec_ir.isChecked()}
        self.run_bg("start flight log", lambda: (lambda r: (r.get("ok"), r.get("msg")))(
            self.link.post("/rec_start", req) if self.link.base else pf.http_post("/rec_start", req)))

    def do_rec_stop(self):
        self.run_bg("stop flight log", lambda: (lambda r: (r.get("ok"), r.get("msg")))(
            self.link.post("/rec_stop", {}) if self.link.base else pf.http_post("/rec_stop", {})))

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

    # ---------- live HUD + in-place check-table updates
    def _update_fc_hud(self, v, running):
        L = self.lbl
        fc = (v or {}).get("fc") or {}
        v_fresh = bool(v and v.get("age", 99) < 3.5)

        # 1. Battery row
        bat = fc.get("battery") if v_fresh else None
        if bat and bat.get("age", 99) < 5.0 and bat.get("connected") and (bat.get("voltage_v") or 0) > 1.0:
            vv = float(bat["voltage_v"])
            cells = max(1, int(bat.get("cell_count") or 4))
            per = vv / cells
            cur = bat.get("current_a")
            cur_s = "%.2f A" % cur if cur is not None and cur >= 0 else "- A"
            rem = bat.get("remaining")
            if rem is not None and rem >= 0:
                pct = rem if rem > 1.05 else rem * 100.0
                rem_s = ", %.0f %%" % pct
            else:
                rem_s = ""
            L["bat"].setText("%.2f V = %.2f V/cell (%dS), %s%s" % (vv, per, cells, cur_s, rem_s))
            L["bat"].setStyleSheet("color:#43a047" if per >= 3.85 else ("color:#fb8c00" if per >= 3.70 else "color:#e53935"))
        elif v_fresh and fc:
            L["bat"].setText("no battery voltage (flight battery disconnected?)")
            L["bat"].setStyleSheet("color:#e53935")
        else:
            L["bat"].setText("waiting for FC DDS telemetry" if running else "-")
            L["bat"].setStyleSheet("color:#fb8c00" if running else "")

        # 2. FC state / RC row (rich HTML badges)
        st_fc = fc.get("status") if v_fresh else None
        ekf = (fc.get("ekf") or {}) if v_fresh else {}
        rng = (fc.get("rng") or {}) if v_fresh else {}
        rc = fc.get("rc") if v_fresh else None
        if st_fc and st_fc.get("age", 99) <= 3.5:
            armed = st_fc.get("arming_state") == 2
            arm_b = _pill("ARMED", "#d32f2f") if armed else _pill("DISARMED", "#2e7d32")
            nav = st_fc.get("nav_state")
            mode_nm = pf.NAV_STATES.get(nav, "mode %s" % nav)
            mode_b = _pill(mode_nm, "#1565c0" if nav == 2 else "#ef6c00")

            db = rng.get("dist_bottom")
            rng_ok = (db is not None and math.isfinite(db) and rng.get("dist_bottom_valid")
                      and not ekf.get("cs_rng_fault") and not ekf.get("cs_rng_stuck"))
            if db is not None and math.isfinite(db):
                cm = int(round(float(db) * 100.0))
                rng_b = ('<b style="color:%s">PB04&nbsp;%d&nbsp;cm%s</b>'
                         % ("#2e7d32" if rng_ok else "#ef6c00", cm, "" if rng_ok else "!"))
            else:
                rng_b = '<b style="color:#d32f2f">PB04&nbsp;--</b>'

            f_badges = [
                _pill("flow", "#2e7d32") if ekf.get("cs_opt_flow") else _pill("flow:off", "#546e7a", "#eceff1", False),
                _pill("EV pos", "#2e7d32") if ekf.get("cs_ev_pos") else _pill("EV pos:off", "#ef6c00"),
                _pill("EV yaw", "#2e7d32") if ekf.get("cs_ev_yaw") else _pill("EV yaw:off", "#ef6c00"),
            ]
            if ekf.get("cs_ev_vel"):
                f_badges.append(_pill("EV vel!", "#d32f2f"))
            src = v.get("source")
            if src is not None:
                src_col = {"lidar": "#00695c", "lidar_r2": "#0277bd", "vio": "#2e7d32",
                           "holdover": "#ef6c00"}.get(src, "#c62828")
                f_badges.append(_pill(src, src_col))
                if v.get("hover_hold"):
                    f_badges.append(_pill("hover_hold", "#00838f"))

            rc_ok = bool(rc and rc.get("age", 99) <= 1.5 and rc.get("valid"))
            if rc_ok:
                rc_b = '<b style="color:#2e7d32">RC&nbsp;OK</b>&nbsp;(thr&nbsp;%+.2f)' % (rc.get("throttle") or 0.0)
            else:
                rc_b = _pill("RC LOST", "#d32f2f")

            L["fc_state"].setText("%s %s %s %s %s" % (
                arm_b, mode_b, rng_b, " ".join(f_badges), rc_b))
            L["fc_state"].setStyleSheet("")
        elif v_fresh:
            L["fc_state"].setText(_pill("NO FC DDS", "#d32f2f") + " waiting for vehicle_status on TEL1")
        else:
            L["fc_state"].setText(html.escape("waiting for VIO / DDS" if running else "-"))

    def _refresh_live_table(self, fl):
        """Update live telemetry check rows in-place without resetting static USB parameter check rows."""
        if not self.checks or self.table.rowCount() == 0 or not fl:
            return
        updates = {}
        v = fl.get("vio_px4")
        v_ok = bool(v and v.get("age", 99) < 2.0)
        if v_ok:
            lvl, why = "ok", []
            if v.get("waiting_fc"):
                lvl, why = "fail", ["waiting for PX4 vehicle_attitude"]
            min_rate = 5.0 if v.get("source") is not None else 8.0
            rate = v.get("rate_hz") or 0
            if rate < min_rate:
                lvl = "fail" if lvl == "fail" or rate < 4 else "warn"
                why.append("rate %.1f Hz (< %.0f)" % (rate, min_rate))
            if v.get("lag_ms") is not None and v["lag_ms"] > 150:
                lvl = "fail" if v["lag_ms"] > 200 else ("warn" if lvl == "ok" else lvl)
                why.append("lag %d ms (EKF2_DELAY_MAX 200)" % v["lag_ms"])
            q = v.get("q")
            if q is None or q < 50:
                lvl = "warn" if lvl == "ok" else lvl
                why.append("quality %s %s (EKF ignores < 50)" % (q, v.get("why", "")))
            src_s = (" [%s%s]" % (v["source"], " hover_hold" if v.get("hover_hold") else "")) if v.get("source") else ""
            det = "%.1f Hz, lag %s ms, q %s%s, session %s%s" % (
                rate, v.get("lag_ms"), q, src_s, v.get("session"), ("; " + "; ".join(why)) if why else "")
            updates["VIO -> FC"] = (lvl, det)
            updates["VIO -> FC (vio_px4)"] = (lvl, det)
            if v.get("ekf_pos") and v.get("vio_pos"):
                d = math.hypot(v["ekf_pos"][0] - v["vio_pos"][0], v["ekf_pos"][1] - v["vio_pos"][1])
                if q is not None and q >= 50:
                    updates["EKF vs VIO position"] = ("ok" if d < 0.3 else ("warn" if d < 1.0 else "fail"),
                                                      "%.2f m apart" % d)
                else:
                    updates["EKF vs VIO position"] = ("warn" if d >= 0.3 else "ok",
                                                      "%.2f m apart, VIO not fused (q %s)" % (d, q))
            if v.get("att_deg"):
                att = v["att_deg"]
                updates["Level on the ground"] = ("ok" if max(abs(att[0]), abs(att[1])) < 5 else "warn",
                                                  "roll %+.1f, pitch %+.1f deg" % (att[0], att[1]))
        elif fl.get("running"):
            det = "no state (%s)" % ("missing" if not v else "%.1f s old" % v["age"])
            updates["VIO -> FC"] = ("fail", det)
            updates["VIO -> FC (vio_px4)"] = ("fail", det)

        o = fl.get("obstacles")
        if o and o.get("age", 99) < 2.0:
            r = o.get("rate_hz", 0)
            lvl = "ok" if r >= 6 else ("warn" if r >= 3 else "fail")
            args_v = fl.get("vio_args") or {}
            if not o.get("depth") or (args_v.get("lidar", True) and not o.get("lidar")):
                lvl = "warn" if lvl == "ok" else lvl
            if o.get("depth_hz") is not None and o["depth_hz"] < 3:
                lvl = "warn" if lvl == "ok" else lvl
            known = [b for b in o.get("bins", []) if b < UNKNOWN]
            near = min(known) if known else None
            updates["Obstacles -> FC"] = (
                lvl,
                "%.1f Hz (lidar %s Hz, depth %s Hz), nearest %s" % (
                    r, o.get("lidar_hz", "on" if o.get("lidar") else "OFF"),
                    o.get("depth_hz", "on" if o.get("depth") else "OFF"),
                    "%d cm" % near if near is not None else "-"),
            )
        elif fl.get("running"):
            updates["Obstacles -> FC"] = ("fail", "no state: with CP_DIST > 0 PX4 will not move sideways without it")

        fc = (v or {}).get("fc") or {}
        if v and v.get("age", 99) < 5.0 and fc:
            st_fc = fc.get("status")
            if st_fc and st_fc.get("age", 99) <= 3.0:
                updates["FC link (DDS via the Jetson)"] = (
                    "ok",
                    "vehicle_status %.1f s old%s" % (
                        st_fc["age"], ", FC USB connected (CBRK_USB_CHK)" if st_fc.get("usb_connected") else ""),
                )
                armed = st_fc.get("arming_state") == 2
                updates["FC disarmed"] = ("fail" if armed else "ok", "armed!" if armed else "disarmed")
                nav = st_fc.get("nav_state")
                updates["Flight mode"] = ("ok" if nav == 2 else "warn", "%s%s" % (
                    pf.NAV_STATES.get(nav, str(nav)), "" if nav == 2 else " (take off in Position)"))
            bat = fc.get("battery")
            if bat is not None:
                if bat.get("age", 99) > 5.0 or not bat.get("connected") or not bat.get("voltage_v"):
                    updates["Battery"] = ("fail", "no battery voltage (flight battery not connected?)")
                else:
                    cells = max(1, int(bat.get("cell_count") or 4))
                    per = bat["voltage_v"] / cells
                    lvl = "ok" if per >= 3.85 else ("warn" if per >= 3.7 else "fail")
                    rem = bat.get("remaining")
                    pct_s = (", %.0f %%" % (rem if rem > 1.05 else rem * 100.0)) if (rem is not None and rem >= 0) else ""
                    updates["Battery"] = (lvl, "%.2f V = %.2f V/cell (%dS), %.2f A%s" % (
                        bat["voltage_v"], per, cells, bat.get("current_a") or float("nan"), pct_s))
            rng = fc.get("rng")
            ekf = fc.get("ekf") or {}
            if rng:
                db = rng.get("dist_bottom")
                ok_r = (bool(rng.get("dist_bottom_valid")) and ekf.get("cs_rng_hgt", True) is not False
                        and not ekf.get("cs_rng_fault") and not ekf.get("cs_rng_stuck"))
                cm_s = "%d cm (%.2f m)" % (int(round(db * 100)), db) if (db is not None and math.isfinite(db)) else "nan"
                updates["Rangefinder (PB04)"] = (
                    "ok" if ok_r else "warn",
                    "EKF distance to ground %s, %s%s" % (
                        cm_s, "valid" if rng.get("dist_bottom_valid") else "NOT valid",
                        ", fault" if ekf.get("cs_rng_fault") or ekf.get("cs_rng_stuck") else ""),
                )
            if ekf:
                faults = [n for n in ("cs_baro_fault", "cs_rng_fault", "cs_rng_stuck",
                                      "fs_bad_acc_vertical", "fs_bad_acc_clipping") if ekf.get(n)]
                aid = [n for n, k in (("VIO pos", "cs_ev_pos"), ("VIO yaw", "cs_ev_yaw"), ("VIO vel", "cs_ev_vel"),
                                      ("flow", "cs_opt_flow"), ("range hgt", "cs_rng_hgt"), ("baro hgt", "cs_baro_hgt"))
                       if ekf.get(k)]
                if v.get("source") and v["source"] != "none":
                    aid.append("sup:" + v["source"] + ("+hover" if v.get("hover_hold") else ""))
                tilt, yaw = ekf.get("cs_tilt_align"), ekf.get("cs_yaw_align")
                lvl = "fail" if faults or not tilt else ("ok" if ekf.get("cs_ev_pos") and yaw else "warn")
                updates["EKF2 solution"] = (
                    lvl,
                    "%s; fusing %s%s" % (
                        "tilt + yaw aligned" if tilt and yaw else (
                            "tilt NOT aligned" if not tilt else "yaw not aligned (waits for VIO yaw)"),
                        ", ".join(aid) or "nothing",
                        ("; faults " + ", ".join(faults)) if faults else (
                            "" if ekf.get("cs_ev_pos") else " (no VIO position yet: OpenVINS initialised? quality >= 50?)")),
                )
            rc = fc.get("rc")
            if rc is not None:
                if rc.get("age", 99) > 1.5 or not rc.get("valid"):
                    updates["RC link"] = ("fail", "no manual_control_setpoint for %.1f s: transmitter on?" % rc["age"])
                else:
                    updates["RC link"] = ("ok", "sticks arriving (source %s), throttle %+.2f" % (
                        rc.get("data_source"), rc.get("throttle") or 0))

        if not updates:
            return
        lvl_changed = False
        nrows = min(len(self.checks), self.table.rowCount())
        for r in range(nrows):
            nm = self.checks[r]["name"]
            upd = updates.get(nm)
            if upd is None and nm.startswith("VIO -> FC"):
                upd = updates.get("VIO -> FC")
            if upd is None:
                continue
            lvl, det = upd
            if self.checks[r]["level"] != lvl:
                self.checks[r]["level"] = lvl
                it0 = self.table.item(r, 0)
                if it0 is not None:
                    it0.setText(lvl.upper())
                    it0.setForeground(QtGui.QColor(LEVEL_COL[lvl]))
                lvl_changed = True
            if self.checks[r]["detail"] != det:
                self.checks[r]["detail"] = det
                it2 = self.table.item(r, 2)
                if it2 is not None:
                    it2.setText(det)
                self.table.resizeRowToContents(r)
        if lvl_changed:
            self._update_verdict_banner(speak=False)

    # ---------- updates
    def on_status(self, st):
        self.st = st
        L = self.lbl
        if st is None:
            L["link"].setText("Jetson not reachable (radio 10.5.0.2 / cable 192.168.55.1 / 5G AP / Wi-Fi)")
            L["link"].setStyleSheet("color:#e53935")
            self.update_buttons()
            return
        self._sync_lidar_maps(st)
        L["link"].setText("%s, %.0f ms" % (self.link.name, (self.link.rtt or 0) * 1000))
        L["link"].setStyleSheet("color:#43a047" if self.link.name in ("radio", "wifi_ap", "cable") else "color:#fb8c00")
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
            m_tag = (", map %s" % args["lidar_map"]) if args.get("lidar_map") else ""
            sup_tag = ", sup" if args.get("supervisor") else ""
            L["vio"].setText("%s%s%s, %s" % (args.get("mode", "bench"), sup_tag, m_tag,
                                             "initialised" if inited else "initialising: keep still"))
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
        running = bool(fl.get("running"))
        self._update_fc_hud(v, running)

        if v and v.get("age", 99) < 2:
            q = v.get("q")
            ok = q is not None and q >= 50 and not v.get("waiting_fc")
            if v.get("source") is not None:
                src_desc = "%s%s" % (v["source"], " hover_hold" if v.get("hover_hold") else "")
                std_s = ", std %.2f m" % v["pos_std"] if v.get("pos_std") is not None else ""
                lid_s = (", r%s inl %.2f" % (v["lidar_rank"], v["lidar_inl"])) if v.get("lidar_rank") is not None else ""
                L["fc"].setText("%.1f Hz, lag %s ms, q %s (%s%s%s), session %s" % (
                    v.get("rate_hz") or 0, v.get("lag_ms"), q, src_desc, std_s, lid_s, v.get("session")))
            else:
                L["fc"].setText("%.1f Hz, lag %s ms, quality %s %s, session %s" % (
                    v.get("rate_hz") or 0, v.get("lag_ms"), q, v.get("why") or "", v.get("session")))
            L["fc"].setStyleSheet("color:#43a047" if ok else "color:#fb8c00")
            if self.last_q_ok is not None and ok != self.last_q_ok and running:
                say("V I O good." if ok else "V I O lost.")
            self.last_q_ok = ok
            a = v.get("att_deg") or [0, 0, 0]
            e = v.get("ekf_pos")
            vel = v.get("ekf_vel") or [0, 0, 0]
            if e:
                L["ekf"].setText("N %+.2f E %+.2f D %+.2f m, %.2f m/s | roll %+.1f pitch %+.1f yaw %.0f deg" % (
                    e[0], e[1], e[2], math.hypot(vel[0], vel[1]), a[0], a[1], a[2]))
            self.map.add(e, v.get("vio_pos"))
            if a and len(a) >= 3:
                self.map.yaw = math.radians(90.0 - a[2])  # NED yaw (CW from N) -> screen angle (CCW from E)
            self.map.update()
        else:
            L["fc"].setText("no VIO -> FC state (%s)" % ("old" if v else "flight mode not running"))
            L["fc"].setStyleSheet("color:#e53935" if running else "")

        o = fl.get("obstacles")
        if o and o.get("age", 99) < 2:
            self.obs.bins = o["bins"]
            known = [b for b in o["bins"] if b < UNKNOWN]
            near = min(known) if known else None
            k = o["bins"].index(near) if near is not None else 0
            self.obs.note = "%.1f Hz, min %s" % (
                o.get("rate_hz", 0), "%d cm" % near if near is not None else "-")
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
            L["obs"].setStyleSheet("color:#e53935" if running else "")
        self.obs.update()

        self._refresh_live_table(fl)

        now = time.time()
        if now - self.last_log_t >= 1.0:
            self.last_log_t = now
            slim = dict(fl)
            if slim.get("obstacles"):
                slim["obstacles"] = {k: v for k, v in slim["obstacles"].items() if k != "depth_img"}
            self.slog.write("flight", slim)

    def on_ir_frame(self, img):
        self.ir_t = time.time()
        self.irpoller.mark_udp()
        h, w = img.shape[:2]
        q = QtGui.QImage(img.data, w, h, int(img.strides[0]), QtGui.QImage.Format_BGR888).copy()
        self.irimg.setPixmap(QtGui.QPixmap.fromImage(q).scaled(
            self.irimg.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))

    def on_ir(self, data):
        if self.irpoller.udp_recent(2.5):
            return
        img = QtGui.QImage.fromData(data)
        if not img.isNull():
            self.ir_http_t = time.time()
            self.irimg.setPixmap(QtGui.QPixmap.fromImage(img).scaled(
                self.irimg.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def on_frame(self, img):
        self.last_frame_t = time.time()
        h, w = img.shape[:2]
        q = QtGui.QImage(img.data, w, h, int(img.strides[0]), QtGui.QImage.Format_BGR888).copy()
        self.video.setPixmap(QtGui.QPixmap.fromImage(q).scaled(
            self.video.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))

    def tick(self):
        now = time.time()
        belly_on = self.vthread.active(2.0)
        belly_fps = self.vthread.fps(2.0)
        ir_on = self.irthread.active(2.5)
        ir_fps = self.irthread.fps(2.5)
        ir_http = not ir_on and (now - self.ir_http_t) < 4.0

        self.ir_cap.setText(
            "left IR: %.1f fps (:5601)" % ir_fps if ir_on else ("left IR: HTTP jpg" if ir_http else "left IR (:5601)")
        )
        s = wfb_local("video_rx")
        belly_s = "belly %.1f fps (:5600)" % belly_fps if belly_on else "belly waiting (:5600)"
        ir_s = "IR %.1f fps (:5601)" % ir_fps if ir_on else ("IR HTTP jpg" if ir_http else "IR waiting (:5601)")
        if s is not None and s["age"] <= 3:
            txt = "%s, %s | wfb %s dBm, %d pkt/s, lost %d" % (belly_s, ir_s, s["rssi"], s["packets"], s["lost"])
        elif belly_on or ir_on or self.link.name != "none":
            via = self.link.name if self.link.name != "none" else "UDP"
            txt = "%s, %s via %s" % (belly_s, ir_s, via)
        else:
            txt = "no link / video (:5600/:5601) — 5 GHz Hotspot or Start radio link"
        self.lbl["video"].setText(txt)
        self.lbl["video"].setStyleSheet("color:#43a047" if belly_on and ir_on else (
            "color:#fb8c00" if (belly_on or ir_on or self.link.name != "none") else ""))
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
