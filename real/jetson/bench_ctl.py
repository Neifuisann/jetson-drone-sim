#!/usr/bin/env python3
"""Bench control over HTTP, for real/laptop/bench_gui.py: start VIO, open-ended recording with
start/stop buttons, marks, and a light VIO + link status that fits through the wfb-ng tunnel.

Runs on the Jetson host as the user (bench-ctl.service from install_wfb.sh, or by hand:
python3 ~/drone_ws/scripts/bench_ctl.py). Port 8093, answers only the wfb tunnel (10.5.0.0/24),
the USB cable (192.168.55.0/24), localhost, and the /24 of the Jetson's own Wi-Fi address (wlan0 as a
client, the fallback when the wfb radio is not used: same network as the laptop). Python 3.6, stdlib only.

  GET  /status            VIO container, recording, system, radio uplink, camera health
  GET  /vio?since=T       pose, rates, resets + path points after T (<= 5 Hz; vio_view.py's
                          own state.json is ~100 KB, too much for the tunnel every second)
  GET  /ir.jpg            the newest left IR image (or OpenVINS's track image) as JPEG (fallback;
                          the live IR goes as H.264 to the laptop's UDP 5601, see ir_encoder())
  POST /apply             {"exposure": us, "gain": g, "depth": bool, "calib": "kalibr"} -> (re)start
                          vio_bench.sh with these, vio_view's 30 m reset off (field walks).
                          exposure 0 = rs_ir_pub.py's exposure controller (gain ignored)
                          + "mode": "flight" -> vio_bench.sh --px4 (Kakute drone: VIO + obstacles into PX4
                          over uXRCE-DDS), + "lidar": true -> --lidar. Default mode "bench" (walks).
                          + "alternate": true -> rs_ir_pub.py --alternate (30 fps, dots on every other frame
                          for depth, clean frames for VIO; USB 3 only)
  GET  /flight            vio_px4.py + obstacle_px4.py state files (VIO quality, EKF position, attitude,
                          obstacle bins, 80x60 depth preview), each with its age, for flight_console.py
  GET  /checks            Jetson-side pre-flight checks [{name, level ok|warn|fail|info, detail, fix}]
                          (real/laptop/preflight.py adds the laptop, link and FC checks)
  POST /vio_stop
  POST /rec_start         {"max_s": 900} -> ros2 bag record of the IMU, IR pair and the live VIO pose
                          into ~/drone_ws/data/rec_<UTC time>, until /rec_stop or a safety stop.
                          In flight mode also the FC's estimate, what was sent to it and /scan
                          (FLIGHT_TOPICS, +~40 KB/s): a crash can then be replayed against what the FC saw
  POST /mark              {"label": "go"} -> written to <rec>/marks.csv (unix time, label)
  POST /rec_stop
  GET  /recs              recordings with sizes

Why the safety stops: an open-ended bag next to live OpenVINS once wrote 5 GB in 10 min and stalled
the Jetson (2026-11-17, docs/gotchas.md). The SD card writes 39.5 MB/s sustained (dd, 2026-11-21) and
the bag is ~9 MB/s, so the card is not the limit; the 2026-11-17 stall came with the old Wi-Fi
dongle's upload stalls. Still: the recording stops by itself after max_s (default 900 s, ~8 GB),
when the disk has < 3 GB free, or when the Jetson has < 300 MB of memory available. It keeps
going when the radio link drops: the Jetson does not need the laptop to finish a run.
"""
import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

WS = os.path.expanduser("~/drone_ws")
DATA = os.path.join(WS, "data")
CONTAINER = "drone-ros-vio"
VIEW = "http://127.0.0.1:8091"
TOPICS = ["/fmu_imu", "/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw",
          "/camera/infra1/exposure", "/ov_msckf/poseimu"]  # exposure: per-frame exposure/gain/mean grey
ALLOWED = ("10.5.0.", "192.168.55.", "127.")
WIFI_IF = "wlan0"  # the wfb card; as a Wi-Fi client (wfb-link stopped) it is the fallback link


def wifi_addr(_c={"t": 0.0, "ip": None}):
    """wlan0's IPv4 when it is a Wi-Fi client (None in wfb monitor mode), re-read every 10 s."""
    if time.time() - _c["t"] > 10:
        _c["t"] = time.time()
        try:
            out = subprocess.run(["ip", "-4", "-o", "addr", "show", WIFI_IF], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, universal_newlines=True, timeout=3).stdout.split()
            _c["ip"] = out[out.index("inet") + 1].split("/")[0] if "inet" in out else None
        except (OSError, ValueError, subprocess.SubprocessError):
            _c["ip"] = None
    return _c["ip"]


def client_ok(ip):
    if ip.startswith(ALLOWED):
        return True
    w = wifi_addr()
    return bool(w) and ip.rsplit(".", 1)[0] == w.rsplit(".", 1)[0]  # same /24 as the Jetson's Wi-Fi
IR_DEST = ("10.5.0.1", 5601)  # laptop end of the wfb tunnel (bench_gui.py decodes it)
IR_KBPS = 1000  # 640x480 grey @ 15: through the tunnel's FEC 1/2 = 2 Mbit/s on air next to the
                # belly camera's 4.5 (of ~13 at MCS 1)
FLIGHT_TOPICS = TOPICS + ["/fmu/out/vehicle_attitude", "/fmu/out/vehicle_local_position_v1",
                          "/fmu/out/vehicle_odometry", "/fmu/out/vehicle_status_v1",
                          "/fmu/in/vehicle_visual_odometry", "/fmu/in/obstacle_distance", "/scan"]
MIN_FREE_GB = 3.0
MIN_MEM_MB = 300


def sh(cmd, timeout=20):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                           universal_newlines=True)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return -1, "timeout"


def container_running():
    rc, out = sh(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER], timeout=10)
    return rc == 0 and out.strip() == "true"


def dexec(script, stdin_data=None, timeout=20):
    cmd = ["docker", "exec"] + (["-i"] if stdin_data is not None else []) + \
        [CONTAINER, "/ros_entrypoint.sh", "bash", "-c", script]
    try:
        p = subprocess.run(cmd, input=stdin_data, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, universal_newlines=True)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return -1, "timeout"


def tail(path, n=4000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def du(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def mem_avail_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1


def wfb_uplink():
    """Last stats of the laptop -> Jetson tunnel receiver (wfb_drone.sh logs to /run/wfb)."""
    txt = tail("/run/wfb/tun_rx.log", 3000).splitlines()
    out = {"age": None, "rssi": None, "packets": None, "lost": None}
    ants = {}
    for line in reversed(txt):
        f = line.split("\t")
        if len(f) < 3:
            continue
        try:
            ts = int(f[0]) / 1000.0
        except ValueError:
            continue
        if f[1] == "PKT" and out["packets"] is None:
            v = [int(x) for x in f[2].split(":")]
            out["packets"], out["lost"], out["fec"] = v[0], v[7], v[6]
            out["age"] = time.time() - ts if abs(time.time() - ts) < 1e6 else None
        elif f[1] == "RX_ANT" and len(f) >= 5 and len(ants) < 4:
            ants.setdefault(f[3], int(f[4].split(":")[2]))
        if out["packets"] is not None and len(ants) >= 2:
            break
    if ants:
        out["rssi"] = max(ants.values())
    return out


_LOG = {"ino": None, "off": 0, "pub": None, "init": False, "restarts": 0, "rest": ""}
_LOG_LOCK = threading.Lock()


def cam_health():
    """Last rs_ir_pub.py report and the OpenVINS state from the vio_bench.sh log. Read
    incrementally: the log grows ~4.5 KB/s (ZUPT/TIME lines), so the init line soon leaves any tail."""
    path = os.path.join(DATA, "vio_live.log")
    with _LOG_LOCK:
        s = _LOG
        try:
            st = os.stat(path)
        except OSError:
            return {"publisher": None, "initialised": False, "restarts_in_log": 0}
        if st.st_ino != s["ino"] or st.st_size < s["off"]:  # new log (Apply rewrites it)
            s.update(ino=st.st_ino, off=0, pub=None, init=False, restarts=0, rest="")
        if st.st_size > s["off"]:
            with open(path, "rb") as f:
                f.seek(s["off"])
                data = f.read(min(st.st_size - s["off"], 4000000))
            s["off"] += len(data)
            lines = (s["rest"] + data.decode("utf-8", "replace")).split("\n")
            s["rest"] = lines.pop()[-2000:]
            for line in lines:
                if "published" in line and "Hz" in line:
                    s["pub"] = line.strip()[-260:]
                elif "successful initialization" in line or "started from the external state" in line:
                    # the 2nd: OpenVINS with openvins-init-state.patch, started from the FC's state (--px4)
                    s["init"] = True
                elif "OPENVINS EXITED" in line:
                    s["restarts"] += 1
                    s["init"] = False
        return {"publisher": s["pub"], "initialised": s["init"], "restarts_in_log": s["restarts"]}


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.name = None
        self.proc = None
        self.t0 = None
        self.max_s = 900
        self.marks = []
        self.stop_reason = None
        self.last = None  # summary of the last finished recording
        self.bytes = 0
        self.t_writing = None
        self.topics = TOPICS

    def active(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, max_s):
        with self.lock:
            if self.active():
                return False, "already recording %s" % self.name
            if not container_running():
                return False, "VIO is not running: Apply first"
            free = shutil.disk_usage(DATA).free / 1e9
            if free < MIN_FREE_GB + 1:
                return False, "only %.1f GB free on the Jetson" % free
            self.name = time.strftime("rec_%Y%m%d_%H%M%S", time.gmtime())
            self.max_s = max(10, min(int(max_s), 3600))
            self.marks = [(time.time(), "start")]
            self.stop_reason = None
            self.bytes = 0
            args = read_json(os.path.join(DATA, ".vio_args.json")) or {}
            self.topics = FLIGHT_TOPICS if args.get("mode") == "flight" else TOPICS
            script = ("echo $$ > /data/.rec_pid; exec timeout -s INT %d ros2 bag record -o /data/%s %s "
                      "< /dev/null > /data/.rec_log 2>&1") % (self.max_s + 30, self.name, " ".join(self.topics))
            self.proc = subprocess.Popen(["docker", "exec", CONTAINER, "/ros_entrypoint.sh", "bash", "-c", script],
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
            self.t0 = time.time()
            self.t_writing = None  # when the bag first has image data in it (watch() sets it)
            print("recording %s (max %d s)" % (self.name, self.max_s), flush=True)
            return True, self.name

    def mark(self, label):
        with self.lock:
            if not self.active():
                return False, "not recording"
            self.marks.append((time.time(), label))
            return True, "%s at %.1f s" % (label, time.time() - self.t0)

    def stop(self, reason="button"):
        with self.lock:
            if not self.active():
                return False, "not recording"
            self.stop_reason = reason
            self.marks.append((time.time(), "stop"))
            dexec("kill -INT $(cat /data/.rec_pid)", timeout=10)
            try:
                self.proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                dexec("kill -TERM $(cat /data/.rec_pid)", timeout=10)
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            dur = time.time() - self.t0
            marks = "t_unix,label\n" + "".join("%.3f,%s\n" % m for m in self.marks)
            meta = json.dumps({"name": self.name, "duration_s": round(dur, 1), "stop": reason,
                               "topics": self.topics, "vio_args": read_json(os.path.join(DATA, ".vio_args.json"))},
                              indent=1)
            d = "/data/" + self.name
            dexec("cp /config/*.yaml %s/ 2>/dev/null; cat > %s/marks.csv" % (d, d), stdin_data=marks)
            dexec("cat > %s/meta.json" % d, stdin_data=meta)
            self.bytes = du(os.path.join(DATA, self.name))
            self.last = {"name": self.name, "duration_s": round(dur, 1), "bytes": self.bytes, "stop": reason,
                         "marks": [[round(t - self.t0, 2), l] for t, l in self.marks]}
            print("recording %s stopped (%s): %.0f s, %.2f GB" % (self.name, reason, dur, self.bytes / 1e9),
                  flush=True)
            self.proc = None
            return True, self.last

    def watch(self):
        """Safety stops; also notices a recorder that died by itself."""
        while True:
            time.sleep(1.0)
            try:
                proc = self.proc
                if proc is None:
                    continue
                if proc.poll() is not None:
                    # died by itself (container stopped, ...): tidy up like a normal stop (marks, meta)
                    self.proc = _Dead()
                    self.stop("recorder exited by itself")
                    continue
                el = time.time() - self.t0
                if self.t_writing is None:
                    # ros2 bag record takes 1.5-6 s to start under OpenVINS (rec_20261121_092048: 6.0 s,
                    # leaving 2.2 s of stillness before "go"): tell the GUI when the bag really has data
                    b = du(os.path.join(DATA, self.name))
                    if b > 2e6:  # past the db header: several IR frames (300 KB each) are in
                        self.t_writing = time.time()
                        self.marks.append((self.t_writing, "writing"))
                        print("recorder writing after %.1f s" % (self.t_writing - self.t0), flush=True)
                if int(el) % 3 == 0:
                    self.bytes = du(os.path.join(DATA, self.name))
                free = shutil.disk_usage(DATA).free / 1e9
                mem = mem_avail_mb()
                if el > self.max_s:
                    self.stop("max %d s reached" % self.max_s)
                elif free < MIN_FREE_GB:
                    self.stop("disk: %.1f GB free" % free)
                elif 0 <= mem < MIN_MEM_MB:
                    self.stop("memory: %.0f MB available" % mem)
            except Exception as e:  # noqa: BLE001 - never let the safety thread die
                print("watch: %s" % e, flush=True)

    def status(self):
        if self.active():
            return {"active": True, "name": self.name, "elapsed": round(time.time() - self.t0, 1),
                    "writing": self.t_writing is not None,
                    "max_s": self.max_s, "bytes": self.bytes,
                    "marks": [[round(t - self.t0, 2), l] for t, l in self.marks]}
        return {"active": False, "last": self.last}


class _Dead:
    """Stands in for a recorder process that already exited, so stop() can tidy up."""
    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def read_json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


class Vio:
    def __init__(self):
        self.lock = threading.Lock()
        self.msg = ""

    def apply(self, req, rec):
        if rec.active():
            return False, "recording: stop it first"
        exp = int(req.get("exposure", 0))
        gain = int(req.get("gain", 160))
        calib = req.get("calib", "kalibr")
        if calib not in ("kalibr", "factory") or not (exp == 0 or 20 <= exp <= 33000) or not (16 <= gain <= 248):
            return False, "bad settings"
        mode = req.get("mode", "bench")
        if mode not in ("bench", "flight"):
            return False, "bad mode"
        rs = ("--exposure %d --gain %d" % (exp, gain) if exp else "--exposure 0") + (
            "" if req.get("depth", True) else " --no-depth")
        if req.get("alternate") and req.get("depth", True):
            rs += " --alternate"  # 30 fps, projector on every other frame: active depth (rs_ir_pub.py)
        with self.lock:
            if container_running():
                sh(["docker", "stop", "-t", "5", CONTAINER], timeout=30)
            for _ in range(20):
                if not container_running():
                    break
                time.sleep(0.5)
            args = {"exposure": exp, "gain": gain, "calib": calib, "rs": rs, "t": time.time(), "mode": mode,
                    "lidar": bool(req.get("lidar", True)), "alternate": "--alternate" in rs,
                    "supervisor": bool(req.get("supervisor", False))}
            json.dump(args, open(os.path.join(DATA, ".vio_args.json"), "w"))
            # vio_view's reset at 30 m from the start would cut a 100 m field walk: off here; the
            # 5 m/s speed reset stays (walking is ~1.5 m/s)
            if mode == "flight":
                # the drone: --px4 picks the drone's own Kalibr file, obstacles on, 2.5 m/s VIO reset
                cmd = ("./vio_bench.sh --px4%s%s --rs '%s' --view '--reset-dist 0' > data/vio_live.log 2>&1"
                       % (" --lidar" if args["lidar"] else "", " --supervisor" if args["supervisor"] else "", rs))
            else:
                cmd = ("./vio_bench.sh --calib %s --rs '%s' --view '--reset-dist 0' > data/vio_live.log 2>&1"
                       % (calib, rs))
            subprocess.Popen(["setsid", "sh", "-c", cmd], cwd=WS, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            self.msg = "started: %s" % rs
            print("VIO %s" % cmd, flush=True)
            return True, "VIO starting (%s, %s, %s): hold still" % (mode, rs, calib if mode == "bench" else "drone kalibr")

    def stop(self, rec):
        if rec.active():
            rec.stop("VIO stopped")
        rc, out = sh(["docker", "stop", "-t", "5", CONTAINER], timeout=30)
        return rc == 0, out.strip() or "stopped"


def fetch(url, timeout=1.5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def vio_state(since):
    try:
        s = json.loads(fetch(VIEW + "/state.json").decode())
    except Exception as e:  # noqa: BLE001 - viewer not up yet
        return {"ok": False, "error": str(e)[:100]}
    pts, last = [], -1e18
    for p in s.get("path", []):
        if p[0] > since and p[0] - last >= 0.2:
            pts.append(p)
            last = p[0]
    s["path"] = pts[-3000:]
    s["ok"] = True
    return s


def ir_jpeg():
    """One JPEG off vio_view's MJPEG stream."""
    with urllib.request.urlopen(VIEW + "/stream.mjpg", timeout=2) as r:
        buf = b""
        t0 = time.time()
        while time.time() - t0 < 3:
            buf += r.read(16384)
            a = buf.find(b"\xff\xd8")
            b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
            if a >= 0 and b > 0:
                return buf[a:b + 2]
    return None


def system():
    temps = []
    for z in range(8):
        try:
            temps.append(int(open("/sys/class/thermal/thermal_zone%d/temp" % z).read()) / 1000.0)
        except (OSError, ValueError):
            pass
    return {"load": os.getloadavg()[0], "mem_mb": round(mem_avail_mb()), "temp_c": max(temps) if temps else None,
            "disk_free_gb": round(shutil.disk_usage(DATA).free / 1e9, 1), "time": time.time()}


def ir_encoder():
    """Hardware H.264 of the left IR (ir_tap.py in the VIO container sends raw GRAY8 frames to
    127.0.0.1:5610) -> RTP -> the laptop through the wfb tunnel. The pipeline ends when ir_tap
    disconnects (VIO stopped); it is started again for the next one. The Nano's nvvidconv takes no
    GRAY8, hence videoconvert to I420 first (~6 % of a core with the encoder)."""
    pipe = ("tcpserversrc host=127.0.0.1 port=5610 ! rawvideoparse format=gray8 width=640 height=480 "
            "framerate=15/1 ! videoconvert ! video/x-raw,format=I420 ! nvvidconv "
            "! video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h264enc bitrate=%d control-rate=1 "
            "iframeinterval=15 idrinterval=15 insert-sps-pps=true preset-level=1 maxperf-enable=1 "
            "! h264parse config-interval=-1 ! rtph264pay pt=96 mtu=1300 config-interval=-1 "
            "! udpsink host=%s port=%d sync=false async=false" % (IR_KBPS * 1000, IR_DEST[0], IR_DEST[1]))
    # Encoders left by an earlier bench_ctl (Sync kills it by MainPID; its gst child lived on as an orphan
    # holding port 5610, so every new one failed to bind and was relaunched each second, 2026-12-03).
    # The bracket keeps pgrep from matching its own command line.
    subprocess.run("pgrep -f '[t]cpserversrc host=127.0.0.1 port=%d' | xargs -r kill" % 5610, shell=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while True:
        # only with the wfb tunnel up: without it 10.5.0.1 routes out the default gateway, and on the Wi-Fi
        # fallback the IR stream (IR_KBPS) would go into the hotspot for nobody, next to ssh + the dashboard
        if not os.path.exists("/sys/class/net/wfb-tun"):
            time.sleep(5.0)
            continue
        try:
            p = subprocess.Popen(["gst-launch-1.0", "-q"] + pipe.split(" "), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            p.wait()
        except Exception as e:  # noqa: BLE001
            print("ir encoder: %s" % e, flush=True)
        time.sleep(1.0)


def belly_running():
    rc, out = sh(["pgrep", "-f", "[n]vv4l2h264enc"], timeout=5)
    return rc == 0


def state_file(name):
    """A state JSON written by a node in the container, with its age (s) or None if missing."""
    o = read_json(os.path.join(DATA, name))
    if not isinstance(o, dict):
        return None
    o["age"] = round(time.time() - o.get("t", 0), 2)
    return o


def flight_state():
    return {"vio_px4": state_file(".vio_px4.json"), "obstacles": state_file(".obstacles.json"),
            "vio_args": read_json(os.path.join(DATA, ".vio_args.json")), "running": container_running()}


def agent_state():
    """uXRCE-DDS agent: did the FC's client open a session, and how long ago did the log move."""
    path = os.path.join(DATA, "xrce_agent.log")
    txt = tail(path, 2000000)  # the session line comes first, then one line per DDS entity
    try:
        age = time.time() - os.path.getmtime(path)
    except OSError:
        age = None
    return {"session": "session established" in txt or "create_client" in txt, "age": age,
            "errors": sum(1 for l in txt.splitlines()[-40:] if "error" in l.lower())}


def checks():
    """Jetson-side pre-flight checks. Levels: ok, warn (fly only if you know why), fail (do not fly),
    info. 'fix' names an action the laptop can run (preflight.py FIXES)."""
    out = []

    def add(name, level, detail, fix=None):
        out.append({"name": name, "level": level, "detail": detail, "fix": fix})

    rc, usb = sh(["lsusb"], timeout=5)
    d4 = [l for l in usb.splitlines() if "8086:0ad" in l or "8086:0b0" in l]
    add("D430 on USB", "ok" if d4 else "fail", d4[0].split("ID ")[-1] if d4 else "no Intel RealSense on lsusb: replug the D430")
    ttl = [n for n in (os.listdir("/dev/serial/by-id") if os.path.isdir("/dev/serial/by-id") else []) if n.endswith("-port0")]
    add("USB-TTL to FC TEL1 (DDS)", "ok" if len(ttl) == 1 else "fail",
        ttl[0] if len(ttl) == 1 else "found %d -port0 adapters (need exactly 1): %s" % (len(ttl), ", ".join(ttl) or "none"))
    add("Lidar UART /dev/ttyTHS1", "ok" if os.path.exists("/dev/ttyTHS1") else "warn",
        "present" if os.path.exists("/dev/ttyTHS1") else "missing: setup_lidar_pins.sh")
    rc, img = sh(["docker", "images", "-q", "drone-ros:vio"], timeout=10)
    add("Docker image drone-ros:vio", "ok" if img.strip() else "fail", "present" if img.strip() else "missing: real/jetson/sync.sh --vio")
    sy = system()
    free = sy["disk_free_gb"]
    add("Jetson disk free", "ok" if free >= 8 else ("warn" if free >= MIN_FREE_GB + 1 else "fail"),
        "%.1f GB (recording ~9 MB/s, stops itself at %.0f GB)" % (free, MIN_FREE_GB))
    t = sy["temp_c"] or 0
    add("Jetson temperature", "ok" if t < 70 else ("warn" if t < 80 else "fail"), "%.0f C" % t)
    wifi = wifi_addr()
    units = ("belly-cam",) if wifi else ("wfb-link", "belly-cam")  # on Wi-Fi wfb-link is stopped on purpose
    down = [u for u in units if sh(["systemctl", "is-active", "-q", u], timeout=5)[0] != 0]
    add("Jetson services %s" % ", ".join(units), "ok" if not down else "fail",
        "running" if not down else "down: %s" % " ".join(down), None if not down else "jetson_services")
    if wifi:
        add("Jetson link", "warn", "Wi-Fi client %s (wfb-link stopped): no belly video on the laptop, "
            "range = the Wi-Fi's. Reboot or start wfb-link to go back to the radio" % wifi)
    add("Belly camera encoder", "ok" if belly_running() else "warn", "running" if belly_running() else "not running")
    running = container_running()
    args = read_json(os.path.join(DATA, ".vio_args.json")) or {}
    flight = running and args.get("mode") == "flight"
    if not running:
        add("VIO (flight mode)", "fail", "not running: Start VIO", "start_vio")
        return out
    if not flight:
        add("VIO (flight mode)", "fail", "running in bench mode (no FC link): Start VIO again in flight mode", "start_vio")
        return out
    add("VIO (flight mode)", "ok", "running since %.0f s, lidar %s" % (time.time() - args.get("t", time.time()),
                                                                      "on" if args.get("lidar") else "off"))
    ag = agent_state()
    add("uXRCE-DDS agent session", "ok" if ag["session"] else "fail",
        ("session with the FC, %d recent error lines" % ag["errors"]) if ag["session"] else
        "no session in data/xrce_agent.log: FC powered? UXRCE_DDS_CFG 101 / SER_TEL1_BAUD 921600, TX/RX wiring")
    ch = cam_health()
    add("OpenVINS initialised", "ok" if ch["initialised"] else "warn",
        "yes" if ch["initialised"] else "not yet: hold the drone still on the ground")
    v = state_file(".vio_px4.json")
    if v is None or v["age"] > 2:
        add("VIO -> FC (vio_px4)", "fail", "no state (%s)" % ("missing" if v is None else "%.0f s old" % v["age"]))
    else:
        lvl = "ok"
        why = []
        if v.get("waiting_fc"):
            lvl, why = "fail", ["waiting for PX4 vehicle_attitude"]
        min_rate = 5.0 if v.get("source") is not None else 8.0
        if (v.get("rate_hz") or 0) < min_rate:
            lvl = "fail" if lvl == "fail" or (v.get("rate_hz") or 0) < 4 else "warn"
            why.append("rate %.1f Hz (< %.0f)" % (v.get("rate_hz") or 0, min_rate))
        if v.get("lag_ms") is not None and v["lag_ms"] > 150:
            lvl = "fail" if v["lag_ms"] > 200 else ("warn" if lvl == "ok" else lvl)
            why.append("lag %d ms (EKF2_DELAY_MAX 200)" % v["lag_ms"])
        q = v.get("q")
        if q is None or q < 50:
            lvl = "warn" if lvl == "ok" else lvl
            why.append("quality %s %s (EKF ignores < 50)" % (q, v.get("why", "")))
        add("VIO -> FC (vio_px4)", lvl, "%.1f Hz, lag %s ms, q %s, session %s%s" % (
            v.get("rate_hz") or 0, v.get("lag_ms"), q, v.get("session"), ("; " + "; ".join(why)) if why else ""))
        if v.get("ekf_pos") and v.get("vio_pos"):
            d = math.hypot(v["ekf_pos"][0] - v["vio_pos"][0], v["ekf_pos"][1] - v["vio_pos"][1])
            if q is not None and q >= 50:
                add("EKF vs VIO position", "ok" if d < 0.3 else ("warn" if d < 1.0 else "fail"), "%.2f m apart" % d)
            else:
                # not fused (q < 50): VIO drifts on its own, the EKF ignores it
                add("EKF vs VIO position", "warn" if d >= 0.3 else "ok", "%.2f m apart, VIO not fused (q %s)" % (d, q))
    o = state_file(".obstacles.json")
    if o is None or o["age"] > 2:
        add("Obstacles -> FC", "fail", "no state: with CP_DIST > 0 PX4 will not move sideways without it")
    else:
        # Nano, 2026-12-03: depth 6-15 Hz in, ~7 Hz processed, lidar 5-6 Hz -> 6.6-9.3 Hz to PX4
        r = o.get("rate_hz", 0)
        lvl = "ok" if r >= 6 else ("warn" if r >= 3 else "fail")
        if not o.get("depth") or (args.get("lidar") and not o.get("lidar")):
            lvl = "warn" if lvl == "ok" else lvl
        if o.get("depth_hz") is not None and o["depth_hz"] < 3:
            # depth is the only sensor for things above/below the lidar plane (a 0.8 m table); 1.5 Hz at
            # load 6.3 with OpenVINS on a featureless view (2026-12-03)
            lvl = "warn" if lvl == "ok" else lvl
        known = [b for b in o["bins"] if b < 65535]
        near = min(known) if known else None
        add("Obstacles -> FC", lvl, "%.1f Hz (lidar %s Hz, depth %s Hz), nearest %s" % (
            r, o.get("lidar_hz", "on" if o.get("lidar") else "OFF"), o.get("depth_hz", "on" if o.get("depth") else "OFF"),
            "%d cm" % near if near is not None else "-"))
    add("Jetson load", "ok" if sy["load"] < 7 else "warn", "%.1f (OpenVINS slows above ~7)" % sy["load"])
    return out


def make_handler(rec, vio):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def allowed(self):
            if not client_ok(self.client_address[0]):
                self.send_error(403)
                return False
            return True

        def reply(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.allowed():
                return
            path, _, q = self.path.partition("?")
            args = dict(kv.split("=", 1) for kv in q.split("&") if "=" in kv)
            if path == "/status":
                self.reply({"vio_running": container_running(), "vio_args": read_json(os.path.join(DATA, ".vio_args.json")),
                            "rec": rec.status(), "sys": system(), "uplink": wfb_uplink(), "cam": cam_health(),
                            "belly": belly_running(), "host": socket.gethostname(), "wifi_ip": wifi_addr()})
            elif path == "/flight":
                self.reply(flight_state())
            elif path == "/checks":
                self.reply(checks())
            elif path == "/vio":
                self.reply(vio_state(float(args.get("since", "-1e18"))))
            elif path == "/ir.jpg":
                try:
                    img = ir_jpeg()
                except Exception:  # noqa: BLE001
                    img = None
                if not img:
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(img)))
                self.end_headers()
                self.wfile.write(img)
            elif path == "/recs":
                out = []
                for n in sorted(os.listdir(DATA)):
                    if n.startswith("rec_"):
                        out.append({"name": n, "bytes": du(os.path.join(DATA, n))})
                self.reply(out[-30:])
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.allowed():
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n).decode() or "{}") if n else {}
            except ValueError:
                req = {}
            path = self.path.split("?")[0]
            if path == "/apply":
                ok, msg = vio.apply(req, rec)
            elif path == "/vio_stop":
                ok, msg = vio.stop(rec)
            elif path == "/rec_start":
                ok, msg = rec.start(req.get("max_s", 900))
            elif path == "/mark":
                ok, msg = rec.mark(str(req.get("label", "mark"))[:40].replace(",", " "))
            elif path == "/rec_stop":
                ok, msg = rec.stop("button")
            else:
                self.send_error(404)
                return
            self.reply({"ok": ok, "msg": msg})

    return H


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8093)
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    rec, vio = Recorder(), Vio()
    threading.Thread(target=rec.watch, daemon=True).start()
    threading.Thread(target=ir_encoder, daemon=True).start()
    srv = Server(("0.0.0.0", a.port), make_handler(rec, vio))
    print("bench_ctl on :%d" % a.port, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
