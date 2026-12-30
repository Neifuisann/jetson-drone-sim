#!/usr/bin/env python3
"""Bench control over HTTP, for real/laptop/bench_gui.py: start VIO, open-ended recording with
start/stop buttons, marks, and a light VIO + link status that fits through the wfb-ng tunnel.

Runs on the Jetson host as the user (bench-ctl.service from install_wfb.sh, or by hand:
python3 ~/drone_ws/scripts/bench_ctl.py). Port 8093 (HTTP/1.1 keep-alive + TCP_NODELAY), answers only
the wfb tunnel (10.5.0.0/24), the USB cable (192.168.55.0/24), the laptop 5 GHz AP (10.42.0.0/24),
the Jetson's own AP DroneJetson5G (10.43.0.0/24, wifi_mode.sh ap), localhost, and the /24 of the Jetson's own Wi-Fi address. Python 3.6, stdlib only.

  GET  /status            VIO container, recording, system, radio uplink, camera health, lidar_maps
  GET  /vio?since=T       pose, rates, resets + path points after T (<= 5 Hz; vio_view.py's
                          own state.json is ~100 KB, too much for the tunnel every second)
  GET  /ir.jpg            the newest left IR image (or OpenVINS's track image) as JPEG (fallback;
                          live IR goes as H.264 RTP to UDP 5601 on wfb, Wi-Fi or cable: see ir_encoder(),
                          and belly camera RTP 127.0.0.1:5602 relays to UDP 5600 when wfb-tun is absent, in a
                          process of its own: belly_relay())
  POST /apply             {"exposure": us, "gain": g, "depth": bool, "calib": "kalibr"} -> (re)start
                          vio_bench.sh with these, vio_view's 30 m reset off (field walks).
                          exposure 0 = rs_ir_pub.py's exposure controller (gain ignored)
                          + "mode": "flight" -> vio_bench.sh --px4 (Kakute drone: VIO + obstacles into PX4
                          over uXRCE-DDS), + "lidar": true -> --lidar. Default mode "bench" (walks).
                          + "alternate": bool (default true when depth is on) -> rs_ir_pub.py --alternate
                          (30 fps, dots on every other frame for depth, clean tone-mapped IR for VIO; USB 3);
                          false passes --no-alternate (passive 15 fps)
  GET  /flight            vio_px4.py + obstacle_px4.py + offboard_node.py state files (VIO quality, EKF position,
                          attitude, obstacle bins, 80x60 depth preview, offboard/mission/RTH state), each with age
  POST /mission/{upload,start,pause,resume,cancel}
  POST /rth/{start,cancel}
  POST /pad/set           opt-in precision-pad guidance toggle (offboard_node.py :14680)
  POST /home/set          proxy to local offboard_node.py HTTP IPC (http://127.0.0.1:14680); never arms FC
  GET  /checks            Jetson-side pre-flight checks [{name, level ok|warn|fail|info, detail, fix}]
                          (real/laptop/preflight.py adds the laptop, link and FC checks)
  POST /vio_stop          also writes /run/lock/vio_user_stop: vio_autostart.py (vio-autostart.service)
                          then leaves VIO off until the next /apply or reboot (docs/jetson.md "Boot")
  POST /rec_start         {"max_s": 900, "images": false} -> ros2 bag record into ~/drone_ws/data/rec_<UTC>,
                          until /rec_stop or a safety stop. Bench mode records IMU + IR pair + VIO pose (~9 MB/s).
                          Flight mode defaults to lightweight telemetry + lidar + exposure (~120 KB/s, no raw IR
                          images: 9.5 MB/s IR bags caused 37 s SD flush stalls on log85); pass "images": true for IR.
  POST /mark              {"label": "go"} -> written to <rec>/marks.csv (unix time, label)
  POST /rec_stop
  POST /shutdown          stop recording & VIO cleanly, sync, poweroff (requires NOPASSWD /sbin/poweroff;
                          else returns {"ok": false, "needs_sudo": true} so the console runs ssh -t)
  GET  /recs              recordings with sizes

Why the safety stops: an open-ended bag next to live OpenVINS once wrote 5 GB in 10 min and stalled
the Jetson (2026-11-17, docs/gotchas.md). The SD card writes 39.5 MB/s sustained (dd, 2026-11-21) and
the bag is ~9 MB/s, so the card is not the limit; the 2026-11-17 stall came with the old Wi-Fi
dongle's upload stalls. Still: the recording stops by itself after max_s (default 900 s, ~8 GB),
when the disk has < 3 GB free, or when the Jetson has < 300 MB of memory available. It keeps
going when the radio link drops: the Jetson does not need the laptop to finish a run.
"""
import argparse
import http.client
import json
import math
import os
import re
import select
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

MAX_POST_BYTES = 2 * 1024 * 1024
_SAFE_MAP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.npz$")
_SAFE_REC_RE = re.compile(r"^rec_[A-Za-z0-9._-]+$")


def _num(v, default=None):
    if v is None or isinstance(v, bool):
        return default
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _sanitize_mark_label(label):
    cleaned = re.sub(r"[\r\n,]+", " ", str(label if label is not None else "mark")).strip()
    return (cleaned[:40].strip() or "mark")

WS = os.path.expanduser("~/drone_ws")
DATA = os.path.join(WS, "data")
SHM_DIR = "/dev/shm/drone_vio"
USER_STOP = "/run/lock/vio_user_stop"  # tmpfs: a stop holds until /apply or reboot (vio_autostart.py)
APPLY_MARK = "/run/lock/vio_apply_t"  # touched when an /apply begins: vio_autostart.py waits 30 s after it
# not /dev/shm: logind (RemoveIPC=yes) deletes a user's /dev/shm files when their last SSH session ends,
# which restarted a stopped VIO on 2026-12-08
CONTAINER = "drone-ros-vio"
VIEW = "http://127.0.0.1:8091"
OFFBOARD_URL = os.environ.get("OFFBOARD_IPC_URL", "http://127.0.0.1:14680")
OFFBOARD_PATHS = (
    "/mission/upload", "/mission/start", "/mission/pause", "/mission/resume", "/mission/cancel",
    "/rth/start", "/rth/cancel", "/home/set", "/live/set", "/pad/set",
)
TOPICS = ["/fmu_imu", "/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw",
          "/camera/infra1/exposure", "/ov_msckf/poseimu"]  # exposure: per-frame exposure/gain/mean grey
ALLOWED = ("10.5.0.", "192.168.55.", "10.42.0.", "10.43.0.", "127.")
WIFI_IF = "wlan0"  # the wfb card; as a Wi-Fi client (wfb-link stopped) it is the fallback link
WFB_TUN = "/sys/class/net/wfb-tun"
CLIENT_TTL = 10.0  # stop sending unicast video if no dashboard poll arrives for 10 s
IR_DEST = ("10.5.0.1", 5601)  # laptop end of the wfb tunnel (bench_gui.py decodes it)
IR_TAP_PORT = 5610
IR_OUT_PORT = 5601
BELLY_IN_PORT = 5602
BELLY_OUT_PORT = 5600
IR_KBPS = 1000       # cable
# wfb tunnel, which sends everything twice: 1000 kbit/s was 2 Mbit/s on air (1000 until 2026-12-24). Two recorded IR clips,
# x264: 600 costs 0.6-1.0 dB of PSNR (39.8 -> 39.2, 40.9 -> 39.9).
IR_KBPS_WFB = int(os.environ.get("IR_KBPS_WFB", "600"))
IR_GOP = int(os.environ.get("IR_GOP", "8"))  # I-frame every 0.5 s at 15 fps (15 until 2026-12-24); 0.1 dB, and a lost packet heals sooner
IR_KBPS_WIFI = 600   # Wi-Fi unicast: tiny airtime next to 1200 kbps belly H.264 + 5 Hz /flight
CLIENT_HOLD = 1.5    # another address gets the video only after the current one was silent this long
# macroblocks per H.264 slice (320 = 4 slices). 0 = one slice: with slices the Nano's encoder loses memory, 0.26 MB/s here, 1.3 MB/s
# in belly_cam.sh (2026-12-24)
IR_SLICE_MB = int(os.environ.get("IR_SLICE_MB", "0"))

_CLIENT = {"ip": None, "t": 0.0}
_CLIENT_LOCK = threading.Lock()


def note_client(ip):
    """Record the polling dashboard client IP (GET /flight, /status, /vio). The current one keeps the video while it
    polls (CLIENT_HOLD): two pollers, or one laptop on cable and Wi-Fi at once, used to swap it at every request, and
    each swap restarts the IR encoder (about 1 s of no picture). Monotonic time: the Jetson clock is set by hours at start-up."""
    now = time.monotonic()
    with _CLIENT_LOCK:
        cur, age = _CLIENT["ip"], now - _CLIENT["t"]
        if cur and ip != cur:
            # Never let a local 127.0.0.1 probe steal video from a live remote laptop client
            if ip.startswith("127.") and age < CLIENT_TTL:
                return
            if not cur.startswith("127.") and age < CLIENT_HOLD:
                return
        _CLIENT["ip"] = ip
        _CLIENT["t"] = now


def active_client():
    """Return (ip, age_s) if a dashboard client polled within CLIENT_TTL, else (None, None)."""
    now = time.monotonic()
    with _CLIENT_LOCK:
        ip, t = _CLIENT["ip"], _CLIENT["t"]
    if not ip or now - t >= CLIENT_TTL:
        return None, None
    return ip, now - t


def video_target():
    """Return (dest_ip, ir_kbps, wfb_up) for live unicast video, or (None, 0, False) when idle."""
    if os.path.exists(WFB_TUN):
        return IR_DEST[0], IR_KBPS_WFB, True
    ip, _age = active_client()
    if not ip:
        return None, 0, False
    fast = ip.startswith(("192.168.55.", "10.5.0."))
    return ip, (IR_KBPS if fast else IR_KBPS_WIFI), False


def _read_wifi_addr():
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show", WIFI_IF], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, universal_newlines=True, timeout=3).stdout.split()
        return out[out.index("inet") + 1].split("/")[0] if "inet" in out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wifi_addr(force=False):
    """wlan0's IPv4 when it is a Wi-Fi client/AP (None in wfb monitor mode).
    Uses background-refreshed cache unless force=True so /flight and /status never block on subprocesses."""
    now = time.time()
    with _STATIC_LOCK:
        if not force and _STATIC_CACHE["t"] > 0.0:
            return _STATIC_CACHE["wifi_ip"]
        if not force and now - _WIFI_CACHE["t"] <= 10.0:
            return _WIFI_CACHE["ip"]
    ip = _read_wifi_addr()
    with _STATIC_LOCK:
        _WIFI_CACHE["t"] = time.time()
        _WIFI_CACHE["ip"] = ip
        _STATIC_CACHE["wifi_ip"] = ip
    return ip


def client_ok(ip):
    if ip.startswith(ALLOWED):
        return True
    w = wifi_addr()
    if bool(w) and ip.rsplit(".", 1)[0] == w.rsplit(".", 1)[0]:
        return True
    w = wifi_addr(force=True)
    return bool(w) and ip.rsplit(".", 1)[0] == w.rsplit(".", 1)[0]  # same /24 as the Jetson's Wi-Fi
# Flight mode defaults to lightweight telemetry + lidar (~120 KB/s, without the 9.2 MB/s stereo IR
# streams: recording raw IR images next to live VIO + obstacles filled Linux's ~355 MB dirty cache
# every 37.4 s in log85, stalling obstacle_distance for 1-2 s and triggering 11x CollisionPrevention Hold).
# The 245 Hz IMU was 49 % of all messages of a flight bag (31,041 of 63,376 in rec_20261224_124140) and the recorder used 23 % of a Nano core
# in flight, while every tool that reads it from a bag also needs the pictures. So it is recorded with pictures only; the FC's log has it anyway.
FLIGHT_TOPICS = ["/camera/infra1/exposure", "/ov_msckf/poseimu",
                 "/fmu/out/vehicle_attitude", "/fmu/out/vehicle_local_position_v1",
                 "/fmu/out/vehicle_odometry", "/fmu/out/vehicle_status_v1", "/fmu/out/vehicle_status_v4",
                 "/fmu/in/vehicle_visual_odometry", "/fmu/in/obstacle_distance", "/scan"]
FLIGHT_IMAGE_TOPICS = ["/camera/infra1/image_rect_raw", "/camera/infra2/image_rect_raw"]
MIN_FREE_GB = 3.0


def flight_topics(images):
    """What /rec_start records in flight mode. Pictures in RAM (ir_ram_rec.py, ~/drone_ws/data/.ir_ram) count as pictures."""
    with_ir = bool(images) or os.path.exists(os.path.join(DATA, ".ir_ram"))
    return (["/fmu_imu"] if with_ir else []) + FLIGHT_TOPICS + (FLIGHT_IMAGE_TOPICS if images else [])


MIN_MEM_MB = 300


def sh(cmd, timeout=20):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                           universal_newlines=True)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return -1, "timeout"


def _docker_status(image=False):
    """Read only the two fixed health endpoints. None means retry using the CLI.

    Starting two docker CLI processes every 3 s on the Nano competes with IR.
    Never accept a path from the dashboard or return the inspect payload to it.
    """
    path = "/images/drone-ros:vio/json" if image else "/containers/drone-ros-vio/json"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            sock.connect("/var/run/docker.sock")
            sock.sendall(("GET %s HTTP/1.0\r\nHost: localhost\r\n\r\n" % path).encode("ascii"))
            with http.client.HTTPResponse(sock) as response:
                response.begin()
                if response.status == 404:
                    return False
                if response.status != 200:
                    return None
                doc = json.loads(response.read(1024 * 1024))
                if image:
                    return bool(doc["Id"])
                running = doc["State"]["Running"]
                return running if isinstance(running, bool) else None
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        return None


def container_running():
    running = _docker_status()
    if running is not None:
        return running
    rc, out = sh(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER], timeout=10)
    return rc == 0 and out.strip() == "true"


_STATIC_CACHE = {"t": 0.0, "usb": "", "d430_speed": None, "img": "", "running": False,
                 "belly": False, "wifi_ip": None, "units": {}}
_WIFI_CACHE = {"t": 0.0, "ip": None}
_STATIC_LOCK = threading.Lock()
_STATIC_WAKE = threading.Event()


def d430_usb_speed(devices=None):
    """Negotiated USB speed (Mbit/s int, e.g. 5000 for USB 3 or 480 for USB 2) of the D430 via sysfs."""
    root = "/sys/bus/usb/devices"
    try:
        names = os.listdir(root)
    except OSError:
        return None
    for n in names:
        d = os.path.join(root, n)
        try:
            with open(os.path.join(d, "idVendor")) as fp:
                vid = fp.read().strip().lower()
            if vid != "8086":
                continue
            with open(os.path.join(d, "idProduct")) as fp:
                pid = fp.read().strip().lower()
            if not (pid.startswith("0ad") or pid.startswith("0b0")):
                continue
            if devices is not None:
                devices.append("ID %s:%s Intel RealSense" % (vid, pid))
            with open(os.path.join(d, "speed")) as fp:
                spd = fp.read().strip()
            return int(float(spd))
        except (OSError, ValueError):
            continue
    return None


def _invalidate_static(running=None):
    with _STATIC_LOCK:
        if running is not None:
            _STATIC_CACHE["running"] = bool(running)
        _STATIC_CACHE["t"] = 0.0
    _STATIC_WAKE.set()


def _refresh_static_once(units=None):
    """Run slow host subprocess checks without holding _STATIC_LOCK so 5 Hz /flight and 1 Hz /status
    never stall behind lsusb / docker inspect / systemctl (which blocked /flight 0.8-2.5 s every 10 s)."""
    wifi = _read_wifi_addr()
    if units is None:
        units = ("belly-cam",) if wifi else ("wfb-link", "belly-cam")
    devices = []
    spd = d430_usb_speed(devices)
    usb = "\n".join(devices)
    if not usb:
        _, usb = sh(["lsusb"], timeout=5)
    present = _docker_status(image=True)
    if present is None:
        _, img = sh(["docker", "images", "-q", "drone-ros:vio"], timeout=10)
    else:
        img = "drone-ros:vio" if present else ""
    run = container_running()
    bel = belly_running()
    um = {u: (sh(["systemctl", "is-active", "-q", u], timeout=5)[0] == 0) for u in units}
    snap = {"t": time.time(), "usb": usb, "d430_speed": spd, "img": img, "running": run,
            "belly": bel, "wifi_ip": wifi, "units": um}
    with _STATIC_LOCK:
        _STATIC_CACHE.update(snap)
    return snap


def static_refresher():
    """Background daemon refreshing _STATIC_CACHE every 3 s (or immediately on _STATIC_WAKE)."""
    while True:
        try:
            _refresh_static_once()
        except Exception as e:  # noqa: BLE001
            print("static_refresher: %s" % e, flush=True)
        _STATIC_WAKE.wait(3.0)
        _STATIC_WAKE.clear()


def _static_snapshot():
    """Non-blocking snapshot for /flight (5 Hz) and /status (1 Hz): zero subprocesses on the hot path."""
    with _STATIC_LOCK:
        if _STATIC_CACHE["t"] > 0.0:
            return dict(_STATIC_CACHE)
    return _refresh_static_once()


def _static_info(units):
    now = time.time()
    with _STATIC_LOCK:
        if _STATIC_CACHE["t"] > 0.0 and now - _STATIC_CACHE["t"] <= 5.0 and set(units) == set(_STATIC_CACHE["units"].keys()):
            return dict(_STATIC_CACHE)
    return _refresh_static_once(units)


def _wrap_ros_env(script):
    """Run script directly when the container already carries vio_bench.sh's cached ROS env
    (--env-file data/.ros_env_*, ~0 s overhead); fall back to /ros_entrypoint.sh only when
    AMENT_PREFIX_PATH or ros2 is missing. Avoids the ~19.75 s re-sourcing stall under Nano
    flight CPU load (Flight #11, 2026-12-19)."""
    return (
        'if [ -n "${AMENT_PREFIX_PATH:-}" ] && command -v ros2 >/dev/null 2>&1; then\n'
        "%s\n"
        "else\n"
        "exec /ros_entrypoint.sh bash -c %s\n"
        "fi"
    ) % (script, shlex.quote(script))


def dexec(script, stdin_data=None, timeout=20, ros_env=False):
    """Run a shell snippet inside the VIO container.

    ros_env=False (default): plain `docker exec CONTAINER bash -c ...` (~0.2 s) for lightweight
    commands like `kill -INT` that do not need ROS setup.
    ros_env=True: skips `/ros_entrypoint.sh` when the container already has the cached ROS env
    from `vio_bench.sh --env-file` (falling back to `/ros_entrypoint.sh` only if absent) and sets
    `ROS2CLI_NO_DAEMON=1` so `ros2` CLI commands never stall waiting on a daemon.
    """
    cmd = ["docker", "exec"] + (["-i"] if stdin_data is not None else [])
    if ros_env:
        cmd += ["-e", "ROS2CLI_NO_DAEMON=1", CONTAINER, "bash", "-c", _wrap_ros_env(script)]
    else:
        cmd += [CONTAINER, "bash", "-c", script]
    try:
        p = subprocess.run(cmd, input=stdin_data, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, universal_newlines=True)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return -1, "timeout"


def allocate_rec_name(data_dir, now_utc=None):
    """Atomically reserve an unused `rec_YYYYMMDD_HHMMSS[_NN]` name in `data_dir` without creating
    the bag directory itself (`ros2 bag record` refuses to start if its output folder exists).

    The Jetson Nano has no RTC battery, so a reboot can reset the clock back to a date/second
    (e.g. 2026-12-09 10:36) whose bag folder already exists in `data_dir` (Flight #11 collision).
    This checks `os.path.lexists(bag_dir)` and atomically claims a hidden `.rec_lock_<name>` file
    with `O_CREAT | O_EXCL` so neither clock resets nor concurrent starts can collide or overwrite
    an older bag's sidecars. Returns `(name, lock_path)`.
    """
    ts = time.gmtime(time.time() if now_utc is None else float(now_utc))
    base = time.strftime("rec_%Y%m%d_%H%M%S", ts)
    os.makedirs(data_dir, exist_ok=True)
    candidates = [base] + ["%s_%02d" % (base, i) for i in range(2, 100)]
    for cand in candidates:
        bag_path = os.path.join(data_dir, cand)
        lock_path = os.path.join(data_dir, ".rec_lock_%s" % cand)
        if os.path.lexists(bag_path):
            continue
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        try:
            os.write(fd, ("%d\n" % os.getpid()).encode("ascii"))
        finally:
            os.close(fd)
        if os.path.lexists(bag_path):
            try:
                os.unlink(lock_path)
            except OSError:
                pass
            continue
        return cand, lock_path
    for _ in range(32):
        cand = "%s_%d_%s" % (base, os.getpid(), os.urandom(3).hex())
        bag_path = os.path.join(data_dir, cand)
        lock_path = os.path.join(data_dir, ".rec_lock_%s" % cand)
        if os.path.lexists(bag_path):
            continue
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        try:
            os.write(fd, ("%d\n" % os.getpid()).encode("ascii"))
        finally:
            os.close(fd)
        if os.path.lexists(bag_path):
            try:
                os.unlink(lock_path)
            except OSError:
                pass
            continue
        return cand, lock_path
    raise RuntimeError("could not allocate unique recording name in %s" % data_dir)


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
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return -1


def radio_line():
    """Last line of wfb_drone.sh's radio log (temperature, TX power, driver drops), "" without the radio."""
    lines = tail("/run/wfb/radio.log", 400).strip().splitlines()
    return lines[-1][:200] if lines else ""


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


_LOG = {"ino": None, "off": 0, "pub": None, "pub_hz": None, "stalls": 0, "usb": None,
        "usb2_fallback": False, "init": False, "ov_t": None, "lidar_pts": None, "lidar_bad": 0,
        "restarts": 0, "rest": "", "pub_t": 0.0, "lidar_t": 0.0}
_LOG_LOCK = threading.Lock()
# A report line older than this counts as "stopped" (rs_ir_pub.py writes one every 5 s, ydlidar_s2.py every 10 s, OpenVINS several a second)
CAM_LINE_S, LIDAR_LINE_S, OV_LINE_S = 15.0, 25.0, 10.0


def cam_health():
    """Last rs_ir_pub.py report and the OpenVINS state from the vio_bench.sh log. Read
    incrementally: the log grows ~4.5 KB/s (ZUPT/TIME lines), so the init line soon leaves any tail."""
    path = os.path.join(DATA, "vio_live.log")
    with _LOG_LOCK:
        s = _LOG
        try:
            st = os.stat(path)
        except OSError:
            return {"publisher": None, "pub_hz": None, "stalls": 0, "usb": None,
                    "usb2_fallback": False, "initialised": False, "ov_alive": False,
                    "lidar_pts": None, "lidar_bad": 0, "restarts_in_log": 0}
        if st.st_ino != s["ino"] or st.st_size < s["off"]:  # new log (Apply rewrites it)
            s.update(ino=st.st_ino, off=0, pub=None, pub_hz=None, stalls=0, usb=None,
                     usb2_fallback=False, init=False, ov_t=None, lidar_pts=None, lidar_bad=0,
                     restarts=0, rest="", pub_t=0.0, lidar_t=0.0)
        now = time.time()
        if st.st_size > s["off"]:
            initial_catchup = (s["off"] == 0)
            with open(path, "rb") as f:
                f.seek(s["off"])
                data = f.read(min(st.st_size - s["off"], 4000000))
            s["off"] += len(data)
            lines = (s["rest"] + data.decode("utf-8", "replace")).split("\n")
            s["rest"] = lines.pop()[-2000:]
            saw_ov = False
            t_line = st.st_mtime if initial_catchup else now
            for line in lines:
                if "lished " in line and "Hz" in line:
                    s["pub"] = line.strip()[-260:]
                    s["pub_t"] = t_line
                    m = re.search(r"lished\s+([0-9.]+)\s+Hz", line)
                    if m:
                        s["pub_hz"] = float(m.group(1))
                    ms = re.search(r"stalls\s+(\d+)", line)
                    if ms:
                        s["stalls"] = int(ms.group(1))
                elif "ydlidar_s2" in line and "pts/rev" in line:
                    mp = re.search(r"(\d+)\s+pts/rev,\s+\d+\s+packets,\s+(\d+)\s+bad", line)
                    if mp:
                        s["lidar_pts"] = int(mp.group(1))
                        s["lidar_t"] = t_line
                        s["lidar_bad"] = int(mp.group(2))
                elif "on USB " in line and "RealSense" in line:
                    mu = re.search(r"on USB ([0-9.]+):", line)
                    if mu:
                        s["usb"] = mu.group(1)
                        if not s["usb"].startswith("2"):
                            s["usb2_fallback"] = False
                elif "falling back to passive 15 fps" in line:
                    s["usb2_fallback"] = True
                elif "successful initialization" in line or "started from the external state" in line:
                    # the 2nd: OpenVINS with openvins-init-state.patch, started from the FC's state (--px4)
                    s["init"] = True
                    saw_ov = True
                elif "[TIME]:" in line or "[ZUPT]:" in line:
                    saw_ov = True
                elif "OPENVINS EXITED" in line:
                    s["restarts"] += 1
                    s["init"] = False
                    s["ov_t"] = None
                    saw_ov = False
            if saw_ov:
                s["ov_t"] = t_line
        ov_age = now - s["ov_t"] if s["ov_t"] is not None else 1e9
        ov_alive = bool(s["init"] and ov_age < 4.0)
        # the last line of a dead process must not read as good for ever
        pub_hz, lidar_pts = s["pub_hz"], s["lidar_pts"]
        if pub_hz is not None and now - s["pub_t"] > CAM_LINE_S:
            pub_hz = 0.0
        if lidar_pts is not None and now - s["lidar_t"] > LIDAR_LINE_S:
            lidar_pts = 0
        return {"publisher": s["pub"], "pub_hz": pub_hz, "stalls": s["stalls"], "usb": s["usb"],
                "usb2_fallback": s["usb2_fallback"], "initialised": bool(s["init"] and ov_age < OV_LINE_S), "ov_alive": ov_alive,
                "lidar_pts": lidar_pts, "lidar_bad": s["lidar_bad"], "restarts_in_log": s["restarts"]}


AUTO_LOG_STOP_DISARM_S = 8.0   # wait 8 s after disarm before auto-stopping (captures landing + stillness tail)
AUTO_LOG_AIRBORNE_M = 0.45     # backup airborne trigger when arming_state is absent (ignored when disarmed)


def detect_flight_state(vp, now=None):
    """Classify flight state from pos_supervisor .vio_px4.json -> ('flying'|'disarmed'|'unknown', why)."""
    if not isinstance(vp, dict):
        return "unknown", ""
    t_now = time.time() if now is None else float(now)
    ts = vp.get("t")
    if ts is None:
        return "unknown", ""
    try:
        if (t_now - float(ts)) > 3.0:
            return "unknown", ""
    except (TypeError, ValueError):
        return "unknown", ""
    fc = vp.get("fc") or {}
    st = fc.get("status") or {}
    try:
        st_fresh = float(st.get("age", 99.0)) < 3.0
    except (TypeError, ValueError):
        st_fresh = False
    arm_state = st.get("arming_state") if st_fresh else None
    if arm_state == 2:
        return "flying", "armed"
    if arm_state == 1:
        return "disarmed", "disarmed"
    rng = fc.get("rng") or {}
    try:
        rng_fresh = float(rng.get("age", 99.0)) < 3.0
        db = rng.get("dist_bottom")
        if rng_fresh and rng.get("dist_bottom_valid") and db is not None and float(db) > AUTO_LOG_AIRBORNE_M:
            return "flying", "airborne"
    except (TypeError, ValueError):
        pass
    return "unknown", ""


class Recorder:
    def __init__(self):
        self.lock = threading.RLock()
        self._sidecar_lock = threading.Lock()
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
        self.has_images = True
        self.auto_enabled = True
        self.auto_max_s = 600
        self.auto_images = False
        self.auto_started = False
        self._auto_disarmed_since = None
        self._auto_suppressed = False
        self._lock_path = None

    def _release_lock(self):
        lp = self._lock_path
        self._lock_path = None
        if lp:
            try:
                os.unlink(lp)
            except OSError:
                pass

    def active(self):
        with self.lock:
            return self.proc is not None and self.proc.poll() is None

    def set_auto_log(self, enabled=None, max_s=None, images=None):
        with self.lock:
            if max_s is not None:
                m_val = _num(max_s)
                if m_val is None:
                    return False, "bad max_s"
                self.auto_max_s = max(10, min(int(m_val), 3600))
            if enabled is not None:
                self.auto_enabled = bool(enabled)
                if self.auto_enabled:
                    self._auto_suppressed = False
            if images is not None:
                self.auto_images = bool(images)
            msg = "auto flight log %s (max %d s%s)" % (
                "ON" if self.auto_enabled else "OFF", self.auto_max_s,
                ", +IR" if self.auto_images else "")
        print(msg, flush=True)
        return True, msg

    def start(self, max_s, images=False, auto=False, reason=None):
        m_val = _num(max_s)
        if m_val is None:
            return False, "bad max_s"
        with self.lock:
            if self.active():
                return False, "already recording %s" % self.name
            if not container_running():
                return False, "VIO is not running: Apply first"
            free = shutil.disk_usage(DATA).free / 1e9
            if free < MIN_FREE_GB + 1:
                return False, "only %.1f GB free on the Jetson" % free
            name, lock_path = allocate_rec_name(DATA)
            self.name = name
            self._lock_path = lock_path
            self.max_s = max(10, min(int(m_val), 3600))
            self.marks = [(time.time(), "start")]
            if auto and reason:
                self.marks.append((time.time(), _sanitize_mark_label("auto_%s" % reason)))
            self.stop_reason = None
            self.bytes = 0
            self.auto_started = bool(auto)
            self._auto_disarmed_since = None
            args = read_json(os.path.join(DATA, ".vio_args.json")) or {}
            if args.get("mode") == "flight":
                self.topics = flight_topics(images)
            else:
                self.topics = TOPICS
            self.has_images = any("image_rect_raw" in t for t in self.topics)
            # Power cuts (no UPS since 2026-12-09): "resilient" = SQLite WAL + synchronous NORMAL, so a cut leaves
            # a consistent .db3 (the default journal mode can leave it unreadable); a small write cache, so a
            # cut loses seconds, not the 100 MiB default (minutes of a ~150 KB/s flight bag held in RAM).
            # The bag's metadata.yaml is only written on a clean stop: repair_cut_recordings() rebuilds it.
            # Skip /ros_entrypoint.sh when vio_bench.sh already injected the cached ROS env (--env-file),
            # eliminating the ~19.75 s startup stall observed in Flight #11 (2026-12-19), and disable the
            # ros2 CLI daemon so bag discovery begins immediately.
            cache = 20 * 1024 * 1024 if self.has_images else 1024 * 1024
            script = ("echo $$ > /data/.rec_pid; exec timeout -s INT %d ros2 bag record -o /data/%s "
                      "--storage-preset-profile resilient --max-cache-size %d %s "
                      "< /dev/null > /data/.rec_log 2>&1") % (self.max_s + 30, self.name, cache,
                                                              " ".join(self.topics))
            try:
                self.proc = subprocess.Popen(
                    ["docker", "exec", "-e", "ROS2CLI_NO_DAEMON=1", CONTAINER, "bash", "-c",
                     _wrap_ros_env(script)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._release_lock()
                self.name = None
                raise
            self.t0 = time.time()
            self.t_writing = None  # when the bag first has image data in it (watch() sets it)
            print("recording %s (max %d s%s)" % (self.name, self.max_s, ", auto" if auto else ""), flush=True)
            return True, self.name

    def mark(self, label):
        clean_label = _sanitize_mark_label(label)
        with self.lock:
            if not self.active():
                return False, "not recording"
            self.marks.append((time.time(), clean_label))
            if self.t_writing is not None:
                threading.Thread(target=self.write_sidecar, args=("unfinished: power cut or crash before Stop",),
                                 daemon=True).start()
            return True, "%s at %.1f s" % (clean_label, time.time() - self.t0)

    def stop(self, reason="button"):
        with self.lock:
            if not self.active():
                return False, "not recording"
            was_auto = self.auto_started
            self.auto_started = False
            self._auto_disarmed_since = None
            if reason == "button":
                if was_auto or detect_flight_state(state_file(".vio_px4.json"))[0] == "flying":
                    self._auto_suppressed = True
            self.stop_reason = reason
            self.marks.append((time.time(), "stop"))
            if not isinstance(self.proc, _Dead):
                # ros_env=False (default): plain `docker exec bash -c` (~0.2 s) instead of
                # `/ros_entrypoint.sh` (~19.75 s), fixing the 28 s auto-stop delay from Flight #11.
                dexec('pid=$(cat /data/.rec_pid 2>/dev/null); [ -n "$pid" ] && kill -INT "$pid" 2>/dev/null || true',
                      timeout=10)
                try:
                    self.proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    dexec('pid=$(cat /data/.rec_pid 2>/dev/null); [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true',
                          timeout=10)
                    try:
                        self.proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
            # .rec_pid is `timeout`, not ros2 bag: if that wrapper or the docker exec died on its own ("recorder
            # exited by itself"), the bag recorder kept running with no time limit (2026-12-09 test). Stop any
            # recorder still writing this folder. pkill runs directly under docker exec (no bash -c around it,
            # whose command line would match the pattern too).
            pat = "ros2 bag record -o /data/%s " % self.name
            for sig, wait_s in (("-INT", 15), ("-KILL", 5)):
                if not self._recorder_alive(pat):
                    break
                subprocess.run(["docker", "exec", CONTAINER, "pkill", sig, "-f", pat], timeout=10,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for _ in range(wait_s):
                    time.sleep(1)
                    if not self._recorder_alive(pat):
                        break
            dur = time.time() - self.t0
            self.write_sidecar(reason, dur)
            self.bytes = du(os.path.join(DATA, self.name))
            self.last = {"name": self.name, "duration_s": round(dur, 1), "bytes": self.bytes, "stop": reason,
                         "marks": [[round(t - self.t0, 2), l] for t, l in self.marks]}
            print("recording %s stopped (%s): %.0f s, %.2f GB" % (self.name, reason, dur, self.bytes / 1e9),
                  flush=True)
            self.proc = None
            self._release_lock()
            return True, self.last

    @staticmethod
    def _recorder_alive(pat):
        try:
            return subprocess.run(["docker", "exec", CONTAINER, "pgrep", "-f", pat], timeout=10,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def write_sidecar(self, stop, dur=None):
        """marks.csv, meta.json and the config yamls into the bag folder. Written once the bag has data (the
        folder must not exist before ros2 bag record makes it), again on every mark and at Stop, so a recording
        cut by a power loss still says what it was."""
        with self.lock:
            name = self.name
            t0 = self.t0
            marks_snap = list(self.marks)
            topics_snap = list(self.topics)
        if not name or t0 is None:
            return
        bag_dir = os.path.join(DATA, name)
        if not os.path.isdir(bag_dir):
            return
        dur = time.time() - t0 if dur is None else dur
        marks = "t_unix,label\n" + "".join("%.3f,%s\n" % (t, _sanitize_mark_label(lbl)) for t, lbl in marks_snap)
        meta = json.dumps({"name": name, "duration_s": round(dur, 1), "stop": stop, "t_start": t0,
                           "topics": topics_snap, "vio_args": read_json(os.path.join(DATA, ".vio_args.json"))},
                          indent=1)
        d = "/data/" + name
        # the bag folder is root's (the container makes it): write through the container, but with one plain
        # docker exec (~0.5 s) and no /ros_entrypoint.sh, which costs ~10 s per call under OpenVINS (2026-12-09:
        # two of those per write stalled the safety thread 25 s and made a 20 s recording stop at 49 s).
        # Each file goes to .tmp, is fsync'ed, then renamed, so a cut leaves the old or the new file, never half.
        files = {d + "/marks.csv": marks, d + "/meta.json": meta}
        py = ("import json,os,sys,glob,shutil\n"
              "if not os.path.isdir(%r):\n"
              "    sys.exit(0)\n"
              "for p,c in json.load(sys.stdin).items():\n"
              "    f=open(p+'.tmp','w'); f.write(c); f.flush(); os.fsync(f.fileno()); f.close(); os.replace(p+'.tmp',p)\n"
              "for y in glob.glob('/config/*.yaml'):\n"
              "    shutil.copy(y, %r)\n"
              "try:\n"
              "    if os.path.isfile('/data/.rec_log'):\n"
              "        shutil.copy('/data/.rec_log', %r + '/rec.log')\n"
              "except OSError:\n"
              "    pass\n" % (d, d, d))
        with self._sidecar_lock:
            try:
                subprocess.run(["docker", "exec", "-i", CONTAINER, "python3", "-c", py], input=json.dumps(files),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, universal_newlines=True)
            except subprocess.TimeoutExpired:
                print("sidecar write timed out for %s" % name, flush=True)

    def step_auto_log(self, vio_running, vio_args, vp, now=None):
        """Auto-start a fixed-duration flight bag on arm/takeoff, and auto-stop 8 s after disarm."""
        t_now = time.time() if now is None else float(now)
        fstate, fwhy = detect_flight_state(vp, now=t_now)
        with self.lock:
            if fstate == "disarmed":
                self._auto_suppressed = False
            flight_mode = bool(vio_running and isinstance(vio_args, dict) and vio_args.get("mode") == "flight")
            if self.auto_enabled and flight_mode and not self.active() and not self._auto_suppressed and fstate == "flying":
                ok, msg = self.start(self.auto_max_s, images=self.auto_images, auto=True, reason=fwhy)
                if ok:
                    print("auto flight log started (%s): %s" % (fwhy, msg), flush=True)
                return "started" if ok else "start_failed"
            if self.active() and self.auto_started:
                if fstate == "disarmed":
                    if self._auto_disarmed_since is None:
                        self._auto_disarmed_since = t_now
                    elif (t_now - self._auto_disarmed_since) >= AUTO_LOG_STOP_DISARM_S:
                        self.stop("auto: disarmed")
                        return "stopped"
                else:
                    self._auto_disarmed_since = None
        return "noop"

    def watch(self):
        """Safety stops, automatic flight-log trigger, and dead-recorder cleanup."""
        while True:
            time.sleep(1.0)
            try:
                with self.lock:
                    auto_check = bool(self.auto_enabled or self.auto_started)
                if auto_check:
                    v_run = _static_snapshot()["running"]
                    v_args = read_json(os.path.join(DATA, ".vio_args.json"))
                    self.step_auto_log(v_run, v_args, state_file(".vio_px4.json"))
                with self.lock:
                    proc = self.proc
                    if proc is None:
                        continue
                    if proc.poll() is not None:
                        # died by itself (container stopped, ...): tidy up like a normal stop (marks, meta)
                        self.proc = _Dead()
                        self.stop("recorder exited by itself")
                        continue
                    name_snap = self.name
                    t0_snap = self.t0
                    max_s_snap = self.max_s
                    has_images_snap = self.has_images
                    need_writing = (self.t_writing is None)
                el = time.time() - t0_snap
                if need_writing:
                    # ros2 bag record takes ~1.5-4 s to start under OpenVINS once /ros_entrypoint.sh is
                    # skipped (cached ROS env): tell the GUI when the bag folder actually has data.
                    bag_dir = os.path.join(DATA, name_snap)
                    b = du(bag_dir) if os.path.isdir(bag_dir) else 0
                    thresh = 2e6 if has_images_snap else 150e3  # 2 MB for IR bags (~9 MB/s), 150 KB for telemetry (~120 KB/s)
                    if b > thresh:
                        with self.lock:
                            if self.proc is proc and self.t_writing is None:
                                self.t_writing = time.time()
                                self.marks.append((self.t_writing, "writing"))
                                print("recorder writing after %.1f s" % (self.t_writing - self.t0), flush=True)
                                threading.Thread(target=self.write_sidecar,
                                                 args=("unfinished: power cut or crash before Stop",),
                                                 daemon=True).start()
                if int(el) % 3 == 0:
                    b_cur = du(os.path.join(DATA, name_snap))
                    with self.lock:
                        if self.proc is proc:
                            self.bytes = b_cur
                free = shutil.disk_usage(DATA).free / 1e9
                mem = mem_avail_mb()
                if el > max_s_snap:
                    self.stop("max %d s reached" % max_s_snap)
                elif free < MIN_FREE_GB:
                    self.stop("disk: %.1f GB free" % free)
                elif 0 <= mem < MIN_MEM_MB:
                    self.stop("memory: %.0f MB available" % mem)
            except Exception as e:  # noqa: BLE001 - never let the safety thread die
                print("watch: %s" % e, flush=True)

    def status(self):
        with self.lock:
            base = {"auto_log": self.auto_enabled, "auto_max_s": self.auto_max_s,
                    "auto_images": self.auto_images, "auto_started": self.auto_started}
            if self.active():
                base.update({"active": True, "name": self.name, "elapsed": round(time.time() - self.t0, 1),
                             "writing": self.t_writing is not None,
                             "max_s": self.max_s, "bytes": self.bytes,
                             "marks": [[round(t - self.t0, 2), l] for t, l in self.marks]})
                return base
            base.update({"active": False, "last": self.last})
            return base


def repair_cut_recordings(rec):
    """A power cut during a recording leaves rec_<t>/ without metadata.yaml (ros2 bag writes it only on a clean
    stop), so the laptop's readers refuse the bag. Once the VIO container is up after boot, rebuild it with
    ros2 bag reindex (which also folds a leftover SQLite WAL back in) and mark meta.json "stop" as a power cut.
    Runs once per bench_ctl start; skips the active recording and any folder a ros2 bag record still writes.
    No file-age test: after a cut the Jetson's clock can come up behind the files' times (no RTC battery)."""
    for _ in range(120):  # up to 1 h for the container (VIO may be off on the bench)
        if container_running():
            break
        time.sleep(30)
    else:
        return
    try:
        names = sorted(n for n in os.listdir(DATA) if n.startswith("rec_"))
    except OSError:
        return
    for n in names:
        if not _SAFE_REC_RE.match(n) or ".." in n:
            continue
        d = os.path.join(DATA, n)
        if os.path.isfile(os.path.join(d, "metadata.yaml")):  # done meanwhile (an earlier bench_ctl's repair)
            continue
        try:
            files = os.listdir(d)
        except OSError:
            continue
        if "metadata.yaml" in files or not any(f.endswith(".db3") for f in files):
            continue
        if (rec.active() and n == rec.name) or Recorder._recorder_alive("ros2 bag record -o /data/%s " % n):
            continue
        # 1) fold the SQLite WAL a cut leaves behind into the .db3 (a plain open + checkpoint), 2) reindex in a
        # scratch folder holding only the .db3 files: Humble's reindex tries every file in the folder as a bag
        # and gives up on our yamls ("No storage could be initialized"), 3) move metadata.yaml back.
        qn = shlex.quote(n)
        rc, out = dexec("set -e; exec 9>/data/.reindex.lock; flock 9; cd /data/%s; [ -f metadata.yaml ] && exit 0; tmp=/data/.reindex_%s; rm -rf \"$tmp\"; mkdir \"$tmp\"; "
                        "for f in *.db3; do python3 -c \"import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); "
                        "c.execute('PRAGMA wal_checkpoint(TRUNCATE)'); c.close()\" \"$f\"; ln \"$f\" \"$tmp/$f\"; done; "
                        "ros2 bag reindex \"$tmp\" -s sqlite3; mv \"$tmp/metadata.yaml\" .; rm -rf \"$tmp\"" % (qn, qn),
                        timeout=600, ros_env=True)
        meta = read_json(os.path.join(d, "meta.json")) or {"name": n}
        meta["stop"] = "power cut or crash (metadata rebuilt by ros2 bag reindex at boot%s)" % (
            "" if rc == 0 else ", reindex FAILED rc %s" % rc)
        try:
            subprocess.run(["docker", "exec", "-i", CONTAINER, "bash", "-c", "cat > /data/%s/meta.json" % qn],
                           input=json.dumps(meta, indent=1), timeout=15, universal_newlines=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            pass
        print("repaired cut recording %s: reindex rc %s %s" % (n, rc, out.strip()[-200:]), flush=True)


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
        with open(path) as fp:
            return json.load(fp)
    except (OSError, ValueError):
        return None


def resolve_lidar_map(req, data_dir=None):
    """Resolve requested lidar_map to ('auto' | 'none' | '<existing>.npz', None) or (None, err_msg).

    vio_autostart.py sends {"lidar_map": "", "autostart": True} on boot whenever .lidar_map_pick is missing
    or holds a non-file token such as "auto" or "none". Consult .lidar_map_pick in that case so headless boot
    preserves explicit "none" opt-out and defaults to "auto" (Auto-Map) otherwise. Legacy non-autostart
    callers omitting lidar_map or sending "" also get "auto"; explicit "none" disables saved-map search.
    """
    ddir = DATA if data_dir is None else data_dir
    raw_lmap = req.get("lidar_map", "auto")
    lmap = str("auto" if raw_lmap is None else raw_lmap).strip()
    if lmap == "":
        if req.get("autostart"):
            pick_path = os.path.join(ddir, ".lidar_map_pick")
            try:
                with open(pick_path) as pf:
                    picked = str((json.load(pf) or {}).get("lidar_map") or "").strip().lower()
                if picked == "none":
                    return "none", None
            except (OSError, ValueError):
                pass
        return "auto", None
    if lmap.lower() in ("auto", "none"):
        return lmap.lower(), None
    if (os.path.basename(lmap) != lmap or ".." in lmap or lmap.endswith(".tmp.npz")
            or not _SAFE_MAP_RE.match(lmap) or not os.path.isfile(os.path.join(ddir, lmap))):
        return None, "bad lidar_map: %s" % lmap
    return lmap, None


def fc_armed():
    """True when the running stack said within the last 5 s that the FC is armed. A dead stack says nothing, so it can be started in flight."""
    v = state_file(".vio_px4.json")
    fc_d = v.get("fc") if isinstance(v, dict) and isinstance(v.get("fc"), dict) else {}
    st_fc = fc_d.get("status") if isinstance(fc_d.get("status"), dict) else {}
    return bool(isinstance(v, dict) and _num(v.get("age"), 99.0) < 5.0
                and _num(st_fc.get("age"), 99.0) < 5.0 and st_fc.get("arming_state") == 2)


class Vio:
    def __init__(self):
        self.lock = threading.Lock()
        self.msg = ""

    def apply(self, req, rec):
        if not isinstance(req, dict):
            return False, "bad settings"
        if fc_armed():
            return False, "FC is ARMED: a restart takes position, lidar and RTH away for about 30 s. Disarm first"
        if rec.active():
            return False, "recording: stop it first"
        exp_f = _num(req.get("exposure", 0))
        gain_f = _num(req.get("gain", 160))
        if exp_f is None or gain_f is None:
            return False, "bad settings"
        exp = int(exp_f)
        gain = int(gain_f)
        calib = req.get("calib", "kalibr")
        if calib not in ("kalibr", "factory") or not (exp == 0 or 20 <= exp <= 33000) or not (16 <= gain <= 248):
            return False, "bad settings"
        mode = req.get("mode", "bench")
        if mode not in ("bench", "flight"):
            return False, "bad mode"
        lmap, lerr = resolve_lidar_map(req)
        if lerr is not None:
            return False, lerr
        depth = bool(req.get("depth", True))
        alt = bool(req.get("alternate", True)) and depth
        rs = "--exposure %d --gain %d" % (exp, gain) if exp else "--exposure 0"
        if not depth:
            rs += " --no-depth"
        elif alt:
            rs += " --alternate"  # 30 fps, projector on every other frame: active depth (rs_ir_pub.py)
        else:
            rs += " --no-alternate"
        with self.lock:
            try:
                open(APPLY_MARK, "w").close()
                os.remove(USER_STOP)
            except OSError:
                pass
            if container_running():
                sh(["docker", "stop", "-t", "5", CONTAINER], timeout=30)
            for _ in range(20):
                if not container_running():
                    break
                time.sleep(0.5)
            args = {"exposure": exp, "gain": gain, "calib": calib, "rs": rs, "t": time.time(), "mode": mode,
                    "lidar": bool(req.get("lidar", True)), "alternate": alt,
                    "supervisor": bool(req.get("supervisor", mode == "flight")),
                    "lidar_map": lmap}
            with open(os.path.join(DATA, ".vio_args.json"), "w") as _af:
                json.dump(args, _af)
            if not req.get("autostart"):
                # a person's map pick (console / GUI, "auto" / "none" included) survives reboots: vio_autostart.py
                # starts the boot VIO with it. Its own /apply (autostart: true) must not overwrite it.
                with open(os.path.join(DATA, ".lidar_map_pick"), "w") as f:
                    json.dump({"lidar_map": lmap, "t": time.time()}, f)
            # vio_view's reset at 30 m from the start would cut a 100 m field walk: off here; the
            # 5 m/s speed reset stays (walking is ~1.5 m/s)
            if mode == "flight":
                # the drone: --px4 picks the drone's own Kalibr + IMU files, obstacles on, 2.5 m/s VIO reset.
                # Only pass --lidar-map to vio_bench.sh for an explicit saved .npz file (vio_bench.sh checks -f);
                # when lmap is "auto" or "none", pos_supervisor.py reads .vio_args.json and runs Auto-Map / SelfMap.
                m_arg = (" --lidar-map %s" % shlex.quote(lmap)) if (lmap not in ("", "auto", "none") and args["lidar"]) else ""
                cmd = ("./vio_bench.sh --px4%s%s%s --rs %s --view '--reset-dist 0' > data/vio_live.log 2>&1"
                       % (" --lidar" if args["lidar"] else "", " --supervisor" if args["supervisor"] else "", m_arg, shlex.quote(rs)))
            else:
                cmd = ("./vio_bench.sh --calib %s --rs %s --view '--reset-dist 0' > data/vio_live.log 2>&1"
                       % (shlex.quote(calib), shlex.quote(rs)))
            subprocess.Popen(["setsid", "sh", "-c", cmd], cwd=WS, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            _invalidate_static(running=True)
            self.msg = "started: %s" % rs
            print("VIO %s" % cmd, flush=True)
            return True, "VIO starting (%s, %s, %s): hold still" % (mode, rs, calib if mode == "bench" else "drone kalibr")

    def stop(self, rec):
        if fc_armed():
            return False, "FC is ARMED: disarm before stopping VIO"
        if rec.active():
            rec.stop("VIO stopped")
        open(USER_STOP, "w").close()  # before the stop, so vio_autostart.py never sees a "crash"
        rc, out = sh(["docker", "stop", "-t", "5", CONTAINER], timeout=30)
        _invalidate_static(running=False)
        return rc == 0, out.strip() or "stopped"

    def shutdown(self, rec):
        """Cleanly stop recording + VIO, sync ext4, and power off when passwordless /sbin/poweroff is configured."""
        if fc_armed():
            return {"ok": False, "msg": "FC is ARMED: disarm before shutting down the Jetson"}
        rc_s, _ = sh(["sudo", "-n", "-l", "/sbin/poweroff"], timeout=5)
        if rc_s != 0:
            return {"ok": False, "needs_sudo": True, "msg": "Jetson sudo password required for /sbin/poweroff"}
        if rec.active():
            rec.stop("Jetson shutdown")
        try:
            open(USER_STOP, "w").close()
        except OSError:
            pass
        if container_running():
            sh(["docker", "stop", "-t", "5", CONTAINER], timeout=25)
        _invalidate_static(running=False)
        sh(["sync"], timeout=10)
        subprocess.Popen(["setsid", "sh", "-c", "sleep 1; sync; sudo -n /sbin/poweroff"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
        print("shutdown requested -> powering off in 1 s", flush=True)
        return {"ok": True, "msg": "Jetson shutting down (wait ~10 s for LED off before unplugging battery)"}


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
            with open("/sys/class/thermal/thermal_zone%d/temp" % z) as f:
                temps.append(int(f.read()) / 1000.0)
        except (OSError, ValueError):
            pass
    return {"load": os.getloadavg()[0], "mem_mb": round(mem_avail_mb()), "temp_c": max(temps) if temps else None,
            "disk_free_gb": round(shutil.disk_usage(DATA).free / 1e9, 1), "time": time.time()}


def lidar_maps():
    """Available scan_loc .npz maps in ~/drone_ws/data, sorted by name (excludes hidden/temp atomic saves)."""
    try:
        return sorted(n for n in os.listdir(DATA)
                      if not n.startswith(".") and n.endswith(".npz") and not n.endswith(".tmp.npz")
                      and os.path.isfile(os.path.join(DATA, n)))
    except OSError:
        return []


def _ir_gst_args(dest_ip, out_port, kbps, slice_mb=0):
    """Build gst-launch-1.0 pipeline args: Jetson NVMM hardware block on L4T, x264enc fallback elsewhere.
    slice_mb > 0 cuts each picture into slices: a lost packet then spoils a strip instead of the whole picture."""
    if os.path.exists("/etc/nv_tegra_release"):
        pipe = ("tcpserversrc host=127.0.0.1 port=%d ! rawvideoparse format=gray8 width=640 height=480 "
                "framerate=15/1 ! videoconvert ! video/x-raw,format=I420 ! nvvidconv "
                "! video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h264enc bitrate=%d control-rate=1 "
                "iframeinterval=%d idrinterval=%d insert-sps-pps=true preset-level=1 maxperf-enable=1 %s"
                "! h264parse config-interval=-1 ! rtph264pay pt=96 mtu=1300 config-interval=-1 "
                "! udpsink host=%s port=%d sync=false async=false"
                % (IR_TAP_PORT, kbps * 1000, IR_GOP, IR_GOP,
                   "bit-packetization=false slice-header-spacing=%d " % slice_mb if slice_mb > 0 else "", dest_ip, out_port))
    else:
        pipe = ("tcpserversrc host=127.0.0.1 port=%d ! rawvideoparse format=gray8 width=640 height=480 "
                "framerate=15/1 ! videoconvert ! video/x-raw,format=I420 "
                "! x264enc bitrate=%d tune=zerolatency speed-preset=ultrafast key-int-max=%d "
                "! h264parse config-interval=-1 ! rtph264pay pt=96 mtu=1300 config-interval=-1 "
                "! udpsink host=%s port=%d sync=false async=false" % (IR_TAP_PORT, kbps, IR_GOP, dest_ip, out_port))
    return ["gst-launch-1.0", "-q"] + pipe.split(" ")


def _stop_proc(p):
    if p is None or p.poll() is not None:
        return
    try:
        p.terminate()
        p.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            p.kill()
            p.wait(timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass


def ir_encoder():
    """Hardware H.264 of the left IR (ir_tap.py in the VIO container sends raw GRAY8 frames to
    127.0.0.1:5610) -> RTP -> UDP 5601 on the laptop (10.5.0.1 when wfb-tun exists, else the active
    polling client IP with age < 10 s: 600 kbps on Wi-Fi and wfb, 1000 kbps on cable). Stops cleanly as
    soon as the client expires or changes IP so zero packets are sent into thin air."""
    # Encoders left by an earlier bench_ctl (Sync kills it by MainPID; its gst child lived on as an orphan
    # holding port 5610, so every new one failed to bind and was relaunched each second, 2026-12-03).
    # The bracket keeps pgrep from matching its own command line.
    subprocess.run("pgrep -f '[t]cpserversrc host=127.0.0.1 port=%d' | xargs -r kill" % IR_TAP_PORT, shell=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc = None
    cur_cfg = None
    slice_mb, errors = IR_SLICE_MB, 0
    while True:
        dest_ip, kbps, _wfb = video_target()
        want_cfg = (dest_ip, kbps) if dest_ip else None
        if proc is not None and proc.poll() is not None:
            if proc.returncode != 0 and slice_mb > 0:  # 0 = ir_tap.py went away (EOS)
                errors += 1
                if errors >= 2:
                    print("ir encoder: failed twice, going on without slices", flush=True)
                    slice_mb = 0
            proc, cur_cfg = None, None
            time.sleep(0.25)
        if want_cfg != cur_cfg:
            _stop_proc(proc)
            proc, cur_cfg = None, None
        if want_cfg is None:
            time.sleep(0.25)
            continue
        if proc is None:
            try:
                proc = subprocess.Popen(_ir_gst_args(dest_ip, IR_OUT_PORT, kbps, slice_mb), stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                cur_cfg = want_cfg
            except Exception as e:  # noqa: BLE001
                print("ir encoder: %s" % e, flush=True)
                proc, cur_cfg = None, None
                time.sleep(1.0)
                continue
        time.sleep(0.25)


def relay_loop(ctl_fd, in_port, out_port, tun_path):
    """Forward the belly RTP packets from 127.0.0.1:in_port to the address last written to ctl_fd (one per line, "-" =
    nobody); returns when ctl_fd closes. Lets go of in_port while the wfb tunnel exists: wfb_tx reads it then."""
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        tx.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262144)
    except OSError:
        pass
    rx, ip, rest, t_check, t_bind = None, None, b"", -1.0, -1.0
    try:
        while True:
            now = time.monotonic()
            if now - t_check >= 0.1:
                t_check = now
                tun = os.path.exists(tun_path)
                if tun and rx is not None:
                    rx.close()
                    rx = None
                elif not tun and rx is None and now >= t_bind:
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    try:
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
                        s.setblocking(False)
                        s.bind(("127.0.0.1", in_port))
                        rx = s
                    except OSError:
                        s.close()
                        t_bind = now + 1.0
            ready = select.select([ctl_fd] + ([rx] if rx is not None else []), [], [], 0.1)[0]
            if ctl_fd in ready:
                data = os.read(ctl_fd, 4096)
                if not data:
                    return
                lines = (rest + data).split(b"\n")
                rest = lines.pop()
                if lines:
                    want = lines[-1].decode("ascii", "replace").strip()
                    ip = want if want not in ("", "-") else None
            if rx is not None and rx in ready:
                for _ in range(64):  # a whole I-frame per wake-up, then look at ctl_fd again
                    try:
                        pkt = rx.recv(65535)
                    except OSError:
                        break
                    if ip:
                        try:
                            tx.sendto(pkt, (ip, out_port))
                        except OSError:
                            pass
    finally:
        tx.close()
        if rx is not None:
            rx.close()


def _start_relay(own_process=True):
    """-> (process or thread, fd to write the address to)"""
    args = (BELLY_IN_PORT, BELLY_OUT_PORT, WFB_TUN)
    if own_process:
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--relay-child", "--belly-in-port", str(args[0]),
                              "--belly-port", str(args[1]), "--wfb-tun-path", args[2]],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return p, p.stdin.fileno()
    r, w = os.pipe()
    t = threading.Thread(target=relay_loop, args=(r,) + args, daemon=True)
    t.start()
    return t, w


def belly_relay():
    """When wfb-tun is absent (Wi-Fi or cable mode), forward belly-cam.service's RTP H.264 from 127.0.0.1:5602 to
    (active_client_ip, 5600), ONLY while client age < 10 s. The packets go through a process of their own (relay_loop):
    as a thread here, every recv and send had to win the interpreter lock back from the HTTP, log and check threads, up to
    5 ms each time (docs/wfb-field.md has the numbers). This thread only tells it the address. If the process
    dies 3 times within 5 s of its start, the same loop runs as a thread."""
    child, fd, sent, t0, quick = None, -1, None, 0.0, 0
    while True:
        dead = child is not None and (child.poll() is not None if hasattr(child, "poll") else not child.is_alive())
        if child is None or dead:
            if dead:
                quick = quick + 1 if time.monotonic() - t0 < 5.0 else 0
                print("belly relay stopped, starting it again", flush=True)
                if hasattr(child, "poll"):
                    child.stdin.close()
                else:
                    os.close(fd)
                time.sleep(0.5)
            try:
                child, fd = _start_relay(own_process=quick < 3)
            except OSError as e:
                print("belly relay: %s" % e, flush=True)
                child, quick = None, 3
                time.sleep(1.0)
                continue
            sent, t0 = None, time.monotonic()
        want = active_client()[0] or "-"
        if want != sent:
            try:
                os.write(fd, (want + "\n").encode("ascii"))
                sent = want
            except OSError:
                pass
        time.sleep(0.1)


def belly_running():
    # the camera's own pipeline: "nvv4l2h264enc" also matched the IR encoder, so a dead belly camera read as running
    rc, out = sh(["pgrep", "-f", "[v]4l2src device="], timeout=5)
    return rc == 0


def belly_mkv_health(belly_dir=None, now=None, zero_age_s=5.0, stale_s=10.0):
    """Detect stalled belly-cam.service gst-launch-1.0 after a large clock jump (2026-12-16: jumping
    Jetson clock +7 days left belly_*.mkv stuck at 0 B while systemctl still showed active/running).
    Returns (level, detail)."""
    d = belly_dir if belly_dir is not None else os.path.join(DATA, "belly")
    if not os.path.isdir(d):
        return "ok", "running"
    newest = None
    try:
        for fn in os.listdir(d):
            if not (fn.startswith("belly_") and fn.endswith(".mkv")):
                continue
            p = os.path.join(d, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if newest is None or st.st_mtime > newest[1]:
                newest = (fn, st.st_mtime, st.st_size)
    except OSError:
        return "ok", "running"
    if newest is None:
        return "ok", "running"
    fn, mt, sz = newest
    t_now = time.time() if now is None else float(now)
    age = t_now - mt
    if sz == 0 and age >= zero_age_s:
        return "warn", "stalled: %s stuck at 0 B for %.0f s (clock jump? restart belly-cam)" % (fn, age)
    if age >= stale_s:
        return "warn", "stalled: %s unchanged for %.0f s (clock jump? restart belly-cam)" % (fn, age)
    return "ok", "running (%s, %.1f MB)" % (fn, sz / 1e6)


def wifi_power_save():
    rc, out = sh(["iw", "dev", WIFI_IF, "get", "power_save"], timeout=3)
    if rc != 0:
        return None
    low = out.lower()
    return "on" if "on" in low.split() else ("off" if "off" in low.split() else None)


def state_file(name):
    """A state JSON written by a node in the container (/dev/shm/drone_vio first, fallback /data)."""
    o = read_json(os.path.join(SHM_DIR, name))
    if not isinstance(o, dict):
        o = read_json(os.path.join(DATA, name))
    if not isinstance(o, dict):
        return None
    t_val = _num(o.get("t"))
    o["age"] = round(time.time() - t_val, 2) if t_val is not None else 999.0
    return o


def flight_state():
    st = _static_snapshot()
    ch = cam_health()
    bf = read_json("/run/lock/belly_flow.json")  # belly_flow.py (host): tracker fps / inliers / ms
    if isinstance(bf, dict):
        t_bf = _num(bf.get("t"))
        bf["age"] = round(time.time() - t_bf, 2) if t_bf is not None else 999.0
    else:
        bf = None
    obs, link = state_file(".obstacles.json"), state_file(".lidar_link.json")
    if obs is not None and link is not None and link["age"] < 5.0:
        obs["lidar_bad_pct"] = _num(link.get("bad_pct"))
    return {"vio_px4": state_file(".vio_px4.json"), "obstacles": obs,
            "offboard": state_file(".offboard.json"),
            "ir_texture": state_file(".ir_texture.json"),
            "pad_fix": state_file(".pad_fix.json"),
            "belly_flow": bf,
            "jetson_clock_s": round(time.time(), 3),
            "vio_args": read_json(os.path.join(DATA, ".vio_args.json")), "running": st["running"],
            "cam": {"pub_hz": ch["pub_hz"], "stalls": ch["stalls"], "usb": ch["usb"],
                    "usb2_fallback": ch["usb2_fallback"], "initialised": ch["initialised"],
                    "ov_alive": ch["ov_alive"]}}


def proxy_offboard(path, req, timeout=3.0, base_url=None):
    """Forward Mission / RTH / Home IPC requests to local offboard_node.py (:14680). Never arms FC."""
    url = (base_url or OFFBOARD_URL).rstrip("/") + path
    body = json.dumps(req if isinstance(req, dict) else {}).encode("utf-8")
    r = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            try:
                obj = json.loads(raw) if raw else {"ok": True, "msg": "ok", "state": "OK"}
            except ValueError:
                obj = {"ok": True, "msg": raw[:200], "state": "OK"}
            return int(getattr(resp, "status", 200)), obj
    except urllib.error.HTTPError as e:
        raw = ""
        try:
            raw = e.read().decode("utf-8", "replace")
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                obj = {"ok": False, "msg": raw[:200] or str(e), "state": "ERROR"}
        except Exception:  # noqa: BLE001
            obj = {"ok": False, "msg": raw[:200] or str(e), "state": "ERROR"}
        finally:
            try:
                e.close()
            except Exception:  # noqa: BLE001
                pass
        return int(e.code), obj
    except (urllib.error.URLError, OSError, ValueError) as e:
        return 503, {"ok": False, "msg": "offboard_node not reachable (%s)" % e, "state": "OFFLINE"}


def eval_vio_check(v, ch):
    """Evaluate VIO -> FC (pos_supervisor / vio_px4) pre-flight check level and detail string.
    pos_supervisor intentionally publishes 0 Hz (source='none') while still on the ground in OpenVINS
    ZUPT (lidar is also disabled < 0.35 m HAGL) or while vio_q < 50; distinguish healthy ground ZUPT
    from a real camera/OpenVINS/DDS failure."""
    if not isinstance(v, dict):
        return "fail", "no state (missing)"
    age = _num(v.get("age"))
    if age is None or age > 2:
        return "fail", "no state (%s)" % ("missing age" if age is None else "%.0f s old" % age)
    if v.get("waiting_fc"):
        return "fail", "%.1f Hz, lag %s ms, q %s, session %s; waiting for PX4 vehicle_attitude" % (
            _num(v.get("rate_hz"), 0.0), v.get("lag_ms"), v.get("q"), v.get("session"))
    is_sup = v.get("source") is not None
    rate = _num(v.get("rate_hz"), 0.0)
    q_num = _num(v.get("q"))
    q = int(q_num) if q_num is not None else None
    src = v.get("source")
    pub_hz = _num((ch or {}).get("pub_hz")) if isinstance(ch, dict) else None
    cam_bad = pub_hz is not None and pub_hz < 5.0
    ov_alive = bool((ch or {}).get("ov_alive")) if isinstance(ch, dict) else False
    fc = v.get("fc") if isinstance(v.get("fc"), dict) else {}
    land = fc.get("land") if isinstance(fc.get("land"), dict) else {}
    ekf = fc.get("ekf") if isinstance(fc.get("ekf"), dict) else {}
    rng = fc.get("rng") if isinstance(fc.get("rng"), dict) else {}
    dist_b = _num(rng.get("dist_bottom"))
    on_ground = bool(
        (land.get("landed") and _num(land.get("age"), 99.0) < 5.0)
        or (ekf.get("cs_vehicle_at_rest") and _num(ekf.get("age"), 99.0) < 5.0)
        or (dist_b is not None and dist_b < 0.35 and _num(rng.get("age"), 99.0) < 5.0)
    )
    if is_sup and src == "none" and not cam_bad and ov_alive and on_ground:
        if (v.get("session") or 0) == 0 and v.get("why") == "no vio":
            return "ok", "0.0 Hz (still on ground: OpenVINS ZUPT active, poses start on motion; lidar >= 35 cm)"
        return "warn", "0.0 Hz, q %s %s [none], session %s (standby on ground: waits for q >= 50 or lidar >= 35 cm)" % (
            q, v.get("why", ""), v.get("session"))
    lvl = "ok"
    why = []
    min_rate = 5.0 if is_sup else 8.0
    if rate < min_rate:
        lvl = "fail" if lvl == "fail" or rate < 4 else "warn"
        why.append("rate %.1f Hz (< %.0f)" % (rate, min_rate))
        if cam_bad:
            why.append("D430 camera %.1f Hz" % pub_hz)
    raw_lag = v.get("lag_ms")
    if raw_lag is not None:
        lag_v = _num(raw_lag)
        if lag_v is None:
            lvl = "fail"
            why.append("lag invalid (%r)" % (raw_lag,))
        elif lag_v > 150:
            lvl = "fail" if lag_v > 200 else ("warn" if lvl == "ok" else lvl)
            why.append("lag %d ms (EKF2_DELAY_MAX 200)" % int(round(lag_v)))
    if q is None or q < 50:
        lvl = "warn" if lvl == "ok" else lvl
        why.append("quality %s %s (EKF ignores < 50)" % (q, v.get("why", "")))
    src_s = (" [%s%s]" % (src, " hover_hold" if v.get("hover_hold") else "")) if src else ""
    det = "%.1f Hz, lag %s ms, q %s%s, session %s%s" % (
        rate, raw_lag, q, src_s, v.get("session"), ("; " + "; ".join(why)) if why else "")
    return lvl, det


def agent_state():
    """uXRCE-DDS agent: did the FC's client open a session, and how long ago did the log move."""
    path = os.path.join(DATA, "xrce_agent.log")
    head_txt = ""
    try:
        with open(path, "rb") as f:
            head_txt = f.read(8192).decode("utf-8", "replace")
        age = time.time() - os.path.getmtime(path)
    except OSError:
        age = None
    tail_txt = tail(path, 8192)
    comb = head_txt + "\n" + tail_txt
    return {"session": "session established" in comb or "create_client" in comb, "age": age,
            "errors": sum(1 for l in tail_txt.splitlines()[-40:] if "error" in l.lower())}


def checks():
    """Jetson-side pre-flight checks. Levels: ok, warn (fly only if you know why), fail (do not fly),
    info. 'fix' names an action the laptop can run (preflight.py FIXES)."""
    out = []

    def add(name, level, detail, fix=None):
        out.append({"name": name, "level": level, "detail": detail, "fix": fix})

    wifi = wifi_addr()
    units = ("belly-cam",) if wifi else ("wfb-link", "belly-cam")  # on Wi-Fi wfb-link is stopped on purpose
    st_info = _static_info(units)
    usb, img, spd = st_info["usb"], st_info["img"], st_info.get("d430_speed")
    d4 = [l for l in usb.splitlines() if "8086:0ad" in l or "8086:0b0" in l]
    if not d4:
        add("D430 on USB", "fail", "no Intel RealSense on lsusb: replug the D430")
    elif spd is not None and spd <= 480:
        add("D430 on USB", "warn", "%s on USB 2 (%dM) — replug USB 3 cable for active dots depth (passive 15 fps fallback)"
            % (d4[0].split("ID ")[-1], spd))
    else:
        add("D430 on USB", "ok", "%s%s" % (d4[0].split("ID ")[-1], (" (USB 3, %dM)" % spd) if spd else ""))
    ttl = [n for n in (os.listdir("/dev/serial/by-id") if os.path.isdir("/dev/serial/by-id") else []) if n.endswith("-port0")]
    add("USB-TTL to FC TEL1 (DDS)", "ok" if len(ttl) == 1 else "fail",
        ttl[0] if len(ttl) == 1 else "found %d -port0 adapters (need exactly 1): %s" % (len(ttl), ", ".join(ttl) or "none"))
    add("Lidar UART /dev/ttyTHS1", "ok" if os.path.exists("/dev/ttyTHS1") else "warn",
        "present" if os.path.exists("/dev/ttyTHS1") else "missing: setup_lidar_pins.sh")
    add("Docker image drone-ros:vio", "ok" if img.strip() else "fail", "present" if img.strip() else "missing: real/jetson/sync.sh --vio")
    sy = system()
    free = sy["disk_free_gb"]
    add("Jetson disk free", "ok" if free >= 8 else ("warn" if free >= MIN_FREE_GB + 1 else "fail"),
        "%.1f GB (recording ~9 MB/s, stops itself at %.0f GB)" % (free, MIN_FREE_GB))
    t = sy["temp_c"] or 0
    try:
        # no boot fsck on this L4T (docs/jetson.md "Boot and power loss"): the kernel's own ext4 error counter is
        # the only sign that a power cut damaged the SD card's file system
        with open("/sys/fs/ext4/mmcblk0p1/errors_count") as f:
            errs = int(f.read().strip() or 0)
        add("SD card file system", "ok" if errs == 0 else "warn",
            "no ext4 errors since mkfs" if errs == 0 else
            "%d ext4 errors recorded: copy data/ off, then fsck the card on the laptop" % errs)
    except (OSError, ValueError):
        pass
    add("Jetson temperature", "ok" if t < 70 else ("warn" if t < 80 else "fail"), "%.0f C" % t)
    down = [u for u in units if not st_info["units"].get(u, False)]
    add("Jetson services %s" % ", ".join(units), "ok" if not down else "fail",
        "running" if not down else "down: %s" % " ".join(down), None if not down else "jetson_services")
    if wifi:
        ps = wifi_power_save()
        own_ap = wifi.startswith("10.43.0.")  # the Jetson hosts DroneJetson5G (wifi_mode.sh ap)
        direct_ap = own_ap or wifi.startswith("10.42.0.")
        if direct_ap and ps != "on":
            add("Jetson link", "ok", "%s %s (power_save %s, unicast belly+IR video)" % (
                "Jetson 5 GHz AP DroneJetson5G at" if own_ap else "direct 5 GHz Laptop AP client", wifi, ps or "off"))
        else:
            why = []
            if not direct_ap:
                why.append("2-hop Wi-Fi %s: 100-500 ms hotspot jitter" % wifi)
            if ps == "on":
                why.append("wlan0 power_save ON")
            add("Jetson link", "warn", "%s — use the Jetson's 5 GHz AP (DroneJetson5G) for direct 1-hop flight" % "; ".join(why),
                "wifi_ap")
    if st_info["belly"]:
        blvl, bdet = belly_mkv_health()
        add("Belly camera encoder", blvl, bdet, "jetson_services" if blvl != "ok" else None)
    else:
        add("Belly camera encoder", "warn", "not running", "jetson_services")
    running = st_info["running"]
    raw_args = read_json(os.path.join(DATA, ".vio_args.json"))
    args = raw_args if isinstance(raw_args, dict) else {}
    flight = running and args.get("mode") == "flight"
    if not running:
        add("VIO (flight mode)", "fail", "not running: Start VIO", "start_vio")
        return out
    if not flight:
        add("VIO (flight mode)", "fail", "running in bench mode (no FC link): Start VIO again in flight mode", "start_vio")
        return out
    t_start = _num(args.get("t"))
    since_s = max(0.0, time.time() - t_start) if t_start is not None else None
    since_txt = ("%.0f s" % since_s) if since_s is not None else "? s"
    add("VIO (flight mode)", "ok", "running since %s, lidar %s" % (since_txt,
                                                                  "on" if args.get("lidar") else "off"))
    if args.get("supervisor") and args.get("lidar"):
        v_map = state_file(".vio_px4.json")
        v_map_age = _num(v_map.get("age"), 99.0) if isinstance(v_map, dict) else 99.0
        am = (v_map.get("auto_map")
              if (isinstance(v_map, dict) and v_map_age <= 5.0 and isinstance(v_map.get("auto_map"), dict))
              else None)
        if am:
            ast = str(am.get("status") or "?")
            am_mode = str(am.get("mode") or "auto")
            am_name = str(am.get("active_map")) if am.get("active_map") not in (None, "") else ""
            mscore = _num(am.get("match_score"))
            sc_s = (" (%.0f%%)" % (100.0 * mscore)) if mscore is not None else ""
            upd_n = _num(am.get("updates"))
            up_s = (", +%d" % int(upd_n)) if (upd_n is not None and int(upd_n)) else ""
            lvl_m = "ok" if ast in ("matched", "ready") else "info"
            add("Lidar map", lvl_m, "%s: %s%s%s%s" % (
                am_mode, ast, (" " + am_name) if am_name else "", sc_s, up_s))
        elif args.get("lidar_map") in ("", "auto", "none", None):
            add("Lidar map", "info", "auto-map mode (auto-matches saved maps or builds & saves a new one)")
    ag = agent_state()
    add("uXRCE-DDS agent session", "ok" if ag["session"] else "fail",
        ("session with the FC, %d recent error lines" % ag["errors"]) if ag["session"] else
        "no session in data/xrce_agent.log: FC powered? UXRCE_DDS_CFG 101 / SER_TEL1_BAUD 921600, TX/RX wiring")
    ch = cam_health()
    if ch["pub_hz"] is not None:
        hz = ch["pub_hz"]
        lvl = "ok" if hz >= 12.0 else ("warn" if hz >= 5.0 else "fail")
        if ch.get("usb2_fallback") and lvl == "ok":
            lvl = "warn"
        usb_s = ("USB %s" % ch["usb"]) if ch.get("usb") else "USB ?"
        fb_s = " (USB 2 passive fallback: replug USB 3 for dots)" if ch.get("usb2_fallback") else ""
        add("D430 camera stream", lvl, "%.1f Hz, stalls %d, %s%s" % (hz, ch.get("stalls", 0), usb_s, fb_s))
    add("OpenVINS initialised", "ok" if ch["initialised"] else "warn",
        "yes" if ch["initialised"] else "not yet, or silent for %.0f s: hold the drone still on the ground" % OV_LINE_S)
    v = state_file(".vio_px4.json")
    vlvl, vdet = eval_vio_check(v, ch)
    add("VIO -> FC (vio_px4)", vlvl, vdet)
    v_age = _num(v.get("age")) if isinstance(v, dict) else None
    if isinstance(v, dict) and v_age is not None and v_age <= 2:
        q = _num(v.get("q"))
        ep = v.get("ekf_pos")
        vp = v.get("vio_pos")
        if (isinstance(ep, (list, tuple)) and len(ep) >= 2 and isinstance(vp, (list, tuple)) and len(vp) >= 2
                and _num(ep[0]) is not None and _num(ep[1]) is not None
                and _num(vp[0]) is not None and _num(vp[1]) is not None):
            d = math.hypot(float(ep[0]) - float(vp[0]), float(ep[1]) - float(vp[1]))
            if q is not None and q >= 50:
                add("EKF vs VIO position", "ok" if d < 0.3 else ("warn" if d < 1.0 else "fail"), "%.2f m apart" % d)
            else:
                # not fused (q < 50): VIO drifts on its own, the EKF ignores it
                add("EKF vs VIO position", "warn" if d >= 0.3 else "ok", "%.2f m apart, VIO not fused (q %s)" % (d, v.get("q")))
    o = state_file(".obstacles.json")
    o_age = _num(o.get("age")) if isinstance(o, dict) else None
    if not isinstance(o, dict) or o_age is None or o_age > 2:
        add("Obstacles -> FC", "fail", "no state: with CP_DIST > 0 PX4 will not move sideways without it")
    else:
        # Nano, 2026-12-03: depth 6-15 Hz in, ~7 Hz processed, lidar 5-6 Hz -> 6.6-9.3 Hz to PX4
        r = _num(o.get("rate_hz"), 0.0)
        lvl = "ok" if r >= 6 else ("warn" if r >= 3 else "fail")
        if (o.get("depth_on", True) and not o.get("depth")) or (args.get("lidar") and not o.get("lidar")):
            lvl = "fail"                         # the drone stops in the air without either of them
        dhz = _num(o.get("depth_hz"))
        if dhz is not None and dhz < 3:
            # depth is the only sensor for things above/below the lidar plane (a 0.8 m table); 1.5 Hz at
            # load 6.3 with OpenVINS on a featureless view (2026-12-03)
            lvl = "warn" if lvl == "ok" else lvl
        raw_bins = o.get("bins") if isinstance(o.get("bins"), list) else []
        known = [int(round(bv)) for bv in (_num(b) for b in raw_bins) if bv is not None and 0 <= bv < 65535]
        near = min(known) if known else None
        add("Obstacles -> FC", lvl, "%.1f Hz (lidar %s Hz, depth %s Hz), nearest %s" % (
            r, o.get("lidar_hz", "on" if o.get("lidar") else "OFF"), o.get("depth_hz", "on" if o.get("depth") else "OFF"),
            "%d cm" % near if near is not None else "-"))
    if args.get("lidar") and ch.get("lidar_pts") is not None and ch["lidar_pts"] < 20:
        add("Lidar scan points", "fail", "%d pts/rev (%d bad packets): UART framing or lidar blocked"
            % (ch["lidar_pts"], ch.get("lidar_bad", 0)))
    link = state_file(".lidar_link.json")
    if args.get("lidar") and link is not None and link["age"] < 5.0:
        # 2026-12-24: clean on the ground, up to 94 % damaged in the air (188703 framing errors, no overrun): a loose wire.
        # Other flights: under 1 %, one with 6 %. The worst share since the start stays visible after the landing.
        bad, worst = _num(link.get("bad_pct"), 0.0), _num(link.get("max_pct"), 0.0)
        add("Lidar wire", "fail" if bad >= 5 else ("warn" if worst >= 10 else "ok"),
            "%.0f %% damaged packets now, worst %.0f %% since the start" % (bad, worst))
    add("Jetson load", "ok" if sy["load"] < 7 else "warn", "%.1f (OpenVINS slows above ~7)" % sy["load"])
    # 2026-12-24: the belly encoder lost 1.3 MB/s; at 250 MB available the Nano swapped, load 13-15, VIO restarted.
    # Normal with everything running: about 2800 MB available.
    mem = _num(sy.get("mem_mb"))
    if mem is not None:
        add("Jetson memory", "ok" if mem >= 1000 else ("warn" if mem >= 500 else "fail"), "%d MB free (about 2800 is normal)" % mem)
    return out


def make_handler(rec, vio):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        wbufsize = -1
        disable_nagle_algorithm = True
        timeout = 30

        def log_message(self, *a):
            pass

        def allowed(self):
            if not client_ok(self.client_address[0]):
                self.reply({"ok": False, "error": "forbidden"}, code=403, close=True)
                return False
            return True

        def reply(self, obj, code=200, close=False):
            body = json.dumps(obj).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                self.close_connection = True

        def do_GET(self):
            if not self.allowed():
                return
            ip = self.client_address[0]
            path, _, q = self.path.partition("?")
            args = dict(kv.split("=", 1) for kv in q.split("&") if "=" in kv)
            if path == "/status":
                note_client(ip)
                vdest, _vkbps, _vwfb = video_target()
                st_snap = _static_snapshot()
                self.reply({"vio_running": st_snap["running"], "vio_args": read_json(os.path.join(DATA, ".vio_args.json")),
                            "rec": rec.status(), "sys": system(), "uplink": wfb_uplink(), "radio": radio_line(), "cam": cam_health(),
                            "belly": st_snap["belly"], "host": socket.gethostname(), "wifi_ip": st_snap["wifi_ip"],
                            "d430_speed": st_snap.get("d430_speed"),
                            "lidar_maps": lidar_maps(), "video_dest": vdest})
            elif path == "/flight":
                note_client(ip)
                self.reply(flight_state())
            elif path == "/checks":
                self.reply(checks())
            elif path == "/vio":
                note_client(ip)
                since_val = _num(args.get("since", "-1e18"))
                if since_val is None:
                    self.reply({"ok": False, "error": "bad since"}, code=400)
                    return
                self.reply(vio_state(since_val))
            elif path == "/ir.jpg":
                try:
                    img = ir_jpeg()
                except Exception:  # noqa: BLE001
                    img = None
                if not img:
                    self.reply({"ok": False, "error": "no frame"}, code=503)
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(img)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(img)
                except OSError:
                    self.close_connection = True
            elif path == "/recs":
                out = []
                for n in sorted(os.listdir(DATA)):
                    if n.startswith("rec_"):
                        out.append({"name": n, "bytes": du(os.path.join(DATA, n))})
                self.reply(out[-30:])
            else:
                self.reply({"ok": False, "error": "not found"}, code=404)

        def do_POST(self):
            if not self.allowed():
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self.reply({"ok": False, "msg": "invalid Content-Length"}, code=400, close=True)
                return
            if n < 0 or n > MAX_POST_BYTES:
                self.reply({"ok": False, "msg": "invalid Content-Length"}, code=413 if n > MAX_POST_BYTES else 400, close=True)
                return
            if n > 0:
                try:
                    raw_body = self.rfile.read(n).decode("utf-8", "replace")
                    req = json.loads(raw_body) if raw_body.strip() else {}
                except ValueError:
                    self.reply({"ok": False, "msg": "invalid JSON body"}, code=400)
                    return
                if not isinstance(req, dict):
                    self.reply({"ok": False, "msg": "JSON body must be an object"}, code=400)
                    return
            else:
                req = {}
            path = self.path.split("?")[0]
            if path == "/apply":
                ok, msg = vio.apply(req, rec)
            elif path == "/vio_stop":
                ok, msg = vio.stop(rec)
            elif path == "/rec_start":
                ok, msg = rec.start(req.get("max_s", 900), images=bool(req.get("images", False)))
            elif path == "/mark":
                ok, msg = rec.mark(_sanitize_mark_label(req.get("label", "mark")))
            elif path == "/rec_stop":
                ok, msg = rec.stop("button")
            elif path == "/auto_log":
                ok, msg = rec.set_auto_log(
                    enabled=req.get("enabled") if "enabled" in req else None,
                    max_s=req.get("max_s") if "max_s" in req else None,
                    images=req.get("images") if "images" in req else None,
                )
            elif path == "/shutdown":
                self.reply(vio.shutdown(rec))
                return
            elif path in OFFBOARD_PATHS:
                code, obj = proxy_offboard(path, req)
                self.reply(obj, code=code)
                return
            else:
                self.reply({"ok": False, "error": "not found"}, code=404)
                return
            self.reply({"ok": ok, "msg": msg})

    return H


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        HTTPServer.server_bind(self)


def main():
    global IR_TAP_PORT, IR_OUT_PORT, BELLY_IN_PORT, BELLY_OUT_PORT, WFB_TUN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--ir-tap-port", type=int, default=IR_TAP_PORT)
    ap.add_argument("--ir-port", type=int, default=IR_OUT_PORT)
    ap.add_argument("--belly-in-port", type=int, default=BELLY_IN_PORT)
    ap.add_argument("--belly-port", type=int, default=BELLY_OUT_PORT)
    ap.add_argument("--wfb-tun-path", default=WFB_TUN)
    ap.add_argument("--relay-child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.relay_child:
        relay_loop(0, a.belly_in_port, a.belly_port, a.wfb_tun_path)
        return
    IR_TAP_PORT, IR_OUT_PORT = a.ir_tap_port, a.ir_port
    BELLY_IN_PORT, BELLY_OUT_PORT = a.belly_in_port, a.belly_port
    WFB_TUN = a.wfb_tun_path
    os.makedirs(DATA, exist_ok=True)
    rec, vio = Recorder(), Vio()
    threading.Thread(target=static_refresher, daemon=True).start()
    threading.Thread(target=rec.watch, daemon=True).start()
    threading.Thread(target=repair_cut_recordings, args=(rec,), daemon=True).start()
    threading.Thread(target=ir_encoder, daemon=True).start()
    threading.Thread(target=belly_relay, daemon=True).start()
    srv = Server(("0.0.0.0", a.port), make_handler(rec, vio))
    print("bench_ctl on :%d" % a.port, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
