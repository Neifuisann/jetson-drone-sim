#!/usr/bin/env python3
"""Start VIO at boot and restart it if it dies, through bench_ctl.py, so the drone needs no laptop.

Runs on the Jetson host as the user from vio-autostart.service (installed by harden_boot.sh):
    python3 ~/drone_ws/scripts/vio_autostart.py [--dry-run]
Python 3.6, stdlib only.

Why through bench_ctl.py (POST /apply on 127.0.0.1:8093) and not its own vio_bench.sh: every other
start (bench_gui.py, flight_console.py) goes there too, so there is one owner of the camera and the
"drone-ros-vio" container, .vio_args.json always says what runs, and the console shows it as usual.

What it does, every 2 s:
  - nothing while ~/drone_ws/NO_AUTOSTART exists (persistent off switch, no sudo:
    touch ~/drone_ws/NO_AUTOSTART; rm it to turn autostart back on)
  - nothing while /run/lock/vio_user_stop exists: bench_ctl.py writes it on /vio_stop (Stop VIO in the
    GUI or console) and removes it on /apply, so a stop by hand holds until the next Start or reboot
  - nothing while the drone-ros-vio container runs, whoever started it
  - nothing within 30 s of an /apply (bench_ctl.py stops and restarts the container: not a crash)
  - waits for the D430 on USB and for bench_ctl.py to answer
  - first start after boot: waits until the boot depth supervisor (cron @reboot realsense_start.py)
    has started, up to 40 s of uptime, so vio_bench.sh kills it instead of it grabbing the camera
    after VIO ("only one process can own the D430", docs/gotchas.md). Since 2026-12-08 the cron line
    runs it only when ~/drone_ws/NO_AUTOSTART exists, so there is nothing to wait for (and vio_bench.sh
    skips the camera reset on that fresh boot)
  - starts VIO: at boot with ~/drone_ws/vio_autostart.json if present, else DEFAULT below
    (flight mode, lidar, pos_supervisor) with the lidar map a person last applied (data/.lidar_map_pick,
    written by bench_ctl.py; before the first pick, data/.vio_args.json) if that map file is still in
    ~/drone_ws/data; after a crash with the last applied settings
    (data/.vio_args.json), so a bench-mode run comes back as bench
  - backoff when a start does not hold: 30, 60, 120 s (capped; never under 30 s, the /apply grace above);
    back to 30 s once VIO has run 120 s

A powered-off FC is fine: with --px4 the USB-TTL adapter is on the Jetson's side, the uXRCE agent waits
for the FC and OpenVINS waits for its IMU. A missing adapter makes vio_bench.sh exit; that is retried.
Log: journalctl -u vio-autostart (RAM only with journald Storage=volatile).
"""
import argparse
import errno
import glob
import json
import math
import os
import subprocess
import time
import urllib.request

WS = os.path.expanduser("~/drone_ws")
NO_AUTOSTART = os.path.join(WS, "NO_AUTOSTART")
CONFIG = os.path.join(WS, "vio_autostart.json")
ARGS_FILE = os.path.join(WS, "data", ".vio_args.json")
PICK_FILE = os.path.join(WS, "data", ".lidar_map_pick")  # bench_ctl.py: last map a person applied
USER_STOP = "/run/lock/vio_user_stop"
APPLY_MARK = "/run/lock/vio_apply_t"
CTL = "http://127.0.0.1:8093"
CONTAINER = "drone-ros-vio"
DEPTH_LOCK = os.path.expanduser("~/.cache/ps4cam/startup.lock")
DEFAULT = {"mode": "flight", "lidar": True, "supervisor": True, "lidar_map": "auto", "depth": True,
           "alternate": True, "exposure": 0}
APPLY_KEYS = ("mode", "lidar", "supervisor", "lidar_map", "depth", "alternate", "exposure", "gain", "calib")
ARMED_RETRY_S = 4
BACKOFF = (30, 60, 120)
HEALTHY_S = 120.0     # a run this long counts as good: backoff starts again at 5 s
APPLY_GRACE_S = 30.0  # bench_ctl.py's own stop + start of the container takes up to ~15 s
SUPERVISOR_WAIT_S = 40.0  # uptime; cron @reboot starts the depth supervisor ~3 s into boot


def log(msg):
    print(msg, flush=True)


def uptime():
    try:
        with open("/proc/uptime") as f:
            val = float(f.read().split()[0])
            return val if math.isfinite(val) else SUPERVISOR_WAIT_S + 1.0
    except (OSError, ValueError, IndexError):
        return SUPERVISOR_WAIT_S + 1.0


def container_running():
    """True / False, or None when Docker gives no answer. Until 2026-12-24 no answer counted as "not running": a Docker that hung for
    11 s would have made this script restart the whole stack, in flight too."""
    # Same low-overhead Docker probe as the dashboard. Retain standalone startup.
    try:
        from bench_ctl import _docker_status
        running = _docker_status()
        if running is not None:
            return running
    except ImportError:
        pass
    try:
        out = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER],
                                      stderr=subprocess.STDOUT, timeout=10)
        return out.decode().strip() == "true"
    except subprocess.CalledProcessError as e:
        # no such container = it does not run (--rm); every other failure says nothing about the container
        return False if b"no such object" in (e.output or b"").lower() else None
    except (subprocess.TimeoutExpired, OSError):
        return None


def d430_present():
    for vf in glob.glob("/sys/bus/usb/devices/*/idVendor"):
        d = os.path.dirname(vf)
        try:
            with open(vf) as fv:
                vid = fv.read().strip()
            if vid != "8086":
                continue
            with open(os.path.join(d, "product")) as fp:
                if "realsense" in fp.read().lower():
                    return True
        except OSError:
            pass
    return False


def ctl_up():
    try:
        with urllib.request.urlopen(CTL + "/status", timeout=3) as r:
            r.read()
        return True
    except Exception:
        return False


def depth_supervisor_settled():
    """True once the boot depth supervisor runs, or when it is not expected / late."""
    if uptime() > SUPERVISOR_WAIT_S:
        return True
    try:
        cron = subprocess.check_output(["crontab", "-l"], stderr=subprocess.DEVNULL, timeout=5).decode()
    except Exception:
        cron = ""
    line = [l for l in cron.splitlines() if "realsense_start.py" in l and not l.lstrip().startswith("#")]
    if not line:
        return True
    if "NO_AUTOSTART" in line[0] and not os.path.exists(NO_AUTOSTART):
        return True  # the cron line itself skips the supervisor while autostart is on
    try:
        with open(DEPTH_LOCK) as f:
            pid = int(f.read().strip())
        if pid <= 0:
            return False
        os.kill(pid, 0)
        return True
    except OSError as e:
        # kill -0 on a root-owned process returns EPERM for a normal user: it IS running (docs/gotchas.md)
        return getattr(e, "errno", None) == errno.EPERM
    except ValueError:
        return False


def read_json(path):
    try:
        with open(path) as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def recent_apply():
    """An /apply began < 30 s ago: bench_ctl.py touches APPLY_MARK before it stops the old container
    (data/.vio_args.json is written only after the stop, too late: both started VIO at once, 2026-12-08)."""
    now = time.time()
    args = read_json(ARGS_FILE) or {}
    t_args = 0.0
    raw_t = args.get("t", 0)
    if raw_t is not None and not isinstance(raw_t, bool):
        try:
            v = float(raw_t)
            if math.isfinite(v):
                t_args = v
        except (TypeError, ValueError):
            t_args = 0.0
    for dt in (now - mtime(APPLY_MARK), now - t_args):
        if 0 <= dt < APPLY_GRACE_S:
            return True
    return False


def mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def settings(first):
    if first:
        cfg = read_json(CONFIG)
        src = CONFIG if cfg else "built-in default"
        if not cfg:
            # the built-in default has no lidar map; keep the one last applied (flight console's pick) when it
            # still exists. 2026-12-08: a reboot at 19:26 started VIO without the hall map, so the 19:27 flight
            # held position on VIO alone (dashboard 20261208_192420: no lidar fix all flight; on 2026-12-07
            # the same map was the source on 87-96 % of the airborne time).
            # 2026-12-09: .vio_args.json is not enough, because this script's own mapless start rewrites it with
            # lidar_map "". Use the last map a person picked (bench_ctl.py writes .lidar_map_pick on every
            # /apply that is not ours, "none" included); before any pick exists, the last applied map.
            cfg = dict(DEFAULT)
            pick = read_json(PICK_FILE)
            raw_last = (pick if pick is not None else (read_json(ARGS_FILE) or {})).get("lidar_map")
            last = raw_last.strip() if isinstance(raw_last, str) else ""
            if last.lower() in ("auto", "none"):
                cfg["lidar_map"] = last.lower()
                src += " + picked lidar map (%s)" % last.lower() if pick is not None else " + last lidar map (%s)" % last.lower()
            elif last and os.path.basename(last) == last and ".." not in last and os.path.isfile(os.path.join(WS, "data", last)):
                cfg["lidar_map"] = last
                src += " + picked lidar map" if pick is not None else " + last lidar map"
            elif last:
                log("picked lidar map %s is not in %s/data: starting without a map" % (last, WS))
    else:
        cfg = read_json(ARGS_FILE) or DEFAULT
        src = "last applied settings"
    return {k: cfg[k] for k in APPLY_KEYS if k in cfg}, src


def apply(body):
    data = json.dumps(dict(body, autostart=True)).encode()  # bench_ctl.py: not a person's map pick
    req = urllib.request.Request(CTL + "/apply", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        obj = json.loads(r.read().decode() or "{}")
        return obj if isinstance(obj, dict) else {"ok": False, "msg": "unexpected non-dict response"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="say what it would do once, start nothing")
    a = ap.parse_args()
    first = True      # first start since boot (this service starts once per boot)
    started_at = None
    fails = 0
    next_try = None
    last_wait = None
    gone = 0          # clear "not running" answers in a row
    while True:
        try:
            now_m = time.monotonic()
            running = container_running()
            gone = gone + 1 if running is False else 0
            if os.path.exists(NO_AUTOSTART):
                why = "off: %s exists" % NO_AUTOSTART
            elif os.path.exists(USER_STOP):
                why = "off: VIO was stopped by hand (Start VIO again, or reboot)"
            elif running is None:
                why = "waiting: Docker does not answer"
            elif running:
                why = None
                if a.dry_run:
                    log("VIO is running: nothing to do")
                    return
                if started_at is not None and now_m - started_at >= HEALTHY_S and fails:
                    log("VIO ran %.0f s: backoff reset" % (now_m - started_at))
                    fails = 0
            elif started_at is not None and gone < 3 and not a.dry_run:
                why = "waiting: VIO is gone, making sure"
            elif recent_apply():
                why = "waiting: an /apply is in progress"
            elif not d430_present():
                why = "waiting: no D430 on USB"
            elif not ctl_up():
                why = "waiting: bench_ctl.py not answering on :8093"
            elif first and not depth_supervisor_settled():
                why = "waiting: boot depth supervisor not started yet"
            elif next_try is not None and now_m < next_try:
                why = "waiting: retry in %.0f s" % (next_try - now_m)
            else:
                body, src = settings(first)
                if a.dry_run:
                    log("would start VIO (%s): %s" % (src, json.dumps(body)))
                    return
                if started_at is not None:
                    ran = now_m - started_at
                    if ran < HEALTHY_S:
                        fails += 1
                    log("VIO is not running (last start held %.0f s)" % ran)
                ok = armed = False
                try:
                    r = apply(body)
                    ok = isinstance(r, dict) and r.get("ok", True) is not False
                    msg = r.get("msg") if isinstance(r, dict) else str(r)
                    log("start VIO (%s, %s): %s" % (src, json.dumps(body), msg))
                    armed = not ok and "ARMED" in str(msg)
                    if not ok and not armed:
                        fails += 1
                except Exception as e:
                    log("start VIO failed: %s" % e)
                    fails += 1
                now_after = time.monotonic()
                if ok:
                    first = False
                    started_at = now_after
                # Refused because the state file of the dead stack is still fresh (under 5 s) and says armed: waiting 60 s for that left
                # the drone without position, lidar and RTH in flight.
                next_try = now_after + (ARMED_RETRY_S if armed else BACKOFF[min(fails, len(BACKOFF) - 1)])
                why = None
            if a.dry_run and why:
                log(why)
                return
            if why and why != last_wait and not why.startswith("waiting: retry"):
                log(why)
            last_wait = why
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:
            log("vio_autostart loop error: %s" % e)
        time.sleep(2)


if __name__ == "__main__":
    main()
