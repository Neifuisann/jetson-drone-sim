#!/usr/bin/env python3
"""Start-up timeline of the running drone-ros-vio container, read-only (Python 3.6, stdlib only):
    python3 ~/drone_ws/scripts/vio_start_timing.py
Times are relative to the container start, plus boot -> container start. Used for the boot-time work of
2026-12-08 (docs/jetson.md "Boot and power loss"). "Ready" = OpenVINS initialised and the FC's DDS topics
up: on a still drone OpenVINS then holds a zero-velocity update and publishes poses only once it moves.
"""
import os, subprocess, json, time, glob, re
hz = os.sysconf("SC_CLK_TCK"); up = float(open("/proc/uptime").read().split()[0]); now = time.time(); boot = now - up
st = subprocess.check_output(["docker", "inspect", "-f", "{{.State.StartedAt}}", "drone-ros-vio"]).decode().strip()
s = float(subprocess.check_output(["date", "-d", st, "+%s.%N"]).decode())
print("boot -> container start %.1f s (container up %.0f s)" % (s - boot, now - s))
rows = []
for pid in os.listdir("/proc"):
    if not pid.isdigit(): continue
    try: cmd = open("/proc/%s/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode()[:70]
    except Exception: continue
    for k in ("docker-init", "MicroXRCEAgent", "px4_imu_to_ros", "rs_ir_pub", "pos_supervisor", "obstacle_px4", "run_subscribe_msckf"):
        if k in cmd:
            t = boot + int(open("/proc/%s/stat" % pid).read().rsplit(")", 1)[1].split()[19]) / hz
            rows.append((t - s, k))
for t, k in sorted(set(rows)): print("%+6.1f s  %s starts" % (t, k))
L = open(os.path.expanduser("~/drone_ws/data/xrce_agent.log"), errors="ignore").read()
m = re.search(r"\[(\d{10}\.\d+)\].*?session established", L)
if m: print("%+6.1f s  FC uXRCE session" % (float(m.group(1)) - s))
f = sorted(glob.glob(os.path.expanduser("~/drone_ws/data/vio_px4/*.csv")), key=os.path.getmtime)[-1]
fv = fq = None; n = 0
for line in open(f).readlines()[1:]:
    c = line.split(","); n += 1
    try: t = float(c[0])
    except ValueError: continue
    if fq is None and c[19].strip() not in ("-1", ""): fq = t
    if fv is None and c[2] == "vio": fv = t
print("csv %s rows %d" % (os.path.basename(f), n))
if fq: print("%+6.1f s  first VIO quality (OpenVINS poses)" % (fq - s))
if fv: print("%+6.1f s  first VIO position sent to the FC" % (fv - s))
try:
    d = json.load(open("/dev/shm/drone_vio/.vio_px4.json")); print("supervisor now: %s, age %.1f s" % (d.get("source"), now - d["t"]))
except Exception as e: print("no supervisor state", e)
try:
    import urllib.request as u
    v = json.loads(u.urlopen("http://127.0.0.1:8091/state.json", timeout=3).read().decode())
    if v.get("path"): print("%+6.1f s  first OpenVINS pose (vio_view; resets %s)" % (v["path"][0][0] - s, v.get("resets")))
except Exception as e: print("vio_view:", e)
Lg = open(os.path.expanduser("~/drone_ws/data/vio_live.log"), errors="ignore").read()
m = re.search(r"\[INIT\]: started from the external state at (\d+\.\d+)", Lg) or re.search(r"successful initialization[^\n]*", Lg)
if m and m.groups(): print("%+6.1f s  OpenVINS initialised (ready; poses flow once it moves, ZUPT while still)" % (float(m.group(1)) - s))
m = re.search(r"\[(\d{10}\.\d+)\][^\n]*create_topic", re.sub(r"\x1b\[[0-9;]*m", "", L))
if m: print("%+6.1f s  FC creates its DDS topics (after PX4 timesync converges)" % (float(m.group(1)) - s))
