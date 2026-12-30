#!/usr/bin/env python3
"""How much CPU do the Jetson's Python nodes use? Runs the real programs on a recorded flight and prints % of one laptop core each.

Usage:
  scripts/ros.sh python3 real/laptop/analysis/cpu_bench.py --src old=<snapshot dir> --src new=real/jetson [--bag <bag>] [--seconds 60]
      [--repeat 3] [--nodes sup,obs,off,view] [--backend numpy|cpp] [--depth-sub 4]
  Freeze a version first with: real/laptop/analysis/replay_batch.py snapshot <dir>

Why: the Nano is often off, and a function timed alone misses what costs most there, rclpy's executor and the pictures copied through DDS
(docs/jetson.md, "CPU budget"). So the programs run as vio_bench.sh starts them, all together, on the topics of a flight at real speed.

  - The numbers are for THIS laptop (ROS 2 Jazzy, FastDDS). Only compare versions with each other. The Nano has Humble, Python 3.6 and
    CycloneDDS and is roughly 8-10 times slower a core.
  - The bags hold no depth pictures: 15 a second come from data_bench/depth_cap (a real D430), IR pictures are noise of the right size.
    "name=dir@4" (or --depth-sub 4 for all) = the small topics of rs_ir_pub.py since 2026-12-30: 160x120 depth, 320x240 IR.
  - The programs are pinned to 4 cores with an idle-priority spinner on each: without it the clock drops when little runs, and the same
    work then takes 2-3 times as long.
  - CPU = utime + stime of the process and its children over the window, after 12 s of start-up.
"""
import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "real", "laptop"))
sys.path.insert(0, os.path.join(ROOT, "real", "jetson"))
BAG = os.path.join(ROOT, "data_bench/flight_sessions/20261224_193904/jetson/rec_20261224_124140")
MAP = os.path.join(ROOT, "data_bench/map_home_spot_20261225/hall_merged_20261220.npz")
CORES = (0, 2, 4, 6)
# FastDDS's shared memory holds 512 KB by default, less than one depth picture: they then go over UDP and nearly all get lost.
SHM_XML = """<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
 <transport_descriptors><transport_descriptor><transport_id>shm</transport_id><type>SHM</type><segment_size>16777216</segment_size>
 </transport_descriptor></transport_descriptors>
 <participant profile_name="p" is_default_profile="true"><rtps><userTransports><transport_id>shm</transport_id></userTransports>
 <useBuiltinTransports>false</useBuiltinTransports></rtps></participant>
</profiles>
"""
HZ = os.sysconf("SC_CLK_TCK")


def tree(pid):
    out = [pid]
    try:
        for t in os.listdir("/proc/%d/task" % pid):
            for c in open("/proc/%d/task/%s/children" % (pid, t)).read().split():
                out += tree(int(c))
    except OSError:
        pass
    return out


def cpu_s(pid):
    """utime + stime of a process, its living children and those already reaped, s."""
    n = 0
    for p in tree(pid):
        try:
            f = open("/proc/%d/stat" % p).read().rsplit(")", 1)[1].split()
            n += sum(int(x) for x in (f[11:15] if p == pid else f[11:13]))
        except OSError:
            pass
    return n / float(HZ)


def ctx(pid):
    n = 0
    try:
        for t in os.listdir("/proc/%d/task" % pid):
            for ln in open("/proc/%d/task/%s/status" % (pid, t)):
                if ln.startswith("voluntary_ctxt"):
                    n += int(ln.split()[1])
    except OSError:
        pass
    return n


def commands(src, d, port, nodes, http, small):
    st = d + "/shm"
    c = {
        "sup": ["pos_supervisor.py", "--map-dir", d + "/maps", "--lidar-map", "auto", "--lidar-mount", "-0.01", "0.0", "0.07", "--online-cal",
                "--fusion-ekf", "--depth-vlidar", "--log", d + "/log", "--state-file", st + "/.vio_px4.json", "--belly-port", str(port),
                "--belly-calib", os.path.join(ROOT, "real/jetson/belly_calib.json"), "--belly-flag", d + "/none"],
        "obs": ["obstacle_px4.py", "--floor-ransac", "--state-file", st + "/.obstacles.json"],
        "off": ["offboard_node.py", "--shadow-follow", "--bat-sag-comp", "--http-port", str(http), "--log", d + "/offboard", "--state-file",
                st + "/.offboard.json", "--vio-state", st + "/.vio_px4.json", "--obs-state", st + "/.obstacles.json",
                "--pad-state", st + "/.pad_fix.json", "--ir-tex-state", st + "/.ir_texture.json"],
        "view": ["vio_view.py", "--port", str(http + 1), "--reset-speed", "0", "--reset-dist", "0"],
    }
    if small:           # as vio_bench.sh without --full-pics
        c["sup"] += ["--depth-topic", "/camera/depth/small"]
        c["obs"] += ["--depth-topic", "/camera/depth/small"]
        c["view"] += ["--cam-topic", "/camera/infra1/half"]
    return {k: [sys.executable, os.path.join(src, c[k][0])] + c[k][1:] for k in nodes}


def one(src, a, sub, domain):
    """{node: % of a core} for one run."""
    import socket
    import struct
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped, Vector3Stamped
    from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition, VehicleOdometry, VehicleStatus
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image, LaserScan, PointCloud2
    from lidar_truth import rows
    from replay_bag_supervisor import belly_packets, feature_counts, find_csv

    d = tempfile.mkdtemp(prefix="cpu_bench_", dir="/dev/shm")
    with open(d + "/dds.xml", "w") as f:
        f.write(SHM_XML)
    os.environ["ROS_DOMAIN_ID"], os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(domain), d + "/dds.xml"
    env = dict(os.environ, DRONE_GPU_BACKEND=a.backend, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    os.makedirs(d + "/shm")
    os.makedirs(d + "/maps")
    shutil.copy2(MAP, d + "/maps/")
    port, http = 24000 + domain, 15000 + 10 * domain
    topics = {"/fmu/out/vehicle_odometry": VehicleOdometry, "/fmu/out/vehicle_local_position_v1": VehicleLocalPosition,
              "/fmu/out/vehicle_attitude": VehicleAttitude, "/ov_msckf/poseimu": PoseWithCovarianceStamped, "/scan": LaserScan,
              "/camera/infra1/exposure": Vector3Stamped, "/fmu/out/vehicle_status_v4": VehicleStatus}
    ev = [(ts * 1e-9, tp, x) for ts, tp, x in rows(a.bag, tuple(topics))]
    t0, t1 = ev[0][0], ev[-1][0]
    f = find_csv(a.bag, "pos_supervisor_*.csv")
    ev += [(t, "feat", n) for t, n in feature_counts(f, t0, t1)] if f else []
    fb = find_csv(a.bag, "belly_vel_*_frames.csv")
    ev += [(t, "belly", p) for t, p in belly_packets(fb, os.path.join(ROOT, "real/jetson/belly_calib.json"), t0, t1)] if fb else []
    dep = np.load(os.path.join(ROOT, "data_bench/depth_cap/depth_cap_desk.npz"))["depth"][:, ::sub, ::sub]
    rng = np.random.RandomState(0)

    def image(arr, enc):
        m = Image()
        m.header.frame_id = "cam"
        m.height, m.width, m.encoding, m.step = arr.shape[0], arr.shape[1], enc, arr.shape[1] * arr.itemsize
        m.data = arr.tobytes()
        return bytearray(serialize_message(m))
    dmsg = [image(x, "16UC1") for x in dep]
    imsg = [image(rng.randint(40, 90, (240, 320) if sub > 1 else (480, 640), np.uint8), "mono8") for _ in range(4)]
    dt, it = ("/camera/depth/small", "/camera/infra1/half") if sub > 1 else ("/camera/depth/image_rect_raw", "/camera/infra1/image_rect_raw")
    n_img = int((t1 - t0) * 15)
    ev += [(t0 + k / 15.0, dt, dmsg[k % len(dmsg)]) for k in range(n_img)]
    ev += [(t0 + k / 15.0 + 0.033, it, imsg[k % 4]) for k in range(n_img)]
    ev.sort(key=lambda e: e[0])

    spin = [subprocess.Popen(["chrt", "-i", "0", "taskset", "-c", str(c), sys.executable, "-c", "while True: pass"]) for c in CORES]
    procs = {}
    logs = []
    try:
        for k, c in commands(src, d, port, a.nodes.split(","), http, sub > 1).items():
            if a.wrap:
                c = [c[0], a.wrap, os.path.join(os.path.dirname(os.path.abspath(a.wrap)), k)] + c[1:]
            logs.append(open("%s/%s.log" % (d, k), "w"))
            procs[k] = subprocess.Popen(["taskset", "-c", ",".join(map(str, CORES))] + c, stdout=logs[-1], stderr=subprocess.STDOUT, env=env,
                                        start_new_session=True)
        rclpy.init()
        node = rclpy.create_node("cpu_bench")
        q = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        qi = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        # the laptop's px4_msgs is older than the FC's: the status goes out rebuilt, under the name this build listens to
        pubs = {k: node.create_publisher(c, k if "status" not in k else "/fmu/out/vehicle_status_v1", q) for k, c in topics.items()}
        for k in (dt, it):
            pubs[k] = node.create_publisher(Image, k, qi)
        pf = {k: node.create_publisher(PointCloud2, "/ov_msckf/points_" + k, q) for k in ("msckf", "slam")}
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        got = {"obst": 0, "ev": 0}
        w_end = time.time() + 25
        while time.time() < w_end and "sup" in procs and pubs["/scan"].get_subscription_count() < 1 + ("obs" in procs):
            time.sleep(0.1)
        time.sleep(2.0)
        shift = time.time() + 0.3 - t0
        s_us = int(round(shift * 1e6))
        c0 = x0 = w0 = None
        for t, tp, x in ev:
            now = time.time()
            if t + shift > now:
                time.sleep(t + shift - now)
            if c0 is None and t - t0 >= a.warm:
                c0, w0 = {k: cpu_s(p.pid) for k, p in procs.items()}, time.monotonic()
                x0 = {k: ctx(p.pid) for k, p in procs.items()}
            if c0 is not None and time.monotonic() - w0 >= a.seconds:
                break
            if tp == "feat":
                for k, n in (("msckf", 0), ("slam", x)):
                    m = PointCloud2()
                    m.height, m.width = 1, n
                    pf[k].publish(m)
            elif tp == "belly":
                sk.sendto(json.dumps(dict(x, t=x["t"] + shift)).encode(), ("127.0.0.1", port))
            elif "status" in tp:
                m = VehicleStatus()
                m.timestamp = struct.unpack_from("<Q", x, 4)[0] + s_us
                m.armed_time, m.arming_state, m.nav_state = struct.unpack_from("<Q", x, 12)[0], x[28], x[45]
                pubs[tp].publish(m)
            elif tp.startswith("/fmu"):
                b = bytearray(x)
                a0, a1 = struct.unpack_from("<QQ", b, 4)
                struct.pack_into("<QQ", b, 4, a0 + s_us, a1 + s_us)
                pubs[tp].publish(bytes(b))
            else:
                b = x if tp in (dt, it) else bytearray(x)
                ns = int((t + shift) * 1e9)
                if tp in ("/scan", "/ov_msckf/poseimu"):
                    s, n = struct.unpack_from("<iI", b, 4)
                    ns = s * 1000000000 + n + s_us * 1000
                struct.pack_into("<iI", b, 4, ns // 1000000000, ns % 1000000000)
                pubs[tp].publish(bytes(b))
        w = time.monotonic() - w0
        res = {k: 100.0 * (cpu_s(p.pid) - c0[k]) / w for k, p in procs.items()}
        wake = {k: (ctx(p.pid) - x0[k]) / w for k, p in procs.items()}
        try:
            o = json.load(open(d + "/shm/.obstacles.json"))
            v = json.load(open(d + "/shm/.vio_px4.json"))
            got = {"obst_hz": o["rate_hz"], "depth_in_hz": o["depth_in_hz"], "depth_hz": o["depth_hz"], "lidar_hz": o["lidar_hz"], "ev_hz": v["rate_hz"], "src": v["source"]}
        except (OSError, ValueError, KeyError) as e:
            got = {"state": repr(e)}
        dead = [k for k, p in procs.items() if p.poll() is not None]
        if dead:
            got["DEAD"] = dead
            for k in dead:
                print(open("%s/%s.log" % (d, k)).read()[-1500:])
        threads = {k: sorted(((float(sum(int(x) for x in open("/proc/%d/task/%s/stat" % (p.pid, t)).read().rsplit(")", 1)[1].split()[11:13])) / HZ),
                              open("/proc/%d/task/%s/comm" % (p.pid, t)).read().strip()) for t in os.listdir("/proc/%d/task" % p.pid))[::-1][:6]
                   for k, p in procs.items()}
        got["cpu_s"] = {k: {"children": round(sum(cpu_s(c) for c in tree(p.pid)[1:]) + sum(int(x) for x in open("/proc/%d/stat" % p.pid).read().rsplit(")", 1)[1].split()[13:15]) / HZ, 1),
                            "threads": [x[0] for x in threads[k][:4]]} for k, p in procs.items()} if a.threads else None
        for p in procs.values() if a.wrap else ():
            p.send_signal(signal.SIGUSR1)
        node.destroy_node()
        rclpy.shutdown()
        time.sleep(2.0 if a.wrap else 0.0)
        return res, wake, got
    finally:
        for p in procs.values():
            try:
                os.killpg(p.pid, signal.SIGINT)
            except OSError:
                pass
        time.sleep(1.5)
        for p in list(procs.values()):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
        for p in spin:
            p.kill()
        for f in logs:
            f.close()
        if a.keep:
            print("kept", d)
        else:
            shutil.rmtree(d, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", action="append", required=True, help="name=dir, or name=dir@N to send depth pictures of every Nth pixel")
    ap.add_argument("--bag", default=BAG)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--warm", type=float, default=12.0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--nodes", default="sup,obs,off,view")
    ap.add_argument("--backend", default="numpy", help="DRONE_GPU_BACKEND for the nodes: numpy (as on the Nano until 2026-12-30) or cpp")
    ap.add_argument("--depth-sub", type=int, default=1)
    ap.add_argument("--domain", type=int, default=71)
    ap.add_argument("--threads", action="store_true", help="also show CPU seconds since the start: the 4 busiest threads and the child processes")
    ap.add_argument("--keep", action="store_true", help="keep the logs of every run in /dev/shm")
    ap.add_argument("--wrap", default="", help="a script put in front of every node (a profiler): python3 <wrap> <out prefix> <node> ...; it gets SIGUSR1 at the end")
    ap.add_argument("--json", default="", help="write all runs here")
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:                 # one run in its own process: rclpy starts once per domain
        src, sub, dom = a.child.rsplit("@", 2)
        print("RESULT " + json.dumps(one(src, a, int(sub), int(dom))))
        return
    R = {}
    n = 0
    for _ in range(a.repeat):
        for s in a.src:         # versions take turns, so a warm laptop hits all the same
            name, src = s.split("=", 1)
            src, sub = src.rsplit("@", 1) if "@" in src else (src, a.depth_sub)
            n += 1
            av = [x for x in sys.argv[1:]]
            o = subprocess.run([sys.executable, os.path.abspath(__file__)] + av + ["--child", "%s@%s@%d" % (os.path.abspath(src), sub, a.domain + n % 20)],
                               capture_output=True, text=True)
            q = [ln for ln in o.stdout.splitlines() if ln.startswith("RESULT ")]
            if not q:
                print(name, "failed:", o.stdout[-1500:], o.stderr[-1500:])
                continue
            r = json.loads(q[0][7:])
            R.setdefault(name, []).append(r)
            print("%-8s " % name + "  ".join("%s %5.2f %%" % kv for kv in r[0].items()) + "   sum %.2f   %s" % (sum(r[0].values()), r[2]), flush=True)
    print("\nmedian % of a laptop core (wake-ups a second)")
    base = None
    for name, L in R.items():
        med = {k: statistics.median(r[0][k] for r in L) for k in L[0][0]}
        wk = {k: statistics.median(r[1][k] for r in L) for k in L[0][0]}
        base = base or med
        print("%-8s " % name + "  ".join("%s %5.2f (%4.0f) %+4.0f%%" % (k, med[k], wk[k], 100 * (med[k] / base[k] - 1)) for k in med)
              + "   sum %.2f %+.0f%%" % (sum(med.values()), 100 * (sum(med.values()) / sum(base.values()) - 1)))
    if a.json:
        json.dump(R, open(a.json, "w"))


if __name__ == "__main__":
    main()
