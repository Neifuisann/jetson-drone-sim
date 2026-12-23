#!/usr/bin/env python3
"""Camera images of a flight, kept in RAM and saved to the SD card after landing.

Usage (in the VIO container, detached; it ends by itself after --hours):
  ssh jetson 'docker exec -d drone-ros-vio /ros_entrypoint.sh nice -n 10 python3 /scripts/ir_ram_rec.py'
  ... --now 20        record 20 s at once, disarmed (bench test)
  python3 ir_ram_rec.py --unpack ir_<t>.bin <folder>     on the laptop: <cam>_<stamp ns>.jpg

Why: the flight bag leaves the images out. Raw they are 9 MB/s, which filled the SD card's write cache and stalled the Jetson for
37 s (log85). Here both IR images go as JPEG (quality 90) into /dev/shm while the FC is armed, at most --max-mb over all flights, and
nothing touches the SD card before the drone is disarmed. Then the file is written slowly (4 MB/s, a sync per MB). A new arming stops the copying.
Images come to about 1.7 MB/s and are saved at about 3.4 MB/s (2026-12-23), so keep the power on after the last landing for half as long
as the flight took, plus a margin: a power cut before "saved" loses the images. On at VIO start only if ~/drone_ws/data/.ir_ram exists.
File: per image  <I cam 0|1> <Q stamp ns> <I bytes>  then the JPEG. Status: /dev/shm/drone_vio/.ir_rec.json
"""
import argparse
import json
import os
import struct
import sys
import threading
import time

HEAD = struct.Struct("<IQI")
RAM = "/dev/shm/drone_vio"
FRAME_NS = 1e9 / 15.0     # rs_ir_pub.py --alternate: 15 clean pairs a second


def unpack(path, out):
    os.makedirs(out, exist_ok=True)
    n = 0
    with open(path, "rb") as f:
        while True:
            h = f.read(HEAD.size)
            if len(h) < HEAD.size:
                break
            cam, t, size = HEAD.unpack(h)
            b = f.read(size)
            if len(b) < size:
                break
            with open(os.path.join(out, "%d_%d.jpg" % (cam, t)), "wb") as g:
                g.write(b)
            n += 1
    print("%d images -> %s" % (n, out))


def armed():
    """True / False, or None when the status is missing or old."""
    p = os.path.join(RAM, ".offboard.json")
    try:
        if time.time() - os.path.getmtime(p) > 3.0:
            return None
        with open(p) as f:
            return bool(json.load(f).get("armed"))
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--now", type=float, default=0.0)
    ap.add_argument("--max-mb", type=float, default=900.0)
    ap.add_argument("--min-free-mb", type=float, default=700.0, help="stop when the Jetson has less memory left")
    ap.add_argument("--queue", type=int, default=45, help="images waiting per camera: 45 = 3 s, 14 MB. With 3, flight #16 kept only 8-14 of 15 Hz "
                    "(not reproduced on the bench, so not proven to be the cause: see lost in the log)")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--out", default="/data/ir_ram")
    ap.add_argument("--ram", default=RAM, help="folder for the images before they are saved (tests beside the running recorder)")
    a = ap.parse_args()
    import cv2
    import numpy as np
    import rclpy
    from sensor_msgs.msg import Image
    cv2.setNumThreads(1)
    w, h = 640, 480
    lock = threading.Lock()
    st = {"f": None, "path": None, "n": 0, "mb": 0.0, "full": False, "last": [0, 0], "lost": 0}
    par = [cv2.IMWRITE_JPEG_QUALITY, a.quality]

    def free_mb():
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable"):
                    return int(ln.split()[1]) / 1024.0
        return 0.0

    def held():
        return sum(os.path.getsize(os.path.join(a.ram, x)) for x in os.listdir(a.ram) if x.startswith("ir_") and x.endswith(".bin")) / 1e6

    def on_img(raw, cam):
        if st["f"] is None or len(raw) < w * h or st["full"]:
            return
        sec, ns = struct.unpack_from("<iI", raw, 4)  # after the 4-byte CDR header: std_msgs/Header stamp
        t_ns = sec * 1000000000 + ns
        if st["last"][cam]:
            st["lost"] += max(0, int(round((t_ns - st["last"][cam]) / FRAME_NS)) - 1)
        st["last"][cam] = t_ns
        ok, j = cv2.imencode(".jpg", np.frombuffer(raw[-w * h:], np.uint8).reshape(h, w), par)
        if not ok:
            return
        b = j.tobytes()
        with lock:
            if st["f"] is None:
                return
            st["f"].write(HEAD.pack(cam, t_ns, len(b)) + b)
            st["n"] += 1
            st["mb"] += len(b) / 1e6

    def start():
        p = os.path.join(a.ram, time.strftime("ir_%Y%m%d_%H%M%S.bin", time.gmtime()))
        with lock:
            st.update(f=open(p, "wb"), path=p, n=0, mb=0.0, full=False, last=[0, 0], lost=0)
        print("ir_ram_rec: recording %s" % p, flush=True)

    def stop():
        with lock:
            f, st["f"] = st["f"], None
        f.close()
        print("ir_ram_rec: %d images, %d lost, %.0f MB in RAM" % (st["n"], st["lost"], st["mb"]), flush=True)

    def status(state):
        p = os.path.join(a.ram, ".ir_rec.json")
        with open(p + ".tmp", "w") as f:
            json.dump({"t": time.time(), "state": state, "images": st["n"], "lost": st["lost"], "mb": round(st["mb"], 1), "held_mb": round(held(), 1),
                       "full": st["full"]}, f)
        os.rename(p + ".tmp", p)

    def save_one():
        """Copy the oldest RAM file to the SD card while disarmed. Returns False if there is none."""
        fs = sorted(x for x in os.listdir(a.ram) if x.startswith("ir_") and x.endswith(".bin"))
        if not fs:
            return False
        src, dst = os.path.join(a.ram, fs[0]), os.path.join(a.out, fs[0])
        os.makedirs(a.out, exist_ok=True)
        with open(src, "rb") as r, open(dst + ".part", "wb") as o:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                o.write(b)
                o.flush()
                os.fsync(o.fileno())
                if armed():
                    print("ir_ram_rec: armed again, copying stopped", flush=True)
                    return True
                status("saving")
                time.sleep(0.25)
        os.rename(dst + ".part", dst)
        os.remove(src)
        print("ir_ram_rec: saved %s" % dst, flush=True)
        return True

    rclpy.init()
    node = rclpy.create_node("ir_ram_rec")
    for cam, t in ((0, "/camera/infra1/image_rect_raw"), (1, "/camera/infra2/image_rect_raw")):
        node.create_subscription(Image, t, lambda raw, c=cam: on_img(raw, c), a.queue, raw=True)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    t_end = time.time() + a.hours * 3600.0
    t_now = time.time() + a.now
    lost = 0
    if a.now:
        start()
    while time.time() < t_end:
        up = armed()
        if a.now:
            up = time.time() < t_now
        if st["f"] is None:
            if up:
                start()
            elif up is False and not save_one() and a.now:
                break
        else:
            st["full"] = held() > a.max_mb or free_mb() < a.min_free_mb
            lost = lost + 1 if up is None else 0
            if up is False or lost > 20:
                stop()
                lost = 0
        status("recording" if st["f"] is not None else "waiting")
        time.sleep(0.5)
    if st["f"] is not None:
        stop()
    status("ended")
    rclpy.shutdown()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--unpack":
        unpack(sys.argv[2], sys.argv[3])
    else:
        main()
