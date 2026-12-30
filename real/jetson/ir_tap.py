#!/usr/bin/env python3
"""Left IR image -> raw GRAY8 frames over TCP 127.0.0.1:5610 -> bench_ctl.py's hardware H.264 encoder
-> RTP through the wfb tunnel -> bench_gui.py (UDP 5601 on the laptop). Runs in the VIO container
(vio_bench.sh starts it). Python 3.6, rclpy.

Why not vio_view's JPEGs: the window fetched one JPEG per 1.5 s over HTTP (choppy, ~0.7 fps).
Why raw bytes: rclpy turning a 300 KB Image into a Python message is slow on the Nano
(vio_view.py notes ~a core for the 1.8 MB trackhist at 15 Hz). The subscription takes the serialized
message (raw=True) and the pixels are its last width*height bytes (the data field ends the CDR
message), so nothing is deserialized: ~2-3 % of a core at 15 Hz.
Contrast: CLAHE (clip 10, 8x8 tiles), the histogram_method OpenVINS runs before tracking
(estimator_config.yaml), so the window shows what the tracker works on. The raw IR is linear with a
black level of ~17 grey and looked "too dark" in the lamp-lit hall at 8-12 ms although its detail
was there (sweep 2026-11-21). Like OpenVINS (downsample_cameras): pyrDown to 320x240, CLAHE, then
back up to 640x480 for the encoder. CLAHE on the full 640x480 cost 21 % of a core (2026-11-21).
vio_bench.sh gives it /camera/infra1/half since 2026-12-30 (77 kB a picture instead of 307 kB): it is only scaled back up here.
--raw sends the camera's real brightness instead; the "IR brightness" line in the window always
comes from the raw image.
"""
import argparse
import socket
import time

import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--topic", default="/camera/infra1/image_rect_raw")
    ap.add_argument("--src-width", type=int, help="picture size of --topic, default --width x --height")
    ap.add_argument("--src-height", type=int)
    ap.add_argument("--port", type=int, default=5610)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--raw", action="store_true", help="no CLAHE: the camera's real brightness")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))
    a.src_width, a.src_height = a.src_width or a.width, a.src_height or a.height
    n = a.src_width * a.src_height
    st = {"sock": None, "t_try": 0.0, "sent": 0, "t_log": time.time()}

    def connect():
        if time.time() - st["t_try"] < 1.0:
            return None
        st["t_try"] = time.time()
        try:
            s = socket.create_connection(("127.0.0.1", a.port), timeout=0.5)
            s.settimeout(0.5)
            print("ir_tap: connected to the encoder on :%d" % a.port, flush=True)
            return s
        except OSError:
            return None

    def on_img(raw):
        if len(raw) < a.src_width * a.src_height:
            return
        if st["sock"] is None:
            st["sock"] = connect()
            if st["sock"] is None:
                return
        try:
            px = raw[-n:]
            if not a.raw or n != a.width * a.height:
                small = np.frombuffer(px, np.uint8).reshape(a.src_height, a.src_width)
                if not a.raw:
                    small = clahe.apply(cv2.pyrDown(small) if a.src_width >= a.width else small)
                px = cv2.resize(small, (a.width, a.height), interpolation=cv2.INTER_LINEAR)
            st["sock"].sendall(px)
            st["sent"] += 1
        except OSError:  # encoder restarted or stuck: drop it, reconnect on a later frame
            st["sock"].close()
            st["sock"] = None
        if time.time() - st["t_log"] > 60:
            print("ir_tap: %.1f fps sent" % (st["sent"] / (time.time() - st["t_log"])), flush=True)
            st["sent"], st["t_log"] = 0, time.time()

    rclpy.init()
    node = rclpy.create_node("ir_tap")
    node.create_subscription(Image, a.topic, on_img, 2, raw=True)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
