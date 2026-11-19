#!/usr/bin/env python3
"""Pi Camera Module 3 on the drone: capture at 120 fps, stream a few of them over the LAN.

Runs on the Raspberry Pi. Settings chosen against prop vibration (see real/camera/README.md):
  - sensor mode 1536x864 @ 120 fps (binned, fast readout = less rolling-shutter wobble)
  - short fixed exposure (default 1 ms) so a frame is too short to smear the vibration
  - high analogue gain to make up for the light lost
  - autofocus off, lens fixed at 2 m (0.5 dioptres), so the lens does not hunt

Of every N captured frames (default 4, so 30 fps out) only one is sent: by default the sharpest
of the group, scored on the small low-res stream, so a frame caught mid-shake is skipped.

Stream: http://<pi>:8000/  (browser page), /stream.mjpg (MJPEG, also opens in OpenCV / VLC),
/snapshot.jpg (one frame).
"""

import argparse
import array
import fcntl
import queue
import signal
import socket
import termios
import threading
import time
from http import server

import numpy as np
import simplejpeg
from libcamera import controls
from picamera2 import Picamera2

SENSOR_MODE = (1536, 864)   # the IMX708 mode that runs at 120 fps
LORES = (384, 216)          # small stream used only to score sharpness


def parse_size(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def sharpness(y):
    """Mean squared gradient of a luma image: drops when the frame is motion-blurred."""
    y = y.astype(np.int16)
    gx = np.diff(y, axis=1)
    gy = np.diff(y, axis=0)
    return float((gx * gx).mean() + (gy * gy).mean())


class Latest:
    """Holds the newest JPEG and wakes every streaming client when it changes."""

    def __init__(self):
        self.jpeg = None
        self.stamp = 0.0    # Pi wall-clock time the frame was captured
        self.seq = 0
        self.cond = threading.Condition()
        self.clients = 0

    def publish(self, jpeg, stamp):
        with self.cond:
            self.jpeg, self.stamp = jpeg, stamp
            self.seq += 1
            self.cond.notify_all()


def unsent_bytes(sock):
    """Bytes still in the socket's send queue (not yet acknowledged by the viewer)."""
    buf = array.array("i", [0])
    fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ, buf)
    return buf[0]


def build_camera(args):
    cam = Picamera2()
    frame_us = int(round(1e6 / args.fps))
    if args.exposure_us > frame_us:
        raise SystemExit(f"--exposure-us {args.exposure_us} is longer than a frame at "
                         f"{args.fps} fps ({frame_us} us)")

    ctrl = {
        "FrameDurationLimits": (frame_us, frame_us),
        "AfMode": controls.AfModeEnum.Manual,
        "LensPosition": 1.0 / args.focus_m,
        "ExposureTime": args.exposure_us,
    }
    # libcamera 0.5+ has explicit modes; older versions use AeEnable plus "ExposureTime set
    # means fixed shutter, gain still automatic".
    has_modes = "ExposureTimeMode" in cam.camera_controls
    if has_modes:
        ctrl["ExposureTimeMode"] = controls.ExposureTimeModeEnum.Manual
    if args.gain > 0:
        ctrl["AnalogueGain"] = args.gain
        if has_modes:
            ctrl["AnalogueGainMode"] = controls.AnalogueGainModeEnum.Manual
        else:
            ctrl["AeEnable"] = False
    elif has_modes:
        ctrl["AnalogueGainMode"] = controls.AnalogueGainModeEnum.Auto

    cfg = cam.create_video_configuration(
        main={"size": args.size, "format": "YUV420"},
        lores={"size": LORES, "format": "YUV420"},
        raw={"size": SENSOR_MODE},
        buffer_count=8,
        controls=ctrl,
    )
    cam.configure(cfg)
    return cam


def yuv420_to_jpeg(arr, w, h, quality):
    y = arr[:h, :w]
    u = arr[h:h + h // 4].reshape(h // 2, -1)[:, :w // 2]
    v = arr[h + h // 4:h + h // 2].reshape(h // 2, -1)[:, :w // 2]
    return simplejpeg.encode_jpeg_yuv_planes(
        np.ascontiguousarray(y), np.ascontiguousarray(u), np.ascontiguousarray(v),
        quality=quality)


def encoder_loop(jobs, latest, w, h, quality, stats):
    while True:
        job = jobs.get()
        if job is None:
            return
        arr, stamp = job
        latest.publish(yuv420_to_jpeg(arr, w, h, quality), stamp)
        stats["sent"] += 1


def capture_loop(cam, args, jobs, latest, stats, stop):
    w, h = args.size
    lw, lh = LORES
    best, best_score, n = None, -1.0, 0
    while not stop.is_set():
        req = cam.capture_request()
        stats["captured"] += 1
        n += 1
        if args.pick == "sharpest":
            score = sharpness(req.make_array("lores")[:lh, :lw])
        else:
            score = float(n)  # newest wins
        if score > best_score:
            if best is not None:
                best.release()
            best, best_score, best_t = req, score, time.time()
        else:
            req.release()

        if n < args.send_every:
            continue
        stats["md"] = best.get_metadata()
        if latest.clients > 0 or args.always_encode:
            arr = best.make_array("main")
            try:
                jobs.put_nowait((arr, best_t))
            except queue.Full:
                stats["dropped"] += 1   # encoder still busy with the previous frame
        best.release()
        best, best_score, n = None, -1.0, 0
    if best is not None:
        best.release()


def make_handler(latest, args, stats):
    w, h = args.size
    out_fps = args.fps / args.send_every
    page = (f"<html><head><title>drone cam</title></head><body style='margin:0;background:#111'>"
            f"<img src='stream.mjpg' style='width:100%;max-width:{w}px'>"
            f"<p style='color:#ccc;font-family:sans-serif'>{w}x{h}, {out_fps:.0f} fps out of "
            f"{args.fps} captured, exposure {args.exposure_us} us, "
            f"gain {'auto' if args.gain <= 0 else args.gain}, focus {args.focus_m} m</p>"
            f"</body></html>").encode()

    class Handler(server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(page, "text/html")
            elif self.path == "/snapshot.jpg":
                with latest.cond:
                    latest.clients += 1
                    try:
                        latest.cond.wait(timeout=2.0)
                        jpeg = latest.jpeg
                    finally:
                        latest.clients -= 1
                if jpeg is None:
                    self.send_error(503, "no frame yet")
                else:
                    self._send(jpeg, "image/jpeg")
            elif self.path == "/stream.mjpg":
                self._stream()
            else:
                self.send_error(404)

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream(self):
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with latest.cond:
                latest.clients += 1
            sent_seq = 0
            try:
                while True:
                    with latest.cond:
                        if latest.seq == sent_seq and not latest.cond.wait(timeout=2.0):
                            continue
                        jpeg, stamp, sent_seq = latest.jpeg, latest.stamp, latest.seq
                    # Never queue: if the viewer has not taken the last frame yet, skip this
                    # one. A slow link then gets fewer frames, not older ones.
                    if unsent_bytes(self.connection) > len(jpeg):
                        stats["skipped"] += 1
                        continue
                    self.wfile.write(b"".join((
                        b"--FRAME\r\nContent-Type: image/jpeg\r\n",
                        f"Content-Length: {len(jpeg)}\r\nX-Timestamp: {stamp:.6f}\r\n\r\n".encode(),
                        jpeg, b"\r\n")))
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with latest.cond:
                    latest.clients -= 1

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fps", type=float, default=120, help="capture rate (default 120)")
    p.add_argument("--send-every", type=int, default=4,
                   help="send one frame per this many captured (default 4: 30 fps out)")
    p.add_argument("--pick", choices=["sharpest", "latest"], default="sharpest",
                   help="which frame of each group to send (default sharpest)")
    p.add_argument("--exposure-us", type=int, default=1000, help="exposure time, us (default 1000)")
    p.add_argument("--gain", type=float, default=8.0,
                   help="analogue gain, 1-16 (default 8); 0 = automatic gain, exposure stays fixed")
    p.add_argument("--focus-m", type=float, default=2.0, help="fixed focus distance, m (default 2)")
    p.add_argument("--size", type=parse_size, default=SENSOR_MODE,
                   help="streamed image size WxH (default 1536x864; e.g. 960x540 for less bandwidth)")
    p.add_argument("--quality", type=int, default=80, help="JPEG quality (default 80)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--always-encode", action="store_true",
                   help="encode even with no client connected (otherwise skipped to save CPU)")
    p.add_argument("--status-every", type=float, default=2.0,
                   help="seconds between status lines (default 2; the boot service uses 60)")
    args = p.parse_args()
    if args.send_every < 1:
        p.error("--send-every must be 1 or more")

    cam = build_camera(args)
    latest = Latest()
    stats = {"captured": 0, "sent": 0, "dropped": 0, "skipped": 0, "md": {}}
    jobs = queue.Queue(maxsize=1)
    stop = threading.Event()

    cam.start()
    threading.Thread(target=encoder_loop, daemon=True,
                     args=(jobs, latest, *args.size, args.quality, stats)).start()
    cap = threading.Thread(target=capture_loop, daemon=True,
                           args=(cam, args, jobs, latest, stats, stop))
    cap.start()

    httpd = server.ThreadingHTTPServer(("", args.port), make_handler(latest, args, stats))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"streaming on http://<this-pi>:{args.port}/  (Ctrl-C to stop)", flush=True)

    def on_sigterm(*_):
        raise KeyboardInterrupt   # systemd stop: close the camera cleanly, like Ctrl-C
    signal.signal(signal.SIGTERM, on_sigterm)

    try:
        last = time.monotonic()
        last_cap = last_sent = 0
        while cap.is_alive():
            time.sleep(args.status_every)
            now = time.monotonic()
            dt = now - last
            md = stats["md"]
            print(f"capture {(stats['captured'] - last_cap) / dt:6.1f} fps | "
                  f"sent {(stats['sent'] - last_sent) / dt:5.1f} fps | "
                  f"clients {latest.clients} | dropped {stats['dropped']} | skipped {stats['skipped']} | "
                  f"exp {md.get('ExposureTime', '?')} us | "
                  f"gain {md.get('AnalogueGain', 0):.1f} | "
                  f"lens {md.get('LensPosition', 0):.2f} dpt | "
                  f"frame {md.get('FrameDuration', '?')} us", flush=True)
            last, last_cap, last_sent = now, stats["captured"], stats["sent"]
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        cap.join(timeout=1.0)
        jobs.put(None)
        httpd.shutdown()
        cam.stop()


if __name__ == "__main__":
    main()
