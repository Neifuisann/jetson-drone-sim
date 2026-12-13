#!/usr/bin/env python3
"""Live browser view of the bench VIO (no rviz): what OpenVINS sees and where it thinks it is.

Started by vio_bench.sh inside the drone-ros-vio container. Listens on 127.0.0.1 only; from the
laptop:  ssh -N -L 8091:localhost:8091 jetson-wifi   then open http://localhost:8091

  left   /ov_msckf/trackhist: both IR images with OpenVINS's feature tracks (MJPEG, ~7 fps);
         before OpenVINS publishes it, the raw left IR image. One-frame grabs (bench_ctl.py /ir.jpg)
         get the raw left IR image: tracks only for a stream held open > 4 s (WATCH_S)
  right  top-down path from /ov_msckf/poseimu (VIO world frame: z up, x = heading at start),
         height plot, position/speed, camera and VIO update rates

Divergence watchdog: OpenVINS never recovers once it has lost track (it then integrates the IMU
alone and runs away at tens of m/s). If the pose moves faster than --reset-speed for half a second,
or ends up more than --reset-dist from the start, this kills the OpenVINS node; vio_bench.sh
starts it again, and it re-initialises as soon as the bench is held still.
"""
import argparse
import json
import socketserver
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

from depth_obstacle import parse_image  # CDR fast path: no Python Image object for 1.8 MB frames

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Bench VIO</title>
<style>
:root{--bg:#0f1115;--panel:#161a21;--fg:#d8dee9;--dim:#7b8494;--grid:#262c37;--path:#88c0d0;--me:#ebcb8b;--ok:#a3be8c;--bad:#bf616a;--z:#b48ead}
@media (prefers-color-scheme: light){:root{--bg:#f6f7f9;--panel:#ffffff;--fg:#1f2328;--dim:#6b7380;--grid:#e3e6ea;--path:#1f6feb;--me:#9a6700;--ok:#1a7f37;--bad:#cf222e;--z:#8250df}}
*{box-sizing:border-box} html,body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
header{display:flex;gap:14px;align-items:center;flex-wrap:wrap;padding:10px 16px}
header b{font-size:15px} .pill{padding:2px 9px;border-radius:999px;border:1px solid var(--dim);color:var(--dim)}
.pill.ok{border-color:var(--ok);color:var(--ok)} .pill.bad{border-color:var(--bad);color:var(--bad)}
main{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:12px;padding:0 16px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border-radius:10px;padding:10px;min-width:0}
.card h2{margin:0 0 8px;font-size:13px;font-weight:600;color:var(--dim)}
img{width:100%;display:block;border-radius:6px;background:#000;aspect-ratio:8/3;object-fit:contain}
canvas{width:100%;display:block} #path{aspect-ratio:1/1} #z{height:90px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td{padding:3px 4px} td:first-child{color:var(--dim)} td.n{text-align:right;font-family:ui-monospace,monospace}
button{background:none;color:var(--fg);border:1px solid var(--dim);border-radius:6px;padding:3px 10px;cursor:pointer}
button.on{border-color:var(--path);color:var(--path)} .row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:6px}
</style></head><body>
<header><b>Bench VIO</b><span id="st" class="pill">waiting...</span><span id="rates" style="color:var(--dim)"></span><span id="rst" class="pill bad" hidden></span></header>
<main>
<div class="card"><h2>What OpenVINS sees (left | right IR, tracked features)</h2><img src="/stream.mjpg" alt="tracks"></div>
<div class="card"><h2>Path from above (VIO world frame, start at the cross)</h2>
<div class="row">scale <button data-r="0.5">0.5 m</button><button data-r="1">1 m</button><button data-r="2">2 m</button><button data-r="5">5 m</button><button data-r="20">20 m</button><button id="clr">clear trail</button></div>
<canvas id="path"></canvas><h2 style="margin-top:8px">Height z (last 60 s)</h2><canvas id="z"></canvas>
<table>
<tr><td>position x y z</td><td class="n" id="pos">-</td></tr>
<tr><td>speed</td><td class="n" id="spd">-</td></tr>
<tr><td>distance travelled</td><td class="n" id="dist">-</td></tr>
<tr><td>distance from start</td><td class="n" id="home">-</td></tr>
<tr><td>yaw</td><td class="n" id="yaw">-</td></tr>
</table></div>
</main>
<script>
const $=id=>document.getElementById(id), css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let R=1, S=null, clearAt=0;
document.querySelectorAll('button[data-r]').forEach(b=>b.onclick=()=>{R=+b.dataset.r;mark();draw()});
$('clr').onclick=()=>{clearAt=S?S.path.length?S.path[S.path.length-1][0]:0:0;draw()};
function mark(){document.querySelectorAll('button[data-r]').forEach(b=>b.classList.toggle('on',+b.dataset.r===R))}
function sizeC(c){const d=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*d;c.height=h*d;const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);return [g,w,h]}
function draw(){
  if(!S)return; const [g,W,H]=sizeC($('path')); g.fillStyle=css('--panel');g.fillRect(0,0,W,H);
  const cx=W/2,cy=H/2,s=(Math.min(W,H)/2-10)/R; g.strokeStyle=css('--grid');g.lineWidth=1;
  const step=R<=1?0.25:R<=2?0.5:R<=5?1:5;
  for(let v=-R;v<=R+1e-9;v+=step){const p=Math.round(v/step)*step; g.beginPath();g.moveTo(cx+p*s,0);g.lineTo(cx+p*s,H);g.moveTo(0,cy-p*s);g.lineTo(W,cy-p*s);g.stroke()}
  g.fillStyle=css('--dim');g.font='11px system-ui';g.fillText(step+' m grid',8,H-8);g.fillText('+x',W-20,cy-4);g.fillText('+y',cx+4,12);
  g.strokeStyle=css('--dim');g.beginPath();g.moveTo(cx-6,cy);g.lineTo(cx+6,cy);g.moveTo(cx,cy-6);g.lineTo(cx,cy+6);g.stroke();
  const P=S.path.filter(p=>p[0]>=clearAt);
  if(P.length){g.strokeStyle=css('--path');g.lineWidth=2;g.beginPath();P.forEach((p,i)=>{const x=cx+p[1]*s,y=cy-p[2]*s;i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke()}
  if(S.pos){const x=cx+S.pos[0]*s,y=cy-S.pos[1]*s,a=S.yaw;g.fillStyle=css('--me');g.beginPath();
    g.moveTo(x+12*Math.cos(a),y-12*Math.sin(a));g.lineTo(x+6*Math.cos(a+2.5),y-6*Math.sin(a+2.5));g.lineTo(x+6*Math.cos(a-2.5),y-6*Math.sin(a-2.5));g.closePath();g.fill()}
  const [z,ZW,ZH]=sizeC($('z')); z.fillStyle=css('--panel');z.fillRect(0,0,ZW,ZH);
  const t1=S.t, Z=S.path.filter(p=>p[0]>t1-60); if(Z.length>1){let lo=Math.min(...Z.map(p=>p[3])),hi=Math.max(...Z.map(p=>p[3]));if(hi-lo<0.2){const m=(hi+lo)/2;lo=m-0.1;hi=m+0.1}
    z.strokeStyle=css('--z');z.lineWidth=2;z.beginPath();Z.forEach((p,i)=>{const x=(p[0]-(t1-60))/60*ZW,y=ZH-6-(p[3]-lo)/(hi-lo)*(ZH-12);i?z.lineTo(x,y):z.moveTo(x,y)});z.stroke();
    z.fillStyle=css('--dim');z.font='11px system-ui';z.fillText(hi.toFixed(2)+' m',4,12);z.fillText(lo.toFixed(2)+' m',4,ZH-4)}
}
// The laptop reaches this page through an SSH tunnel that the launcher re-opens if the link drops
// (e.g. the USB cable is unplugged): time out stuck requests, and restart the image stream once
// state comes back, since a broken MJPEG <img> never recovers by itself.
let busy=false, lost=false, resets=0;
async function tick(){
  if(busy)return; busy=true;
  try{S=await (await fetch('/state.json',{signal:AbortSignal.timeout(1500),cache:'no-store'})).json()}
  catch(e){$('st').textContent='link lost - reconnecting';$('st').className='pill bad';lost=true;busy=false;return}
  busy=false;
  if(lost){lost=false;document.querySelector('img').src='/stream.mjpg?'+Date.now()}
  if(S.resets>resets){resets=S.resets;clearAt=S.t;const r=$('rst');r.hidden=false;r.textContent='VIO lost track and restarted ('+S.reset_reason+'), x'+resets}
  const st=$('st'); if(S.odom_age<1){st.textContent='tracking';st.className='pill ok'}else if(S.odom_age<1e9){st.textContent='VIO stopped '+S.odom_age.toFixed(0)+' s ago';st.className='pill bad'}else{st.textContent='initialising - hold the bench still';st.className='pill'}
  $('rates').textContent='camera '+S.rates.cam.toFixed(1)+' Hz · VIO updates '+S.rates.odom.toFixed(1)+' Hz';
  if(S.pos){$('pos').textContent=S.pos.map(v=>(v>=0?'+':'')+v.toFixed(3)).join('  ')+' m';$('spd').textContent=S.speed.toFixed(2)+' m/s';
    $('dist').textContent=S.dist.toFixed(2)+' m';$('home').textContent=Math.hypot(...S.pos).toFixed(3)+' m';$('yaw').textContent=(S.yaw*57.2958).toFixed(1)+'°'}
  draw();
}
mark(); setInterval(tick,200); addEventListener('resize',draw);
</script></body></html>"""


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None
        self.jpeg_seq = 0
        self.jpeg_src = None
        self.raw = None          # newest serialized frame waiting to be encoded: (bytes, src, time)
        self.raw_seq = 0
        self.t_enc = 0.0
        self.path = deque(maxlen=20000)  # (t, x, y, z)
        self.pos = self.vel = None
        self.yaw = 0.0
        self.dist = 0.0
        self.t_odom = None
        self.t_pose = None
        self.counts = {"cam": 0, "odom": 0}
        self.rates = {"cam": 0.0, "odom": 0.0}
        self.t_rate = time.time()
        self.ir = None  # left IR brightness, ~1 Hz: {"mean": grey 0-255, "sat": % >= 250, "dark": % <= 10}
        self.t_ir = 0.0
        self.t_img = 0.0
        self.viewers = 0         # active /stream.mjpg clients (lazy trackhist subscription)
        self.t_viewer = 0.0      # last time an HTTP client wanted a JPEG frame
        self.streams = {}        # open /stream.mjpg clients: id -> connect time
        self.t_watch = 0.0       # last time a client had been streaming for > WATCH_S
        self.fast = 0            # consecutive poses above the reset speed
        self.resets = 0
        self.reset_reason = ""
        self.t_reset = 0.0


# A client counts as watching (and gets OpenVINS's track image) once its stream has stayed open this long.
# bench_ctl.py's /ir.jpg opens the stream for one frame a second (bench_gui.py's fallback when no H.264 video
# arrives) and so gets the plain left IR image, like the H.264 video it stands in for: keeping /trackhist
# subscribed for it cost OpenVINS the 15 Hz track drawing and this node ~10-20 % of a core taking 1.8 MB frames
# (2026-12-12).
WATCH_S = 4.0


def reset_openvins(st, reason):
    """Kill the OpenVINS node (vio_bench.sh's loop restarts it). Caller holds st.lock."""
    st.resets += 1
    st.reset_reason = reason
    st.t_reset = time.time()
    st.pos = st.vel = st.t_pose = None
    st.fast = 0
    print("VIO RESET %d: %s" % (st.resets, reason), flush=True)

    # anchored to the executable path: vio_bench.sh's own `bash -c '...'` command line contains
    # the word run_subscribe_msckf too, and killing that shell would stop the whole container
    pat = "^[^ ]*/run_subscribe_msckf( |$)"

    def kill():
        subprocess.call(["pkill", "-INT", "-f", pat])
        time.sleep(3)  # it does not always exit on SIGINT
        subprocess.call(["pkill", "-KILL", "-f", pat])
    threading.Thread(target=kill, daemon=True).start()


def make_node(st, fps, reset_speed, reset_dist):
    node = rclpy.create_node("vio_view")

    def viewer_active(now=None):
        t = time.time() if now is None else now
        return st.viewers > 0 or (t - st.t_viewer < 5.0)

    def encode(raw, src):
        # Images arrive still serialized (raw=True) and are only parked here: the HTTP thread encodes
        # one when a client takes a frame (jpeg_for_client). Nothing is decoded/encoded at all when no
        # browser or console is viewing. bench_ctl.py's /ir.jpg grabs one frame a second off the stream,
        # which kept a viewer "active" and had this encode 7 fps it never read (2026-12-12).
        now = time.time()
        if not viewer_active(now):
            return
        if src == "raw" and (st.jpeg_src == "tracks" and now - st.t_img < 2):
            return  # trackhist is flowing: don't overwrite it with the raw image
        with st.lock:
            st.raw = (raw, src, now)
            st.raw_seq += 1

    # Only ~15 Hz topics: rclpy's Python executor costs ~1.6 ms per message on the Nano, so the
    # 190 Hz /ov_msckf/odomimu plus the 200 Hz /fmu_imu kept a whole core busy (2026-11-17).
    # poseimu comes once per camera update; speed is differenced from it.
    def on_pose(raw):
        m = deserialize_message(raw, PoseWithCovarianceStamped)
        p, q = m.pose.pose.position, m.pose.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with st.lock:
            if time.time() - st.t_reset < 4:
                return  # poses from the node being killed
            st.counts["odom"] += 1
            st.t_odom = time.time()
            if st.pos is not None and st.t_pose is not None and t > st.t_pose:
                d = np.subtract((p.x, p.y, p.z), st.pos)
                st.dist += float(np.linalg.norm(d))
                st.vel = tuple(d / (t - st.t_pose))
            st.pos, st.yaw, st.t_pose = (p.x, p.y, p.z), float(yaw), t
            st.path.append((t, p.x, p.y, p.z))
            speed = float(np.linalg.norm(st.vel)) if st.vel else 0.0
            st.fast = st.fast + 1 if reset_speed > 0 and speed > reset_speed else 0
            if st.fast >= 8:  # ~0.5 s at 15 Hz
                reset_openvins(st, "speed %.0f m/s" % speed)
            elif reset_dist > 0 and float(np.linalg.norm((p.x, p.y, p.z))) > reset_dist:
                reset_openvins(st, "%.0f m from start" % np.linalg.norm((p.x, p.y, p.z)))

    def on_cam(m):
        with st.lock:
            st.counts["cam"] += 1
        now = time.time()
        if now - st.t_ir >= 1.0:  # exposure check for bench_gui.py: one subsampled frame per second
            st.t_ir = now
            _t, h, w, enc, data = parse_image(m)
            if enc in ("mono8", "8UC1"):
                g = data.reshape(h, w)[::4, ::4]
                ir = {"mean": round(float(g.mean()), 1), "sat": round(100.0 * float((g >= 250).mean()), 2),
                      "dark": round(100.0 * float((g <= 10).mean()), 1)}
                with st.lock:
                    st.ir = ir
        encode(m, "raw")

    # Lazy /ov_msckf/trackhist subscription: when no HTTP client is viewing :8091, drop the subscription
    # so OpenVINS sees getNumSubscribers()==0 and skips rendering + publishing 15 Hz BGR8 track images.
    sub_state = {"tracks": None}

    def sync_track_sub():
        now = time.time()
        with st.lock:
            if any(now - t0 > WATCH_S for t0 in st.streams.values()):
                st.t_watch = now
            want = now - st.t_watch < 5.0
        if want and sub_state["tracks"] is None:
            sub_state["tracks"] = node.create_subscription(
                Image, "/ov_msckf/trackhist", lambda m: encode(m, "tracks"), 2, raw=True)
        elif not want and sub_state["tracks"] is not None:
            node.destroy_subscription(sub_state["tracks"])
            sub_state["tracks"] = None

    node.create_timer(0.5, sync_track_sub)
    node.create_subscription(Image, "/camera/infra1/image_rect_raw", on_cam, 2, raw=True)
    node.create_subscription(PoseWithCovarianceStamped, "/ov_msckf/poseimu", on_pose, 2, raw=True)
    return node


def jpeg_for_client(st, fps):
    """Newest JPEG for an HTTP client, encoding the parked frame first if it is new and the last encode is
    older than 1/fps. Encodes are shared between clients (one per parked frame at most)."""
    now = time.time()
    with st.lock:
        item, seq = st.raw, st.raw_seq
        due = item is not None and seq != st.jpeg_seq and now - st.t_enc >= 1.0 / fps
        if due:
            st.t_enc = now  # claim it: a second client does not encode the same frame
    if due:
        raw, src, t_rx = item
        _t, h, w, enc, data = parse_image(raw)
        ch = 3 if enc in ("bgr8", "rgb8") else 1
        img = data.reshape(h, w, ch) if ch == 3 else data.reshape(h, w)
        if enc == "rgb8":
            img = img[:, :, ::-1]
        if src == "raw":  # dark IR: stretch for display only
            img = cv2.equalizeHist(img)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with st.lock:
                st.jpeg, st.jpeg_src, st.t_img = buf.tobytes(), src, t_rx
                st.jpeg_seq = seq
    with st.lock:
        return st.jpeg, st.jpeg_seq


def make_handler(st, fps):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]  # the page re-opens the stream as /stream.mjpg?<time>
            if path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/state.json":
                now = time.time()
                with st.lock:
                    dt = now - st.t_rate
                    if dt >= 1.0:
                        st.rates = {k: v / dt for k, v in st.counts.items()}
                        st.counts = {k: 0 for k in st.counts}
                        st.t_rate = now
                    path = list(st.path)
                    s = {
                        "t": path[-1][0] if path else 0,
                        "path": [[round(a, 3) for a in p] for p in path[::max(1, len(path) // 4000)]],
                        "pos": st.pos, "yaw": st.yaw, "dist": st.dist,
                        "speed": float(np.linalg.norm(st.vel)) if st.vel else 0.0,
                        "rates": st.rates,
                        "odom_age": (now - st.t_odom) if st.t_odom and st.t_odom > st.t_reset else 1e10,
                        "resets": st.resets, "reset_reason": st.reset_reason,
                        "ir": st.ir,
                    }
                body = json.dumps(s).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                sid = object()
                with st.lock:
                    st.viewers += 1
                    st.t_viewer = time.time()
                    st.streams[sid] = st.t_viewer
                try:
                    while True:
                        with st.lock:
                            st.t_viewer = time.time()
                        jpg, s2 = jpeg_for_client(st, fps)
                        if jpg is None or s2 == seq:
                            time.sleep(0.03)
                            continue
                        seq = s2
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                        self.wfile.write(jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with st.lock:
                        st.viewers = max(0, st.viewers - 1)
                        st.t_viewer = time.time()
                        st.streams.pop(sid, None)
            else:
                self.send_error(404)
    return H


class Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--fps", type=float, default=7.0, help="image rate sent to the browser")
    ap.add_argument("--reset-speed", type=float, default=5.0,
                    help="restart OpenVINS above this speed (m/s) for 0.5 s; 0 = never (hand-held bench: <2 m/s)")
    ap.add_argument("--reset-dist", type=float, default=30.0,
                    help="restart OpenVINS this far (m) from the start; 0 = never")
    a = ap.parse_args()
    rclpy.init()
    st = State()
    node = make_node(st, a.fps, a.reset_speed, a.reset_dist)
    srv = Server(("127.0.0.1", a.port), make_handler(st, a.fps))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print("vio_view on http://127.0.0.1:%d (ssh -N -L %d:localhost:%d jetson-wifi)" % (a.port, a.port, a.port), flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
