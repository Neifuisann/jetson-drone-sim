#!/usr/bin/env python3
"""Live top-down view of /scan in a web browser (no rviz needed).

Run in the container next to ydlidar_s2.py:   python3 /scripts/scan_view.py [--port 8090]
It listens on 127.0.0.1 only; from the laptop:  ssh -N -L 8090:localhost:8090 jetson
then open http://localhost:8090. Front of the lidar (its 0 mark, +x) points up, left is left.
"""
import argparse
import json
import math
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Lidar scan</title>
<style>
:root{--bg:#0f1115;--fg:#d8dee9;--dim:#4c566a;--ring:#2a303c;--pt:#88c0d0;--near:#bf616a;--me:#ebcb8b}
@media (prefers-color-scheme: light){:root{--bg:#f6f7f9;--fg:#1f2328;--dim:#8a929c;--ring:#d8dce2;--pt:#1f6feb;--near:#cf222e;--me:#9a6700}}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
#bar{position:fixed;top:0;left:0;right:0;display:flex;gap:12px;align-items:center;padding:8px 16px;flex-wrap:wrap}
#bar b{font-weight:600} #stat{color:var(--dim)} button{background:none;color:var(--fg);border:1px solid var(--dim);border-radius:6px;padding:3px 10px;cursor:pointer}
button.on{border-color:var(--pt);color:var(--pt)} canvas{display:block;width:100vw;height:100vh}
</style></head><body>
<div id="bar"><b>/scan</b><span id="stat">waiting for scans...</span>
<span>range <button data-r="1">1 m</button><button data-r="2">2 m</button><button data-r="4">4 m</button><button data-r="8">8 m</button></span></div>
<canvas id="c"></canvas>
<script>
const c=document.getElementById('c'),g=c.getContext('2d');let R=4,last=null;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
document.querySelectorAll('button[data-r]').forEach(b=>{b.onclick=()=>{R=+b.dataset.r;mark();draw()}});
function mark(){document.querySelectorAll('button[data-r]').forEach(b=>b.classList.toggle('on',+b.dataset.r===R))}
function draw(){
  const dpr=window.devicePixelRatio||1,W=innerWidth,H=innerHeight;c.width=W*dpr;c.height=H*dpr;g.setTransform(dpr,0,0,dpr,0,0);
  g.fillStyle=css('--bg');g.fillRect(0,0,W,H);
  const cx=W/2,cy=H/2+18,s=Math.max(Math.min(W,H-40)/2-12,10)/R;
  g.strokeStyle=css('--ring');g.fillStyle=css('--dim');g.lineWidth=1;g.font='12px system-ui';
  const step=R<=1?0.25:R<=2?0.5:1;
  for(let r=step;r<=R+1e-6;r+=step){g.beginPath();g.arc(cx,cy,r*s,0,2*Math.PI);g.stroke();g.fillText(r+' m',cx+3,cy-r*s-3)}
  g.beginPath();g.moveTo(cx-R*s,cy);g.lineTo(cx+R*s,cy);g.moveTo(cx,cy-R*s);g.lineTo(cx,cy+R*s);g.stroke();
  g.fillText('front',cx+4,cy-R*s+14);
  g.fillStyle=css('--me');g.beginPath();g.moveTo(cx,cy-9);g.lineTo(cx-6,cy+6);g.lineTo(cx+6,cy+6);g.closePath();g.fill();
  if(!last)return;
  const m=last;let best=1e9,bi=-1;
  for(let i=0;i<m.r.length;i++){const r=m.r[i];if(r!==null&&r>=m.rmin&&r<best){best=r;bi=i}}
  g.fillStyle=css('--pt');
  for(let i=0;i<m.r.length;i++){const r=m.r[i];if(r===null||r<m.rmin||r>R)continue;
    const a=m.a0+i*m.da,x=cx-r*Math.sin(a)*s,y=cy-r*Math.cos(a)*s;g.fillRect(x-2,y-2,4,4)}
  if(bi>=0&&best<=R){const a=m.a0+bi*m.da,x=cx-best*Math.sin(a)*s,y=cy-best*Math.cos(a)*s;
    g.strokeStyle=css('--near');g.lineWidth=2;g.beginPath();g.arc(x,y,7,0,2*Math.PI);g.stroke()}
  const deg=bi>=0?Math.round((m.a0+bi*m.da)*180/Math.PI):0;
  document.getElementById('stat').textContent=`${m.hz.toFixed(1)} Hz · ${m.n} points · nearest ${bi>=0?best.toFixed(2)+' m at '+deg+'° (CCW from front)':'-'}`;
}
async function poll(){try{const r=await fetch('scan.json',{cache:'no-store'});if(r.ok){const j=await r.json();if(j)last=j;draw()}}catch(e){console.error(e)}setTimeout(poll,100)}
addEventListener('resize',draw);mark();poll();
</script></body></html>"""


class State:
    lock = threading.Lock()
    json = b"null"
    last_stamp = None
    hz = 0.0


def on_scan(m):
    t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    if State.last_stamp is not None and t > State.last_stamp:
        f = 1.0 / (t - State.last_stamp)
        State.hz = f if State.hz == 0 else 0.8 * State.hz + 0.2 * f
    State.last_stamp = t
    r = [round(x, 3) if math.isfinite(x) and x <= m.range_max else None for x in m.ranges]
    d = {"a0": m.angle_min, "da": m.angle_increment, "rmin": m.range_min, "r": r,
         "hz": State.hz, "n": sum(1 for x in r if x is not None)}
    with State.lock:
        State.json = json.dumps(d).encode()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/scan.json"):
            with State.lock:
                body, ctype = State.json, "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class Server(socketserver.ThreadingMixIn, HTTPServer):     # Python 3.6: no ThreadingHTTPServer
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = Server((args.host, args.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    rclpy.init()
    node = rclpy.create_node("scan_view")
    node.create_subscription(LaserScan, "scan", on_scan, qos_profile_sensor_data)
    node.get_logger().info("scan view on http://%s:%d" % (args.host, args.port))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
