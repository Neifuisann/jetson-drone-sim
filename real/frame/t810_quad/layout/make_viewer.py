"""Write out/layout/drone_layout_viewer.html: the drone model (GLB embedded) in a three.js page.

Open the HTML file in a browser (needs internet once for three.js from jsdelivr). Drag to orbit,
right-drag to pan, wheel to zoom; hover a part to see its name; tick boxes hide groups.
"""
import base64, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'out', 'layout')

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>T810 quad layout</title>
<style>
:root { --bg:#f4f3ef; --fg:#222; --panel:rgba(255,255,255,.88); --muted:#666; }
@media (prefers-color-scheme: dark) { :root { --bg:#1b1c1f; --fg:#e8e8e8; --panel:rgba(30,31,35,.9); --muted:#aaa; } }
html,body { margin:0; height:100%; background:var(--bg); color:var(--fg); font:13px/1.4 system-ui,sans-serif; overflow:hidden; }
#ui { position:absolute; top:10px; left:10px; background:var(--panel); padding:10px 12px; border-radius:8px; max-width:300px; }
#ui h1 { font-size:14px; margin:0 0 6px; } #ui label { display:block; } #ui .m { color:var(--muted); font-size:12px; }
#tip { position:absolute; pointer-events:none; background:var(--panel); padding:3px 7px; border-radius:5px; display:none; }
#views button { margin:2px 2px 0 0; }
</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<div id="ui"><h1>T810 quad: payload layout</h1>
<div class="m">+y = front (D430). Drag: orbit, right-drag: pan, wheel: zoom. Hover: part name.</div>
<label><input type="checkbox" data-g="prop_disc" checked> prop discs (10")</label>
<label><input type="checkbox" data-g="plate_top|lidar|gps|telemetry|rx" checked> top plate, lidar, GPS</label>
<label><input type="checkbox" data-g="plate_bot" checked> bottom plate</label>
<label><input type="checkbox" data-g="front_wall|d430_hanger|mid_wall|side_wall|cage_standoffs|ups_frame" checked> cage (front wall, standoffs)</label>
<label><input type="checkbox" data-g="tray" checked> FR4 tray</label>
<label><input type="checkbox" data-g="battery" checked> battery</label>
<label><input type="checkbox" data-g="leg|foot" checked> legs</label>
<div id="views"><button data-v="iso">iso</button><button data-v="front">front</button><button data-v="side">side</button><button data-v="top">top</button><button data-v="under">under</button></div>
</div><div id="tip"></div>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
const B64 = "__GLB__";
const bin = Uint8Array.from(atob(B64), c => c.charCodeAt(0)).buffer;
const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const dark = matchMedia('(prefers-color-scheme: dark)').matches;
scene.background = new THREE.Color(dark ? 0x1b1c1f : 0xf4f3ef);
const cam = new THREE.PerspectiveCamera(35, innerWidth/innerHeight, 5, 20000);
const ctl = new OrbitControls(cam, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.6));
const d1 = new THREE.DirectionalLight(0xffffff, 1.6); d1.position.set(400, 900, 600); scene.add(d1);
const d2 = new THREE.DirectionalLight(0xffffff, 0.6); d2.position.set(-600, -300, -400); scene.add(d2);
const grid = new THREE.GridHelper(1000, 20, 0x888888, 0xbbbbbb); scene.add(grid);
const root = new THREE.Group(); root.rotation.x = -Math.PI/2; scene.add(root);   // model is z-up
const pickables = [];
new GLTFLoader().parse(bin, '', g => {
  g.scene.traverse(o => { if (o.isMesh) {
    const m = o.material; m.vertexColors = true; m.metalness = 0.1; m.roughness = 0.7; m.side = THREE.DoubleSide;
    if (o.name.startsWith('prop_disc')) { m.transparent = true; m.opacity = 0.22; m.depthWrite = false; }
    pickables.push(o);
  }});
  root.add(g.scene);
  const box = new THREE.Box3().setFromObject(root);
  grid.position.y = box.min.y;
  view('iso');
});
function view(v) {
  const t = new THREE.Vector3(0, -80, 0); ctl.target.copy(t);
  const P = {iso:[650,350,650], front:[0,-40,1100], side:[1100,-40,0], top:[0,1100,1], under:[0,-1200,1]}[v];
  cam.position.set(P[0], P[1], P[2]); cam.lookAt(t); ctl.update();
}
document.querySelectorAll('#views button').forEach(b => b.onclick = () => view(b.dataset.v));
document.querySelectorAll('#ui input').forEach(cb => cb.onchange = () => {
  const re = new RegExp('^(' + cb.dataset.g + ')');
  pickables.forEach(o => { if (re.test(o.name)) o.visible = cb.checked; });
});
const ray = new THREE.Raycaster(), mp = new THREE.Vector2(), tip = document.getElementById('tip');
addEventListener('pointermove', e => {
  mp.set(e.clientX/innerWidth*2-1, -e.clientY/innerHeight*2+1); ray.setFromCamera(mp, cam);
  const h = ray.intersectObjects(pickables.filter(o => o.visible && !o.name.startsWith('prop_disc')), false)[0];
  if (h) { tip.style.display='block'; tip.style.left=(e.clientX+12)+'px'; tip.style.top=(e.clientY+12)+'px'; tip.textContent=h.object.name.replace(/_\d+$/,''); }
  else tip.style.display='none';
});
addEventListener('resize', () => { cam.aspect=innerWidth/innerHeight; cam.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
(function loop(){ requestAnimationFrame(loop); ctl.update(); renderer.render(scene, cam); })();
window.view = view;
</script></body></html>
"""

if __name__ == '__main__':
    glb = open(os.path.join(OUT, 'drone_layout.glb'), 'rb').read()
    html = HTML.replace('__GLB__', base64.b64encode(glb).decode())
    p = os.path.join(OUT, 'drone_layout_viewer.html')
    open(p, 'w').write(html)
    print(p, '%.1f MB' % (len(html) / 1e6))
