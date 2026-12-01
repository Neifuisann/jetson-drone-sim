"""One-off drill guide: wall-cage holes for a tray cut from the old 'standoffs' template (2026-11-27).

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadpy:.:layout python3 layout/tray_add_holes.py
  -> out/layout/tray_add_holes.pdf (A4, 1:1)

Why (2026-11-30): the tray the user cut came from the tray_template.pdf of 2026-11-27 22:15, made while
CAGE_MOUNT was 'standoffs' (ears to the lobe standoffs, no wall-foot holes). The cage was then built
with walls, which bolt to the tray at 15 points the old tray doesn't have. This page shows the old
tray (ears, windows) with its existing holes in grey for lining the paper up, and only the holes to add.
"""
import json, os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.argv = sys.argv[:1]
import build_layout as B, layout as Lw
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

src = open(os.path.join(HERE, 'layout.py')).read().replace("CAGE_MOUNT = 'walls'", "CAGE_MOUNT = 'standoffs'", 1)
Ls = types.ModuleType('layout_standoffs'); exec(compile(src, 'layout_standoffs', 'exec'), Ls.__dict__)
by = json.load(open(os.path.join(ROOT, 'results', 'layout_checks.json'))).get('batt_y_mm', Lw.BATT_Y)
outline_w, bolts_w, _, _ = B.tray_geometry(by)
B.L = Ls; outline_o, bolts_o, slots_o, wins_o = B.tray_geometry(by); B.L = Lw
old = [p for _, p in bolts_o]
near = lambda p: min(np.hypot(p[0] - q[0], p[1] - q[1]) for q in old)
add = [(k, p) for k, p in bolts_w if near(p) > 1.0 and k == 'wall']
ups = [(k, p) for k, p in bolts_w if near(p) > 1.0 and k == 'ups_frame']

W, H, M3 = 210.0, 297.0, B.M3
cx, cy = W / 2, 55.0 + 100.0; ty = (Lw.TRAY_Y[0] + Lw.TRAY_Y[1]) / 2
tp = lambda x, y: (cx + x, cy + y - ty)
def xy(g):
    x, y = g.exterior.xy
    return [cx + v for v in x], [cy + v - ty for v in y]
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off'); ax.set_aspect('equal')
x, y = xy(outline_o); ax.plot(x, y, 'k-', lw=0.9)
for w in wins_o:
    x, y = xy(w); ax.fill(x, y, facecolor='none', edgecolor='0.6', hatch='///', lw=0.4, ls=(0, (3, 1.5)))
for _, sl in slots_o:
    x, y = xy(sl); ax.fill(x, y, facecolor='0.9', edgecolor='0.55', lw=0.4)
def mark(p, c, lw=0.6, cross=4.5):
    px, py = tp(*p)
    ax.add_patch(plt.Circle((px, py), M3 / 2, fill=False, color=c, lw=lw))
    ax.plot([px - cross, px + cross], [py, py], color=c, lw=0.3); ax.plot([px, px], [py - cross, py + cross], color=c, lw=0.3)
    ax.add_patch(plt.Circle((px, py), 0.25, color=c, lw=0))
for p in old:
    mark(p, '0.6', lw=0.8, cross=2.5)
for _, p in add:
    mark(p, '#d01010')
    if near(p) < 3.0:
        px, py = tp(*p); ax.text(px + (4 if p[0] > 0 else -4), py - 4.5, 'open the old\nhole to here', fontsize=4,
                                  color='#d01010', ha='left' if p[0] > 0 else 'right')
for _, p in ups:
    mark(p, '#008c9c')
for fx in (-18, 18):
    ax.text(*tp(fx, 84), u'▲ FRONT', ha='center', va='center', fontsize=5.5)
ax.text(8, H - 8, 'TRAY - ADD THE WALL HOLES   |   1:1, print at 100 % ("actual size", no "fit to page")', fontsize=8,
        weight='bold', va='top')
ax.text(8, H - 14, '\n'.join([
    'For a tray already cut from the old template with ears (2026-11-27). The walls bolt to the tray at 15 points it does not have.',
    '1. Check scale: the bar below is 100 mm. Off by more than 1 mm: reprint.',
    '2. Cut the paper on the black line, lay it on the tray (either face) and line up the GREY circles with the holes you already drilled.',
    '   The 4 Jetson holes and 2 UPS holes are the best reference. Tape it down.',
    '3. Centre-punch and drill every RED hole 3.2 mm (pilot 1.5 mm). Better: put the tray on the cage first and mark each hole',
    '   through the wall feet with a 3 mm drill or a pen; that takes the print error out. Use the page to check you have all 15.',
    '4. Teal = UPS frame front tabs, only if you fit ups_frame.stl. The ears and the other grey holes can stay.']),
    fontsize=5.6, va='top', linespacing=1.45)
ly = 45.0
for i, (c, t) in enumerate([('#d01010', 'drill: walls, M3 x 10 button head + nut (%d)' % len(add)),
                            ('0.6', 'already drilled (line up)'), ('#008c9c', 'UPS frame only (%d)' % len(ups))]):
    x0 = 10 + i * 66
    ax.add_patch(plt.Circle((x0, ly), M3 / 2, fill=False, color=c, lw=0.6)); ax.text(x0 + 3.5, ly, t, fontsize=5.5, va='center', color=c)
yb = 25.0
ax.plot([20, 120], [yb, yb], 'k-', lw=1.0)
for xx in (20, 120): ax.plot([xx, xx], [yb - 2.5, yb + 2.5], 'k-', lw=1.0)
ax.text(70, yb - 3, '100 mm', ha='center', va='top', fontsize=7)
ax.plot([150, 150], [10, 40], 'k-', lw=1.0); ax.text(153, 25, '30 mm', va='center', fontsize=7)
out = os.path.join(ROOT, 'out', 'layout', 'tray_add_holes.pdf'); fig.savefig(out); plt.close(fig)
print('wrote', out, len(add), 'wall holes,', len(ups), 'ups')
for _, p in add: print('  (%6.1f, %6.1f)  %.1f mm from an old hole' % (p[0], p[1], near(p)))
