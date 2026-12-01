"""Picture of how the drill jig sits on a plate -> results/r_jig.png (Vietnamese labels).

Usage: python3 render_jig.py [top|bot]   (default top; run after make_jig_template.py)
Left: the printed jig in 3D. Middle: one corner, jig on the plate, every hole labelled.
Right: the whole plate, where the jig goes at each corner (turned over for the mirrored ones).
"""
import os, sys
import numpy as np
import trimesh
import shapely.geometry as sg
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import design as D
import plates
import make_jig_template as J
from render import draw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, RES = os.path.join(HERE, 'out'), os.path.join(HERE, 'results')
name = sys.argv[1] if len(sys.argv) > 1 else 'top'
P = plates.load(name)
new = [(h['x'], h['y']) for h in D.new_holes_xy() if h['new'] and h['x'] > 0 and h['y'] > 0]
hull = sg.MultiPoint(new + J.REFS + [J.CHECK]).convex_hull.buffer(7.5, join_style=1).simplify(0.2)
C_GUIDE, C_PIN, C_CHECK, C_JIG = '#d62728', '#1f77b4', '#2ca02c', (0.95, 0.55, 0.15)


def plate(ax):
    ax.fill(*P['outline'].exterior.xy, color='0.25', zorder=0)
    for g in (P['cutouts'].geoms if hasattr(P['cutouts'], 'geoms') else [P['cutouts']]):
        ax.fill(*g.exterior.xy, color='white', zorder=1)
    for h in P['holes']:
        ax.add_patch(plt.Circle((h['x'], h['y']), h['d'] / 2, color='white', zorder=1))


def jig_at(ax, sx, sy, alpha=0.75):
    xs, ys = hull.exterior.xy
    ax.fill(np.array(xs) * sx, np.array(ys) * sy, color=C_JIG, alpha=alpha, ec='k', lw=0.8, zorder=2)
    for pts, c in ((new, C_GUIDE), (J.REFS, C_PIN), ([J.CHECK], C_CHECK)):
        for x, y in pts:
            ax.add_patch(plt.Circle((x * sx, y * sy), 1.6, fc='white', ec=c, lw=1.5, zorder=3))


fig = plt.figure(figsize=(17, 6.5))
# 1. jig in 3D
ax = fig.add_subplot(1, 3, 1, projection='3d')
m = trimesh.load(os.path.join(OUT, 'drill_jig.stl'))
draw(ax, m, C_JIG, (55, -75))
ax.text2D(0.5, 0.88, 'Đồ gá khoan in 3D (dày 4 mm)\n%.0f x %.0f mm, PETG' % tuple(m.extents[:2]),
          ha='center', fontsize=11, transform=ax.transAxes)

# 2. one corner, labelled
ax = fig.add_subplot(1, 3, 2)
plate(ax); jig_at(ax, 1, 1, 0.92)
for x, y in J.REFS:
    ax.plot(x, y, 'o', ms=4, color=C_PIN, zorder=4)
lab = [(new, C_GUIDE, 'KHOAN 3.2 mm'), (J.REFS, C_PIN, 'bu lông M3\n(chốt định vị)'),
       ([J.CHECK], C_CHECK, 'bu lông M3 phải lọt\n(kiểm tra đúng mặt)')]
off = {J.REFS[0]: (12, -12), J.REFS[1]: (14, 4), J.CHECK: (-30, 22)}
for pts, c, t in lab:
    for x, y in pts:
        dx, dy = off.get((x, y), (8, -14) if y < 40 else (-12, 16) if x < 60 else (10, 10))
        ax.annotate('%s\n(%.1f, %.1f)' % (t, x, y), (x, y), (x + dx, y + dy), fontsize=8, color=c,
                    fontweight='bold', arrowprops=dict(arrowstyle='-', color=c, lw=1.0), zorder=5,
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=c, lw=0.8))
ax.set_xlim(-15, 130); ax.set_ylim(5, 108); ax.set_aspect('equal')
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.set_title('Một góc tấm %s: đồ gá đặt lên, 3 lỗ đỏ là lỗ cần khoan' % ('trên' if name == 'top' else 'dưới'),
             fontsize=11)

# 3. whole plate, 4 placements
ax = fig.add_subplot(1, 3, 3)
plate(ax)
for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
    jig_at(ax, sx, sy, 0.7)
    flip = sx * sy < 0
    ax.text(95 * sx, 112 * sy - (6 if sy < 0 else 0), 'LẬT NGƯỢC' if flip else 'mặt thường', ha='center',
            fontsize=9, fontweight='bold', color='#9467bd' if flip else 'k')
ax.set_xlim(-140, 140); ax.set_ylim(-125, 125); ax.set_aspect('equal'); ax.axis('off')
ax.set_title('Cả tấm: 4 góc, 12 lỗ mới\n(góc đối xứng thì lật đồ gá)', fontsize=11)

fig.legend(handles=[plt.Line2D([], [], marker='o', ls='', mfc='white', mec=c, mew=1.5, ms=9, label=t)
                    for c, t in ((C_GUIDE, 'lỗ dẫn khoan (khoan 3.2 mm)'), (C_PIN, 'lỗ định vị (bu lông M3)'),
                                 (C_CHECK, 'lỗ kiểm tra (bu lông phải lọt)'))],
           loc='lower center', ncol=3, fontsize=10, frameon=False)
fig.text(0.5, 0.075, 'Trước khi dùng: doa mọi lỗ của đồ gá bằng mũi 3.2 mm (in 3.1 mm cố ý). '
         'Lót gỗ dưới tấm, khoan chậm, đeo khẩu trang (bụi carbon).', ha='center', fontsize=9, color='0.3')
plt.tight_layout(rect=(0, 0.1, 1, 1))
path = os.path.join(RES, 'r_jig_%s.png' % name)
plt.savefig(path, dpi=110); plt.close(fig); print(path)
