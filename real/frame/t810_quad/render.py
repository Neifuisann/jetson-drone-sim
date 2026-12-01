"""Pictures for the print zip: results/r_clamp.png (clamp half A, two views) and
results/r_asm.png (one arm's clamp halves and tube, exploded). Run after build_cad.py.

Usage: python3 render.py [old_clamp.stl]   (optional: an older clamp drawn beside the new one)
Plain matplotlib shading (light from the upper left), no OpenGL needed.
"""
import os, sys
import numpy as np
import trimesh
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, RES = os.path.join(HERE, 'out'), os.path.join(HERE, 'results')
LIGHT = np.array([-0.4, -0.5, 0.75]); LIGHT /= np.linalg.norm(LIGHT)


def draw(ax, m, color, view, alpha=1.0):
    sh = 0.35 + 0.65 * np.clip(m.face_normals @ LIGHT, 0, 1)
    fc = np.c_[np.outer(sh, color), np.full(len(sh), alpha)]
    ax.add_collection3d(Poly3DCollection(m.triangles, facecolors=fc, edgecolors='none'))
    lo, hi = m.bounds; c = (lo + hi) / 2; r = (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(*view); ax.set_axis_off()


def clamp(old=None):
    parts = [('new', trimesh.load(os.path.join(OUT, 'arm_clamp_A.stl')))]
    if old:
        parts.insert(0, ('old', trimesh.load(old)))
    fig = plt.figure(figsize=(5 * len(parts), 8))
    for i, (nm, m) in enumerate(parts):
        for k, view in enumerate([(40, -60), (65, -90)]):
            ax = fig.add_subplot(2, len(parts), k * len(parts) + i + 1, projection='3d')
            draw(ax, m, (0.95, 0.55, 0.15) if nm == 'new' else (0.6, 0.6, 0.6), view)
            if k == 0:
                ax.set_title(f'{"arm_clamp_A (now)" if nm == "new" else os.path.basename(old)}: '
                             f'{m.volume / 1000:.1f} cm3', fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(RES, 'r_clamp.png'), dpi=100); plt.close(fig)


def assembly():
    sc = trimesh.load(os.path.join(OUT, 'assembly.stl'))
    a = sc if isinstance(sc, trimesh.Trimesh) else sc.dump(concatenate=True)
    box = trimesh.creation.box(bounds=[[0, 0, -50], [125, 125, 80]])
    corner = trimesh.boolean.intersection([a, box], engine='manifold')
    bodies = corner.split(only_watertight=False)
    kind = lambda b: 'plate' if b.extents[2] < 2.5 else ('tube' if b.extents.max() > 80 else 'clamp')
    z_tube = np.mean([b.centroid[2] for b in bodies if kind(b) == 'tube'])
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(111, projection='3d')
    allp = []
    for b in bodies:
        k = kind(b); b = b.copy()
        if k == 'plate':          # painter's-algorithm shading can't layer the plates; leave them out
            continue
        # exploded: upper clamp half lifted 30 mm
        if k == 'clamp' and b.centroid[2] > z_tube:
            b.apply_translation([0, 0, 30])
        col = {'tube': (0.45, 0.45, 0.5), 'clamp': (0.95, 0.55, 0.15)}[k]
        draw(ax, b, col, (22, -100)); allp.append(b.vertices)
    P = np.vstack(allp); lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; r = (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_title('one arm, exploded: lower half + 16 mm tube, upper half lifted 30 mm (plates not drawn)', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(RES, 'r_asm.png'), dpi=100); plt.close(fig)


if __name__ == '__main__':
    clamp(sys.argv[1] if len(sys.argv) > 1 else None)
    assembly()
