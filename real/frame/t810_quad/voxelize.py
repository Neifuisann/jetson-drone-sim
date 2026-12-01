"""Voxelize a clamp STL onto a topology problem's grid (for a fair baseline in the same model).

Usage: python3 voxelize.py <problem.npz> <clamp.stl> <out.npz>   -> out.npz with xi (1 inside)

One ray up each (x, y) voxel column; a voxel centre is inside when an odd number of surface hits
lie below it. trimesh's contains() on a 100k-face organic part took 14.5 GB and got the OOM killer
(2026-11-27); the column rays need ~NX*NY rays and little memory.
"""
import sys, numpy as np, trimesh

p = np.load(sys.argv[1]); m = trimesh.load(sys.argv[2])
NX, NY, NZP, NZ = [int(v) for v in p['dims']]; dx, dy, dz, _ = [float(v) for v in p['h']]; y0 = float(p['origin'][1])
xc = (np.arange(NX) + 0.5) * dx; yc = y0 + (np.arange(NY) + 0.5) * dy; zc = (np.arange(NZ) + 0.5) * dz
Y, X = np.meshgrid(yc, xc, indexing='ij')
rng = np.random.default_rng(0)
ox = X.ravel() + rng.uniform(-1e-4, 1e-4, X.size); oy = Y.ravel() + rng.uniform(-1e-4, 1e-4, X.size)   # dodge edges
origins = np.c_[ox, oy, np.full(X.size, -5.0)]
locs, ray_idx, _ = m.ray.intersects_location(origins, np.tile([0, 0, 1.0], (X.size, 1)), multiple_hits=True)
xi = np.zeros((NZ, NY * NX), np.float32)
order = np.lexsort((locs[:, 2], ray_idx))
locs, ray_idx = locs[order], ray_idx[order]
starts = np.searchsorted(ray_idx, np.arange(X.size)); ends = np.searchsorted(ray_idx, np.arange(X.size), side='right')
odd = 0
for r in range(X.size):
    zs = np.unique(np.round(locs[starts[r]:ends[r], 2], 6))
    if len(zs) == 0:
        continue
    if len(zs) % 2:
        odd += 1
    xi[:, r] = (np.searchsorted(zs, zc) % 2).astype(np.float32)
xi = xi.reshape(NZ, NY, NX)
np.savez_compressed(sys.argv[3], xi=xi)
print(f'{sys.argv[2]}: {xi.sum() * dx * dy * dz / 1000:.2f} cm3 on the grid (mesh {m.volume / 1000:.2f} cm3), '
      f'{odd} columns with an odd hit count')
