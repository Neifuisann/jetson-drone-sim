"""Topology result -> printable clamp halves A/B (STL), assembly STL, picture.

Usage: python3 build_topo.py <problem.npz> <topo_<vol>.npz> [--out out/topo_<vol>] [--sigma 0.5]

1. Printed density xi on the voxels (topo_gpu.py, after its overhang filter), smoothed (Gaussian,
   --sigma voxels), padded so the bed face (z 0) and the parting face (z 12.15) come out flat,
   surface at xi 0.5 by marching cubes (PyMCubes) on a 2x finer grid.
2. Union with the exact kept parts (1.6 mm groove skin, tube stop wall, 3.2 mm bolt sleeves),
   intersect with the exact v2 envelope (build_cad.envelope(): the shape whose clearances
   verify.py already checked), cut the exact groove, wire hole and bolt holes (so groove radius
   and hole checks are exact, not voxel-sized).
3. B = A mirrored. Assembly STL as build_cad.py places the parts. Writes <out>/arm_clamp_A.stl,
   arm_clamp_B.stl, assembly.stl, r_clamp.png; run verify.py <out> and clamp_fea.py on it.
"""
import os, sys, json, argparse
import numpy as np
import scipy.ndimage as ndi
from scipy.interpolate import RegularGridInterpolator
import trimesh
import mcubes
import design as D
import plates

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
S0 = D.CLAMP_INNER[0][0]


KEEL_HW = 5.0     # half width of the filled keel under the tube, mm (0 = off)


def cyl_x(r, x0, x1, y=0.0, z=0.0, n=128):
    c = trimesh.creation.cylinder(radius=r, height=x1 - x0, sections=n)
    c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    c.apply_translation([(x0 + x1) / 2, y, z])
    return c


def cyl_z(r, x, y, z0, z1, n=64):
    c = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=n)
    c.apply_translation([x, y, (z0 + z1) / 2])
    return c


def bool_(op, meshes):
    return getattr(trimesh.boolean, op)(meshes, engine='manifold')


def envelope_mesh():
    cache = os.path.join(OUT, 'clamp_envelope.stl')
    if not os.path.exists(cache):
        import cadquery as cq
        import build_cad
        cq.exporters.export(build_cad.envelope(), cache, tolerance=0.01, angularTolerance=0.05)
    return trimesh.load(cache)


def density_surface(prob, xi, sigma, up=2):
    NX, NY, NZP, NZ = [int(v) for v in prob['dims']]
    dx, dy, dz, _ = [float(v) for v in prob['h']]
    y0 = float(prob['origin'][1])
    f = ndi.gaussian_filter(xi.astype(float), sigma, mode='nearest') if sigma > 0 else xi.astype(float)
    # pad: 2 layers of air round x/y, copy the bed and top layers outwards so they clip flat
    f = np.pad(f, ((2, 2), (0, 0), (0, 0)), mode='edge')        # bed / top layer continue past the faces
    f = np.pad(f, ((1, 1), (2, 2), (2, 2)), mode='constant')    # then air all round: a closed surface
    zc = (np.arange(-3, NZ + 3) + 0.5) * dz
    yc = y0 + (np.arange(-2, NY + 2) + 0.5) * dy
    xc = (np.arange(-2, NX + 2) + 0.5) * dx
    zf = np.linspace(zc[0], zc[-1], up * (len(zc) - 1) + 1)
    yf = np.linspace(yc[0], yc[-1], up * (len(yc) - 1) + 1)
    xf = np.linspace(xc[0], xc[-1], up * (len(xc) - 1) + 1)
    Zg, Yg, Xg = np.meshgrid(zf, yf, xf, indexing='ij')
    fine = RegularGridInterpolator((zc, yc, xc), f)(np.stack([Zg, Yg, Xg], -1))
    v, t = mcubes.marching_cubes(fine, 0.5)
    xyz = np.c_[np.interp(v[:, 2], np.arange(len(xf)), xf), np.interp(v[:, 1], np.arange(len(yf)), yf),
                np.interp(v[:, 0], np.arange(len(zf)), zf)]
    m = trimesh.Trimesh(xyz, t, process=True)
    trimesh.repair.fix_normals(m)
    if m.volume < 0:
        m.invert()
    # keep only pieces touching something real: drop specks below 2 mm3
    parts = [p for p in m.split(only_watertight=False) if abs(p.volume) > 2.0]
    return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]


def build_part(prob, xi, sigma, up=2):
    meta = json.loads(str(prob['meta']))
    H, ZC, RT, xs = D.HALF_H, meta['ZC'], meta['RT'], meta['tube_stop']
    LX = D.COLLAR_END - S0
    surf = density_surface(prob, xi, sigma, up)
    keep = [cyl_x(RT + meta['skin'], xs, LX + 0.5, z=ZC), cyl_x(RT + meta['skin'], xs - 2.0, xs + 0.01, z=ZC)]
    keep += [cyl_z(meta['sleeve_r'], bx, by, -0.5, H + 0.5) for bx, by in meta['bolts']]
    # solid keel under the tube, bed to groove: the optimiser left slots there whose roof (the
    # skin's underside) spans up to 11.5 mm, too wide to bridge cleanly; filling costs ~0.5 cm3
    if KEEL_HW > 0:
        keel = trimesh.creation.box(bounds=[[xs - 2.0, -KEEL_HW, -0.5], [LX + 0.5, KEEL_HW, ZC - RT + 1.0]])
        keep.append(keel)
    part = bool_('union', [surf] + keep)
    part = bool_('intersection', [part, envelope_mesh()])
    cuts = [cyl_x(RT, xs, LX + 5, z=ZC, n=256), cyl_x(D.WIRE_D / 2, -5, xs + 0.01, z=ZC)]
    cuts += [cyl_z(D.DRILL_CLAMP / 2, bx, by, -1, H + 1, n=48) for bx, by in meta['bolts']]
    part = bool_('difference', [part] + cuts)
    parts = part.split(only_watertight=False)
    if len(parts) > 1:
        print('  filling', len(parts) - 1, 'closed void(s) inside the part (mm3):', [round(-p.volume, 1) for p in parts if p.volume < part.volume / 2])
        part = max(parts, key=lambda p: p.volume)
    return drop_pillows(part)


def drop_pillows(m):
    """Remove pairs of back-to-back duplicate triangles (zero-volume slivers from the booleans)."""
    m = m.copy(); m.merge_vertices()
    key = np.sort(m.faces, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    keep = cnt[inv.ravel()] == 1
    if not keep.all():
        m.update_faces(keep); m.remove_unreferenced_vertices()
    return m


def mirror_y(m):
    b = m.copy(); b.apply_transform(np.diag([1, -1, 1, 1]))
    if b.volume < 0:
        b.invert()
    return b


def placed(m, s_off, z, flip, sx, sy):
    t = m.copy()
    if flip:
        t.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    t.apply_translation([s_off, 0, z])
    t.apply_transform(trimesh.transformations.rotation_matrix(np.radians(D.THETA), [0, 0, 1]))
    if sx < 0:
        t.apply_transform(np.diag([-1, 1, 1, 1]))
    if sy < 0:
        t.apply_transform(np.diag([1, -1, 1, 1]))
    if t.volume < 0:
        t.invert()
    return t


def assembly(A, B):
    zb = plates.THICK
    bot = trimesh.load(os.path.join(OUT, 'plate_bot_quad.stl'))
    top = trimesh.load(os.path.join(OUT, 'plate_top_quad.stl')); top.apply_translation([0, 0, zb + D.PLATE_GAP])
    out = [bot, top]
    zc = zb + D.HALF_H + D.CLAMP_GAP
    for _, sx, sy in D.arm_frames():
        out.append(placed(A, S0, zb, False, sx, sy))
        out.append(placed(B, S0, zb + D.PLATE_GAP, True, sx, sy))
        tube = trimesh.creation.annulus(D.TUBE_D / 2 - 1, D.TUBE_D / 2, height=250.0, sections=128)
        tube.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])); tube.apply_translation([125.0, 0, 0])
        out.append(placed(tube, D.TUBE_STOP, zc, False, sx, sy))
    return trimesh.util.concatenate(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('problem'); ap.add_argument('result')
    ap.add_argument('--out'); ap.add_argument('--sigma', type=float, default=0.5)
    ap.add_argument('--keel', type=float, default=KEEL_HW, help='half width of the filled keel under the tube, 0 = off')
    a = ap.parse_args()
    KEEL_HW = a.keel
    prob = np.load(a.problem); res = np.load(a.result)
    tag = os.path.basename(a.result).replace('.npz', '')
    out = a.out or os.path.join(OUT, tag)
    os.makedirs(out, exist_ok=True)
    A = build_part(prob, res['xi'], a.sigma); B = mirror_y(A)
    for nm, m in (('arm_clamp_A', A), ('arm_clamp_B', B)):
        path = os.path.join(out, nm + '.stl')
        m.export(path)
        # the STL's float32 rounding can split a sliver pair off as its own zero-volume body
        r = trimesh.load(path); bodies = r.split(only_watertight=False)
        if len(bodies) > 1:
            r = max(bodies, key=lambda b_: abs(b_.volume)); r.export(path)
            m = r
            if nm == 'arm_clamp_A': A = r
            else: B = r
        print(f'{nm}: {m.volume / 1000:.2f} cm3 (~{m.volume / 1000 * 1.27:.1f} g PETG), watertight {m.is_watertight}, '
              f'{len(m.faces)} faces, extents {np.round(m.extents, 1)}')
    ap_ = os.path.join(out, 'assembly.stl'); assembly(A, B).export(ap_)
    r = trimesh.load(ap_); bodies = r.split(only_watertight=False)
    real = [b_ for b_ in bodies if abs(b_.volume) > 0.01]
    if len(real) < len(bodies):
        trimesh.util.concatenate(real).export(ap_)
    import render
    render.OUT = out; render.RES = out
    render.clamp(os.path.join(OUT, 'arm_clamp_A.stl'))
    print('wrote', out)
