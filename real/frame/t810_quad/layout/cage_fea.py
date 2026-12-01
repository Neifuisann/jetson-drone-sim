"""FEA of the payload cage: bottom plate + 4 printed walls + FR4 tray, with the payload as added mass.

  cd real/frame/t810_quad
  systemd-run --user --collect -p MemoryMax=8G --wait --pipe --working-directory=$PWD \
      env PYTHONPATH=$HOME/.local/lib/cadpy:. LD_LIBRARY_PATH=$HOME/.local/lib/cadpy/lib \
      python3 -u layout/cage_fea.py [h_mm]     # after build_layout.py; ~15 min, ~5 GB

The boolean union of the parts has sliver triangles that gmsh's reparametrisation and TetGen
both reject, so clean_surface() slices it every 0.5 mm, rasterises, runs marching cubes and
decimates; gmsh then fills that surface with tets (no surface remeshing).

What it answers:
  1. First natural frequencies of the hanging cage (Jetson, UPS, battery, D430 on it). Rotor
     once-per-rev runs 70 Hz (descent) / 111 Hz (hover) / 169 Hz (full thrust) on 10" props,
     blade pass twice that. A cage mode inside 70-170 Hz would shake the Jetson and feed the FC IMU.
  2. Stress in the printed walls and the tray for a 10 g hard landing (payload pushed down) and
     5 g sideways in x and y (knock, crash into a gate post).

Model: one tet mesh (P2, gmsh) of the union of the parts, so the walls are bonded to the plate and
the tray over their whole contact faces (the real joint is bolted: this is the stiff side).
Material by height: z > -14.6 carbon plate (E 50 GPa), z < -66.5 FR4 (18 GPa), else PETG (2 GPa).
The plate is held where the arm clamps grip it. Payload masses sit on the nodes they touch
(translational mass only: rocking of the battery 19 mm under the tray is not modelled, so real
sway modes are somewhat lower than computed).
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import layout as L

OUTL = os.path.join(ROOT, 'out', 'layout')
RES = os.path.join(ROOT, 'results')
MAT = {'cf': (50000.0, 0.30, 1.55e-9), 'petg': (2000.0, 0.38, 1.27e-9), 'fr4': (18000.0, 0.14, 1.85e-9),
       'alu': (70000.0 * 20.7 / (np.pi * 3.5 ** 2), 0.33, 2.7e-9 * 20.7 / (np.pi * 3.5 ** 2)),
       'alu_angle': (70000.0, 0.33, 2.7e-9)}   # MPa, -, t/mm3
SPACER_R = 3.5   # FE spacers are fat columns with E and rho scaled to a 5.5 mm hex M3 standoff (20.7 mm2 Al)
MATS = ('cf', 'petg', 'fr4', 'alu', 'alu_angle')
G = 9810.0   # mm/s2


VARIANT = 'spacers'


def union_stl(path):
    import trimesh
    from manifold3d import Manifold, Mesh, OpType
    parts = ['plate_bot', 'front_wall', 'mid_wall', 'side_wall_R', 'side_wall_L', 'tray']
    if VARIANT.startswith('spacers'):
        parts += ['plate_top', 'plate_spacers']
    if L.TRAY_STIFFENER == 'angle':
        parts += ['rear_angle']
    ms = []
    for nm in parts:
        if nm == 'plate_spacers':
            sp = []
            for x, y in L.PLATE_SPACERS:
                c = trimesh.creation.cylinder(radius=SPACER_R, height=2 * (L.Z_TOP - 2.0) + 0.4, sections=16)
                c.apply_translation([x, y, 0.0]); sp.append(c)
            t = trimesh.util.concatenate(sp)
        else:
            t = trimesh.load(os.path.join(OUTL, 'asm_%s.stl' % nm))
        ms.append(Manifold(Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32))))
    u = Manifold.batch_boolean(ms, OpType.Add)
    mm = u.to_mesh()
    t = trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))
    t.export(path)
    print('union: %d triangles, %.1f cm3, watertight %s' % (len(t.faces), t.volume / 1000, t.is_watertight))
    return path


def clean_surface(stl, pitch=0.5, faces=60000):
    """The boolean union has sliver triangles that gmsh and TetGen reject. Rebuild it: slice every
    `pitch` mm, rasterise, marching cubes, decimate."""
    import trimesh, mcubes
    from manifold3d import Manifold, Mesh
    from matplotlib.path import Path
    t = trimesh.load(stl)
    U = Manifold(Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
    lo, hi = t.bounds[0] - 2 * pitch, t.bounds[1] + 2 * pitch
    xs = np.arange(lo[0], hi[0], pitch); ys = np.arange(lo[1], hi[1], pitch); zs = np.arange(lo[2], hi[2], pitch)
    XX, YY = np.meshgrid(xs, ys, indexing='ij'); P = np.c_[XX.ravel(), YY.ravel()]
    occ = np.zeros((len(xs), len(ys), len(zs)), np.float32)
    for k, z in enumerate(zs):
        polys = U.slice(float(z)).to_polygons()
        if not polys:
            continue
        inside = np.zeros(len(P), np.int32)
        for c in polys:
            inside += Path(np.asarray(c)).contains_points(P).astype(np.int32)
        occ[:, :, k] = (inside % 2).reshape(len(xs), len(ys))
    v, f = mcubes.marching_cubes(mcubes.smooth(occ) if False else occ, 0.5)
    v = v * pitch + lo
    m = trimesh.Trimesh(v, f)
    m = m.simplify_quadric_decimation(face_count=faces)
    m.merge_vertices(); m.remove_unreferenced_vertices()
    print('clean surface: %d faces, %.1f cm3, watertight %s' % (len(m.faces), m.volume / 1000, m.is_watertight))
    return m


def mesh(stl, h):
    """Tet mesh of the cleaned surface (gmsh fills the volume, keeps the surface triangles). The
    decimated surface sometimes has overlapping facets; try a few decimation levels."""
    import gmsh, skfem as fe
    last = None
    for faces in (60000, 75000, 48000, 90000, 36000):
        cs = stl.replace('fea_union', 'fea_clean')
        clean_surface(stl, faces=faces).export(cs)
        gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
        try:
            gmsh.merge(cs)
            loop = gmsh.model.geo.addSurfaceLoop([e[1] for e in gmsh.model.getEntities(2)])
            gmsh.model.geo.addVolume([loop]); gmsh.model.geo.synchronize()
            gmsh.option.setNumber('Mesh.MeshSizeMax', h)
            gmsh.option.setNumber('Mesh.Algorithm3D', 1)
            gmsh.model.mesh.generate(3)
        except Exception as e:
            last = e; print('gmsh failed at %d faces: %s' % (faces, str(e)[:80])); gmsh.finalize(); continue
        # node coordinates straight from the tets (getNodes() missed some after a failed attempt)
        nt, coord, _ = gmsh.model.mesh.getNodesByElementType(4, -1, False)
        nt = np.asarray(nt, np.int64); coord = np.asarray(coord).reshape(-1, 3)
        tags, first = np.unique(nt, return_index=True)
        p = coord[first].T
        t = nt.reshape(-1, 4).T
        gmsh.finalize()
        break
    else:
        raise last
    idx = -np.ones(int(max(tags.max(), t.max())) + 1, int); idx[tags.astype(int)] = np.arange(len(tags))
    t = idx[t.astype(int)]
    assert (t >= 0).all(), 'tets reference nodes gmsh did not return'
    P = p[:, t]                                    # 3 x 4 x n
    vol = np.einsum('ij,ij->j', np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], axis=0), P[:, 3] - P[:, 0]) / 6
    bad = np.abs(vol) < 1e-4
    flip = vol < 0
    tmp = t[1, flip].copy(); t[1, flip] = t[2, flip]; t[2, flip] = tmp
    t = t[:, ~bad]
    print('tets: dropped %d degenerate, flipped %d' % (bad.sum(), (flip & ~bad).sum()))
    used = np.unique(t); remap = -np.ones(p.shape[1], int); remap[used] = np.arange(len(used))
    return fe.MeshTet(p[:, used], remap[t])


def material_of(m):
    zc = m.p[2, m.t].mean(0)
    mat = np.where(zc > L.Z_BOT - 0.1, 0, np.where(zc < L.Z_TRAY_TOP, 2, 1))   # 0 cf, 1 petg, 2 fr4, 3 alu
    mat = np.where((zc > L.Z_BOT + 2.05) & (zc < L.Z_TOP - 2.05), 3, mat)          # spacers between the plates
    yc = m.p[1, m.t].mean(0)
    if L.TRAY_STIFFENER == 'angle':
        mat = np.where((zc < L.Z_TRAY_BOT - 0.1) & (yc < L.ANGLE['y_edge'] + L.ANGLE['leg'] + 0.5), 4, mat)
    return mat


def clamp_held(x, y, z):
    """Both plates are held where the arm clamps grip them (the clamps sit between the plates)."""
    s = (np.abs(x) + np.abs(y)) / np.sqrt(2); l = (np.abs(y) - np.abs(x)) / np.sqrt(2)
    in_plate = ((z > L.Z_BOT - 0.6) & (z < L.Z_BOT + 2.6)) | ((z > L.Z_TOP - 2.6) & (z < L.Z_TOP + 0.6))
    return in_plate & (s > 47) & (s < 117) & (np.abs(l) < 18)


def payload_masses(X):
    """[(name, kg, mask over dof locations)] -> nodal masses on the parts the payload touches."""
    x, y, z = X
    zt = L.Z_TRAY_TOP; zb = L.Z_TRAY_BOT
    jx, jy = L.JET_HOLES; jc = L.JET_C
    jet = np.zeros_like(x, bool)
    for sx in (1, -1):
        for sy in (1, -1):
            jet |= (np.hypot(x - sx * jx / 2, y - (jc[1] + sy * jy / 2)) < 6) & (np.abs(z - zt) < 0.6)
    ups = (np.abs(x - L.UPS_C[0]) < L.UPS['L'] / 2) & (np.abs(y - L.UPS_C[1]) < L.UPS['W'] / 2) & (np.abs(z - zt) < 0.6)
    by = json.load(open(os.path.join(RES, 'layout_checks.json')))['batt_y_mm']
    bat = (np.abs(x) < L.BATT['W'] / 2) & (np.abs(y - by) < L.BATT['L'] / 2) & (np.abs(z - zb) < 0.6)
    # D430: on the cradle's inner faces (inside the camera box grown 1 mm)
    p = np.radians(L.D430_PITCH)
    yl = (y - L.D430_C[1]) * np.cos(p) - (z - L.D430_C[2]) * np.sin(p)
    zl = (y - L.D430_C[1]) * np.sin(p) + (z - L.D430_C[2]) * np.cos(p)
    cam = (np.abs(x) < 41) & (np.abs(yl) < L.D430['D'] / 2 + 1.5) & (np.abs(zl) < L.D430['H'] / 2 + 1.5) & (y > L.FW_Y[1] + 0.5)
    wfb = (x < -L.SW_X[1] + 0.6) & (x > -L.SW_X[1] - 0.6) & (np.abs(y + 20) < 22) & (np.abs(z + 40) < 17)
    buck = (x > L.SW_X[1] - 0.6) & (x < L.SW_X[1] + 0.6) & (np.abs(y + 20) < 20) & (np.abs(z + 40) < 11)
    M = L.MASS
    return [('jetson', M['jetson'] / 1000, jet), ('ups', M['ups'] / 1000, ups), ('battery', M['battery'] / 1000, bat),
            ('d430', M['d430'] / 1000, cam), ('wfb', M['wfb_radio'] / 1000, wfb), ('buck', M['buck_5v'] / 1000, buck)]


def main(h=3.0):
    import skfem as fe
    from skfem.helpers import ddot, trace, sym_grad, dot
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    import pyamg
    stl = union_stl(os.path.join(OUTL, 'fea_union_%s.stl' % VARIANT.replace('_trayx8', '')))
    m = mesh(stl, h)
    mat = material_of(m)
    print('mesh: %d tets, per material %s, %d nodes' % (m.t.shape[1], {k: int((mat == i).sum()) for i, k in enumerate(MATS)}, m.p.shape[1]))
    e = fe.ElementVector(fe.ElementTetP2()); ib = fe.Basis(m, e, intorder=4)
    Ev = np.array([MAT[k][0] for k in MATS])[mat]
    if 'trayx8' in VARIANT:
        Ev = np.where(mat == 2, Ev * 8.0, Ev)      # sensitivity: tray 8x stiffer (as if twice as thick in bending)
    nu = np.array([MAT[k][1] for k in MATS])[mat]
    rho = np.array([MAT[k][2] for k in MATS])[mat]
    lam = Ev * nu / ((1 + nu) * (1 - 2 * nu)); mu = Ev / (2 * (1 + nu))
    nq = ib.X.shape[1]
    Q = lambda a: np.repeat(a[:, None], nq, 1)

    @fe.BilinearForm
    def elast(u, v, w):
        eu, ev = sym_grad(u), sym_grad(v)
        return 2 * w.mu * ddot(eu, ev) + w.lam * trace(eu) * trace(ev)

    @fe.BilinearForm
    def mass(u, v, w):
        return w.rho * dot(u, v)

    K = fe.asm(elast, ib, lam=Q(lam), mu=Q(mu)).tocsr()
    Mm = fe.asm(mass, ib, rho=Q(rho)).tocsr()
    X = ib.doflocs
    ndof = K.shape[0]
    comp = np.zeros(ndof, int)
    for k in range(3):
        comp[ib.nodal_dofs[k]] = k
        if ib.edge_dofs.size:
            comp[ib.edge_dofs[k]] = k
    # added payload mass on vertex dofs
    add = np.zeros(ndof)
    vert = np.zeros(ndof, bool); vert[ib.nodal_dofs.ravel()] = True
    info = {}
    pm_list = payload_masses(X)
    for nm, kg, mask in pm_list:
        sel = mask & vert
        n = sel.sum() // 3
        if n == 0:
            print('WARNING: no nodes for', nm); continue
        add[sel] += kg * 1e-3 / n      # tonnes per node per dof
        info[nm] = int(n)
    print('payload nodes:', info)
    Mt = (Mm + sp.diags(add)).tocsr()
    struct_mass = float((Mm @ (comp == 2).astype(float))[comp == 2].sum()) * 1e6   # tonnes -> g
    print('structure mass in the model %.0f g (plate + walls + tray), payload %.0f g' % (
        struct_mass, sum(k for _, k, _ in payload_masses(X)) * 1000))
    R_mass = struct_mass
    held = clamp_held(*X)
    free = np.where(~held)[0]
    print('dofs %d, held %d' % (ndof, held.sum()))
    Kc = K[free][:, free].tocsr(); Mc = Mt[free][:, free].tocsr()
    B = np.zeros((ndof, 6))
    for k in range(3):
        B[comp == k, k] = 1.0
    x_, y_, z_ = X
    B[comp == 0, 3] = -y_[comp == 0]; B[comp == 1, 3] = x_[comp == 1]
    B[comp == 1, 4] = -z_[comp == 1]; B[comp == 2, 4] = y_[comp == 2]
    B[comp == 2, 5] = x_[comp == 2]; B[comp == 0, 5] = -z_[comp == 0]
    ml = pyamg.smoothed_aggregation_solver(Kc, B=B[free], max_coarse=500)
    Pc = ml.aspreconditioner(cycle='V')
    R = {'h_mm': h, 'tets': int(m.t.shape[1]), 'dofs': int(ndof)}
    # ---- static cases (inertial loads)
    cases = {'landing_10g_down': (0, 0, -10), 'side_5g_x': (5, 0, 0), 'fore_aft_5g_y': (0, 5, 0)}
    R['static'] = {}
    vm_keep = {}
    for name, (ax, ay, az) in cases.items():
        a = np.zeros(ndof)
        a[comp == 0] = ax * G; a[comp == 1] = ay * G; a[comp == 2] = az * G
        fvec = Mt @ a
        u = np.zeros(ndof)
        u[free] = ml.solve(fvec[free], tol=1e-8, accel='cg', maxiter=500)
        U = ib.interpolate(u); Gd = U.grad
        eps = 0.5 * (Gd + np.swapaxes(Gd, 0, 1))
        tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
        lamq, muq = Q(lam), Q(mu)
        sig = 2 * muq * eps + lamq * np.einsum('ij,...->ij...', np.eye(3), tr)
        vm = np.sqrt(0.5 * ((sig[0, 0] - sig[1, 1]) ** 2 + (sig[1, 1] - sig[2, 2]) ** 2 + (sig[2, 2] - sig[0, 0]) ** 2)
                     + 3 * (sig[0, 1] ** 2 + sig[1, 2] ** 2 + sig[0, 2] ** 2)).mean(1)
        res = {}
        # Rayleigh quotient of the static shape: f of the fundamental mode moving this way
        w2 = float(u @ fvec) / float(u @ (Mt @ u))
        res['rayleigh_f_hz'] = round(np.sqrt(w2) / (2 * np.pi), 1)
        for k, mn in enumerate(MATS):
            v = vm[mat == k]
            if v.size == 0:
                continue
            res[mn] = dict(vm_max=round(float(v.max()), 2), vm_995=round(float(np.percentile(v, 99.5)), 2))
        umax = float(np.sqrt(u[comp == 0] ** 2 + u[comp == 1] ** 2 + u[comp == 2] ** 2).max())
        res['u_max_mm'] = round(umax, 3)
        um = np.sqrt(u[comp == 0] ** 2 + u[comp == 1] ** 2 + u[comp == 2] ** 2)
        xyz0 = X[:, comp == 0]
        k = int(np.argmax(um)); res['u_max_at'] = np.round(xyz0[:, k], 1).tolist()
        dvec = np.array([ax, ay, az], float); dvec /= np.linalg.norm(dvec)
        res['payload_u_mm'] = {}
        for nm_, kg, mask in pm_list:
            sel = mask & vert
            if sel.any():
                uu = np.stack([u[sel & (comp == c)] for c in range(3)])
                res['payload_u_mm'][nm_] = round(float(np.mean(dvec @ uu)), 3)
        print('    max |u| at %s; payload mean displacement along the load: %s' % (res['u_max_at'], res['payload_u_mm']))
        R['static'][name] = res
        vm_keep[name] = vm
        print('%-18s f %6.1f Hz | PETG vM max %6.2f (99.5 %% %5.2f) MPa | FR4 %6.2f | CF %6.2f | max displ. %.3f mm' % (
            name, res['rayleigh_f_hz'], res['petg']['vm_max'], res['petg']['vm_995'], res['fr4']['vm_995'],
            res['cf']['vm_995'], umax))
    json.dump(R, open(os.path.join(RES, 'cage_fea_%s.json' % VARIANT), 'w'), indent=1)
    np.savez_compressed(os.path.join(OUTL, 'cage_fea_fields_%s.npz' % VARIANT), p=m.p, t=m.t, mat=mat,
                        **{'vm_' + k: v for k, v in vm_keep.items()})
    return R


def _nodal(ib, v, free, ndof, m):
    u = np.zeros(ndof); u[free] = v
    return np.stack([u[ib.nodal_dofs[k]] for k in range(3)])


if __name__ == '__main__':
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    VARIANT = sys.argv[2] if len(sys.argv) > 2 else 'spacers'     # 'spacers' or 'base' (bottom plate only)
    main(h)
