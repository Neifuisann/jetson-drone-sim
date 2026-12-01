"""Modes and 10 g stress of the lidar mast and the GPS mount (top_mounts.py) carrying their sensors.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadpy:. python3 layout/top_mounts_fea.py [lidar|gps]
  -> results/top_mounts_fea.json

Model: P2 tets (gmsh remeshes the part's STL), PETG E 2.0 GPa, nu 0.38, 1.27 g/cm3. The sensor is a stiff dummy
(E 50 GPa) bonded to the part where the real one bolts / tapes on, its density set to the sensor's mass:
  lidar  70 g (est.: weigh it): 3 ear bosses on the pads + a 4 mm disc whose centre is 10 mm above the ears
         (real CG ~6 mm: the dummy rocks a little more, so the first mode errs low)
  gps    16 g: the 25 x 25 x 11 box on the ledge ring
Modes: Rayleigh quotient of the 10 g static shape in x, y, z (the fundamental that way; a few % high).
Supports: the bolt bosses' undersides fixed (bolted); 'carbon' also holds every other bed face vertically (the
bars rest on the plate). Real joints are bolted, not bonded: expect the real modes ~10-20 % lower.
Targets: first mode >= 230 Hz (FEA) so the real one stays above full-throttle once-per-rev (~169 Hz, 10" props)
and near/above hover blade pass (~222 Hz); von Mises <= 10 MPa at 10 g in any direction (PETG creep ~10 MPa,
yield ~50 MPa).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import layout as L
import top_mounts as T
from build_layout import cyl_z, union, extrude

E, NU, RHO = 2000.0, 0.38, 1.27e-9           # MPa, -, t/mm^3
E_DUMMY = 50000.0
RES = os.path.join(ROOT, 'results')
SCR = os.path.join(ROOT, 'out', 'layout')


def lidar_case():
    part = T.lidar_mast()
    ears = [cyl_z(P[0], P[1], T.ZE - 0.2, T.ZE + 10, 4.0, 24) for P in T.ears_xy()]
    disc = cyl_z(T.C[0], T.C[1], T.ZE + 8, T.ZE + 12, 43.0, 48)
    dummy = union(ears + [disc])
    bolts = [(x, y, T.BOSS_R) for x, y in T.MAST_BOLTS]
    return part, dummy, 70.0, bolts, T.ZE - 0.05, lambda c: c[2] > T.ZE        # ears start 0.2 mm into the pads


def gps_case():
    import shapely.geometry as sg
    part = T.gps_pedestal()
    zF = L.GPS_TOP_Z - L.GPS['H']
    dummy = extrude(T.sq(T.G, L.GPS['L'] / 2, 2.5), zF - 0.2, L.GPS_TOP_Z)
    bolts = [(x, y, T.G_BOSS_R) for x, y in T.GPS_BOLTS]
    g = T.G; h = L.GPS['L'] / 2 - 0.2
    return part, dummy, 16.0, bolts, zF - 0.05, lambda c: (c[2] > zF) & (np.abs(c[0] - g[0]) < h) & (np.abs(c[1] - g[1]) < h)


def tet_mesh(m, h_part, h_dummy, z_split, pitch=0.3):
    """Voxel-clean the union's surface (cage_fea.clean_surface: slices, marching cubes, decimation), then let gmsh
    fill it with tets, fine below z_split (the part) and coarse above (the dummy)."""
    import gmsh, skfem as fe
    from cage_fea import clean_surface
    stl = os.path.join(SCR, 'fea_top_union.stl'); cs = os.path.join(SCR, 'fea_top_clean.stl')
    T.to_tm(m).export(stl)
    last = None
    for faces in (40000, 50000, 32000, 60000, 26000):
        clean_surface(stl, pitch=pitch, faces=faces).export(cs)
        gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
        try:
            gmsh.merge(cs)
            loop = gmsh.model.geo.addSurfaceLoop([e[1] for e in gmsh.model.getEntities(2)])
            gmsh.model.geo.addVolume([loop]); gmsh.model.geo.synchronize()
            gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: h_part if z < z_split + 1.0 else h_dummy)
            gmsh.option.setNumber('Mesh.Algorithm3D', 1)
            gmsh.model.mesh.generate(3)
        except Exception as e:
            last = e; print('gmsh failed at %d faces: %s' % (faces, str(e)[:80])); gmsh.finalize(); continue
        nt, coord, _ = gmsh.model.mesh.getNodesByElementType(4, -1, False)
        gmsh.finalize()
        break
    else:
        raise last
    nt = np.asarray(nt, np.int64); coord = np.asarray(coord).reshape(-1, 3)
    tags, first = np.unique(nt, return_index=True)
    p = coord[first].T
    idx = -np.ones(int(tags.max()) + 1, int); idx[tags] = np.arange(len(tags))
    t = idx[nt.reshape(-1, 4).T]
    P = p[:, t]
    vol = np.einsum('ij,ij->j', np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], axis=0), P[:, 3] - P[:, 0]) / 6
    flip = vol < 0; tmp = t[1, flip].copy(); t[1, flip] = t[2, flip]; t[2, flip] = tmp
    t = t[:, np.abs(vol) > 1e-6]
    return fe.MeshTet(p, t)


def fe_vol(m):
    P = m.p[:, m.t]
    return np.abs(np.einsum('ij,ij->j', np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], axis=0), P[:, 3] - P[:, 0])) / 6


def solve(name, part, dummy, mass_g, bolts, z_split, dummy_test, h_part=1.1, h_dummy=3.0):
    import skfem as fe
    from skfem.helpers import dot, sym_grad, trace, eye
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    m = tet_mesh(union([part, dummy]), h_part, h_dummy, z_split)
    cen = m.p[:, m.t].mean(axis=1)
    is_dummy = np.zeros(m.t.shape[1], bool)
    # dummy = elements inside the dummy solid (centroid test against the manifold via a slice-free check)
    is_dummy = dummy_test(cen)
    vol_d = float(fe_vol(m)[is_dummy].sum())
    rho_d = mass_g * 1e-6 / vol_d                       # t/mm^3: the dummy's meshed volume carries exactly mass_g
    e = fe.ElementVector(fe.ElementTetP2())
    ib = fe.Basis(m, e, intorder=4)
    Ee = np.where(is_dummy, E_DUMMY, E); rho = np.where(is_dummy, rho_d, RHO)
    lam_e = Ee * NU / ((1 + NU) * (1 - 2 * NU)); mu_e = Ee / (2 * (1 + NU))
    lam_q = lam_e[:, None] * np.ones((1, ib.X.shape[1] if hasattr(ib, 'X') else 1))

    @fe.BilinearForm
    def stiff(u, v, w):
        eu, ev = sym_grad(u), sym_grad(v)
        return w.lam * trace(eu) * trace(ev) + 2 * w.mu * np.einsum('ij...,ij...->...', eu, ev)

    @fe.BilinearForm
    def massf(u, v, w):
        return w.rho * dot(u, v)

    nq = ib.default_parameters()['x'].shape[-1]
    W = dict(lam=fe.DiscreteField(np.repeat(lam_e[:, None], nq, 1)), mu=fe.DiscreteField(np.repeat(mu_e[:, None], nq, 1)),
             rho=fe.DiscreteField(np.repeat(rho[:, None], nq, 1)))
    K = stiff.assemble(ib, lam=W['lam'], mu=W['mu']).tocsr()
    M = massf.assemble(ib, rho=W['rho']).tocsr()
    X = ib.doflocs; nod = lambda c: np.arange(c, ib.N, 3)
    xb, yb, zb = X[0, nod(0)], X[1, nod(0)], X[2, nod(0)]
    bottom = np.abs(zb - L.Z_TOP) < 0.05
    pad = np.zeros_like(bottom)
    for x, y, r in bolts:
        pad |= bottom & (np.hypot(xb - x, yb - y) < r + 0.05)
    out = dict(dofs=int(ib.N), tets=int(m.t.shape[1]), part_cm3=round(part.volume() / 1000, 2),
               part_g=round(part.volume() * 1.27e-3, 1), payload_g=mass_g)
    print(name, 'dofs', ib.N, 'dummy tets', int(is_dummy.sum()), flush=True)
    for case, fixz in (('bolts', pad), ('carbon', bottom)):
        fixed = np.unique(np.concatenate([3 * np.where(pad)[0] + c for c in range(3)] + [3 * np.where(fixz)[0] + 2]))
        free = np.setdiff1d(np.arange(ib.N), fixed)
        Kf, Mf = K[free][:, free].tocsr(), M[free][:, free].tocsr()
        import pyamg
        Bm = np.zeros((ib.N, 6))
        for c in range(3):
            Bm[nod(c), c] = 1.0
        Bm[nod(0), 3] = -yb; Bm[nod(1), 3] = xb; Bm[nod(1), 4] = -zb; Bm[nod(2), 4] = yb
        Bm[nod(2), 5] = xb; Bm[nod(0), 5] = -zb
        ml = pyamg.smoothed_aggregation_solver(Kf, B=Bm[free], max_coarse=500)
        Pc = ml.aspreconditioner(cycle='V')
        res = {}
        for ax in range(3):            # 10 g on the sensor (+ the part's own weight)
            F_ = np.zeros(ib.N)
            F_[3 * np.arange(ib.N // 3) + ax] = (M @ np.tile(np.eye(3)[ax], ib.N // 3))[3 * np.arange(ib.N // 3) + ax]
            F_ *= -9.81e3 * 10          # mm/s^2 x t = N
            u = np.zeros(ib.N); u[free] = ml.solve(F_[free], tol=1e-9, accel='cg', maxiter=800)
            ub = ib.interpolate(u); eps = sym_grad(ub); tr = trace(eps)
            s = 2 * W['mu'].value * eps + W['lam'].value * eye(tr, 3)
            sdev = s - trace(s) / 3 * eye(np.ones_like(tr), 3)
            vm = np.sqrt(1.5 * np.einsum('ij...,ij...->...', sdev, sdev))      # (nelem, nq)
            vm_p = vm[~is_dummy]
            w2 = float(u @ F_) / float(u @ (M @ u))     # Rayleigh quotient of the static shape: ~ first mode that way
            res['10g_' + 'xyz'[ax]] = dict(load_N=round(float(-F_.sum()), 2), mode_hz=round(float(np.sqrt(w2) / 2 / np.pi)),
                                            defl_mm=round(float(np.abs(u[nod(ax)]).max()), 3),
                                            vm_p995_MPa=round(float(np.percentile(vm_p, 99.5)), 2),
                                            vm_max_MPa=round(float(vm_p.max()), 2))
        out[case] = res
        print(name, case, res, flush=True)
    return out


def main():
    which = sys.argv[1:] or ['lidar', 'gps']
    path = os.path.join(RES, 'top_mounts_fea.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    for w in which:
        part, dummy, mg, bolts, zs, test = lidar_case() if w == 'lidar' else gps_case()
        R[w] = solve(w, part, dummy, mg, bolts, zs, test)
        json.dump(R, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main()
