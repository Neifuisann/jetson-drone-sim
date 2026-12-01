"""Modes and landing stress of the FC-stack base (fc_mount.py) carrying the stack.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadpy:. python3 layout/fc_mount_fea.py
  -> results/fc_mount_fea.json

Model: P2 tets (gmsh from out/layout/fc_mount_asm.step), PETG E 2 GPa, nu 0.38, 1.27 g/cm3.
The stack (ESC + FC + nuts + a share of the wires, 50 g est.) is lumped on the 4 lip holes: that is the
HARD-mount case (plain nuts in the lips), the stiffest path and the one where the base's own modes
reach the IMU. With grommets the rubber sits in series and the stack mode is set by the grommets.
Supports:
  feet   -- only the 4 bolted foot pads are held (bolt + washer area): worst case
  carbon -- also the rail/foot underside resting on carbon is held vertically (the hold-down preloads it)
Motor bands (frame doc, 10" props): 1P 70 Hz descent / 111 hover / 169 full; blade pass 2x.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import fc_mount as F

E, NU, RHO = 2000.0, 0.38, 1.27e-9      # MPa, -, t/mm^3
M_STACK = 50e-6                          # t (50 g)
H = 2.0                                  # mesh size, mm (1.0 P2 needs > 6 GB for the direct solve)


def mesh():
    import gmsh, skfem as fe
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.occ.importShapes(os.path.join(ROOT, 'out', 'layout', 'fc_mount_asm.step'))
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMax', H); gmsh.option.setNumber('Mesh.MeshSizeMin', 0.3)
    gmsh.model.mesh.generate(3)
    nt, coord, _ = gmsh.model.mesh.getNodesByElementType(4, -1, False)
    allt, allc, _ = gmsh.model.mesh.getNodes()
    gmsh.finalize()
    idx = {int(t): i for i, t in enumerate(allt)}
    p = allc.reshape(-1, 3).T
    t = np.array([idx[int(k)] for k in nt]).reshape(-1, 4).T
    used = np.unique(t); remap = -np.ones(p.shape[1], int); remap[used] = np.arange(len(used))
    return fe.MeshTet(p[:, used], remap[t])


def main():
    import skfem as fe
    from skfem.models.elasticity import linear_elasticity, lame_parameters
    from skfem.helpers import dot
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    import shapely.geometry as sg, plates
    m = mesh()
    e = fe.ElementVector(fe.ElementTetP2()); ib = fe.Basis(m, e, intorder=4)
    lam, mu = lame_parameters(E, NU)
    K = linear_elasticity(lam, mu).assemble(ib)

    @fe.BilinearForm
    def mass(u, v, w):
        return RHO * dot(u, v)
    M = mass.assemble(ib).tocsr()
    X = ib.doflocs                       # (3, ndof)
    zb = F.Z_PLATE_TOP
    nod = lambda comp: np.arange(comp, ib.N, 3)
    # lumped stack mass on the lip-hole rims
    rim = []
    for x, y in F.mirror4(F.STACK, F.STACK):
        r = np.hypot(X[0, nod(0)] - x, X[1, nod(0)] - y)
        zz = X[2, nod(0)]
        rim.append(np.where((r < F.GROMMET_HOLE / 2 + 0.05) & (zz > zb + F.H_LIP_TOP - F.LIP_T - 0.05))[0])
    nrim = sum(len(k) for k in rim)
    madd = np.zeros(ib.N)
    for k in rim:
        for c in range(3):
            madd[3 * k + c] += M_STACK / nrim
    M = M + sp.diags(madd)
    # supports
    xb, yb, zz = X[0, nod(0)], X[1, nod(0)], X[2, nod(0)]
    bottom = np.abs(zz - zb) < 0.05
    pad = np.zeros_like(bottom)
    for x, y in F.mirror4(*F.SILVER):
        r = np.hypot(xb - x, yb - y)
        pad |= bottom & (r > F.NUT_RECESS_D / 2 - 0.05) & (r < F.FOOT_R_SILVER + 0.05)
    bot = plates.solid('bot').buffer(-0.5)
    on_c = bottom & np.array([bot.contains(sg.Point(a, b)) for a, b in zip(xb, yb)])
    print('dofs', ib.N, flush=True)
    out = dict(mesh_nodes=int(m.p.shape[1]), dofs=int(ib.N), stack_mass_g=M_STACK * 1e6)   # (P2 consistent-mass diagonal is not the part mass)
    for case, fixz in (('feet', pad), ('carbon', pad | on_c)):
        fixed = np.concatenate([3 * np.where(pad)[0] + c for c in range(3)] + [3 * np.where(fixz)[0] + 2])
        fixed = np.unique(fixed)
        free = np.setdiff1d(np.arange(ib.N), fixed)
        Kf, Mf = K[free][:, free].tocsc(), M[free][:, free].tocsc()
        w2, V = spl.eigsh(Kf, k=4, M=Mf, sigma=0, which='LM')
        f = np.sqrt(np.abs(w2)) / 2 / np.pi
        modes = []
        for i in np.argsort(f):
            u = np.zeros(ib.N); u[free] = V[:, i]
            amp = [float(np.abs(u[nod(c)]).max()) for c in range(3)]
            modes.append(dict(hz=round(float(f[i]), 0), dominant='xyz'[int(np.argmax(amp))]))
        # 10 g landing: stack weight x 10 straight down on the rims (base self-weight ignored)
        F_ = np.zeros(ib.N)
        for k in rim:
            F_[3 * k + 2] -= M_STACK * 1e3 * 9.81 * 10 / nrim   # N (kg x g x 10)
        u = np.zeros(ib.N); u[free] = spl.spsolve(Kf, F_[free])
        # von Mises at quadrature points
        ub = ib.interpolate(u)
        from skfem.helpers import sym_grad, trace, eye
        eps = sym_grad(ub)
        tr = trace(eps)
        s = 2 * mu * eps + lam * eye(tr, 3)
        sdev = s - trace(s) / 3 * eye(np.ones_like(tr), 3)
        vm = np.sqrt(1.5 * np.einsum('ij...,ij...->...', sdev, sdev)).ravel()
        out[case] = dict(modes=modes, landing_10g=dict(
            load_N=round(float(-F_.sum()), 2), max_defl_mm=round(float(np.abs(u[nod(2)]).max()), 4),
            vm_p995_MPa=round(float(np.percentile(vm, 99.5)), 2), vm_max_MPa=round(float(vm.max()), 2)))
        print(case, out[case], flush=True)
    json.dump(out, open(os.path.join(ROOT, 'results', 'fc_mount_fea.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
