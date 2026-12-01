"""3D FEA of one arm clamp half (PETG), P2 tetrahedra (gmsh mesh, scikit-fem solve).

Usage: python3 clamp_fea.py out/arm_clamp_A.step [tag] [mesh size mm, default 1.6]   (~5 min, ~3 GB)
       python3 clamp_fea.py out/topo_7/arm_clamp_A.stl topo7 0.8   (STL: gmsh rebuilds the surfaces)

The half sits on a plate: its flat face is held (bonded) only where that plate really has
carbon (the bottom plate ends at r ~100 mm on the arm line, so the lower half's collar hangs
free; the top plate's corner tab backs the upper half further out). The tube loads the groove
as a cosine pressure (normal to the groove, away from the tube axis).

Load cases (each half in its own frame, z = distance from its plate):
  preload   bolt preload pressed through the tube, spread evenly over the block (s 55-97 mm).
            400 N per bolt (M3 ~0.25 N m) and 800 N per bolt (over-tightened ~0.5 N m)
  flight    1.5 x max thrust (24 N per motor): tube bearing load from arm_beam.py
            (upper half: the upward part, peak at the collar; lower half: the downward part)
  landing   10 g on the motor (11.5 N downwards at r 285 mm): the lower half's free collar
  crash     50 N downward on the motor tip (arm hits the ground): when does the clamp give up?
Solver: P2 tets (h 1.6 mm, ~190k dofs), smoothed-aggregation AMG + CG with rigid-body modes,
one preconditioner per half for all its load cases (a direct solve needed >5 GB and >14 min).
PETG allowables (printed, 100 % walls in the load path): tensile ~40 MPa in-layer, ~25 MPa
between layers (z); sustained (creep) design limit ~10 MPa, peak/short limit ~20 MPa.
"""
import sys, os, json
import numpy as np
import gmsh
import skfem as fe
from skfem.models.elasticity import linear_elasticity, lame_parameters
import shapely.geometry as sg
import design as D
import plates
import arm_beam as A

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
E, NU = 2000.0, 0.38          # MPa, PETG
S0 = D.CLAMP_INNER[0][0]
ZC = D.HALF_H + D.CLAMP_GAP
R_TUBE = D.TUBE_D / 2
MOTOR_R = 285.0


def mesh(step, h=1.6):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    if step.lower().endswith('.stl'):
        # organic (topology-optimised) part: fill the volume straight from the STL's triangles
        # (decimate it to ~25k faces first; rebuilding surface patches from a 100k-face STL
        # with classifySurfaces/createGeometry ran >17 min without finishing)
        gmsh.merge(step)
        if os.environ.get('FEA_CLASSIFY'):
            gmsh.model.mesh.classifySurfaces(np.radians(40), True, True, np.pi)
            gmsh.model.mesh.createGeometry()
        loop = gmsh.model.geo.addSurfaceLoop([e[1] for e in gmsh.model.getEntities(2)])
        gmsh.model.geo.addVolume([loop]); gmsh.model.geo.synchronize()
    else:
        gmsh.model.occ.importShapes(step); gmsh.model.occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMax', h)
    gmsh.option.setNumber('Mesh.MeshSizeMin', h / 3)
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 12)
    gmsh.option.setNumber('Mesh.Optimize', 1)
    gmsh.model.mesh.generate(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    p = xyz.reshape(-1, 3).T
    et, etags, enodes = gmsh.model.mesh.getElements(3)
    t = enodes[list(et).index(4)].reshape(-1, 4).T
    gmsh.finalize()
    idx = np.zeros(int(tags.max()) + 1, int); idx[tags.astype(int)] = np.arange(len(tags))
    return fe.MeshTet(p, idx[t.astype(int)])


def plate_support(name):
    P = plates.load(name)
    return P['outline'].difference(P['cutouts'])


def to_plate_xy(X, Y):
    s = X + S0
    return D.sl_to_xy(s, Y)


def line_load(case):
    """Return function q(X) [N/mm] pressing the groove of the analysed half (>= 0)."""
    if case == 'flight_up':
        m = A.model('v2', MOTOR_R / 1000, thrust=24.0, full=True); sgn = 1
    elif case == 'flight_down':
        m = A.model('v2', MOTOR_R / 1000, thrust=24.0, full=True); sgn = -1
    elif case == 'landing':
        m = A.model('v2', MOTOR_R / 1000, thrust=-0.117 * 10 * 9.81, full=True); sgn = -1
    elif case == 'crash':
        m = A.model('v2', MOTOR_R / 1000, thrust=-50.0, full=True); sgn = -1
    s = m['nodes'] * 1000; q = np.clip(sgn * m['q'] / 1000, 0, None)
    return lambda X: np.interp(X + S0, s, q, left=0, right=0)


H_MESH = 1.6


def run(step, half, cases, tag):
    m = mesh(step, H_MESH)
    e = fe.ElementVector(fe.ElementTetP2()); ib = fe.Basis(m, e, intorder=4)
    lam, mu = lame_parameters(E, NU)
    K = fe.asm(linear_elasticity(lam, mu), ib)
    # supports: flat face z=0 where the plate has carbon
    sup = plate_support('bot' if half == 'lower' else 'top')
    xyz = ib.doflocs
    on_face = np.abs(xyz[2]) < 1e-3
    from shapely import contains_xy
    pxy = np.array([to_plate_xy(X, Y) for X, Y in zip(xyz[0], xyz[1])]).T
    held = on_face & contains_xy(sup.buffer(0.01), pxy[0], pxy[1])
    dofs = np.where(held)[0]   # doflocs are per DOF; held marks DOFs whose location is on a supported face
    groove = m.facets_satisfying(lambda x: (np.abs(np.hypot(x[1], x[2] - ZC) - R_TUBE) < 0.05) & (x[2] < D.HALF_H - 1e-3)
                                 & (x[0] > D.TUBE_STOP - S0 - 1e-3))
    gb = fe.FacetBasis(m, e, facets=groove, intorder=4)
    g_area = float(gb.dx.sum())
    print(f'{tag} {half}: groove surface found {g_area:.0f} mm2 '
          f'(half cylinder r 8 over {D.COLLAR_END - D.TUBE_STOP:.0f} mm would be {np.pi * R_TUBE * (D.COLLAR_END - D.TUBE_STOP):.0f})')

    def groove_load(qfun):
        @fe.LinearForm
        def L(v, w):
            X, Y, Z = w.x
            r = np.hypot(Y, Z - ZC)
            ny, nz = Y / r, (Z - ZC) / r          # away from the tube axis (into the material)
            cos_t = np.clip(-nz, 0, None)          # 1 at the groove bottom
            p = 2 * qfun(X) / (np.pi * R_TUBE) * cos_t
            return p * (ny * v[1] + nz * v[2])
        return fe.asm(L, gb)
    # one AMG-preconditioned CG solver for all load cases (a direct solve of ~180k P2 dofs
    # needed >5 GB and >14 min per case)
    import pyamg
    free = np.setdiff1d(np.arange(K.shape[0]), dofs)
    Kc = K[free][:, free].tocsr()
    comp = np.zeros(K.shape[0], int)
    for k in range(3):
        comp[ib.nodal_dofs[k]] = k
        if hasattr(ib, 'edge_dofs') and ib.edge_dofs.size:
            comp[ib.edge_dofs[k]] = k
    X = ib.doflocs
    B = np.zeros((K.shape[0], 6))
    for k in range(3):
        B[comp == k, k] = 1.0
    x_, y_, z_ = X
    B[comp == 0, 3] = -y_[comp == 0]; B[comp == 1, 3] = x_[comp == 1]
    B[comp == 1, 4] = -z_[comp == 1]; B[comp == 2, 4] = y_[comp == 2]
    B[comp == 2, 5] = x_[comp == 2]; B[comp == 0, 5] = -z_[comp == 0]
    ml = pyamg.smoothed_aggregation_solver(Kc, B=B[free], max_coarse=500)

    def solve(f):
        u = np.zeros(K.shape[0])
        u[free] = ml.solve(f[free], tol=1e-9, accel='cg', maxiter=400)
        return u
    print(f'{tag} {half}: {m.t.shape[1]} tets, {K.shape[0]} dofs, {len(dofs)} held')
    res = {}
    for name, (pre_per_bolt, cs) in cases.items():
        f = np.zeros(K.shape[0])
        if pre_per_bolt:
            Lb = D.BLOCK_END - D.TUBE_STOP
            qpre = lambda X, P=4 * pre_per_bolt: np.where((X + S0 >= D.TUBE_STOP) & (X + S0 <= D.BLOCK_END), P / Lb, 0.0)
            f += groove_load(qpre)
        if cs:
            f += groove_load(line_load(cs))
        u = solve(f)
        # stresses at P1 nodes (project)
        U = ib.interpolate(u); G = U.grad
        eps = 0.5 * (G + np.swapaxes(G, 0, 1))
        tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
        sig = 2 * mu * eps + lam * np.einsum('ij,...->ij...', np.eye(3), tr)
        vm = np.sqrt(0.5 * ((sig[0, 0] - sig[1, 1]) ** 2 + (sig[1, 1] - sig[2, 2]) ** 2 + (sig[2, 2] - sig[0, 0]) ** 2)
                     + 3 * (sig[0, 1] ** 2 + sig[1, 2] ** 2 + sig[0, 2] ** 2))
        s_el = sig.mean(-1)  # element average tensor
        pr = np.linalg.eigvalsh(np.moveaxis(s_el, (0, 1), (-2, -1)))
        vm_el = vm.mean(1); vm99 = np.percentile(vm_el, 99.9)
        szz = s_el[2, 2]
        umax = np.abs(u[ib.nodal_dofs[2]]).max()
        res[name] = dict(vm_max=round(float(vm_el.max()), 2), vm_999=round(float(vm99), 2),
                         tension_max=round(float(pr[:, -1].max()), 2), szz_tension_max=round(float(szz.max()), 2),
                         uz_max_mm=round(float(umax), 4))
        print(f'{tag} {half:5s} {name:22s} vM max {vm_el.max():6.2f} MPa (99.9 % {vm99:5.2f})  '
              f'max tension {pr[:, -1].max():6.2f} MPa, layer-pull (zz) {szz.max():6.2f} MPa, max |uz| {umax:.4f} mm')
        if name == list(cases)[-1] or 'flight' in name:
            plot_case(m, vm_el, f'{tag}_{half}_{name}')
    return res, m


def plot_case(m, vm_el, name):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    bf = m.boundary_facets(); tri = m.facets[:, bf]
    el = m.f2t[0, bf]
    v = vm_el[el]
    fig = plt.figure(figsize=(10, 4.5))
    for k, (elv, az) in enumerate([(35, -60), (-30, -120)]):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        cm = plt.cm.inferno(np.clip(v / max(np.percentile(vm_el, 99.5), 1e-9), 0, 1))
        pc = Poly3DCollection(m.p[:, tri].transpose(2, 1, 0), facecolors=cm, edgecolors='none'); ax.add_collection3d(pc)
        ax.set_xlim(0, 70); ax.set_ylim(-35, 35); ax.set_zlim(-30, 40); ax.view_init(elv, az); ax.set_axis_off()
    fig.suptitle(f'{name}: von Mises (yellow = {np.percentile(vm_el, 99.5):.1f} MPa)', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(RES, f'clampfea_{name}.png'), dpi=90); plt.close(fig)


if __name__ == '__main__':
    step = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(step).split('.')[0]
    if len(sys.argv) > 3:
        H_MESH = float(sys.argv[3])
    out = {}
    r, m = run(step, 'upper', {'preload_400': (400, None), 'preload_800': (800, None),
                               'flight_1.5x+preload': (400, 'flight_up')}, tag)
    out['upper'] = r
    r, m = run(step, 'lower', {'flight_1.5x+preload': (400, 'flight_down'), 'landing_10g+preload': (400, 'landing'),
                               'crash_50N': (0, 'crash')}, tag)
    out['lower'] = r
    out['elements'] = int(m.t.shape[1])
    json.dump(out, open(os.path.join(RES, f'clampfea_{tag}.json'), 'w'), indent=1)
