"""Plate FEA for the drilled T810 plates (scikit-fem, linear elastic, 2 mm quasi-isotropic CF).

Case A  in-plane (plane stress, P2 triangles): at max thrust every arm root moment M = T*L
        reaches the plates as a couple M/h; each clamp's 4 bolts push one plate outwards and
        pull the other inwards. Self-equilibrated -> only rigid-body modes are pinned.
Case B  bending (Kirchhoff plate, Morley triangles): payload on the plate at n*g, plate held
        (clamped) under the 4 clamp footprints.
Reports max von Mises stress overall and around the new holes, and the max deflection.
"""
import sys, json
import numpy as np
import triangle as tr
import shapely.geometry as sg, shapely.ops as so
import skfem as fe
from skfem.models.elasticity import linear_elasticity, lame_parameters
from skfem.helpers import dd, ddot, trace, eye, sym_grad
import os
import plates, design as D

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

E, NU, T = 50000.0, 0.25, 2.0          # MPa, -, mm  (3K twill CF plate, quasi-isotropic)
STRENGTH = 500.0                        # MPa, typical 3K plate tensile/flexural strength


def geom(name):
    s = plates.solid(name, extra_holes=[dict(x=h['x'], y=h['y'], d=D.DRILL_PLATE)
                                        for h in D.new_holes_xy() if h['new']])
    return s


def mesh_of(poly, max_area=3.0):
    poly = poly.simplify(0.05)
    verts, segs, holes = [], [], []

    def add_ring(coords):
        c0 = np.asarray(coords)[:-1]
        c = [c0[0]]
        for p in c0[1:]:
            if np.hypot(*(p - c[-1])) > 0.25:
                c.append(p)
        if np.hypot(*(c[0] - c[-1])) <= 0.25:
            c.pop()
        c = np.asarray(c)
        n0 = len(verts)
        verts.extend(c.tolist())
        segs.extend([[n0 + i, n0 + (i + 1) % len(c)] for i in range(len(c))])
    add_ring(poly.exterior.coords)
    for ring in poly.interiors:
        add_ring(ring.coords)
        p = sg.Polygon(ring)
        holes.append(p.representative_point().coords[0])
    A = dict(vertices=np.array(verts), segments=np.array(segs))
    if holes:
        A['holes'] = np.array(holes)
    B = tr.triangulate(A, f'pq28a{max_area}')
    return fe.MeshTri(B['vertices'].T, B['triangles'].T)


def clamp_groups():
    """Per arm: bolt xy list and outward unit vector."""
    out = []
    for name, sx, sy in D.arm_frames():
        u = np.array([sx * np.cos(np.radians(D.THETA)), sy * np.sin(np.radians(D.THETA))])
        pts = []
        for b in D.BOLTS:
            x, y = D.sl_to_xy(b['s'], b['l'])
            pts.append((sx * x, sy * y))
        out.append((name, u, pts))
    return out


def footprints():
    fps = []
    for name, sx, sy in D.arm_frames():
        (s_a, l_a), (s_b, l_b) = D.CLAMP_INNER
        def w(s):
            t = (s - s_a) / (D.BLOCK_END - s_a)
            return D.HALF_W_IN + (D.HALF_W_OUT - D.HALF_W_IN) * t
        sl = [(s_a, -w(s_a)), (D.BLOCK_END, -D.HALF_W_OUT), (D.BLOCK_END, D.HALF_W_OUT), (s_b, w(s_b))]
        poly = sg.Polygon(sl)
        W = getattr(D, 'WAIST', None)
        if W:   # v3: no material beside the tube between the bolt bosses
            poly = poly.difference(sg.box(W['s0'], W['half_w'], W['s1'], 40)).difference(sg.box(W['s0'], -40, W['s1'], -W['half_w']))
        pts = [D.sl_to_xy(s, l) * [sx, sy] for s, l in poly.exterior.coords]
        fps.append(sg.Polygon(pts))
    return fps


def case_inplane(name, thrust=16.0, arm_free=168.0):  # 250 mm arm: motor r 285, clamp exit s 117
    poly = geom(name)
    m = mesh_of(poly, 3.0)
    e = fe.ElementVector(fe.ElementTriP2())
    ib = fe.Basis(m, e)
    lam, mu = lame_parameters(E, NU)
    lam = 2 * lam * mu / (lam + 2 * mu)  # plane stress
    K = fe.asm(linear_elasticity(lam, mu), ib) * T
    h = D.PLATE_GAP + T            # mid-plane spacing
    M = thrust * arm_free          # N mm at the clamp exit
    P = M / h                      # N per plate per arm
    f = np.zeros(K.shape[0])
    # spread each arm's force over its 4 bolt holes as bearing load on the hole edge nodes
    sign = 1.0 if name == 'top' else -1.0
    coords = ib.doflocs
    for arm, u, pts in clamp_groups():
        for (x, y) in pts:
            r = np.hypot(coords[0] - x, coords[1] - y)
            nodes = np.where(np.abs(r - D.DRILL_PLATE / 2 - (0.0 if (x, y) != pts[0] else 0)) < 0.35)[0]
            # existing hole in the bottom plate is 5.7 mm: widen the search
            if len(nodes) == 0:
                nodes = np.where(r < 3.2)[0]
            dx = nodes[nodes % 2 == 0]; dy = nodes[nodes % 2 == 1]
            # bearing: only the half of the hole edge facing the load direction
            for comp, ids in ((0, dx), (1, dy)):
                vec = np.c_[coords[0, ids] - x, coords[1, ids] - y]
                face = (vec @ (sign * u)) > 0
                ids = ids[face]
                if len(ids):
                    f[ids] += sign * u[comp] * P / 4 / len(ids)
    # pin rigid body modes: weak springs everywhere (self-equilibrated load)
    import scipy.sparse as sp
    K = K + sp.identity(K.shape[0]) * 1e-6 * K.diagonal().mean()
    x = fe.solve(K, f)
    # von Mises at quadrature-projected nodes
    eP1 = fe.ElementTriP1()
    b1 = ib.with_element(eP1)
    u = ib.interpolate(x)
    from skfem.helpers import grad

    def sig(w):
        eps = sym_grad(w['u'])
        return eps
    # project strain components
    @fe.Functional
    def dummy(w):
        return 0
    G = u.grad  # shape (2,2,nel,nqp)
    exx, eyy = G[0, 0], G[1, 1]; exy = 0.5 * (G[0, 1] + G[1, 0])
    c = E / (1 - NU ** 2)
    sxx = c * (exx + NU * eyy); syy = c * (eyy + NU * exx); sxy = E / (1 + NU) * exy
    vm = np.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3 * sxy ** 2)
    vm_el = vm.max(1)
    return m, vm_el, x, P


def case_bending(name, payload_kg, region, n_g=4.0):
    """Kirchhoff plate (Morley). region: shapely polygon where the payload is spread."""
    poly = geom(name)
    m = mesh_of(poly, 3.0)
    e = fe.ElementTriMorley()
    ib = fe.Basis(m, e)
    Dp = E * T ** 3 / (12 * (1 - NU ** 2))

    def C(Tt):
        return E / (1 + NU) * (Tt + NU / (1 - NU) * eye(trace(Tt), 2))

    @fe.BilinearForm
    def bil(u, v, w):
        return T ** 3 / 12.0 * ddot(C(dd(u)), dd(v))
    q_total = payload_kg * 9.81 * n_g
    area = region.intersection(poly).area

    @fe.LinearForm
    def load(v, w):
        x, y = w.x
        inside = np.zeros_like(x)
        # vectorised point-in-region via bounding box + polygon test on the element centroids
        return q_total / area * w['mask'] * v

    # mask of quadrature points inside the payload region
    X = ib.global_coordinates().value
    from shapely import contains_xy
    mask = contains_xy(region, X[0].ravel(), X[1].ravel()).reshape(X[0].shape).astype(float)
    mask *= 1.0
    K = fe.asm(bil, ib)
    f = fe.asm(load, ib, mask=mask)
    # clamp: all DOFs (vertex w and facet normal slopes) inside the clamp footprints
    fps = so.unary_union(footprints()).buffer(0.01)
    dofs = []
    nd = ib.nodal_dofs; fd = ib.facet_dofs
    from shapely import contains_xy as cxy
    vin = cxy(fps, m.p[0], m.p[1])
    dofs += list(nd[:, vin].ravel())
    fmid = m.p[:, m.facets].mean(1)
    fin = cxy(fps, fmid[0], fmid[1])
    dofs += list(fd[:, fin].ravel())
    dofs = np.unique(dofs)
    w = fe.solve(*fe.condense(K, f, D=dofs))
    # bending stress: sigma = 6 M / t^2 ; M from curvature
    W = ib.interpolate(w)
    k = W.hess  # (2,2,nel,nqp)
    kxx, kyy, kxy = k[0, 0], k[1, 1], k[0, 1]
    Mx = -Dp * (kxx + NU * kyy); My = -Dp * (kyy + NU * kxx); Mxy = -Dp * (1 - NU) * kxy
    sx, sy, sxy = 6 * Mx / T ** 2, 6 * My / T ** 2, 6 * Mxy / T ** 2
    vm = np.sqrt(sx ** 2 - sx * sy + sy ** 2 + 3 * sxy ** 2).max(1)
    wmax = np.abs(w[nd[0]]).max()
    return m, vm, w, wmax, q_total


def near_new_holes(m, vals, radius=6.0):
    cen = m.p[:, m.t].mean(1)
    out = []
    for h in D.new_holes_xy():
        if not h['new']:
            continue
        r = np.hypot(cen[0] - h['x'], cen[1] - h['y'])
        out.append(vals[r < radius].max())
    return max(out)


def plot(m, vals, title, path, vmax=None):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    tp = ax.tripcolor(m.p[0], m.p[1], m.t.T, facecolors=vals, cmap='inferno', vmin=0, vmax=vmax or np.percentile(vals, 99.5))
    for h in D.new_holes_xy():
        if h['new']:
            ax.add_patch(plt.Circle((h['x'], h['y']), 3.5, fill=False, ec='cyan', lw=1))
    for fp in footprints():
        ax.plot(*fp.exterior.xy, color='lime', lw=0.8)
    ax.set_aspect('equal'); ax.set_title(title, fontsize=9); plt.colorbar(tp, ax=ax, shrink=0.7, label='von Mises, MPa')
    ax.set_xlabel('x, mm'); ax.set_ylabel('y, mm')
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)


if __name__ == '__main__':
    res = {}
    for name in ('top', 'bot'):
        m, vm, x, P = case_inplane(name)
        res[f'{name}_inplane'] = dict(force_per_arm_N=round(P, 1), vm_max=round(float(vm.max()), 2),
                                      vm_new_holes=round(float(near_new_holes(m, vm)), 2), elements=int(m.t.shape[1]))
        plot(m, vm, f'{name} plate, in-plane: arm moments at 16 N thrust/motor (P = {P:.0f} N per clamp)',
             os.path.join(RES, f'fea_{name}_inplane.png'))
        print(name, 'in-plane', res[f'{name}_inplane'])
    # bending: bottom plate carries the battery + PDB etc; top carries the Jetson stack
    region_b = sg.box(-45, -70, 45, 70)    # battery tray footprint, ASSUMED
    region_t = sg.box(-50, -50, 50, 50)    # electronics, ASSUMED
    for name, kg, reg in (('bot', 1.6, region_b), ('top', 0.6, region_t)):
        m, vm, w, wmax, q = case_bending(name, kg, reg, 4.0)
        res[f'{name}_bending'] = dict(payload_kg=kg, n_g=4.0, load_N=round(q, 1), w_max_mm=round(float(wmax), 3),
                                      vm_max=round(float(vm.max()), 1), vm_new_holes=round(float(near_new_holes(m, vm)), 1))
        plot(m, vm, f'{name} plate, bending: {kg} kg payload at 4 g, held at the clamps (max deflection {wmax:.2f} mm)',
             os.path.join(RES, f'fea_{name}_bending.png'))
        print(name, 'bending', res[f'{name}_bending'])
    json.dump(res, open(os.path.join(RES, 'fea_results.json'), 'w'), indent=1)
