"""Stress in one half of the leg T-joint (leg_joint.py) and how hard it grips the tubes.

  cd real/frame/t810_quad && systemd-run --user --collect --wait --pipe -p MemoryMax=6G \
      env PYTHONPATH=$HOME/.local/lib/cadq:$HOME/.local/lib/cadpy:. python3 layout/leg_joint_fea.py [--sweep]
  -> results/leg_joint_fea.json (LJ_MATERIAL=TPU: leg_joint_fea_tpu.json; --sweep: results/leg_joint_sweep.json or
     $LJ_SWEEP_OUT, one row per variant of $LJ_VARIANTS = ';'-separated JSON dicts of P keys + optional PAD)

Model: P2 tets (gmsh, h 1.0 mm) of half A in its local frame (x along the arm, z up, y away from the
split face). PETG E 2 GPa, nu 0.38. The tubes are rigid; where the bore touches a tube it is held.
Load cases (each half takes half of the joint load):
  preload  4 x 400 N bolt pull (0.25 N m on M3, the arm clamps' torque) on the washer seats; both
           bores held. Steady: keep it under ~10 MPa (PETG creep, see docs/frame-t810-quad.md).
           The reaction on the bores gives the grip: torque to turn the joint on the arm and force to
           pull the leg out, friction 0.25 (PETG on smooth carbon, low end).
  landing  150 N up at one foot, 250 mm leg at 12 deg splay -> foot 52 mm out: 7.8 N m in the split
           plane + 31 N across the leg (the 147 N along the leg goes into the arm by the butt contact).
           Arm bore held, leg bore loaded linearly along the socket. Transient: keep < ~1/2 of yield.
  lateral  the foot pushed sideways (out of the split plane) with F_SIDE 40 N (LJ_FSIDE). Until
           2026-12-11 this was capped at the arm slip torque (~19 N); the arm retaining screw now
           stops that slip, so the round shells take the whole sideways hit.
  "shell" stats (2026-12-12, the PETG joints cracked in the round shells): elements above the
  flange (y > H_FL), outside a 0.3 mm skin on the bores and 1.5 mm outside the washer seats.
  The "body" stats leave out a 0.8 mm skin, i.e. half of a 1.6 mm shell, so they missed it.
           The leg levers the socket: one half is pushed open at the socket's lower end, the other
           next to the arm. Only the washer seats hold the half (the bolts), conservative.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import leg_joint as J

E, NU = 2000.0, 0.38
E_TPU = 30.0              # MPa, printed TPU 95A (data sheets 25-60): linear scale of the PETG displacements
H = 1.0
PRELOAD = 400.0           # N per bolt
MU = 0.25
F_FOOT = 150.0            # N, one-leg landing
F_SIDE = float(os.environ.get('LJ_FSIDE', 40.0))   # N sideways at the foot (out of the split plane)
LEG_L = 250.0
SCRATCH = os.environ.get('LJ_TMP', '/tmp')


def mesh(half, tag):
    import gmsh, skfem as fe, cadquery as cq
    f = os.path.join(SCRATCH, 'lj_%s.step' % tag)
    cq.exporters.export(half, f)
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.occ.importShapes(f); gmsh.model.occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMax', H); gmsh.option.setNumber('Mesh.MeshSizeMin', 0.3)
    gmsh.model.mesh.generate(3)
    nt, _, _ = gmsh.model.mesh.getNodesByElementType(4, -1, False)
    allt, allc, _ = gmsh.model.mesh.getNodes()
    gmsh.finalize()
    idx = {int(t): i for i, t in enumerate(allt)}
    p = allc.reshape(-1, 3).T
    t = np.array([idx[int(k)] for k in nt]).reshape(-1, 4).T
    used = np.unique(t); remap = -np.ones(p.shape[1], int); remap[used] = np.arange(len(used))
    return fe.MeshTet(p[:, used], remap[t])


def evaluate(p, tag='base'):
    import skfem as fe
    from skfem.models.elasticity import linear_elasticity, lame_parameters
    import pyamg
    t0 = time.time()
    half = J.build_half(p)
    vol = half.val().Volume()
    m = mesh(half, tag)
    e = fe.ElementVector(fe.ElementTetP2()); ib = fe.Basis(m, e, intorder=4)
    lam, mu = lame_parameters(E, NU)
    K = linear_elasticity(lam, mu).assemble(ib).tocsr()
    N = K.shape[0]
    d, ev = J.leg_dirs()
    t_top = J.leg_top_t(); t_end = t_top + p['SOCKET']
    top, bot = J.bolts(p)
    bl = top + bot

    bf = m.boundary_facets()
    fm = m.p[:, m.facets[:, bf]].mean(axis=1)
    x, y, z = fm
    r_arm = np.hypot(y + J.GAP, z)
    rel = np.vstack([x, y + J.GAP, z])
    tl = d @ rel
    r_leg = np.linalg.norm(rel - np.outer(d, tl), axis=0)
    tolr = 0.12
    arm_c = bf[(np.abs(r_arm - J.TUBE_R) < tolr) & (x > p['ARM_X'][0] - 0.1) & (x < p['ARM_X'][1] + 0.1) & (y > -0.01)]
    leg_c = bf[(np.abs(r_leg - J.TUBE_R) < tolr) & (tl > t_top) & (tl < t_end + 0.1) & (r_arm > J.TUBE_R + 0.3)]
    wsh = []
    for (bx, bz) in bl:
        rr = np.hypot(x - bx, z - bz)
        wsh.append(bf[(np.abs(y - p['H_BOSS']) < 0.05) & (rr > J.HOLE / 2) & (rr < J.WASHER_R + 0.05)])

    comp = np.zeros(N, int)
    for k in range(3):
        comp[ib.nodal_dofs[k]] = k
        if ib.edge_dofs.size:
            comp[ib.edge_dofs[k]] = k
    X = ib.doflocs

    def dofs_of(facets):
        return np.unique(ib.get_dofs(facets=facets).all())

    def traction(facets, fun):
        fb = fe.FacetBasis(m, e, facets=facets, intorder=4)

        @fe.LinearForm
        def L(v, w):
            tv = fun(w.x)
            return tv[0] * v[0] + tv[1] * v[1] + tv[2] * v[2]
        return L.assemble(fb)

    def area(facets, fun=lambda X: np.ones_like(X[0])):
        fb = fe.FacetBasis(m, fe.ElementTetP1(), facets=facets, intorder=4)

        @fe.Functional
        def A(w):
            return fun(w.x)
        return float(A.assemble(fb))

    def solver(held):
        free = np.setdiff1d(np.arange(N), held)
        Kc = K[free][:, free].tocsr()
        B = np.zeros((N, 6))
        for k in range(3):
            B[comp == k, k] = 1.0
        x_, y_, z_ = X
        B[comp == 0, 3] = -y_[comp == 0]; B[comp == 1, 3] = x_[comp == 1]
        B[comp == 1, 4] = -z_[comp == 1]; B[comp == 2, 4] = y_[comp == 2]
        B[comp == 2, 5] = x_[comp == 2]; B[comp == 0, 5] = -z_[comp == 0]
        ml = pyamg.smoothed_aggregation_solver(Kc, B=B[free], max_coarse=500)

        def solve(f):
            u = np.zeros(N)
            u[free] = ml.solve(f[free], tol=1e-9, accel='cg', maxiter=600)
            return u
        return solve

    def stress(u):
        from skfem.helpers import sym_grad, trace, eye
        ub = ib.interpolate(u)
        eps = sym_grad(ub); tr = trace(eps)
        s = 2 * mu * eps + lam * eye(tr, 3)
        sdev = s - trace(s) / 3 * eye(np.ones_like(tr), 3)
        vm = np.sqrt(1.5 * np.einsum('ij...,ij...->...', sdev, sdev)).ravel()
        syy = s[1, 1].ravel()                  # across the printed layers
        return vm, syy

    cen = m.p[:, m.t].mean(axis=1)
    rel_c = np.vstack([cen[0], cen[1] + J.GAP, cen[2]])
    tl_c = d @ rel_c
    body = (np.hypot(cen[1] + J.GAP, cen[2]) > J.TUBE_R + 0.8) & \
           ((np.linalg.norm(rel_c - np.outer(d, tl_c), axis=0) > J.TUBE_R + 0.8) | (tl_c < 0))
    ne = m.t.shape[1]
    away = body.copy()                   # also > 1.5 mm outside every washer seat
    off_wsh = np.ones(cen.shape[1], bool)
    for (bx, bz) in bl:
        off_wsh &= np.hypot(cen[0] - bx, cen[2] - bz) > J.WASHER_R + 1.5
    away &= off_wsh
    shell = (cen[1] > p['H_FL'] + 0.05) & off_wsh & (np.hypot(cen[1] + J.GAP, cen[2]) > J.TUBE_R + 0.3) & \
            ((np.linalg.norm(rel_c - np.outer(d, tl_c), axis=0) > J.TUBE_R + 0.3) | (tl_c < 0))

    def summ(vm, syy):
        vme = vm.reshape(ne, -1); sye = syy.reshape(ne, -1)
        vb = vme[body].ravel(); sb = sye[body].ravel()
        emax = vme.max(axis=1)

        def hot(score, n=4):
            spots = []
            for i in np.argsort(score)[::-1]:
                c = np.round(cen[:, i], 0).astype(int).tolist()
                if all(np.abs(np.array(c) - np.array(q[0])).max() > 3 for q in spots):
                    spots.append([c, round(float(emax[i]), 1)])
                if len(spots) == n:
                    break
            return spots
        spots = hot(np.where(body, emax, 0))
        return dict(vm_p995=round(float(np.percentile(vm, 99.5)), 2), vm_max=round(float(vm.max()), 1),
                    body_vm_p995=round(float(np.percentile(vb, 99.5)), 2), body_vm_p999=round(float(np.percentile(vb, 99.9)), 2),
                    body_layer_tension_p995=round(float(np.percentile(sb, 99.5)), 2), body_hot_xyz=spots,
                    away_vm_p995=round(float(np.percentile(vme[away].ravel(), 99.5)), 2),
                    away_vm_max=round(float(vme[away].max()), 1),
                    away_layer_tension_p995=round(float(np.percentile(sye[away].ravel(), 99.5)), 2),
                    shell_vm_p995=round(float(np.percentile(vme[shell].ravel(), 99.5)), 2),
                    shell_layer_tension_p995=round(float(np.percentile(sye[shell].ravel(), 99.5)), 2),
                    shell_hot_xyz=hot(np.where(shell, emax, 0)))

    out = dict(params={k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()},
               volume_cm3_half=round(vol / 1000, 3), mass_g_pair=round(2 * vol * J.DENS, 2),
               tets=int(m.t.shape[1]), dofs=int(N),
               facets=dict(arm=int(len(arm_c)), leg=int(len(leg_c)), washers=[int(len(w)) for w in wsh]))

    # ---- preload, with compression-only contact on both bores (penalty springs, active set per facet):
    # the tube can push the half but not pull it. Tangential springs on touching facets = no slip.
    def tpos(X):
        return d[0] * X[0] + d[1] * (X[1] + J.GAP) + d[2] * X[2]

    f = np.zeros(N)
    for w in wsh:
        A = area(w)
        f += traction(w, lambda X, A=A: np.array([0 * X[0], -PRELOAD / A + 0 * X[0], 0 * X[0]]))

    # Bores held where they touch the tube (bonded: the tube is rigid and the bolts keep the halves on it).
    # The bonded edge where a bore meets the split face is a contact singularity: PETG creeps a few
    # hundredths there and the gap takes it. "body" stats leave out a 0.8 mm skin on the bores.
    held = dofs_of(np.concatenate([arm_c, leg_c]))
    solve = solver(held)
    u_pre = solve(f)
    vm, syy = stress(u_pre)
    out['preload'] = summ(vm, syy)
    R = K @ u_pre - f
    da, dl = dofs_of(arm_c), dofs_of(leg_c)
    Fy_arm = float(np.sum(R[da][comp[da] == 1])); Fy_leg = float(np.sum(R[dl][comp[dl] == 1]))
    # grip: the tube pushes each half mostly along y (flat roof on the apex + the flanks), so the
    # normal force per half is at least its bolt share
    T_slip = MU * 2 * Fy_arm * J.TUBE_R / 1000
    out['grip'] = dict(bolt_share_arm_leg_N=[round(Fy_arm, 0), round(Fy_leg, 0)],
                       turn_on_arm_Nm_min=round(T_slip, 2),
                       side_force_at_foot_to_turn_N_min=round(T_slip * 1000 / LEG_L, 1),
                       leg_pull_out_N_min=round(MU * 2 * Fy_leg, 0),
                       leg_turn_in_socket_Nm_min=round(MU * 2 * Fy_leg * J.TUBE_R / 1000, 2), mu=MU)
    print(json.dumps(dict(preload=out['preload'], grip=out['grip'])), flush=True)

    # ---- landing (arm held; bolts keep the half on the tube)
    held = dofs_of(arm_c)
    solve = solver(held)
    a = np.radians(J.SPLAY)
    M = F_FOOT * LEG_L * np.sin(a) / 2            # N mm per half (foot horizontal offset x force)
    Fe = F_FOOT * np.sin(a) / 2                   # N per half across the leg
    A0 = area(leg_c); A1 = area(leg_c, lambda X: tpos(X)); tm = A1 / A0
    A2 = area(leg_c, lambda X: (tpos(X) - tm) ** 2)
    res = {}
    for sgn in (1, -1):
        fl = traction(leg_c, lambda X, sgn=sgn: ev.reshape((3,) + (1,) * (X.ndim - 1)) * (Fe / A0 + sgn * M / A2 * (tpos(X) - tm)))
        u = solve(fl)
        vm, syy = stress(u)
        vmc, syc = stress(u + u_pre)
        # socket tilt: in-plane (e) displacement of the leg bore nodes, fitted linear in t
        nn = np.unique(m.facets[:, leg_c])
        ue = u[ib.nodal_dofs[0][nn]] * ev[0] + u[ib.nodal_dofs[2][nn]] * ev[2]
        b1, b0 = np.polyfit(tpos(m.p[:, nn]), ue, 1)
        foot = b0 + b1 * (t_top + LEG_L)
        res['sign%+d' % sgn] = dict(alone=summ(vm, syy), with_preload=summ(vmc, syc),
                                    socket_tilt_deg=round(float(np.degrees(b1)), 3), foot_moves_mm=round(float(foot), 2),
                                    foot_moves_mm_TPU=round(float(foot) * E / E_TPU, 1))
    out['landing'] = dict(moment_Nm_per_half=round(M / 1000, 2), shear_N_per_half=round(Fe, 1), **res)

    # ---- lateral: F_SIDE at the foot (was capped by the slip torque, 1.5 * T_slip / LEG_L, before the arm screw)
    F_lat = F_SIDE
    lever = LEG_L - t_top                       # from the socket top to the foot
    held = dofs_of(np.concatenate(wsh))
    solve = solver(held)
    lat = {}
    for name, (ta, tb, Fn) in dict(
            socket_end=(t_end - p['SOCKET'] / 3, t_end, F_lat * lever / (p['SOCKET'] * 2 / 3) + F_lat),
            by_arm=(t_top, t_top + p['SOCKET'] / 3, F_lat * lever / (p['SOCKET'] * 2 / 3))).items():
        sel = lambda X, ta=ta, tb=tb: ((tpos(X) >= ta) & (tpos(X) <= tb)).astype(float)
        As = area(leg_c, sel)
        fl = traction(leg_c, lambda X, sel=sel, As=As, Fn=Fn: np.array([0 * X[0], Fn / As * sel(X), 0 * X[0]]))
        u = solve(fl)
        vm, syy = stress(u)
        lat[name] = dict(force_N=round(Fn, 0), **summ(vm, syy),
                         max_open_mm=round(float(np.abs(u[comp == 1]).max()), 3))
    out['lateral'] = dict(foot_side_force_N=round(F_lat, 1), **lat)
    out['seconds'] = round(time.time() - t0, 1)
    return out


def main():
    if '--sweep' in sys.argv:
        rows = []
        base = dict(J.P)
        variants = [json.loads(v) for v in os.environ['LJ_VARIANTS'].split(';')] if os.environ.get('LJ_VARIANTS') else \
            [dict(), dict(H_FL=0.0), dict(W=1.6), dict(H_FL=4.0), dict(R_FL=14.0), dict(W=1.6, H_FL=4.0)]
        out_f = os.path.join(RES, os.environ.get('LJ_SWEEP_OUT', 'leg_joint_sweep.json'))
        for i, v in enumerate(variants):
            p = dict(base); p.update(v)
            J.PAD = p.pop('PAD', J.PAD)          # stop wall under the arm (module-level in leg_joint.py)
            r = evaluate(p, 'v%d' % i)
            r['pad'] = J.PAD
            r['mass_g_pair_PETG'] = round(2 * r['volume_cm3_half'] * 1000 * J.PETG, 2)
            r['variant'] = v
            rows.append(r)
            print('ROW', json.dumps(dict(variant=v, mass=r['mass_g_pair_PETG'], pre=r['preload']['body_vm_p995'],
                  land=[r['landing'][k]['alone']['body_vm_p995'] for k in ('sign+1', 'sign-1')],
                  tilt=[r['landing'][k]['socket_tilt_deg'] for k in ('sign+1', 'sign-1')],
                  lat=[r['lateral'][k]['body_vm_p995'] for k in ('socket_end', 'by_arm')],
                  shell=dict(pre=r['preload']['shell_vm_p995'], land=r['landing']['sign+1']['alone']['shell_vm_p995'],
                             side=[r['lateral'][k]['shell_vm_p995'] for k in ('socket_end', 'by_arm')],
                             side_layer=[r['lateral'][k]['shell_layer_tension_p995'] for k in ('socket_end', 'by_arm')]))), flush=True)
            json.dump(rows, open(out_f, 'w'), indent=1)
    else:
        r = evaluate(dict(J.P))
        json.dump(r, open(os.path.join(RES, 'leg_joint_fea.json' if J.MATERIAL == 'PETG' else 'leg_joint_fea_tpu.json'), 'w'), indent=1)
        print(json.dumps(r, indent=1))


if __name__ == '__main__':
    main()
