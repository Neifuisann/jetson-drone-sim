"""Topology optimisation of the clamp half (torch: Kaggle GPU, or this CPU on a coarse grid).

Usage: python3 topo_gpu.py <problem.npz> --vol 6 8 --iters 170 --out <dir> [--rmin 1.2]
Reads the problem top_clamp.py writes; per target volume (cm3 of the whole half, kept parts
included) writes <out>/topo_<vol>.npz (printed density xi on the clamp voxels + history).

Method (SIMP, compliance at fixed volume, weighted over the load cases in the problem file):
  density filter (cone, radius --rmin mm: members come out >= ~2 x rmin thick)
  -> Heaviside projection (beta 1 -> 16) -> Langelaar's AM filter (2017): each voxel must stand
  on the voxel below or one of that voxel's 4 neighbours = no overhang steeper than 45 deg when
  printed plate face down, so no supports. Sensitivities through the filters by autograd.
FE: matrix-free hex8 (voxel stiffness times E per voxel), the carbon plate and the PETG half in
one grid. PCG with geometric multigrid: coarse grids by 2x2x2 averaging of the voxel stiffness,
damped Jacobi smoothing (3+3, step from a power iteration), dense Cholesky on the coarsest grid. float64 throughout (the AM
filter's p-norm with p 40 underflows in float32).
"""
import argparse, json, os, time, itertools
import numpy as np
import torch
import torch.nn.functional as F

E0, NU = 2000.0, 0.38
E_CF, NU_CF = 50000.0, 0.30
EMIN = 1e-4 * E0
PEN = 3.0
P_AM, XI0, EPS_AM = 40.0, 0.5, 1e-4
Q_AM = P_AM + np.log(5) / np.log(XI0)
NSMOOTH = 3
DT = torch.float64
FE_DT = torch.float64      # --fe32: FE solve in float32 (T4 float64 is ~1/32 of float32)
TOL = 1e-6


def ke_brick(a, b, c, nu):
    lam = nu / ((1 + nu) * (1 - 2 * nu)); mu = 1 / (2 * (1 + nu))
    C = np.zeros((6, 6)); C[:3, :3] = lam; C[range(3), range(3)] += 2 * mu; C[range(3, 6), range(3, 6)] = mu
    sgn = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float)
    K = np.zeros((24, 24)); g = 1 / np.sqrt(3)
    for p in itertools.product((-g, g), repeat=3):
        B = np.zeros((6, 24))
        for n in range(8):
            f = 1 + sgn[n] * p
            x, y, z = sgn[n] * np.array([f[1] * f[2], f[0] * f[2], f[0] * f[1]]) / 8 * np.array([2 / a, 2 / b, 2 / c])
            B[:, 3 * n:3 * n + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
        K += B.T @ C @ B * (a * b * c / 8)
    return K


_EDOF = {}


def grid_edof(nk, ny, nx, dev):
    key = (nk, ny, nx)
    if key not in _EDOF:
        k, j, i = torch.meshgrid(torch.arange(nk, device=dev), torch.arange(ny, device=dev), torch.arange(nx, device=dev), indexing='ij')
        n0 = (i + (nx + 1) * (j + (ny + 1) * k)).reshape(-1)
        off = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
        nodes = torch.stack([n0 + a + (nx + 1) * (b + (ny + 1) * c) for a, b, c in off], 1)
        _EDOF[key] = (3 * nodes[:, :, None] + torch.arange(3, device=dev)).reshape(-1, 24)
    return _EDOF[key]


class Level:
    """One grid: groups = [(first element, last element, KE, E per element)], free = 1 per free dof."""
    def __init__(self, dims, groups, fixed_nodes, dev):
        self.dims = dims; nk, ny, nx = dims
        self.nodes = (nk + 1, ny + 1, nx + 1)
        self.edof = grid_edof(nk, ny, nx, dev)
        self.groups = groups
        self.fixed_nodes = fixed_nodes                     # float (nk+1, ny+1, nx+1)
        self.free = (1 - fixed_nodes).reshape(-1).repeat_interleave(3)
        fdt = groups[0][2].dtype
        d = torch.zeros(self.free.numel(), dtype=fdt, device=dev)
        for s, e, KE, E in groups:
            d.index_add_(0, self.edof[s:e].reshape(-1), (E[:, None] * torch.diagonal(KE)[None, :]).reshape(-1))
        self.dinv = torch.where(self.free > 0, 1 / d, torch.ones_like(d))
        self.chol = None
        # damped Jacobi step 4/(3 lambda_max(D^-1 A)); lambda_max is 4-6 here, so a fixed 0.6
        # diverged. Power iteration, 12 steps, +10 % margin.
        v = torch.rand(d.numel(), dtype=fdt, device=dev, generator=torch.Generator(device=dev).manual_seed(0)) * self.free
        lam = 1.0
        for _ in range(12):
            w = self.dinv * self.matvec(v) * self.free
            lam = float(torch.linalg.norm(w) / torch.linalg.norm(v)); v = w / torch.linalg.norm(w)
        self.omega = 4 / (3 * 1.1 * lam)

    def matvec(self, u):
        uf = u * self.free
        y = torch.zeros_like(u)
        for s, e, KE, E in self.groups:
            ed = self.edof[s:e]
            y.index_add_(0, ed.reshape(-1), ((uf[ed] @ KE) * E[:, None]).reshape(-1))
        return y * self.free + u * (1 - self.free)

    def factor(self):
        n = self.free.numel(); dev = self.free.device
        K = torch.zeros(n, n, dtype=DT, device=dev)
        for s, e, KE, E in self.groups:
            ed = self.edof[s:e]
            I = ed[:, :, None].expand(-1, 24, 24).reshape(-1); J = ed[:, None, :].expand(-1, 24, 24).reshape(-1)
            K.index_put_((I, J), (E.double()[:, None, None] * KE.double()[None]).reshape(-1), accumulate=True)
        fr = self.free.double()
        K = K * fr[:, None] * fr[None, :] + torch.diag(1 - fr)
        self.chol = torch.linalg.cholesky(K)


def prolong(uc, nc, nf):
    v = uc.view(*nc, 3).permute(3, 0, 1, 2)[None]
    v = F.interpolate(v, size=nf, mode='trilinear', align_corners=True)
    return v[0].permute(1, 2, 3, 0).reshape(-1)


_RK = {}


def restrict(uf, nf):
    key = (uf.device, uf.dtype)
    if key not in _RK:
        w1 = torch.tensor([0.5, 1.0, 0.5], dtype=uf.dtype, device=uf.device)
        _RK[key] = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).expand(3, 1, 3, 3, 3).contiguous()
    v = uf.view(*nf, 3).permute(3, 0, 1, 2)[None]
    v = F.conv3d(v, _RK[key], stride=2, padding=1, groups=3)
    return v[0].permute(1, 2, 3, 0).reshape(-1)


class Hierarchy:
    def __init__(self, P, plate_E, Ec, fixed_nodes, dev):
        nk, ny, nx = P['NK'], P['NY'], P['NX']
        nelp = P['NZP'] * ny * nx
        plate_E, Ec, fixed_nodes = plate_E.to(FE_DT), Ec.to(FE_DT), fixed_nodes.to(FE_DT)
        groups = [(0, nelp, P['KEp'].to(FE_DT), plate_E), (nelp, nk * ny * nx, P['KEc'].to(FE_DT), Ec)]
        self.levels = [Level((nk, ny, nx), groups, fixed_nodes, dev)]
        E = torch.cat([plate_E, Ec]); fx = fixed_nodes; dims = (nk, ny, nx); h = P['h_avg']; lvl = 0
        while all(d % 2 == 0 for d in dims) and 3 * np.prod([d + 1 for d in dims]) > 3500:
            lvl += 1
            E = F.avg_pool3d(E.view(1, 1, *dims), 2).reshape(-1)
            fx = F.max_pool3d(fx[None, None], 3, stride=2, padding=1)[0, 0]
            dims = tuple(d // 2 for d in dims)
            KE = torch.tensor(ke_brick(*(hh * 2 ** lvl for hh in h), NU), dtype=FE_DT, device=dev)
            self.levels.append(Level(dims, [(0, int(np.prod(dims)), KE, E)], fx, dev))
        self.levels[-1].factor()

    def vcycle(self, l, r):
        L = self.levels[l]
        if l == len(self.levels) - 1:
            return torch.cholesky_solve(r.double()[:, None], L.chol)[:, 0].to(r.dtype)
        x = L.omega * L.dinv * r
        for _ in range(NSMOOTH - 1):
            x = x + L.omega * L.dinv * (r - L.matvec(x))
        C = self.levels[l + 1]
        rc = restrict((r - L.matvec(x)) * L.free, L.nodes) * C.free
        x = x + prolong(self.vcycle(l + 1, rc), C.nodes, L.nodes) * L.free
        for _ in range(NSMOOTH):
            x = x + L.omega * L.dinv * (r - L.matvec(x))
        return x

    def solve(self, b, x0, tol=None, maxit=400):
        tol = TOL if tol is None else tol
        A = self.levels[0]
        b = b.to(FE_DT) * A.free
        x = x0.to(FE_DT).clone(); r = b - A.matvec(x); z = self.vcycle(0, r); p = z.clone(); rz = torch.dot(r, z)
        bn = torch.linalg.norm(b); it = 0
        for it in range(1, maxit + 1):
            Ap = A.matvec(p); alpha = rz / torch.dot(p, Ap)
            x += alpha * p; r -= alpha * Ap
            if torch.linalg.norm(r) <= tol * bn:
                break
            z = self.vcycle(0, r); rz2 = torch.dot(r, z); p = z + (rz2 / rz) * p; rz = rz2
        return x, it


class Filters:
    def __init__(self, P, rmin, dev):
        dx, dy, dz = P['h'][:3]
        n = [int(np.ceil(rmin / d)) for d in (dz, dy, dx)]
        k, j, i = np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing='ij')
        w = np.clip(rmin - np.sqrt((i * dx) ** 2 + (j * dy) ** 2 + (k * dz) ** 2), 0, None)
        self.K = torch.tensor(w, dtype=DT, device=dev)[None, None]; self.pad = n
        self.Hs = self.conv(torch.ones(P['void'].shape, dtype=DT, device=dev))
        self.void, self.solid = P['void'], P['solid']
        self.cross = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=DT, device=dev)[None, None]

    def conv(self, x):
        return F.conv3d(x[None, None], self.K, padding=tuple(self.pad))[0, 0]

    def __call__(self, x, beta, eta=0.5):
        xf = self.conv(x) / self.Hs
        den = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
        xh = (np.tanh(beta * eta) + torch.tanh(beta * (xf - eta))) / den
        xh = torch.where(self.void, torch.zeros_like(xh), torch.where(self.solid, torch.ones_like(xh), xh))
        layers = [xh[0]]
        for k in range(1, xh.shape[0]):
            T = F.conv2d((torch.clamp(layers[-1], min=1e-4) ** P_AM)[None, None], self.cross, padding=1)[0, 0]
            S = T ** (1 / Q_AM)
            d = xh[k] - S
            layers.append(0.5 * (xh[k] + S - torch.sqrt(d * d + EPS_AM) + np.sqrt(EPS_AM)))
        return torch.stack(layers)


def load_problem(path, dev):
    z = np.load(path)
    NX, NY, NZP, NZ = [int(v) for v in z['dims']]
    dx, dy, dz, dzp = [float(v) for v in z['h']]
    P = dict(NX=NX, NY=NY, NZP=NZP, NZ=NZ, NK=NZP + NZ, h=(dx, dy, dz, dzp),
             h_avg=(dx, dy, (NZP * dzp + NZ * dz) / (NZP + NZ)), vox=dx * dy * dz,
             void=torch.tensor(z['void'], device=dev), solid=torch.tensor(z['solid'], device=dev))
    P['KEc'] = torch.tensor(ke_brick(dx, dy, dz, NU), dtype=DT, device=dev)
    P['KEp'] = torch.tensor(ke_brick(dx, dy, dzp, NU_CF), dtype=DT, device=dev)
    nn_ = (NZP + NZ + 1) * (NY + 1) * (NX + 1)
    for cfg in ('bot', 'top'):
        P['plateE_' + cfg] = torch.tensor(np.where(z['plate_' + cfg], E_CF, EMIN).reshape(-1), dtype=DT, device=dev)
        fx = np.zeros(nn_); fx[z['fixed_' + cfg]] = 1
        P['fixed_' + cfg] = torch.tensor(fx.reshape(NZP + NZ + 1, NY + 1, NX + 1), dtype=DT, device=dev)
    P['cases'] = []
    for c in json.loads(str(z['cases'])):
        f = np.zeros(3 * nn_); f[z[f"f_{c['name']}_i"]] = z[f"f_{c['name']}_v"]
        P['cases'].append(dict(c, f=torch.tensor(f, dtype=DT, device=dev)))
    P['meta'] = json.loads(str(z['meta']))
    return P


def optimise(P, v_cm3, n_it, rmin, dev, out, log=print):
    flt = Filters(P, rmin, dev)
    design = ~P['void'] & ~P['solid']
    nelp = P['NZP'] * P['NY'] * P['NX']
    edof_c = grid_edof(P['NK'], P['NY'], P['NX'], dev)[nelp:]
    Vt = v_cm3 * 1000.0; vox = P['vox']
    x = torch.zeros(P['void'].shape, dtype=DT, device=dev); x[P['solid']] = 1
    vs = float(P['solid'].sum()) * vox
    x[design] = float(np.clip((Vt - vs) / (float(design.sum()) * vox), 0.05, 1.0))
    log(f'target {v_cm3} cm3: kept solid {vs / 1000:.2f} cm3, design voxels {int(design.sum())}, start density {float(x[design][0]):.3f}')
    us = {c['name']: torch.zeros_like(c['f']) for c in P['cases']}; c0 = {}; hist = []; beta = 1.0
    for it in range(n_it):
        t0 = time.time()
        if it >= 50 and (it - 50) % 20 == 0 and beta < 16:
            beta *= 2
        xv = x.clone().requires_grad_(True)
        xi = flt(xv, beta)
        xe = xi.detach().reshape(-1)
        Ec = EMIN + xe ** PEN * (E0 - EMIN)
        H = {cfg: Hierarchy(P, P['plateE_' + cfg], Ec, P['fixed_' + cfg], dev) for cfg in ('bot', 'top')}
        obj = 0.0; dc = torch.zeros_like(xe); comp = {}; its = []
        for c in P['cases']:
            u, n = H[c['cfg']].solve(c['f'], us[c['name']])
            us[c['name']] = u; its.append(n)
            cval = float(torch.dot(c['f'], u.double()))
            c0.setdefault(c['name'], cval)
            w = c['w'] / c0[c['name']]
            obj += w * cval; comp[c['name']] = cval
            ue = u.double()[edof_c]
            dc -= w * PEN * xe ** (PEN - 1) * (E0 - EMIN) * ((ue @ P['KEc']) * ue).sum(1)
        gc, = torch.autograd.grad(xi, xv, grad_outputs=dc.view_as(xi), retain_graph=True)
        gv, = torch.autograd.grad(xi, xv, grad_outputs=torch.full_like(xi, vox))
        move = 0.1 if beta < 8 else 0.05
        gcp = torch.clamp(-gc, min=1e-14)[design]; gvp = torch.clamp(gv, min=1e-14)[design]
        xd = x[design]; lo = torch.clamp(xd - move, min=0); hi = torch.clamp(xd + move, max=1)
        l1, l2 = 1e-12, 1e12
        with torch.no_grad():
            while l2 / l1 > 1 + 1e-5:
                lm = np.sqrt(l1 * l2)
                xn = x.clone(); xn[design] = torch.minimum(torch.maximum(xd * torch.sqrt(gcp / (lm * gvp)), lo), hi)
                if float(flt(xn, beta).sum()) * vox > Vt:
                    l1 = lm
                else:
                    l2 = lm
        change = float((xn - x).abs().max()); x = xn
        xid = xi.detach()[design]
        grey = float((4 * xid * (1 - xid)).mean())
        vol = float(xi.detach().sum()) * vox / 1000
        hist.append(dict(it=it, beta=beta, obj=obj, vol=vol, grey=grey, change=change, cg=its, **comp))
        log(f'it {it:3d} beta {beta:4.0f} obj {obj:.4f} vol {vol:5.2f} cm3 grey {grey:.3f} change {change:.3f} '
            f'cg {its} {time.time() - t0:.1f} s')
        if (it + 1) % 20 == 0 or it == n_it - 1:
            with torch.no_grad():
                xi_out = flt(x, beta).cpu().numpy().astype(np.float32)
            np.savez_compressed(os.path.join(out, f'topo_{v_cm3:g}.npz'), xi=xi_out, x=x.cpu().numpy().astype(np.float32),
                                hist=json.dumps(hist), c0=json.dumps(c0), rmin=rmin, beta=beta)
    return hist


def b_centre(a, b, c):
    sgn = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float)
    B = np.zeros((6, 24))
    for n in range(8):
        x, y, z = sgn[n] / 4 / np.array([a, b, c])
        B[:, 3 * n:3 * n + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
    return B


def c_mat(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu)); mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6)); C[:3, :3] = lam; C[range(3), range(3)] += 2 * mu; C[range(3, 6), range(3, 6)] = mu
    return C


def stress_report(P, xi, dev, extra_preload=None, log=print):
    """Solve every load case on the thresholded design (xi > 0.5 = PETG, else void) with the
    plate in the model; von Mises in the clamp and in the carbon at the voxel centres
    (stair-step corners inflate the max: the 99.5th percentile is the number to read)."""
    xi = torch.as_tensor(xi, dtype=DT, device=dev)
    solid = (xi > 0.5).reshape(-1)
    Ec = torch.where(solid, torch.tensor(E0, dtype=DT, device=dev), torch.tensor(EMIN, dtype=DT, device=dev))
    nelp = P['NZP'] * P['NY'] * P['NX']
    edof = grid_edof(P['NK'], P['NY'], P['NX'], dev)
    dx, dy, dz, dzp = P['h']
    Sc = torch.tensor(c_mat(1.0, NU) @ b_centre(dx, dy, dz), dtype=DT, device=dev)       # stress per unit E
    Sp = torch.tensor(c_mat(E_CF, NU_CF) @ b_centre(dx, dy, dzp), dtype=DT, device=dev)

    def vm(s):
        return torch.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2)
                          + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
    out = {}
    by = {c['name']: c for c in P['cases']}
    cases = [c for c in P['cases'] if not c['name'].startswith('pre_')]
    for half, cfg in (('lower', 'bot'), ('upper', 'top')):      # what the part feels in flight
        if f'pre_{half}' in by:
            cases.insert(0, dict(name=f'{half}_preload+flight', cfg=cfg, f=by[f'pre_{half}']['f'] + by[f'flight_{half}']['f']))
    if extra_preload and 'pre_lower' in by:
        cases.append(dict(name='lower_preload_x2', cfg='bot', f=2 * by['pre_lower']['f']))
    for c in cases:
        H = Hierarchy(P, P['plateE_' + c['cfg']], Ec, P['fixed_' + c['cfg']], dev)
        u, n = H.solve(c['f'], torch.zeros_like(c['f']), maxit=800)
        ue = u.double()[edof]
        sc = (ue[nelp:] @ Sc.T) * E0
        vc = vm(sc)[solid]
        carbon = P['plateE_' + c['cfg']] > 1000
        sp_ = (ue[:nelp] @ Sp.T)[carbon]
        vp = vm(sp_)
        q = lambda v, p: float(torch.quantile(v, p)) if v.numel() < 16_000_000 else float(v.max())
        uz = float(u.double()[2::3].abs().max())
        fd = c['f'].double(); ud = u.double(); w = fd.abs() > 0
        g_mean = float(torch.dot(fd, ud) / fd.abs().sum())                 # load-weighted groove deflection
        g_worst = float((ud[w] * torch.sign(fd[w])).max())
        out[c['name']] = dict(clamp_vm_max=round(float(vc.max()), 2), clamp_vm_995=round(q(vc, 0.995), 2),
                              plate_vm_max=round(float(vp.max()), 1), plate_vm_995=round(q(vp, 0.995), 1),
                              uz_max_mm=round(uz, 4), groove_mean_um=round(1000 * g_mean, 2),
                              groove_worst_um=round(1000 * g_worst, 1), cg=n)
        log(f'  {c["name"]:20s} clamp vM 99.5 % {q(vc, 0.995):5.2f} MPa (max {vc.max():5.1f}) | plate 99.5 % '
            f'{q(vp, 0.995):5.1f} MPa | groove mean {1000 * g_mean:6.2f} um, worst {1000 * g_worst:6.1f} um')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('problem')
    ap.add_argument('--vol', type=float, nargs='+', default=[])
    ap.add_argument('--iters', type=int, default=170)
    ap.add_argument('--rmin', type=float, default=1.2)
    ap.add_argument('--out', default='.')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--report', nargs='*', help='only report stresses of these topo_<vol>.npz results')
    ap.add_argument('--fe32', action='store_true', help='FE solve in float32 (filters stay float64)')
    ap.add_argument('--tol', type=float, default=1e-6, help='PCG relative residual')
    ap.add_argument('--bench', action='store_true', help='3 iterations in float64, then 3 in float32: timing only')
    a = ap.parse_args()
    TOL = a.tol
    if a.fe32:
        FE_DT = torch.float32
    if a.bench:
        dev = torch.device(a.device); P = load_problem(a.problem, dev)
        print('device', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '', flush=True)
        for fdt in (torch.float64, torch.float32):
            FE_DT = fdt; print('FE dtype', fdt, 'tol', TOL, flush=True)
            optimise(P, 8.0, 3, a.rmin, dev, a.out)
        raise SystemExit
    if a.report is not None:
        dev = torch.device(a.device); P = load_problem(a.problem, dev); rep = {}
        for r in a.report:
            print(r, flush=True)
            rep[os.path.basename(r)] = stress_report(P, np.load(r)['xi'], dev, extra_preload=True)
        json.dump(rep, open(os.path.join(a.out, 'stress_report.json'), 'w'), indent=1)
        raise SystemExit
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    print('device', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '', flush=True)
    P = load_problem(a.problem, dev)
    logf = open(os.path.join(a.out, 'topo.log'), 'a')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    summary = {}
    for v in a.vol:
        t0 = time.time()
        h = optimise(P, v, a.iters, a.rmin, dev, a.out, log)
        summary[f'{v:g}'] = dict(final=h[-1], minutes=(time.time() - t0) / 60)
        log(f'== {v} cm3 done in {(time.time() - t0) / 60:.1f} min')
    json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
