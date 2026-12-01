"""Clamp half designed from its loads: the problem for 3D topology optimisation (SIMP).

Usage: python3 top_clamp.py [--res 0.5] [--out results/topo_problem_0.5.npz]
Writes the voxel problem (masks, plate under the half, held nodes, load vectors). topo_gpu.py
solves it (torch; Kaggle GPU or this CPU on a coarse grid), build_topo.py turns the result into
a printable STL.

Design space: the v2 clamp envelope (block 69.3 x 38.5 x 12.15 mm + collar R 12.3).
Voxels: --res 0.5 -> 136 x 80 x (4 plate + 28 clamp) = 348k hex8, 1.1M dofs (grid sizes divide by
8 for the multigrid); --res 2 -> 32 x 20 x (1 + 7) for a quick CPU test.
Kept solid (not designed): a 1.6 mm skin round the tube groove, the tube stop wall, a sleeve of
radius 3.2 mm round each bolt. Kept empty: the tube, the wire hole, the bolt holes.
The plate under the half is in the model (2 mm carbon, E 50 GPa, with its real cutouts and holes)
and is held only under the bolt washers. So the optimiser has to carry the tube load to the bolts
itself; it cannot lean on a plate that is rigid everywhere.
Load cases (part A; the same part is the lower half on the bottom plate and, flipped, the upper
half on the top plate; B is its mirror image):
  pre_lower     bottom plate, bolt preload 4 x 400 N through the tube                         w 1
  pre_upper     top plate,    the same preload                                                 w 1
  flight_lower  bottom plate, 1.5 x max thrust (24 N), the downward part of the tube load      w 1
  flight_upper  top plate,    24 N, the upward part (peaks at the collar end)                  w 1
  lower_crash   bottom plate, 50 N down on the motor                                            w 0.5
  upper_crash   top plate,    the same crash, the part that lifts into the upper half           w 0.5
  lateral       bottom plate, 15 N sideways on the motor (side knock), half to each half        w 0.5
Preload and arm load are separate cases (each scaled by its own start value): with the preload
added in, the 1600 N preload swamped the arm load and the first run left the collar 10 x softer
than v4. The stress report (topo_gpu.py --report) adds them back together.
The tube load on the groove is a cosine pressure whose size along the groove comes from the arm
beam model (arm_beam.py, Winkler clamp), as in clamp_fea.py.
"""
import os, json, argparse
import numpy as np
import shapely.geometry as sg
from shapely import contains_xy
import design as D
import plates
import arm_beam as A

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
S0 = D.CLAMP_INNER[0][0]; ZC = D.HALF_H + D.CLAMP_GAP; RT = D.TUBE_D / 2
MOTOR_R = 285.0
SKIN, SLEEVE_R, COLLAR_R_ENV = 1.6, 3.2, 12.3
PRELOAD = 400.0                  # N per bolt (~0.25 N m on M3)
WEIGHTS = dict(pre_lower=1.0, pre_upper=1.0, flight_lower=1.0, flight_upper=1.0, lower_crash=0.5, upper_crash=0.5,
               lateral=0.5)
GRIDS = {0.5: (136, 80, 4, 28), 1.0: (72, 40, 2, 14), 2.0: (32, 20, 1, 7)}   # NX, NY, NZP, NZ


class Grid:
    def __init__(self, res):
        self.NX, self.NY, self.NZP, self.NZ = GRIDS[res]
        self.NK = self.NZP + self.NZ
        self.LX = D.COLLAR_END - S0; self.DX = self.LX / self.NX
        self.Y0 = -20.0; self.DY = 40.0 / self.NY
        self.DZ = D.HALF_H / self.NZ; self.DZP = plates.THICK / self.NZP
        self.xn = np.arange(self.NX + 1) * self.DX
        self.yn = self.Y0 + np.arange(self.NY + 1) * self.DY
        self.zn = np.r_[-plates.THICK + np.arange(self.NZP) * self.DZP, np.arange(self.NZ + 1) * self.DZ]
        self.xc = (self.xn[:-1] + self.xn[1:]) / 2; self.yc = (self.yn[:-1] + self.yn[1:]) / 2
        self.zc = (self.zn[:-1] + self.zn[1:]) / 2
        self.NNODE = (self.NX + 1) * (self.NY + 1) * (self.NK + 1)

    def node_xyz(self):
        k, j, i = np.meshgrid(np.arange(self.NK + 1), np.arange(self.NY + 1), np.arange(self.NX + 1), indexing='ij')
        return self.xn[i.ravel()], self.yn[j.ravel()], self.zn[k.ravel()]

    def clamp_nodes(self):
        """(nel_clamp, 8) node ids of the clamp voxels, element order i fastest, then j, then k."""
        k, j, i = np.meshgrid(np.arange(self.NZP, self.NK), np.arange(self.NY), np.arange(self.NX), indexing='ij')
        n0 = (i + (self.NX + 1) * (j + (self.NY + 1) * k)).ravel()
        off = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
        return np.stack([n0 + a + (self.NX + 1) * (b + (self.NY + 1) * c) for a, b, c in off], 1)

    def centres(self):
        return np.meshgrid(self.zc[self.NZP:], self.yc, self.xc, indexing='ij')   # Z, Y, X  (NZ, NY, NX)


def bolt_xy():
    return [(b['s'] - S0, b['l']) for b in D.BOLTS]


def clamp_masks(g):
    """Boolean (NZ, NY, NX) masks on the clamp voxel centres: void, solid (kept)."""
    Z, Y, X = g.centres()
    w = lambda s: D.HALF_W_IN + (D.HALF_W_OUT - D.HALF_W_IN) * (s - S0) / (D.BLOCK_END - S0)
    (s_a, _), (s_b, _) = D.CLAMP_INNER
    poly = sg.Polygon([(s_a - S0, -w(s_a)), (D.BLOCK_END - S0, -D.HALF_W_OUT), (D.BLOCK_END - S0, D.HALF_W_OUT), (s_b - S0, w(s_b))])
    r = np.hypot(Y, Z - ZC)
    env = contains_xy(poly, X, Y) | ((X >= D.BLOCK_END - S0 - 1) & ((r <= COLLAR_R_ENV) | (np.abs(Y) <= D.COLLAR_FLAT_HW)))
    xs = D.TUBE_STOP - S0
    void = ~env | ((X >= xs) & (r < RT)) | ((X < xs) & (r < D.WIRE_D / 2))
    sleeve = np.zeros_like(void)
    for bx, by in bolt_xy():
        rho = np.hypot(X - bx, Y - by)
        void |= rho < D.DRILL_CLAMP / 2
        sleeve |= rho < SLEEVE_R
    skin = (X >= xs) & (r < RT + SKIN)
    wall = (X >= xs - 2.0) & (X < xs) & (r < RT + SKIN)
    solid = (skin | wall | sleeve) & ~void
    return void, solid


def plate_carbon(g, name):
    P = plates.load(name)
    sol = P['outline'].difference(P['cutouts'])
    for h in P['holes']:
        sol = sol.difference(sg.Point(h['x'], h['y']).buffer(h['d'] / 2))
    for h in D.new_holes_xy():
        if h['new']:
            sol = sol.difference(sg.Point(h['x'], h['y']).buffer(D.DRILL_PLATE / 2))
    Y, X = np.meshgrid(g.yc, g.xc, indexing='ij')
    px, py = D.sl_to_xy(X + S0, Y)
    return np.broadcast_to(contains_xy(sol, px, py), (g.NZP, g.NY, g.NX)).copy()


def washer_nodes(g, name):
    """Nodes on the plate's outer face under the bolt washers (held; the bolt holds the plate there)."""
    x, y, z = g.node_xyz()
    sel = np.zeros(g.NNODE, bool)
    for b, (bx, by) in zip(D.BOLTS, bolt_xy()):
        r_w = 4.5 if (name == 'bot' and not b['new']) else 3.5     # OD 9 washer on the 5.7 mm hole
        sel |= (np.abs(z - g.zn[0]) < 1e-9) & (np.hypot(x - bx, y - by) <= r_w)
    return np.where(sel)[0]


def q_arm(thrust, sgn):
    m = A.model('v2', MOTOR_R / 1000, thrust=thrust, full=True)
    s = m['nodes'] * 1000; q = np.clip(sgn * m['q'] / 1000, 0, None)
    return lambda X: np.interp(X + S0, s, q, left=0, right=0)


def q_pre(X):
    return np.where((X + S0 >= D.TUBE_STOP) & (X + S0 <= D.BLOCK_END), 4 * PRELOAD / (D.BLOCK_END - D.TUBE_STOP), 0.0)


def groove_nodes(g, void, solid):
    """Nodes on the groove surface: shared by a tube voxel and a kept-solid skin voxel."""
    xs = D.TUBE_STOP - S0
    Z, Y, X = g.centres()
    tube = (void & (X >= xs) & (np.hypot(Y, Z - ZC) < RT)).ravel()
    cn = g.clamp_nodes()
    gn = np.intersect1d(np.unique(cn[tube]), np.unique(cn[solid.ravel()]))
    x, _, _ = g.node_xyz()
    return gn[x[gn] >= xs - 1e-9]


def groove_force(g, gn, qfun, mode):
    """Line load q(X) [N/mm] onto the groove nodes as a cosine pressure, per node slice along X.
    mode 'down' (towards the plate), '+y' / '-y' (sideways)."""
    x, y, z = g.node_xyz()
    X, Y, Z = x[gn], y[gn], z[gn]
    r = np.hypot(Y, Z - ZC); ny, nz = Y / r, (Z - ZC) / r
    w = {'down': np.clip(-nz, 0, None), '+y': np.clip(ny, 0, None), '-y': np.clip(-ny, 0, None)}[mode]
    proj = {'down': -nz, '+y': ny, '-y': -ny}[mode]
    f = np.zeros(3 * g.NNODE)
    for xv in np.unique(X):
        sl = np.abs(X - xv) < 1e-9
        dxw = g.DX * (0.5 if (xv < g.DX / 2 or xv > g.LX - g.DX / 2) else 1.0)
        Q = float(qfun(np.array([xv]))[0]) * dxw
        den = (w[sl] * proj[sl]).sum()
        if Q == 0 or den <= 0:
            continue
        idx = gn[sl]
        f[3 * idx + 1] += Q * w[sl] * ny[sl] / den
        f[3 * idx + 2] += Q * w[sl] * nz[sl] / den
    return f


def cases(g, gn):
    pre = groove_force(g, gn, q_pre, 'down')
    qp, qm = q_arm(15.0, 1), q_arm(15.0, -1)
    return [('pre_lower', 'bot', pre), ('pre_upper', 'top', pre),
            ('flight_lower', 'bot', groove_force(g, gn, q_arm(24.0, -1), 'down')),
            ('flight_upper', 'top', groove_force(g, gn, q_arm(24.0, 1), 'down')),
            ('lower_crash', 'bot', groove_force(g, gn, q_arm(-50.0, -1), 'down')),
            ('upper_crash', 'top', groove_force(g, gn, q_arm(-50.0, 1), 'down')),
            ('lateral', 'bot', groove_force(g, gn, lambda X: qp(X) / 2, '+y') + groove_force(g, gn, lambda X: qm(X) / 2, '-y'))]


def write_problem(res, path):
    g = Grid(res)
    void, solid = clamp_masks(g)
    gn = groove_nodes(g, void, solid)
    out = dict(dims=np.array([g.NX, g.NY, g.NZP, g.NZ]), h=np.array([g.DX, g.DY, g.DZ, g.DZP]),
               origin=np.array([0.0, g.Y0, -plates.THICK]),
               void=void, solid=solid, plate_bot=plate_carbon(g, 'bot'), plate_top=plate_carbon(g, 'top'),
               fixed_bot=washer_nodes(g, 'bot'), fixed_top=washer_nodes(g, 'top'))
    names = []
    for nm, cfg, f in cases(g, gn):
        nz = np.nonzero(f)[0]
        out[f'f_{nm}_i'] = nz; out[f'f_{nm}_v'] = f[nz]
        names.append(dict(name=nm, cfg=cfg, w=WEIGHTS[nm]))
        print(f'  {nm:13s} on {cfg}: {np.abs(f[2::3]).sum():7.1f} N down/up, {np.abs(f[1::3]).sum():6.1f} N sideways '
              f'(sum of |f|), {len(nz) // 3} nodes')
    out['cases'] = json.dumps(names)
    out['meta'] = json.dumps(dict(res=res, S0=S0, ZC=ZC, RT=RT, HALF_H=D.HALF_H, skin=SKIN, sleeve_r=SLEEVE_R,
                                  bolts=bolt_xy(), drill=D.DRILL_CLAMP, tube_stop=D.TUBE_STOP - S0, wire_d=D.WIRE_D))
    np.savez_compressed(path, **out)
    print(f'{path}: {g.NX} x {g.NY} x ({g.NZP}+{g.NZ}) voxels, {3 * g.NNODE} dofs; kept solid {solid.sum()}, '
          f'void {void.sum()}, design {(~void & ~solid).sum()}; {(solid.sum() * g.DX * g.DY * g.DZ) / 1000:.2f} cm3 kept')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=float, default=0.5)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    write_problem(a.res, a.out or os.path.join(RES, f'topo_problem_{a.res:g}.npz'))
