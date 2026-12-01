"""Can hex standoffs (brass or aluminium) replace the printed side + middle walls of the cage?

  cd real/frame/t810_quad && python3 layout/standoff_cage.py      # ~10 s -> results/standoff_cage.json

Question (user, 2026-11-27): hang the FR4 tray from the bottom plate on M3 hex standoffs (the brass
"tru dong luc giac" sold everywhere) instead of printing the side walls and the middle wall.

Model: a beam/grillage frame FE, much cheaper than cage_fea.py, so many variants run in seconds.
  * Tray: 2 mm FR4 as a grillage on a 5 mm grid (strips E t^3/12 per width, torsion t^3/6, in-plane
    diagonals for shear), the aluminium angle along the rear edge as a beam.
  * Payload rigid on the tray with its real offsets (Jetson 20.5 mm above the tray on its 4
    grommet points, UPS 22 mm above over its footprint, battery 20.5 mm below over its footprint),
    so the tray rocks as well as sways. Same masses as layout.py.
  * Plates rigid; each standoff is 4 beam elements, fixed in translation at the plate, with a
    rotational spring K_PLATE there (the 2 mm carbon's local bending round a 5 mm hex face, with
    the 25 mm spacer above it); rigid into the tray node (the FR4 grillage gives the tray's own
    local rotation).
  * Printed walls as shear panels: per wall, an in-plane spring (web shear + bending, windows
    removed, times a web efficiency 0.3-1.0), an axial spring and a weak out-of-plane spring,
    spread over its tray bolts.
Frequencies: real eigenmodes (scipy eigsh), each labelled by the direction its payload moves most.
'support' runs make the tray 1000x stiffer, so they measure the walls / standoffs alone.
Grillage check: simply supported 100 mm FR4 square, uniform load: 10 % softer than plate theory.
This model holds the tray only at its bolts; cage_fea.py bonds the wall webs to the tray along their
whole length, so its tray modes come out ~2x higher (175 vs 73 Hz for the same design). Compare
designs within one model, not across them.
Static: 10 g down, 5 g side (x), 5 g fore-aft (y): standoff end forces/moments -> stresses.
"""
import os, sys, json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import layout as L

G = 9810.0                     # mm/s2
Z_PLATE = L.Z_BOT              # -14.5 (standoff top)
Z_TRAYM = L.Z_TRAY_TOP - 1.0   # tray mid-plane -67.5
H_SO = Z_PLATE - Z_TRAYM       # 53 mm column (52 mm standoff + half the tray)

MAT = {'brass': dict(E=97000., nu=0.34, rho=8.47e-9, sy=250.),     # CuZn39Pb3 (C36000-like), yield ~250-350 MPa
       'alu': dict(E=70000., nu=0.33, rho=2.70e-9, sy=150.),       # 6061/2011 hex standoffs, conservative
       'fr4': dict(E=18000., nu=0.14, rho=1.85e-9),
       'petg': dict(E=2000., nu=0.38, rho=1.27e-9)}


def hex_section(af, hole):
    """Area, I (any axis, regular hexagon is isotropic), J, c of a hex bar with a round hole."""
    a = af / np.sqrt(3)                          # side length
    A = 1.5 * np.sqrt(3) * a ** 2 - np.pi * hole ** 2 / 4
    I = 5 * np.sqrt(3) / 16 * a ** 4 - np.pi * hole ** 4 / 64
    J = 0.1154 * af ** 4 - np.pi * hole ** 4 / 32  # torsion constant of a hexagon ~0.1154 s^4
    return A, I, J, a                              # c = corner distance = a


# ---------------------------------------------------------------- FE bits
def beam_k(E, Gm, A, Iy, Iz, J, p0, p1, up=(0, 0, 1.0)):
    v = np.asarray(p1, float) - np.asarray(p0, float); Lb = np.linalg.norm(v); ex = v / Lb
    up = np.asarray(up, float)
    if abs(np.dot(up, ex)) > 0.9:
        up = np.array([1.0, 0, 0])
    ey = np.cross(up, ex); ey /= np.linalg.norm(ey); ez = np.cross(ex, ey)
    R = np.vstack([ex, ey, ez])
    k = np.zeros((12, 12))
    EA = E * A / Lb; GJ = Gm * J / Lb
    k[0, 0] = k[6, 6] = EA; k[0, 6] = k[6, 0] = -EA
    k[3, 3] = k[9, 9] = GJ; k[3, 9] = k[9, 3] = -GJ
    for (I, d, r, s) in ((Iz, 1, 5, 1.0), (Iy, 2, 4, -1.0)):
        c1 = 12 * E * I / Lb ** 3; c2 = 6 * E * I / Lb ** 2; c3 = 4 * E * I / Lb; c4 = 2 * E * I / Lb
        di, ri, dj, rj = d, r, d + 6, r + 6
        k[di, di] = k[dj, dj] = c1; k[di, dj] = k[dj, di] = -c1
        k[di, ri] = k[ri, di] = s * c2; k[di, rj] = k[rj, di] = s * c2
        k[dj, ri] = k[ri, dj] = -s * c2; k[dj, rj] = k[rj, dj] = -s * c2
        k[ri, ri] = k[rj, rj] = c3; k[ri, rj] = k[rj, ri] = c4
    T = np.zeros((12, 12))
    for i in range(4):
        T[3 * i:3 * i + 3, 3 * i:3 * i + 3] = R
    return T.T @ k @ T


def skew(r):
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


class Model:
    def __init__(self):
        self.X = []; self.Ki = []; self.Kj = []; self.Kv = []; self.Mlump = {}
        self.fixed = set(); self.tags = {}

    def node(self, p):
        self.X.append(np.asarray(p, float)); return len(self.X) - 1

    def add(self, dofs, k):
        dofs = np.asarray(dofs)
        self.Ki.append(np.repeat(dofs, len(dofs))); self.Kj.append(np.tile(dofs, len(dofs))); self.Kv.append(k.ravel())

    def beam(self, i, j, E, nu, A, Iy, Iz, J, rho=0.0, up=(0, 0, 1.0), rot_release=False):
        k = beam_k(E, E / (2 * (1 + nu)), A, Iy, Iz, J, self.X[i], self.X[j], up)
        if rot_release:          # truss member: keep axial only
            k = beam_k(E, 1.0, A, 1e-9, 1e-9, 1e-9, self.X[i], self.X[j], up)
        self.add(list(range(6 * i, 6 * i + 6)) + list(range(6 * j, 6 * j + 6)), k)
        if rho:
            m = rho * A * np.linalg.norm(self.X[j] - self.X[i]) / 2
            for n in (i, j):
                self.mass(n, m)

    def spring(self, n, dof, k):
        self.add([6 * n + dof], np.array([[k]]))

    def mass(self, n, m, r=(0, 0, 0)):
        T = np.hstack([np.eye(3), -skew(np.asarray(r, float))])
        Mn = m * T.T @ T
        self.Mlump[n] = self.Mlump.get(n, np.zeros((6, 6))) + Mn

    def assemble(self):
        nd = 6 * len(self.X)
        K = sp.coo_matrix((np.concatenate(self.Kv), (np.concatenate(self.Ki), np.concatenate(self.Kj))), (nd, nd)).tocsr()
        ii, jj, vv = [], [], []
        for n, Mn in self.Mlump.items():
            d = np.arange(6 * n, 6 * n + 6)
            ii.append(np.repeat(d, 6)); jj.append(np.tile(d, 6)); vv.append(Mn.ravel())
        M = sp.coo_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), (nd, nd)).tocsr()
        free = np.setdiff1d(np.arange(nd), sorted(self.fixed))
        return K, M, free


# ---------------------------------------------------------------- the cage
GRID = 5.0
TRAY_EARS = [(84.6, 25.25), (84.6, -25.25), (-84.6, 25.25), (-84.6, -25.25)]


def tray_inside(x, y, ears):
    xa, ya = abs(x), y
    if L.TRAY_Y[0] - 1e-6 <= ya <= L.TRAY_Y[1] + 1e-6 and xa <= L.TRAY_X[1] + 1e-6:
        dx = L.TRAY_X[1] - xa; dy = min(ya - L.TRAY_Y[0], L.TRAY_Y[1] - ya)
        return dx + dy >= L.TRAY_CHAMFER - 1e-6 or (dx > L.TRAY_CHAMFER or dy > L.TRAY_CHAMFER)
    for ex, ey in ears:       # 18 mm wide ear out to the lobe hole + 6 mm
        if np.sign(ex) == np.sign(x) and abs(y - ey) <= 9.0 + 1e-6 and L.TRAY_X[1] <= xa <= abs(ex) + 6.0 + 1e-6:
            return True
    return False


def build(cfg):
    """cfg: standoffs [(x, y)], material, af, hole, k_plate, walls {'front','mid','side'}, eta."""
    M = Model()
    ears = TRAY_EARS if any(abs(x) > L.TRAY_X[1] for x, y in cfg['standoffs']) else []
    xs = np.arange(-95.0, 95.0 + 1e-6, GRID); ys = np.arange(L.TRAY_Y[0], L.TRAY_Y[1] + 1e-6, GRID)
    idx = {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if tray_inside(x, y, ears):
                idx[(i, j)] = M.node((x, y, Z_TRAYM))
    tray_nodes = list(idx.values())
    P = np.array([M.X[n] for n in tray_nodes])
    f = dict(MAT['fr4']); f['E'] *= cfg.get('tray_scale', 1.0); t = L.TRAY_T; s = GRID
    # strips (both edges carry half a strip: fine for this purpose)
    for (i, j), n in idx.items():
        for di, dj, up in ((1, 0, (0, 0, 1)), (0, 1, (0, 0, 1))):
            m = idx.get((i + di, j + dj))
            if m is not None:
                M.beam(n, m, f['E'], f['nu'], s * t, s * t ** 3 / 12, t * s ** 3 / 12 * 0.05, s * t ** 3 / 6, up=up)
        for di, dj in ((1, 1), (1, -1)):                     # in-plane shear diagonals (truss)
            m = idx.get((i + di, j + dj))
            if m is not None:
                M.beam(n, m, f['E'], f['nu'], 0.62 * t * s, 0, 0, 0, rot_release=True)
    # tray mass: the real tray (windows) 69 g spread over the nodes (+ ears)
    tray_g = L.PART_MASS_DEFAULT['tray'] if False else 69.3
    for n in tray_nodes:
        M.mass(n, tray_g * 1e-6 / len(tray_nodes))

    def nearest(x, y):
        d = np.hypot(P[:, 0] - x, P[:, 1] - y); k = int(np.argmin(d)); return tray_nodes[k], d[k]

    def nodes_in(x0, x1, y0, y1):
        sel = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
        return [tray_nodes[k] for k in np.where(sel)[0]]

    # aluminium angle under the rear edge (15 x 15 x 1.5: A 42.8 mm2, I ~ 870 mm4 about its own axes)
    if L.TRAY_STIFFENER == 'angle':
        row = sorted([n for n in tray_nodes if abs(M.X[n][1] - L.TRAY_Y[0]) < 1e-6 and abs(M.X[n][0]) <= 73],
                     key=lambda n: M.X[n][0])
        for a, b in zip(row[:-1], row[1:]):
            M.beam(a, b, 70000., 0.33, 42.8, 870. + 42.8 * 6.5 ** 2, 870., 32., rho=2.7e-9)
    # optional stiffeners under the tray along y (e.g. 10 x 10 x 1 aluminium box), bolted every 20 mm
    for rx in cfg.get('rails_x', []):
        row = sorted([n for n in tray_nodes if abs(M.X[n][0] - rx) < 1e-6], key=lambda n: M.X[n][1])
        r = cfg.get('rail', dict(E=70000., A=36.0, I=492.0 + 36.0 * 6.0 ** 2, J=700., rho=2.7e-9))
        for a, b in zip(row[:-1], row[1:]):
            M.beam(a, b, r['E'], 0.33, r['A'], r['I'], r['I'], r['J'], rho=r['rho'])
    # ---- payload (grams -> tonnes), rigid with offsets above / below the tray mid-plane
    Mg = L.MASS
    jx, jy = L.JET_HOLES; jc = L.JET_C
    for sx in (1, -1):
        for sy in (1, -1):
            n, _ = nearest(sx * jx / 2, jc[1] + sy * jy / 2)
            M.mass(n, Mg['jetson'] * 1e-6 / 4, (0, 0, 1.0 + L.JET_STANDOFF + L.JET['H'] / 2))
    def spread(name, g, x0, x1, y0, y1, cx, cy, dz):
        ns = nodes_in(x0, x1, y0, y1)
        for n in ns:
            M.mass(n, g * 1e-6 / len(ns), (0, 0, dz))
        return ns
    u = L.UPS; uc = L.UPS_C
    spread('ups', Mg['ups'] + 9.0, uc[0] - u['L'] / 2, uc[0] + u['L'] / 2, uc[1] - u['W'] / 2, uc[1] + u['W'] / 2,
           uc[0], uc[1], 1.0 + L.UPS_PAD + u['H'] / 2)
    b = L.BATT
    spread('battery', Mg['battery'], -b['W'] / 2, b['W'] / 2, -b['L'] / 2, b['L'] / 2, 0, 0, -(1.0 + L.BATT_PAD + b['H'] / 2))
    # wfb radio + 5 V buck: on the side walls now; on the tray's side edge in the standoff designs
    for g, sx in ((Mg['wfb_radio'], -1), (Mg['buck_5v'], 1)):
        n, _ = nearest(sx * 72, -20)
        M.mass(n, g * 1e-6, (0, 0, 27.5))
    # D430 100 g sits on the front wall: half to the tray's front bolts, half straight to the plate (ignored)
    if 'front' in cfg['walls']:      # without the front wall the D430 hangs from the plate on its own bracket
        fr = [nearest(x, y)[0] for x, y in L.FW_TRAY_BOLTS]
        for n in fr:
            M.mass(n, Mg['d430'] * 0.5e-6 / len(fr), (0, 0, 27.5))
    payload_g = Mg['jetson'] + Mg['ups'] + 9 + Mg['battery'] + Mg['wfb_radio'] + Mg['buck_5v'] + Mg['d430'] * 0.5 + tray_g + 16.7

    # ---- printed walls as shear panels (springs to the rigid plate)
    eta = cfg.get('eta', 1.0)
    Gp = MAT['petg']['E'] / (2 * (1 + MAT['petg']['nu'])); Ep = MAT['petg']['E']; tw = L.WALL_T; h = L.CAGE_H

    def wall(bolts, solid_len, axis):
        """axis 0: web in the x-z plane (stiff in x); 1: y-z plane (stiff in y)."""
        k_sh = Gp * tw * solid_len / h; Iw = tw * solid_len ** 3 / 12; k_b = 12 * Ep * Iw / h ** 3
        k_in = eta / (1 / k_sh + 1 / k_b)
        k_ax = eta * Ep * tw * solid_len / h
        k_out = 12 * Ep * (solid_len * tw ** 3 / 12) / h ** 3 * 4.0     # flanges + gusset: x4 of the bare web
        ns = [nearest(x, y)[0] for x, y in bolts]
        for n in ns:
            M.spring(n, axis, k_in / len(ns)); M.spring(n, 2, k_ax / len(ns)); M.spring(n, 1 - axis, k_out / len(ns))
        return dict(k_in=k_in, k_ax=k_ax)

    W = {}
    if 'front' in cfg['walls']:
        W['front'] = wall(L.FW_TRAY_BOLTS, 88.0 - 0.0, 0)          # web with the D430 cut-outs above the cradle: ~solid
    if 'mid' in cfg['walls']:
        W['mid'] = wall(L.MW_TRAY_BOLTS, 126.5 - (19 + 21 + 21 + 19), 0)   # 4 windows removed
    if 'side' in cfg['walls']:
        for sx in (1, -1):
            W['side%+d' % sx] = wall([(sx * x, y) for x, y in L.SW_TRAY_BOLTS], 140.5 - (32 + 20 + 20), 1)

    # ---- standoffs
    so = []
    if cfg['standoffs']:
        mt = MAT[cfg['material']]
        A, I, J, c = hex_section(cfg['af'], cfg['hole'])
        for x, y in cfg['standoffs']:
            nb, d = nearest(x, y)
            assert d < GRID, 'standoff (%g, %g) is off the tray (%.1f mm)' % (x, y, d)
            xb, yb = M.X[nb][0], M.X[nb][1]
            chain = [nb]
            for k in range(1, 5):
                chain.append(M.node((xb, yb, Z_TRAYM + H_SO * k / 4)))
            for a, b2 in zip(chain[:-1], chain[1:]):
                M.beam(a, b2, mt['E'], mt['nu'], A, I, I, J, rho=mt['rho'], up=(1, 0, 0))
            top = chain[-1]
            for dof in (0, 1, 2, 5):
                M.fixed.add(6 * top + dof)
            M.spring(top, 3, cfg['k_plate']); M.spring(top, 4, cfg['k_plate'])
            so.append(dict(xy=(x, y), top=top, bot=nb, chain=chain))
        so_mass = len(cfg['standoffs']) * mt['rho'] * A * 52.0 * 1e6
    else:
        so_mass = 0.0
    return M, dict(so=so, walls=W, payload_g=payload_g, so_mass_g=so_mass, tray_nodes=tray_nodes)


def solve(cfg, nmodes=12):
    M, info = build(cfg)
    K, Mm, free = M.assemble()
    Kf = K[free][:, free].tocsc(); Mf = Mm[free][:, free].tocsc()
    w2, V = spl.eigsh(Kf, k=nmodes, M=Mf, sigma=(2 * np.pi * 20) ** 2, which='LM')
    order = np.argsort(w2); w2 = w2[order]; V = V[:, order]
    nd = K.shape[0]
    tn = np.array(info['tray_nodes'])
    modes = []
    for k in range(len(w2)):
        u = np.zeros(nd); u[free] = V[:, k]
        # kinetic energy share by direction (translations of the tray/payload nodes, mass-weighted)
        Ue = u.reshape(-1, 6)[:, :3]
        mdiag = np.array([M.Mlump.get(n, np.zeros((6, 6)))[0, 0] for n in range(len(M.X))])
        ke = (mdiag[:, None] * Ue ** 2).sum(0); ke = ke / ke.sum()
        modes.append(dict(f_hz=round(float(np.sqrt(max(w2[k], 0)) / (2 * np.pi)), 1),
                          share_xyz=[round(float(v), 2) for v in ke]))
    # first mode dominated by each direction
    first = {}
    for ax, nm in enumerate('xyz'):
        for md in modes:
            if md['share_xyz'][ax] > 0.4:
                first[nm] = md['f_hz']; break
    # static cases
    stat = {}
    for name, a in (('landing_10g_down', (0, 0, -10)), ('side_5g_x', (5, 0, 0)), ('fore_aft_5g_y', (0, 5, 0))):
        acc = np.zeros(nd)
        for ax in range(3):
            acc[ax::6] = a[ax] * G
        F = Mm @ acc
        uf = spl.spsolve(Kf, F[free]); u = np.zeros(nd); u[free] = uf
        R = K @ u - F                                   # reactions at fixed dofs (+ spring forces below)
        res = dict(payload_disp_mm=round(float(np.abs(u.reshape(-1, 6)[info['tray_nodes'], :3]).max()), 3))
        if info['so']:
            mt = MAT[cfg['material']]; A, I, J, c = hex_section(cfg['af'], cfg['hole'])
            rows = []
            for s_ in info['so']:
                top = s_['top']; ch = s_['chain']
                Ft = R[6 * top:6 * top + 3]              # force from the plate on the standoff top
                # end moments from the element nearest each end (k u of that element)
                Mt = cfg['k_plate'] * u[6 * top + 3:6 * top + 5]
                # bottom moment: recover from the first element's end forces
                p0, p1 = M.X[ch[0]], M.X[ch[1]]
                ke = beam_k(mt['E'], mt['E'] / (2 * (1 + mt['nu'])), A, I, I, J, p0, p1, (1, 0, 0))
                ue = np.concatenate([u[6 * ch[0]:6 * ch[0] + 6], u[6 * ch[1]:6 * ch[1] + 6]])
                fe = ke @ ue
                Mb = fe[3:5]
                Mmax = max(np.linalg.norm(Mt), np.linalg.norm(Mb))
                N = Ft[2]                                 # >0: tension (the plate pulls up on a hanging load)
                V = float(np.hypot(Ft[0], Ft[1]))
                sig = abs(N) / A + Mmax * c / I
                rows.append(dict(xy=s_['xy'], axial_N=round(float(N), 1), shear_N=round(V, 1),
                                 moment_Nmm=round(float(Mmax), 0), stress_MPa=round(float(sig), 1)))
            res['standoffs'] = rows
            res['max_axial_N'] = max(abs(r['axial_N']) for r in rows)
            res['max_shear_N'] = max(r['shear_N'] for r in rows)
            res['max_moment_Nmm'] = max(r['moment_Nmm'] for r in rows)
            res['max_stress_MPa'] = max(r['stress_MPa'] for r in rows)
        stat[name] = res
    return dict(first=first, modes=modes[:8], static=stat, payload_g=round(info['payload_g']),
                standoff_mass_g=round(info['so_mass_g'], 1), walls=info['walls'])


# ---------------------------------------------------------------- variants
MID = [(57.27, 0.0), (-57.27, 0.0)]                         # bottom plate 5.8 mm holes (mid wall uses them now)
LOBE = [(84.6, 25.25), (84.6, -25.25), (-84.6, 25.25), (-84.6, -25.25)]   # lobe holes (side walls use them now)
REAR_CLAMP = [(73.19, -56.21), (-73.19, -56.21)]             # arm-clamp bolts (nyloc today), rear pair
FRONT_CLAMP = [(73.19, 56.21), (-73.19, 56.21)]
FRONT_INNER_CLAMP = [(56.21, 73.19), (-56.21, 73.19)]   # arm-clamp bolts nearest the front edge


def main():
    """Same tray model for every design, so the comparison is fair. Two numbers per design:
    'support' = tray made 1000x stiffer (how stiff the walls / standoffs alone are), 'full' = real tray."""
    out = {}
    brass = dict(material='brass', af=5.0, hole=2.5)
    alu = dict(material='alu', af=5.0, hole=2.5)
    walls = dict(standoffs=[], walls={'front', 'mid', 'side'})
    V = {
        'walls (as designed), web eff. 0.3': dict(walls, eta=0.3),
        'walls (as designed), web eff. 1.0': dict(walls, eta=1.0),
        'A: front wall + 6 brass (mid 2 + lobe 4)': dict(brass, standoffs=MID + LOBE, walls={'front'}),
        'B: A + 2 rear on clamp bolts, brass': dict(brass, standoffs=MID + LOBE + REAR_CLAMP, walls={'front'}),
        'B: same, aluminium': dict(alu, standoffs=MID + LOBE + REAR_CLAMP, walls={'front'}),
        'C: side walls kept, mid wall -> 2 brass': dict(brass, standoffs=MID, walls={'front', 'side'}, eta=0.3),
    }
    for nm, cfg in V.items():
        for kp_name, kp in (('stiff', 1e6), ('nominal', 4e5), ('soft', 1.5e5)):
            if not cfg['standoffs'] and kp_name != 'nominal':
                continue
            row = {}
            for tn, ts in (('support', 1000.0), ('full', 1.0)):
                r = solve(dict(cfg, k_plate=kp, tray_scale=ts), nmodes=8)
                row[tn] = r
            key = '%s | plate joint %s' % (nm, kp_name)
            sup = row['support']['first']; ful = row['full']['modes'][0]
            st = row['full']['static']
            extra = ''
            if 'max_axial_N' in st['landing_10g_down']:
                extra = ' | 10 g: %.0f N tension; 5 g side: %.0f N shear, %.0f N mm, %.0f MPa' % (
                    st['landing_10g_down']['max_axial_N'], max(st['side_5g_x']['max_shear_N'], st['fore_aft_5g_y']['max_shear_N']),
                    max(st['side_5g_x']['max_moment_Nmm'], st['fore_aft_5g_y']['max_moment_Nmm']),
                    max(st[k]['max_stress_MPa'] for k in st))
            print('%-58s support x %5.0f y %5.0f Hz | full lowest %5.1f Hz (z share %.2f) | standoffs %4.1f g%s' % (
                key, sup.get('x', 0), sup.get('y', 0), ful['f_hz'], ful['share_xyz'][2], row['full']['standoff_mass_g'], extra))
            out[key] = row
    json.dump(out, open(os.path.join(ROOT, 'results', 'standoff_cage.json'), 'w'), indent=1, default=list)


if __name__ == '__main__':
    main()
