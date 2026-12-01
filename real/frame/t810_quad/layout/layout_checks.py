"""Checks on the layout in layout.py (+ the printed parts from build_layout.py when out/layout exists).

  python3 layout_checks.py            # prints the tables, writes ../results/layout_checks.json

1. Mass, CG, inertia, hover thrust per motor; battery position that puts the CG over the centre.
2. Tip-over angle and ground clearance for leg options (length, splay).
3. D430 view: % of the image covered by props / legs / anything else (pinhole, 640x480 at fx 390 =
   79 x 63 deg as rs_ir_pub.py streams it; props 2 mm + 10 mm coning, the 3.1 kg hover).
4. Lidar ring: blocked bearings at the scan plane (props drawn 2 mm thick + 5 mm coning).
5. MTF-01P flow cone (42 deg) and range beam: anything in the way.
6. GPS: share of the sky above 15 deg elevation hidden by the lidar.
7. Static clearances in the cage (UPS / Jetson / nuts / walls / tray) from the real part meshes.
"""
import os, sys, json
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import layout as L

OUTL = os.path.join(os.path.dirname(HERE), 'out', 'layout')
RES = os.path.join(os.path.dirname(HERE), 'results')
os.makedirs(RES, exist_ok=True)
G = 9.81
T_MAX = 15.3   # N per motor, 3115 900KV + 10x4.5, 4S. Fitted 2026-11-27 from PX4 log kakute_20261126_sess117
               # (1.3-1.5 kg per the user, hover command 0.335, THR_MDL_FAC 0) with thrust ~ 0.5 c + 0.5 c^2:
               # 14.2-16.4 N. Physics check: KV x 15.5 V x 0.8 = 186 rev/s, Ct 0.10-0.11 -> 17.7-19.4 N


def comp_mesh(c, prop_thick=2.0):
    if c['kind'] == 'box':
        m = trimesh.creation.box(extents=c['s'])
        if c.get('rot_x'):
            m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(c['rot_x']), [1, 0, 0]))
        m.apply_translation(c['c']); return m
    if c['kind'] == 'cyl':
        h = c['h'] if c['color'] != 'prop' else prop_thick
        m = trimesh.creation.cylinder(radius=c['d'] / 2, height=h, sections=64); m.apply_translation(c['c']); return m
    if c['kind'] == 'rod':
        return trimesh.creation.cylinder(radius=c['d'] / 2, segment=[c['p0'], c['p1']], sections=32)
    return None


def scene_meshes(C, prop_thick=2.0):
    out = {}
    for c in C:
        m = comp_mesh(c, prop_thick)
        if m is not None and c['name'] not in ('plate_top', 'plate_bot', 'tray'):
            out[c['name']] = m
    # real parts if built
    for nm in ('plate_top', 'plate_bot', 'front_wall', 'd430_hanger', 'mid_wall', 'side_wall_R', 'side_wall_L', 'tray', 'lidar_mast',
               'gps_pedestal', 'pod_rods', 'arm_clamps', 'leg_joints', 'plate_spacers', 'rear_angle', 'cage_standoffs'):
        p = os.path.join(OUTL, 'asm_' + nm + '.stl')
        if os.path.exists(p):
            out[nm] = trimesh.load(p)
    return out


def ray_hits(meshes, origins, dirs, max_d=8000.0, skip=()):
    """For each ray, the nearest hit name (or None) and distance."""
    n = len(origins); best = np.full(n, np.inf); who = np.array([None] * n, dtype=object)
    for nm, m in meshes.items():
        if nm in skip:
            continue
        loc, ri, _ = m.ray.intersects_location(origins, dirs, multiple_hits=False)
        if len(ri) == 0:
            continue
        d = np.linalg.norm(loc - origins[ri], axis=1)
        upd = (d < best[ri]) & (d < max_d) & (d > 1e-3)
        best[ri[upd]] = d[upd]; who[ri[upd]] = nm
    return who, best


def d430_view(meshes, W=160, H=120, f=97.5):
    # 640x480 at fx 390 (the stream VIO and depth use), quarter scale. The D435 spec's 87 x 58 deg is
    # the 848x480 mode: narrower vertically, which hid the prop tips in the top corners.
    fx = fy = f
    u, v = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    dc = np.stack([(u - W / 2) / fx, -(v - H / 2) / fy, np.ones_like(u)], -1).reshape(-1, 3)
    p = np.radians(L.D430_PITCH)
    fwd = np.array([0, np.cos(p), -np.sin(p)]); up = np.array([0, np.sin(p), np.cos(p)]); right = np.array([1, 0, 0])
    d = dc[:, 0:1] * right + dc[:, 1:2] * up + dc[:, 2:3] * fwd
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # lenses ~ +-25 mm from the centre, on the front face
    res = {}
    for lx in (-25.0, 25.0):
        o = np.array(L.D430_C) + lx * right + (L.D430['D'] / 2 + 0.5) * fwd
        who, dist = ray_hits(meshes, np.repeat(o[None], len(d), 0), d, max_d=6000, skip=('d430',))
        names, cnt = np.unique([w for w in who if w is not None], return_counts=True)
        res['lens_%+d' % lx] = {k: round(100.0 * c_ / len(d), 2) for k, c_ in zip(names, cnt)}
    return res


def lidar_ring(meshes, z=None, step=0.5):
    z = L.LIDAR_SCAN_Z if z is None else z
    a = np.radians(np.arange(0, 360, step))
    d = np.stack([np.sin(a), np.cos(a), np.zeros_like(a)], 1)   # bearing 0 = front, clockwise
    o = np.repeat(np.array([[L.LIDAR_C[0], L.LIDAR_C[1], z]]), len(a), 0) + d * (L.LIDAR['D'] / 2 + 1)
    who, dist = ray_hits(meshes, o, d, max_d=8000, skip=('lidar', 'lidar_motor'))
    blocked = [(float(np.degrees(a[i])), who[i], float(dist[i])) for i in range(len(a)) if who[i] is not None]
    return blocked


def flow_view(meshes):
    o = np.array([L.POD_C[0], L.POD_C[1], L.POD_C[2] - L.POD['H'] / 2 - 0.5])
    half = np.radians(21.0)
    dirs = []
    for th in np.linspace(0, half, 8):
        for ph in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            dirs.append([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)])
    dirs = np.array(dirs)
    who, dist = ray_hits(meshes, np.repeat(o[None], len(dirs), 0), dirs, max_d=3000, skip=('rods_pod', 'pod_rods'))
    names, cnt = np.unique([w for w in who if w is not None], return_counts=True)
    return {k: round(100.0 * c_ / len(dirs), 1) for k, c_ in zip(names, cnt)}


def gps_sky(meshes):
    o = np.array([L.GPS_C[0], L.GPS_C[1], L.GPS_TOP_Z + 0.5])
    dirs = []
    for el in np.radians(np.arange(15, 90, 3)):
        for az in np.radians(np.arange(0, 360, 3)):
            dirs.append([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    dirs = np.array(dirs); w = dirs[:, 2] * 0 + np.cos(np.arcsin(dirs[:, 2]))  # solid-angle weight ~ cos(el)
    who, _ = ray_hits(meshes, np.repeat(o[None], len(dirs), 0), dirs, max_d=3000, skip=('gps', 'gps_pedestal'))
    hit = np.array([x is not None for x in who])
    return round(100 * w[hit].sum() / w.sum(), 1), sorted(set(x for x in who if x is not None))


BATT_WH = 4 * 3.7 * 5.0   # est.: 4S 5000 mAh (155 x 46 x 35 mm, 510 g is the usual 4S 5000 pack) - check the label
FM, ETA, P_AVIONICS = 0.60, 0.717, 15.0  # FM x ETA = 0.43, fitted to the same flight: 170 W at hover (167 W rotors)
                                         # at 1.4 kg (0.39-0.48 for 1.3-1.5 kg). Avionics: Jetson + sensors W


def hover_time(mass_g, usable=0.8):
    """Momentum-theory hover power and time. Rough (+-20 %): use it to compare designs, not to plan flights."""
    T = mass_g * 1e-3 * G / 4
    A_ = np.pi * (L.PROP_D / 2000) ** 2
    p_rotor = T ** 1.5 / np.sqrt(2 * 1.225 * A_) / FM / ETA
    P = 4 * p_rotor + P_AVIONICS
    return P, BATT_WH * usable / P * 60


def tipover(cg, splay, length):
    top, foot = L.leg_ends(splay=splay, length=length)
    gz = foot[2] - L.FOOT_H
    h = cg[2] - gz
    side = np.radians(np.degrees(np.arctan2(foot[0] - abs(cg[0]), h)))
    side_y = np.arctan2(foot[1] - abs(cg[1]), h)
    diag = np.arctan2(np.hypot(foot[0], foot[1]) - np.hypot(cg[0], cg[1]), h)
    batt_bottom = L.Z_TRAY_BOT - L.BATT_PAD - L.BATT['H']
    return dict(splay=splay, leg_mm=length, foot_xy=round(float(foot[0]), 1), cg_height=round(float(h), 1),
                tip_side_deg=round(float(np.degrees(min(side, side_y))), 1), tip_diag_deg=round(float(np.degrees(diag)), 1),
                clearance_mm=round(float(batt_bottom - gz), 1))


def collisions(meshes):
    """Overlap volume (mm3) between parts that must not touch. Uses manifold3d booleans."""
    from manifold3d import Manifold, Mesh
    def mf(t):
        return Manifold(Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
    extra = {}
    on_standoff = [p for p, k in getattr(L, 'CAGE_STANDOFFS', []) if k == 'ff_clamp'] if getattr(L, 'CAGE_MOUNT', '') == 'standoffs' else []
    for i, (x, y) in enumerate(L.CLAMP_NUTS):   # clamp-bolt nut + washer under the bottom plate
        if any(np.hypot(x - px, y - py) < 0.5 for px, py in on_standoff):
            continue                            # this bolt ends in a cage standoff, not a nyloc
        c = trimesh.creation.cylinder(radius=4.5, height=L.NUT_DROP, sections=24)
        c.apply_translation([x, y, L.Z_BOT - L.NUT_DROP / 2]); extra['clamp_nut_%d' % i] = c
    # straight USB / barrel plugs at the Jetson's rear edge: 30 mm (nothing behind the cage since the pod moved front)
    jp = trimesh.creation.box(extents=[100, 30, 17]); jp.apply_translation([L.JET_C[0], L.JET_C[1] - L.JET['W'] / 2 - 15.0,
                                                                            L.Z_TRAY_TOP + L.JET_STANDOFF + 9.5])
    extra['jetson_plugs'] = jp
    M = dict(meshes); M.update(extra)
    solids = {}
    for k, t in M.items():
        if k.startswith('prop_'):
            continue
        try:
            m = mf(t)
            if m.status().name == 'NoError' and m.volume() > 0:
                solids[k] = m
        except Exception:
            pass
    groups = {
        'walls': ['front_wall', 'd430_hanger', 'mid_wall', 'side_wall_R', 'side_wall_L'],
        'payload': ['jetson', 'ups', 'battery', 'd430', 'wfb_radio', 'buck_5v', 'lidar', 'lidar_motor', 'gps', 'jetson_plugs', 'rods_pod'],
        'mounts': ['tray', 'ups_frame', 'lidar_mast', 'gps_pedestal', 'rear_angle', 'cage_standoffs'],
        'frame': ['plate_top', 'plate_bot', 'arm_clamps', 'leg_joints', 'fc_esc_stack', 'plate_spacers'] + [k for k in solids if k.startswith(('leg_', 'motor_', 'clamp_nut_'))],
    }
    names = [n for g in groups.values() for n in g if n in solids]
    allowed = {frozenset(p) for p in [('battery', 'tray'), ('ups', 'ups_frame'), ('lidar', 'lidar_mast'), ('gps', 'gps_pedestal'),
                                      ('leg_joints',) ]}
    out = []
    bbs = {n: solids[n].bounding_box() for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = bbs[a], bbs[b]
            if A[0] > B[3] or B[0] > A[3] or A[1] > B[4] or B[1] > A[4] or A[2] > B[5] or B[2] > A[5]:
                continue
            v = (solids[a] ^ solids[b]).volume()
            if v > 2.0:
                out.append((a, b, round(v, 1)))
    return out


def main():
    pm = {}
    pj = os.path.join(OUTL, 'parts.json')
    if os.path.exists(pj):
        pm = json.load(open(pj))['_part_mass_for_layout']
    C = L.components(part_mass=pm)
    M, cg, I = L.mass_props(C)
    mb = L.MASS['battery']
    batt_y_ideal = L.BATT_Y - cg[1] * M / mb
    lo, hi = getattr(L, 'BATT_Y_RANGE', (-1e9, 1e9))
    batt_y = float(np.clip(batt_y_ideal, lo, hi))
    C2 = L.components(part_mass=pm, batt_y=batt_y)
    M2, cg2, I2 = L.mass_props(C2)
    groups = {}
    for c in C2:
        groups[c['group']] = groups.get(c['group'], 0) + c['m']
    hover = M2 * 1e-3 * G / 4
    R = dict(auw_g=round(M2), groups_g={k: round(v) for k, v in groups.items()},
             cg_mm=np.round(cg2, 1).tolist(), batt_y_mm=round(float(batt_y), 1),
             inertia_kgm2=np.round(np.diag(I2) * 1e-9, 4).tolist(),
             hover_N_per_motor=round(hover, 2), thrust_to_weight=round(4 * T_MAX / (M2 * 1e-3 * G), 2))
    R['batt_y_ideal_mm'] = round(float(batt_y_ideal), 1); R['batt_y_range_mm'] = [round(lo, 1), round(hi, 1)]
    if batt_y != batt_y_ideal:
        print('battery wants y = %.1f for CG 0 but slides only %.1f .. %.1f: CG stays %.1f mm off' % (batt_y_ideal, lo, hi, cg2[1]))
    print('AUW %(auw_g)d g, CG %(cg_mm)s mm (battery centre at y = %(batt_y_mm)s), I %(inertia_kgm2)s kg m2' % R)
    print('hover %.2f N per motor of %.0f N max, T/W %.2f' % (hover, T_MAX, R['thrust_to_weight']))
    P, tmin = hover_time(M2)
    P1, t1 = hover_time(M2 - 100)
    R['hover_power_W'] = round(P); R['hover_min'] = round(tmin, 1); R['min_per_100g'] = round(t1 - tmin, 2)
    # spread: the calibration flight weighed 1.3-1.5 kg (FM x ETA 0.39-0.48)
    spread = []
    for fe in (0.39, 0.48):
        Pp = (P - P_AVIONICS) * FM * ETA / fe + P_AVIONICS
        spread.append((round(Pp), round(BATT_WH * 0.8 / Pp * 60, 1)))
    R['hover_spread'] = spread
    print('hover power ~%.0f W, ~%.1f min on %.0f Wh x 0.8 (est.); every 100 g less = +%.2f min' % (P, tmin, BATT_WH, t1 - tmin))
    print('   (calibration flight 1.3-1.5 kg -> %d-%d W, %.1f-%.1f min)' % (spread[1][0], spread[0][0], spread[0][1], spread[1][1]))
    for k, v in sorted(R['groups_g'].items(), key=lambda x: -x[1]):
        print('   %-9s %5d g' % (k, v))
    R['legs'] = [tipover(cg2, s, l) for l in (250, 220, 200) for s in (0, 12)]
    print('\nlegs: splay  length  foot r  CG height  tip side/diag  battery clearance')
    for t in R['legs']:
        print('      %4.0f   %5.0f   %5.0f   %6.0f    %5.1f / %4.1f deg   %5.0f mm' % (
            t['splay'], t['leg_mm'], t['foot_xy'] * np.sqrt(2), t['cg_height'], t['tip_side_deg'], t['tip_diag_deg'],
            t['clearance_mm']))
    meshes = scene_meshes(C2)
    R['d430_view_pct'] = d430_view(scene_meshes(C2, prop_thick=2.0 + 2 * 10.0))
    print('\nD430 view, % of pixels hitting something (per lens):', R['d430_view_pct'])
    # props with coning for the lidar
    meshes_c = scene_meshes(C2, prop_thick=2.0 + 2 * 5.0)
    bl = lidar_ring(meshes_c)
    R['lidar_blocked'] = {}
    for a, w, d in bl:
        R['lidar_blocked'].setdefault(w, []).append(a)
    print('lidar ring at z %.0f: %d of 720 bearings blocked %s' % (
        L.LIDAR_SCAN_Z, len(bl), {k: (min(v), max(v), len(v)) for k, v in R['lidar_blocked'].items()}))
    for dz in (-10, -20):
        b2 = lidar_ring(meshes_c, z=L.LIDAR_SCAN_Z + dz)
        print('   (if the scan plane were at z %.0f: %d blocked, by %s)' % (L.LIDAR_SCAN_Z + dz, len(b2),
                                                                         sorted(set(w for _, w, _ in b2))))
    R['flow_cone_pct'] = flow_view(meshes)
    print('MTF-01P 42 deg cone, % of rays hitting the drone:', R['flow_cone_pct'] or 'none')
    R['gps_sky_blocked_pct'], who = gps_sky(meshes)
    print('GPS: %.1f %% of the sky above 15 deg hidden (by %s)' % (R['gps_sky_blocked_pct'], who))
    R['overlaps_mm3'] = collisions(meshes)
    print('overlaps (mm3) between parts:', R['overlaps_mm3'] or 'none')
    json.dump(R, open(os.path.join(RES, 'layout_checks.json'), 'w'), indent=1, default=float)
    return R


if __name__ == '__main__':
    main()
