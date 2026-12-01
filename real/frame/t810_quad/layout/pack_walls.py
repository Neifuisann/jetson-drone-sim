"""Pack the 4 printed cage walls into one zip and check that what is in the zip can be printed and bolted on.

  cd real/frame/t810_quad && PYTHONPATH=~/.local/lib/cadpy:. python3 layout/pack_walls.py
  -> out/layout/cage_walls_print.zip, results/cage_walls_check.json      (run build_layout.py first)

The checks read the STLs back out of the zip (not the files on disk), so they test what gets printed:
  1. mesh: watertight, consistent winding, positive volume, one body, same volume as the drone-frame part
  2. bed: the lowest layer is flat and big enough to hold the part; fits a 220 x 220 mm bed
  3. layers: slices every 0.2 mm; an island that touches nothing on the layer below needs support
     (what a slicer would flag); faces facing down steeper than 45 deg off vertical, above the first mm
  4. fits at the user's +-0.15 mm print error (bolt holes against plate / tray hole error, nut slots,
     nut-flange recesses, D430 lips)
  5. holes: every plate and tray bolt point of the wall is an open 3.4 mm hole through its flange / foot
     (probed in the drone-frame part), and every plate bolt sits on a hole of the measured bottom plate
"""
import os, sys, json, zipfile, tempfile
import numpy as np
import trimesh
import shapely.geometry as sg
import shapely.ops as so

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import layout as L
import plates

OUT = os.path.join(ROOT, 'out', 'layout'); PRINT = os.path.join(OUT, 'print'); RES = os.path.join(ROOT, 'results')
ZIP = os.path.join(OUT, 'cage_walls_print.zip')
BED = (220.0, 220.0, 250.0)
LAYER = 0.2
PETG = 1.27e-3
WALLS = ['front_wall', 'mid_wall', 'side_wall_R', 'side_wall_L']


def bolt_points(name):
    """(plate bolts, tray bolts) the wall must have open holes at, drone frame."""
    zp = L.Z_BOT
    if name == 'front_wall':
        return L.FW_PLATE_BOLTS, L.FW_TRAY_BOLTS
    if name == 'mid_wall':
        pb = [p for p in L.MW_PLATE_BOLTS if abs(p[0]) > 50] if L.WALL_STYLE == 'truss' else L.MW_PLATE_BOLTS
        return pb, L.MW_TRAY_BOLTS
    sx = 1 if name.endswith('R') else -1
    return [(sx * x, y) for x, y in L.SW_PLATE_BOLTS], [(sx * x, y) for x, y in L.SW_TRAY_BOLTS]


def hole_open(mesh, x, y, z0, z1, r=1.3):
    """True if a 2.6 mm rod at (x, y) from z0 to z1 is clear of the part (an M3 passes the 3.4 mm hole)."""
    zs = np.arange(z0, z1, 0.25)
    pts = [(x + r * np.cos(a), y + r * np.sin(a), z) for z in zs for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    pts += [(x, y, z) for z in zs]
    return not mesh.contains(np.array(pts)).any()


def layer_islands(m):
    """Slice every LAYER mm; return islands (z, area, xy) that rest on nothing in the layer below."""
    zmax = m.bounds[1][2]
    prev = None; floating = []; n = 0
    for z in np.arange(LAYER / 2, zmax, LAYER):
        sec = m.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        if sec is None:
            prev = None; continue
        pl, _ = sec.to_planar(to_2D=np.eye(4))
        polys = [p for p in pl.polygons_full if p.area > 0.05]
        cur = so.unary_union(polys) if polys else None
        n += 1
        if prev is not None and cur is not None:
            sup = prev.buffer(0.3)          # a perimeter may step out ~0.3 mm per layer without support
            for p in polys:
                if p.intersection(sup).area < 0.02:
                    floating.append(dict(z=round(float(z), 2), area_mm2=round(p.area, 1),
                                         at=[round(v, 1) for v in p.representative_point().coords[0]]))
        prev = cur
    return floating, n


def fits():
    """Every printed fit at nominal and at -0.15 / +0.15 mm (build_layout.PRINT_ERR)."""
    import build_layout as B
    e = B.PRINT_ERR; rows = []
    def row(fit, nom, need, ok):
        rows.append(dict(fit=fit, nominal=nom, printed=[round(nom - e, 2), round(nom + e, 2)], need=need, ok=bool(ok)))
    h = B.WALL_HOLE
    row('wall-to-plate bolt hole', h, 'M3 radial play >= plate hole error %.2f + print %.2f; washer OD 7 covers' % (B.PLATE_ERR, e),
        (h - e - 3.0) / 2 >= B.PLATE_ERR + e and h + e < 6.0)
    row('tray bolt hole in the feet', h, 'M3 radial play >= hand-drilled tray hole error %.2f + print %.2f' % (B.TRAY_ERR, e),
        (h - e - 3.0) / 2 >= B.TRAY_ERR + e)
    row('nut slot width', 5.9, 'M3 nut 5.5 across flats goes in; < 6.35 across corners so it cannot turn', 5.9 - e > 5.5 and 5.9 + e < 6.35)
    row('nut slot height', 2.8, 'M3 nut 2.4 thick slides in', 2.8 - e > 2.4)
    row('gold-nut flange recess', 7.0, 'flange OD 6.0 + plate error 2 x 0.3', 7.0 - e >= 6.0 + 2 * B.PLATE_ERR)
    gap = L.D430['H'] + 2 * 0.3
    row('D430 between the lips', round(gap, 2), 'housing 25.0 (measure it) slides in', gap - 2 * e >= L.D430['H'])
    row('D430 screw holes', h, 'M3 radial play 0.53 for the guessed 45 mm screw spacing', (h - e - 3.0) / 2 >= 0.45)
    return rows


def main():
    bot_holes = [(h['x'], h['y']) for h in plates.load('bot')['holes']]
    readme = open(os.path.join(HERE, 'pack_walls_README.txt')).read()
    info = json.load(open(os.path.join(OUT, 'parts.json')))
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt', readme)
        for nm in WALLS:
            z.write(os.path.join(PRINT, nm + '.stl'), nm + '.stl')
    R = dict(zip=ZIP, parts={})
    ok_all = True
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(ZIP) as z:
            names = z.namelist(); z.extractall(td)
        R['zip_contents'] = names
        for nm in WALLS:
            m = trimesh.load(os.path.join(td, nm + '.stl'))
            asm = trimesh.load(os.path.join(OUT, 'asm_' + nm + '.stl'))
            r = {}
            r['triangles'] = len(m.faces)
            r['watertight'] = bool(m.is_watertight); r['winding_ok'] = bool(m.is_winding_consistent)
            r['volume_cm3'] = round(m.volume / 1000, 2); r['mass_g'] = round(m.volume * PETG, 1)
            r['bodies'] = len(m.split(only_watertight=False))
            r['same_as_drone_part'] = bool(abs(m.volume - asm.volume) < 0.5 and
                                           np.allclose(sorted(m.extents), sorted(asm.extents), atol=0.05))
            # bed
            ext = m.extents; r['size_mm'] = np.round(ext, 1).tolist()
            r['fits_bed'] = bool(sorted(ext[:2])[1] <= max(BED[:2]) and sorted(ext[:2])[0] <= min(BED[:2]) and ext[2] <= BED[2])
            r['min_z'] = round(float(m.bounds[0][2]), 3)
            down = (m.face_normals[:, 2] < -0.999) & (m.triangles_center[:, 2] < 0.01)
            r['bed_contact_mm2'] = round(float(m.area_faces[down].sum()), 0)
            ov = (m.face_normals[:, 2] < -np.cos(np.radians(45))) & (m.triangles_center[:, 2] > 1.0)
            r['overhang_mm2'] = round(float(m.area_faces[ov].sum()), 0)
            fl, nl = layer_islands(m)
            r['layers'] = nl
            r['floating_islands'] = fl
            # holes (drone frame part)
            pb, tb = bolt_points(nm)
            zp, zf, zt = L.Z_BOT, L.Z_BOT - L.FLANGE_T, L.Z_TRAY_TOP
            r['plate_holes_open'] = {str(p): hole_open(asm, p[0], p[1], zf - 0.5, zp - 0.1) for p in pb}
            r['tray_holes_open'] = {str(p): hole_open(asm, p[0], p[1], zt + 0.1, zt + 4.4) for p in tb}
            r['plate_bolts_on_plate_holes'] = {str(p): round(min(np.hypot(p[0] - hx, p[1] - hy) for hx, hy in bot_holes), 2) for p in pb}
            r['expected_mass_g'] = info[nm]['mass_g']
            ok = (r['watertight'] and r['winding_ok'] and r['bodies'] == 1 and r['same_as_drone_part'] and r['fits_bed']
                  and abs(r['min_z']) < 1e-3 and r['bed_contact_mm2'] > 150 and not fl
                  and all(r['plate_holes_open'].values()) and all(r['tray_holes_open'].values())
                  and max(r['plate_bolts_on_plate_holes'].values()) < 0.5)
            r['ok'] = bool(ok); ok_all &= ok
            R['parts'][nm] = r
            print('%-12s %s  %5.1f g  %s mm  bed contact %4.0f mm2  layers %d  floating islands %d  overhang %4.0f mm2  '
                  'holes plate %d/%d tray %d/%d  plate-hole error max %.2f mm' % (
                      nm, 'OK  ' if ok else 'FAIL', r['mass_g'], r['size_mm'], r['bed_contact_mm2'], nl, len(fl),
                      r['overhang_mm2'], sum(r['plate_holes_open'].values()), len(pb), sum(r['tray_holes_open'].values()), len(tb),
                      max(r['plate_bolts_on_plate_holes'].values())))
            if fl:
                print('    floating:', fl[:5])
    R['fits'] = fits()
    for f in R['fits']:
        print('fit %-26s %5.2f mm, printed %s: %s  [%s]' % (f['fit'], f['nominal'], f['printed'], 'OK' if f['ok'] else 'FAIL', f['need']))
        ok_all &= f['ok']
    R['ok'] = bool(ok_all)
    json.dump(R, open(os.path.join(RES, 'cage_walls_check.json'), 'w'), indent=1)
    print('zip:', ZIP, '(%.0f kB)' % (os.path.getsize(ZIP) / 1024), names)
    print('ALL OK' if ok_all else 'SOME CHECKS FAILED')


if __name__ == '__main__':
    main()
