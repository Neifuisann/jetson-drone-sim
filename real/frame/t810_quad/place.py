"""Where can an arm holder sit on the measured T810 plates? Sweep arm angle and radial position.

Holder local frame: s along the arm from the holder's inner end (outwards), l lateral (left +).
For each placement, the four arms are the mirror images of the first-quadrant arm (the plates
are mirror-symmetric, so one arm decides all four).
Checks per plate (top and bottom both get drilled):
  ligament   carbon between each new hole and the nearest edge/hole/cutout (want >= 2.5 mm)
  reuse      new hole within 0.35 mm of an existing hole of both plates -> no drilling there
  support    share of the holder footprint that sits on carbon
  nut        footprint must not sit on a gold/silver nut flange (bottom plate)
"""
import numpy as np
import shapely.geometry as sg, shapely.affinity as sa, shapely.ops as so
import plates

PLATES = {n: plates.load(n) for n in ('top', 'bot')}
SOLID = {n: plates.solid(n) for n in ('top', 'bot')}
OUTLINE_CUT = {n: PLATES[n]['outline'].difference(PLATES[n]['cutouts']) for n in ('top', 'bot')}
NUTS = [h for h in PLATES['bot']['holes'] if 'nut' in h['kind']]
DRILL = 3.2  # mm, M3 clearance in carbon

BATOC1 = dict(
    name='batoc1 (yours)',
    bolts=[(9.90, 10.21, 3.2), (9.90, -10.21, 3.2), (30.0, 11.79, 3.2), (30.0, -11.79, 3.2)],
    # block footprint (trapezoid) + the sleeve's contact strip is ignored (line contact)
    foot=[(0, -13.95), (37.8, -17.55), (37.8, 17.55), (0, 13.95)],
    length=60.4, tube_stop=4.6,
)


def to_plate(s, l, s0, th):
    u = np.array([np.cos(th), np.sin(th)]); v = np.array([-np.sin(th), np.cos(th)])
    return (s0 + s) * u + l * v


def footprint(holder, s0, th):
    return sg.Polygon([to_plate(s, l, s0, th) for s, l in holder['foot']])


def existing_holes(name):
    return [(h['x'], h['y'], h['d']) for h in PLATES[name]['holes']]


def evaluate(holder, s0, th_deg):
    th = np.radians(th_deg)
    res = dict(s0=s0, th=th_deg, lig={}, reuse=0, support={}, nut_clash=False, ok=True)
    pts = [to_plate(s, l, s0, th) for s, l, d in holder['bolts']]
    for n in ('top', 'bot'):
        ligs = []
        ex = existing_holes(n)
        for (x, y), (s, l, d) in zip(pts, holder['bolts']):
            # reuse an existing hole?
            dd = [np.hypot(x - hx, y - hy) for hx, hy, hd in ex]
            if dd and min(dd) < 0.35:
                ligs.append(99.0)
                continue
            p = sg.Point(x, y)
            if not SOLID[n].contains(p):
                ligs.append(-9.0)
                continue
            ligs.append(SOLID[n].exterior.distance(p) if False else SOLID[n].boundary.distance(p) - d / 2)
        res['lig'][n] = ligs
        fp = footprint(holder, s0, th)
        res['support'][n] = fp.intersection(OUTLINE_CUT[n]).area / fp.area
    # reuse counts only when both plates have the hole
    for (x, y) in pts:
        if all(min(np.hypot(x - hx, y - hy) for hx, hy, hd in existing_holes(n)) < 0.35 for n in ('top', 'bot')):
            res['reuse'] += 1
    fp = footprint(holder, s0, th)
    for h in NUTS:
        if fp.distance(sg.Point(h['x'], h['y'])) < plates.NUT_FLANGE[h['kind']] / 2 + 0.5:
            res['nut_clash'] = True
    res['minlig'] = min(min(v) for v in res['lig'].values())
    res['minsup'] = min(res['support'].values())
    return res


def sweep(holder, s_range=np.arange(30, 112, 1.0), th_range=np.arange(40, 50.01, 0.5)):
    out = []
    for th in th_range:
        for s0 in s_range:
            out.append(evaluate(holder, s0, th))
    return out


if __name__ == '__main__':
    R = sweep(BATOC1)
    good = [r for r in R if r['minlig'] >= 2.5 and not r['nut_clash']]
    print('batoc1: placements with all 8 new holes (4 per plate) >= 2.5 mm ligament, no nut clash:', len(good), 'of', len(R))
    for th in (45.0,):
        print(' theta 45: s0, min ligament top/bot, support top/bot, nut clash')
        for r in R:
            if r['th'] == th and r['s0'] % 2 == 0:
                print('   s0 %5.1f  lig top %5.1f bot %5.1f  sup top %.2f bot %.2f  nut %s' % (
                    r['s0'], min(r['lig']['top']), min(r['lig']['bot']), r['support']['top'], r['support']['bot'], r['nut_clash']))
