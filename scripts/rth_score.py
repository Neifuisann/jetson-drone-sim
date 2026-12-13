#!/usr/bin/env python3
"""python3 scripts/rth_score.py OUT

Check 3 distinct repeats per case. Keep holds in the denominator. Blank
and dark require an announced map landing. No incomplete batch passes.
"""
import json
import statistics
import sys
from pathlib import Path

CASES = ('clear', 'blocked', 'wall', 'blank', 'dark', 'table')


def summary(rows, key, mode='median'):
    data = [r[key] for r in rows if r[key] is not None]
    fn = dict(median=statistics.median, worst=max, low=min)[mode]
    return '%.4f' % fn(data) if data else '-'


def score(path):
    rows = [json.loads(p.read_text()) for p in sorted(path.glob('*.json'))]
    if len({r['engine'] for r in rows}) != 1:
        raise ValueError('Need one engine per output folder')
    print(rows[0]['engine'], 'landings/3 median_m worst_m min_gap_m contacts home_s lock_s fallback cpu_ms')
    passed = True
    for case in CASES:
        group = [r for r in rows if r['case'] == case]
        fallback = case in ('blank', 'dark')
        errors = [r['error'] for r in group if r['landed']]
        print(case, '%d/3' % len(errors), summary(group, 'error') if not fallback else '-',
              summary(group, 'error', 'worst') if not fallback else '-',
              summary(group, 'clearance', 'low'), sum(r['contacts'] for r in group),
              summary(group, 'home_s'), summary(group, 'lock_s'),
              sum(r['fallback'] for r in group), summary(group, 'cpu_ms'))
        passed &= sorted(r['rep'] for r in group) == [0, 1, 2] and len(errors) == 3
        passed &= all(r['clearance'] >= .7 and not r['contacts'] for r in group)
        if fallback:
            passed &= all(r['fallback'] and any('lidar-map home' in e for e in r['events']) for r in group)
        else:
            passed &= all(r['lock_s'] is not None and not r['fallback'] for r in group)
            passed &= bool(errors) and statistics.median(errors) <= .15 and max(errors) <= .30
    print('Scenario checks', 'PASS' if passed else 'INCOMPLETE OR FAILED')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(score(Path(sys.argv[1])))
