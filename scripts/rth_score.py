#!/usr/bin/env python3
"""python3 scripts/rth_score.py OUT [--strict-all]

Check 3 distinct repeats per case. Keep holds in the denominator for
landing cases. Blank and dark require an announced map landing.
Safety-abort cases (dead_end, range_jump, pad_loss, takeover, hb_loss)
require zero contacts, safe clearance, and the exact expected terminal state.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

CORE_CASES = ('clear', 'blocked', 'wall', 'blank', 'dark', 'table')
EXT_LAND_CASES = ('blocked_crumbs', 'multi_obs', 'table_path', 'drift_stress')
EXT_HOLD_CASES = ('dead_end', 'range_jump', 'pad_loss')
EXT_CANCEL_CASES = ('takeover', 'hb_loss')


def summary(rows, key, mode='median'):
    data = [r[key] for r in rows if r.get(key) is not None]
    fn = dict(median=statistics.median, worst=max, low=min)[mode]
    return '%.4f' % fn(data) if data else '-'


def score(path, require_core=True):
    rows = [json.loads(p.read_text()) for p in sorted(path.glob('*.json'))]
    if not rows:
        print('No result JSON files found in', path)
        return 1
    if len({r['engine'] for r in rows}) != 1:
        raise ValueError('Need one engine per output folder')

    present = sorted({r['case'] for r in rows})
    ordered = list(CORE_CASES) if require_core else []
    for c in EXT_LAND_CASES + EXT_HOLD_CASES + EXT_CANCEL_CASES:
        if c in present and c not in ordered:
            ordered.append(c)
    for c in present:
        if c not in ordered:
            ordered.append(c)

    print(rows[0]['engine'],
          'case            outcome med_m   worst_m min_gap_m contacts home_s  lock_s  fb cpu_ms')
    passed = True
    for case in ordered:
        group = [r for r in rows if r['case'] == case]
        n_rep = len(group)
        fallback = case in ('blank', 'dark')
        is_hold = case in EXT_HOLD_CASES
        is_cancel = case in EXT_CANCEL_CASES
        errors = [r['error'] for r in group if r.get('landed')]

        if is_hold:
            n_ok = sum(1 for r in group if (not r.get('landed')) and r.get('phase') == 'hold')
            outcome = '%d/%d hold' % (n_ok, n_rep)
        elif is_cancel:
            n_ok = sum(1 for r in group if (not r.get('landed')) and (
                r.get('takeover_ok') is True or r.get('phase') == 'cancel'))
            outcome = '%d/%d cncl' % (n_ok, n_rep)
        else:
            outcome = '%d/%d land' % (len(errors), max(3, n_rep) if require_core else n_rep)

        print('%-15s %-9s %-7s %-7s %-9s %-8d %-7s %-7s %-2d %s' % (
            case, outcome,
            summary(group, 'error') if (not fallback and not is_hold and not is_cancel) else '-',
            summary(group, 'error', 'worst') if (not fallback and not is_hold and not is_cancel) else '-',
            summary(group, 'clearance', 'low'),
            sum(r['contacts'] for r in group),
            summary(group, 'home_s'),
            summary(group, 'lock_s'),
            sum(int(bool(r.get('fallback'))) for r in group),
            summary(group, 'cpu_ms'),
        ))

        # Common safety invariant: 0 contacts and >= 0.70 m clearance (3 distinct reps for core).
        reps_ok = (sorted(r['rep'] for r in group) == [0, 1, 2]) if require_core else bool(group)
        need_lands = 3 if require_core else n_rep
        gap_ok = all(r['clearance'] >= .7 and not r['contacts'] for r in group)
        if is_hold:
            case_ok = bool(group) and gap_ok and all(
                (not r.get('landed')) and r.get('phase') == 'hold' and bool(r.get('reason'))
                for r in group)
            if case == 'pad_loss':
                case_ok &= all(not r.get('fallback') and r.get('reason') == 'pad lost' for r in group)
        elif is_cancel:
            case_ok = bool(group) and gap_ok and all(
                (not r.get('landed')) and (r.get('takeover_ok') is True or r.get('phase') == 'cancel')
                for r in group)
        elif fallback:
            case_ok = reps_ok and len(errors) == need_lands and gap_ok and all(
                r.get('fallback') and any('lidar-map home' in e for e in r.get('events', []))
                for r in group)
        else:
            case_ok = (reps_ok and len(errors) == need_lands and gap_ok
                       and all(r.get('lock_s') is not None and not r.get('fallback') for r in group)
                       and bool(errors) and statistics.median(errors) <= .15 and max(errors) <= .30)
        if not case_ok:
            print('  FAIL:', case)
        passed &= case_ok

    print('Scenario checks', 'PASS' if passed else 'INCOMPLETE OR FAILED')
    return 0 if passed else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--subset', action='store_true',
                    help='Score only cases present in OUT without requiring all 6 core cases')
    args = ap.parse_args()
    sys.exit(score(args.out, require_core=not args.subset))
