"""Directional certified shifts (R13). Exploratory; no model is fitted.

R10 shifts both endpoints by the same amount, which raises an endpoint that already meets the floor
and costs QWK. R13 searches three pre-specified directions per candidate: both endpoints, the lowest
category only, the highest category only. Fixed-sequence testing controls the error for any order
fixed in advance (nesting matters only for power), so each (candidate, direction) is tested from the
largest shift down at level delta / (3 M); the certified pair with the largest inner QWK is chosen.
A one-sided shift can move cases from the other endpoint, so its hypotheses need not be nested.

Usage: python shift_directions.py <runs dir> <tasks csv: task,role,source> <out csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE.parent / 'stage3c'))
import shift_rule as SR  # noqa: E402

R0, DELTA = 0.2, 0.10
DIRS = {'both': (1, 1), 'low': (1, 0), 'high': (0, 1)}


def dpred(p, b, d):
    q = np.array(p, dtype=float, copy=True)
    q[:, 0] *= np.exp(b * d[0])
    q[:, -1] *= np.exp(b * d[1])
    return q.argmax(axis=1)


def cert_dir(y, p, k, groups, alpha, d):
    chosen = None
    for b in SR.GRID[::-1]:
        if min(SR.endpoint_bounds(y, dpred(p, b, d), k, groups, alpha)) >= R0:
            chosen = float(b)
        else:
            break
    return chosen


def select13(y, probs, k, groups):
    alpha = DELTA / (len(DIRS) * len(probs))
    best = None
    for j, p in enumerate(probs):
        for dn, d in DIRS.items():
            b = cert_dir(y, p, k, groups, alpha, d)
            if b is None:
                continue
            q = SR.qwk(y, dpred(p, b, d))
            if best is None or q > best[0] + 1e-12:
                best = (q, j, dn, b)
    if best is None:
        j, b, _ = SR.select_shift(y, probs, k, groups, r0=R0, delta=DELTA, certified=True)
        return j, 'both', 0.0, False
    return best[1], best[2], best[3], True


def run(runs, name):
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    y, groups = z['y'], z['groups']
    k, n = int(y.max()) + 1, len(y)
    anyi = zi['inner__po_0_none']
    R, nf = anyi.shape[:2]
    rows = []
    for fam in ('po', 'rf', 'hgb', 'fh'):
        ids = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        outer = {v: np.empty((R, n), dtype=int) for v in ('R10', 'R13')}
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                probs = [zi['inner__' + c][r, f, tr].astype(float) for c in ids]
                j10, b10, f10 = SR.select_shift(y[tr], probs, k, groups[tr], r0=R0, delta=DELTA, certified=True)
                j13, d13, b13, f13 = select13(y[tr], probs, k, groups[tr])
                for v, (j, d, b, flag) in (('R10', (j10, 'both', b10, f10)), ('R13', (j13, d13, b13, f13))):
                    op = dpred(z['candidate__' + ids[j]][r, te], b, DIRS[d])
                    outer[v][r, te] = op
                    rmin = min((op[y[te] == e] == e).mean() for e in (0, k - 1))
                    rows.append({'task': name, 'family': fam, 'rule': v, 'level': 'decision', 'repeat': r, 'fold': f,
                                 'flag': bool(flag), 'direction': d, 'shift': b, 'violation': bool(flag and rmin < R0)})
        for v, o in outer.items():
            per = [(SR.qwk(y, o[r]), min((o[r][y == e] == e).mean() for e in (0, k - 1))) for r in range(R)]
            rows.append({'task': name, 'family': fam, 'rule': v, 'level': 'cell',
                         'qwk': float(np.mean([a for a, _ in per])), 'r_min': float(np.mean([b for _, b in per]))})
    return rows


def main():
    runs, tasks, out = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    prim = tasks[tasks.role == 'primary'].task.tolist()
    parts = Parallel(n_jobs=min(16, len(prim)))(delayed(run)(runs, t) for t in prim)
    d = pd.DataFrame([r for p in parts for r in p])
    d.to_csv(out, index=False)
    dec, cell = d[d.level == 'decision'], d[d.level == 'cell']
    s = dec.groupby('rule').agg(claim_rate=('flag', 'mean'), claims=('flag', 'sum'), violations=('violation', 'sum'),
                                mean_shift=('shift', 'mean'))
    s['V'] = s.violations / s.claims
    s = s.join(cell.groupby('rule')[['qwk', 'r_min']].mean())
    w = cell.pivot_table(index=['task', 'family'], columns='rule', values='qwk')
    s['qwk_gain_vs_R10_max'] = [np.nan, float((w['R13'] - w['R10']).max())]
    s['qwk_gain_vs_R10_min'] = [np.nan, float((w['R13'] - w['R10']).min())]
    print(s.round(3).to_string())
    print(dec[dec.rule == 'R13'].direction.value_counts(normalize=True).round(3).to_dict())


if __name__ == '__main__':
    main()
