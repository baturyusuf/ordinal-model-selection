"""Sensitivity of the certified threshold shift (R10) to the floor r0, to delta and to the grid, on the
stored stage-5 predictions (primary tasks). Exploratory; no model is fitted.

Usage: python shift_sens_3a.py <runs dir> <tasks csv> <out csv>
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

VARIANTS = {'base': (0.2, 0.10, SR.GRID), 'r0=0.1': (0.1, 0.10, SR.GRID), 'r0=0.3': (0.3, 0.10, SR.GRID),
            'delta=0.05': (0.2, 0.05, SR.GRID), 'delta=0.20': (0.2, 0.20, SR.GRID),
            'grid 0..2': (0.2, 0.10, np.round(np.arange(0, 2.0001, 0.25), 2)),
            'grid step 0.1': (0.2, 0.10, np.round(np.arange(0, 4.0001, 0.1), 2))}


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
        for vname, (r0, delta, grid) in VARIANTS.items():
            SR.GRID = grid
            outer = np.empty((R, n), dtype=int)
            for r in range(R):
                for f in range(nf):
                    te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                    tr = np.setdiff1d(np.arange(n), te)
                    probs = [zi['inner__' + c][r, f, tr].astype(float) for c in ids]
                    j, b, flag = SR.select_shift(y[tr], probs, k, groups[tr], r0=r0, delta=delta, certified=True)
                    op = SR.shift_pred(z['candidate__' + ids[j]][r, te], b)
                    outer[r, te] = op
                    rmin_fold = min((op[y[te] == e] == e).mean() for e in (0, k - 1))
                    rows.append({'task': name, 'family': fam, 'variant': vname, 'r0': r0, 'level': 'decision',
                                 'repeat': r, 'fold': f, 'flag': flag, 'shift': b,
                                 'violation': bool(flag and rmin_fold < r0)})
            per = []
            for r in range(R):
                p = outer[r]
                per.append((SR.qwk(y, p), min((p[y == e] == e).mean() for e in (0, k - 1))))
            rows.append({'task': name, 'family': fam, 'variant': vname, 'r0': r0, 'level': 'cell',
                         'qwk': float(np.mean([v[0] for v in per])), 'r_min': float(np.mean([v[1] for v in per]))})
    SR.GRID = VARIANTS['base'][2]
    return rows


def main():
    runs, tasks, out = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    prim = tasks[tasks.role == 'primary'].task.tolist()
    parts = Parallel(n_jobs=min(16, len(prim)))(delayed(run)(runs, t) for t in prim)
    d = pd.DataFrame([r for p in parts for r in p])
    d.to_csv(out, index=False)
    dec = d[d.level == 'decision']
    cell = d[d.level == 'cell']
    s = dec.groupby('variant').agg(claim_rate=('flag', 'mean'), claims=('flag', 'sum'), violations=('violation', 'sum'),
                                   mean_shift=('shift', 'mean'))
    s['V'] = s.violations / s.claims
    s = s.join(cell.groupby('variant')[['qwk', 'r_min']].mean())
    print(s.round(3).to_string())


if __name__ == '__main__':
    main()
