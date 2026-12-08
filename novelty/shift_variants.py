"""The price of the Bonferroni split in the certified shift. Exploratory; no model is fitted.

R10 tests every candidate at delta/M, so that any selection among the certified candidates is covered.
R12 certifies only the candidate chosen by inner QWK (R1), at level delta, ignoring that the candidate
was chosen on the same validation data. If R12's claims failed on the outer folds far more often than
delta, the split is necessary; if not, it is mainly a price in power.

Usage: python shift_variants.py <runs dir> <tasks csv: task,role,source> <out csv>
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
        outer = {v: np.empty((R, n), dtype=int) for v in ('R10', 'R12')}
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                probs = [zi['inner__' + c][r, f, tr].astype(float) for c in ids]
                res = {'R10': SR.select_shift(y[tr], probs, k, groups[tr], r0=R0, delta=DELTA, certified=True)}
                q = [SR.qwk(y[tr], p.argmax(axis=1)) for p in probs]
                j1 = int(np.argmax(q))
                b1 = SR.certified_shift(y[tr], probs[j1], k, groups[tr], R0, DELTA)
                res['R12'] = (j1, b1 if b1 is not None else 0.0, b1 is not None)
                for v, (j, b, flag) in res.items():
                    op = SR.shift_pred(z['candidate__' + ids[j]][r, te], b)
                    outer[v][r, te] = op
                    rmin = min((op[y[te] == e] == e).mean() for e in (0, k - 1))
                    rows.append({'task': name, 'family': fam, 'rule': v, 'level': 'decision', 'repeat': r, 'fold': f,
                                 'flag': bool(flag), 'shift': b, 'violation': bool(flag and rmin < R0)})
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
    print(s.round(3).to_string())


if __name__ == '__main__':
    main()
