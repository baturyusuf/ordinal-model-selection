"""The price of endpoint protection: QWK and endpoint recall of the QWK-selected candidate as its
decision rule is shifted towards the endpoints (equation (eq:shift) of the manuscript). Exploratory;
no model is fitted.

For every task x family x repeat x outer fold, the candidate with the largest inner QWK (R1) is taken;
its outer probabilities are shifted by b on the grid of shift_rule.py and decoded by argmax. Pooled
outer predictions give QWK, the smaller endpoint recall and the mean endpoint recall per repeat.
On the inner (validation) predictions the cluster-adjusted lower bound of the smaller endpoint recall
at level delta/8 is recorded as well.

Usage: python operating_curve.py <runs dir> <tasks csv: task,role,source> <out csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE.parent / 'stage3c'))
from shift_rule import GRID, endpoint_bounds, qwk, shift_pred  # noqa: E402

DELTA, M = 0.10, 8


def task_curve(runs, name):
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    y, groups = z['y'], z['groups']
    k, n = int(y.max()) + 1, len(y)
    anyi = zi['inner__po_0_none']
    R, nf = anyi.shape[:2]
    rows = []
    for fam in ('po', 'rf', 'hgb', 'fh'):
        ids = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        outer = {b: np.empty((R, n), dtype=int) for b in GRID}
        lcb = {b: [] for b in GRID}
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                ip = {c: zi['inner__' + c][r, f, tr].astype(float) for c in ids}
                q = [qwk(y[tr], ip[c].argmax(axis=1)) for c in ids]
                c = ids[int(np.argmax(q))]
                op = z['candidate__' + c][r, te]
                for b in GRID:
                    outer[b][r, te] = shift_pred(op, b)
                    lcb[b].append(min(endpoint_bounds(y[tr], shift_pred(ip[c], b), k, groups[tr], DELTA / M)))
        for b in GRID:
            per = []
            for r in range(R):
                p = outer[b][r]
                rec = [(p[y == e] == e).mean() for e in (0, k - 1)]
                per.append((qwk(y, p), min(rec), np.mean(rec)))
            rows.append({'task': name, 'family': fam, 'b': float(b), 'qwk': float(np.mean([v[0] for v in per])),
                         'r_min': float(np.mean([v[1] for v in per])), 'r_end': float(np.mean([v[2] for v in per])),
                         'inner_lcb_min': float(np.mean(lcb[b]))})
    return rows


def main():
    runs, tasks, out = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    parts = Parallel(n_jobs=min(16, len(tasks)))(delayed(task_curve)(runs, t) for t in tasks.task)
    d = pd.DataFrame([r for p in parts for r in p]).merge(tasks, on='task')
    base = d[d.b == 0].set_index(['task', 'family'])[['qwk', 'r_min', 'r_end']]
    d = d.join(base, on=['task', 'family'], rsuffix='_b0')
    d['d_qwk'] = d.qwk - d.qwk_b0
    d['d_rmin'] = d.r_min - d.r_min_b0
    d.to_csv(out, index=False)
    s = d[d.role == 'primary'].groupby('b')[['d_qwk', 'd_rmin', 'r_min', 'inner_lcb_min']].mean()
    print(s.round(3).to_string())


if __name__ == '__main__':
    main()
