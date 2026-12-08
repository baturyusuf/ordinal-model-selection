"""How far does refitting move endpoint recall? Exploratory; no model is fitted.

The certificate of R7/R10 is computed from inner out-of-fold predictions (models trained on half of
the outer-training data), but the deployed model is refitted on the whole outer-training data. For
every candidate (all 32, so no selection is involved) and every repeat x outer fold, this compares
the inner out-of-fold endpoint recall with the outer-test endpoint recall of the refitted model.

Usage: python refit_gap.py <runs dir> <out csv> [<task ...>]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

runs, out = Path(sys.argv[1]), Path(sys.argv[2])
names = sys.argv[3:] or sorted(p.name for p in runs.iterdir() if (p / 'predictions.npz').exists())
rows = []
for name in names:
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    y = z['y']
    k = int(y.max()) + 1
    n = len(y)
    cands = [c[len('candidate__'):] for c in z.files if c.startswith('candidate__')]
    anyi = zi['inner__' + cands[0]]
    R, nf = anyi.shape[:2]
    for c in cands:
        ip_all, op_all = zi['inner__' + c], z['candidate__' + c]
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                ip = ip_all[r, f, tr].astype(float).argmax(axis=1)
                op = op_all[r, te].argmax(axis=1)
                for side, e in (('low', 0), ('high', k - 1)):
                    mi, mo = y[tr] == e, y[te] == e
                    rows.append({'task': name, 'candidate': c, 'family': c.split('_')[0], 'weight': c.split('_')[-1],
                                 'repeat': r, 'fold': f, 'endpoint': side, 'k': k,
                                 'n_inner': int(mi.sum()), 'n_outer': int(mo.sum()),
                                 'recall_inner': float((ip[mi] == e).mean()), 'recall_outer': float((op[mo] == e).mean())})
d = pd.DataFrame(rows)
d['gap'] = d.recall_outer - d.recall_inner
d.to_csv(out, index=False)
print(d.groupby('family').gap.describe().round(3).to_string())
print('overall mean gap', round(d.gap.mean(), 4), 'median', round(d.gap.median(), 4))
