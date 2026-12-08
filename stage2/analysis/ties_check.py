"""Stage 2 (B3-iii): strong L2 penalty + balanced weights + argmax tie-breaking towards the lower
category. For the proportional-odds candidates of stage 5 (C = 0.01, 0.1, 1, 10), how often are the
two largest outer probabilities (almost) tied, and does balanced weighting push predictions into the
lowest category beyond its share? Read-only, stored predictions.

Usage: python ties_check.py <study dir> <output dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path(sys.argv[1]) / 'local/validation_m5/runs'
OUT = Path(sys.argv[2])
rows = []
for td in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    z = np.load(td / 'predictions.npz', allow_pickle=False)
    y = z['y']
    k = int(y.max()) + 1
    for h, c in enumerate((0.01, 0.1, 1, 10)):
        for wt in ('none', 'balanced'):
            p = z[f'candidate__po_{h}_{wt}']
            top2 = np.sort(p, axis=2)[:, :, -2:]
            gap = top2[:, :, 1] - top2[:, :, 0]
            pred = p.argmax(axis=2)
            rows.append({'task': td.name, 'k': k, 'C': c, 'weight': wt,
                         'near_tie_1e-6': float((gap < 1e-6).mean()), 'near_tie_1e-3': float((gap < 1e-3).mean()),
                         'pred_share_lowest': float((pred == 0).mean()), 'label_share_lowest': float((y == 0).mean()),
                         'pred_share_highest': float((pred == k - 1).mean()), 'label_share_highest': float((y == k - 1).mean()),
                         'max_prob_median': float(np.median(p.max(axis=2)))})
d = pd.DataFrame(rows)
d.to_csv(OUT / 'ties_po.csv', index=False)
print(d.groupby(['C', 'weight'])[['near_tie_1e-6', 'near_tie_1e-3', 'max_prob_median']].median().round(4))
b = d[(d.C == 0.01) & (d.weight == 'balanced')]
print('C=0.01 balanced: tasks where predicted lowest share > 2x label share and > 0.5:',
      b[(b.pred_share_lowest > 2 * b.label_share_lowest) & (b.pred_share_lowest > 0.5)][['task', 'pred_share_lowest', 'label_share_lowest']].to_string(index=False))
