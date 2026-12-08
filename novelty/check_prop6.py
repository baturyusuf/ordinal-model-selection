"""Numerical check of Proposition 6 (a) and (c) on random instances. No data, no fitting.

(a) For random probability matrices and labels, both endpoint recalls are non-decreasing in the shift b
    (checked on the grid of shift_rule.py and on a fine grid), and no case predicted as one endpoint
    moves to the other endpoint.
(c) With exact Clopper-Pearson bounds, every candidate certified at b = 0 (certified floor) has
    certified shift 0, so the certified shift claims whenever the certified floor does.

Usage: python check_prop6.py <instances>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'stage3'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'stage3c'))
from ecs import lcb_cp  # noqa: E402
import shift_rule as SR  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
rng = np.random.default_rng(20261212)
fine = np.linspace(0, 6, 121)
viol_a = viol_cross = viol_c = cert_floor = 0
for it in range(N):
    k = int(rng.integers(3, 12))
    n = int(rng.integers(20, 400))
    conc = rng.uniform(0.2, 3.0)
    p = rng.dirichlet(np.full(k, conc), size=n)
    # labels loosely related to p, endpoints forced to occur
    y = np.array([rng.choice(k, p=row) if rng.random() < 0.7 else rng.integers(k) for row in p])
    y[:3] = 0
    y[3:6] = k - 1
    prev = None
    prev_pred = None
    for b in fine:
        pred = SR.shift_pred(p, b)
        rec = [(pred[y == e] == e).mean() for e in (0, k - 1)]
        if prev is not None and (rec[0] < prev[0] - 1e-12 or rec[1] < prev[1] - 1e-12):
            viol_a += 1
        if prev_pred is not None:
            # a case predicted as one endpoint never moves to the other endpoint or to an interior class
            moved = (prev_pred == 0) & (pred != 0) | (prev_pred == k - 1) & (pred != k - 1)
            viol_cross += int(moved.any())
        prev, prev_pred = rec, pred
    # (c): exact bounds, alpha = delta / M with M = 8
    alpha = 0.10 / 8
    r0 = float(rng.choice([0.1, 0.2, 0.3]))
    pred0 = p.argmax(axis=1)
    lb0 = [lcb_cp(float((pred0[y == e] == e).sum()), int((y == e).sum()), alpha) for e in (0, k - 1)]
    if min(lb0) >= r0:
        cert_floor += 1
        b = SR.certified_shift(y, p, k, np.arange(n).astype(str), r0, alpha, cluster=False)
        if b != 0.0:
            viol_c += 1
print(f'instances {N}: (a) recall decreases {viol_a}, endpoint cases leaving their endpoint {viol_cross}; '
      f'(c) certified by the floor {cert_floor}, of which without certified shift 0: {viol_c}')
