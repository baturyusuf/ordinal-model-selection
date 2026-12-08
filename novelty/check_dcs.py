"""Numerical checks of the decoupled certified shift on random instances. No data, no fitting.

(a) dec_pred(p, b, b) equals shift_rule.shift_pred(p, b);
(b) the decision region of endpoint 0 does not depend on bK, that of endpoint K-1 not on b0;
(c) each region grows with its own shift.

Usage: python check_dcs.py [instances]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE.parent / 'stage3c'))
import shift_rule as SR  # noqa: E402
from decoupled_shift import GRID, dec_pred  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(20261209)
bad = {'a': 0, 'b': 0, 'c': 0}
for _ in range(N):
    k = int(rng.integers(3, 12))
    n = int(rng.integers(5, 60))
    p = rng.dirichlet(np.full(k, rng.choice([0.2, 1.0, 5.0])), size=n)
    if rng.random() < 0.3:  # ties
        p = np.round(p, 1) + 1e-9
    for b in GRID:
        bad['a'] += int(not np.array_equal(dec_pred(p, b, b), SR.shift_pred(p, b)))
    u, v, w = rng.choice(GRID, 3)
    lo, hi = min(u, v), max(u, v)
    r0 = dec_pred(p, u, w) == 0
    bad['b'] += int(not np.array_equal(r0, dec_pred(p, u, v) == 0))
    bad['b'] += int(not np.array_equal(dec_pred(p, w, u) == k - 1, dec_pred(p, v, u) == k - 1))
    bad['c'] += int(np.any((dec_pred(p, lo, w) == 0) & ~(dec_pred(p, hi, w) == 0)))
    bad['c'] += int(np.any((dec_pred(p, w, lo) == k - 1) & ~(dec_pred(p, w, hi) == k - 1)))
print(N, 'instances; violations:', bad)
