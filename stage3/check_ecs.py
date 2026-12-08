"""Numerical checks of the certified rule (Proposition 5 of the manuscript) and of the bounds.

1. Holdout guarantee: M fixed candidates with known endpoint recalls (some below r0), validation
   cases drawn independently; the probability that any certified candidate has a true minimum
   endpoint recall below r0 must be <= delta. Many configurations, 20000 draws each.
2. Exact bound coverage: P(L <= p) >= 1 - alpha for binomial data.
3. Cluster-adjusted bound: equals the exact bound up to g/(g-1) when every group has one case, and
   keeps coverage for intra-cluster correlated data where the naive bound does not.

Usage: python check_ecs.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecs import lcb_cluster, lcb_cp  # noqa: E402

rng = np.random.default_rng(20261207)
R0, DELTA = 0.2, 0.10

# 1. guarantee of the certified set
worst = 0.0
for cfg in range(40):
    M = int(rng.integers(2, 13))
    true = rng.uniform(0.05, 0.6, size=(M, 2))
    true[rng.random(M) < 0.5, rng.integers(0, 2)] = rng.uniform(0.12, 0.199)   # near-miss candidates
    n = rng.integers(8, 120, size=2)
    alpha = DELTA / M
    bad = np.min(true, axis=1) < R0
    fails = 0
    draws = 4000
    for _ in range(draws):
        x = rng.binomial(n[None, :], true)
        lcb = np.array([[lcb_cp(x[j, e], n[e], alpha) for e in (0, 1)] for j in range(M)])
        cert = np.min(lcb, axis=1) >= R0
        fails += bool(np.any(cert & bad))
    worst = max(worst, fails / draws)
print(f'1. max over 40 configurations of P(some certified candidate violates r0): {worst:.4f} (delta = {DELTA})')

# 2. coverage of the exact bound
cov = []
for p in (0.05, 0.2, 0.5, 0.8):
    for n in (10, 40, 200):
        x = rng.binomial(n, p, size=5000)
        cov.append(np.mean([lcb_cp(v, n, 0.05) <= p for v in x]))
print(f'2. min coverage of the exact bound at nominal 0.95: {min(cov):.4f}')

# 3. cluster bound
x = rng.binomial(1, 0.3, size=200).astype(float)
a = lcb_cp(x.sum(), 200, 0.05)
b = lcb_cluster(x, np.ones(200), 0.05)
print(f'3a. singleton groups: exact {a:.4f}, cluster {b:.4f}')
cov_naive, cov_cl = [], []
for _ in range(3000):
    g = 25
    size = rng.integers(2, 10, size=g)
    pg = np.clip(rng.beta(2, 6, size=g), 0, 1)          # intra-cluster correlation, mean 0.25
    xg = rng.binomial(size, pg).astype(float)
    cov_naive.append(lcb_cp(xg.sum(), size.sum(), 0.05) <= 0.25)
    cov_cl.append(lcb_cluster(xg, size.astype(float), 0.05) <= 0.25)
print(f'3b. clustered data, nominal 0.95: naive coverage {np.mean(cov_naive):.3f}, cluster-adjusted {np.mean(cov_cl):.3f}')
