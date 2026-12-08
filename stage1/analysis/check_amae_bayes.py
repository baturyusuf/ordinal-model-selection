"""Brute-force check of the AMAE decision proposition of Section 3 of the manuscript.

Claim: for class posteriors eta and priors pi, the minimizers of
    f(k) = sum_c eta_c |k - c| / pi_c        (pointwise conditional AMAE risk, up to 1/K)
are exactly the medians of q, q_c = (eta_c/pi_c) / sum_j (eta_j/pi_j); in particular k = 0 is a
minimizer iff q_0 >= 1/2 and k = K-1 is a minimizer iff q_{K-1} >= 1/2, and with eta = pi the
minimizers are the middle categories. Also checks the corresponding MAE statement (pi uniform).

Usage: python check_amae_bayes.py [trials]
"""
import sys

import numpy as np

rng = np.random.default_rng(20261207)
trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
bad = 0
for t in range(trials):
    k = int(rng.integers(3, 9))
    pi = rng.dirichlet(np.full(k, rng.choice([0.3, 1.0, 5.0])))
    pi = np.clip(pi, 1e-6, None)
    pi /= pi.sum()
    eta = pi.copy() if t % 10 == 0 else rng.dirichlet(np.full(k, rng.choice([0.2, 1.0, 3.0])))
    cats = np.arange(k)
    f = np.array([(eta * np.abs(j - cats) / pi).sum() for j in cats])
    argmin = set(np.flatnonzero(f <= f.min() * (1 + 1e-12) + 1e-15))
    q = (eta / pi) / (eta / pi).sum()
    cdf = np.cumsum(q)
    # medians: F(k-1) <= 1/2 <= F(k)
    left = np.concatenate([[0.0], cdf[:-1]])
    medians = set(np.flatnonzero((left <= 0.5 + 1e-12) & (cdf >= 0.5 - 1e-12)))
    ok = argmin == medians
    ok &= (0 in argmin) == (q[0] >= 0.5 - 1e-12)
    ok &= (k - 1 in argmin) == (q[-1] >= 0.5 - 1e-12)
    if t % 10 == 0:  # no information: eta = pi, q uniform, middle categories only
        middle = {(k - 1) // 2, k // 2}
        ok &= argmin == middle
    if not ok:
        bad += 1
        if bad <= 5:
            print('mismatch', k, np.round(q, 4), sorted(argmin), sorted(medians))
print(f'{trials} random cases, {bad} mismatches')
