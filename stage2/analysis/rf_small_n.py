"""Stage 2 counterexample search (B3-ii): can class-balanced weighting of a random forest lower the
recall of the rarest category, and how often, as a function of class shares, sample size and signal?
Prior correction of the unweighted forest is the reference (it cannot lower that recall).

Latent Gaussian model of the manuscript's simulation (five N(0,1) covariates, beta ~ (1, .7, -.4, 0, 0),
signal lambda), K = 3 categories from population thresholds. Random forest as in the study (100 trees,
min_samples_leaf = 2, unlimited depth), same random_state for the weighted and unweighted forest.
The rarest category is defined on each training sample. Test sets of 5000 cases.

Usage: python rf_small_n.py <output dir> [replications]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier

OUT = Path(sys.argv[1])
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
BETA = np.array([1, .7, -.4, 0, 0]) / np.linalg.norm([1, .7, -.4, 0, 0])
SHARES = {'near_balanced': (0.32, 0.33, 0.35), 'moderate': (0.20, 0.30, 0.50), 'rare_low': (0.05, 0.35, 0.60)}


def draw(n, lam, cuts, rng):
    x = rng.standard_normal((n, 5))
    z = (lam * x @ BETA + rng.standard_normal(n)) / np.sqrt(lam ** 2 + 1)
    return x, np.searchsorted(cuts, z)


def one(scen, n, lam, rep):
    rng = np.random.default_rng([20261207, rep, int(n), int(lam * 10), list(SHARES).index(scen)])
    cuts = norm.ppf(np.cumsum(SHARES[scen])[:-1])
    xtr, ytr = draw(n, lam, cuts, rng)
    if len(np.unique(ytr)) < 3:
        return None
    xte, yte = draw(5000, lam, cuts, rng)
    pi = np.bincount(ytr, minlength=3) / n
    e = int(np.argmin(pi))
    kw = dict(n_estimators=100, min_samples_leaf=2, max_depth=None, n_jobs=1, random_state=rep)
    pu = RandomForestClassifier(**kw).fit(xtr, ytr).predict_proba(xte)
    pw = RandomForestClassifier(class_weight='balanced', **kw).fit(xtr, ytr).predict_proba(xte)
    pred = {'U': pu.argmax(1), 'PC': (pu / pi).argmax(1), 'W': pw.argmax(1)}
    rec = {a: float((p[yte == e] == e).mean()) for a, p in pred.items()}
    return {'scenario': scen, 'n': n, 'lambda': lam, 'rep': rep, 'rarest': e, 'k_share_rarest': 3 * pi[e],
            'dW': rec['W'] - rec['U'], 'dPC': rec['PC'] - rec['U'],
            'dis_W_PC': float((pred['W'] != pred['PC']).mean())}


jobs = [(s, n, lam, r) for s in SHARES for n in (150, 1500) for lam in (0.5, 2.0) for r in range(REPS)]
rows = [x for x in Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs) if x is not None]
d = pd.DataFrame(rows)
d.to_csv(OUT / 'rf_small_n.csv', index=False)
g = d.groupby(['scenario', 'n', 'lambda']).agg(reps=('dW', 'size'), p_W_lowers=('dW', lambda v: float((v < -1e-12).mean())),
                                                 p_PC_lowers=('dPC', lambda v: float((v < -1e-12).mean())),
                                                 mean_dW=('dW', 'mean'), mean_dPC=('dPC', 'mean'),
                                                 median_dis_W_PC=('dis_W_PC', 'median')).reset_index()
g.to_csv(OUT / 'rf_small_n_summary.csv', index=False)
print(g.round(3).to_string(index=False))
