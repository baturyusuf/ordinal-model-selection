"""Does refitting explain why Neyman-Pearson thresholds failed more often than the certified shift under
nested cross-validation? Simulation, exploratory.

Nested design of sim_shift_3b.py (latent Gaussian model, K = 5, endpoint shares 0.03 and 0.08, signal 1
and 2, proportional odds and random forest, 3 outer and 2 inner folds, 1500 cases as there and 600 cases
as a harder setting, independent cases,
exact Clopper-Pearson bounds, r0 = 0.2, delta = 0.10, the four base candidates). Rules: R7 (certified
floor), R10 (certified shift) and NP (umbrella thresholds per endpoint at delta/(2M), as in
compare_baselines.py), each decided on the inner out-of-fold predictions. Each decision is evaluated on
20000 test cases in two ways:
  refit:    the selected configuration refitted on the whole outer training set, as in the study;
  no refit: the two inner-fold models of the selected configuration, which produced the inner
            out-of-fold predictions; the true endpoint recall is the mean of their two true recalls.
A claim fails in truth when the true smaller endpoint recall is below r0.

Usage: python sim_np_refit.py <out csv> <PO source dir> [reps]
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE.parent / 'stage3c'))
from compare_baselines import np_pred, umbrella  # noqa: E402
from ecs import candidate_stats, select  # noqa: E402
from shift_rule import qwk, select_shift, shift_pred  # noqa: E402

OUT, POSRC = Path(sys.argv[1]), sys.argv[2]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 100
BETA = np.array([1, .7, -.4, 0, 0]) / np.linalg.norm([1, .7, -.4, 0, 0])
R0, DELTA, NTEST = 0.2, 0.10, 20000
BASE = ['0_none', '0_balanced', '1_none', '1_balanced']


def shares(k, p):
    mid = (1 - 2 * p) / (k - 2)
    return np.array([p] + [mid] * (k - 2) + [p])


def draw(n, lam, cuts, rng):
    x = rng.standard_normal((n, 5))
    z = (lam * x @ BETA + rng.standard_normal(n)) / np.sqrt(lam ** 2 + 1)
    return x, np.searchsorted(cuts, z)


def make(fam, h, weight, seed):
    from sklearn.ensemble import RandomForestClassifier
    cw = 'balanced' if weight else None
    if fam == 'po':
        if POSRC not in sys.path:
            sys.path.insert(0, POSRC)
        from src.models.ordinal_models_v3 import ProportionalOddsClassifier
        return ProportionalOddsClassifier(C=(0.1, 1.0)[h], class_weight=cw)
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_depth=(4, None)[h], class_weight=cw,
                                  n_jobs=1, random_state=seed)


def fit_probs(fam, xtr, ytr, xs, k, seed):
    out = {}
    for h in (0, 1):
        for wname, wt in (('none', False), ('balanced', True)):
            m = make(fam, h, wt, seed).fit(xtr, ytr)
            if not np.array_equal(np.asarray(m.classes_), np.arange(k)):
                raise ValueError('class universe')
            out[f'{h}_{wname}'] = [m.predict_proba(x) for x in xs]
    return out


def recalls(y, pred, k):
    return np.array([(pred[y == e] == e).mean() for e in (0, k - 1)])


def decide(yv, pv, k, pi):
    """Decisions on the inner out-of-fold predictions: rule -> (candidate, kind, parameters, claim)."""
    stats = {}
    for c in BASE:
        s = candidate_stats(yv, pv[c].argmax(axis=1), k)
        s['ends_share'] = (pi[0], pi[-1])
        stats[c] = s
    out = {}
    j, flag = select('cert', [stats[c] for c in BASE], r0=R0, delta=DELTA, cluster=False)
    out['R7'] = (BASE[j], 'shift', 0.0, flag is True)
    g = np.arange(len(yv)).astype(str)
    j, b, flag = select_shift(yv, [pv[c] for c in BASE], k, g, r0=R0, delta=DELTA, certified=True, cluster=False)
    out['R10'] = (BASE[j], 'shift', b, flag is True)
    level = DELTA / (2 * len(BASE))
    best = None
    for c in BASE:
        p = pv[c]
        t0, tk = umbrella(p[yv == 0, 0], R0, level), umbrella(p[yv == k - 1, -1], R0, level)
        if t0 is None or tk is None:
            continue
        q = qwk(yv, np_pred(p, t0, tk))
        if best is None or q > best[0] + 1e-12:
            best = (q, c, t0, tk)
    if best is None:
        c = BASE[int(np.argmax([qwk(yv, pv[c].argmax(axis=1)) for c in BASE]))]
        out['NP'] = (c, 'argmax', None, False)
    else:
        out['NP'] = (best[1], 'np', (best[2], best[3]), True)
    return out


def apply(kind, par, p):
    if kind == 'np':
        return np_pred(p, *par)
    if kind == 'shift':
        return shift_pred(p, par)
    return p.argmax(axis=1)


def nested_rep(cell, rep):
    from sklearn.model_selection import StratifiedKFold
    k, p, lam, fam, n = cell
    cuts = norm.ppf(np.cumsum(shares(k, p))[:-1])
    xte, yte = draw(NTEST, lam, cuts, np.random.default_rng([8, k, int(p * 100), int(lam * 10)]))
    seed = [20261208, k, int(p * 100), int(lam * 10), ['po', 'rf'].index(fam), rep] + ([] if n == 1500 else [n])
    x, y = draw(n, lam, cuts, np.random.default_rng(seed))
    rows = []
    for f, (tr, _) in enumerate(StratifiedKFold(3, shuffle=True, random_state=rep).split(x, y)):
        xtr, ytr = x[tr], y[tr]
        if len(np.unique(ytr)) < k:
            continue
        pi = np.bincount(ytr, minlength=k) / len(ytr)
        oof = {c: np.zeros((len(tr), k)) for c in BASE}
        inner_test = {c: [] for c in BASE}
        ok = True
        for a, b in StratifiedKFold(2, shuffle=True, random_state=rep + 1000 * f).split(xtr, ytr):
            if len(np.unique(ytr[a])) < k:
                ok = False
                break
            pr = fit_probs(fam, xtr[a], ytr[a], [xtr[b], xte], k, rep)
            for c in BASE:
                oof[c][b] = pr[c][0]
                inner_test[c].append(pr[c][1])
        if not ok:
            continue
        refit = fit_probs(fam, xtr, ytr, [xte], k, rep)
        for rule, (c, kind, par, claim) in decide(ytr, oof, k, pi).items():
            r_ref = recalls(yte, apply(kind, par, refit[c][0]), k)
            r_inn = np.mean([recalls(yte, apply(kind, par, pt), k) for pt in inner_test[c]], axis=0)
            rows.append({'k': k, 'p': p, 'lam': lam, 'family': fam, 'n': n, 'rep': rep, 'fold': f, 'rule': rule,
                         'candidate': c, 'claim': claim,
                         'rmin_refit': float(r_ref.min()), 'rmin_norefit': float(r_inn.min()),
                         'fail_refit': bool(claim and r_ref.min() < R0),
                         'fail_norefit': bool(claim and r_inn.min() < R0)})
    return rows


if __name__ == '__main__':
    cells = list(product((5,), (0.03, 0.08), (1.0, 2.0), ('po', 'rf'), (1500, 600)))
    jobs = [(c, r) for c in cells for r in range(REPS)]
    res = Parallel(n_jobs=15, verbose=1)(delayed(nested_rep)(c, r) for c, r in jobs)
    d = pd.DataFrame([x for rr in res for x in rr])
    d.to_csv(OUT, index=False)
    for by in ([], ['n'], ['family'], ['p']):
        g = d.groupby(by + ['rule'])
        s = g.agg(decisions=('claim', 'size'), claims=('claim', 'sum'), fail_refit=('fail_refit', 'sum'),
                  fail_norefit=('fail_norefit', 'sum'), rmin_refit=('rmin_refit', 'mean'),
                  rmin_norefit=('rmin_norefit', 'mean'))
        s['V_refit'] = s.fail_refit / s.claims
        s['V_norefit'] = s.fail_norefit / s.claims
        print(s.round(4).to_string())
