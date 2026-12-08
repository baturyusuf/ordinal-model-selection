"""The certified threshold shift in the Stage 3B simulation design. Exploratory.

Same data-generating design, seeds, candidates and test sets as stage3/run_3b.py (holdout core grid and
nested cross-validation with refitting), so that the rows match those of stage3/out3b. Cases are
independent, so the certified rules use exact Clopper-Pearson bounds. Rules: R1 (QWK), R3 (floor with
max-min fallback), R7 (certified floor), R10 (certified shift) and R11 (plug-in shift), all on the
four base candidates. Truth: test set of 20000 cases, with the chosen shift applied.

Usage: python sim_shift_3b.py <output dir> <PO source dir> [part: holdout|nested|all] [reps]
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE.parent / 'stage3c'))
from ecs import candidate_stats, select  # noqa: E402
from shift_rule import select_shift, shift_pred  # noqa: E402

OUT, POSRC = Path(sys.argv[1]), sys.argv[2]
PART = sys.argv[3] if len(sys.argv) > 3 else 'all'
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else None
OUT.mkdir(parents=True, exist_ok=True)
BETA = np.array([1, .7, -.4, 0, 0]) / np.linalg.norm([1, .7, -.4, 0, 0])
R0, DELTA, NTEST, NTRAIN = 0.2, 0.10, 20000, 1000
BASE = ['0_none', '0_balanced', '1_none', '1_balanced']


def shares(k, p):
    mid = (1 - 2 * p) / (k - 2)
    return np.array([p] + [mid] * (k - 2) + [p])


def draw(n, lam, cuts, rng):
    x = rng.standard_normal((n, 5))
    z = (lam * x @ BETA + rng.standard_normal(n)) / np.sqrt(lam ** 2 + 1)
    return x, np.searchsorted(cuts, z)


def make(fam, h, weight, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    cw = 'balanced' if weight else None
    if fam == 'po':
        if POSRC not in sys.path:
            sys.path.insert(0, POSRC)
        from src.models.ordinal_models_v3 import ProportionalOddsClassifier
        return ProportionalOddsClassifier(C=(0.1, 1.0)[h], class_weight=cw)
    if fam == 'rf':
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_depth=(4, None)[h], class_weight=cw,
                                      n_jobs=1, random_state=seed)
    return HistGradientBoostingClassifier(learning_rate=0.1, max_iter=200, max_depth=(3, None)[h], early_stopping=False,
                                          class_weight=cw, random_state=seed)


def fit_probs(fam, xtr, ytr, xs, k, seed):
    out = {}
    for h in (0, 1):
        for wname, wt in (('none', False), ('balanced', True)):
            m = make(fam, h, wt, seed).fit(xtr, ytr)
            if not np.array_equal(np.asarray(m.classes_), np.arange(k)):
                raise ValueError('class universe')
            out[f'{h}_{wname}'] = [m.predict_proba(x) for x in xs]
    return out


def truth(y, pred, k):
    rec = [(pred[y == e] == e).mean() for e in (0, k - 1)]
    obs = np.mean((y - pred) ** 2)
    exp = np.var(y) + np.var(pred) + (np.mean(y) - np.mean(pred)) ** 2
    return {'qwk': 1 - obs / exp if exp > 0 else np.nan, 'r_min': min(rec), 'r_end': float(np.mean(rec))}


def decide(yv, pv, pte, k, pi, yte):
    """pv, pte: dict candidate -> validation / test probabilities. Returns rows of rule decisions."""
    stats = {}
    for c in BASE:
        s = candidate_stats(yv, pv[c].argmax(axis=1), k)
        s['ends_share'] = (pi[0], pi[-1])
        stats[c] = s
    out = {}
    for rid, rule in (('R1_qwk', 'qwk'), ('R3_floor_maxmin', 'floor_maxmin'), ('R7_cert', 'cert')):
        j, flag = select(rule, [stats[c] for c in BASE], r0=R0, delta=DELTA, cluster=False)
        out[rid] = (BASE[j], 0.0, flag)
    g = np.arange(len(yv)).astype(str)
    for rid, cert in (('R10_shift_cert', True), ('R11_shift_plugin', False)):
        j, b, flag = select_shift(yv, [pv[c] for c in BASE], k, g, r0=R0, delta=DELTA, certified=cert, cluster=False)
        out[rid] = (BASE[j], b, flag)
    rows = []
    for rid, (cid, b, flag) in out.items():
        t = truth(yte, shift_pred(pte[cid], b), k)
        rows.append({'rule': rid, 'candidate': cid, 'shift': b, 'flag': flag, **t,
                     'violation': (flag is True) and t['r_min'] < R0})
    return rows


def holdout_rep(cell, rep):
    k, p, lam, nval, fam = cell
    cuts = norm.ppf(np.cumsum(shares(k, p))[:-1])
    xte, yte = draw(NTEST, lam, cuts, np.random.default_rng([7, k, int(p * 100), int(lam * 10), 0]))
    rng = np.random.default_rng([20261207, 0, k, int(p * 100), int(lam * 10), nval, ['po', 'rf', 'hgb'].index(fam),
                                 10, 0, rep])
    for _ in range(50):
        xtr, ytr = draw(NTRAIN, lam, cuts, rng)
        xva, yva = draw(nval, lam, cuts, rng)
        if len(np.unique(ytr)) == k and len(np.unique(yva)) == k:
            break
    else:
        return []
    probs = fit_probs(fam, xtr, ytr, [xva, xte], k, rep)
    pi = np.bincount(ytr, minlength=k) / len(ytr)
    rows = decide(yva, {c: v[0] for c, v in probs.items()}, {c: v[1] for c, v in probs.items()}, k, pi, yte)
    return [{'k': k, 'p': p, 'lam': lam, 'n_val': nval, 'family': fam, 'rep': rep, **r} for r in rows]


def nested_rep(cell, rep):
    from sklearn.model_selection import StratifiedKFold
    k, p, lam, fam = cell
    cuts = norm.ppf(np.cumsum(shares(k, p))[:-1])
    xte, yte = draw(NTEST, lam, cuts, np.random.default_rng([8, k, int(p * 100), int(lam * 10)]))
    rng = np.random.default_rng([20261208, k, int(p * 100), int(lam * 10), ['po', 'rf'].index(fam), rep])
    x, y = draw(1500, lam, cuts, rng)
    rows = []
    for f, (tr, _) in enumerate(StratifiedKFold(3, shuffle=True, random_state=rep).split(x, y)):
        xtr, ytr = x[tr], y[tr]
        if len(np.unique(ytr)) < k:
            continue
        pi = np.bincount(ytr, minlength=k) / len(ytr)
        oof = {c: np.zeros((len(tr), k)) for c in BASE}
        ok = True
        for a, b in StratifiedKFold(2, shuffle=True, random_state=rep + 1000 * f).split(xtr, ytr):
            if len(np.unique(ytr[a])) < k:
                ok = False
                break
            pr = fit_probs(fam, xtr[a], ytr[a], [xtr[b]], k, rep)
            for c in BASE:
                oof[c][b] = pr[c][0]
        if not ok:
            continue
        refit = fit_probs(fam, xtr, ytr, [xte], k, rep)
        for r in decide(ytr, oof, {c: v[0] for c, v in refit.items()}, k, pi, yte):
            rows.append({'k': k, 'p': p, 'lam': lam, 'family': fam, 'rep': rep, 'fold': f, **r})
    return rows


def summary(d, by):
    g = d.groupby(by + ['rule'])
    s = g.agg(claim_rate=('flag', lambda v: float(np.mean(v.astype(str) == 'True'))),
              violations=('violation', 'sum'), r_min=('r_min', 'mean'), qwk=('qwk', 'mean'),
              below=('r_min', lambda v: float(np.mean(v < R0))))
    s['claims'] = g.flag.apply(lambda v: int(np.sum(v.astype(str) == 'True')))
    s['V'] = s.violations / s.claims.where(s.claims > 0)
    return s


if PART in ('holdout', 'all'):
    reps = REPS or 100
    cells = list(product((3, 5, 7), (0.03, 0.08, 0.20), (0.5, 1.0, 2.0), (300, 1000), ('po', 'rf', 'hgb')))
    jobs = [(c, r) for c in cells for r in range(reps)]
    res = Parallel(n_jobs=15, verbose=1, batch_size=4)(delayed(holdout_rep)(c, r) for c, r in jobs)
    d = pd.DataFrame([x for rr in res for x in rr])
    d.to_csv(OUT / 'sim3b_shift_holdout.csv', index=False)
    print(summary(d, []).round(3).to_string())
    print(summary(d, ['p']).round(3).to_string())
if PART in ('nested', 'all'):
    reps = REPS or 50
    cells = list(product((5,), (0.03, 0.08), (1.0, 2.0), ('po', 'rf')))
    jobs = [(c, r) for c in cells for r in range(reps)]
    res = Parallel(n_jobs=15, verbose=1)(delayed(nested_rep)(c, r) for c, r in jobs)
    d = pd.DataFrame([x for rr in res for x in rr])
    d.to_csv(OUT / 'sim3b_shift_nested.csv', index=False)
    print(summary(d, []).round(3).to_string())
print('done', PART)
