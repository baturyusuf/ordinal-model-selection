"""Stage 3B simulation (PROTOCOL_3AB.md): holdout core grid, calibration/noise sub-study and nested CV
with refit. Cases are independent, so certified rules use exact Clopper-Pearson bounds.

Usage: python run_3b.py <output dir> <PO source dir> [part: holdout|sub|nested|all] [reps]
"""
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecs import candidate_stats, select  # noqa: E402

OUT, POSRC = Path(sys.argv[1]), sys.argv[2]
PART = sys.argv[3] if len(sys.argv) > 3 else 'all'
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else None
OUT.mkdir(parents=True, exist_ok=True)
BETA = np.array([1, .7, -.4, 0, 0]) / np.linalg.norm([1, .7, -.4, 0, 0])
R0, DELTA, NTEST, NTRAIN = 0.2, 0.10, 20000, 1000
# rule id -> (rule, pool); exact bounds everywhere (cases independent); R8 equals R9 here and is omitted
SIM_RULES = {'R1_qwk': ('qwk', 'base'), 'R2_floor_amae': ('floor_amae', 'base'), 'R3_floor_maxmin': ('floor_maxmin', 'base'),
             'R4_floor_maxmin_aug': ('floor_maxmin', 'aug'), 'R5_adaptive': ('adaptive', 'base'), 'R6_soft': ('soft', 'base'),
             'R7_cert': ('cert', 'base'), 'R9_ECS': ('cert', 'aug')}


def shares(k, p):
    mid = (1 - 2 * p) / (k - 2)
    return np.array([p] + [mid] * (k - 2) + [p])


def draw(n, lam, cuts, rng, noise=0.0, k=None):
    x = rng.standard_normal((n, 5))
    z = (lam * x @ BETA + rng.standard_normal(n)) / np.sqrt(lam ** 2 + 1)
    y = np.searchsorted(cuts, z)
    if noise > 0:
        flip = rng.random(n) < noise
        step = np.where(rng.random(n) < 0.5, -1, 1)
        y = np.where(flip, np.clip(y + step, 0, k - 1), y)
    return x, y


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
    """Fit the 4 base candidates; return dict id -> list of probability arrays for each x in xs."""
    out = {}
    for h in (0, 1):
        for wname, wt in (('none', False), ('balanced', True)):
            m = make(fam, h, wt, seed).fit(xtr, ytr)
            if not np.array_equal(np.asarray(m.classes_), np.arange(k)):
                raise ValueError('class universe')
            out[f'{h}_{wname}'] = [m.predict_proba(x) for x in xs]
    return out


def temper(p, t):
    if t == 1:
        return p
    q = np.clip(p, 1e-300, None) ** (1.0 / t)
    return q / q.sum(axis=1, keepdims=True)


def add_pc(probs, pi):
    for h in (0, 1):
        probs[f'{h}_pc'] = [q / pi / (q / pi).sum(axis=1, keepdims=True) for q in probs[f'{h}_none']]
    return probs


def true_metrics(y, pred, k):
    rec = np.array([(pred[y == c] == c).mean() for c in range(k)])
    obs = np.mean((y - pred) ** 2)
    exp = np.var(y) + np.var(pred) + (np.mean(y) - np.mean(pred)) ** 2
    cm = np.array([np.abs(pred[y == c] - c).mean() for c in range(k)])
    return {'qwk': 1 - obs / exp if exp > 0 else np.nan, 'n_mae': np.mean(np.abs(y - pred)) / (k - 1),
            'n_amae': cm.mean() / (k - 1), 'r_low': rec[0], 'r_high': rec[-1], 'r_min': min(rec[0], rec[-1]),
            'r_end': (rec[0] + rec[-1]) / 2}


BASE = ['0_none', '0_balanced', '1_none', '1_balanced']
AUG = ['0_none', '0_balanced', '0_pc', '1_none', '1_balanced', '1_pc']


def decide(stats_by_id):
    res = {}
    for rid, (rule, pool) in SIM_RULES.items():
        ids = BASE if pool == 'base' else AUG
        j, flag = select(rule, [stats_by_id[c] for c in ids], r0=R0, delta=DELTA, cluster=False)
        res[rid] = (ids[j], flag)
    return res


def holdout_rep(cell, rep, design):
    k, p, lam, nval, fam, temp, noise = cell
    cuts = norm.ppf(np.cumsum(shares(k, p))[:-1])
    test_rng = np.random.default_rng([7, k, int(p * 100), int(lam * 10), int(noise * 10)])
    xte, yte = draw(NTEST, lam, cuts, test_rng, noise, k)
    rng = np.random.default_rng([20261207, design, k, int(p * 100), int(lam * 10), nval, ['po', 'rf', 'hgb'].index(fam),
                                 int(temp * 10), int(noise * 10), rep])
    for _ in range(50):
        xtr, ytr = draw(NTRAIN, lam, cuts, rng, noise, k)
        xva, yva = draw(nval, lam, cuts, rng, noise, k)
        if len(np.unique(ytr)) == k and len(np.unique(yva)) == k:
            break
    else:
        return []
    t0 = time.perf_counter()
    probs = fit_probs(fam, xtr, ytr, [xva, xte], k, rep)
    pi = np.bincount(ytr, minlength=k) / len(ytr)
    probs = {c: [temper(q, temp) for q in v] for c, v in probs.items()}
    probs = add_pc(probs, pi)
    fit_s = time.perf_counter() - t0
    stats, truth = {}, {}
    for c in AUG:
        s = candidate_stats(yva, probs[c][0].argmax(axis=1), k)
        s['ends_share'] = (pi[0], pi[-1])
        stats[c] = s
        truth[c] = true_metrics(yte, probs[c][1].argmax(axis=1), k)
    alpha_aug = DELTA / len(AUG)
    from ecs import lcb_cp
    lcb_min = {c: min(lcb_cp(stats[c]['x'][e], stats[c]['n'][e], alpha_aug) for e in (0, 1)) for c in AUG}
    any_bad_cert = any(lcb_min[c] >= R0 and truth[c]['r_min'] < R0 for c in AUG)
    best_true_min = max(truth[c]['r_min'] for c in AUG)
    rows = []
    for rid, (cid, flag) in decide(stats).items():
        rows.append({'k': k, 'p': p, 'lam': lam, 'n_val': nval, 'family': fam, 'temp': temp, 'noise': noise, 'rep': rep,
                     'rule': rid, 'candidate': cid, 'flag': flag, **truth[cid],
                     'violation': (flag is True) and truth[cid]['r_min'] < R0,
                     'best_true_r_min': best_true_min, 'any_certified_bad_aug': any_bad_cert, 'fit_seconds': fit_s})
    return rows


def nested_rep(cell, rep):
    from sklearn.model_selection import StratifiedKFold
    k, p, lam, fam = cell
    cuts = norm.ppf(np.cumsum(shares(k, p))[:-1])
    xte, yte = draw(NTEST, lam, cuts, np.random.default_rng([8, k, int(p * 100), int(lam * 10)]))
    rng = np.random.default_rng([20261208, k, int(p * 100), int(lam * 10), ['po', 'rf'].index(fam), rep])
    x, y = draw(1500, lam, cuts, rng)
    rows = []
    outer = StratifiedKFold(3, shuffle=True, random_state=rep)
    for f, (tr, _) in enumerate(outer.split(x, y)):
        xtr, ytr = x[tr], y[tr]
        if len(np.unique(ytr)) < k:
            continue
        pi = np.bincount(ytr, minlength=k) / len(ytr)
        oof = {c: np.zeros((len(tr), k)) for c in BASE}
        inner = StratifiedKFold(2, shuffle=True, random_state=rep + 1000 * f)
        ok = True
        for a, b in inner.split(xtr, ytr):
            if len(np.unique(ytr[a])) < k:
                ok = False
                break
            pr = fit_probs(fam, xtr[a], ytr[a], [xtr[b]], k, rep)
            for c in BASE:
                oof[c][b] = pr[c][0]
        if not ok:
            continue
        oof = {c: [v] for c, v in oof.items()}
        oof = add_pc(oof, pi)
        stats = {}
        for c in AUG:
            s = candidate_stats(ytr, oof[c][0].argmax(axis=1), k)
            s['ends_share'] = (pi[0], pi[-1])
            stats[c] = s
        refit = add_pc(fit_probs(fam, xtr, ytr, [xte], k, rep), pi)
        truth = {c: true_metrics(yte, refit[c][0].argmax(axis=1), k) for c in AUG}
        for rid, (cid, flag) in decide(stats).items():
            rows.append({'k': k, 'p': p, 'lam': lam, 'family': fam, 'rep': rep, 'fold': f, 'rule': rid, 'candidate': cid,
                         'flag': flag, **truth[cid], 'violation': (flag is True) and truth[cid]['r_min'] < R0})
    return rows


if PART in ('holdout', 'all'):
    reps = REPS or 100
    cells = list(product((3, 5, 7), (0.03, 0.08, 0.20), (0.5, 1.0, 2.0), (300, 1000), ('po', 'rf', 'hgb'), (1.0,), (0.0,)))
    jobs = [(c, r) for c in cells for r in range(reps)]
    res = Parallel(n_jobs=15, verbose=2, batch_size=4)(delayed(holdout_rep)(c, r, 0) for c, r in jobs)
    pd.DataFrame([x for rr in res for x in rr]).to_csv(OUT / 'sim_holdout.csv', index=False)
if PART in ('sub', 'all'):
    reps = REPS or 100
    cells = [(5, p, 1.0, 1000, fam, t, nz) for p in (0.03, 0.08) for fam in ('po', 'rf', 'hgb')
             for t, nz in ((0.5, 0.0), (2.0, 0.0), (1.0, 0.1))]
    jobs = [(c, r) for c in cells for r in range(reps)]
    res = Parallel(n_jobs=15, verbose=2, batch_size=4)(delayed(holdout_rep)(c, r, 1) for c, r in jobs)
    pd.DataFrame([x for rr in res for x in rr]).to_csv(OUT / 'sim_sub.csv', index=False)
if PART in ('nested', 'all'):
    reps = REPS or 50
    cells = list(product((5,), (0.03, 0.08), (1.0, 2.0), ('po', 'rf')))
    jobs = [(c, r) for c in cells for r in range(reps)]
    res = Parallel(n_jobs=15, verbose=2)(delayed(nested_rep)(c, r) for c, r in jobs)
    pd.DataFrame([x for rr in res for x in rr]).to_csv(OUT / 'sim_nested.csv', index=False)
print('done', PART)
