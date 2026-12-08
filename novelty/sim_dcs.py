"""The decoupled certified shift (R14, R14q) in the two simulation designs. Development evidence.

Holdout design (fitted candidates held fixed, independent validation set; the conditions of the guarantee):
K in {3, 5, 7}, endpoint shares 0.03, 0.08, 0.20, signal 0.5, 1, 2, validation sizes 300 and 1000, proportional
odds, random forest and gradient boosting, 30 replications per setting. Nested design with refitting as in
sim_np_refit.py (1500 cases, 100 replications per setting). Rules R10, R14, R14q and NP thresholds, exact
Clopper-Pearson bounds (independent cases), r0 = 0.2, delta = 0.10, the four base candidates. Truth: 20000 test
cases; a claim fails in truth when the true smaller endpoint recall is below r0.

Usage: python sim_dcs.py <out dir> <PO source dir> [holdout reps] [nested reps]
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
import decoupled_shift as DS  # noqa: E402
from shift_rule import qwk, select_shift, shift_pred  # noqa: E402

OUT, POSRC = Path(sys.argv[1]), sys.argv[2]
HREPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30
NREPS = int(sys.argv[4]) if len(sys.argv) > 4 else 100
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
    fa = [((pred == e) & (y != e)).sum() / (y != e).sum() for e in (0, k - 1)]
    return {'qwk': qwk(y, pred), 'r_min': float(min(rec)), 'fa': float(np.mean(fa))}


def decide(yv, pv, pte, k):
    g = np.arange(len(yv)).astype(str)
    probs = [pv[c] for c in BASE]
    out = []
    j, b, flag = select_shift(yv, probs, k, g, r0=R0, delta=DELTA, certified=True, cluster=False)
    out.append(('R10', shift_pred(pte[BASE[j]], b), flag is True))
    for rule, ref in (('R14', 'min'), ('R14q', 'qwk')):
        j, (b0, bk), flag = DS.select_dcs(yv, probs, k, g, r0=R0, delta=DELTA, cluster=False, refine=ref)
        out.append((rule, DS.dec_pred(pte[BASE[j]], b0, bk), flag))
    level, best = DELTA / (2 * len(BASE)), None
    for c in BASE:
        p = pv[c]
        t0, tk = umbrella(p[yv == 0, 0], R0, level), umbrella(p[yv == k - 1, -1], R0, level)
        if t0 is not None and tk is not None:
            q = qwk(yv, np_pred(p, t0, tk))
            if best is None or q > best[0] + 1e-12:
                best = (q, c, t0, tk)
    if best is None:
        c = BASE[int(np.argmax([qwk(yv, pv[c].argmax(axis=1)) for c in BASE]))]
        out.append(('NP', pte[c].argmax(axis=1), False))
    else:
        out.append(('NP', np_pred(pte[best[1]], best[2], best[3]), True))
    return out


def rows_of(yte, k, decided, meta):
    rows = []
    for rule, pred, claim in decided:
        t = truth(yte, pred, k)
        rows.append({**meta, 'rule': rule, 'claim': claim, **t, 'fail': bool(claim and t['r_min'] < R0)})
    return rows


def holdout_rep(cell, rep):
    k, p, lam, nval, fam = cell
    cuts = norm.ppf(np.cumsum(shares(k, p))[:-1])
    xte, yte = draw(NTEST, lam, cuts, np.random.default_rng([7, k, int(p * 100), int(lam * 10), 0]))
    rng = np.random.default_rng([20261209, 1, k, int(p * 100), int(lam * 10), nval, ['po', 'rf', 'hgb'].index(fam), rep])
    for _ in range(50):
        xtr, ytr = draw(NTRAIN, lam, cuts, rng)
        xva, yva = draw(nval, lam, cuts, rng)
        if len(np.unique(ytr)) == k and len(np.unique(yva)) == k:
            break
    else:
        return []
    pr = fit_probs(fam, xtr, ytr, [xva, xte], k, rep)
    d = decide(yva, {c: v[0] for c, v in pr.items()}, {c: v[1] for c, v in pr.items()}, k)
    return rows_of(yte, k, d, {'design': 'holdout', 'k': k, 'p': p, 'lam': lam, 'n_val': nval, 'family': fam, 'rep': rep})


def nested_rep(cell, rep):
    from sklearn.model_selection import StratifiedKFold
    k, p, lam, fam = cell
    cuts = norm.ppf(np.cumsum(shares(k, p))[:-1])
    xte, yte = draw(NTEST, lam, cuts, np.random.default_rng([8, k, int(p * 100), int(lam * 10)]))
    x, y = draw(1500, lam, cuts, np.random.default_rng([20261209, 2, k, int(p * 100), int(lam * 10),
                                                        ['po', 'rf'].index(fam), rep]))
    rows = []
    for f, (tr, _) in enumerate(StratifiedKFold(3, shuffle=True, random_state=rep).split(x, y)):
        xtr, ytr = x[tr], y[tr]
        if len(np.unique(ytr)) < k:
            continue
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
        d = decide(ytr, oof, {c: v[0] for c, v in refit.items()}, k)
        rows += rows_of(yte, k, d, {'design': 'nested', 'k': k, 'p': p, 'lam': lam, 'family': fam, 'rep': rep,
                                    'fold': f})
    return rows


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    hcells = list(product((3, 5, 7), (0.03, 0.08, 0.20), (0.5, 1.0, 2.0), (300, 1000), ('po', 'rf', 'hgb')))
    ncells = list(product((5,), (0.03, 0.08), (1.0, 2.0), ('po', 'rf')))
    jobs = [(holdout_rep, c, r) for c in hcells for r in range(HREPS)] + [(nested_rep, c, r) for c in ncells
                                                                           for r in range(NREPS)]
    res = Parallel(n_jobs=15, verbose=1, batch_size=2)(delayed(f)(c, r) for f, c, r in jobs)
    d = pd.DataFrame([x for rr in res for x in rr])
    d.to_csv(OUT / 'sim_dcs.csv', index=False)
    for des, g0 in d.groupby('design'):
        g = g0.groupby('rule')
        s = g.agg(decisions=('claim', 'size'), claims=('claim', 'sum'), fails=('fail', 'sum'),
                  qwk=('qwk', 'mean'), r_min=('r_min', 'mean'), fa=('fa', 'mean'))
        s['V'] = s.fails / s.claims
        print('==', des)
        print(s.round(4).to_string())
