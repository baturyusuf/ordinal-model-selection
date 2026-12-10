"""Stage 3 situation analysis (read-only preview): how and where does the QWK-floor fail?

Stored stage-5 inner and outer predictions, original pools (unweighted + balanced, 8 candidates per
family), argmax decoding. For each task x family x repeat x outer fold:
  - feasibility of the floor r0 on the inner predictions, for r0 in {0.10, 0.15, 0.20, 0.25, 0.30};
  - for decisions that were feasible: the selected candidate's inner and outer (test-fold) endpoint
    recalls, and whether the outer recall fell below r0 ("transfer violation");
  - a binomial reference: the probability that the outer recall falls below r0 if the true recall
    equalled the inner estimate (to see how much of the violation is sampling noise).
Pooled over folds per repeat: R_end and QWK of the floor selection relative to QWK selection.

Usage: python floor_failure_preview.py <study dir> <output dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

STUDY, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
RUNS = STUDY / 'local/validation_m5/runs'


def analysis_out(study):
    """Analysis outputs of stages 1-5: the single manuscript_*/analysis/out folder of the study."""
    found = sorted(study.glob('manuscript_*/analysis/out'))
    if len(found) != 1:
        sys.exit(f'expected one manuscript_*/analysis/out folder in {study}, found {len(found)}')
    return found[0]


tasks = pd.read_csv(analysis_out(STUDY) / 'm5_tasks.csv').set_index('task')
FAMS = ['po', 'rf', 'hgb', 'fh']
FLOORS = [0.10, 0.15, 0.20, 0.25, 0.30]
TOL = 1e-12


def basic(y, pred, k):
    rec = np.array([(pred[y == c] == c).mean() if (y == c).any() else np.nan for c in range(k)])
    obs = np.mean((y - pred) ** 2)
    exp = np.var(y) + np.var(pred) + (np.mean(y) - np.mean(pred)) ** 2
    cm = np.array([np.abs(pred[y == c] - c).mean() for c in range(k)])
    return {'qwk': 1 - obs / exp if exp > 0 else np.nan, 'r0': rec[0], 'rk': rec[-1], 'amae': cm.mean()}


def pick(sc, r0):
    feas = [i for i, s in enumerate(sc) if s['r0'] >= r0 and s['rk'] >= r0]
    if feas:
        best = max(sc[i]['qwk'] for i in feas)
        return next(i for i in feas if best - sc[i]['qwk'] <= TOL), True
    key = [(min(s['r0'], s['rk']), s['qwk']) for s in sc]           # max-min fallback
    best = max(key)
    return next(i for i, kk in enumerate(key) if best[0] - kk[0] <= TOL and best[1] - kk[1] <= TOL), False


dec, pooled = [], []
for td in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    name = td.name
    z = np.load(td / 'predictions.npz', allow_pickle=False)
    zi = np.load(td / 'inner.npz', allow_pickle=False)
    y = z['y']
    k = int(y.max()) + 1
    n = len(y)
    R = z['candidate__po_0_none'].shape[0]
    anyi = zi['inner__po_0_none']
    folds = [[np.flatnonzero(np.isnan(anyi[r, f, :, 0])) for f in range(anyi.shape[1])] for r in range(R)]
    for fam in FAMS:
        ids = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        outer = {c: z['candidate__' + c].argmax(axis=2) for c in ids}
        for r0 in FLOORS + ['qwk']:
            pred = np.empty((R, n), dtype=int)
            for r in range(R):
                for f, te in enumerate(folds[r]):
                    tr = np.setdiff1d(np.arange(n), te)
                    sc = [basic(y[tr], zi['inner__' + c][r, f, tr].argmax(axis=1), k) for c in ids]
                    if r0 == 'qwk':
                        best = max(s['qwk'] for s in sc)
                        j = next(i for i, s in enumerate(sc) if best - s['qwk'] <= TOL)
                        feasible = None
                    else:
                        j, feasible = pick(sc, r0)
                    pred[r, te] = outer[ids[j]][r, te]
                    if r0 != 'qwk':
                        o = basic(y[te], outer[ids[j]][r, te], k)
                        n0, nk = int((y[te] == 0).sum()), int((y[te] == k - 1).sum())
                        inner_min = min(sc[j]['r0'], sc[j]['rk'])
                        # probability that a binomial(n_e, inner recall) test recall falls below r0
                        pb = 1 - (1 - binom.cdf(np.ceil(r0 * n0) - 1, n0, sc[j]['r0'])) * (1 - binom.cdf(np.ceil(r0 * nk) - 1, nk, sc[j]['rk']))
                        dec.append({'task': name, 'role': tasks.loc[name, 'role'], 'new': bool(tasks.loc[name, 'new']),
                                    'family': fam, 'floor': r0, 'repeat': r, 'fold': f, 'feasible': feasible,
                                    'inner_min': inner_min, 'outer_r0': o['r0'], 'outer_rk': o['rk'],
                                    'outer_min': min(o['r0'], o['rk']), 'n_test_low': n0, 'n_test_high': nk,
                                    'violation': feasible and min(o['r0'], o['rk']) < r0,
                                    'binom_violation_prob': float(pb) if feasible else np.nan,
                                    'balanced': ids[j].endswith('balanced')})
            for r in range(R):
                b = basic(y, pred[r], k)
                pooled.append({'task': name, 'role': tasks.loc[name, 'role'], 'family': fam, 'floor': str(r0),
                               'repeat': r, 'qwk': b['qwk'], 'r_end': (b['r0'] + b['rk']) / 2})
    print(name, 'done', flush=True)

d = pd.DataFrame(dec)
p = pd.DataFrame(pooled).groupby(['task', 'role', 'family', 'floor'], as_index=False)[['qwk', 'r_end']].mean()
d.to_csv(OUT / 'floor_decisions.csv', index=False)
p.to_csv(OUT / 'floor_pooled.csv', index=False)
prim = d[d.role == 'primary']
summary = {}
for r0, g in prim.groupby('floor'):
    feas = g[g.feasible]
    summary[str(r0)] = {
        'decisions': int(len(g)), 'infeasible_rate': float(1 - g.feasible.mean()),
        'infeasible_by_task': g.groupby('task').feasible.apply(lambda v: round(1 - v.mean(), 2)).to_dict(),
        'transfer_violation_rate_among_feasible': float(feas.violation.mean()),
        'expected_violation_rate_binomial': float(feas.binom_violation_prob.mean()),
        'violation_rate_small_endpoint_n_lt_30': float(feas[np.minimum(feas.n_test_low, feas.n_test_high) < 30].violation.mean()),
        'violation_rate_large_endpoint_n_ge_30': float(feas[np.minimum(feas.n_test_low, feas.n_test_high) >= 30].violation.mean()),
    }
pp = p[p.role == 'primary'].pivot_table(index=['task', 'family'], columns='floor', values=['qwk', 'r_end'])
for r0 in FLOORS:
    s = str(r0)
    de = pp[('r_end', s)] - pp[('r_end', 'qwk')]
    dq = pp[('qwk', s)] - pp[('qwk', 'qwk')]
    summary[s].update({'min_d_rend_vs_qwk': float(de.min()), 'cells_below_minus_0.02': int((de < -0.02).sum()),
                       'median_d_rend': float(de.median()), 'max_qwk_loss': float(-dq.min()), 'median_qwk_loss': float(-dq.median()),
                       'cells': int(len(de))})
(OUT / 'floor_summary.json').write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'infeasible_by_task'} for k, v in summary.items()}, indent=1))
print('infeasible by task at 0.2:', summary['0.2']['infeasible_by_task'])
