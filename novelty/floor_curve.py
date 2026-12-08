"""The floor as a dial: the rules at floors from 0.1 to 0.5 on the stored predictions. Exploratory; no model
is fitted.

Rules: R3 (floor, max-min fallback), R7 (certified floor), R10 (certified shift) and NP-C (Neyman-Pearson
thresholds per endpoint with the cluster adjustment, np_cluster.py), on the base pool of eight candidates
per family, delta = 0.10. For each floor: share of decisions with a claim, share of claims whose outer test
fold missed the floor, and per task-family cell the outer QWK, smaller endpoint recall and mean false-alarm
rate on the pooled outer folds.

Usage: python floor_curve.py <runs dir> <tasks csv: task,role,source> <out csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE.parent / 'stage3c'))
from compare_baselines import DELTA, endpoint_metrics, np_pred  # noqa: E402
from ecs import candidate_stats, select  # noqa: E402
import np_cluster as NC  # noqa: E402
import shift_rule as SR  # noqa: E402

FLOORS = (0.1, 0.2, 0.3, 0.4, 0.5)
RULES = ('R3', 'R7', 'R10', 'NP-C')


def run(runs, name):
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    y, groups = z['y'], z['groups']
    k, n = int(y.max()) + 1, len(y)
    anyi = zi['inner__po_0_none']
    R, nf = anyi.shape[:2]
    rows = []
    for fam in ('po', 'rf', 'hgb', 'fh'):
        base = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        outer = {(r0, ru): np.empty((R, n), dtype=int) for r0 in FLOORS for ru in RULES}
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                pi = np.bincount(y[tr], minlength=k) / len(tr)
                ip = [zi['inner__' + c][r, f, tr].astype(float) for c in base]
                op = [z['candidate__' + c][r, te] for c in base]
                st = [candidate_stats(y[tr], p.argmax(axis=1), k, groups[tr]) for p in ip]
                for s in st:
                    s['ends_share'] = (pi[0], pi[-1])
                for r0 in FLOORS:
                    dec = {}
                    for ru, rule in (('R3', 'floor_maxmin'), ('R7', 'cert')):
                        j, flag = select(rule, st, r0=r0, delta=DELTA, cluster=(rule == 'cert'))
                        dec[ru] = (op[j].argmax(axis=1), flag is True)
                    j, b, flag = SR.select_shift(y[tr], ip, k, groups[tr], r0=r0, delta=DELTA, certified=True)
                    dec['R10'] = (SR.shift_pred(op[j], b), flag is True)
                    j, t0, tk, flag = NC.select(y[tr], ip, k, groups[tr], r0, 'NP-C')
                    dec['NP-C'] = (np_pred(op[j], t0, tk) if flag else op[j].argmax(axis=1), flag)
                    for ru, (pred, flag) in dec.items():
                        outer[(r0, ru)][r, te] = pred
                        rmin = min((pred[y[te] == e] == e).mean() for e in (0, k - 1))
                        rows.append({'task': name, 'family': fam, 'r0': r0, 'rule': ru, 'level': 'decision',
                                     'repeat': r, 'fold': f, 'flag': flag, 'violation': bool(flag and rmin < r0)})
        for (r0, ru), o in outer.items():
            per = [endpoint_metrics(y, o[r], k) for r in range(R)]
            rows.append({'task': name, 'family': fam, 'r0': r0, 'rule': ru, 'level': 'cell', 'k': k,
                         **{kk: float(np.mean([m[kk] for m in per])) for kk in per[0]}})
    return rows


def main():
    runs, tasks, out = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    prim = tasks[tasks.role == 'primary'].task.tolist()
    parts = Parallel(n_jobs=min(16, len(prim)))(delayed(run)(runs, t) for t in prim)
    d = pd.DataFrame([r for p in parts for r in p])
    d.to_csv(out, index=False)
    dec, cell = d[d.level == 'decision'], d[d.level == 'cell']
    s = dec.groupby(['r0', 'rule']).agg(claim_rate=('flag', 'mean'), claims=('flag', 'sum'),
                                        violations=('violation', 'sum'))
    s['V'] = s.violations / s.claims.where(s.claims > 0)
    c = cell.groupby(['r0', 'rule'])[['qwk', 'r_min', 'fa_mean']].mean()
    print(s.join(c).round(3).to_string())


if __name__ == '__main__':
    main()
