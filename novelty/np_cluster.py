"""Neyman-Pearson thresholds with the cluster adjustment of the certified rules. Exploratory; no model is
fitted.

The Neyman-Pearson umbrella thresholds of compare_baselines.py treat the validation cases as independent,
whereas the certified floor (R7) and the certified shift (R10) widen their Clopper-Pearson bounds by a
design effect over the groups. This script gives the Neyman-Pearson thresholds the same adjustment, so
that the comparison with R10 under grouped nested cross-validation differs only in the rule.

NP-C: for each candidate and endpoint e, the candidate thresholds are the distinct validation scores
p_e(x) of the category-e cases. They are tested from the smallest upwards: the hypothesis that the recall
of "predict e when p_e(x) >= t" is below r0 is rejected when the cluster-adjusted Clopper-Pearson lower
bound (ecs.lcb_cluster) reaches r0 at level delta/(2M); testing stops at the first non-rejection (fixed
sequence), and t_e is the largest rejected threshold. With the exact bound instead of the adjusted one
this is the umbrella threshold of compare_baselines.py (up to ties), because the Clopper-Pearson bound
for x successes reaches r0 exactly when P{Bin(n, r0) >= x} <= level. Prediction, selection and metrics
are those of NP; NP itself is recomputed as a check.

Usage: python np_cluster.py <runs dir> <tasks csv: task,role,source> <out csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import beta as beta_dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE.parent / 'stage3c'))
from compare_baselines import DELTA, endpoint_metrics, np_pred, umbrella  # noqa: E402
import shift_rule as SR  # noqa: E402


def lower_bounds(hits_order_groups, n_groups_counts, level, cluster):
    """Lower bounds for the recall after the first x cases (x = 1..n) of a score ordering are hits.

    hits_order_groups: group index of each case in descending score order; n_groups_counts: cases per group.
    Reproduces ecs.lcb_cluster (cluster=True) or ecs.lcb_cp (cluster=False) for every x at once.
    """
    inv, gn = hits_order_groups, n_groups_counts
    n = len(inv)
    x = np.arange(1, n + 1, dtype=float)
    r = x / n
    d = np.ones(n)
    g = len(gn)
    if cluster and g > 1:
        before = pd.Series(inv).groupby(inv).cumcount().to_numpy()
        sum_gx2 = np.cumsum(2.0 * before + 1.0)
        sum_gxgn = np.cumsum(gn[inv])
        ss = sum_gx2 - 2 * r * sum_gxgn + r ** 2 * np.sum(gn ** 2)
        v_cl = g / (g - 1) * ss / n ** 2
        inside = (r > 0) & (r < 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = v_cl / (r * (1 - r) / n)
        d = np.where(inside, np.maximum(1.0, ratio), 1.0)
    n_eff = n / d
    xs = r * n_eff
    return beta_dist.ppf(level, xs, n_eff - xs + 1)


def threshold(scores, groups, r0, level, cluster=True):
    """Largest threshold certified by fixed-sequence testing from the smallest score upwards; None if the
    smallest is not certified."""
    n = len(scores)
    if n == 0:
        return None
    order = np.argsort(-scores, kind='mergesort')
    s = scores[order]
    _, inv = np.unique(groups[order], return_inverse=True)
    gn = np.bincount(inv).astype(float)
    lb = lower_bounds(inv, gn, level, cluster)
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])  # last case of each tie block: x = i + 1 hits
    chosen = None
    for i in ends[::-1]:
        if lb[i] >= r0:
            chosen = float(s[i])
        else:
            break
    return chosen


def select(y, probs, k, groups, r0, method):
    level = DELTA / (2 * len(probs))
    best = None
    for j, p in enumerate(probs):
        if method == 'NP':
            t0 = umbrella(p[y == 0, 0], r0, level)
            tk = umbrella(p[y == k - 1, -1], r0, level)
        else:
            t0 = threshold(p[y == 0, 0], groups[y == 0], r0, level, cluster=True)
            tk = threshold(p[y == k - 1, -1], groups[y == k - 1], r0, level, cluster=True)
        if t0 is None or tk is None:
            continue
        q = SR.qwk(y, np_pred(p, t0, tk))
        if best is None or q > best[0] + 1e-12:
            best = (q, j, t0, tk)
    if best is None:
        q = [SR.qwk(y, p.argmax(axis=1)) for p in probs]
        return int(np.argmax(q)), None, None, False
    return best[1], best[2], best[3], True


def run(runs, name):
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    y, groups = z['y'], z['groups']
    k, n = int(y.max()) + 1, len(y)
    anyi = zi['inner__po_0_none']
    R, nf = anyi.shape[:2]
    rows = []
    floors = {'0.2': 0.2, '1/K': 1.0 / k}
    rules = ('NP', 'NP-C')
    for fam in ('po', 'rf', 'hgb', 'fh'):
        base = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        outer = {(fl, ru): np.empty((R, n), dtype=int) for fl in floors for ru in rules}
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                ip = [zi['inner__' + c][r, f, tr].astype(float) for c in base]
                op = [z['candidate__' + c][r, te] for c in base]
                for fl, r0 in floors.items():
                    for ru in rules:
                        j, t0, tk, flag = select(y[tr], ip, k, groups[tr], r0, ru)
                        pred = np_pred(op[j], t0, tk) if flag else op[j].argmax(axis=1)
                        outer[(fl, ru)][r, te] = pred
                        rmin = min((pred[y[te] == e] == e).mean() for e in (0, k - 1))
                        rows.append({'task': name, 'family': fam, 'floor': fl, 'r0': r0, 'rule': ru,
                                     'level': 'decision', 'repeat': r, 'fold': f, 'flag': flag,
                                     'violation': bool(flag and rmin < r0)})
        for (fl, ru), o in outer.items():
            per = [endpoint_metrics(y, o[r], k) for r in range(R)]
            rows.append({'task': name, 'family': fam, 'floor': fl, 'r0': floors[fl], 'rule': ru, 'level': 'cell',
                         'k': k, **{kk: float(np.mean([m[kk] for m in per])) for kk in per[0]}})
    return rows


def main():
    runs, tasks, out = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    prim = tasks[tasks.role == 'primary'].task.tolist()
    parts = Parallel(n_jobs=min(16, len(prim)))(delayed(run)(runs, t) for t in prim)
    d = pd.DataFrame([r for p in parts for r in p])
    d.to_csv(out, index=False)
    dec, cell = d[d.level == 'decision'], d[d.level == 'cell']
    for fl in ('0.2', '1/K'):
        s = dec[dec.floor == fl].groupby('rule').agg(claim_rate=('flag', 'mean'), claims=('flag', 'sum'),
                                                     violations=('violation', 'sum'))
        s['V'] = s.violations / s.claims.where(s.claims > 0)
        c = cell[cell.floor == fl].groupby('rule')[['qwk', 'r_min', 'prec_mean', 'f1_mean', 'fa_mean']].mean()
        print(f'== floor {fl}')
        print(s.join(c).round(3).to_string())


if __name__ == '__main__':
    main()
