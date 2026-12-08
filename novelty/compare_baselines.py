"""Direct comparison with the closest methods and the cost of protecting the endpoints. Exploratory;
no model is fitted.

Rules (base pool of eight candidates per family unless stated):
  R1   QWK selection (argmax)
  R3   floor with max-min fallback (validation recall)
  R7   certified floor (cluster-adjusted Clopper-Pearson, delta/M)
  R9   certified floor on the pool augmented with prior-corrected candidates (delta/12)
  R10  certified threshold shift (common shift of both endpoints, fixed-sequence, delta/M)
  R11  plug-in shift
  NP   Neyman-Pearson umbrella thresholds per endpoint (Tong, Feng and Li 2018), the construction that
       hierarchical NP classification (Wang et al. 2024) applies at its most severe level: for each
       candidate and endpoint e, the threshold t_e is the k-th smallest validation score p_e(x) of the
       category-e cases, with k the largest index such that P{Bin(n_e, 1 - r0) <= k - 1} <= delta/(2M);
       a case is predicted as e when p_e(x) >= t_e (the larger p_e/t_e when both endpoints qualify),
       otherwise by argmax. Candidates with both thresholds are certified; the largest validation QWK
       is chosen; otherwise QWK selection without a claim.
Floors: r0 = 0.2 (pre-registered) and r0 = 1/K (chance level of class-wise recall).
Outer metrics per repeat on the pooled outer folds: QWK, and for each endpoint recall, precision
(0 if never predicted), F1 and false-alarm rate P(prediction = e | category != e).

Usage: python compare_baselines.py <runs dir> <tasks csv: task,role,source> <out csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE.parent / 'stage3c'))
from ecs import candidate_stats, select  # noqa: E402
import shift_rule as SR  # noqa: E402

DELTA = 0.10


def correct(p, pi):
    q = p / pi
    return q / q.sum(axis=1, keepdims=True)


def umbrella(scores, r0, level):
    """Largest order-statistic threshold with P(recall of a new case < r0) <= level (independent cases)."""
    n = len(scores)
    if n == 0:
        return None
    s = np.sort(scores)
    ks = np.arange(1, n + 1)
    ok = binom.cdf(ks - 1, n, 1 - r0) <= level
    if not ok.any():
        return None
    return float(s[ks[ok].max() - 1])


def np_pred(p, t0, tk):
    k = p.shape[1]
    pred = p.argmax(axis=1)
    m0, mk = p[:, 0] >= t0, p[:, -1] >= tk
    both = m0 & mk
    r0_ = p[:, 0] / max(t0, 1e-300)
    rk_ = p[:, -1] / max(tk, 1e-300)
    pred = np.where(m0 & ~mk, 0, pred)
    pred = np.where(mk & ~m0, k - 1, pred)
    pred = np.where(both, np.where(r0_ >= rk_, 0, k - 1), pred)
    return pred


def select_np(y, probs, k, r0):
    level = DELTA / (2 * len(probs))
    best = None
    for j, p in enumerate(probs):
        t0 = umbrella(p[y == 0, 0], r0, level)
        tk = umbrella(p[y == k - 1, -1], r0, level)
        if t0 is None or tk is None:
            continue
        q = SR.qwk(y, np_pred(p, t0, tk))
        if best is None or q > best[0] + 1e-12:
            best = (q, j, t0, tk)
    if best is None:
        q = [SR.qwk(y, p.argmax(axis=1)) for p in probs]
        return int(np.argmax(q)), None, None, False
    return best[1], best[2], best[3], True


def endpoint_metrics(y, pred, k):
    out = {'qwk': SR.qwk(y, pred)}
    rec = []
    for side, e in (('low', 0), ('high', k - 1)):
        tp = np.sum((pred == e) & (y == e))
        npred = np.sum(pred == e)
        ne = np.sum(y == e)
        r = tp / ne
        pr = tp / npred if npred else 0.0
        out[f'rec_{side}'] = r
        out[f'prec_{side}'] = pr
        out[f'f1_{side}'] = 2 * pr * r / (pr + r) if pr + r > 0 else 0.0
        out[f'fa_{side}'] = np.sum((pred == e) & (y != e)) / np.sum(y != e)
        rec.append(r)
    out['r_min'] = min(rec)
    for m in ('prec', 'f1', 'fa'):
        out[f'{m}_mean'] = (out[f'{m}_low'] + out[f'{m}_high']) / 2
    return out


def run(runs, name):
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    y, groups = z['y'], z['groups']
    k, n = int(y.max()) + 1, len(y)
    anyi = zi['inner__po_0_none']
    R, nf = anyi.shape[:2]
    rows = []
    floors = {'0.2': 0.2, '1/K': 1.0 / k}
    for fam in ('po', 'rf', 'hgb', 'fh'):
        base = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        aug = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced', 'pc')]
        rules = ['R1', 'R3', 'R7', 'R9', 'R10', 'R11', 'NP']
        outer = {(fl, ru): np.empty((R, n), dtype=int) for fl in floors for ru in rules}
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                pi = np.bincount(y[tr], minlength=k) / len(tr)
                ip, op = {}, {}
                for c in aug:
                    b_, h_, w_ = c.split('_')
                    src = f'{b_}_{h_}_none' if w_ == 'pc' else c
                    ip[c] = zi['inner__' + src][r, f, tr].astype(float)
                    op[c] = z['candidate__' + src][r, te]
                    if w_ == 'pc':
                        ip[c], op[c] = correct(ip[c], pi), correct(op[c], pi)
                st = {c: candidate_stats(y[tr], ip[c].argmax(axis=1), k, groups[tr]) for c in aug}
                for c in aug:
                    st[c]['ends_share'] = (pi[0], pi[-1])
                for fl, r0 in floors.items():
                    dec = {}
                    for ru, rule, pool in (('R1', 'qwk', base), ('R3', 'floor_maxmin', base), ('R7', 'cert', base),
                                           ('R9', 'cert', aug)):
                        j, flag = select(rule, [st[c] for c in pool], r0=r0, delta=DELTA, cluster=(rule == 'cert'))
                        dec[ru] = (op[pool[j]].argmax(axis=1), flag)
                    for ru, cert in (('R10', True), ('R11', False)):
                        j, b, flag = SR.select_shift(y[tr], [ip[c] for c in base], k, groups[tr], r0=r0, delta=DELTA,
                                                     certified=cert)
                        dec[ru] = (SR.shift_pred(op[base[j]], b), flag)
                    j, t0, tk, flag = select_np(y[tr], [ip[c] for c in base], k, r0)
                    dec['NP'] = (np_pred(op[base[j]], t0, tk) if flag else op[base[j]].argmax(axis=1), flag)
                    for ru, (pred, flag) in dec.items():
                        outer[(fl, ru)][r, te] = pred
                        rmin = min((pred[y[te] == e] == e).mean() for e in (0, k - 1))
                        rows.append({'task': name, 'family': fam, 'floor': fl, 'r0': r0, 'rule': ru, 'level': 'decision',
                                     'repeat': r, 'fold': f, 'flag': flag is True,
                                     'violation': bool(flag is True and rmin < r0)})
        for (fl, ru), o in outer.items():
            per = [endpoint_metrics(y, o[r], k) for r in range(R)]
            rows.append({'task': name, 'family': fam, 'floor': fl, 'r0': floors[fl], 'rule': ru, 'level': 'cell', 'k': k,
                         **{kk: float(np.mean([m[kk] for m in per])) for kk in per[0]}})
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
        print(s.join(c).loc[['R1', 'R3', 'R7', 'R9', 'R10', 'R11', 'NP']].round(3).to_string())


if __name__ == '__main__':
    main()
