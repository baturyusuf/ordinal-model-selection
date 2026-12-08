"""Two further baselines on the stored predictions. Exploratory; no model is fitted.

QT  QWK-tuned shift: for each candidate the grid shift b of the certified shift (shift_rule.GRID) with the
    largest inner QWK, then the candidate with the largest inner QWK after its shift. It tunes the decision
    rule for QWK, as threshold tuning for QWK does in practice, and makes no claim about the endpoints.
PE  Per-endpoint multipliers (plug-in): each candidate's endpoint probabilities are multiplied by
    exp(b0) and exp(bK) separately, (b0, bK) on the grid squared; the pairs whose inner recalls of both
    endpoints reach r0 are feasible, the feasible pair with the largest inner QWK is taken, and the
    candidate with the largest inner QWK among those with a feasible pair is chosen (otherwise QWK
    selection without a claim). This is the cost-sensitive form arg max_k c_k p_k(x) of Neyman-Pearson
    multi-class classification with constraints on the two endpoint recalls, with the constraints checked
    on the inner predictions themselves.
Floors 0.2 and 1/K; outer metrics as in compare_baselines.py.

Usage: python extra_baselines.py <runs dir> <tasks csv: task,role,source> <out csv>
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
from compare_baselines import endpoint_metrics  # noqa: E402
import shift_rule as SR  # noqa: E402

GRID = np.asarray(SR.GRID, dtype=float)


def mult_pred(p, b0, bk):
    q = p.copy()
    q[:, 0] *= np.exp(b0)
    q[:, -1] *= np.exp(bk)
    return q.argmax(axis=1)


def qwk(y, pred):
    return SR.qwk(y, pred)


def scan(y, p, k):
    """Inner QWK and endpoint recalls for every pair (b0, bK) of the grid."""
    out = []
    for b0 in GRID:
        for bk in GRID:
            pred = mult_pred(p, b0, bk)
            r = [float((pred[y == e] == e).mean()) for e in (0, k - 1)]
            out.append((b0, bk, qwk(y, pred), r[0], r[1]))
    return np.array(out)


def run(runs, name):
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    y = z['y']
    k, n = int(y.max()) + 1, len(y)
    anyi = zi['inner__po_0_none']
    R, nf = anyi.shape[:2]
    rows = []
    floors = {'0.2': 0.2, '1/K': 1.0 / k}
    rules = ('QT', 'PE')
    for fam in ('po', 'rf', 'hgb', 'fh'):
        base = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        outer = {(fl, ru): np.empty((R, n), dtype=int) for fl in floors for ru in rules}
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                ip = [zi['inner__' + c][r, f, tr].astype(float) for c in base]
                op = [z['candidate__' + c][r, te] for c in base]
                sc = [scan(y[tr], p, k) for p in ip]
                # QT: common shift (b0 == bK) with the largest inner QWK
                best = None
                for j, s in enumerate(sc):
                    diag = s[s[:, 0] == s[:, 1]]
                    i = int(np.argmax(diag[:, 2] - 1e-12 * np.arange(len(diag))))
                    if best is None or diag[i, 2] > best[0] + 1e-12:
                        best = (diag[i, 2], j, diag[i, 0])
                qt = SR.shift_pred(op[best[1]], best[2])
                for fl, r0 in floors.items():
                    outer[(fl, 'QT')][r, te] = qt
                    rows.append({'task': name, 'family': fam, 'floor': fl, 'r0': r0, 'rule': 'QT',
                                 'level': 'decision', 'repeat': r, 'fold': f, 'flag': False, 'violation': False,
                                 'shift': best[2]})
                    best_pe = None
                    for j, s in enumerate(sc):
                        ok = s[(s[:, 3] >= r0) & (s[:, 4] >= r0)]
                        if len(ok) == 0:
                            continue
                        i = int(np.argmax(ok[:, 2] - 1e-12 * np.arange(len(ok))))
                        if best_pe is None or ok[i, 2] > best_pe[0] + 1e-12:
                            best_pe = (ok[i, 2], j, ok[i, 0], ok[i, 1])
                    if best_pe is None:
                        q = [qwk(y[tr], p.argmax(axis=1)) for p in ip]
                        pred, flag = op[int(np.argmax(q))].argmax(axis=1), False
                    else:
                        pred, flag = mult_pred(op[best_pe[1]], best_pe[2], best_pe[3]), True
                    outer[(fl, 'PE')][r, te] = pred
                    rmin = min((pred[y[te] == e] == e).mean() for e in (0, k - 1))
                    rows.append({'task': name, 'family': fam, 'floor': fl, 'r0': r0, 'rule': 'PE',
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
    qt = dec[(dec.rule == 'QT') & (dec.floor == '0.2')]
    print('QT shift: mean', round(qt['shift'].mean(), 3), 'share zero', round((qt['shift'] == 0).mean(), 3))


if __name__ == '__main__':
    main()
