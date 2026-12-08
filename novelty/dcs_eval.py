"""The decoupled certified shift (R14) next to the certified shift (R10) on stored nested cross-validation
predictions. Exploratory; no model is fitted.

Rules on the base pool of eight candidates per family, delta = 0.10, cluster-adjusted bounds:
  R10    certified shift (shift_rule.select_shift)
  R14    decoupled certified shift, smallest certified shifts (decoupled_shift.select_dcs, refine='min')
  R14q   decoupled certified shift, certified pair with the largest inner QWK (refine='qwk')
Floors 0.1, 0.2, 0.3, 0.4, 0.5 and 1/K. Outer metrics as in compare_baselines.py.

Usage: python dcs_eval.py <runs dir> <tasks csv: task,role,source> <out csv>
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
from compare_baselines import DELTA, endpoint_metrics  # noqa: E402
import decoupled_shift as DS  # noqa: E402
import shift_rule as SR  # noqa: E402

RULES = ('R10', 'R14', 'R14q')


def run(runs, name):
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    y, groups = z['y'], z['groups']
    k, n = int(y.max()) + 1, len(y)
    anyi = zi['inner__po_0_none']
    R, nf = anyi.shape[:2]
    floors = {f'{v:.1f}': v for v in (0.1, 0.2, 0.3, 0.4, 0.5)}
    floors['1/K'] = 1.0 / k
    rows = []
    for fam in ('po', 'rf', 'hgb', 'fh'):
        base = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        outer = {(fl, ru): np.empty((R, n), dtype=int) for fl in floors for ru in RULES}
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                ip = [zi['inner__' + c][r, f, tr].astype(float) for c in base]
                op = [z['candidate__' + c][r, te] for c in base]
                for fl, r0 in floors.items():
                    dec = {}
                    j, b, flag = SR.select_shift(y[tr], ip, k, groups[tr], r0=r0, delta=DELTA, certified=True)
                    dec['R10'] = (SR.shift_pred(op[j], b), flag is True, b, b)
                    for ru, ref in (('R14', 'min'), ('R14q', 'qwk')):
                        j, (b0, bk), flag = DS.select_dcs(y[tr], ip, k, groups[tr], r0=r0, delta=DELTA, refine=ref)
                        dec[ru] = (DS.dec_pred(op[j], b0, bk), flag, b0, bk)
                    for ru, (pred, flag, b0, bk) in dec.items():
                        outer[(fl, ru)][r, te] = pred
                        rmin = min((pred[y[te] == e] == e).mean() for e in (0, k - 1))
                        rows.append({'task': name, 'family': fam, 'floor': fl, 'r0': r0, 'rule': ru,
                                     'level': 'decision', 'repeat': r, 'fold': f, 'flag': flag, 'b0': b0, 'bk': bk,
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
    s = dec.groupby(['floor', 'rule']).agg(claim_rate=('flag', 'mean'), claims=('flag', 'sum'),
                                           violations=('violation', 'sum'))
    s['V'] = s.violations / s.claims.where(s.claims > 0)
    c = cell.groupby(['floor', 'rule'])[['qwk', 'r_min', 'f1_mean', 'fa_mean']].mean()
    print(s.join(c).round(3).to_string())


if __name__ == '__main__':
    main()
