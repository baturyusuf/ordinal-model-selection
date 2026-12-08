"""Why do the Neyman-Pearson thresholds fail under nested cross-validation? Diagnostic, exploratory; no model
is fitted.

The umbrella thresholds certify each endpoint's threshold rule on its own ("predict e when p_e(x) >= t_e").
The decision rule that is used combines them with each other and with argmax: a case that reaches both
thresholds goes to the endpoint with the larger p_e/t_e, so the recall of the combined rule can be lower than
that of the certified threshold rule, and it is never checked. The certified shift bounds the recalls of the
rule that is used. For the selected NP decisions (unadjusted thresholds, as in compare_baselines.py) this
script records, at floors 0.2 and 0.5:
  inner_comb_rmin  smaller endpoint recall of the combined rule on the inner predictions;
  conflict_share   share of inner endpoint cases that reached both thresholds;
  outer_rmin, n_test_min  smaller endpoint recall on the outer fold and the smaller endpoint count there;
and, for R10, the outer recall and the test count, so that failures can be compared by test-fold size.

Usage: python np_conflict.py <runs dir> <tasks csv: task,role,source> <out csv>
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
from compare_baselines import DELTA, np_pred, select_np  # noqa: E402
import shift_rule as SR  # noqa: E402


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
        for r in range(R):
            for f in range(nf):
                te = np.flatnonzero(np.isnan(anyi[r, f, :, 0]))
                tr = np.setdiff1d(np.arange(n), te)
                ip = [zi['inner__' + c][r, f, tr].astype(float) for c in base]
                op = [z['candidate__' + c][r, te] for c in base]
                yi, yo = y[tr], y[te]
                n_test_min = int(min((yo == 0).sum(), (yo == k - 1).sum()))
                for r0 in (0.2, 0.5):
                    j, t0, tk, flag = select_np(yi, ip, k, r0)
                    row = {'task': name, 'family': fam, 'repeat': r, 'fold': f, 'r0': r0, 'k': k,
                           'n_test_min': n_test_min, 'np_claim': flag}
                    if flag:
                        p = ip[j]
                        pred_in = np_pred(p, t0, tk)
                        both = (p[:, 0] >= t0) & (p[:, -1] >= tk)
                        ends = (yi == 0) | (yi == k - 1)
                        thr_rec = [float((p[yi == 0, 0] >= t0).mean()), float((p[yi == k - 1, -1] >= tk).mean())]
                        comb_rec = [float((pred_in[yi == e] == e).mean()) for e in (0, k - 1)]
                        pred_out = np_pred(op[j], t0, tk)
                        out_rec = [float((pred_out[yo == e] == e).mean()) for e in (0, k - 1)]
                        row.update({'inner_thr_rmin': min(thr_rec), 'inner_comb_rmin': min(comb_rec),
                                    'conflict_share': float(both[ends].mean()), 'outer_rmin': min(out_rec),
                                    'np_fail': min(out_rec) < r0})
                    j, b, fl = SR.select_shift(yi, ip, k, groups[tr], r0=r0, delta=DELTA, certified=True)
                    pred = SR.shift_pred(op[j], b)
                    rm = min(float((pred[yo == e] == e).mean()) for e in (0, k - 1))
                    row.update({'r10_claim': fl is True, 'r10_outer_rmin': rm, 'r10_fail': (fl is True) and rm < r0})
                    rows.append(row)
    return rows


def main():
    runs, tasks, out = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    prim = tasks[tasks.role == 'primary'].task.tolist()
    parts = Parallel(n_jobs=min(16, len(prim)))(delayed(run)(runs, t) for t in prim)
    d = pd.DataFrame([r for p in parts for r in p])
    d.to_csv(out, index=False)
    for r0 in (0.2, 0.5):
        x = d[(d.r0 == r0) & d.np_claim.astype(bool)]
        low = x.inner_comb_rmin < r0
        print(f'== r0 {r0}: NP claims {len(x)}, failed {int(x.np_fail.sum())}')
        print('  combined inner Rmin below r0 in', int(low.sum()), 'claims; failed among them',
              int(x[low].np_fail.sum()), '; failed among the others', int(x[~low].np_fail.sum()), 'of', int((~low).sum()))
        print('  mean conflict share', round(x.conflict_share.mean(), 3))
        for lab, m in (('test endpoint count < 30', x.n_test_min < 30), ('>= 30', x.n_test_min >= 30)):
            y = d[(d.r0 == r0)]
            yy = y[(y.n_test_min < 30) if lab.startswith('test') else (y.n_test_min >= 30)]
            rc = yy.r10_claim.astype(bool)
            print(f'  {lab}: NP {int(x[m].np_fail.sum())}/{int(m.sum())}, R10 {int(yy.r10_fail.sum())}/{int(rc.sum())}')


if __name__ == '__main__':
    main()
