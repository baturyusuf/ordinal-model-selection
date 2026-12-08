"""Development of the threshold-shift rules R10 (certified) and R11 (plug-in) on the stored stage-5
predictions (the Stage 3A data). Exploratory; no model is fitted.

Usage: python shift_dev_3a.py <stage-5 runs dir> <stage3/out3a dir> <output dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'stage3c'))
import analyze_3c as A  # noqa: E402

runs, out3a, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
meta = pd.read_csv(out3a / 'decisions.csv', usecols=['task', 'role', 'source']).drop_duplicates().set_index('task')
names = sorted(meta.index)
parts = Parallel(n_jobs=min(16, len(names)))(delayed(A.task_run)(runs, None, nm) for nm in names)
dec = pd.DataFrame([r for p in parts for r in p['dec']])
pol = pd.DataFrame([r for p in parts for r in p['pol']])
for d in (dec, pol):
    d['source'] = d.task.map(meta.source)
    d['role'] = d.task.map(meta.role)
dec.to_csv(out / 'decisions_shift_3a.csv', index=False)
pol.to_csv(out / 'policies_shift_3a.csv', index=False)

res = {}
for role in ('primary', 'control'):
    dd, pp = dec[dec.role == role], pol[pol.role == role]
    src = sorted(dd.source.unique())
    bi = A.boot_index(len(src))
    res[role] = {f'{a}_vs_{b}': A.compare(dd, pp, a, b, src, bi)
                 for a, b in (('R10_shift_cert', 'R3_floor_maxmin'), ('R10_shift_cert', 'R7_cert_grp'),
                              ('R7_cert_grp', 'R3_floor_maxmin'), ('R11_shift_plugin', 'R3_floor_maxmin'))}
    r1 = pp[pp.config == 'R1_qwk'].set_index(['task', 'family'])
    tab = {}
    for cfg, g in pp.groupby('config'):
        x = dd[dd.config == cfg]
        fl = x[x.flag.astype(str) == 'True']
        gi = g.set_index(['task', 'family'])
        tab[cfg] = {'qwk': float(g.qwk.mean()), 'r_min': float(g.r_min.mean()), 'r_end': float(g.r_end.mean()),
                    'n_mae': float(g.n_mae.mean()), 'n_mmae': float(g.n_mmae.mean()),
                    'claim_rate': float((x.flag.astype(str) == 'True').mean()), 'claims': int(len(fl)),
                    'violations': int(fl.violation.sum()), 'V': float(fl.violation.mean()) if len(fl) else None,
                    'qwk_loss_vs_R1_median': float((r1.qwk - gi.qwk).median()),
                    'qwk_loss_vs_R1_max': float((r1.qwk - gi.qwk).max()),
                    'd_r_min_vs_R1_mean': float((gi.r_min - r1.r_min).mean()),
                    'mean_shift': float(x['shift'].mean())}
    res[role]['rules'] = tab
(out / 'shift_dev_3a.json').write_text(json.dumps(res, indent=1, default=float) + '\n', encoding='utf-8')
cols = ['qwk', 'r_min', 'r_end', 'n_mmae', 'claim_rate', 'claims', 'violations', 'V', 'qwk_loss_vs_R1_median',
        'qwk_loss_vs_R1_max', 'mean_shift']
print(pd.DataFrame(res['primary']['rules']).T[cols].round(3).to_string())
for k_, v in res['primary'].items():
    if k_ != 'rules':
        print(k_, v['decision'], {c: (v[c]['status'], v[c].get('ci95') or (v[c].get('median'), v[c].get('max')))
                                  for c in ('C1', 'C2', 'C3')})
