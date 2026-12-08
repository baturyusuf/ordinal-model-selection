"""Statistical comparison of floor rules on the stored predictions (Stage 3A), with sources as the
independent units (the two wine tasks form one source; families averaged within source).

Usage: python compare_rules.py <out3a dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

D = Path(sys.argv[1])
p = pd.read_csv(D / 'policies.csv')
p = p[p.role == 'primary']
rng = np.random.default_rng(20261207)
pairs = [('R7_cert_grp', 'R3_floor_maxmin'), ('R9_ECS', 'R3_floor_maxmin'), ('R9_ECS', 'R7_cert_grp'),
         ('R4_floor_maxmin_aug', 'R3_floor_maxmin'), ('R5_adaptive', 'R3_floor_maxmin'), ('R3_floor_maxmin', 'R1_qwk'),
         ('R7_cert_grp', 'R1_qwk'), ('R9_ECS', 'R1_qwk')]
out = {}
for a, b in pairs:
    res = {}
    for metric in ('r_min', 'r_end', 'qwk'):
        x = p[p.config == a].set_index(['source', 'task', 'family'])[metric]
        y = p[p.config == b].set_index(['source', 'task', 'family'])[metric]
        d = (x - y).groupby(level='source').mean()
        nz = d[d.abs() > 1e-12]
        pval = float(wilcoxon(nz, method='exact').pvalue) if len(nz) >= 2 else float('nan')
        boots = [d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(4000)]
        res[metric] = {'sources': int(len(d)), 'pos': int((d > 1e-12).sum()), 'neg': int((d < -1e-12).sum()),
                       'mean': float(d.mean()), 'ci': [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                       'wilcoxon_p': pval}
    out[f'{a} - {b}'] = res
(D / 'rule_comparisons.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
for k, v in out.items():
    print(k)
    for metric, r in v.items():
        print(f"   {metric:6s} +{r['pos']}/-{r['neg']} of {r['sources']}  mean {r['mean']:+.4f} CI [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]  p={r['wilcoxon_p']:.3f}")
