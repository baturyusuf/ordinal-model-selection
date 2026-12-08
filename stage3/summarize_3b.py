"""Summaries of the Stage 3B simulations and gates G1-G3 (PROTOCOL_3AB.md).

Usage: python summarize_3b.py <out3b dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
DELTA, R0 = 0.10, 0.2
h = pd.read_csv(D / 'sim_holdout.csv')
sub = pd.read_csv(D / 'sim_sub.csv')
nest = pd.read_csv(D / 'sim_nested.csv')
cell = ['k', 'p', 'lam', 'n_val', 'family']
out = {}


def rule_table(df, keys):
    ref = df[df.rule == 'R1_qwk'].set_index(keys + ['rep'])
    rows = {}
    for rid, g in df.groupby('rule'):
        g2 = g.set_index(keys + ['rep'])
        d_end = (g2.r_end - ref.r_end).groupby(level=keys).mean()
        d_min = (g2.r_min - ref.r_min).groupby(level=keys).mean()
        d_qwk = (g2.qwk - ref.qwk).groupby(level=keys).mean()
        flagged = g[g.flag == True]  # noqa: E712
        rows[rid] = {'r_min_mean': float(g.r_min.mean()), 'r_end_mean': float(g.r_end.mean()), 'qwk_mean': float(g.qwk.mean()),
                     'flag_rate': float((g.flag == True).mean()) if g.flag.notna().any() else None,  # noqa: E712
                     'violation_rate_flagged': float(flagged.violation.mean()) if len(flagged) else None,
                     'flagged': int(len(flagged)),
                     'share_true_r_min_below_r0': float((g.r_min < R0).mean()),
                     'cell_d_r_end_min': float(d_end.min()), 'cell_d_r_end_median': float(d_end.median()),
                     'cell_d_r_min_min': float(d_min.min()), 'cell_d_r_min_median': float(d_min.median()),
                     'cell_qwk_loss_max': float(-d_qwk.min()), 'cell_qwk_loss_median': float(-d_qwk.median())}
    return rows


out['holdout_rules'] = rule_table(h, cell)
# G1a: certified-violation rate for R9 and R7, pooled and per cell
g1 = {}
for rid in ('R7_cert', 'R9_ECS'):
    f = h[(h.rule == rid) & (h.flag == True)]  # noqa: E712
    rate = f.violation.mean()
    se = np.sqrt(rate * (1 - rate) / len(f)) if len(f) else np.nan
    per = f.groupby(cell).agg(n=('violation', 'size'), v=('violation', 'mean'))
    big = per[per.n >= 30]
    g1[rid] = {'pooled_rate': float(rate), 'se': float(se), 'n_certified': int(len(f)),
               'pass_pooled': bool(rate <= DELTA + 2 * se), 'cells_ge30': int(len(big)),
               'max_cell_rate_ge30': float(big.v.max()) if len(big) else None,
               'cells_above_2delta': int((big.v > 2 * DELTA).sum())}
# event of Proposition 5 (any certified candidate in the aug pool violates), per replication
ev = h[h.rule == 'R9_ECS'].drop_duplicates(cell + ['rep'])
g1['prop5_event_rate_aug'] = float(ev.any_certified_bad_aug.mean())
out['G1a'] = g1
# G1b nested CV
g1b = {}
for rid in ('R7_cert', 'R9_ECS', 'R3_floor_maxmin', 'R4_floor_maxmin_aug'):
    f = nest[(nest.rule == rid) & (nest.flag == True)]  # noqa: E712
    g1b[rid] = {'rate': float(f.violation.mean()) if len(f) else None, 'n': int(len(f)),
                'by_cell': f.groupby(['p', 'lam', 'family']).violation.mean().round(3).to_dict()}
g1b = {k: {kk: ({str(a): b for a, b in vv.items()} if isinstance(vv, dict) else vv) for kk, vv in v.items()} for k, v in g1b.items()}
out['G1b_nested'] = g1b
# G2: floor violation among feasible in p = 0.03 cells
f3 = h[(h.rule == 'R3_floor_maxmin') & (h.flag == True)]  # noqa: E712
g2 = f3.groupby('p').violation.mean().to_dict()
g2_cells = f3[f3.p == 0.03].groupby(cell).violation.mean()
out['G2'] = {'floor_violation_by_p': {str(k): float(v) for k, v in g2.items()},
             'p003_pooled': float(f3[f3.p == 0.03].violation.mean()), 'pass': bool(f3[f3.p == 0.03].violation.mean() > 2 * DELTA),
             'p003_cells_above_2delta': int((g2_cells > 2 * DELTA).sum()), 'p003_cells': int(len(g2_cells))}
# G3: power where the best candidate has true r_min >= r0 + 0.1 and n_val = 1000
g3 = {}
for rid in ('R7_cert', 'R9_ECS'):
    x = h[(h.rule == rid) & (h.n_val == 1000) & (h.best_true_r_min >= R0 + 0.1)]
    g3[rid] = {'cert_rate': float((x.flag == True).mean()), 'n': int(len(x)),  # noqa: E712
               'by_p': x.groupby('p').flag.apply(lambda v: round(float((v == True).mean()), 3)).to_dict()}  # noqa: E712
    g3[rid] = {k: ({str(a): b for a, b in v.items()} if isinstance(v, dict) else v) for k, v in g3[rid].items()}
out['G3'] = g3
# power by factor for R9
x = h[h.rule == 'R9_ECS']
out['R9_cert_rate_by'] = {f: {str(a): round(float(b), 3) for a, b in x.groupby(f).flag.apply(lambda v: (v == True).mean()).items()}  # noqa: E712
                          for f in ('k', 'p', 'lam', 'n_val', 'family')}
# sub-study
out['sub'] = {}
for (t, nz), g in sub.groupby(['temp', 'noise']):
    out['sub'][f'T{t}_noise{nz}'] = rule_table(g, cell + ['temp', 'noise'])
(D / 'summary_3b.json').write_text(json.dumps(out, indent=1, default=str) + '\n', encoding='utf-8')
cols = ['r_min_mean', 'r_end_mean', 'qwk_mean', 'flag_rate', 'violation_rate_flagged', 'share_true_r_min_below_r0',
        'cell_d_r_end_min', 'cell_d_r_min_min', 'cell_d_r_min_median', 'cell_qwk_loss_max', 'cell_qwk_loss_median']
print(pd.DataFrame(out['holdout_rules']).T[cols].round(3).to_string())
print(json.dumps({k: out[k] for k in ('G1a', 'G1b_nested', 'G2', 'G3', 'R9_cert_rate_by')}, indent=1))
for key, tab in out['sub'].items():
    print(key)
    print(pd.DataFrame(tab).T[['r_min_mean', 'qwk_mean', 'flag_rate', 'violation_rate_flagged', 'cell_d_r_min_min', 'cell_qwk_loss_max']].round(3).to_string())
