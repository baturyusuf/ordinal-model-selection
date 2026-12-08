"""Summaries of Stage 3A (rules on stored stage-5 predictions) for the report and gate G4.

Usage: python summarize_3a.py <out3a dir>
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
pol = pd.read_csv(D / 'policies.csv')
dec = pd.read_csv(D / 'decisions.csv')
stress = pd.read_csv(D / 'stress.csv')
prim_pol = pol[pol.role == 'primary']
prim_dec = dec[dec.role == 'primary']
ref = prim_pol[prim_pol.config == 'R1_qwk'].set_index(['task', 'family'])
rows = {}
for cfg, g in prim_pol.groupby('config'):
    g = g.set_index(['task', 'family'])
    d_end = g.r_end - ref.r_end
    d_min = g.r_min - ref.r_min
    d_qwk = g.qwk - ref.qwk
    dd = prim_dec[prim_dec.config == cfg]
    flagged = dd[dd.flag == True]  # noqa: E712
    has_flag = dd.flag.notna().any()
    # stability: mean pairwise agreement of the selected candidate over the six decisions of a cell
    stab = dd.groupby(['task', 'family']).candidate.apply(
        lambda c: np.mean([a == b for a, b in combinations(list(c), 2)])).mean()
    rows[cfg] = {
        'cells': int(len(g)), 'qwk_mean': float(g.qwk.mean()), 'r_end_mean': float(g.r_end.mean()),
        'r_min_mean': float(g.r_min.mean()), 'n_mae_mean': float(g.n_mae.mean()), 'n_amae_mean': float(g.n_amae.mean()),
        'n_mmae_mean': float(g.n_mmae.mean()), 'macro_f1_mean': float(g.macro_f1.mean()),
        'd_r_end_median': float(d_end.median()), 'd_r_end_min': float(d_end.min()),
        'cells_r_end_below_-0.02': int((d_end < -0.02).sum()), 'worst_cell': str(d_end.idxmin()),
        'd_r_min_median': float(d_min.median()), 'd_r_min_min': float(d_min.min()),
        'qwk_loss_median': float(-d_qwk.median()), 'qwk_loss_max': float(-d_qwk.min()),
        'flag_rate': float((dd.flag == True).mean()) if has_flag else None,  # noqa: E712
        'violation_rate_flagged': float(flagged.violation.mean()) if len(flagged) else None,
        'flagged_decisions': int(len(flagged)),
        'stability': float(stab), 'ms_per_decision': float(1000 * dd.seconds.mean()),
        'corrected_or_weighted_share': float(dd.candidate.str.endswith(('balanced', 'pc')).mean()),
        'pc_share': float(dd.candidate.str.endswith('pc').mean()),
    }
summ = {'rules': rows}
# certification by task for ECS
e = prim_dec[prim_dec.config == 'R9_ECS']
summ['ecs_cert_rate_by_task'] = e.groupby('task').flag.apply(lambda v: round(float((v == True).mean()), 2)).to_dict()  # noqa: E712
f = prim_dec[prim_dec.config == 'R3_floor_maxmin']
summ['floor_feasible_rate_by_task'] = f.groupby('task').flag.apply(lambda v: round(float((v == True).mean()), 2)).to_dict()  # noqa: E712
# stress test: mean over draws, relative to QWK in the same draw
s = stress[stress.role == 'primary']
sref = s[s.config == 'R1_qwk'].set_index(['task', 'family', 'g', 'draw'])
st = {}
for (cfg, g), x in s.groupby(['config', 'g']):
    x = x.set_index(['task', 'family', 'g', 'draw'])
    d_end = (x.r_end - sref.r_end).groupby(level=['task', 'family']).mean()
    st[f'{cfg}|g{g}'] = {'cells': int(d_end.size), 'd_r_end_min': float(d_end.min()), 'd_r_end_median': float(d_end.median()),
                         'cells_below_-0.02': int((d_end < -0.02).sum()), 'r_min_mean': float(x.r_min.mean())}
summ['stress'] = st
ml = s[s.task == 'movielens100k']
mref = ml[ml.config == 'R1_qwk'].set_index(['family', 'g', 'draw'])
summ['stress_movielens'] = {f'{cfg}|g{g}': float((x.set_index(['family', 'g', 'draw']).r_end - mref.r_end).mean())
                            for (cfg, g), x in ml.groupby(['config', 'g'])}
(D / 'summary_3a.json').write_text(json.dumps(summ, indent=1) + '\n', encoding='utf-8')
cols = ['qwk_mean', 'r_end_mean', 'r_min_mean', 'd_r_end_median', 'd_r_end_min', 'cells_r_end_below_-0.02', 'qwk_loss_median',
        'qwk_loss_max', 'flag_rate', 'violation_rate_flagged', 'stability', 'pc_share']
print(pd.DataFrame(rows).T[cols].round(3).to_string())
print('ECS cert by task:', summ['ecs_cert_rate_by_task'])
print('floor feasible by task:', summ['floor_feasible_rate_by_task'])
print(pd.DataFrame(st).T.round(3).to_string())
print('movielens stress d_r_end:', {k: round(v, 3) for k, v in summ['stress_movielens'].items()})
