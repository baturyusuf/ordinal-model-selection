"""Evaluation A of the decoupled certified shift (DECOUPLED_SHIFT.md): predictions D1-D5 on the stored stage-6
runs (nested cross-validation, nine sources), from the output of dcs_eval.py.

D1  V(R14q) <= delta at r0 = 0.2.
D2  QWK: mean over task-family cells of R14q minus R10 > 0; lower end of the source-bootstrap 95% interval > 0.
D3  false-alarm rate (mean of the two endpoints): R14q minus R10, upper end of the interval < 0.
D4  smaller endpoint recall: R14q minus R10, lower end of the interval >= -0.02.
D5  claim rate of R14q at least that of R10 minus 0.10.
Source bootstrap: 2000 resamples of the nine sources, cells weighted by their number within a source, seed 20261214.
Everything else (other floors, R14, the 1000-row tables) is descriptive.

Usage: python dcs_confirm.py <dcs_eval csv> <out json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DELTA, BOOT_N, SEED = 0.10, 2000, 20261214


def boot_diff(cell, a, b, rng):
    diff = (cell[a] - cell[b])
    by = diff.groupby(level='task')
    src = list(by.groups)
    s, w = by.sum().reindex(src).to_numpy(), by.size().reindex(src).to_numpy(float)
    idx = rng.integers(0, len(src), size=(BOOT_N, len(src)))
    bs = s[idx].sum(1) / w[idx].sum(1)
    return float(diff.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    d = pd.read_csv(sys.argv[1])
    out = Path(sys.argv[2])
    res = {'summary': {}, 'predictions': {}}
    for fl in sorted(d.floor.astype(str).unique()):
        dec = d[(d.level == 'decision') & (d.floor.astype(str) == fl)]
        cell = d[(d.level == 'cell') & (d.floor.astype(str) == fl)]
        s = {}
        for ru, x in dec.groupby('rule'):
            cl = x.flag.astype(bool)
            c = cell[cell.rule == ru]
            s[ru] = {'decisions': int(len(x)), 'claims': int(cl.sum()), 'claim_rate': float(cl.mean()),
                     'failures': int(x.violation.sum()), 'V': float(x.violation.sum() / cl.sum()) if cl.any() else None,
                     **{m: float(c[m].mean()) for m in ('qwk', 'r_min', 'fa_mean', 'f1_mean', 'prec_mean')}}
        rng = np.random.default_rng(SEED)
        piv = {m: cell.set_index(['task', 'family', 'rule'])[m].unstack('rule') for m in ('qwk', 'fa_mean', 'r_min')}
        s['R14q_minus_R10'] = {m: boot_diff(piv[m], 'R14q', 'R10', rng) for m in piv}
        res['summary'][fl] = s
    s = res['summary']['0.2']
    res['predictions'] = {
        'D1': {'V': s['R14q']['V'], 'supported': s['R14q']['V'] <= DELTA},
        'D2': {'qwk_diff': s['R14q_minus_R10']['qwk'], 'supported': s['R14q_minus_R10']['qwk'][1][0] > 0},
        'D3': {'fa_diff': s['R14q_minus_R10']['fa_mean'], 'supported': s['R14q_minus_R10']['fa_mean'][1][1] < 0},
        'D4': {'rmin_diff': s['R14q_minus_R10']['r_min'], 'supported': s['R14q_minus_R10']['r_min'][1][0] >= -0.02},
        'D5': {'claim_rates': [s['R14q']['claim_rate'], s['R10']['claim_rate']],
               'supported': s['R14q']['claim_rate'] >= s['R10']['claim_rate'] - 0.10},
    }
    out.write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(res['predictions'], indent=1))


if __name__ == '__main__':
    main()
