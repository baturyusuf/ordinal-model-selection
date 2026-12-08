"""Planning only: how often would the draft 3C criteria be met if the new sources behaved like the
stage-3A sources? Resamples whole sources from the 3A stored-prediction results (primary tasks).

Criteria (draft protocol, primary comparison R7 vs R3):
  C1  conditional violation rate V = violations / claims; upper end of the source-bootstrap 95%
      interval of V(R7) - V(R3) below 0. Not testable if R3 has fewer than 10 violations.
  C2  source-level mean of r_min(R7) - r_min(R3) over task x family cells; lower end of the
      source-bootstrap 95% interval at least -0.01.
  C3  per-cell qwk(R3) - qwk(R7): median <= 0.01 and maximum <= 0.05.
Usage: python power_from_3a.py <stage3/out3a> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
A, B = 'R7_cert_grp', 'R3_floor_maxmin'
SECOND = 'R9_ECS'

dec = pd.read_csv(D / 'decisions.csv')
pol = pd.read_csv(D / 'policies.csv')
dec = dec[dec.role == 'primary']
pol = pol[pol.role == 'primary']

info = {c: {'decisions': int((dec.config == c).sum()),
            'flags': {str(k): int(v) for k, v in dec[dec.config == c].flag.value_counts(dropna=False).items()},
            'violations': int(dec[dec.config == c].violation.sum())} for c in (A, B, SECOND)}


def per_source(rule):
    s = dec[dec.config == rule]
    claims = s[s.flag.astype(str) == 'True'].groupby('source').size()      # floor met / certified on inner data
    viol = s[s.violation.astype(bool)].groupby('source').size()
    return claims, viol


def build(rule_a):
    ca, va = per_source(rule_a)
    cb, vb = per_source(B)
    src = sorted(pol.source.unique())
    pa = pol[pol.config == rule_a].set_index(['task', 'family'])
    pb = pol[pol.config == B].set_index(['task', 'family'])
    cells = pa.add_suffix('_a').join(pb.add_suffix('_b'))
    cells['d_rmin'] = cells.r_min_a - cells.r_min_b
    cells['qwk_cost'] = cells.qwk_b - cells.qwk_a
    cells = cells.reset_index()
    S = {'src': src,
         'ca': np.array([ca.get(s, 0) for s in src], float), 'va': np.array([va.get(s, 0) for s in src], float),
         'cb': np.array([cb.get(s, 0) for s in src], float), 'vb': np.array([vb.get(s, 0) for s in src], float),
         'drmin': np.array([cells[cells.source_a == s].d_rmin.mean() for s in src]),
         'qwk': [cells[cells.source_a == s].qwk_cost.to_numpy() for s in src]}
    return S, cells


def evaluate(S, idx, rng, nboot=1000):
    ca, va, cb, vb, dr = (S[k][idx] for k in ('ca', 'va', 'cb', 'vb', 'drmin'))
    out = {}
    if vb.sum() < 10:
        out['C1'] = 'not_testable'
    else:
        bi = rng.integers(0, len(idx), size=(nboot, len(idx)))
        with np.errstate(invalid='ignore', divide='ignore'):
            diff = va[bi].sum(1) / ca[bi].sum(1) - vb[bi].sum(1) / cb[bi].sum(1)
        out['C1'] = bool(np.nanpercentile(diff, 97.5) < 0)
    bi = rng.integers(0, len(idx), size=(nboot, len(idx)))
    out['C2'] = bool(np.percentile(dr[bi].mean(1), 2.5) >= -0.01)
    q = np.concatenate([S['qwk'][i] for i in idx])
    out['C3'] = bool(np.median(q) <= 0.01 and q.max() <= 0.05)
    out['all'] = bool(out['C1'] is True and out['C2'] and out['C3'])
    return out


def simulate(rule_a, m, sims=1000, seed=20261207):
    S, cells = build(rule_a)
    rng = np.random.default_rng(seed)
    res = [evaluate(S, rng.integers(0, len(S['src']), size=m), rng) for _ in range(sims)]
    summary = {}
    for k in ('C1', 'C2', 'C3', 'all'):
        vals = [r[k] for r in res]
        summary[k] = {'met': float(np.mean([v is True for v in vals])),
                      'not_testable': float(np.mean([v == 'not_testable' for v in vals]))}
    observed = evaluate(S, np.arange(len(S['src'])), np.random.default_rng(seed))
    summary['observed_3a'] = observed
    summary['observed_values'] = {
        'V_a': float(S['va'].sum() / S['ca'].sum()), 'V_b': float(S['vb'].sum() / S['cb'].sum()),
        'violations_b': int(S['vb'].sum()), 'mean_drmin_by_source': float(S['drmin'].mean()),
        'qwk_cost_median': float(np.median(cells.qwk_cost)), 'qwk_cost_max': float(cells.qwk_cost.max())}
    return summary


result = {'info': info, 'n_sources_3a': int(pol.source.nunique()),
          'R7_vs_R3': {f'm={m}': simulate(A, m) for m in (6, 8, 10, 13)},
          'R9_vs_R3': {f'm={m}': simulate(SECOND, m) for m in (8, 10)}}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, indent=1), encoding='utf-8')
for comp in ('R7_vs_R3', 'R9_vs_R3'):
    for m, s in result[comp].items():
        print(comp, m, {k: (s[k]['met'], s[k]['not_testable']) for k in ('C1', 'C2', 'C3', 'all')})
    print(comp, 'observed 3A', s['observed_3a'], s['observed_values'])
