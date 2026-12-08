"""Macros and tables for the further baselines, the refitting simulation, the floor curve and the triage
example (extra_baselines.py, sim_np_refit.py, floor_curve.py, compare_baselines.py).

Writes numbers_rev.tex, tables/tab_baselines_ext.tex (tables/tab_baselines_np.tex of make_numbers_npc.py
with rows for the QWK-tuned shift and the per-endpoint multipliers; run make_numbers_npc.py first) and
tables/tab_s_floor_curve.tex.

Usage: python make_numbers_rev.py <novelty/out dir> <manuscript dir>
"""
import sys
from pathlib import Path

import pandas as pd

OUT, MS = Path(sys.argv[1]), Path(sys.argv[2])
M = {}


def pct(x, fmt='{:.1f}'):
    return fmt.format(100 * x)


# further baselines
rows = {}
NAMES = {'QT': 'QWK-tuned shift', 'PE': 'Per-endpoint multipliers (plug-in)'}
for tag, fn in (('D', 'extra_baselines_3a.csv'), ('C', 'extra_baselines_3c.csv')):
    d = pd.read_csv(OUT / fn)
    for fl, ftag in (('0.2', 'A'), ('1/K', 'K')):
        for rule in ('QT', 'PE'):
            dec = d[(d.level == 'decision') & (d.floor == fl) & (d.rule == rule)]
            cell = d[(d.level == 'cell') & (d.floor == fl) & (d.rule == rule)]
            cl = dec.flag.astype(bool)
            key = f'Xb{tag}{ftag}{rule}'
            M[key + 'Qwk'] = f'{cell.qwk.mean():.3f}'
            M[key + 'Rmin'] = f'{cell.r_min.mean():.2f}'
            M[key + 'Fa'] = f'{cell.fa_mean.mean():.2f}'
            M[key + 'Fone'] = f'{cell.f1_mean.mean():.2f}'
            if cl.any():
                M[key + 'Claim'] = pct(cl.mean(), '{:.0f}')
                M[key + 'V'] = pct(dec.violation.sum() / cl.sum())
            if fl == '0.2':
                claim = '--' if not cl.any() else pct(cl.mean(), '{:.0f}')
                fail = '--' if not cl.any() else pct(dec.violation.sum() / cl.sum())
                rows.setdefault(tag, []).append(
                    f'{NAMES[rule]} & {claim} & {fail} & {cell.qwk.mean():.3f} & {cell.r_min.mean():.3f} & '
                    f'{cell.prec_mean.mean():.3f} & {cell.f1_mean.mean():.3f} & {cell.fa_mean.mean():.3f} \\\\')
    qt = d[(d.level == 'decision') & (d.floor == '0.2') & (d.rule == 'QT')]
    M[f'Xb{tag}QTShiftZero'] = pct((qt['shift'] == 0).mean(), '{:.0f}')
    M[f'Xb{tag}QTShiftMean'] = f'{qt["shift"].mean():.2f}'

body = (MS / 'tables' / 'tab_baselines_np.tex').read_text(encoding='utf-8').splitlines()
out, block = [], None
for line in body:
    if 'Development data' in line:
        block = 'D'
    elif 'Confirmatory sources' in line:
        block = 'C'
    out.append(line)
    if line.startswith('NP thresholds, cluster-adjusted'):
        out.extend(rows[block])
(MS / 'tables' / 'tab_baselines_ext.tex').write_text('\n'.join(out) + '\n', encoding='utf-8', newline='\n')

# refitting simulation
if (OUT / 'sim_np_refit.csv').exists():
    s = pd.read_csv(OUT / 'sim_np_refit.csv')
    M['SrDecisions'] = f'{len(s[s.rule == "R10"]):,}'
    for nset, ntag in ((None, ''), (600, 'Small'), (1500, 'Large')):
        g0 = s if nset is None else s[s.n == nset]
        for rule, rtag in (('R7', 'C'), ('R10', 'S'), ('NP', 'N')):
            g = g0[g0.rule == rule]
            cl = g.claim.astype(bool)
            key = f'Sr{rtag}{ntag}'
            M[key + 'Claims'] = f'{int(cl.sum()):,}'
            M[key + 'Claim'] = pct(cl.mean(), '{:.0f}')
            M[key + 'FailRefit'] = f'{int(g.fail_refit.sum())}'
            M[key + 'FailNoRefit'] = f'{int(g.fail_norefit.sum())}'
            M[key + 'VRefit'] = pct(g.fail_refit.sum() / max(cl.sum(), 1), '{:.2f}')
            M[key + 'VNoRefit'] = pct(g.fail_norefit.sum() / max(cl.sum(), 1), '{:.2f}')
            M[key + 'RminRefit'] = f'{g.rmin_refit.mean():.2f}'
            M[key + 'RminNoRefit'] = f'{g.rmin_norefit.mean():.2f}'

# why the Neyman-Pearson thresholds fail: combined rule and test-fold size (np_conflict.py)
for tag, fn in (('D', 'np_conflict_3a.csv'), ('C', 'np_conflict_3c.csv')):
    if not (OUT / fn).exists():
        continue
    d = pd.read_csv(OUT / fn)
    for r0, rt in ((0.2, 'b'), (0.5, 'e')):
        x = d[(d.r0 == r0) & d.np_claim.astype(bool)]
        low = x.inner_comb_rmin < r0
        small = x.n_test_min < 30
        fail = x.np_fail.astype(bool)
        key = f'Cf{tag}{rt}'
        M[key + 'Claims'] = str(len(x))
        M[key + 'Fail'] = str(int(fail.sum()))
        M[key + 'Low'] = str(int(low.sum()))
        M[key + 'LowFail'] = str(int(fail[low].sum()))
        M[key + 'Conflict'] = pct(x.conflict_share.mean())
        M[key + 'Small'] = str(int(small.sum()))
        M[key + 'SmallFail'] = str(int(fail[small].sum()))

# floor curve
tab = []
for tag, fn, lab in (('D', 'floor_curve_3a.csv', 'Development data'), ('C', 'floor_curve_3c.csv', 'Confirmatory sources')):
    d = pd.read_csv(OUT / fn)
    dec, cell = d[d.level == 'decision'], d[d.level == 'cell']
    tab.append(f'\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{lab}}}}}\\\\')
    for i, r0 in enumerate(sorted(d.r0.unique())):  # macro suffix a..e for floors 0.1..0.5 (no digits in names)
        cells = []
        for rule, rtag in (('R7', 'C'), ('R10', 'S'), ('NP-C', 'N'), ('R3', 'F')):
            dd = dec[(dec.r0 == r0) & (dec.rule == rule)]
            cc = cell[(cell.r0 == r0) & (cell.rule == rule)]
            cl = dd.flag.astype(bool)
            v = dd.violation.sum() / cl.sum() if cl.any() else float('nan')
            key = f'Fv{tag}{rtag}{"abcde"[i]}'
            M[key + 'Claim'] = pct(cl.mean(), '{:.0f}')
            M[key + 'V'] = '--' if not cl.any() else pct(v)
            M[key + 'Rmin'] = f'{cc.r_min.mean():.2f}'
            M[key + 'Qwk'] = f'{cc.qwk.mean():.3f}'
            M[key + 'Fa'] = f'{cc.fa_mean.mean():.2f}'
            if rule != 'R3':
                cells.append(f'{M[key + "Claim"]} & {M[key + "V"]} & {M[key + "Rmin"]}')
        tab.append(f'{r0:.1f} & ' + ' & '.join(cells) + ' \\\\')
    for rule, rtag in (('R7', 'C'), ('R10', 'S'), ('NP-C', 'N')):
        dd = dec[dec.rule == rule]
        v = dd.groupby('r0').apply(lambda x: x.violation.sum() / max(x.flag.astype(bool).sum(), 1))
        M[f'Fv{tag}{rtag}MaxV'] = pct(v.max())
    if tag == 'D':
        tab.append('\\midrule')
(MS / 'tables' / 'tab_s_floor_curve.tex').write_text('\n'.join(tab) + '\n', encoding='utf-8', newline='\n')

# triage example: NHAMCS, Frank-Hall family, r0 = 0.2 (compare_baselines.py cells)
b = pd.read_csv(OUT / 'baselines_3c.csv')
c = b[(b.task == 'nhamcs_triage') & (b.level == 'cell') & (b.floor == '0.2') & (b.family == 'fh')].set_index('rule')
for rule, rtag in (('R1', 'Q'), ('R7', 'C'), ('R10', 'S'), ('NP', 'N')):
    r = c.loc[rule]
    M[f'Tri{rtag}Rec'] = f'{r.rec_low:.2f}'
    M[f'Tri{rtag}Prec'] = f'{r.prec_low:.3f}'
    M[f'Tri{rtag}Fa'] = f'{r.fa_low:.2f}'
    M[f'Tri{rtag}RecHigh'] = f'{r.rec_high:.2f}'
    M[f'Tri{rtag}Qwk'] = f'{r.qwk:.2f}'

tex = ['% Generated by novelty/make_numbers_rev.py; do not edit by hand.']
tex += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(M.items())]
(MS / 'numbers_rev.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8', newline='\n')
print(len(M), 'macros')
