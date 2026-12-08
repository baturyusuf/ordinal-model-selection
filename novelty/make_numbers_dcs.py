"""Macros and table rows for the decoupled certified shift (DECOUPLED_SHIFT.md).

Reads dcs_dev_3a.csv, dcs_conf_3c.csv, dcs_confirm_3c.json, dcs_conf_3c_n1000.csv, baselines_3c.csv, sim_dcs.csv
and fixedcal_dcs_results.json from <novelty/out>. Writes numbers_dcs.tex, tables/tab_baselines_dcs.tex
(tables/tab_baselines_ext.tex with a row for R14q in each block; run make_numbers_rev.py first),
tables/tab_fixedcal_dcs.tex (tables/tab_fixedcal.tex with a row for R14q) and tables/tab_s_dcs_floors.tex.

Usage: python make_numbers_dcs.py <novelty/out dir> <manuscript dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

OUT, MS = Path(sys.argv[1]), Path(sys.argv[2])
M = {}


def pct(x, d=1):
    return '--' if x is None else f'{100 * x:.{d}f}'


def summary(path, fl):
    d = pd.read_csv(OUT / path)
    d['floor'] = d.floor.astype(str)
    dec, cell = d[(d.level == 'decision') & (d.floor == fl)], d[(d.level == 'cell') & (d.floor == fl)]
    s = {}
    for ru in ('R10', 'R14', 'R14q'):
        x, c = dec[dec.rule == ru], cell[cell.rule == ru]
        cl = x.flag.astype(bool)
        s[ru] = {'claim': cl.mean(), 'claims': int(cl.sum()), 'fail': int(x.violation.sum()),
                 'V': x.violation.sum() / cl.sum() if cl.any() else None, 'qwk': c.qwk.mean(), 'rmin': c.r_min.mean(),
                 'fa': c.fa_mean.mean(), 'f1': c.f1_mean.mean(), 'prec': c.prec_mean.mean()}
    return s, d


rows = {}
for tag, path in (('D', 'dcs_dev_3a.csv'), ('C', 'dcs_conf_3c.csv'), ('S', 'dcs_conf_3c_n1000.csv')):
    for fl, ftag in (('0.2', 'A'), ('1/K', 'K'), ('0.5', 'E')):
        s, _ = summary(path, fl)
        for ru, rtag in (('R10', 'S'), ('R14', 'D'), ('R14q', 'Q')):
            v, key = s[ru], f'Dc{tag}{ftag}{rtag}'
            M[key + 'Claim'] = pct(v['claim'], 0)
            M[key + 'Claims'] = str(v['claims'])
            M[key + 'Fail'] = str(v['fail'])
            M[key + 'V'] = pct(v['V'])
            M[key + 'Qwk'] = f'{v["qwk"]:.3f}'
            M[key + 'Rmin'] = f'{v["rmin"]:.3f}'
            M[key + 'Fa'] = f'{v["fa"]:.3f}'
            M[key + 'Fone'] = f'{v["f1"]:.3f}'
        if fl == '0.2' and tag in 'DC':
            v = s['R14q']
            rows[tag] = (f'Decoupled certified shift & {pct(v["claim"], 0)} & {pct(v["V"])} & {v["qwk"]:.3f} & '
                         f'{v["rmin"]:.3f} & {v["prec"]:.3f} & {v["f1"]:.3f} & {v["fa"]:.3f} \\\\')

s_, _ = summary('dcs_conf_3c.csv', '0.2')
M['DcCAQRminShort'] = f'{s_["R14q"]["rmin"]:.2f}'

# QWK loss relative to QWK selection on the stage-6 runs (r0 = 0.2)
b = pd.read_csv(OUT / 'baselines_3c.csv')
q1 = b[(b.level == 'cell') & (b.floor == '0.2') & (b.rule == 'R1')].set_index(['task', 'family']).qwk
_, d = summary('dcs_conf_3c.csv', '0.2')
for ru, rtag in (('R10', 'S'), ('R14q', 'Q')):
    x = d[(d.level == 'cell') & (d.floor == '0.2') & (d.rule == ru)].set_index(['task', 'family']).qwk
    loss = (q1 - x).dropna()
    M[f'DcLoss{rtag}Mean'], M[f'DcLoss{rtag}Med'], M[f'DcLoss{rtag}Max'] = (f'{loss.mean():.3f}', f'{loss.median():.3f}',
                                                                           f'{loss.max():.3f}')

# triage example (NHAMCS, Frank-Hall family, r0 = 0.2)
tc = d[(d.level == 'cell') & (d.floor == '0.2') & (d.task == 'nhamcs_triage') & (d.family == 'fh') & (d.rule == 'R14q')].iloc[0]
M['TriDRec'], M['TriDQwk'] = f'{tc.rec_low:.2f}', f'{tc.qwk:.2f}'
M['TriDFa'], M['TriDRecHigh'] = f'{tc.fa_low:.2f}', f'{tc.rec_high:.2f}'

# pre-specified predictions D1-D5
p = json.loads((OUT / 'dcs_confirm_3c.json').read_text(encoding='utf-8'))['predictions']
for key, nm, lab in (('D2', 'qwk_diff', 'Qwk'), ('D3', 'fa_diff', 'Fa'), ('D4', 'rmin_diff', 'Rmin')):
    est, (lo, hi) = p[key][nm]
    M[f'DcDiff{lab}Est'], M[f'DcDiff{lab}Lo'], M[f'DcDiff{lab}Hi'] = f'{est:+.3f}', f'{lo:+.3f}', f'{hi:+.3f}'
M['DcSupported'] = str(sum(p[k]['supported'] for k in p))
M['DcPredN'] = str(len(p))

# development across floors and supplementary table of floors
tab = []
for tag, path, lab in (('D', 'dcs_dev_3a.csv', 'Development data'), ('C', 'dcs_conf_3c.csv', 'Stage-6 sources')):
    d = pd.read_csv(OUT / path)
    d['floor'] = d.floor.astype(str)
    tab.append(f'\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{lab}}}}}\\\\')
    better_q = 0
    for fl in ('0.1', '0.2', '0.3', '0.4', '0.5', '1/K'):
        s, _ = summary(path, fl)
        a, c = s['R10'], s['R14q']
        better_q += c['qwk'] > a['qwk']
        flab = '$1/K$' if fl == '1/K' else fl
        tab.append(f'{flab} & {pct(a["claim"], 0)} & {pct(a["V"])} & {a["qwk"]:.3f} & {a["fa"]:.3f} & '
                   f'{pct(c["claim"], 0)} & {pct(c["V"])} & {c["qwk"]:.3f} & {c["fa"]:.3f} \\\\')
    M[f'Dc{tag}FloorsQwkBetter'] = str(better_q)
    if tag == 'D':
        tab.append('\\midrule')
(MS / 'tables' / 'tab_s_dcs_floors.tex').write_text('\n'.join(tab) + '\n', encoding='utf-8', newline='\n')

# simulation
if (OUT / 'sim_dcs.csv').exists():
    s = pd.read_csv(OUT / 'sim_dcs.csv')
    for des, dtag in (('holdout', 'H'), ('nested', 'N')):
        g0 = s[s.design == des]
        M[f'Sd{dtag}Decisions'] = f'{len(g0[g0.rule == "R14q"]):,}'
        for ru, rtag in (('R10', 'S'), ('R14q', 'Q'), ('NP', 'N')):
            g = g0[g0.rule == ru]
            cl = g.claim.astype(bool)
            key = f'Sd{dtag}{rtag}'
            M[key + 'Claims'] = f'{int(cl.sum()):,}'
            M[key + 'Claim'] = pct(cl.mean(), 0)
            M[key + 'Fail'] = str(int(g.fail.sum()))
            M[key + 'V'] = pct(g.fail.sum() / max(cl.sum(), 1), 2)
            M[key + 'Qwk'] = f'{g.qwk.mean():.3f}'
            M[key + 'Rmin'] = f'{g.r_min.mean():.3f}'
            M[key + 'Fa'] = f'{g.fa.mean():.3f}'

# fixed models and a separate calibration set
if (OUT / 'fixedcal_dcs_results.json').exists():
    f = json.loads((OUT / 'fixedcal_dcs_results.json').read_text(encoding='utf-8'))
    s = f['summary']
    for key in ('cal2500__0.2', 'cal1000__0.2', 'cal2500__1/K', 'cal1000__1/K'):
        kt = {'cal2500__0.2': 'A', 'cal1000__0.2': 'B', 'cal2500__1/K': 'KA', 'cal1000__1/K': 'KB'}[key]
        for ru, rtag in (('R10', 'S'), ('R14q', 'Q'), ('NP', 'N')):
            v = s[key][ru]
            m = f'Fd{rtag}{kt}'
            M[m + 'Claim'] = pct(v['claim_rate'], 0)
            M[m + 'Claims'] = str(v['claims'])
            M[m + 'Fail'] = str(v['failures'])
            M[m + 'V'] = pct(v['V'])
            M[m + 'Clear'] = str(v['clear_failures'])
            M[m + 'Qwk'] = f'{v["qwk"]:.3f}'
            M[m + 'Rmin'] = f'{v["r_min"]:.3f}'
            M[m + 'Fa'] = f'{v["fa_mean"]:.3f}'
    for col, nm in (('qwk', 'Qwk'), ('fa_mean', 'Fa'), ('r_min', 'Rmin')):
        est, (lo, hi) = s['cal2500__0.2']['R14q_minus_R10'][col]
        M[f'FdDiff{nm}Est'], M[f'FdDiff{nm}Lo'], M[f'FdDiff{nm}Hi'] = f'{est:+.3f}', f'{lo:+.3f}', f'{hi:+.3f}'
    pr = f['predictions']
    M['FdSupported'] = str(sum(bool(pr[k]) for k in ('F1_supported', 'F2_supported', 'F3_supported')))
    a, b_ = s['cal2500__0.2']['R14q'], s['cal1000__0.2']['R14q']
    row = (f'Decoupled certified shift & {pct(a["claim_rate"], 0)} & {pct(a["V"])} & {pct(a["V_clear"])} & '
           f'{pct(b_["claim_rate"], 0)} & {pct(b_["V"])} & {pct(b_["V_clear"])} & {a["qwk"]:.3f} & {a["r_min"]:.3f} & '
           f'{a["fa_mean"]:.3f} \\\\')
    body = (MS / 'tables' / 'tab_fixedcal.tex').read_text(encoding='utf-8').splitlines()
    out = []
    for line in body:
        out.append(line)
        if line.startswith('Certified shift'):
            out.append(row)
    (MS / 'tables' / 'tab_fixedcal_dcs.tex').write_text('\n'.join(out) + '\n', encoding='utf-8', newline='\n')

body = (MS / 'tables' / 'tab_baselines_ext.tex').read_text(encoding='utf-8').splitlines()
out, block = [], None
for line in body:
    if 'Development data' in line:
        block = 'D'
    elif 'Confirmatory sources' in line:
        block = 'C'
    out.append(line)
    if line.startswith('Certified shift'):
        out.append(rows[block])
(MS / 'tables' / 'tab_baselines_dcs.tex').write_text('\n'.join(out) + '\n', encoding='utf-8', newline='\n')

tex = ['% Generated by novelty/make_numbers_dcs.py; do not edit by hand.']
tex += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(M.items())]
(MS / 'numbers_dcs.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8', newline='\n')
print(len(M), 'macros')
