"""Macros and Figure 8 for the certified threshold shift (nothing typed by hand).

Usage: python make_numbers_novelty.py <novelty/out dir> <manuscript dir>
Needs pandas and matplotlib.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT, MS = Path(sys.argv[1]), Path(sys.argv[2])
M = {}


def m(name, val, fmt='{:.2f}'):
    M[name] = fmt.format(val)


def pct(name, val, fmt='{:.0f}'):
    M[name] = fmt.format(100 * val)


dev = json.loads((OUT / 'shift_dev_3a.json').read_text(encoding='utf-8'))['primary']
ru = dev['rules']
for key, rid in (('Q', 'R1_qwk'), ('F', 'R3_floor_maxmin'), ('C', 'R7_cert_grp'), ('E', 'R9_ECS'),
                 ('S', 'R10_shift_cert'), ('P', 'R11_shift_plugin')):
    r = ru[rid]
    m(f'Sh{key}Rmin', r['r_min']); m(f'Sh{key}Qwk', r['qwk'], '{:.3f}')
    if r['claims']:
        pct(f'Sh{key}Claim', r['claim_rate']); M[f'Sh{key}Claims'] = str(r['claims'])
        M[f'Sh{key}Viols'] = str(r['violations']); pct(f'Sh{key}V', r['V'], '{:.1f}')
    m(f'Sh{key}QwkMax', r['qwk_loss_vs_R1_max'])
m('ShSMeanShift', ru['R10_shift_cert']['mean_shift'])
cmp7 = dev['R10_shift_cert_vs_R7_cert_grp']['C2']
m('ShSvsCMin', cmp7['estimate']); m('ShSvsCMinLo', cmp7['ci95'][0]); m('ShSvsCMinHi', cmp7['ci95'][1])
cmp3 = dev['R10_shift_cert_vs_R3_floor_maxmin']
m('ShSvsFV', -cmp3['C1']['estimate'], '{:.3f}')
M['ShSvsFVLo'] = '{:.3f}'.format(-cmp3['C1']['ci95'][1]); M['ShSvsFVHi'] = '{:.3f}'.format(-cmp3['C1']['ci95'][0])

# Proposition 6(c) with the cluster-adjusted bound: certified floor => certified shift (all stage-5 decisions)
ds = pd.read_csv(OUT / 'decisions_shift_3a.csv')
w = ds.pivot_table(index=['task', 'family', 'repeat', 'fold'], columns='config', values='flag', aggfunc='first').astype(str)
c7, c10 = w['R7_cert_grp'] == 'True', w['R10_shift_cert'] == 'True'
M['ShSupN'] = str(len(w)); M['ShSupExc'] = str(int((c7 & ~c10).sum())); M['ShSupExtra'] = str(int((c10 & ~c7).sum()))

# simulation of the guarantee
sim = json.loads((OUT / 'sim_shift.json').read_text(encoding='utf-8'))
reps = sim['weak']['200']['samples']
M['SimShReps'] = f'{reps:,}'
viol_s = sum(sim[s][n]['R10']['violations'] for s in ('strong', 'weak') for n in ('200', '500', '1000', '3000'))
claims_s = sum(sim[s][n]['R10']['claims'] for s in ('strong', 'weak') for n in ('200', '500', '1000', '3000'))
M['SimShViolS'] = str(viol_s); M['SimShClaimsS'] = f'{claims_s:,}'
pct('SimShPWeakSmall', sim['weak']['200']['R11']['P_claim_and_violation'], '{:.1f}')
pct('SimShPWeakMid', sim['weak']['500']['R11']['P_claim_and_violation'], '{:.1f}')
pct('SimShCertWeakSmall', sim['weak']['200']['R10']['claims'] / reps)

# refit gap
rg = pd.read_csv(OUT / 'refit_gap_3a.csv')
m('RefitGapMean', rg.gap.mean(), '{:.3f}'); m('RefitGapMedian', rg.gap.median(), '{:.3f}')
pct('RefitGapNeg', (rg.gap < 0).mean()); M['RefitGapN'] = f'{len(rg):,}'

# operating curve
oc = pd.read_csv(OUT / 'operating_curve_3a.csv')
p = oc[oc.role == 'primary'].groupby('b')[['d_qwk', 'd_rmin', 'r_min', 'inner_lcb_min']].mean()
for b, tag in ((0.25, 'A'), (0.5, 'B'), (1.0, 'C'), (2.0, 'D')):
    m(f'Oc{tag}Qwk', -p.loc[b, 'd_qwk'], '{:.3f}'); m(f'Oc{tag}Rmin', p.loc[b, 'd_rmin'], '{:.3f}')
M['OcRatioA'] = '{:.0f}'.format(p.loc[0.25, 'd_rmin'] / -p.loc[0.25, 'd_qwk'])
M['OcCells'] = str(oc[oc.role == 'primary'].groupby(['task', 'family']).ngroups)

# the same exploratory checks on the confirmatory-stage runs (if present)
if (OUT / 'operating_curve_3c.csv').exists():
    oc3 = pd.read_csv(OUT / 'operating_curve_3c.csv')
    p3 = oc3.groupby('b')[['d_qwk', 'd_rmin']].mean()
    m('OcCQwkA', -p3.loc[0.25, 'd_qwk'], '{:.3f}'); m('OcCRminA', p3.loc[0.25, 'd_rmin'], '{:.3f}')
    M['OcCRatioA'] = '{:.0f}'.format(p3.loc[0.25, 'd_rmin'] / -p3.loc[0.25, 'd_qwk'])
if (OUT / 'refit_gap_3c.csv').exists():
    rg3 = pd.read_csv(OUT / 'refit_gap_3c.csv')
    m('RefitGapMeanC', rg3.gap.mean(), '{:.3f}'); m('RefitGapMedianC', rg3.gap.median(), '{:.3f}')
dc = OUT.parent.parent / 'stage3c' / 'out' / 'dec.csv'
if dc.exists():
    d3 = pd.read_csv(dc)
    d3 = d3[d3['size'] == 'full']
    w3 = d3.pivot_table(index=['task', 'family', 'repeat', 'fold'], columns='config', values='flag', aggfunc='first').astype(str)
    a7, a10 = w3['R7_cert_grp'] == 'True', w3['R10_shift_cert'] == 'True'
    M['ShSupNC'] = str(len(w3)); M['ShSupExcC'] = str(int((a7 & ~a10).sum())); M['ShSupExtraC'] = str(int((a10 & ~a7).sum()))

# price of the Bonferroni split: R12 certifies only the QWK-selected candidate at level delta
for tag, fn in (('', 'shift_variants_3a.csv'), ('C', 'shift_variants_3c.csv')):
    if (OUT / fn).exists():
        sv = pd.read_csv(OUT / fn)
        for rule, key in (('R10', 'Ten'), ('R12', 'Twelve')):
            d = sv[(sv.level == 'decision') & (sv.rule == rule)]
            c = sv[(sv.level == 'cell') & (sv.rule == rule)]
            fl = d.flag.astype(bool)
            pct(f'Sv{key}Claim{tag}', fl.mean())
            pct(f'Sv{key}V{tag}', d.violation.sum() / fl.sum(), '{:.1f}')
            m(f'Sv{key}Rmin{tag}', c.r_min.mean())

# the certified shift in the Stage 3B simulation design (holdout grid and nested design with refitting)
if (OUT / 'sim3b_shift_holdout.csv').exists():
    hs = pd.read_csv(OUT / 'sim3b_shift_holdout.csv')
    hs['claim'] = hs.flag.astype(str) == 'True'
    for rid, key in (('R1_qwk', 'Q'), ('R3_floor_maxmin', 'F'), ('R7_cert', 'C'), ('R10_shift_cert', 'S'),
                     ('R11_shift_plugin', 'P')):
        d = hs[hs.rule == rid]
        m(f'Sbs{key}Rmin', d.r_min.mean()); m(f'Sbs{key}Qwk', d.qwk.mean(), '{:.3f}')
        pct(f'Sbs{key}Below', (d.r_min < 0.2).mean())
        if d.claim.any():
            pct(f'Sbs{key}Claim', d.claim.mean())
            M[f'Sbs{key}Viols'] = str(int(d.violation.sum())); M[f'Sbs{key}Claims'] = f'{int(d.claim.sum()):,}'
            pct(f'Sbs{key}V', d.violation.sum() / d.claim.sum(), '{:.2f}')
    M['SbsN'] = f"{hs[hs.rule == 'R1_qwk'].shape[0]:,}"
    rare = hs[hs.p == 0.03]
    for rid, key in (('R7_cert', 'C'), ('R10_shift_cert', 'S')):
        d = rare[rare.rule == rid]
        pct(f'Sbs{key}ClaimRare', d.claim.mean()); m(f'Sbs{key}RminRare', d.r_min.mean())
    # worst setting for the plug-in shift
    g = hs[hs.rule == 'R11_shift_plugin'].groupby(['k', 'p', 'lam', 'n_val', 'family'])
    vv = g.apply(lambda d: d.violation.sum() / max(d.claim.sum(), 1))
    pct('SbsPVmaxCell', vv.max())
    g10 = hs[hs.rule == 'R10_shift_cert'].groupby(['k', 'p', 'lam', 'n_val', 'family'])
    v10 = g10.apply(lambda d: d.violation.sum() / max(d.claim.sum(), 1))
    pct('SbsSVmaxCell', v10.max())
    trows = []
    for fac, lab in (('p', 'endpoint share'), ('n_val', 'validation size'), ('k', '$K$'), ('lam', 'signal $\\lambda$'),
                     ('family', 'family')):
        for lev, g in hs.groupby(fac):
            cells = []
            for rid in ('R1_qwk', 'R7_cert', 'R10_shift_cert', 'R11_shift_plugin'):
                d = g[g.rule == rid]
                below = f'{100 * (d.r_min < 0.2).mean():.0f}'
                if rid == 'R1_qwk':
                    cells.append(below)
                    continue
                cells.append(f'{100 * d.claim.mean():.0f} / {below}')
            name = {'po': 'PO', 'rf': 'RF', 'hgb': 'HGB'}.get(lev, lev)
            trows.append(f'{lab} & {name} & ' + ' & '.join(cells) + ' \\\\')
    (MS / 'tables').mkdir(exist_ok=True)
    (MS / 'tables' / 'tab_s_shift_sim.tex').write_text('\n'.join(trows) + '\n', encoding='utf-8', newline='\n')
if (OUT / 'sim3b_shift_nested.csv').exists():
    ns = pd.read_csv(OUT / 'sim3b_shift_nested.csv')
    ns['claim'] = ns.flag.astype(str) == 'True'
    for rid, key in (('R3_floor_maxmin', 'F'), ('R7_cert', 'C'), ('R10_shift_cert', 'S'), ('R11_shift_plugin', 'P')):
        d = ns[ns.rule == rid]
        M[f'Sbn{key}Viols'] = str(int(d.violation.sum())); M[f'Sbn{key}Claims'] = f'{int(d.claim.sum()):,}'
        pct(f'Sbn{key}V', d.violation.sum() / max(d.claim.sum(), 1), '{:.1f}')
        m(f'Sbn{key}Rmin', d.r_min.mean())

# closest methods and endpoint cost (baselines_3a.csv, baselines_3c.csv)
NAMES = {'R1': 'QWK selection', 'R3': 'Floor', 'R7': 'Certified floor', 'R9': 'Certified floor, aug.',
         'R10': 'Certified shift', 'R11': 'Plug-in shift', 'NP': 'NP thresholds per endpoint'}
brows = []
for tag, fn, lab in (('D', 'baselines_3a.csv', 'Development data (stage-5 primary tasks)'),
                     ('C', 'baselines_3c.csv', 'Confirmatory sources (exploratory)')):
    if not (OUT / fn).exists():
        continue
    bl = pd.read_csv(OUT / fn)
    for fl, ftag in (('0.2', 'A'), ('1/K', 'K')):
        dec = bl[(bl.level == 'decision') & (bl.floor == fl)]
        cell = bl[(bl.level == 'cell') & (bl.floor == fl)]
        for rid_ in NAMES:
            d, c = dec[dec.rule == rid_], cell[cell.rule == rid_]
            cl = d.flag.astype(bool)
            key = f'Bl{tag}{ftag}{ {"R1": "Q", "R3": "F", "R7": "C", "R9": "E", "R10": "S", "R11": "P", "NP": "N"}[rid_] }'
            m(key + 'Qwk', c.qwk.mean(), '{:.3f}'); m(key + 'Rmin', c.r_min.mean())
            m(key + 'Prec', c.prec_mean.mean()); m(key + 'Fone', c.f1_mean.mean()); m(key + 'Fa', c.fa_mean.mean())
            if cl.any():
                pct(key + 'Claim', cl.mean()); pct(key + 'V', d.violation.sum() / cl.sum(), '{:.1f}')
            if fl == '0.2':
                claim = '--' if not cl.any() else f'{100 * cl.mean():.0f}'
                fail = '--' if not cl.any() else f'{100 * d.violation.sum() / cl.sum():.1f}'
                brows.append((lab, f'{NAMES[rid_]} & {claim} & {fail} & {c.qwk.mean():.3f} & {c.r_min.mean():.3f} & '
                                   f'{c.prec_mean.mean():.3f} & {c.f1_mean.mean():.3f} & {c.fa_mean.mean():.3f} \\\\'))
if brows:
    lines, cur = [], None
    for lab, row in brows:
        if lab != cur:
            if cur is not None:
                lines.append('\\midrule')
            lines.append(f'\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{lab}}}}}\\\\')
            cur = lab
        lines.append(row)
    (MS / 'tables').mkdir(exist_ok=True)
    (MS / 'tables' / 'tab_baselines.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')

# sensitivity of R10 (supplementary table)
ss = pd.read_csv(OUT / 'shift_sens_3a.csv')
dec, cell = ss[ss.level == 'decision'], ss[ss.level == 'cell']
order = ['base', 'r0=0.1', 'r0=0.3', 'delta=0.05', 'delta=0.20', 'grid 0..2', 'grid step 0.1']
names = {'base': r'$r_0=0.2$, $\delta=0.10$, $b\in\{0,0.25,\dots,4\}$', 'r0=0.1': r'$r_0=0.1$', 'r0=0.3': r'$r_0=0.3$',
         'delta=0.05': r'$\delta=0.05$', 'delta=0.20': r'$\delta=0.20$', 'grid 0..2': r'$b\le 2$',
         'grid step 0.1': r'grid step 0.1'}
rows = []
for v in order:
    d = dec[dec.variant == v]
    c = cell[cell.variant == v]
    cl = d.flag.astype(bool)
    rows.append(f"{names[v]} & {100 * cl.mean():.0f} & {int(d.violation.sum())}/{int(cl.sum())} "
                f"({100 * d.violation.sum() / cl.sum():.1f}) & {d['shift'].mean():.2f} & {c.qwk.mean():.3f} & {c.r_min.mean():.3f} \\\\")
(MS / 'tables').mkdir(exist_ok=True)
(MS / 'tables' / 'tab_s_shift_sens.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')
base = dec[dec.variant == 'base']
vmax = max(dec[dec.variant == v].violation.sum() / dec[dec.variant == v].flag.astype(bool).sum() for v in order)
pct('ShSensVmax', vmax, '{:.1f}')

tex = ['% Generated by novelty/make_numbers_novelty.py; do not edit by hand.']
tex += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(M.items())]
(MS / 'numbers_novelty.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8', newline='\n')

# Figure 8: price of endpoint protection, with the rules on the same axes
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
cells = oc[oc.role == 'primary']
for (t, f), g in cells.groupby(['task', 'family']):
    ax[0].plot(g.b, g.d_rmin, color='0.85', lw=0.6, zorder=1)
ax[0].plot(p.index, p.d_rmin, color='#1f4e79', lw=2.2, label=r'smaller endpoint recall $R_{\min}$', zorder=3)
ax[0].plot(p.index, p.d_qwk, color='#b5523b', lw=2.2, label='QWK', zorder=3)
ax[0].axhline(0, color='0.4', lw=0.6)
ax[0].set_xlabel('shift $b$ of the QWK-selected candidate')
ax[0].set_ylabel('change from $b=0$ (outer folds)')
ax[0].set_title('(a) Shifting the QWK-selected model', fontsize=10, loc='left')
ax[0].legend(frameon=False, fontsize=8, loc='upper left')
ax[0].set_ylim(-0.3, 0.75)
pts = {'R1': ('R1_qwk', 'QWK', 'o', (6, -3)), 'R3': ('R3_floor_maxmin', 'floor', 's', (6, -9)),
       'R7': ('R7_cert_grp', 'certified floor', 'D', (6, 1)),
       'R9': ('R9_ECS', 'certified floor, aug.', 'd', (6, 2)), 'R11': ('R11_shift_plugin', 'plug-in shift', '^', (-8, 7)),
       'R10': ('R10_shift_cert', 'certified shift', '*', (8, -3))}
q0, r0_ = ru['R1_qwk']['qwk'], ru['R1_qwk']['r_min']
for key, (rid, lab, mk, off) in pts.items():
    r = ru[rid]
    ax[1].scatter(r['qwk'] - q0, r['r_min'] - r0_, marker=mk, s=110 if mk == '*' else 45,
                  color='#1f4e79' if key in ('R10', 'R7', 'R9') else '0.45', zorder=3)
    lbl = lab + (f" ({100 * r['V']:.1f}% failed)" if r['claims'] else '')
    ax[1].annotate(lbl, (r['qwk'] - q0, r['r_min'] - r0_), textcoords='offset points', xytext=off, fontsize=7.5,
                   ha='right' if off[0] < 0 else 'left')
ax[1].plot(p.d_qwk, p.d_rmin, color='0.6', lw=1, ls='--', zorder=1)
ax[1].axhline(0, color='0.4', lw=0.6); ax[1].axvline(0, color='0.4', lw=0.6)
ax[1].set_xlabel('mean QWK change from QWK selection')
ax[1].set_ylabel(r'mean $R_{\min}$ change')
ax[1].set_title('(b) Rules (dashed: path of panel a)', fontsize=10, loc='left')
ax[1].set_xlim(-0.035, 0.012)
ax[1].set_ylim(-0.015, 0.15)
fig.tight_layout()
(MS / 'figures').mkdir(exist_ok=True)
fig.savefig(MS / 'figures' / 'fig8_shift_tradeoff.pdf')
fig.savefig(OUT / 'fig8_shift_tradeoff.png', dpi=150)
print(len(M), 'macros')
