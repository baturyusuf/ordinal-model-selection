"""Macros and the results table of the Stage 3C confirmatory test (nothing typed by hand).

Usage: python make_numbers_3c.py <stage3c out dir> <manuscript dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

OUT, MS = Path(sys.argv[1]), Path(sys.argv[2])
R = json.loads((OUT / 'results_3c.json').read_text(encoding='utf-8'))
M = {}
WORD = {'supported': 'supported', 'not supported': 'not supported', 'not testable': 'not testable'}


def m(name, val, fmt='{:.2f}'):
    M[name] = fmt.format(val)


def pct(name, val, fmt='{:.1f}'):
    M[name] = fmt.format(100 * val)


def comp(prefix, c, a, b):
    M[prefix + 'Decision'] = c['decision']
    for k, w in (('C1', 'COne'), ('C2', 'CTwo'), ('C3', 'CThree')):
        M[prefix + w + 'Status'] = WORD[c[k]['status']]
    M[prefix + 'ClaimsA'] = str(c['claims'][a]); M[prefix + 'ClaimsB'] = str(c['claims'][b])
    M[prefix + 'ViolA'] = str(c['violations'][a]); M[prefix + 'ViolB'] = str(c['violations'][b])
    if c['V'][a] is not None:
        pct(prefix + 'VA', c['V'][a])
    if c['V'][b] is not None:
        pct(prefix + 'VB', c['V'][b])
    if 'ci95' in c['C1']:
        m(prefix + 'COneEst', c['C1']['estimate'], '{:.3f}')
        m(prefix + 'COneLo', c['C1']['ci95'][0], '{:.3f}'); m(prefix + 'COneHi', c['C1']['ci95'][1], '{:.3f}')
    m(prefix + 'CTwoEst', c['C2']['estimate'], '{:.3f}')
    m(prefix + 'CTwoLo', c['C2']['ci95'][0], '{:.3f}'); m(prefix + 'CTwoHi', c['C2']['ci95'][1], '{:.3f}')
    m(prefix + 'CThreeMed', c['C3']['median'], '{:.3f}'); m(prefix + 'CThreeMax', c['C3']['max'], '{:.3f}')


A, B, S = 'R7_cert_grp', 'R3_floor_maxmin', 'R9_ECS'
comp('Cp', R['primary_R7_vs_R3'], A, B)
comp('Cs', R['S1_R9_vs_R3'], S, B)
M['CpSources'] = str(len(R['tasks_full']))
M['FitsStageSix'] = f"{576 * (len(R['tasks_full']) + len(R['tasks_reduced'])):,}"
s10 = R['S10_shift']
comp('Ct', s10['vs_R3'], 'R10_shift_cert', B)
pct('CtVTen', s10['S10a_violation_rate']['V']); M['CtSa'] = s10['S10a_violation_rate']['status']
m('CtSbEst', s10['S10b_rmin_vs_R7']['estimate'], '{:.3f}'); m('CtSbLo', s10['S10b_rmin_vs_R7']['ci95'][0], '{:.3f}')
m('CtSbHi', s10['S10b_rmin_vs_R7']['ci95'][1], '{:.3f}'); M['CtSb'] = s10['S10b_rmin_vs_R7']['status']
pct('CtClaimTen', s10['S10c_claim_rate']['R10'], '{:.0f}'); pct('CtClaimSeven', s10['S10c_claim_rate']['R7'], '{:.0f}')
M['CtSc'] = s10['S10c_claim_rate']['status']
m('CtSdMed', s10['S10d_qwk_cost_vs_R7']['median'], '{:.3f}'); m('CtSdMax', s10['S10d_qwk_cost_vs_R7']['max'], '{:.3f}')
M['CsTwo'] = R['S2_R7_violation_rate']['status']
v1 = R['S4_V1']
pct('CvOneMae', v1['balanced_share']['mae'], '{:.0f}'); pct('CvOneRps', v1['balanced_share']['rps'], '{:.0f}')
pct('CvOneMmae', v1['balanced_share']['mmae'], '{:.0f}'); M['CvOne'] = v1['status']
v2 = R['S4_V2']
M['CvTwoN'] = str(v2['points']); pct('CvTwoAgree', v2['agreement'], '{:.0f}'); m('CvTwoRho', v2['spearman_rho'])
M['CvTwo'] = v2['status']
v2b = R['S4_V2b']
M['CvTwobN'] = str(v2b['comparisons']); M['CvTwobNeg'] = str(v2b['negative']); M['CvTwob'] = v2b['status']
if v2b['min_difference'] is not None:
    m('CvTwobMin', v2b['min_difference'], '{:.3f}')
v4 = R['S4_V4']
M['CvFourCells'] = str(v4['cells']); m('CvFourMin', v4['min'], '{:.3f}'); M['CvFourBelow'] = str(v4['cells_below_-0.02'])
M['CvFour'] = v4['status']
p1 = R['S5_HPC1']
pct('CpcOneMae', p1['corrected_share']['mae'], '{:.0f}'); pct('CpcOneRps', p1['corrected_share']['rps'], '{:.0f}')
pct('CpcOneMmae', p1['corrected_share']['mmae'], '{:.0f}'); M['CpcOne'] = p1['status']
p2 = R['S6_HPC2']
m('CpcTwoMin', p2['min'], '{:.3f}'); M['CpcTwoBelow'] = str(p2['cells_below_-0.02']); M['CpcTwo'] = p2['status']
p3 = R['S7_HPC3']
M['CpcThreeN'] = str(p3['both_nonzero']); pct('CpcThreeAgree', p3['agreement'], '{:.0f}'); M['CpcThree'] = p3['status']
h = R['S8_HMMAE']
M['CmmN'] = str(h['decisions_kpi_below_1']); pct('CmmShare', h['balanced_share_kpi_below_1'], '{:.0f}')
M['CmmNhi'] = str(h['decisions_kpi_at_least_1'])
if h['balanced_share_kpi_at_least_1'] is not None:
    pct('CmmSharehi', h['balanced_share_kpi_at_least_1'], '{:.0f}')
M['Cmm'] = h['status']
if 'S9_reduced_R7_vs_R3' in R:
    comp('Cr', R['S9_reduced_R7_vs_R3'], A, B)
    comp('Crs', R['S9_reduced_R9_vs_R3'], S, B)
tab = R['rules_full']
for key, rid in (('Q', 'R1_qwk'), ('F', B), ('C', A), ('E', S), ('T', 'R10_shift_cert'), ('P', 'R11_shift_plugin')):
    r = tab[rid]
    m(f'Cr{key}Rmin', r['r_min_mean']); m(f'Cr{key}Qwk', r['qwk_mean'], '{:.3f}')
    if r['claim_rate'] is not None and r['claims']:
        pct(f'Cr{key}Claim', r['claim_rate'], '{:.0f}')
        pct(f'Cr{key}V', r['V'])
m('CtQwkCostMean', tab['R1_qwk']['qwk_mean'] - tab['R10_shift_cert']['qwk_mean'], '{:.3f}')
# count of supported secondary predictions
sec = [R['S2_R7_violation_rate']['status'], v1['status'], v2['status'], v2b['status'], v4['status'], p1['status'],
       p2['status'], p3['status'], h['status'], s10['S10a_violation_rate']['status'], s10['S10b_rmin_vs_R7']['status'],
       s10['S10c_claim_rate']['status']]
M['CSecN'] = str(len(sec)); M['CSecOk'] = str(sum(s == 'supported' for s in sec))

tex = ['% Generated by stage3c/make_numbers_3c.py; do not edit by hand.']
tex += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(M.items())]
(MS / 'numbers_stage3c.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8', newline='\n')

# table: rules on the new sources (full tasks)
lab = {'R1_qwk': 'QWK', B: 'Floor (max--min fallback)', A: 'Certified floor', S: 'Certified floor, aug.\\ pool',
       'R10_shift_cert': 'Certified shift', 'R11_shift_plugin': 'Plug-in shift'}
rows = []
for rid, name in lab.items():
    r = tab[rid]
    claim = '--' if not r['claims'] else f"{100 * r['claim_rate']:.0f}"
    v = '--' if not r['claims'] else f"{r['violations']}/{r['claims']} ({100 * r['V']:.1f})"
    rows.append(f"{name} & {r['qwk_mean']:.3f} & {r['r_min_mean']:.3f} & {r['r_end_mean']:.3f} & "
                f"{r['qwk_loss_vs_R1_median']:.3f} & {r['qwk_loss_vs_R1_max']:.3f} & {claim} & {v} \\\\")
(MS / 'tables').mkdir(exist_ok=True)
(MS / 'tables' / 'tab_confirm.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')

# table of all predictions of the confirmatory stage
def f3(x):
    return '--' if x is None else f'{x:.3f}'


def pcs(x):
    return '--' if x is None else f'{100 * x:.1f}\\%'


def c1txt(c, a, b):
    if c['C1']['status'] == 'not testable':
        return f"{c['violations'][b]} floor violations, {c['claims'][a]} claims"
    return (f"{pcs(c['V'][a])} vs {pcs(c['V'][b])}; "
            f"[{f3(c['C1']['ci95'][0])}, {f3(c['C1']['ci95'][1])}]")


P = R['primary_R7_vs_R3']
S1 = R['S1_R9_vs_R3']
hyp = [('C1', 'Certified floor: fewer false floor claims', c1txt(P, A, B), P['C1']['status']),
       ('C2', 'Certified floor: no loss in $R_{\\min}$', f"{f3(P['C2']['estimate'])} [{f3(P['C2']['ci95'][0])}, {f3(P['C2']['ci95'][1])}]", P['C2']['status']),
       ('C3', 'Certified floor: QWK cost', f"median {f3(P['C3']['median'])}, max {f3(P['C3']['max'])}", P['C3']['status']),
       ('S1', 'Certified floor, aug.\\ pool: C1 / C2 / C3', ' / '.join(S1[k]['status'] for k in ('C1', 'C2', 'C3')), S1['decision']),
       ('S2', '$V$(certified floor) $\\le\\delta$', pcs(R['S2_R7_violation_rate']['V']), R['S2_R7_violation_rate']['status']),
       ('S4 V1', 'Criterion decides weighting', f"MAE {pcs(v1['balanced_share']['mae'])}, RPS {pcs(v1['balanced_share']['rps'])}, MMAE {pcs(v1['balanced_share']['mmae'])}", v1['status']),
       ('S4 V2', 'Endpoint-share rule for weighting', f"agreement {pcs(v2['agreement'])}, $\\rho$ = {f3(v2['spearman_rho'])}", v2['status']),
       ('S4 V2b', 'Weighting never lowers a rarest endpoint', f"{v2b['negative']} of {v2b['comparisons']} negative", v2b['status']),
       ('S4 V4', 'Floor loses $\\le 0.02$ in $R_{\\mathrm{end}}$', f"min {f3(v4['min'])}", v4['status']),
       ('S5', 'Criterion decides prior correction', f"MAE {pcs(p1['corrected_share']['mae'])}, RPS {pcs(p1['corrected_share']['rps'])}, MMAE {pcs(p1['corrected_share']['mmae'])}", p1['status']),
       ('S6', 'Floor on aug.\\ pool loses $\\le 0.02$', f"min {f3(p2['min'])}", p2['status']),
       ('S7', 'Prior correction and weighting agree', f"{pcs(p3['agreement'])} of {p3['both_nonzero']}", p3['status']),
       ('S8', 'MMAE weights when worst class has $K\\pi<1$', f"{pcs(h['balanced_share_kpi_below_1'])} of {h['decisions_kpi_below_1']}", h['status'])]
if 'S9_reduced_R7_vs_R3' in R:
    s9 = R['S9_reduced_R7_vs_R3']
    hyp.append(('S9', 'Certified floor at 1000 rows: C1 / C2 / C3', ' / '.join(s9[k]['status'] for k in ('C1', 'C2', 'C3')), s9['decision']))
hyp += [('S10a', '$V$(certified shift) $\\le\\delta$', pcs(s10['S10a_violation_rate']['V']), s10['S10a_violation_rate']['status']),
        ('S10b', 'Certified shift raises $R_{\\min}$ over certified floor', f"{f3(s10['S10b_rmin_vs_R7']['estimate'])} [{f3(s10['S10b_rmin_vs_R7']['ci95'][0])}, {f3(s10['S10b_rmin_vs_R7']['ci95'][1])}]", s10['S10b_rmin_vs_R7']['status']),
        ('S10c', 'Certified shift claims more often', f"{pcs(s10['S10c_claim_rate']['R10'])} vs {pcs(s10['S10c_claim_rate']['R7'])}", s10['S10c_claim_rate']['status'])]
import re  # noqa: E402


def minus(s):
    return re.sub(r'(?<![\w$])-(\d)', r'$-$\1', s)


(MS / 'tables' / 'tab_confirm_hyp.tex').write_text('\n'.join(minus(f'{a} & {b} & {c} & {d} \\\\') for a, b, c, d in hyp) + '\n',
                                                    encoding='utf-8', newline='\n')

# supplementary table: tasks of the confirmatory stage
HERE = Path(__file__).resolve().parent
prep = json.loads((HERE / 'PREPARATION_3C.json').read_text(encoding='utf-8'))['tasks']
aud = json.loads((HERE / 'AUDIT_3C.json').read_text(encoding='utf-8'))['datasets']
info = {'stats19_sev': ('STATS19 2025', 'casualty severity', 'collision'),
        'acs_eng': ('ACS PUMS 2023, CA', 'ability to speak English', 'housing unit'),
        'meps_mh': ('MEPS HC-243', 'perceived mental health', 'dwelling unit'),
        'ces_econ': ('CES 2022', 'national economy, past year', 'respondent'),
        'so_jobsat': ('Stack Overflow 2024', 'job satisfaction (0--10)', 'respondent'),
        'afro_econ': ('Afrobarometer R10', 'country economic condition', 'respondent'),
        'nhamcs_triage': ('NHAMCS ED 2022', 'triage level', 'exact predictors'),
        'nsch_health': ('NSCH 2023', 'condition of teeth', 'household'),
        'recs_hardship': ('RECS 2020', 'forgoing necessities for energy bills', 'household')}
trows = []
for t, (src, tgt, grp) in info.items():
    p, a = prep[t], aud[t]
    kp = a['k_pi_endpoints']
    trows.append(f"{src} & {tgt} & {a['k']} & {grp} & {p['rows_labelled']:,} & {a['rows']:,} & "
                 f"{len(a['features'])} & {a['class_groups'][0]:,} / {a['class_groups'][-1]:,} & {kp[0]:.2f} / {kp[1]:.2f} \\\\")
(MS / 'tables' / 'tab_s_confirm_tasks.tex').write_text('\n'.join(trows) + '\n', encoding='utf-8', newline='\n')

# supplementary table: per-task claims and violations of R3, R7, R10, and R10's mean shift (full size)
dec = pd.read_csv(OUT / 'dec.csv')
dec = dec[dec['size'] == 'full']
pol = pd.read_csv(OUT / 'pol.csv')
pol = pol[pol['size'] == 'full']
prow = []
for t, (src, tgt, grp) in info.items():
    cells = []
    for rid in (B, A, 'R10_shift_cert'):
        d = dec[(dec.task == t) & (dec.config == rid)]
        cl = d.flag.astype(str) == 'True'
        cells.append(f"{int(d.violation.sum())}/{int(cl.sum())}")
    d10 = dec[(dec.task == t) & (dec.config == 'R10_shift_cert')]
    pq = pol[pol.task == t].groupby('config')[['qwk', 'r_min']].mean()
    prow.append(f"{src} & " + ' & '.join(cells) + f" & {d10['shift'].mean():.2f} & "
                f"{pq.loc['R1_qwk', 'r_min']:.2f} / {pq.loc[A, 'r_min']:.2f} / {pq.loc['R10_shift_cert', 'r_min']:.2f} & "
                f"{pq.loc['R1_qwk', 'qwk']:.3f} / {pq.loc['R10_shift_cert', 'qwk']:.3f} \\\\")
(MS / 'tables' / 'tab_s_confirm_bytask.tex').write_text('\n'.join(prow) + '\n', encoding='utf-8', newline='\n')
print(len(M), 'macros')
