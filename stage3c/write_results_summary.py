"""Write RESULTS_3C.md, a plain summary of every hypothesis of PROTOCOL_3C.md, from results_3c.json.

Usage: python write_results_summary.py <results_3c.json> <out md>
"""
import json
import sys
from pathlib import Path

R = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
out = Path(sys.argv[2])
A, B, S, T = 'R7_cert_grp', 'R3_floor_maxmin', 'R9_ECS', 'R10_shift_cert'


def f3(x):
    return 'n/a' if x is None else f'{x:.3f}'


def pc(x):
    return 'n/a' if x is None else f'{100 * x:.1f}%'


def comp_lines(c, a, b, title):
    L = [f'### {title}', '', f"**Decision: {c['decision']}.**", '',
         '| | Result | Numbers |', '|---|---|---|']
    c1 = c['C1']
    if c1['status'] == 'not testable':
        L.append(f"| C1 reliability | not testable | {c1['reason']} |")
    else:
        L.append(f"| C1 reliability | {c1['status']} | V({a}) = {pc(c['V'][a])} ({c['violations'][a]}/{c['claims'][a]}), "
                 f"V({b}) = {pc(c['V'][b])} ({c['violations'][b]}/{c['claims'][b]}); difference {f3(c1['estimate'])}, "
                 f"95% interval {f3(c1['ci95'][0])} to {f3(c1['ci95'][1])} |")
    c2 = c['C2']
    L.append(f"| C2 smaller endpoint recall | {c2['status']} | source mean difference {f3(c2['estimate'])}, "
             f"95% interval {f3(c2['ci95'][0])} to {f3(c2['ci95'][1])} |")
    c3 = c['C3']
    L.append(f"| C3 QWK cost | {c3['status']} | median {f3(c3['median'])}, maximum {f3(c3['max'])} ({c3['worst_cell']}) |")
    L.append('')
    return L


L = ['# Stage 3C results', '',
     'Analysis of the registered protocol (`stage3c/PROTOCOL_3C.md`, tag `prereg-v1`), run after all fits. '
     'Every hypothesis is reported as supported, not supported or not testable. Full numbers: '
     '`stage3c/out/results_3c.json`.', '',
     f"Full-size tasks: {', '.join(R['tasks_full'])}.", '']
L += comp_lines(R['primary_R7_vs_R3'], A, B, 'Primary: certified floor (R7) versus floor (R3)')
L += comp_lines(R['S1_R9_vs_R3'], S, B, 'S1: certified floor on the augmented pool (R9) versus R3')
s2 = R['S2_R7_violation_rate']
L += ['### Secondary analyses', '', '| | Result | Numbers |', '|---|---|---|',
      f"| S2 V(R7) <= delta | {s2['status']} | V = {pc(s2['V'])} |"]
v1 = R['S4_V1']
L.append(f"| S4 V1 | {v1['status']} | balanced share: MAE {pc(v1['balanced_share']['mae'])}, RPS {pc(v1['balanced_share']['rps'])}, "
         f"MMAE {pc(v1['balanced_share']['mmae'])} |")
v2 = R['S4_V2']
L.append(f"| S4 V2 | {v2['status']} | {v2['points']} points, agreement {pc(v2['agreement'])}, rho {f3(v2['spearman_rho'])} |")
v2b = R['S4_V2b']
L.append(f"| S4 V2b | {v2b['status']} | {v2b['comparisons']} comparisons, {v2b['negative']} negative, minimum {f3(v2b['min_difference'])} |")
v4 = R['S4_V4']
L.append(f"| S4 V4 | {v4['status']} | {v4['cells']} cells, minimum {f3(v4['min'])}, {v4['cells_below_-0.02']} below -0.02 |")
p1 = R['S5_HPC1']
L.append(f"| S5 H-PC1 | {p1['status']} | corrected share: MAE {pc(p1['corrected_share']['mae'])}, RPS {pc(p1['corrected_share']['rps'])}, "
         f"MMAE {pc(p1['corrected_share']['mmae'])} |")
p2 = R['S6_HPC2']
L.append(f"| S6 H-PC2 | {p2['status']} | minimum {f3(p2['min'])}, {p2['cells_below_-0.02']} cells below -0.02 |")
p3 = R['S7_HPC3']
L.append(f"| S7 H-PC3 | {p3['status']} | {p3['both_nonzero']} points, agreement {pc(p3['agreement'])} |")
h = R['S8_HMMAE']
L.append(f"| S8 H-MMAE | {h['status']} | K*pi < 1: {h['decisions_kpi_below_1']} decisions, balanced {pc(h['balanced_share_kpi_below_1'])}; "
         f"K*pi >= 1: {h['decisions_kpi_at_least_1']} decisions, balanced {pc(h['balanced_share_kpi_at_least_1'])} |")
s10 = R['S10_shift']
L.append(f"| S10a V(R10) <= delta | {s10['S10a_violation_rate']['status']} | V = {pc(s10['S10a_violation_rate']['V'])} |")
L.append(f"| S10b r_min(R10) - r_min(R7) > 0 | {s10['S10b_rmin_vs_R7']['status']} | {f3(s10['S10b_rmin_vs_R7']['estimate'])}, "
         f"95% interval {f3(s10['S10b_rmin_vs_R7']['ci95'][0])} to {f3(s10['S10b_rmin_vs_R7']['ci95'][1])} |")
L.append(f"| S10c claim rate R10 > R7 | {s10['S10c_claim_rate']['status']} | {pc(s10['S10c_claim_rate']['R10'])} vs {pc(s10['S10c_claim_rate']['R7'])} |")
L.append(f"| S10d QWK cost vs R7 (descriptive) | -- | median {f3(s10['S10d_qwk_cost_vs_R7']['median'])}, maximum {f3(s10['S10d_qwk_cost_vs_R7']['max'])} |")
L.append('')
L += comp_lines(s10['vs_R3'], T, B, 'S10: certified shift (R10) versus R3, criteria C1-C3')
if 'S9_reduced_R7_vs_R3' in R:
    L += comp_lines(R['S9_reduced_R7_vs_R3'], A, B, 'S9: reduced size (1,000 rows), R7 versus R3')
    L += comp_lines(R['S9_reduced_R9_vs_R3'], S, B, 'S9: reduced size (1,000 rows), R9 versus R3')
L += ['### Rules on the full-size tasks (descriptive)', '',
      '| Rule | QWK | smaller endpoint recall | claim rate | violations / claims |', '|---|---|---|---|---|']
for rid, r in R['rules_full'].items():
    cl = '--' if not r['claims'] else pc(r['claim_rate'])
    vv = '--' if not r['claims'] else f"{r['violations']}/{r['claims']} ({pc(r['V'])})"
    L.append(f"| {rid} | {r['qwk_mean']:.3f} | {r['r_min_mean']:.3f} | {cl} | {vv} |")
out.write_text('\n'.join(L) + '\n', encoding='utf-8', newline='\n')
print('written', out)
