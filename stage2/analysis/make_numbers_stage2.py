"""Write LaTeX macros for the Stage 2 results from the analysis outputs (no number is typed by hand).

Usage: python make_numbers_stage2.py <analysis out dir> <numbers_stage2.tex>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT, TEX = Path(sys.argv[1]), Path(sys.argv[2])
S = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
T = json.loads((OUT / 'theory_checks.json').read_text(encoding='utf-8'))
rf = pd.read_csv(OUT / 'rf_small_n_summary.csv')
arms = pd.read_csv(OUT / 'arms.csv')
F = S['families']
M = {}


def m(name, val, fmt='{:.2f}'):
    M[name] = fmt.format(val)


m('SaAgrAll', S['all_families']['direction_agreement'])
m('SaAgrAllLo', S['all_families']['direction_agreement_ci'][0])
m('SaAgrAllHi', S['all_families']['direction_agreement_ci'][1])
m('SaPoints', sum(f['endpoint_points'] for f in F.values()), '{}')
m('SaNonzero', sum(f['both_nonzero'] for f in F.values()), '{}')
for fam, key in (('fh', 'Fh'), ('hgb', 'Hgb'), ('po', 'Po'), ('rf', 'Rf')):
    m(f'SaAgr{key}', F[fam]['direction_agreement'])
    m(f'SaRho{key}', F[fam]['rank_corr'])
    m(f'SaGap{key}', F[fam]['median_abs_gap'], '{:.3f}')
    m(f'SaDisWpc{key}', F[fam]['median_dis_W_PC'])
    m(f'SaDisWdu{key}', F[fam]['median_dis_WD_U'])
dwpc = [f['median_dis_W_PC'] for f in F.values()]
dwdu = [f['median_dis_WD_U'] for f in F.values()]
m('SaDisWpcMin', min(dwpc)); m('SaDisWpcMax', max(dwpc))
m('SaDisWduMin', min(dwdu)); m('SaDisWduMax', max(dwdu))
P3 = S['prop3']
m('SaFoldRarN', P3['fold_rarest_checks'], '{}')
m('SaFoldRarPcViol', P3['pc_case_violations'], '{}')
m('SaFoldMostN', P3['fold_most_checks'], '{}')
m('SaFoldMostPcViol', P3['pc_case_violations_most'], '{}')
m('SaFoldRarWDrop', P3['fold_rarest_recall_drop_w'], '{}')
m('SaFoldRarWDropPct', 100 * P3['fold_rarest_recall_drop_w'] / P3['fold_rarest_checks'], '{:.1f}')
m('SaFoldRarWDropTasks', len({k.split('/')[0] for k in P3['fold_rarest_recall_drop_w_by_task']}), '{}')
m('SaFoldMostWRise', P3['fold_most_recall_rise_w'], '{}')
P2 = S['prop2']
m('SbBeat', P2['pcmed_beats_best_argmax_amae'])
m('SbGain', P2['median_amae_gain_vs_best_argmax'], '{:.3f}')
m('SbShareDrop', -P2['pcmed_endpoint_share_minus_pc_median'])
m('SbRecDrop', -P2['pcmed_endpoint_recall_minus_pc_median'])
m('SbConstArgmax', P2['constant_tasks']['argmax_arms_beating_nu'])
m('SbConstMed', P2['constant_tasks']['pcmed_beating_nu'])
m('SbConstShare', P2['constant_tasks']['pcmed_endpoint_share_median'])
SEL = S['selection']
for o, key in (('mae', 'Mae'), ('rps', 'Rps'), ('mmae', 'Mmae'), ('amae', 'Amae'), ('qwk', 'Qwk'), ('macro_f1', 'Mfone')):
    m(f'ScPc{key}', SEL[o]['corrected_fraction_pcp'])
    m(f'ScW{key}', SEL[o]['weighted_fraction_orig'])
m('ScFbOrig', SEL['qwk_recall']['fallbacks_orig'], '{}')
m('ScFbPcp', SEL['qwk_recall']['fallbacks_pcp'], '{}')
m('ScStarMinOrig', abs(SEL['floor_star']['ORIG_min_d_end_vs_qwk']), '{:.3f}')
m('ScStarMinPcp', abs(SEL['floor_star']['PCP_min_d_end_vs_qwk']), '{:.3f}')
m('ScStarBeyondOrig', SEL['floor_star']['ORIG_cells_below_minus_0.02'], '{}')
m('ScStarBeyondPcp', SEL['floor_star']['PCP_cells_below_minus_0.02'], '{}')
m('ScAmaeFbMinPcp', abs(SEL['qwk_recall']['PCP_min_d_end_vs_qwk']))
m('ScSelRepro', S['selection_reproduction']['agree'], '{}')
m('ScSelReproN', S['selection_reproduction']['total'], '{}')
# calibration cost (RPS) of prior correction and of weighting, relative to unweighted
w = arms.pivot_table(index=['task', 'family', 'h'], columns='arm', values='rps')
m('SaRpsPc', float((w.PC - w.U).median()), '{:.3f}')
m('SaRpsW', float((w.W - w.U).median()), '{:.3f}')
# RF simulation
nb = rf[rf.scenario == 'near_balanced']
m('SdNbMin', 100 * nb.p_W_lowers.min(), '{:.0f}'); m('SdNbMax', 100 * nb.p_W_lowers.max(), '{:.0f}')
m('SdModMax', 100 * rf[rf.scenario == 'moderate'].p_W_lowers.max(), '{:.0f}')
m('SdRareMax', 100 * rf[rf.scenario == 'rare_low'].p_W_lowers.max(), '{:.0f}')
m('SdPcMax', 100 * rf.p_PC_lowers.max(), '{:.0f}')
m('SdReps', int(rf.reps.min()), '{}')
# population checks
m('SePoCases', T['po_population']['cases'], '{}')
m('SePoMaxDis', T['po_population']['max_disagree_W_PC'])
m('SePoMismatch', T['po_population']['cases_endpoint_sign_mismatch'], '{}')
m('SeMnlMaxDis', T['mnl_population']['max_disagree_W_PC'])
rs = T['random_search']
m('SeSearchN', sum(v['cases'] for v in rs.values()) + T['po_population']['cases'] + T['misspecified_population']['cases'], '{}')
# Supplementary tables (bodies only; generated)
TABDIR = TEX.parent / 'tables'
names = {'fh': 'Frank--Hall', 'hgb': 'Gradient boosting', 'po': 'Proportional odds', 'rf': 'Random forest'}
rows = []
for fam in ('po', 'rf', 'hgb', 'fh'):
    f = F[fam]
    lo, hi = f['direction_agreement_ci']
    rows.append(f"{names[fam]} & {f['both_nonzero']} & {f['direction_agreement']:.2f} [{lo:.2f}, {hi:.2f}] & "
                f"{f['rank_corr']:.2f} & {f['median_abs_gap']:.3f} & {f['median_dis_PC_U']:.2f} & {f['median_dis_W_U']:.2f} & "
                f"{f['median_dis_W_PC']:.2f} & {f['median_dis_WD_U']:.2f}\\\\")
(TABDIR / 'tab_s_prior.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')
lab = {'near_balanced': '0.32, 0.33, 0.35', 'moderate': '0.20, 0.30, 0.50', 'rare_low': '0.05, 0.35, 0.60'}
rows = []
for _, r in rf.sort_values(['scenario', 'n', 'lambda']).iterrows():
    rows.append(f"{lab[r.scenario]} & {int(r.n)} & {r['lambda']:.1f} & {int(r.reps)} & {r.p_W_lowers:.2f} & {r.p_PC_lowers:.2f} & "
                f"{r.mean_dW:+.3f} & {r.mean_dPC:+.3f} & {r.median_dis_W_PC:.2f}\\\\".replace('+', '$+$').replace('-', '$-$'))
(TABDIR / 'tab_s_rf_sim.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')

lines = ['%% Generated by stage2/analysis/make_numbers_stage2.py; do not edit by hand.']
lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in M.items()]
TEX.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
