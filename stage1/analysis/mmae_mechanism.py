"""Stage 1, exploratory: why does MMAE select class-balanced candidates, and how far does the
implication of Proposition 3 (re-weighting a fixed classifier) hold in weighted training?

Read-only analysis of results that already exist; no model is fitted.

Inputs (from the original study, baturyusuf/XAI-thesis-work-1 at commit 8fd8fe5):
  <study>/local/validation_m5/runs/<task>/{inner.npz, predictions.npz, schedule.json, run.json}
      stage-5 inner out-of-fold probabilities (all 18 tasks, 32 candidates, 2 repeats x 3 outer folds)
  {m5_prop2_comparisons.csv, prior_correction.csv} in the analysis output folder of stages 1-5
      (the single manuscript_*/analysis/out folder of the study at that commit)

Hypothesis H-MMAE (formulated after seeing the 96% figure, hence exploratory): MMAE adopts balanced
weights because, for the best unweighted candidate, the class with the largest class-wise MAE is a
category whose share is below the uniform share (K*pi_c < 1); weighting lowers that class's error.

Usage: python mmae_mechanism.py <study dir> <output dir> [<numbers_stage1.tex>]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STUDY, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
RUNS = STUDY / 'local/validation_m5/runs'


def analysis_out(study):
    """Analysis outputs of stages 1-5: the single manuscript_*/analysis/out folder of the study."""
    found = sorted(study.glob('manuscript_*/analysis/out'))
    if len(found) != 1:
        sys.exit(f'expected one manuscript_*/analysis/out folder in {study}, found {len(found)}')
    return found[0]


AOUT = analysis_out(STUDY)
FAMILIES = ['po', 'rf', 'hgb', 'fh']
TIE = 1e-12


def classwise(y, pred, k):
    mae = np.full(k, np.nan)
    rec = np.full(k, np.nan)
    for c in range(k):
        m = y == c
        if m.any():
            mae[c] = np.abs(pred[m] - c).mean()
            rec[c] = (pred[m] == c).mean()
    return mae, rec


def select_min(names, values):
    """Smallest value; ties within TIE broken by candidate order (as in the study runner)."""
    best = min(values)
    for n, v in zip(names, values):
        if v <= best + TIE:
            return n


rows = []
run_meta = {}
for task_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    task = task_dir.name
    pred_npz = np.load(task_dir / 'predictions.npz', allow_pickle=False)
    inner = np.load(task_dir / 'inner.npz', allow_pickle=False)
    y = pred_npz['y']
    sched = json.loads((task_dir / 'schedule.json').read_text(encoding='utf-8'))
    chosen = {(s['repeat'], s['fold'], s['family']): s['candidate'] for s in sched if s['objective'] == 'mmae'}
    run_meta[task] = json.loads((task_dir / 'run.json').read_text(encoding='utf-8')).get('freeze_sha256')
    keys = [k[len('inner__'):] for k in inner.keys()]
    n_rep, n_fold, _, k = inner['inner__' + keys[0]].shape
    for fam in FAMILIES:
        cands = [c for c in keys if c.startswith(fam + '_')]
        for r in range(n_rep):
            for f in range(n_fold):
                probs = {c: inner['inner__' + c][r, f] for c in cands}
                mask = ~np.isnan(probs[cands[0]][:, 0])
                yy = y[mask]
                share = np.bincount(yy, minlength=k) / len(yy)
                stats = {}
                for c in cands:
                    pred = np.argmax(probs[c][mask], axis=1)
                    mae, rec = classwise(yy, pred, k)
                    stats[c] = (np.nanmax(mae), mae, rec)
                sel = select_min(cands, [stats[c][0] for c in cands])
                unw = [c for c in cands if c.endswith('_none')]
                bal = [c for c in cands if c.endswith('_balanced')]
                u_best = select_min(unw, [stats[c][0] for c in unw])
                b_best = select_min(bal, [stats[c][0] for c in bal])
                worst = int(np.nanargmax(stats[u_best][1]))
                twin = u_best.replace('_none', '_balanced')
                rows.append({
                    'task': task, 'family': fam, 'repeat': r, 'fold': f, 'k': k,
                    'selected': sel, 'selected_runner': chosen.get((r, f, fam)),
                    'selected_balanced': sel.endswith('_balanced'),
                    'best_unweighted': u_best, 'best_balanced': b_best,
                    'mmae_best_unweighted': stats[u_best][0] / (k - 1),
                    'mmae_best_balanced': stats[b_best][0] / (k - 1),
                    'worst_class_unweighted': worst,
                    'worst_is_endpoint': worst in (0, k - 1),
                    'worst_k_share': k * share[worst],
                    'worst_is_rarest': share[worst] == share.min(),
                    'worst_class_mae_unweighted': stats[u_best][1][worst],
                    'worst_class_mae_twin_balanced': stats[twin][1][worst],
                    'worst_class_recall_unweighted': stats[u_best][2][worst],
                    'worst_class_recall_twin_balanced': stats[twin][2][worst],
                })

d = pd.DataFrame(rows)
d['reproduces_runner'] = d.selected == d.selected_runner
d['twin_lowers_worst_class_mae'] = d.worst_class_mae_twin_balanced < d.worst_class_mae_unweighted - TIE
d.to_csv(OUT / 'mmae_decisions.csv', index=False)

tasks = pd.read_csv(AOUT / 'm5_tasks.csv')[['task', 'role', 'new']]
d = d.merge(tasks, on='task', how='left')
prim = d[d.role == 'primary']


def frac(x):
    return round(float(x.mean()), 3) if len(x) else None


summary = {
    'decisions_all': len(d),
    'reproduces_runner_choice': int(d.reproduces_runner.sum()),
    'balanced_fraction_all': frac(d.selected_balanced),
    'balanced_fraction_primary': frac(prim.selected_balanced),
    'balanced_fraction_by_family_primary': {f: frac(g.selected_balanced) for f, g in prim.groupby('family')},
    'worst_class_below_uniform_share': {
        'decisions': int((d.worst_k_share < 1).sum()),
        'mmae_selects_balanced': frac(d[d.worst_k_share < 1].selected_balanced),
        'twin_lowers_worst_class_mae': frac(d[d.worst_k_share < 1].twin_lowers_worst_class_mae),
    },
    'worst_class_at_or_above_uniform_share': {
        'decisions': int((d.worst_k_share >= 1).sum()),
        'mmae_selects_balanced': frac(d[d.worst_k_share >= 1].selected_balanced),
        'twin_lowers_worst_class_mae': frac(d[d.worst_k_share >= 1].twin_lowers_worst_class_mae),
    },
    'worst_class_is_endpoint': frac(d.worst_is_endpoint),
    'worst_class_is_rarest': frac(d.worst_is_rarest),
    'unweighted_selections_by_task_family': (
        d[~d.selected_balanced].groupby(['task', 'family']).size().rename('n').reset_index().to_dict('records')),
    'freeze_sha256_by_task': run_meta,
}

# Proposition 3: how far does the "rarest category" implication hold in weighted training?
p2 = pd.read_csv(AOUT / 'm5_prop2_comparisons.csv')
pc = pd.read_csv(AOUT / 'prior_correction.csv')
rar = p2[p2.rarest]
freq = p2[p2.most_frequent]
summary['prop2_weighted_training_stage5'] = {
    'rarest_comparisons': len(rar),
    'rarest_negative': rar[rar.delta < 0][['task', 'role', 'family', 'h', 'endpoint', 'delta']].to_dict('records'),
    'rarest_comparisons_new_sources': int(rar.new.sum()),
    'rarest_negative_new_sources': int((rar[rar.new].delta < 0).sum()),
    'most_frequent_comparisons': len(freq),
    'most_frequent_positive': freq[freq.delta > 0][['task', 'role', 'family', 'h', 'endpoint', 'delta']].to_dict('records'),
}
rp = pc[pc.rarest]
fp = pc[pc.most_frequent]
summary['prop2_prior_correction_stage123'] = {
    'rarest_comparisons': len(rp),
    'rarest_negative_prior_corrected': int((rp.delta_prior_corrected < 0).sum()),
    'rarest_negative_weighted': int((rp.delta_actual < 0).sum()),
    'most_frequent_comparisons': len(fp),
    'most_frequent_positive_prior_corrected': int((fp.delta_prior_corrected > 0).sum()),
    'most_frequent_positive_weighted': int((fp.delta_actual > 0).sum()),
    'roles_covered': sorted(pc.role.unique().tolist()),
}
(OUT / 'mmae_prop2_summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n', encoding='utf-8')

# LaTeX macros for the manuscript (numbers are generated, never typed by hand)
if len(sys.argv) > 3:
    rare = d[d.worst_k_share < 1]
    notrare = d[d.worst_k_share >= 1]
    neg5 = rar[rar.delta < 0]
    pos5 = freq[freq.delta > 0]
    macros = {
        'MmaeDecN': (len(d), '{}'),
        'MmaeBalAll': (d.selected_balanced.mean(), '{:.2f}'),
        'MmaeWorstRareN': (len(rare), '{}'),
        'MmaeWorstRareShare': (len(rare) / len(d), '{:.2f}'),
        'MmaeWorstEndpoint': (d.worst_is_endpoint.mean(), '{:.2f}'),
        'MmaeWorstRarest': (d.worst_is_rarest.mean(), '{:.2f}'),
        'MmaeBalWhenRare': (rare.selected_balanced.mean(), '{:.2f}'),
        'MmaeNotRareN': (len(notrare), '{}'),
        'MmaeBalWhenNotRareN': (int(notrare.selected_balanced.sum()), '{}'),
        'PcRarestAllN': (len(rp), '{}'),
        'PcRarestAllNegPc': (int((rp.delta_prior_corrected < 0).sum()), '{}'),
        'TaeRarestNegOld': (int((rp.delta_actual < 0).sum()), '{}'),
        'TaeRarestNegOldMin': (rp.delta_actual.min(), '{:+.2f}'),
        'TaeFreqPosOld': (int((fp.delta_actual > 0).sum()), '{}'),
        'TaeRarestNegFive': (len(neg5), '{}'),
        'TaeRarestNegFiveMin': (neg5.delta.min() if len(neg5) else 0.0, '{:+.2f}'),
        'TaeFreqPosFive': (len(pos5), '{}'),
        'TaeFreqPosFiveMax': (pos5.delta.max() if len(pos5) else 0.0, '{:+.2f}'),
        'TaeKpiLow': (float(pc[(pc.task == 'tae') & (pc.endpoint == 'low')].k_share.iloc[0]), '{:.2f}'),
    }
    lines = ['%% Generated by stage1/analysis/mmae_mechanism.py; do not edit by hand.']
    for name, (val, fmt) in macros.items():
        txt = fmt.format(val).replace('-', '\\ensuremath{-}', 1) if fmt.startswith('{:+') else fmt.format(val)
        txt = txt.replace('+', '\\ensuremath{+}', 1) if txt.startswith('+') else txt
        lines.append(f'\\newcommand{{\\{name}}}{{{txt}}}')
    Path(sys.argv[3]).write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps({k: v for k, v in summary.items() if k not in ('freeze_sha256_by_task',)}, indent=1, default=str))
