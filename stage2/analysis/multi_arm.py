"""Stage 2 (exploratory): class-weighted training versus prior correction, on the stored stage-5
predictions of the frozen study. No model is fitted.

Arms (outer test predictions, per task x family x hyperparameter setting x repeat):
  U      unweighted candidate, argmax
  PC     same probabilities with prior correction m_c = 1/(K pi_c), pi from the outer training fold, argmax
  W      class-balanced candidate (trained with weights), argmax
  WD     W with the prior shift undone (probabilities x pi, renormalized), argmax: if weighting were
         exactly prior correction, WD would equal U
  Umed   median of U's probabilities (MAE-optimal decoding)
  PCmed  median of the prior-corrected probabilities (AMAE-optimal decoding, Proposition 2)
  Wmed   median of W's probabilities
Selection level: every criterion selects again from two pools per family, ORIG = {unweighted,
balanced} (as in the study; reproduces the runner's choices) and PCP = {unweighted, prior-corrected}.
For PCP the inner out-of-fold probabilities are corrected with the outer-training priors, an
approximation to the priors of the inner training parts (stratified grouped splits).

Metric and selection code follows the stage-5 analysis script of the study (analysis/m5_validation.py
in its manuscript_* folder).

Usage: python multi_arm.py <study dir> <output dir> [<numbers_stage2.tex>]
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
FAMS = ['po', 'rf', 'hgb', 'fh']
POL = ['qwk', 'mae', 'amae', 'mmae', 'macro_f1', 'rps', 'qwk_recall', 'floor_star']
FLOOR, TOL = 0.2, 1e-12
MAXIMIZE = {'qwk', 'macro_f1'}
B, SEED = 2000, 20261207


def decode(p, how):
    if how == 'argmax':
        return p.argmax(axis=1)
    return (np.cumsum(p, axis=1) >= 0.5 - 1e-12).argmax(axis=1)


def metrics(y, p, how='argmax'):
    k = p.shape[1]
    pred = decode(p, how)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k).astype(float)
    sup = cm.sum(axis=1)
    dist = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :])
    cmae = (cm * dist).sum(axis=1) / sup
    rec = np.diag(cm) / sup
    col = cm.sum(axis=0)
    prec = np.divide(np.diag(cm), col, out=np.zeros(k), where=col > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    obs = float(np.mean((y - pred) ** 2))
    exp = float(np.var(y) + np.var(pred) + (np.mean(y) - np.mean(pred)) ** 2)
    cum_p = np.cumsum(p, axis=1)[:, :-1]
    cum_y = (y[:, None] <= np.arange(k - 1)[None, :]).astype(float)
    mae, amae, mmae = float(np.mean(np.abs(y - pred))), float(np.mean(cmae)), float(np.max(cmae))
    return {'qwk': 1 - obs / exp if exp > 0 else float('nan'), 'mae': mae, 'amae': amae, 'mmae': mmae,
            'normalized_mae': mae / (k - 1), 'normalized_amae': amae / (k - 1), 'normalized_mmae': mmae / (k - 1),
            'macro_f1': float(np.mean(f1)), 'rps': float(np.mean(np.sum((cum_p - cum_y) ** 2, axis=1) / (k - 1))),
            'recall_low': float(rec[0]), 'recall_high': float(rec[-1]), 'recall_extreme': float((rec[0] + rec[-1]) / 2),
            'endpoint_pred_share': float(np.mean((pred == 0) | (pred == k - 1)))}


def choose(scores, objective):
    feasible = list(range(len(scores)))
    fallback = False
    if objective == 'qwk_recall':
        feasible = [i for i, s in enumerate(scores) if s['recall_low'] >= FLOOR and s['recall_high'] >= FLOOR]
        fallback = not feasible
        if fallback:
            feasible = list(range(len(scores)))
        objective = 'amae' if fallback else 'qwk'
    sign = 1 if objective in MAXIMIZE else -1
    util = {i: sign * scores[i][objective] for i in feasible}
    best = max(util.values())
    return next(i for i in feasible if best - util[i] <= TOL), fallback


def choose_maxmin(scores):
    feas = [i for i, s in enumerate(scores) if s['recall_low'] >= FLOOR and s['recall_high'] >= FLOOR]
    if feas:
        best = max(scores[i]['qwk'] for i in feas)
        return next(i for i in feas if best - scores[i]['qwk'] <= TOL), False
    key = [(min(s['recall_low'], s['recall_high']), s['qwk']) for s in scores]
    best = max(key)
    return next(i for i, kk in enumerate(key) if best[0] - kk[0] <= TOL and best[1] - kk[1] <= TOL), True


def correct(p, pi):
    q = p / pi
    return q / q.sum(axis=1, keepdims=True)


tasks = pd.read_csv(AOUT / 'm5_tasks.csv').set_index('task')
dec5 = pd.read_csv(AOUT / 'm5_decisions.csv')
dec5 = dec5[dec5.decoding == 'argmax'].set_index(['task', 'family', 'repeat', 'fold', 'policy']).candidate
arm_rows, dis_rows, p3_rows, sel_rows, selpol_rows = [], [], [], [], []
repro = {'agree': 0, 'total': 0}

for td in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    name = td.name
    z = np.load(td / 'predictions.npz', allow_pickle=False)
    zi = np.load(td / 'inner.npz', allow_pickle=False)
    y = z['y']
    k = int(y.max()) + 1
    n = len(y)
    R = z['candidate__po_0_none'].shape[0]
    anyi = zi['inner__po_0_none']
    folds = [[np.flatnonzero(np.isnan(anyi[r, f, :, 0])) for f in range(anyi.shape[1])] for r in range(R)]
    trains = [[np.setdiff1d(np.arange(n), te) for te in folds[r]] for r in range(R)]
    pis = [[np.bincount(y[tr], minlength=k) / len(tr) for tr in trains[r]] for r in range(R)]
    meta = {'task': name, 'role': tasks.loc[name, 'role'], 'source': tasks.loc[name, 'source'],
            'new': bool(tasks.loc[name, 'new']), 'k': k, 'nu': tasks.loc[name, 'nu']}
    share = np.bincount(y, minlength=k) / n

    # ------------------------------------------------------------ outer arms
    probs = {}  # (fam, h, arm) -> array (R, n, k)
    for fam in FAMS:
        for h in range(4):
            u = z[f'candidate__{fam}_{h}_none']
            w = z[f'candidate__{fam}_{h}_balanced']
            pc = np.empty_like(u)
            wd = np.empty_like(w)
            for r in range(R):
                for f, te in enumerate(folds[r]):
                    pc[r, te] = correct(u[r, te], pis[r][f])
                    wd[r, te] = correct(w[r, te], 1.0 / pis[r][f])
            arms = {'U': (u, 'argmax'), 'PC': (pc, 'argmax'), 'W': (w, 'argmax'), 'WD': (wd, 'argmax'),
                    'Umed': (u, 'median'), 'PCmed': (pc, 'median'), 'Wmed': (w, 'median')}
            preds = {}
            for arm, (p, how) in arms.items():
                per = [metrics(y, p[r], how) for r in range(R)]
                preds[arm] = np.stack([decode(p[r], how) for r in range(R)])
                arm_rows.append({**meta, 'family': fam, 'h': h, 'arm': arm,
                                 **{kk: float(np.mean([m[kk] for m in per])) for kk in per[0]},
                                 'recall_rarest': float(np.mean([(preds[arm][r][y == share.argmin()] == share.argmin()).mean()
                                                                 for r in range(R)]))})
            dis_rows.append({**meta, 'family': fam, 'h': h,
                             'dis_W_PC': float((preds['W'] != preds['PC']).mean()),
                             'dis_WD_U': float((preds['WD'] != preds['U']).mean()),
                             'dis_W_U': float((preds['W'] != preds['U']).mean()),
                             'dis_PC_U': float((preds['PC'] != preds['U']).mean())})
            # Proposition 3 at case level, with rarest/most frequent defined on each training fold
            for r in range(R):
                for f, te in enumerate(folds[r]):
                    pi = pis[r][f]
                    for kind, cats in (('rarest', np.flatnonzero(pi == pi.min())), ('most', np.flatnonzero(pi == pi.max()))):
                        for e in cats:
                            pu, pp, pw = preds['U'][r, te] == e, preds['PC'][r, te] == e, preds['W'][r, te] == e
                            ye = y[te] == e
                            p3_rows.append({**meta, 'family': fam, 'h': h, 'repeat': r, 'fold': f, 'kind': kind,
                                            'category': int(e), 'n_cat_test': int(ye.sum()),
                                            'pc_violations': int((pu & ~pp).sum()) if kind == 'rarest' else int((pp & ~pu).sum()),
                                            'd_recall_pc': float(((pp & ye).sum() - (pu & ye).sum()) / max(ye.sum(), 1)),
                                            'd_recall_w': float(((pw & ye).sum() - (pu & ye).sum()) / max(ye.sum(), 1))})

    # ------------------------------------------------------------ selection from ORIG and PCP pools
    inner_sc = {}
    for fam in FAMS:
        for h in range(4):
            for wt in ('none', 'balanced'):
                ip = zi[f'inner__{fam}_{h}_{wt}']
                for r in range(R):
                    for f in range(len(folds[r])):
                        tr = trains[r][f]
                        inner_sc[(r, f, f'{fam}_{h}_{wt}')] = metrics(y[tr], ip[r, f, tr].astype(float))
                        if wt == 'none':
                            inner_sc[(r, f, f'{fam}_{h}_pc')] = metrics(y[tr], correct(ip[r, f, tr].astype(float), pis[r][f]))
    for fam in FAMS:
        for pool, second in (('ORIG', 'balanced'), ('PCP', 'pc')):
            ids = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', second)]
            for o in POL:
                pred = np.full((R, n, k), np.nan)
                chosen, fbs = [], 0
                for r in range(R):
                    for f, te in enumerate(folds[r]):
                        sc = [inner_sc[(r, f, c)] for c in ids]
                        j, fb = choose_maxmin(sc) if o == 'floor_star' else choose(sc, o)
                        cid = ids[j]
                        if pool == 'ORIG':
                            repro['total'] += 1
                            repro['agree'] += int(dec5.get((name, fam, r, f, o), cid) == cid)
                        base, hh, wt = cid.split('_')
                        if wt == 'pc':
                            pred[r, te] = correct(z[f'candidate__{base}_{hh}_none'][r, te], pis[r][f])
                        else:
                            pred[r, te] = z[f'candidate__{cid}'][r, te]
                        chosen.append(wt != 'none')
                        fbs += int(fb)
                        sel_rows.append({**meta, 'family': fam, 'pool': pool, 'policy': o, 'repeat': r, 'fold': f,
                                         'candidate': cid, 'fallback': bool(fb)})
                per = [metrics(y, pred[r]) for r in range(R)]
                selpol_rows.append({**meta, 'family': fam, 'pool': pool, 'policy': o,
                                    'corrected_or_weighted_fraction': float(np.mean(chosen)), 'fallbacks': fbs,
                                    **{kk: float(np.mean([m[kk] for m in per])) for kk in per[0]}})
    print(name, 'done', flush=True)

arms = pd.DataFrame(arm_rows)
dis = pd.DataFrame(dis_rows)
p3 = pd.DataFrame(p3_rows)
sel = pd.DataFrame(selpol_rows)
arms.to_csv(OUT / 'arms.csv', index=False)
dis.to_csv(OUT / 'disagreement.csv', index=False)
p3.to_csv(OUT / 'prop3_case_level.csv', index=False)
sel.to_csv(OUT / 'selection_policies.csv', index=False)
pd.DataFrame(sel_rows).to_csv(OUT / 'selection_decisions.csv', index=False)

# ------------------------------------------------------------ summaries
rng = np.random.default_rng(SEED)


def cluster_ci(df, stat, by='source'):
    groups = df[by].unique()
    vals = []
    for _ in range(B):
        draw = rng.choice(groups, size=len(groups), replace=True)
        boot = pd.concat([df[df[by] == g] for g in draw])
        v = stat(boot)
        if np.isfinite(v):
            vals.append(v)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


wide = arms.pivot_table(index=['task', 'source', 'role', 'family', 'h', 'k', 'nu'], columns='arm',
                        values=['recall_low', 'recall_high']).reset_index()
pts = []
for side in ('low', 'high'):
    col = f'recall_{side}'
    t = wide[['task', 'source', 'role', 'family', 'h', 'k']].copy()
    t.columns = ['task', 'source', 'role', 'family', 'h', 'k']
    t['endpoint'] = side
    t['dPC'] = wide[(col, 'PC')].values - wide[(col, 'U')].values
    t['dW'] = wide[(col, 'W')].values - wide[(col, 'U')].values
    pts.append(t)
pts = pd.concat(pts, ignore_index=True)
pts.to_csv(OUT / 'endpoint_points.csv', index=False)


def agree(df):
    x = df[(df.dPC.abs() > 1e-9) & (df.dW.abs() > 1e-9)]
    return float((np.sign(x.dPC) == np.sign(x.dW)).mean()) if len(x) else np.nan


summary = {'selection_reproduction': repro, 'families': {}}
for fam, g in pts.groupby('family'):
    dd = dis[dis.family == fam]
    summary['families'][fam] = {
        'endpoint_points': int(len(g)),
        'both_nonzero': int(((g.dPC.abs() > 1e-9) & (g.dW.abs() > 1e-9)).sum()),
        'direction_agreement': agree(g), 'direction_agreement_ci': cluster_ci(g, agree),
        'rank_corr': float(g.dPC.rank().corr(g.dW.rank())),
        'median_abs_gap': float((g.dW - g.dPC).abs().median()),
        'median_dis_W_PC': float(dd.dis_W_PC.median()), 'median_dis_WD_U': float(dd.dis_WD_U.median()),
        'median_dis_W_U': float(dd.dis_W_U.median()), 'median_dis_PC_U': float(dd.dis_PC_U.median()),
    }
summary['all_families'] = {'direction_agreement': agree(pts), 'direction_agreement_ci': cluster_ci(pts, agree),
                           'rank_corr': float(pts.dPC.rank().corr(pts.dW.rank()))}

rar = p3[p3.kind == 'rarest']
most = p3[p3.kind == 'most']
summary['prop3'] = {
    'fold_rarest_checks': int(len(rar)), 'pc_case_violations': int(rar.pc_violations.sum()),
    'fold_most_checks': int(len(most)), 'pc_case_violations_most': int(most.pc_violations.sum()),
    'fold_rarest_recall_drop_pc': int((rar.d_recall_pc < -1e-12).sum()),
    'fold_rarest_recall_drop_w': int((rar.d_recall_w < -1e-12).sum()),
    'fold_rarest_recall_drop_w_by_task': {f'{a}/{b}': int(v) for (a, b), v in
                                          rar[rar.d_recall_w < -1e-12].groupby(['task', 'family']).size().items()},
    'fold_most_recall_rise_pc': int((most.d_recall_pc > 1e-12).sum()),
    'fold_most_recall_rise_w': int((most.d_recall_w > 1e-12).sum()),
    'fold_most_recall_rise_w_by_task': {f'{a}/{b}': int(v) for (a, b), v in
                                        most[most.d_recall_w > 1e-12].groupby(['task', 'family']).size().items()},
}

# Proposition 2: AMAE-optimal decoding
a = arms.pivot_table(index=['task', 'family', 'h', 'nu', 'role'], columns='arm',
                     values=['normalized_amae', 'recall_extreme', 'endpoint_pred_share', 'qwk']).reset_index()
best_argmax_amae = a[[('normalized_amae', x) for x in ('U', 'PC', 'W')]].min(axis=1)
pcmed_amae = a[('normalized_amae', 'PCmed')]
summary['prop2'] = {
    'cells': int(len(a)),
    'pcmed_lowest_amae_of_all_arms': float((a['normalized_amae'].idxmin(axis=1) == 'PCmed').mean()),
    'pcmed_beats_best_argmax_amae': float((pcmed_amae < best_argmax_amae - 1e-12).mean()),
    'median_amae_gain_vs_best_argmax': float((best_argmax_amae - pcmed_amae).median()),
    'pcmed_endpoint_recall_minus_pc_median': float((a[('recall_extreme', 'PCmed')] - a[('recall_extreme', 'PC')]).median()),
    'pcmed_endpoint_share_minus_pc_median': float((a[('endpoint_pred_share', 'PCmed')] - a[('endpoint_pred_share', 'PC')]).median()),
}
const_tasks = ['movielens100k', 'sushi', 'restaurant', 'support2']
ct = a[a.task.isin(const_tasks)]
summary['prop2']['constant_tasks'] = {
    'cells': int(len(ct)),
    'argmax_arms_beating_nu': float((ct[[('normalized_amae', x) for x in ('U', 'PC', 'W')]].min(axis=1) < ct.nu).mean()),
    'pcmed_beating_nu': float((ct[('normalized_amae', 'PCmed')] < ct.nu).mean()),
    'pcmed_endpoint_share_median': float(ct[('endpoint_pred_share', 'PCmed')].median()),
    'pc_endpoint_share_median': float(ct[('endpoint_pred_share', 'PC')].median()),
}
sig = a.groupby('task').apply(lambda g: pd.Series({'qwk_u': g[('qwk', 'U')].max(),
                                                   'pcmed_share': g[('endpoint_pred_share', 'PCmed')].median()}),
                              include_groups=False)
summary['prop2']['rank_corr_signal_vs_pcmed_endpoint_share'] = float(sig.qwk_u.rank().corr(sig.pcmed_share.rank()))

# Selection: ORIG versus PCP
sp = sel.pivot_table(index=['task', 'source', 'role', 'family', 'policy'], columns='pool',
                     values=['corrected_or_weighted_fraction', 'recall_extreme', 'qwk', 'normalized_mae', 'fallbacks']).reset_index()
prim = sp[sp.role == 'primary']
summary['selection'] = {}
for o, g in prim.groupby('policy'):
    d_end = g[('recall_extreme', 'PCP')] - g[('recall_extreme', 'ORIG')]
    summary['selection'][o] = {
        'weighted_fraction_orig': float(g[('corrected_or_weighted_fraction', 'ORIG')].mean()),
        'corrected_fraction_pcp': float(g[('corrected_or_weighted_fraction', 'PCP')].mean()),
        'median_d_recall_extreme_pcp_minus_orig': float(d_end.median()),
        'min_d_recall_extreme': float(d_end.min()), 'max_d_recall_extreme': float(d_end.max()),
        'median_d_qwk_pcp_minus_orig': float((g[('qwk', 'PCP')] - g[('qwk', 'ORIG')]).median()),
        'fallbacks_orig': int(g[('fallbacks', 'ORIG')].sum()), 'fallbacks_pcp': int(g[('fallbacks', 'PCP')].sum()),
    }
qwk_ref = {pool: sel[(sel.policy == 'qwk') & (sel.role == 'primary')].set_index(['task', 'family', 'pool'])
           for pool in ('ORIG', 'PCP')}
for pool in ('ORIG', 'PCP'):
    s = sel[(sel.pool == pool) & (sel.role == 'primary')].set_index(['task', 'family', 'policy'])
    for o in ('qwk_recall', 'floor_star'):
        dd = (s.xs(o, level='policy').recall_extreme - s.xs('qwk', level='policy').recall_extreme)
        summary['selection'][o][f'{pool}_min_d_end_vs_qwk'] = float(dd.min())
        summary['selection'][o][f'{pool}_cells_below_minus_0.02'] = int((dd < -0.02).sum())

(OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=1, default=str))
