"""Stage 3C analysis (PROTOCOL_3C.md, sections 4-6). Reads the assembled runs; no model is fitted.

Usage: python analyze_3c.py <runs dir> <tables dir> <output dir>

Outputs: decisions.csv and policies.csv (rules R1-R9 on every task), the secondary-analysis tables
and results_3c.json with every hypothesis reported as supported, not supported or not testable.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'stage3'))
sys.path.insert(0, str(HERE))
from ecs import RULES, candidate_stats, select  # noqa: E402
from shift_rule import select_shift, shift_pred  # noqa: E402
import data_3c as D  # noqa: E402

SHIFT_RULES = {'R10_shift_cert': True, 'R11_shift_plugin': False}

CFG = json.loads((HERE / 'config_3c.json').read_text(encoding='utf-8'))
FAMS = ['po', 'rf', 'hgb', 'fh']
R0, DELTA = CFG['rules']['r0'], CFG['rules']['delta']
TIE = 1e-12
A_RULE, B_RULE, S_RULE = 'R7_cert_grp', 'R3_floor_maxmin', 'R9_ECS'


def outer_metrics(y, pred, k):
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k).astype(float)
    sup = cm.sum(axis=1)
    dist = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :])
    cmae = (cm * dist).sum(axis=1) / sup
    rec = np.diag(cm) / sup
    col = cm.sum(axis=0)
    prec = np.divide(np.diag(cm), col, out=np.zeros(k), where=col > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    obs = np.mean((y - pred) ** 2)
    exp = np.var(y) + np.var(pred) + (np.mean(y) - np.mean(pred)) ** 2
    return {'qwk': 1 - obs / exp if exp > 0 else np.nan, 'n_mae': np.mean(np.abs(y - pred)) / (k - 1),
            'n_amae': cmae.mean() / (k - 1), 'n_mmae': cmae.max() / (k - 1), 'macro_f1': f1.mean(),
            'r_low': rec[0], 'r_high': rec[-1], 'r_min': min(rec[0], rec[-1]), 'r_end': (rec[0] + rec[-1]) / 2}


def inner_scores(y, p, k):
    """MAE, MMAE (argmax decoding) and RPS of probabilities, as in the stage-2 analysis."""
    pred = p.argmax(axis=1)
    cmae = np.array([np.abs(pred[y == c] - c).mean() for c in range(k)])
    cum_p = np.cumsum(p, axis=1)[:, :-1]
    cum_y = (y[:, None] <= np.arange(k - 1)[None, :]).astype(float)
    return {'mae': float(np.mean(np.abs(y - pred))), 'mmae': float(cmae.max()),
            'rps': float(np.mean(np.sum((cum_p - cum_y) ** 2, axis=1) / (k - 1))), 'cmae': cmae}


def correct(p, pi):
    q = p / pi
    return q / q.sum(axis=1, keepdims=True)


def first_min(ids, vals):
    best = min(vals)
    return next(i for i, v in zip(ids, vals) if v <= best + TIE)


def task_run(runs, tables, name):
    z = np.load(runs / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(runs / name / 'inner.npz', allow_pickle=False)
    sched = json.loads((runs / name / 'schedule.json').read_text(encoding='utf-8'))
    y, groups = z['y'], z['groups']
    k = int(y.max()) + 1
    n = len(y)
    R = z['candidate__po_0_none'].shape[0]
    anyi = zi['inner__po_0_none']
    folds = [[np.flatnonzero(np.isnan(anyi[r, f, :, 0])) for f in range(anyi.shape[1])] for r in range(R)]
    base = D.base_name(name)
    meta = {'task': name, 'source': base, 'size': 'reduced' if name != base else 'full', 'k': k, 'n': n}
    share = np.bincount(y, minlength=k) / n
    out = {'dec': [], 'pol': [], 'v1': [], 'arms': [], 'pc1': [], 'mmae': []}
    for s in sched:
        if s['family'] in ('po', 'rf', 'hgb') and s['objective'] in ('mae', 'rps', 'mmae'):
            out['v1'].append({**meta, **{kk: s[kk] for kk in ('family', 'objective', 'repeat', 'fold')},
                              'balanced': s['weight'] == 'balanced'})
    for fam in FAMS:
        base_ids = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        aug = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced', 'pc')]
        inner_pred, outer_pred, outer_prob, ctx, inner_prob = {}, {}, {}, {}, {}
        for r in range(R):
            for f, te in enumerate(folds[r]):
                tr = np.setdiff1d(np.arange(n), te)
                pi = np.bincount(y[tr], minlength=k) / len(tr)
                ctx[(r, f)] = (tr, te, pi)
                for c in aug:
                    b, h, w = c.split('_')
                    src = f'{b}_{h}_none' if w == 'pc' else c
                    ip = zi['inner__' + src][r, f, tr].astype(float)
                    op = z['candidate__' + src][r, te]
                    if w == 'pc':
                        ip, op = correct(ip, pi), correct(op, pi)
                    inner_prob[(r, f, c)] = ip
                    inner_pred[(r, f, c)] = ip.argmax(axis=1)
                    outer_prob[(r, f, c)] = op
                    outer_pred[(r, f, c)] = op.argmax(axis=1)
        # ---- rules R1-R9 (ecs.py) and the threshold-shift rules R10, R11 (shift_rule.py)
        preds = {cfg: np.empty((R, n), dtype=int) for cfg in list(RULES) + list(SHIFT_RULES)}
        for (r, f), (tr, te, pi) in ctx.items():
            st = {}
            for c in aug:
                s_ = candidate_stats(y[tr], inner_pred[(r, f, c)], k, groups[tr])
                s_['ends_share'] = (pi[0], pi[-1])
                st[c] = s_
            mine = int(min((y[tr] == 0).sum(), (y[tr] == k - 1).sum()))
            for cfg, (rule, pool, cluster) in RULES.items():
                ids = base_ids if pool == 'base' else aug
                j, flag = select(rule, [st[c] for c in ids], r0=R0, delta=DELTA, cluster=cluster)
                cid = ids[j]
                preds[cfg][r, te] = outer_pred[(r, f, cid)]
                o = outer_metrics(y[te], outer_pred[(r, f, cid)], k)
                out['dec'].append({**meta, 'family': fam, 'config': cfg, 'repeat': r, 'fold': f, 'candidate': cid,
                                   'flag': flag, 'shift': 0.0, 'outer_fold_r_min': o['r_min'],
                                   'violation': (flag is True) and o['r_min'] < R0, 'min_endpoint_train': mine})
            for cfg, certified in SHIFT_RULES.items():
                j, b, flag = select_shift(y[tr], [inner_prob[(r, f, c)] for c in base_ids], k, groups[tr],
                                          r0=R0, delta=DELTA, certified=certified)
                cid = base_ids[j]
                op = shift_pred(outer_prob[(r, f, cid)], b)
                preds[cfg][r, te] = op
                o = outer_metrics(y[te], op, k)
                out['dec'].append({**meta, 'family': fam, 'config': cfg, 'repeat': r, 'fold': f, 'candidate': cid,
                                   'flag': flag, 'shift': b, 'outer_fold_r_min': o['r_min'],
                                   'violation': (flag is True) and o['r_min'] < R0, 'min_endpoint_train': mine})
        for cfg, p in preds.items():
            per = [outer_metrics(y, p[r], k) for r in range(R)]
            out['pol'].append({**meta, 'family': fam, 'config': cfg,
                               **{kk: float(np.mean([m[kk] for m in per])) for kk in per[0]}})
        # ---- arms for V2, V2b and H-PC3: outer recall of U, W and PC per setting (pooled, mean over repeats)
        for h in range(4):
            rows = {}
            for arm, c in (('U', f'{fam}_{h}_none'), ('W', f'{fam}_{h}_balanced'), ('PC', f'{fam}_{h}_pc')):
                full = np.empty((R, n), dtype=int)
                for (r, f), (tr, te, pi) in ctx.items():
                    full[r, te] = outer_pred[(r, f, c)]
                rows[arm] = [float(np.mean([(full[r][y == e] == e).mean() for r in range(R)])) for e in (0, k - 1)]
            for i, e in enumerate((0, k - 1)):
                out['arms'].append({**meta, 'family': fam, 'h': h, 'endpoint': 'low' if i == 0 else 'high',
                                    'k_pi': float(k * share[e]), 'is_rarest': bool(share[e] == share.min()),
                                    'rec_U': rows['U'][i], 'rec_W': rows['W'][i], 'rec_PC': rows['PC'][i]})
        # ---- H-PC1: selection from {unweighted, prior-corrected} by MAE, RPS and MMAE
        pcp = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'pc')]
        for (r, f), (tr, te, pi) in ctx.items():
            sc = {c: inner_scores(y[tr], inner_prob[(r, f, c)], k) for c in pcp}
            for o in ('mae', 'rps', 'mmae'):
                cid = first_min(pcp, [sc[c][o] for c in pcp])
                out['pc1'].append({**meta, 'family': fam, 'objective': o, 'repeat': r, 'fold': f,
                                   'corrected': cid.endswith('_pc')})
            # ---- H-MMAE (definitions of stage1/analysis/mmae_mechanism.py)
            sc8 = {c: inner_scores(y[tr], inner_prob[(r, f, c)], k) for c in base_ids}
            sel = first_min(base_ids, [sc8[c]['mmae'] for c in base_ids])
            unw = [c for c in base_ids if c.endswith('_none')]
            u_best = first_min(unw, [sc8[c]['mmae'] for c in unw])
            worst = int(np.nanargmax(sc8[u_best]['cmae']))
            sh = np.bincount(y[tr], minlength=k) / len(tr)
            out['mmae'].append({**meta, 'family': fam, 'repeat': r, 'fold': f, 'selected': sel,
                                'selected_balanced': sel.endswith('_balanced'), 'worst_class': worst,
                                'worst_k_share': float(k * sh[worst])})
    return out


def boot_index(m):
    rng = np.random.default_rng(CFG['bootstrap']['seed'])
    return rng.integers(0, m, size=(CFG['bootstrap']['resamples'], m))


def compare(dec, pol, a, b, sources, bi):
    """C1-C3 for rule a versus rule b (b = the uncertified floor)."""
    res = {}
    def per_source(rule):
        d = dec[dec.config == rule]
        claims = d[d.flag.astype(str) == 'True'].groupby('source').size()
        viol = d[d.violation.astype(bool)].groupby('source').size()
        return (np.array([claims.get(s, 0) for s in sources], float), np.array([viol.get(s, 0) for s in sources], float))
    ca, va = per_source(a)
    cb, vb = per_source(b)
    res['claims'] = {a: int(ca.sum()), b: int(cb.sum())}
    res['violations'] = {a: int(va.sum()), b: int(vb.sum())}
    res['V'] = {a: float(va.sum() / ca.sum()) if ca.sum() else None, b: float(vb.sum() / cb.sum()) if cb.sum() else None}
    res['by_source'] = {s: {'claims_a': int(ca[i]), 'viol_a': int(va[i]), 'claims_b': int(cb[i]), 'viol_b': int(vb[i])}
                        for i, s in enumerate(sources)}
    if vb.sum() < 10 or ca.sum() < 20:
        res['C1'] = {'status': 'not testable', 'reason': f'violations of {b} = {int(vb.sum())} (< 10) or claims of {a} = '
                                                           f'{int(ca.sum())} (< 20)'}
    else:
        with np.errstate(invalid='ignore', divide='ignore'):
            diff = va[bi].sum(1) / ca[bi].sum(1) - vb[bi].sum(1) / cb[bi].sum(1)
        ok = np.isfinite(diff)
        lo, hi = np.percentile(diff[ok], [2.5, 97.5])
        res['C1'] = {'status': 'supported' if hi < 0 else 'not supported', 'estimate': res['V'][a] - res['V'][b],
                     'ci95': [float(lo), float(hi)], 'resamples_used': int(ok.sum())}
    pa = pol[pol.config == a].set_index(['task', 'family'])
    pb = pol[pol.config == b].set_index(['task', 'family'])
    cells = pa[['source', 'qwk', 'r_min', 'r_end']].join(pb[['qwk', 'r_min', 'r_end']], rsuffix='_b')
    cells['d_rmin'] = cells.r_min - cells.r_min_b
    cells['qwk_cost'] = cells.qwk_b - cells.qwk
    dr = np.array([cells[cells.source == s].d_rmin.mean() for s in sources])
    m = dr[bi].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    res['C2'] = {'status': 'supported' if lo >= -0.01 else 'not supported', 'estimate': float(dr.mean()),
                 'ci95': [float(lo), float(hi)], 'by_source': dict(zip(sources, map(float, dr)))}
    q = cells.qwk_cost.to_numpy()
    res['C3'] = {'status': 'supported' if np.median(q) <= 0.01 and q.max() <= 0.05 else 'not supported',
                 'median': float(np.median(q)), 'max': float(q.max()),
                 'worst_cell': str(cells.qwk_cost.idxmax())}
    c1 = res['C1']['status']
    if c1 == 'not testable':
        res['decision'] = 'not confirmed; reliability untested on the new sources'
    else:
        res['decision'] = 'confirmed' if all(res[c]['status'] == 'supported' for c in ('C1', 'C2', 'C3')) else 'not confirmed'
    return res


def status(ok):
    return 'supported' if ok else 'not supported'


def main():
    runs, tables, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in runs.iterdir() if (p / 'run.json').exists())
    parts = Parallel(n_jobs=min(16, len(names)), verbose=0)(delayed(task_run)(runs, tables, nm) for nm in names)
    T = {key: pd.DataFrame([r for p in parts for r in p[key]]) for key in parts[0]}
    for key, df in T.items():
        df.to_csv(out / f'{key}.csv', index=False)
    dec, pol = T['dec'], T['pol']
    full = [n for n in names if n in CFG['tasks']]
    red = [n for n in names if n.endswith('_n1000')]
    res = {'tasks_full': full, 'tasks_reduced': red}
    fd, fp = dec[dec['size'] == 'full'], pol[pol['size'] == 'full']
    sources = sorted(fd.source.unique())
    bi = boot_index(len(sources))
    res['primary_R7_vs_R3'] = compare(fd, fp, A_RULE, B_RULE, sources, bi)
    res['S1_R9_vs_R3'] = compare(fd, fp, S_RULE, B_RULE, sources, bi)
    v7 = res['primary_R7_vs_R3']['V'][A_RULE]
    res['S2_R7_violation_rate'] = {'V': v7, 'delta': DELTA, 'status': None if v7 is None else status(v7 <= DELTA)}
    # S3: certification rate by smallest training endpoint count (decision level)
    s3 = fd[fd.config.isin([A_RULE, S_RULE])].copy()
    s3['bin'] = pd.cut(s3.min_endpoint_train, [0, 20, 40, 80, 160, 10 ** 9], right=False,
                       labels=['<20', '20-39', '40-79', '80-159', '>=160'])
    res['S3_certification_by_endpoint_count'] = {
        cfg: {str(b): {'decisions': int(len(x)), 'certified': float((x.flag.astype(str) == 'True').mean()) if len(x) else None}
              for b, x in g.groupby('bin', observed=False)} for cfg, g in s3.groupby('config')}
    res['certification_rate_by_task'] = {cfg: g.groupby('task').flag.apply(lambda v: round(float((v.astype(str) == 'True').mean()), 3)).to_dict()
                                         for cfg, g in fd[fd.config.isin([A_RULE, S_RULE, B_RULE])].groupby('config')}
    # S4: replication of the original stage-5 claims
    v1 = T['v1'][T['v1']['size'] == 'full']
    share = v1.groupby('objective').balanced.mean().to_dict()
    res['S4_V1'] = {'balanced_share': share, 'status': status(share['mae'] < 0.2 and share['rps'] < 0.2 and share['mmae'] > 0.8)}
    arms = T['arms'][T['arms']['size'] == 'full'].copy()
    arms['dW'] = arms.rec_W - arms.rec_U
    arms['dPC'] = arms.rec_PC - arms.rec_U
    pts = arms[arms.family.isin(['po', 'rf', 'hgb'])].groupby(['task', 'family', 'endpoint']).agg(
        dW=('dW', 'mean'), k_pi=('k_pi', 'first')).reset_index()
    pts = pts[np.abs(np.log(pts.k_pi)) > 1e-12]
    pred = np.where(pts.k_pi < 1, 1, -1)
    agree = float(np.mean(np.sign(pts.dW) == pred))
    rho = float(spearmanr(pts.dW, np.log(pts.k_pi)).statistic)
    res['S4_V2'] = {'points': int(len(pts)), 'agreement': agree, 'spearman_rho': rho, 'status': status(agree >= 0.75 and rho < 0)}
    rar = arms[arms.is_rarest]
    res['S4_V2b'] = {'comparisons': int(len(rar)), 'negative': int((rar.dW < -1e-12).sum()),
                     'min_difference': float(rar.dW.min()) if len(rar) else None,
                     'status': status(len(rar) > 0 and (rar.dW >= -1e-12).all()) if len(rar) else 'not testable'}
    r1 = fp[fp.config == 'R1_qwk'].set_index(['task', 'family'])
    r3 = fp[fp.config == B_RULE].set_index(['task', 'family'])
    r4 = fp[fp.config == 'R4_floor_maxmin_aug'].set_index(['task', 'family'])
    d4 = (r3.r_end - r1.r_end)
    res['S4_V4'] = {'cells': int(d4.size), 'min': float(d4.min()), 'cells_below_-0.02': int((d4 < -0.02).sum()),
                    'status': status((d4 >= -0.02).all())}
    # S5-S8
    pc1 = T['pc1'][T['pc1']['size'] == 'full']
    sh = pc1.groupby('objective').corrected.mean().to_dict()
    res['S5_HPC1'] = {'corrected_share': sh, 'status': status(sh['mae'] < 0.2 and sh['rps'] < 0.2 and sh['mmae'] > 0.8)}
    d6 = (r4.r_end - r1.r_end)
    res['S6_HPC2'] = {'cells': int(d6.size), 'min': float(d6.min()), 'cells_below_-0.02': int((d6 < -0.02).sum()),
                      'status': status((d6 >= -0.02).all())}
    nz = arms[(arms.dPC.abs() > 1e-9) & (arms.dW.abs() > 1e-9)]
    ag = float((np.sign(nz.dPC) == np.sign(nz.dW)).mean()) if len(nz) else None
    res['S7_HPC3'] = {'points': int(len(arms)), 'both_nonzero': int(len(nz)), 'agreement': ag,
                      'status': status(ag is not None and ag >= 0.9)}
    mm = T['mmae'][T['mmae']['size'] == 'full']
    lo = mm[mm.worst_k_share < 1]
    hi = mm[mm.worst_k_share >= 1]
    res['S8_HMMAE'] = {'decisions_kpi_below_1': int(len(lo)),
                       'balanced_share_kpi_below_1': float(lo.selected_balanced.mean()) if len(lo) else None,
                       'decisions_kpi_at_least_1': int(len(hi)),
                       'balanced_share_kpi_at_least_1': float(hi.selected_balanced.mean()) if len(hi) else None,
                       'status': status(len(lo) > 0 and lo.selected_balanced.mean() >= 0.8) if len(lo) else 'not testable'}
    # S9: reduced size (1,000 rows)
    if red:
        rd, rp = dec[dec['size'] == 'reduced'], pol[pol['size'] == 'reduced']
        rs = sorted(rd.source.unique())
        res['S9_reduced_R7_vs_R3'] = compare(rd, rp, A_RULE, B_RULE, rs, boot_index(len(rs)) if len(rs) == len(sources) else
                                             np.random.default_rng(CFG['bootstrap']['seed']).integers(0, len(rs), size=(CFG['bootstrap']['resamples'], len(rs))))
        res['S9_reduced_R9_vs_R3'] = compare(rd, rp, S_RULE, B_RULE, rs, boot_index(len(rs)) if len(rs) == len(sources) else
                                             np.random.default_rng(CFG['bootstrap']['seed']).integers(0, len(rs), size=(CFG['bootstrap']['resamples'], len(rs))))
    # S10: certified threshold shift (R10)
    s10 = {'vs_R3': compare(fd, fp, 'R10_shift_cert', B_RULE, sources, bi)}
    v10 = s10['vs_R3']['V']['R10_shift_cert']
    s10['S10a_violation_rate'] = {'V': v10, 'status': None if v10 is None else status(v10 <= DELTA)}
    p10 = fp[fp.config == 'R10_shift_cert'].set_index(['task', 'family'])
    p7 = fp[fp.config == A_RULE].set_index(['task', 'family'])
    cells = p10[['source', 'r_min', 'qwk']].join(p7[['r_min', 'qwk']], rsuffix='_7')
    dr = np.array([(cells[cells.source == s_].r_min - cells[cells.source == s_].r_min_7).mean() for s_ in sources])
    lo, hi = np.percentile(dr[bi].mean(1), [2.5, 97.5])
    s10['S10b_rmin_vs_R7'] = {'estimate': float(dr.mean()), 'ci95': [float(lo), float(hi)], 'status': status(lo > 0)}
    c10 = (fd[fd.config == 'R10_shift_cert'].flag.astype(str) == 'True').mean()
    c7 = (fd[fd.config == A_RULE].flag.astype(str) == 'True').mean()
    s10['S10c_claim_rate'] = {'R10': float(c10), 'R7': float(c7), 'status': status(c10 > c7)}
    q = (cells.qwk_7 - cells.qwk).to_numpy()
    s10['S10d_qwk_cost_vs_R7'] = {'median': float(np.median(q)), 'max': float(q.max())}
    res['S10_shift'] = s10
    # descriptive rule table (full tasks)
    tab = {}
    for cfg, g in fp.groupby('config'):
        dd = fd[fd.config == cfg]
        flagged = dd[dd.flag.astype(str) == 'True']
        gi = g.set_index(['task', 'family'])
        tab[cfg] = {'qwk_mean': float(g.qwk.mean()), 'r_min_mean': float(g.r_min.mean()), 'r_end_mean': float(g.r_end.mean()),
                    'n_mae_mean': float(g.n_mae.mean()), 'n_mmae_mean': float(g.n_mmae.mean()),
                    'claim_rate': float((dd.flag.astype(str) == 'True').mean()) if dd.flag.notna().any() else None,
                    'claims': int(len(flagged)), 'violations': int(flagged.violation.sum()),
                    'V': float(flagged.violation.mean()) if len(flagged) else None,
                    'qwk_loss_vs_R1_median': float((r1.qwk - gi.qwk).median()), 'qwk_loss_vs_R1_max': float((r1.qwk - gi.qwk).max()),
                    'd_r_end_vs_R1_min': float((gi.r_end - r1.r_end).min())}
    res['rules_full'] = tab
    (out / 'results_3c.json').write_text(json.dumps(res, indent=1, default=float) + '\n', encoding='utf-8',
                                          newline='\n')
    p = res['primary_R7_vs_R3']
    print('PRIMARY', p['decision'], {c: p[c]['status'] for c in ('C1', 'C2', 'C3')}, p['V'], p['claims'], p['violations'])
    s = res['S1_R9_vs_R3']
    print('S1', s['decision'], {c: s[c]['status'] for c in ('C1', 'C2', 'C3')})
    print('S10', {kk: res['S10_shift'][kk].get('status') for kk in ('S10a_violation_rate', 'S10b_rmin_vs_R7', 'S10c_claim_rate')},
          res['S10_shift']['vs_R3']['decision'])
    for kk in ('S2_R7_violation_rate', 'S4_V1', 'S4_V2', 'S4_V2b', 'S4_V4', 'S5_HPC1', 'S6_HPC2', 'S7_HPC3', 'S8_HMMAE'):
        print(kk, res[kk].get('status'))
    if red:
        print('S9', res['S9_reduced_R7_vs_R3']['decision'], {c: res['S9_reduced_R7_vs_R3'][c]['status'] for c in ('C1', 'C2', 'C3')})


if __name__ == '__main__':
    main()
