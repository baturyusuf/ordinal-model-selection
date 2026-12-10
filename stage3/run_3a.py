"""Stage 3A (PROTOCOL_3AB.md): all selection rules on the stored stage-5 predictions, sensitivity
variants and the validation-scarcity stress test. No model is fitted.

Usage: python run_3a.py <study dir> <output dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecs import RULES, candidate_stats, select  # noqa: E402

STUDY, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
RUNS = STUDY / 'local/validation_m5/runs'


def analysis_out(study):
    """Analysis outputs of stages 1-5: the single manuscript_*/analysis/out folder of the study."""
    found = sorted(study.glob('manuscript_*/analysis/out'))
    if len(found) != 1:
        sys.exit(f'expected one manuscript_*/analysis/out folder in {study}, found {len(found)}')
    return found[0]


TASKS = pd.read_csv(analysis_out(STUDY) / 'm5_tasks.csv').set_index('task')
FAMS = ['po', 'rf', 'hgb', 'fh']
R0, DELTA = 0.2, 0.10
SENS = {'S_R4_r0.1': ('floor_maxmin', 'aug', False, 0.1, DELTA), 'S_R4_r0.3': ('floor_maxmin', 'aug', False, 0.3, DELTA),
        'S_R9_r0.1': ('cert', 'aug', True, 0.1, DELTA), 'S_R9_r0.3': ('cert', 'aug', True, 0.3, DELTA),
        'S_R9_d0.05': ('cert', 'aug', True, R0, 0.05), 'S_R9_d0.2': ('cert', 'aug', True, R0, 0.2)}
CONFIGS = {k: (r, p, c, R0, DELTA) for k, (r, p, c) in RULES.items()}
CONFIGS.update(SENS)
STRESS_G, STRESS_DRAWS = (10, 20, 40), 20


def metrics(y, pred, k):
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


def task_run(name):
    z = np.load(RUNS / name / 'predictions.npz', allow_pickle=False)
    zi = np.load(RUNS / name / 'inner.npz', allow_pickle=False)
    y, groups = z['y'], z['groups']
    k = int(y.max()) + 1
    n = len(y)
    R = z['candidate__po_0_none'].shape[0]
    anyi = zi['inner__po_0_none']
    folds = [[np.flatnonzero(np.isnan(anyi[r, f, :, 0])) for f in range(anyi.shape[1])] for r in range(R)]
    meta = {'task': name, 'role': TASKS.loc[name, 'role'], 'source': TASKS.loc[name, 'source'], 'k': k}
    dec_rows, pol_rows, stress_rows = [], [], []
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    for fam in FAMS:
        base = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
        aug = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced', 'pc')]
        # per (r, f): inner predicted classes and outer predicted classes for all aug candidates
        inner_pred, outer_pred, ctx = {}, {}, {}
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
                        ip, op = ip / pi, op / pi
                    inner_pred[(r, f, c)] = ip.argmax(axis=1)
                    outer_pred[(r, f, c)] = op.argmax(axis=1)

        def stats_for(r, f, keep=None):
            tr, te, pi = ctx[(r, f)]
            sel = tr if keep is None else tr[keep]
            out = {}
            for c in aug:
                p = inner_pred[(r, f, c)] if keep is None else inner_pred[(r, f, c)][keep]
                s = candidate_stats(y[sel], p, k, groups[sel])
                s['ends_share'] = (pi[0], pi[-1])
                out[c] = s
            return out

        def apply_all(stat_map, configs, record=None):
            """Select with every config; return pooled outer predictions per config and repeat."""
            preds = {cfg: np.empty((R, n), dtype=int) for cfg in configs}
            for (r, f), st in stat_map.items():
                tr, te, pi = ctx[(r, f)]
                for cfg in configs:
                    rule, pool, cluster, r0, delta = CONFIGS[cfg]
                    ids = base if pool == 'base' else aug
                    t0 = time.perf_counter()
                    j, flag = select(rule, [st[c] for c in ids], r0=r0, delta=delta, cluster=cluster)
                    dt = time.perf_counter() - t0
                    cid = ids[j]
                    preds[cfg][r, te] = outer_pred[(r, f, cid)]
                    if record is not None:
                        o = metrics(y[te], outer_pred[(r, f, cid)], k)
                        record.append({**meta, 'family': fam, 'config': cfg, 'repeat': r, 'fold': f, 'candidate': cid,
                                       'flag': flag, 'r0': r0, 'outer_fold_r_min': o['r_min'],
                                       'violation': (flag is True) and o['r_min'] < r0, 'seconds': dt})
            return preds

        full = {key: stats_for(*key) for key in ctx}
        preds = apply_all(full, list(CONFIGS), dec_rows)
        for cfg, p in preds.items():
            per = [metrics(y, p[r], k) for r in range(R)]
            pol_rows.append({**meta, 'family': fam, 'config': cfg, **{kk: float(np.mean([m[kk] for m in per])) for kk in per[0]}})
        # stress test: reduce inner endpoint evidence to g groups per endpoint
        for g in STRESS_G:
            for draw in range(STRESS_DRAWS):
                reduced = {}
                ok = True
                for key, (tr, te, pi) in ctx.items():
                    keep = np.ones(len(tr), dtype=bool)
                    for e in (0, k - 1):
                        m = y[tr] == e
                        gs = np.unique(groups[tr][m])
                        if len(gs) <= g:
                            ok = False
                            continue
                        chosen = rng.choice(gs, size=g, replace=False)
                        keep &= ~m | np.isin(groups[tr], chosen)
                    reduced[key] = stats_for(*key, keep=np.flatnonzero(keep))
                if not ok:
                    break
                sp = apply_all(reduced, list(RULES))
                for cfg, p in sp.items():
                    per = [metrics(y, p[r], k) for r in range(R)]
                    stress_rows.append({**meta, 'family': fam, 'config': cfg, 'g': g, 'draw': draw,
                                        **{kk: float(np.mean([m[kk] for m in per])) for kk in ('qwk', 'r_min', 'r_end')}})
    return dec_rows, pol_rows, stress_rows


names = sorted(p.name for p in RUNS.iterdir() if p.is_dir())
res = Parallel(n_jobs=min(16, len(names)), verbose=5)(delayed(task_run)(nm) for nm in names)
dec = pd.DataFrame([r for x in res for r in x[0]])
pol = pd.DataFrame([r for x in res for r in x[1]])
stress = pd.DataFrame([r for x in res for r in x[2]])
dec.to_csv(OUT / 'decisions.csv', index=False)
pol.to_csv(OUT / 'policies.csv', index=False)
stress.to_csv(OUT / 'stress.csv', index=False)
print('rows', len(dec), len(pol), len(stress))
