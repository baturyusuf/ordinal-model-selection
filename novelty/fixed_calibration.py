"""Certified rules with fixed models and a separate calibration set (FIXED_CALIBRATION.md; exploratory).

Every candidate is fitted once on the training cases and never refitted; the rules see only its
predictions on calibration cases that played no part in fitting; the claims are evaluated on the
remaining cases of the source. Every case comes from a different group (fixedcal_build.py).

Actions
  split    draw the training, calibration and test cases of every repeat; no fitting
  freeze   hash the design note, the code, the population tables and the splits (FIXEDCAL_FREEZE.json)
  fit      fit the 32 candidates per task and repeat (needs --y1 and --m5, the stage-5 code); store the
           calibration probabilities and the test confusion matrices of every shift and NP threshold pair
  analyze  apply the rules to the calibration predictions and evaluate them on the test cases

Usage: python fixed_calibration.py <action> [--y1 DIR --m5 DIR --workers N]
"""
import os
import sys
sys.dont_write_bytecode = True
for _n in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_n] = '1'
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'stage3'))
sys.path.insert(0, str(REPO / 'stage3c'))
sys.path.insert(0, str(HERE))
import data_3c as D  # noqa: E402
import shift_rule as SR  # noqa: E402
from ecs import candidate_stats, select  # noqa: E402
from compare_baselines import DELTA, np_pred, select_np, umbrella  # noqa: E402

LOCAL = REPO / 'local' / 'fixedcal'
TABLES, BLOCKS = LOCAL / 'tables', LOCAL / 'blocks'
OUTDIR = HERE / 'out'
TASKS = ['stats19_sev', 'acs_eng', 'meps_mh', 'ces_econ', 'so_jobsat', 'afro_econ', 'nhamcs_triage', 'nsch_health',
         'recs_hardship']
FAMS = ['po', 'rf', 'hgb', 'fh']
REPEATS, N_TRAIN, N_CAL, N_CAL_SMALL = 20, 2500, 2500, 1000
SPLIT_SEED, BOOT_SEED, BOOT_N, ATTEMPTS = 20261212, 20261213, 2000, 100
CAL_SIZES = {'2500': N_CAL, '1000': N_CAL_SMALL}
M = 8                                                   # candidates per family, as in stage 6


def floors(k):
    return {'0.2': 0.2, '1/K': 1.0 / k}


def np_key(cid, fl, cs):
    return f'np__{cid}__{fl.replace("/", "")}__{cs}'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arr_digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ split
def draw(y, x, k, i, r):
    """Training, calibration and test indices of repeat r; redrawn when a category is missing from the
    training cases, an endpoint from the small calibration set or the test cases, or a feature has no
    observed value in the training cases."""
    n = len(y)
    for attempt in range(ATTEMPTS):
        perm = np.random.default_rng([SPLIT_SEED, i, r, attempt]).permutation(n)
        tr, ca, te = perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_CAL], np.sort(perm[N_TRAIN + N_CAL:])
        ok = set(y[tr]) == set(range(k))
        ok &= all((y[ca[:N_CAL_SMALL]] == e).any() and (y[te] == e).any() for e in (0, k - 1))
        ok &= not x.iloc[tr].isna().all().any()
        if ok:
            return tr, ca, te, attempt
    raise ValueError('no admissible split')


def split():
    dest = LOCAL / 'splits.json'
    if dest.exists():
        raise ValueError('Splits exist; no overwrite')
    out = {}
    for i, name in enumerate(TASKS):
        x, y, g = D.load(name, TABLES)
        k = len(D.DICT[name]['raw'])
        if len(np.unique(g)) != len(g):
            raise ValueError('more than one case per group: ' + name)
        reps = []
        for r in range(REPEATS):
            tr, ca, te, attempt = draw(y, x, k, i, r)
            reps.append({'repeat': r, 'attempt': attempt, 'n_test': int(len(te)),
                         'test_endpoint_counts': [int((y[te] == 0).sum()), int((y[te] == k - 1).sum())],
                         'cal_endpoint_counts': [int((y[ca] == 0).sum()), int((y[ca] == k - 1).sum())],
                         'sha256': arr_digest(tr, ca, te)})
        out[name] = {'k': k, 'n': int(len(y)), 'table_sha256': digest(TABLES / f'{name}.csv'), 'repeats': reps}
        print(name, k, len(y), [r_['attempt'] for r_ in reps], flush=True)
    dest.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')


# ------------------------------------------------------------------ freeze
def frozen():
    files = [HERE / 'FIXED_CALIBRATION.md', HERE / 'fixed_calibration.py', HERE / 'fixedcal_build.py',
             HERE / 'compare_baselines.py', HERE / 'out' / 'fixedcal_population.json', LOCAL / 'splits.json',
             REPO / 'stage3' / 'ecs.py', REPO / 'stage3c' / 'shift_rule.py', REPO / 'stage3c' / 'data_3c.py']
    files += [TABLES / f'{n}.csv' for n in TASKS]
    return files


def rel(p):
    p = Path(p).resolve()
    return p.relative_to(REPO.resolve()).as_posix()


def freeze():
    dest = HERE / 'FIXEDCAL_FREEZE.json'
    if dest.exists():
        raise ValueError('Freeze exists')
    if BLOCKS.exists():
        raise ValueError('Fits exist before freeze')
    dest.write_text(json.dumps({'created_utc': datetime.now(timezone.utc).isoformat(),
                                'scope': 'Fixed-calibration analysis: sealed before any model was fitted',
                                'files': {rel(p): digest(p) for p in frozen()}}, indent=1) + '\n',
                    encoding='utf-8', newline='\n')
    print('frozen', len(frozen()), 'files')


def verify():
    f = json.loads((HERE / 'FIXEDCAL_FREEZE.json').read_text(encoding='utf-8'))['files']
    now = {rel(p): digest(p) for p in frozen()}
    bad = sorted(k for k in set(f) | set(now) if f.get(k) != now.get(k))
    if bad:
        raise ValueError('Frozen files changed: ' + ', '.join(bad))
    return digest(HERE / 'FIXEDCAL_FREEZE.json')


# ------------------------------------------------------------------ fit
_S, _DATA = None, {}


def confusion(y, pred, k):
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def fit_block(args):
    name, r, fam, y1, m5 = args
    out = BLOCKS / f'{name}__r{r}__{fam}.npz'
    if out.exists():
        return name, r, fam, 'PRESENT', 0.0
    global _S
    if _S is None:
        sys.path.insert(0, str(REPO / 'stage3c'))
        from run_3c import Study
        _S = Study(y1, m5)
    t0 = time.perf_counter()
    if name not in _DATA:
        _DATA[name] = D.load(name, TABLES)
    x, y, _ = _DATA[name]
    i = TASKS.index(name)
    k = len(D.DICT[name]['raw'])
    tr, ca, te, attempt = draw(y, x, k, i, r)
    rec = json.loads((LOCAL / 'splits.json').read_text(encoding='utf-8'))[name]['repeats'][r]
    if arr_digest(tr, ca, te) != rec['sha256'] or attempt != rec['attempt']:
        raise ValueError('split differs from the frozen record')
    res = {'y_cal': y[ca], 'test_counts': np.bincount(y[te], minlength=k)}
    for c in [c for c in _S.run.grid() if c['family'] == fam]:
        p = _S.run.fit_predict(_S, c, x, y, tr, np.concatenate([ca, te]), SPLIT_SEED + r, k)
        pc, pt = p[:len(ca)], p[len(ca):]
        res['cal__' + c['id']] = pc
        res['cm__' + c['id']] = np.stack([confusion(y[te], SR.shift_pred(pt, b), k) for b in SR.GRID])
        for cs, size in CAL_SIZES.items():
            yc, pcs = y[ca[:size]], pc[:size]
            for fl, r0 in floors(k).items():
                t0_ = umbrella(pcs[yc == 0, 0], r0, DELTA / (2 * M))
                tk_ = umbrella(pcs[yc == k - 1, -1], r0, DELTA / (2 * M))
                if t0_ is not None and tk_ is not None:
                    res[np_key(c['id'], fl, cs)] = confusion(y[te], np_pred(pt, t0_, tk_), k)
    BLOCKS.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.part.npz')
    np.savez_compressed(tmp, **res)
    tmp.replace(out)
    return name, r, fam, 'DONE', time.perf_counter() - t0


def fit(y1, m5, workers):
    sha = verify()
    BLOCKS.mkdir(parents=True, exist_ok=True)
    order = sorted(TASKS, key=lambda n: (n != 'so_jobsat', n))       # the slowest task first
    jobs = [(n, r, fam, y1, m5) for n in order for fam in ('fh', 'hgb', 'rf', 'po') for r in range(REPEATS)]
    with ProcessPoolExecutor(max_workers=workers) as ex, open(LOCAL / 'fit_log.jsonl', 'a', encoding='utf-8') as lf:
        futs = [ex.submit(fit_block, j) for j in jobs]
        for fu in as_completed(futs):
            try:
                res = fu.result()
            except Exception:
                res = ('?', -1, '?', 'FAILED: ' + traceback.format_exc()[-600:], 0.0)
            lf.write(json.dumps({'block': res[:3], 'status': res[3], 'seconds': res[4], 'freeze_sha256': sha,
                                 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
            lf.flush()
            print(*res, flush=True)


# ------------------------------------------------------------------ analyze
def cm_metrics(cm):
    k = cm.shape[0]
    n = cm.sum()
    i = np.arange(k)
    row, col = cm.sum(1), cm.sum(0)
    my, mp = (row * i).sum() / n, (col * i).sum() / n
    vy, vp = (row * (i - my) ** 2).sum() / n, (col * (i - mp) ** 2).sum() / n
    obs = (cm * (i[:, None] - i[None, :]) ** 2).sum() / n
    exp = vy + vp + (my - mp) ** 2
    out = {'qwk': 1 - obs / exp if exp > 0 else np.nan}
    rec = []
    for side, e in (('low', 0), ('high', k - 1)):
        tp = cm[e, e]
        r_ = tp / row[e]
        pr = tp / col[e] if col[e] else 0.0
        out[f'rec_{side}'], out[f'prec_{side}'] = r_, pr
        out[f'f1_{side}'] = 2 * pr * r_ / (pr + r_) if pr + r_ > 0 else 0.0
        out[f'fa_{side}'] = (col[e] - tp) / (n - row[e])
        out[f'x_{side}'], out[f'n_{side}'] = int(tp), int(row[e])
        rec.append(r_)
    out['r_min'] = min(rec)
    for m_ in ('prec', 'f1', 'fa'):
        out[f'{m_}_mean'] = (out[f'{m_}_low'] + out[f'{m_}_high']) / 2
    return out


def ucb(x, n, level=0.95):
    from scipy.stats import beta
    return 1.0 if x >= n else float(beta.ppf(level, x + 1, n - x))


def analyze_block(name, r, fam):
    z = np.load(BLOCKS / f'{name}__r{r}__{fam}.npz')
    k = len(D.DICT[name]['raw'])
    ids = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
    grid = list(SR.GRID)
    rows = []
    for cs, size in CAL_SIZES.items():
        yc = z['y_cal'][:size]
        probs = [z['cal__' + c][:size] for c in ids]
        st = [candidate_stats(yc, p.argmax(axis=1), k) for p in probs]
        for fl, r0 in floors(k).items():
            dec = {}
            for ru, rule in (('R1', 'qwk'), ('R3', 'floor_maxmin'), ('R7', 'cert')):
                j, flag = select(rule, st, r0=r0, delta=DELTA, cluster=False)
                dec[ru] = (j, 0.0, z['cm__' + ids[j]][0], flag)
            for ru, cert in (('R10', True), ('R11', False)):
                j, b, flag = SR.select_shift(yc, probs, k, None, r0=r0, delta=DELTA, certified=cert, cluster=False)
                dec[ru] = (j, b, z['cm__' + ids[j]][grid.index(b)], flag)
            j, _, _, flag = select_np(yc, probs, k, r0)
            cm = z[np_key(ids[j], fl, cs)] if flag else z['cm__' + ids[j]][0]
            dec['NP'] = (j, None, cm, flag)
            for ru, (j, b, cm, flag) in dec.items():
                o = cm_metrics(cm)
                claim = flag is True
                clear = claim and min(ucb(o['x_low'], o['n_low']), ucb(o['x_high'], o['n_high'])) < r0
                rows.append({'task': name, 'family': fam, 'repeat': r, 'cal_size': cs, 'floor': fl, 'r0': r0, 'rule': ru,
                             'candidate': ids[j], 'shift': b, 'claim': claim,
                             'failure': bool(claim and o['r_min'] < r0), 'clear_failure': bool(clear), **o})
    return rows


def ratio_ci(df, col, sources, rng):
    """Source-bootstrap 95% interval for the pooled share of claims with `col`."""
    by = df.groupby('task').agg(c=('claim', 'sum'), v=(col, 'sum')).reindex(sources).fillna(0)
    c, v = by.c.to_numpy(float), by.v.to_numpy(float)
    idx = rng.integers(0, len(sources), size=(BOOT_N, len(sources)))
    with np.errstate(invalid='ignore', divide='ignore'):
        b = v[idx].sum(1) / c[idx].sum(1)
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def analyze():
    import pandas as pd
    from joblib import Parallel, delayed
    verify()
    jobs = [(n, r, f) for n in TASKS for r in range(REPEATS) for f in FAMS]
    missing = [j for j in jobs if not (BLOCKS / f'{j[0]}__r{j[1]}__{j[2]}.npz').exists()]
    if missing:
        raise ValueError(f'{len(missing)} blocks missing')
    parts = Parallel(n_jobs=14)(delayed(analyze_block)(*j) for j in jobs)
    d = pd.DataFrame([r for p in parts for r in p])
    d.drop(columns=[c for c in d if c.startswith(('x_', 'n_'))]).to_csv(OUTDIR / 'fixedcal_decisions.csv', index=False)
    sources = TASKS
    res = {'design': {'repeats': REPEATS, 'n_train': N_TRAIN, 'cal_sizes': CAL_SIZES, 'delta': DELTA, 'm': M},
           'summary': {}, 'by_task': {}}
    for (cs, fl), g in d.groupby(['cal_size', 'floor']):
        key = f'cal{cs}__{fl}'
        res['summary'][key] = {}
        for ru, h in g.groupby('rule'):
            rng = np.random.default_rng(BOOT_SEED)
            claims = int(h.claim.sum())
            cell = h.groupby(['task', 'family'])[['qwk', 'r_min', 'prec_mean', 'f1_mean', 'fa_mean']].mean()
            s = {'decisions': int(len(h)), 'claims': claims, 'claim_rate': float(h.claim.mean()),
                 'failures': int(h.failure.sum()), 'clear_failures': int(h.clear_failure.sum()),
                 'V': float(h.failure.sum() / claims) if claims else None,
                 'V_clear': float(h.clear_failure.sum() / claims) if claims else None,
                 **{kk: float(cell[kk].mean()) for kk in cell}}
            if claims:
                s['V_ci95'] = ratio_ci(h, 'failure', sources, rng)
                s['V_clear_ci95'] = ratio_ci(h, 'clear_failure', sources, rng)
                bt = h.groupby('task').agg(c=('claim', 'sum'), v=('failure', 'sum'))
                s['V_max_task'] = float((bt.v / bt.c.where(bt.c > 0)).max())
            res['summary'][key][ru] = s
        res['by_task'][key] = {
            ru: {t: {'claims': int(x.claim.sum()), 'failures': int(x.failure.sum()),
                     'clear_failures': int(x.clear_failure.sum()), 'claim_rate': float(x.claim.mean())}
                 for t, x in h.groupby('task')} for ru, h in g.groupby('rule')}
    sp = json.loads((LOCAL / 'splits.json').read_text(encoding='utf-8'))
    res['test_sizes'] = {t: {'n_test': sp[t]['repeats'][0]['n_test'],
                             'test_endpoint_counts_min': [min(r_['test_endpoint_counts'][e] for r_ in sp[t]['repeats'])
                                                          for e in (0, 1)],
                             'cal_endpoint_counts_median': [float(np.median([r_['cal_endpoint_counts'][e]
                                                                             for r_ in sp[t]['repeats']])) for e in (0, 1)]}
                         for t in TASKS}
    (OUTDIR / 'fixedcal_results.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8', newline='\n')
    for key, v in res['summary'].items():
        print('==', key)
        for ru in ('R1', 'R3', 'R7', 'R10', 'R11', 'NP'):
            s = v[ru]
            print(f"{ru:4s} claims {s['claims']:4d}/{s['decisions']} ({s['claim_rate']:.2f})  V {s['V'] if s['V'] is None else round(s['V'], 4)}"
                  f"  clear {s['V_clear'] if s['V_clear'] is None else round(s['V_clear'], 4)}  qwk {s['qwk']:.3f}"
                  f"  rmin {s['r_min']:.3f}  fa {s['fa_mean']:.3f}  f1 {s['f1_mean']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['split', 'freeze', 'verify', 'fit', 'analyze'])
    ap.add_argument('--y1')
    ap.add_argument('--m5')
    ap.add_argument('--workers', type=int, default=14)
    a = ap.parse_args()
    if a.action == 'split':
        split()
    elif a.action == 'freeze':
        freeze()
    elif a.action == 'verify':
        print('FIXEDCAL_FREEZE sha256', verify())
    elif a.action == 'fit':
        fit(a.y1, a.m5, a.workers)
    else:
        analyze()


if __name__ == '__main__':
    main()
