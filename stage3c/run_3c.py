"""Stage 3C runner (PROTOCOL_3C.md): preparation, freeze, fitting and assembly.

The candidates, preprocessing, Frank-Hall decomposition, nested grouped splits and metrics are the
original stage-5 code, imported read-only from the study folders:
  --y1   research/ordinal_selection_y1 folder that holds the y1 package and the source snapshot
  --m5   research/ordinal_selection_y1/validation_m5 folder of the stage-5 code
Writes only under local/stage3c/ of this repository and stage3c/*.json.

Actions:
  build     raw archives -> analysed tables (needs pandas and pyreadstat; no fitting)
  split     E3/E5/E8 checks, nested grouped splits, AUDIT_3C.json (no fitting)
  freeze    hash protocol, config, code, archives, tables and splits into FREEZE_3C.json
  verify    re-hash and compare with FREEZE_3C.json
  fit       fit all candidates on all blocks (parallel over task x repeat x outer fold)
  assemble  combine blocks into runs/<task>/{predictions,inner}.npz and schedule.json
"""
import os
import sys
sys.dont_write_bytecode = True
for _n in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_n] = '1'
import argparse
import hashlib
import importlib.util
import json
import platform
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LOCAL = REPO / 'local' / 'stage3c'
RAW, TABLES, RUNS, BLOCKS = LOCAL / 'raw', LOCAL / 'tables', LOCAL / 'runs', LOCAL / 'blocks'
CFG = json.loads((HERE / 'config_3c.json').read_text(encoding='utf-8'))
sys.path.insert(0, str(HERE))
import data_3c as D  # noqa: E402


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, v):
    Path(p).write_text(json.dumps(v, indent=1, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def versions():
    from importlib.metadata import version
    return {'python': platform.python_version(),
            **{n: version(n) for n in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl']}}


def all_tasks():
    return CFG['tasks'] + [t + '_n1000' for t in CFG['tasks']]


def seeds_for(name):
    return CFG['seeds']


# ------------------------------------------------------------------ build (pandas only)
def build():
    TABLES.mkdir(parents=True, exist_ok=True)
    dest = HERE / 'PREPARATION_3C.json'
    if dest.exists():
        raise ValueError('Preparation record exists; no overwrite')
    rec = {}
    for name in CFG['tasks']:
        try:
            f, info = D.build(name, RAW)
            f.to_csv(TABLES / f'{name}.csv', index=False)
            r = D.reduce(f, name, CFG['reduced_cap'])
            r.to_csv(TABLES / f'{name}_n1000.csv', index=False)
            raw = D.DICT[name]['raw']
            rec[name] = {**info, 'groups': int(f.group.nunique()),
                         'class_counts': [int((f.target == v).sum()) for v in raw],
                         'endpoint_groups': D.endpoint_groups(f, name),
                         'reduced': {'rows': int(len(r)), 'class_counts': [int((r.target == v).sum()) for v in raw],
                                     'endpoint_groups': D.endpoint_groups(r, name)},
                         'missing_share': {c: round(float(f[c].isna().mean()), 4) for c in D.columns(name)}}
        except Exception:
            rec[name] = {'status': 'BUILD_FAILED', 'reason': traceback.format_exc()[-800:]}
        print(name, {k: rec[name].get(k) for k in ('rows_labelled', 'rows_analysed', 'groups', 'class_counts',
                                                    'endpoint_groups', 'target_variable', 'status')}, flush=True)
    save(dest, {'prepared_utc': datetime.now(timezone.utc).isoformat(), 'fits': 0, 'tasks': rec})


# ------------------------------------------------------------------ study modules
def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Study:
    """The pieces of the original stage-5 code that 3C reuses unchanged."""

    def __init__(self, y1, m5):
        self.y1, self.m5 = Path(y1), Path(m5)
        sys.path.insert(0, str(self.y1))
        from y1 import source as ysource          # verifies the source snapshot by hash
        from y1 import metrics as ymetrics
        from y1 import data as ydata
        self.PO = ysource.ProportionalOddsClassifier
        self.prep = ysource.build_common_preprocessor
        self.score, self.choose = ymetrics.score, ymetrics.choose
        self.make_nested = ydata.make_nested
        self.run = _module('m5run', self.m5 / 'run.py')
        if self.run.CFG['families'] != CFG['families']:
            raise ValueError('Candidate grid differs from the stage-5 grid')

    def files(self):
        out = sorted((self.y1 / 'y1').glob('*.py')) + [self.y1 / 'SOURCE_MANIFEST.json']
        out += sorted((self.y1 / 'local' / 'source' / 'src').rglob('*.py'))
        out += [self.m5 / 'run.py', self.m5 / 'config.json']
        return out


def no_empty_feature(x, idx):
    sub = x.iloc[idx]
    empty = [c for c in x.columns if sub[c].isna().all()]
    if empty:
        raise ValueError('E8: feature without observed values in a training set: ' + ', '.join(empty))


def split(S):
    dest = HERE / 'AUDIT_3C.json'
    if dest.exists():
        raise ValueError('Audit exists; no overwrite')
    audit = {}
    for name in all_tasks():
        base = D.base_name(name)
        try:
            x, y, g = D.load(name, TABLES)
            k = len(D.DICT[base]['raw'])
            if set(y) != set(range(k)):
                raise ValueError('E3: missing class')
            class_groups = [len(np.unique(g[y == v])) for v in range(k)]
            if name == base and min(class_groups[0], class_groups[-1]) < CFG['minimum_endpoint_groups']:
                raise ValueError('E5: endpoint groups below 20')
            assignments = [S.make_nested(y, g, CFG, s) for s in seeds_for(name)]
            S.run.check_support(y, g, assignments, k)
            for a in assignments:
                for b in a['blocks']:
                    tr = np.array(b['train'])
                    no_empty_feature(x, tr)
                    for ia, _ in b['inner']:
                        no_empty_feature(x, tr[np.array(ia)])
            save(TABLES / f'{name}_splits.json', assignments)
            prev = np.bincount(y, minlength=k) / len(y)
            audit[name] = {'status': 'ELIGIBLE', 'rows': int(len(y)), 'groups': int(len(np.unique(g))), 'k': k,
                           'class_counts': np.bincount(y, minlength=k).tolist(), 'class_groups': class_groups,
                           'k_pi_endpoints': [float(k * prev[0]), float(k * prev[-1])], 'features': list(x),
                           'labels': D.DICT[base], 'table_sha256': digest(TABLES / f'{name}.csv'),
                           'splits_sha256': digest(TABLES / f'{name}_splits.json'),
                           'effective_split_seeds': [a['effective_split_seed'] for a in assignments]}
        except Exception as e:
            audit[name] = {'status': 'NOT_ELIGIBLE' if name == base else 'NOT_RUN',
                           'reason': f'{type(e).__name__}: {e}'[:600]}
        print(name, audit[name]['status'], {kk: audit[name].get(kk) for kk in ('rows', 'class_counts', 'class_groups', 'reason')},
              flush=True)
    for name in CFG['tasks']:          # a reduced task runs only if its full task is eligible
        if audit[name]['status'] != 'ELIGIBLE' and audit[name + '_n1000']['status'] == 'ELIGIBLE':
            audit[name + '_n1000'] = {'status': 'NOT_RUN', 'reason': 'full task not eligible'}
    save(dest, {'prepared_utc': datetime.now(timezone.utc).isoformat(), 'fits': 0, 'datasets': audit})


def eligible():
    a = json.loads((HERE / 'AUDIT_3C.json').read_text(encoding='utf-8'))['datasets']
    return [n for n in all_tasks() if a[n]['status'] == 'ELIGIBLE']


# ------------------------------------------------------------------ freeze
def frozen_files(S):
    files = [HERE / n for n in ('PROTOCOL_3C.md', 'config_3c.json', 'run_3c.py', 'data_3c.py', 'fetch_3c.py',
                                'analyze_3c.py', 'shift_rule.py', 'RAW_MANIFEST_3C.json', 'PREPARATION_3C.json',
                                'AUDIT_3C.json')]
    files += [REPO / 'stage3' / 'ecs.py']
    files += S.files()
    files += sorted(p for p in RAW.rglob('*') if p.is_file() and not p.name.startswith('_'))
    for name in eligible():
        files += [TABLES / f'{name}.csv', TABLES / f'{name}_splits.json']
    return sorted(set(Path(f) for f in files))


def rel(p, S):
    p = Path(p).resolve()
    for tag, base in (('repo', REPO), ('y1', S.y1), ('m5', S.m5)):
        try:
            return f'{tag}:' + p.relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            continue
    raise ValueError('Frozen file outside the known roots: ' + str(p))


def freeze(S):
    dest = HERE / 'FREEZE_3C.json'
    if dest.exists():
        raise ValueError('Freeze exists; an amendment is required to change it')
    if RUNS.exists() or BLOCKS.exists():
        raise ValueError('Outputs exist before freeze')
    files = frozen_files(S)
    save(dest, {'created_utc': datetime.now(timezone.utc).isoformat(),
                'scope': 'Stage 3C: written and frozen before any 3C model fit; registered publicly before the '
                         'first fit',
                'versions': versions(), 'files': {rel(p, S): digest(p) for p in files}})
    print('frozen', len(files), 'files')


def verify(S):
    f = json.loads((HERE / 'FREEZE_3C.json').read_text(encoding='utf-8'))
    now = {rel(p, S): digest(p) for p in frozen_files(S)}
    if now != f['files']:
        changed = [k for k in set(now) | set(f['files']) if now.get(k) != f['files'].get(k)]
        raise ValueError('Frozen files changed: ' + ', '.join(sorted(changed))[:800])
    if versions() != f['versions']:
        raise ValueError('Runtime versions changed')
    return digest(HERE / 'FREEZE_3C.json')


# ------------------------------------------------------------------ fitting (one block = task x repeat x outer fold)
_S = None


def _study(y1, m5):
    global _S
    if _S is None:
        _S = Study(y1, m5)
    return _S


def fit_block(args):
    name, r, fold, y1, m5 = args
    out = BLOCKS / f'{name}__r{r}__f{fold}.npz'
    if out.exists():
        return name, r, fold, 'PRESENT', 0, 0.0
    S = _study(y1, m5)
    t0 = time.perf_counter()
    x, y, g = D.load(name, TABLES)
    k = len(D.DICT[D.base_name(name)]['raw'])
    a = json.loads((TABLES / f'{name}_splits.json').read_text(encoding='utf-8'))[r]
    b = a['blocks'][fold]
    tr, te = np.array(b['train']), np.array(b['test'])
    seed0 = seeds_for(name)[r]
    res, fits = {}, 0
    for c in S.run.grid():
        ip = np.full((len(tr), k), np.nan)
        for i_f, (ia, ib) in enumerate(b['inner']):
            ia, ib = np.array(ia), np.array(ib)
            ip[ib] = S.run.fit_predict(S, c, x, y, tr[ia], tr[ib], seed0 + 100 * fold + i_f, k)
            fits += 1
        op = S.run.fit_predict(S, c, x, y, tr, te, seed0 + 100 * fold + 99, k)
        fits += 1
        res['inner__' + c['id']] = ip.astype(np.float32)
        res['outer__' + c['id']] = op
    tmp = out.with_suffix('.part.npz')
    np.savez_compressed(tmp, **res)
    tmp.replace(out)
    return name, r, fold, 'DONE', fits, time.perf_counter() - t0


def fit(S, y1, m5, workers, only):
    freeze_sha = verify(S)
    BLOCKS.mkdir(parents=True, exist_ok=True)
    names = [n for n in eligible() if not only or n in only]
    # large tasks and high K first so that the pool stays busy
    def cost(n):
        f = json.loads((HERE / 'AUDIT_3C.json').read_text(encoding='utf-8'))['datasets'][n]
        return -f['rows'] * (1 + f['k'] / 4)
    jobs = [(n, r, fold, y1, m5) for n in sorted(names, key=cost) for r in range(len(CFG['seeds']))
            for fold in range(CFG['outer_folds'])]
    log = LOCAL / 'fit_log.jsonl'
    with ProcessPoolExecutor(max_workers=workers) as ex, open(log, 'a', encoding='utf-8') as lf:
        futs = [ex.submit(fit_block, j) for j in jobs]
        for fu in as_completed(futs):
            try:
                res = fu.result()
            except Exception:
                res = ('?', -1, -1, 'FAILED: ' + traceback.format_exc()[-400:], 0, 0.0)
            lf.write(json.dumps({'block': res[:3], 'status': res[3], 'fits': res[4], 'seconds': res[5],
                                 'freeze_sha256': freeze_sha, 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
            lf.flush()
            print(*res, flush=True)


def assemble(S):
    verify(S)
    RUNS.mkdir(parents=True, exist_ok=True)
    cands = S.run.grid()
    for name in eligible():
        out = RUNS / name
        if (out / 'run.json').exists():
            continue
        x, y, g = D.load(name, TABLES)
        k = len(D.DICT[D.base_name(name)]['raw'])
        assignments = json.loads((TABLES / f'{name}_splits.json').read_text(encoding='utf-8'))
        R, n, nf = len(assignments), len(y), CFG['outer_folds']
        allp = {c['id']: np.full((R, n, k), np.nan) for c in cands}
        inner = {c['id']: np.full((R, nf, n, k), np.nan, dtype=np.float32) for c in cands}
        sel = {f'{fam}__{o}': np.full((R, n, k), np.nan) for fam in CFG['families'] for o in CFG['objectives']}
        schedule = []
        for r, a in enumerate(assignments):
            for fold, b in enumerate(a['blocks']):
                tr, te = np.array(b['train']), np.array(b['test'])
                z = np.load(BLOCKS / f'{name}__r{r}__f{fold}.npz')
                metrics = []
                for c in cands:
                    ip = z['inner__' + c['id']]
                    inner[c['id']][r, fold, tr] = ip
                    metrics.append(S.score(y[tr], ip.astype(float), k))
                    allp[c['id']][r, te] = z['outer__' + c['id']]
                for fam in CFG['families']:
                    ix = [i for i, c in enumerate(cands) if c['family'] == fam]
                    for o in CFG['objectives']:
                        j, fb = S.choose([metrics[i] for i in ix], o, CFG['recall_floor'], CFG['tie_tolerance'])
                        c = cands[ix[j]]
                        sel[f'{fam}__{o}'][r, te] = allp[c['id']][r, te]
                        schedule.append({'repeat': r, 'fold': fold, 'family': fam, 'objective': o,
                                         'candidate': c['id'], 'weight': c['weight'], 'fallback': bool(fb)})
        if not all(np.isfinite(v).all() for v in list(allp.values()) + list(sel.values())):
            raise ValueError('Incomplete out-of-fold predictions: ' + name)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 'predictions.npz', y=y, groups=np.asarray(g, dtype=str),
                            **{'candidate__' + kk: v for kk, v in allp.items()},
                            **{'selected__' + kk: v for kk, v in sel.items()})
        np.savez_compressed(out / 'inner.npz', **{'inner__' + kk: v for kk, v in inner.items()})
        save(out / 'schedule.json', schedule)
        save(out / 'run.json', {'status': 'COMPLETE', 'task': name, 'candidates': cands,
                                'freeze_sha256': digest(HERE / 'FREEZE_3C.json'), 'versions': versions()})
        print('assembled', name, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['build', 'split', 'freeze', 'verify', 'fit', 'assemble'])
    ap.add_argument('--y1')
    ap.add_argument('--m5')
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    if a.action == 'build':
        build()
        return
    S = Study(a.y1, a.m5)
    if a.action == 'split':
        split(S)
    elif a.action == 'freeze':
        freeze(S)
    elif a.action == 'verify':
        print('FREEZE_3C sha256', verify(S))
    elif a.action == 'fit':
        fit(S, a.y1, a.m5, a.workers, a.only)
    elif a.action == 'assemble':
        assemble(S)


if __name__ == '__main__':
    main()
