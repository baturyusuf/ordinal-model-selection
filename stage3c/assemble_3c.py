"""Assembly of the Stage 3C blocks into runs/<task>/ (replaces `run_3c.py assemble`; deviation 1 of
DEVIATIONS_3C.md).

The fitted blocks store the inner out-of-fold probabilities in single precision, as the original
stage-5 runner did. The original metric function (`y1.metrics.score`) requires every probability row
to sum to one within 1e-9, which single-precision rows do not always meet, so the frozen
`run_3c.py assemble` stopped before writing any run. This script repeats that assembly and only
renormalizes each inner row in double precision before the objective-based scores of the original
runner are computed. Argmax decisions, and therefore rules R1-R11, are unchanged by the
renormalization. The frozen files are verified first and are not modified.

Usage: python assemble_3c.py --y1 <y1 dir> --m5 <validation_m5 dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_3c as RC  # noqa: E402


def assemble(S):
    sha = RC.verify(S)
    RC.RUNS.mkdir(parents=True, exist_ok=True)
    cands = S.run.grid()
    CFG = RC.CFG
    for name in RC.eligible():
        out = RC.RUNS / name
        if (out / 'run.json').exists():
            continue
        x, y, g = RC.D.load(name, RC.TABLES)
        k = len(RC.D.DICT[RC.D.base_name(name)]['raw'])
        assignments = json.loads((RC.TABLES / f'{name}_splits.json').read_text(encoding='utf-8'))
        R, n, nf = len(assignments), len(y), CFG['outer_folds']
        allp = {c['id']: np.full((R, n, k), np.nan) for c in cands}
        inner = {c['id']: np.full((R, nf, n, k), np.nan, dtype=np.float32) for c in cands}
        sel = {f'{fam}__{o}': np.full((R, n, k), np.nan) for fam in CFG['families'] for o in CFG['objectives']}
        schedule, max_dev = [], 0.0
        for r, a in enumerate(assignments):
            for fold, b in enumerate(a['blocks']):
                tr, te = np.array(b['train']), np.array(b['test'])
                z = np.load(RC.BLOCKS / f'{name}__r{r}__f{fold}.npz')
                metrics = []
                for c in cands:
                    ip = z['inner__' + c['id']]
                    inner[c['id']][r, fold, tr] = ip
                    p64 = ip.astype(float)
                    s = p64.sum(axis=1, keepdims=True)
                    max_dev = max(max_dev, float(np.abs(s - 1).max()))
                    metrics.append(S.score(y[tr], p64 / s, k))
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
        RC.save(out / 'schedule.json', schedule)
        RC.save(out / 'run.json', {'status': 'COMPLETE', 'task': name, 'candidates': cands, 'freeze_sha256': sha,
                                   'versions': RC.versions(), 'assembled_by': 'assemble_3c.py',
                                   'max_inner_row_sum_deviation': max_dev})
        print('assembled', name, 'max row-sum deviation', f'{max_dev:.2e}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--y1', required=True)
    ap.add_argument('--m5', required=True)
    a = ap.parse_args()
    assemble(RC.Study(a.y1, a.m5))


if __name__ == '__main__':
    main()
