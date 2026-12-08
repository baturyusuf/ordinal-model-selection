"""Decoupled certified shift with fixed models and a separate calibration set (DECOUPLED_SHIFT.md, evaluation B).

refit    refits the candidates of fixed_calibration.py on its frozen splits (same code, seeds and split check) and
         stores per candidate the calibration probabilities and the test confusion matrices of the decoupled rule
         for every pair (b0, bK) of the grid (local/fixedcal_dcs/blocks).
verify   the refitted calibration probabilities must equal those of the original blocks (local/fixedcal/blocks).
analyze  R10, R14 and R14q (exact Clopper-Pearson bounds) from the new blocks and the Neyman-Pearson thresholds per
         endpoint from the original blocks; floors 0.2 and 1/K; calibration sizes 2500 and 1000; failures and clear
         failures as in fixed_calibration.py; predictions F1-F3 with source-bootstrap intervals.

Usage: python fixedcal_dcs.py refit --y1 DIR --m5 DIR [--workers N] | verify | analyze
"""
import os
import sys
sys.dont_write_bytecode = True
for _n in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_n] = '1'
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixed_calibration as FC  # noqa: E402
import decoupled_shift as DS  # noqa: E402
import shift_rule as SR  # noqa: E402
from compare_baselines import DELTA, select_np  # noqa: E402

DLOCAL = FC.LOCAL.parent / 'fixedcal_dcs'
DBLOCKS = DLOCAL / 'blocks'
GRID = list(DS.GRID)
_S, _DATA = None, {}


def refit_block(args):
    name, r, fam, y1, m5 = args
    out = DBLOCKS / f'{name}__r{r}__{fam}.npz'
    if out.exists():
        return name, r, fam, 'PRESENT', 0.0
    global _S
    if _S is None:
        sys.path.insert(0, str(FC.REPO / 'stage3c'))
        from run_3c import Study
        _S = Study(y1, m5)
    t0 = time.perf_counter()
    if name not in _DATA:
        _DATA[name] = FC.D.load(name, FC.TABLES)
    x, y, _ = _DATA[name]
    i = FC.TASKS.index(name)
    k = len(FC.D.DICT[name]['raw'])
    tr, ca, te, attempt = FC.draw(y, x, k, i, r)
    rec = json.loads((FC.LOCAL / 'splits.json').read_text(encoding='utf-8'))[name]['repeats'][r]
    if FC.arr_digest(tr, ca, te) != rec['sha256'] or attempt != rec['attempt']:
        raise ValueError('split differs from the frozen record')
    res = {'y_cal': y[ca], 'test_counts': np.bincount(y[te], minlength=k)}
    for c in [c for c in _S.run.grid() if c['family'] == fam]:
        p = _S.run.fit_predict(_S, c, x, y, tr, np.concatenate([ca, te]), FC.SPLIT_SEED + r, k)
        pc, pt = p[:len(ca)], p[len(ca):]
        res['cal__' + c['id']] = pc
        res['dcm__' + c['id']] = np.stack([np.stack([FC.confusion(y[te], DS.dec_pred(pt, u, v), k) for v in GRID])
                                           for u in GRID])
    DBLOCKS.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.part.npz')
    np.savez_compressed(tmp, **res)
    tmp.replace(out)
    return name, r, fam, 'DONE', time.perf_counter() - t0


def refit(y1, m5, workers):
    sha = FC.verify()
    DBLOCKS.mkdir(parents=True, exist_ok=True)
    order = sorted(FC.TASKS, key=lambda n: (n != 'so_jobsat', n))
    jobs = [(n, r, fam, y1, m5) for n in order for fam in ('fh', 'hgb', 'rf', 'po') for r in range(FC.REPEATS)]
    with ProcessPoolExecutor(max_workers=workers) as ex, open(DLOCAL / 'refit_log.jsonl', 'a', encoding='utf-8') as lf:
        futs = [ex.submit(refit_block, j) for j in jobs]
        for fu in as_completed(futs):
            try:
                res = fu.result()
            except Exception:
                res = ('?', -1, '?', 'FAILED: ' + traceback.format_exc()[-600:], 0.0)
            lf.write(json.dumps({'block': res[:3], 'status': res[3], 'seconds': res[4], 'fixedcal_freeze_sha256': sha,
                                 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
            lf.flush()
            print(*res, flush=True)


def verify_refit():
    worst, n = 0.0, 0
    for name in FC.TASKS:
        for fam in FC.FAMS:
            for r in range(FC.REPEATS):
                a = np.load(FC.BLOCKS / f'{name}__r{r}__{fam}.npz')
                b = np.load(DBLOCKS / f'{name}__r{r}__{fam}.npz')
                for key in a.files:
                    if key.startswith('cal__') or key == 'y_cal':
                        worst = max(worst, float(np.max(np.abs(a[key] - b[key]))))
                        n += 1
                    if key.startswith('cm__'):   # common shifts: the diagonal of the new matrices
                        cid = key[4:]
                        diag = np.stack([b['dcm__' + cid][g, g] for g in range(len(GRID))])
                        worst = max(worst, float(np.max(np.abs(a[key] - diag))))
                        n += 1
    print(n, 'arrays compared; largest absolute difference', worst)
    return worst


def analyze_block(name, r, fam):
    z = np.load(DBLOCKS / f'{name}__r{r}__{fam}.npz')
    zo = np.load(FC.BLOCKS / f'{name}__r{r}__{fam}.npz')
    k = len(FC.D.DICT[name]['raw'])
    ids = [f'{fam}_{h}_{w}' for h in range(4) for w in ('none', 'balanced')]
    rows = []
    for cs, size in FC.CAL_SIZES.items():
        yc = z['y_cal'][:size]
        probs = [z['cal__' + c][:size] for c in ids]
        g = np.arange(size)
        for fl, r0 in FC.floors(k).items():
            dec = {}
            j, b, flag = SR.select_shift(yc, probs, k, None, r0=r0, delta=DELTA, certified=True, cluster=False)
            gi = GRID.index(b)
            dec['R10'] = (j, b, b, z['dcm__' + ids[j]][gi, gi], flag is True)
            for ru, ref in (('R14', 'min'), ('R14q', 'qwk')):
                j, (b0, bk), flag = DS.select_dcs(yc, probs, k, g, r0=r0, delta=DELTA, cluster=False, refine=ref)
                dec[ru] = (j, b0, bk, z['dcm__' + ids[j]][GRID.index(b0), GRID.index(bk)], flag)
            j, _, _, flag = select_np(yc, probs, k, r0)
            cm = zo[FC.np_key(ids[j], fl, cs)] if flag else zo['cm__' + ids[j]][0]
            dec['NP'] = (j, None, None, cm, flag)
            for ru, (j, b0, bk, cm, flag) in dec.items():
                o = FC.cm_metrics(cm)
                claim = flag is True
                clear = claim and min(FC.ucb(o['x_low'], o['n_low']), FC.ucb(o['x_high'], o['n_high'])) < r0
                rows.append({'task': name, 'family': fam, 'repeat': r, 'cal_size': cs, 'floor': fl, 'r0': r0,
                             'rule': ru, 'candidate': ids[j], 'b0': b0, 'bk': bk, 'claim': claim,
                             'failure': bool(claim and o['r_min'] < r0), 'clear_failure': bool(clear), **o})
    return rows


def boot_diff(h, a, b, col, rng):
    """Mean over task-family cells of rule a minus rule b, with a source-bootstrap 95% interval."""
    cell = h.groupby(['task', 'family', 'rule'])[col].mean().unstack('rule')
    diff = (cell[a] - cell[b]).groupby(level='task').mean()
    nsrc = cell.groupby(level='task').size()
    src = list(diff.index)
    d, w = diff.to_numpy(), nsrc.reindex(src).to_numpy(float)
    idx = rng.integers(0, len(src), size=(FC.BOOT_N, len(src)))
    bs = (d[idx] * w[idx]).sum(1) / w[idx].sum(1)
    est = float((cell[a] - cell[b]).mean())
    return est, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def analyze():
    import pandas as pd
    from joblib import Parallel, delayed
    FC.verify()
    jobs = [(n, r, f) for n in FC.TASKS for r in range(FC.REPEATS) for f in FC.FAMS]
    parts = Parallel(n_jobs=14)(delayed(analyze_block)(*j) for j in jobs)
    d = pd.DataFrame([r for p in parts for r in p])
    d.drop(columns=[c for c in d if c.startswith(('x_', 'n_'))]).to_csv(FC.OUTDIR / 'fixedcal_dcs_decisions.csv',
                                                                         index=False)
    res = {'summary': {}, 'predictions': {}}
    for (cs, fl), h in d.groupby(['cal_size', 'floor']):
        key = f'cal{cs}__{fl}'
        res['summary'][key] = {}
        for ru, x in h.groupby('rule'):
            claims = int(x.claim.sum())
            cell = x.groupby(['task', 'family'])[['qwk', 'r_min', 'prec_mean', 'f1_mean', 'fa_mean']].mean()
            s = {'decisions': int(len(x)), 'claims': claims, 'claim_rate': float(x.claim.mean()),
                 'failures': int(x.failure.sum()), 'clear_failures': int(x.clear_failure.sum()),
                 'V': float(x.failure.sum() / claims) if claims else None,
                 'V_clear': float(x.clear_failure.sum() / claims) if claims else None,
                 **{kk: float(cell[kk].mean()) for kk in cell}}
            if claims:
                s['V_ci95'] = FC.ratio_ci(x, 'failure', FC.TASKS, np.random.default_rng(FC.BOOT_SEED))
            res['summary'][key][ru] = s
        rng = np.random.default_rng(FC.BOOT_SEED)
        res['summary'][key]['R14q_minus_R10'] = {col: boot_diff(h, 'R14q', 'R10', col, rng)
                                                for col in ('qwk', 'r_min', 'fa_mean', 'f1_mean')}
    s = res['summary']
    res['predictions'] = {
        'F1': {k_: s[k_]['R14q']['V'] for k_ in s},
        'F1_supported': all(v is not None and v <= DELTA for v in (s[k_]['R14q']['V'] for k_ in s)),
        'F2_fa_diff_cal2500_0.2': s['cal2500__0.2']['R14q_minus_R10']['fa_mean'],
        'F2_supported': s['cal2500__0.2']['R14q_minus_R10']['fa_mean'][1][1] < 0,
        'F3_qwk_diff_cal2500_0.2': s['cal2500__0.2']['R14q_minus_R10']['qwk'],
        'F3_supported': s['cal2500__0.2']['R14q_minus_R10']['qwk'][1][0] > 0,
    }
    (FC.OUTDIR / 'fixedcal_dcs_results.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8',
                                                         newline='\n')
    for key, v in s.items():
        print('==', key)
        for ru in ('R10', 'R14', 'R14q', 'NP'):
            x = v[ru]
            print(f"{ru:5s} claims {x['claim_rate']:.2f}  V {x['V'] if x['V'] is None else round(x['V'], 4)}  clear "
                  f"{x['V_clear'] if x['V_clear'] is None else round(x['V_clear'], 4)}  qwk {x['qwk']:.3f}  "
                  f"rmin {x['r_min']:.3f}  fa {x['fa_mean']:.3f}  f1 {x['f1_mean']:.3f}")
        print('R14q - R10', {c: [round(e, 4) for e in [v['R14q_minus_R10'][c][0], *v['R14q_minus_R10'][c][1]]]
                             for c in v['R14q_minus_R10']})
    print(json.dumps({k_: v for k_, v in res['predictions'].items() if not k_.startswith('F1') or k_ == 'F1_supported'}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['refit', 'verify', 'analyze'])
    ap.add_argument('--y1')
    ap.add_argument('--m5')
    ap.add_argument('--workers', type=int, default=14)
    a = ap.parse_args()
    if a.action == 'refit':
        refit(a.y1, a.m5, a.workers)
    elif a.action == 'verify':
        verify_refit()
    else:
        analyze()


if __name__ == '__main__':
    main()
