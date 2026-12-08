"""Population of the fixed-calibration analysis (FIXED_CALIBRATION.md): the nine stage-6 sources prepared
with the stage-6 loaders but without the row cap, and one randomly chosen case per group.

Needs pandas and pyreadstat. No model is fitted. Writes local/fixedcal/tables/<task>.csv (not part of the
repository) and novelty/out/fixedcal_population.json (counts and hashes only).

Usage: python fixedcal_build.py
"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'stage3c'))
import data_3c as D  # noqa: E402

RAW = REPO / 'local' / 'stage3c' / 'raw'
OUT = REPO / 'local' / 'fixedcal' / 'tables'
SEED = 20261211
NO_CAP = 10 ** 12
TASKS = ['stats19_sev', 'acs_eng', 'meps_mh', 'ces_econ', 'so_jobsat', 'afro_econ', 'nhamcs_triage', 'nsch_health',
         'recs_hardship']
BUILDERS = {'stats19_sev': D.build_stats19, 'acs_eng': D.build_acs, 'meps_mh': D.build_meps, 'ces_econ': D.build_ces,
            'so_jobsat': D.build_so, 'afro_econ': D.build_afro, 'nhamcs_triage': D.build_nhamcs,
            'recs_hardship': D.build_recs}


def one_per_group(f, i):
    """One case per group, drawn uniformly within the group."""
    rng = np.random.default_rng([SEED, i])
    order = rng.permutation(len(f))
    _, first = np.unique(f['group'].to_numpy(dtype=str)[order], return_index=True)
    return f.iloc[np.sort(order[first])].reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {}
    for i, name in enumerate(TASKS):
        if name == 'nsch_health':
            f, info = D.build_nsch(RAW, NO_CAP, 'K2Q01_D')        # the stage-6 target
        else:
            f, info = BUILDERS[name](RAW, NO_CAP)
        p = one_per_group(f, i)
        dest = OUT / f'{name}.csv'
        p.to_csv(dest, index=False, lineterminator='\n')
        raw = D.DICT[name]['raw']
        rec[name] = {'rows_labelled': int(info['rows_labelled']), 'groups': int(f.group.nunique()),
                     'rows_one_per_group': int(len(p)),
                     'class_counts': [int((p.target == v).sum()) for v in raw],
                     'table_sha256': hashlib.sha256(dest.read_bytes()).hexdigest()}
        print(name, rec[name], flush=True)
    (HERE / 'out' / 'fixedcal_population.json').write_text(
        json.dumps({'seed': SEED, 'tasks': rec}, indent=1) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
