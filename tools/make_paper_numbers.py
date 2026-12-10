"""Regenerate the numbers, tables and figures of the paper from the derived results in this repository.

No data and no model fits are needed. The generator scripts are run in the order they require and
write numbers_*.tex, tables/*.tex and figures/*.pdf into the output folder.

Usage: python tools/make_paper_numbers.py <output dir>
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'paper_numbers'
(out / 'tables').mkdir(parents=True, exist_ok=True)
(out / 'figures').mkdir(parents=True, exist_ok=True)

STEPS = [
    ['stage2/analysis/make_numbers_stage2.py', 'stage2/analysis/out', str(out / 'numbers_stage2.tex')],
    ['stage3/make_numbers_stage3.py', 'stage3', str(out)],
    ['stage3c/make_numbers_3c.py', 'stage3c/out', str(out)],
    ['stage3c/make_figure_confirm.py', 'novelty/out', 'stage3c/out', str(out)],
    ['novelty/make_numbers_novelty.py', 'novelty/out', str(out)],
    ['novelty/make_numbers_fixedcal.py', 'novelty/out', str(out)],
    ['novelty/make_numbers_npc.py', 'novelty/out', str(out)],
    ['novelty/make_numbers_rev.py', 'novelty/out', str(out)],
    ['novelty/make_numbers_dcs.py', 'novelty/out', str(out)],
]

for step in STEPS:
    print('>', 'python', ' '.join(step), flush=True)
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
print(f'Written to {out}')
