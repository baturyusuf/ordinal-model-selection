"""Figure: the floor rules on the development data (stored stage-5 predictions, primary tasks) and on
the nine confirmatory sources. (a) Share of claims whose outer test fold missed the floor; (b) mean
smaller endpoint recall; (c) share of decisions with a claim.

Usage: python make_figure_confirm.py <novelty/out dir> <stage3c/out dir> <manuscript dir>
Needs pandas and matplotlib.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NOV, OUT3C, MS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
dev = json.loads((NOV / 'shift_dev_3a.json').read_text(encoding='utf-8'))['primary']['rules']
con = json.loads((OUT3C / 'results_3c.json').read_text(encoding='utf-8'))['rules_full']
rules = [('R3_floor_maxmin', 'floor'), ('R7_cert_grp', 'certified\nfloor'), ('R9_ECS', 'certified\nfloor, aug.'),
         ('R11_shift_plugin', 'plug-in\nshift'), ('R10_shift_cert', 'certified\nshift')]
x = np.arange(len(rules))
wd = 0.38
colors = {'dev': '#9aa5b1', 'con': '#1f4e79'}
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
for i, (key, lab) in enumerate((('V', 'claims that failed on new data'), ('r_min', 'mean smaller endpoint recall'),
                                ('claim_rate', 'decisions with a claim'))):
    dv = [dev[r]['V'] if key == 'V' else dev[r]['r_min'] if key == 'r_min' else dev[r]['claim_rate'] for r, _ in rules]
    cv = [con[r]['V'] if key == 'V' else con[r]['r_min_mean'] if key == 'r_min' else con[r]['claim_rate'] for r, _ in rules]
    b1 = ax[i].bar(x - wd / 2, dv, wd, color=colors['dev'], label='development (stage-5 tasks)')
    b2 = ax[i].bar(x + wd / 2, cv, wd, color=colors['con'], label='confirmation (nine new sources)')
    for bars, vals in ((b1, dv), (b2, cv)):
        for bar, v in zip(bars, vals):
            txt = f'{100 * v:.0f}' if key != 'r_min' else f'{v:.2f}'
            if key == 'V':
                txt = f'{100 * v:.1f}'
            ax[i].annotate(txt, (bar.get_x() + bar.get_width() / 2, v), textcoords='offset points', xytext=(0, 2),
                           ha='center', fontsize=6.5)
    if key == 'V':
        ax[i].axhline(0.10, color='#b5523b', lw=1, ls='--')
        ax[i].annotate(r'$\delta=0.10$', (len(rules) - 0.5, 0.10), textcoords='offset points', xytext=(0, 3),
                       ha='right', fontsize=7, color='#b5523b')
        ax[i].set_yticks([0, 0.05, 0.10, 0.15])
        ax[i].set_yticklabels(['0%', '5%', '10%', '15%'])
    if key == 'r_min':
        q_dev, q_con = dev['R1_qwk']['r_min'], con['R1_qwk']['r_min_mean']
        ax[i].axhline(q_dev, color=colors['dev'], lw=0.8, ls=':')
        ax[i].axhline(q_con, color=colors['con'], lw=0.8, ls=':')
        ax[i].annotate('QWK selection', (-0.55, q_con), textcoords='offset points', xytext=(0, -8),
                       ha='left', fontsize=6.5, color=colors['con'])
        ax[i].annotate('QWK selection', (-0.55, q_dev), textcoords='offset points', xytext=(0, 2),
                       ha='left', fontsize=6.5, color='0.45')
    if key == 'claim_rate':
        ax[i].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax[i].set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax[i].set_xticks(x)
    ax[i].set_xticklabels([l for _, l in rules], fontsize=7)
    ax[i].set_title(f'({"abc"[i]}) {lab}', fontsize=9, loc='left')
    ax[i].spines[['top', 'right']].set_visible(False)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.5, loc='lower center', ncol=2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(MS / 'figures' / 'fig9_confirm.pdf')
fig.savefig(OUT3C / 'fig9_confirm.png', dpi=150)
print('ok')
