"""v043: redraw Figure 8 of the K562 review (pre_single_tensor_population_variants) as it was drawn on 2026-12-05.

src/plot_variants.py was changed six minutes after that figure was made (its reference lines became the per-distance
linear fit), so it no longer draws what the review shows. This redraws the summary panel as it was: variants
baseline / pop_input / pop_target, reference lines = mean of the training cells' ADMM maps (train_cell_mean, averaged
over every fold history) and the pseudobulk of the raw input (raw_input_baselines.json). Checks the numbers against
the original summary.csv.
    python v043_fig8_population_variants.py OUT.png
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from plot_sweep import BASE, SERIES, TEXT, best_epoch, plt  # noqa: E402
from plot_variants import METRICS, load  # noqa: E402

E = os.environ.get('TFL_EXT', 'data')
VARIANTS = [('baseline', f'{E}/single_tensor_sweep/low_cells/d64_h4_L4'),
            ('pop_input', f'{E}/single_tensor_variants/pop_input/d64_h4_L4'),
            ('pop_target', f'{E}/single_tensor_variants/pop_target/d64_h4_L4')]


def main(out):
    V = [(n, load(p)) for n, p in VARIANTS]
    allh = [h for _, hs in V for h in hs]
    raw = json.load(open(f'{E}/single_tensor_variants/raw_input_baselines.json'))['mean']
    base = {'train_cell_mean': {m: float(np.mean([h['baselines']['train_cell_mean'][m] for h in allh])) for m, _ in METRICS},
            'pseudobulk_input': raw['pseudobulk']}
    stat = {}
    for name, hs in V:
        be = [best_epoch(h) for h in hs]
        stat[name] = {m: (np.mean([b['val'][m] for b in be]), np.std([b['val'][m] for b in be])) for m, _ in METRICS}
    ref = {r['variant']: r for r in csv.DictReader(open(f'{E}/single_tensor_variants/plots/summary.csv'))}
    for name, _ in V:
        assert abs(stat[name]['auroc'][0] - float(ref[name]['val_auroc'])) < 1e-3, name
    assert abs(base['train_cell_mean']['auroc'] - float(ref['baseline:train_cell_mean']['val_auroc'])) < 1e-3
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.5 * len(V) + 2.2), sharey=True)
    ys = np.arange(len(V))[::-1]
    for ax, (m, lab) in zip(axes, METRICS):
        mu = [stat[n][m][0] for n, _ in V]; sd = [stat[n][m][1] for n, _ in V]
        ax.errorbar(mu, ys, xerr=sd, fmt='o', color=SERIES[0], capsize=3, ms=7)
        ax.axvline(base['train_cell_mean'][m], color=BASE, ls='--', lw=1.3, label='baseline: train cell mean')
        ax.axvline(base['pseudobulk_input'][m], color=SERIES[1], ls=':', lw=1.3, label='baseline: pseudobulk input')
        ax.set_yticks(ys); ax.set_yticklabels([n for n, _ in V])
        ax.set_xlabel(lab)
    axes[2].legend(fontsize=7.5, loc='best')
    fig.suptitle("Validation metrics on held-out cells, mean ± sd over 5 folds at each fold's best epoch",
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight'); plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1])
