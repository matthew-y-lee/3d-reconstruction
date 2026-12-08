"""v032: one figure comparing every surrogate architecture tried for K562 Tensor-FLAMINGO with the baselines and the
best model, on the three evaluation settings used along the way. Every number is read from a saved table.

    python v032_k562_architecture_lineage.py <inputs dir> <out.png> [<out.tsv>]

(a) 300 kb chr21, 5 held-out-cell folds, validation AUROC (contact enrichment, top 10 % of observed/expected), the
    scorer of src/train_single_tensor.py; v019 re-scored the unrolled network and ADMM with the same code.
    Step model (src/train_step_model.py): fold 0 only, chained rollout to iteration 150, same AUROC definition.
(b) 30 kb chr21, held-out cells (folds 0-2), 128-bin window protocol of v004_train_30kb.py (v019_30kb_protocol.tsv).
(c) 30 kb, chromosome split: validation chr20 (open) and test chr22 (filled), near-pair Spearman of slog on
    unobserved pairs vs each chromosome's final ADMM tensor (v008 metric), mean over cells.
Inputs (in <inputs dir>): single_tensor_es_best_summary.csv, single_tensor_variants_summary.csv,
single_tensor_variants_raw_input_summary.csv, step_model_low_fold0_gated_pstart05_eval.json,
v019_fig2_architecture_comparison.tsv, v019_30kb_protocol.tsv, v008_multichrom_summary.tsv,
v009_4chrom_history.json, v012_cv_summary.tsv, v025_k562_full_summary.tsv
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BLUE, AQUA, ORANGE, PURPLE = '#257de0', '#1baf9c', '#f47230', '#8a5cd6'
GREY, INK, INK2, GRID = '#8c8c8c', '#191919', '#666666', '#e6e6e6'
I, OUT = sys.argv[1], sys.argv[2]
TSV = sys.argv[3] if len(sys.argv) > 3 else os.path.splitext(OUT)[0] + '.tsv'


def rows(name, delim=None):
    p = os.path.join(I, name)
    lines = [l for l in open(p) if not l.startswith('#')]
    return list(csv.DictReader(lines, delimiter=delim or ('\t' if name.endswith('.tsv') else ',')))


table = []   # (panel, family, label, metric, value, sd, note)

# ---------- (a) 300 kb chr21 ----------
es = rows('single_tensor_es_best_summary.csv')
v19 = {r['model']: r for r in rows('v019_fig2_architecture_comparison.tsv')}
var = {r['variant']: r for r in rows('single_tensor_variants_summary.csv')}
raw = {r['variant']: r for r in rows('single_tensor_variants_raw_input_summary.csv')}
step = json.load(open(os.path.join(I, 'step_model_low_fold0_gated_pstart05_eval.json')))
A = []   # (label, family, auroc, sd)
for r in es:
    if r['group'] == 'raw input only':
        A.append((f'transformer{"" if r["variant"] == "transformer" else " " + r["variant"]}', 'transformer',
                  float(r['val_auroc']), float(r['val_auroc_sd'])))
A.append(('learned ADMM step model, chained to it. 150 (fold 0)', 'step', step['rollout']['150']['auroc'], 0))
u = v19['unrolled ADMM network (10 layers)']
A.append(('unrolled ADMM network, 10 layers (best)', 'unrolled', float(u['val_auroc']), float(u['val_auroc_sd'])))
A2 = []
for g, n in (('from ADMM iterate X_5', 5), ('from ADMM iterate X_10', 10), ('from ADMM iterate X_37', 37)):
    best = max((r for r in es if r['group'] == g), key=lambda r: float(r['val_auroc']))
    A2.append((f'transformer started from ADMM X_{n} (best variant)', 'transformer_x', float(best['val_auroc']),
               float(best['val_auroc_sd'])))
B_ = [('raw input, no completion', var['baseline:input']['val_auroc']),
      ('pseudobulk of raw input', var['baseline:pseudobulk_input']['val_auroc']),
      ('per-distance linear fit of raw input', raw['baseline:linear_raw']['val_auroc']),
      ('mean of training cells\' ADMM maps', var['baseline:train_cell_mean']['val_auroc']),
      ('ADMM stopped at 10 iterations', v19['ADMM stopped at 10 iterations']['val_auroc']),
      ('ADMM stopped at 25 iterations', v19['ADMM stopped at 25 iterations']['val_auroc'])]
B_ = [(l, 'baseline', float(v), 0) for l, v in B_]

# ---------- (b) 30 kb chr21, window protocol ----------
p30 = rows('v019_30kb_protocol.tsv')
Bm = []
for m, lab, fam in (('windowed_transformer', 'windowed transformer (+ pooled input + 300 kb context)', 'transformer'),
                    ('unrolled_10_layers', 'unrolled ADMM network, 10 layers', 'unrolled'),
                    ('admm_10it', 'ADMM stopped at 10 iterations', 'baseline'),
                    ('admm_22it', 'ADMM stopped at 22 iterations', 'baseline'),
                    ('admm_25it', 'ADMM stopped at 25 iterations', 'baseline')):
    v = [r for r in p30 if r['method'] == m and r['group'] == 'val']
    Bm.append((lab, fam, np.mean([float(r['auroc']) for r in v]), np.mean([float(r['spearman_unobs']) for r in v])))

# ---------- (c) 30 kb chromosome split ----------
s8 = {(r['split'], r['chrom']): r for r in rows('v008_multichrom_summary.tsv') if r['method'].startswith('network')}
h4 = json.load(open(os.path.join(I, 'v009_4chrom_history.json')))
L4 = h4['layers'][h4['K_star'] - 1]
cv = {r['row']: r for r in rows('v012_cv_summary.tsv')}
fu = {(r['model'].split('_')[0], r['split']): r for r in rows('v025_k562_full_summary.tsv')}
C = [  # label, val chr20 near, test chr22 near, test AUROC near or nan, family
    ('3 chromosomes (chr18, 19, 21), local', float(s8[('val', 'chr20')]['spearman_unobs_near']),
     float(s8[('test', 'chr22')]['spearman_unobs_near']), np.nan, 'unrolled'),
    ('4 chromosomes (chr17, 18, 19, 21), cluster', L4['val_chr20'][0], L4['test_chr22'][0], np.nan, 'unrolled'),
    ('4-fold CV (chr18-21), fold mean\n(open = mean of the 4 val chromosomes)', float(cv['cv_mean']['near']), float(cv['fold_mean']['near']),
     float(cv['fold_mean']['auroc_near']), 'unrolled'),
    ('final model, chr18-21, 9 layers (v012 package)', np.nan, float(cv['final_all4_K9']['near']),
     float(cv['final_all4_K9']['auroc_near']), 'unrolled'),
    ('full dataset, 20 chromosomes (chr1-19, 21)', float(fu[('full', 'val')]['near']),
     float(fu[('full', 'test')]['near']), float(fu[('full', 'test')]['auroc_near']), 'unrolled'),
    ('ADMM stopped at 10 iterations', np.nan, float(cv['admm_10it']['near']), float(cv['admm_10it']['auroc_near']),
     'baseline'),
    ('ADMM stopped at 22 iterations', np.nan, float(cv['admm_22it']['near']), float(cv['admm_22it']['auroc_near']),
     'baseline'),
]
COL = {'transformer': BLUE, 'transformer_x': '#9dc8f7', 'step': PURPLE, 'unrolled': ORANGE, 'baseline': GREY}

fig = plt.figure(figsize=(16, 11.5), dpi=150)
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.5, wspace=0.62)


def style(ax, title):
    ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.set_title(title, color=INK, fontsize=10, loc='left')


# (a)
ax = fig.add_subplot(gs[0, :])
items = A + [None] + A2 + [None] + B_
y = np.arange(len(items))[::-1]
for yy, it in zip(y, items):
    if it is None:
        ax.axhline(yy, color=GRID, lw=0.8); continue
    lab, fam, v, sd = it
    ax.barh(yy, v - 0.4, left=0.4, height=0.62, color=COL[fam], edgecolor='white', lw=1)
    if sd:
        ax.errorbar(v, yy, xerr=sd, color=INK, lw=0.8, capsize=2)
    ax.text(v + (sd or 0) + 0.004, yy, f'{v:.3f}', va='center', fontsize=7.5, color=INK2)
    table.append(('a', fam, lab, 'val AUROC', v, sd, '300 kb chr21, held-out cells'))
ax.set_yticks([yy for yy, it in zip(y, items) if it]); ax.set_yticklabels([it[0] for it in items if it], fontsize=8)
for t in ax.get_yticklabels():
    if t.get_text() in ('transformer', 'unrolled ADMM network, 10 layers (best)'):
        t.set_fontweight('bold')
ax.set_xlim(0.4, 1.03); ax.set_xlabel('validation AUROC (held-out cells, mean ± sd over 5 folds)', color=INK2, fontsize=8)
style(ax, '(a) 300 kb chr21: every architecture on the same folds, windows and scorer')
yb = [yy for yy, it in zip(y, items) if it is None]
ax.text(1.028, (y[0] + yb[0]) / 2, 'raw input only\n(no ADMM at inference)', ha='right', va='center', fontsize=7.5, color=INK2)
ax.text(1.028, (yb[0] + yb[1]) / 2, 'needs ADMM iterations\nbefore the network', ha='right', va='center', fontsize=7.5, color=INK2)
ax.text(1.028, (yb[1] + y[-1]) / 2, 'baselines', ha='right', va='center', fontsize=7.5, color=INK2)
hs = [Patch(color=COL[f], label=l) for f, l in (
    ('transformer', 'axial transformer surrogate (bold = baseline architecture)'),
    ('transformer_x', 'transformer that starts from an ADMM iterate'),
    ('step', 'learned multi-iteration ADMM step'), ('unrolled', 'unrolled (deep-unfolded) ADMM network (bold = best)'),
    ('baseline', 'non-learned baseline'))]
ax.legend(handles=hs, frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.45, -0.09), ncol=3)

# (b)
ax = fig.add_subplot(gs[1, 0])
y = np.arange(len(Bm))[::-1]
for yy, (lab, fam, au, sp) in zip(y, Bm):
    ax.barh(yy + 0.18, au, height=0.34, color=COL[fam], edgecolor='white')
    ax.barh(yy - 0.18, sp, height=0.34, color=COL[fam], alpha=0.45, edgecolor='white', hatch='///')
    ax.text(au + 0.01, yy + 0.18, f'{au:.3f}', va='center', fontsize=7.5, color=INK2)
    ax.text(max(sp, 0) + 0.01, yy - 0.18, f'{sp:.3f}', va='center', fontsize=7.5, color=INK2)
    table.append(('b', fam, lab, 'val AUROC', au, 0, '30 kb chr21, folds 0-2, window protocol'))
    table.append(('b', fam, lab, 'val Spearman unobserved', sp, 0, '30 kb chr21, folds 0-2, window protocol'))
ax.set_yticks(y); ax.set_yticklabels([b[0] for b in Bm], fontsize=8); ax.set_xlim(0, 1.12)
ax.legend(handles=[Patch(color=GREY, label='AUROC'), Patch(facecolor=GREY, alpha=0.45, hatch='///', label='Spearman, unobserved')],
          frameon=False, fontsize=7.5, loc='upper right')
ax.set_xlabel('held-out cells, mean over folds 0-2', color=INK2, fontsize=8)
style(ax, '(b) 30 kb chr21: windowed transformer vs unrolled network')

# (c)
ax = fig.add_subplot(gs[1, 1])
y = np.arange(len(C))[::-1]
for yy, (lab, va, te, au, fam) in zip(y, C):
    if np.isfinite(va):
        ax.plot(va, yy, 'o', mfc='white', mec=COL[fam], mew=2, ms=8)
    ax.plot(te, yy, 'o', color=COL[fam], ms=8, mec='white', mew=1)
    ax.text(te, yy - 0.38, f'{te:.3f}', ha='center', fontsize=7, color=INK2)
    if np.isfinite(va):
        ax.text(va, yy + 0.25, f'{va:.3f}', ha='center', fontsize=7, color=INK2)
    table.append(('c', fam, lab, 'test chr22 near Spearman', te, 0, f'val chr20 {va:.4f}; test AUROC near {au:.4f}'))
ax.axvline(C[-1][2], color=GREY, lw=1, ls='--'); ax.axvline(C[-2][2], color=GREY, lw=1, ls=':')
ax.set_yticks(y); ax.set_yticklabels([c[0] for c in C], fontsize=8); ax.set_xlim(0.5, 0.97)
ax.plot([], [], 'o', mfc='white', mec=INK2, mew=2, label='validation chr20'); ax.plot([], [], 'o', color=INK2, label='test chr22')
ax.legend(frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(0, -0.1), ncol=2)
ax.set_xlabel('near-pair Spearman vs final ADMM (unobserved, |i−j| < 128 bins)', color=INK2, fontsize=8)
style(ax, '(c) 30 kb, held-out chromosomes: unrolled network by training set')

fig.suptitle('K562 Tensor-FLAMINGO surrogates: every architecture tried, against baselines and the best model',
             x=0.01, ha='left', color=INK, fontsize=12)
fig.savefig(OUT, bbox_inches='tight'); plt.close(fig)
with open(TSV, 'w') as fh:
    fh.write('panel\tfamily\tmodel\tmetric\tvalue\tsd\tnote\n')
    for r in table:
        fh.write('\t'.join([r[0], r[1], r[2], r[3], f'{r[4]:.4f}', f'{r[5]:.4f}', r[6]]) + '\n')
print('wrote', OUT, TSV)
