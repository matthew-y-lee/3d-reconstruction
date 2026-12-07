"""v010: train / val (and test) curves of the v008 global network trained locally on chr18+chr19+chr21.

Reads history.json of the local v008 run and plots, per layer:
  (a) Spearman of slog on unobserved near pairs (|i-j|<128) vs final ADMM,
  (b) the same on all unobserved pairs,
  (c) training loss at the start and end of each layer's 60 steps (smooth L1 vs ADMM iterate X_{t_k}).
Val = chr20 (chooses K*); test = chr22 shown dashed for reference.
Output: output/v010_v008_train_val_curves.png
"""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

E = os.environ.get('TFL_EXT', 'data')
H = json.load(open(f'{E}/v008_multichrom_local/history.json'))
OUT = os.path.join(os.path.dirname(__file__), '..', 'output', 'v010_v008_train_val_curves.png')

L = H['layers']
k = [r['layer'] for r in L]
tk = [r['target_iter'] for r in L]
series = [  # key, label, color, style
    ('train_chr18', 'train chr18', '#257de0', '-'),
    ('train_chr19', 'train chr19', '#6a4ce2', '-'),
    ('train_chr21', 'train chr21', '#00b894', '-'),
    ('val_chr20', 'val chr20', '#f47230', '-'),
    ('test_chr22', 'test chr22', '#666666', '--'),
]
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666'})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for j, (a, ttl) in enumerate([(ax[0], 'Spearman, unobserved near pairs (|i−j|<128)'),
                              (ax[1], 'Spearman, all unobserved pairs')]):
    ends = []
    for key, lab, col, ls in series:
        y = [r[key][j] for r in L if key in r]
        a.plot(k[:len(y)], y, ls, color=col, lw=2, marker='o', ms=5,
               mec='white', mew=1.2, label=lab)
        ends.append((y[-1], k[len(y) - 1]))
    gap = 0.022 * (max(e[0] for e in ends) - min(e[0] for e in ends) + 0.6)  # spread end labels apart
    pos = []
    for v, x in sorted(ends):
        pos.append(max(v, pos[-1] + gap) if pos else v)
    for (v, x), py in zip(sorted(ends), pos):
        a.annotate(f'{v:.3f}', (x, v), xytext=(x + 0.25, py), textcoords='data', va='center', fontsize=8,
                   color='#191919')
    a.set_xlim(0.6, 10.9)
    a.set_title(ttl, fontsize=10, color='#191919', loc='left')
    a.set_xlabel('layer (eigendecomposition rounds)')
    a.set_ylabel('Spearman vs final ADMM')
    a.axvline(H['K_star'], color='#bbbbbb', lw=1)
    a.text(H['K_star'] - 0.15, a.get_ylim()[0] + 0.02, f'K* = {H["K_star"]}', ha='right', fontsize=8, color='#666666')
a = ax[2]
a.plot(k, [r['loss_first'] for r in L], '-', color='#9dc8f7', lw=2, marker='o', ms=5, mec='white', mew=1.2,
       label='first 5 steps')
a.plot(k, [r['loss_last'] for r in L], '-', color='#1b64be', lw=2, marker='o', ms=5, mec='white', mew=1.2,
       label='last 5 steps')
a.set_title('training loss per layer (smooth L1 to ADMM iterate t_k)', fontsize=10, color='#191919', loc='left')
a.set_xlabel('layer (target ADMM iteration t_k)')
a.set_xticks(k)
a.set_xticklabels([f'{i}\n({t})' for i, t in zip(k, tk)], fontsize=8)
a.set_ylabel('loss, mean over train chromosomes')
for a in ax:
    a.grid(color='#eeeeee', lw=0.8)
    a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    a.legend(frameon=False, fontsize=8)
for a in ax[:2]:
    a.set_xticks(k)
fig.suptitle('v008 global network: train chr18+chr19+chr21, val chr20, test chr22 (30 kb K562)', x=0.01,
             ha='left', fontsize=11, color='#191919')
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(os.path.abspath(OUT))
