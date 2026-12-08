"""v035 Figure 1: chr22 (held-out test chromosome) 30 kb Tensor-FLAMINGO structures from the network tensor vs from
ADMM-150, best and worst case: highest and lowest network-vs-ADMM Spearman of pairwise distances among the
reconstructed cells (or given as arguments).
Rows: one cell each. Columns: ParaView render ADMM | ParaView render network (aligned onto ADMM, same camera) |
pairwise-distance matrix (upper ADMM, lower network) | pairwise distances network vs ADMM.
Bottom: Spearman of pairwise distances by genomic separation, network vs ADMM against the FLAMINGO seed floor
(ADMM vs ADMM with another seed, same backbone); every cell, network vs ADMM against its seed floor, coloured by the
network's near Spearman on the imputed map (v009 full model per-cell table in the review bundle).
Usage: python v035_fig1_structures.py <render dir> <out.png> [<best cell> <worst cell>]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform

R, OUT = sys.argv[1], sys.argv[2]
V = os.path.join(os.environ.get("TFL_EXT", "data"), 'v035_k562_3d')
T = [l.rstrip('\n').split('\t') for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output/v035_structure_agreement_chr22.tsv'))
     if not l.startswith('#')]
H, T = T[0], T[1:]
row = {(r[0], r[1]): dict(zip(H, r)) for r in T}
_sp = {int(r[0]): float(dict(zip(H, r))['spearman_all']) for r in T if r[1] == 'net_vs_admm'}
_best, _worst = max(_sp, key=_sp.get), min(_sp, key=_sp.get)
if len(sys.argv) > 4:   # explicit cells: <best> <worst>
    _best, _worst = int(sys.argv[3]), int(sys.argv[4])
CELLS = [(_best, f'Best case: Cell {_best}'), (_worst, f'Worst case: Cell {_worst}')]
MAP = {}   # network near Spearman on the imputed map per cell (v025 table; tensor index = cell - 1)
try:
    for l in open(os.path.join(os.environ.get("TFL_EXT", "data"), 'figures_review_2026-12-07/inputs/v009_full_per_cell.tsv')):
        f = l.split('\t')
        if f[0] == 'network_K10' and f[1] == 'chr22':
            MAP[int(f[3]) + 1] = float(f[5])
except FileNotFoundError:
    pass


def crop(img, pad=10):
    m = (img[..., :3] < 0.97).any(2); ys, xs = np.nonzero(m)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


fig = plt.figure(figsize=(17, 10.6))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.62], hspace=0.38, wspace=0.5)
for i, (c, title) in enumerate(CELLS):
    m = row[(str(c), 'net_vs_admm')]; s = row[(str(c), 'admm_seed2_vs_admm')]
    for j, tag in enumerate(('admm', 'net')):
        ax = fig.add_subplot(gs[i, j]); ax.imshow(crop(plt.imread(f'{R}/Cell{c}_{tag}_bin.png'))); ax.axis('off')
        ax.set_title(('ADMM-150' if tag == 'admm' else 'Network (K*=10)') + f' tensor, Cell {c}', fontsize=11)
        if j == 0:
            ax.text(-0.05, 1.16, title, transform=ax.transAxes, fontsize=13, weight='bold')
    A, B = np.load(f'{V}/aligned/Cell{c}_admm.npy'), np.load(f'{V}/aligned/Cell{c}_net.npy')
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1); idx = np.nonzero(ok)[0]
    DA, DB = squareform(pdist(A[ok])), squareform(pdist(B[ok]))
    D = np.triu(DA, 1) + np.tril(DB, -1)
    ax = fig.add_subplot(gs[i, 2])
    ext = (idx[0] * 0.03, idx[-1] * 0.03, idx[-1] * 0.03, idx[0] * 0.03)
    im = ax.imshow(np.log10(D + 1e-3), cmap='viridis_r', vmin=-1.3, vmax=0.4, extent=ext)
    ax.set_xlabel('chr22 (Mb)'); ax.set_ylabel('chr22 (Mb)')
    ax.text(0.97, 0.06, 'lower: network', transform=ax.transAxes, ha='right', color='w', fontsize=9)
    ax.text(0.97, 0.94, 'upper: ADMM', transform=ax.transAxes, ha='right', va='top', color='k', fontsize=9)
    ax.set_title('Pairwise 3D distance (log10, unit radius)', fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax = fig.add_subplot(gs[i, 3])
    da, db = pdist(A[ok]), pdist(B[ok])
    ax.hexbin(da, db, gridsize=60, bins='log', cmap='Greys', mincnt=1)
    lim = max(da.max(), db.max()); ax.plot([0, lim], [0, lim], 'r--', lw=0.8)
    ax.set_xlabel('distance in ADMM structure'); ax.set_ylabel('distance in network structure')
    ax.set_title('All bead pairs', fontsize=10)
    ax.text(0.04, 0.96, f"Spearman {float(m['spearman_all']):.3f} (seed floor {float(s['spearman_all']):.3f})\n"
            f"RMSD {float(m['rmsd']):.3f} (seed floor {float(s['rmsd']):.3f})\n{m['common']} beads",
            transform=ax.transAxes, va='top', fontsize=9)
bands = ['0-0.3Mb', '0.3-1Mb', '1-3Mb', '3-10Mb', '10-60Mb']
ax = fig.add_subplot(gs[2, :2]); x = np.arange(len(bands)); w = 0.2
for k, (c, _) in enumerate(CELLS):
    ax.bar(x + (2 * k - 1.5) * w, [float(row[(str(c), 'net_vs_admm')][b]) for b in bands], w,
           color=['#1f77b4', '#d62728'][k], label=f'Cell {c}: network vs ADMM')
    ax.bar(x + (2 * k - 0.5) * w, [float(row[(str(c), 'admm_seed2_vs_admm')][b]) for b in bands], w,
           color=['#1f77b4', '#d62728'][k], alpha=0.35, hatch='//', label=f'Cell {c}: ADMM seed 2 vs ADMM (floor)')
ctls = [r for k_, r in row.items() if 'different' in k_[1]]
ax.plot(x, [np.mean([float(r_[b]) for r_ in ctls]) for b in bands], 'k:o', ms=3, label=f'different cells (mean of {len(ctls)})')
ax.set_xticks(x); ax.set_xticklabels([b.replace('Mb', ' Mb') for b in bands]); ax.set_ylim(0, 1)
ax.set_ylabel('Spearman, distances'); ax.set_xlabel('genomic separation')
ax.legend(fontsize=7.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.3), frameon=False); ax.set_title('Agreement by genomic separation', fontsize=10)
ax = fig.add_subplot(gs[2, 2:])
cs = sorted(_sp)
fl = {int(r[0]): float(dict(zip(H, r))['spearman_all']) for r in T if r[1] == 'admm_seed2_vs_admm'}
ctl = [float(dict(zip(H, r))['spearman_all']) for r in T if 'different' in r[1]]
xs = [fl.get(c, np.nan) for c in cs]; ys = [_sp[c] for c in cs]
sc = ax.scatter(xs, ys, c=[MAP.get(c, np.nan) for c in cs], cmap='viridis', s=40, edgecolor='k', lw=0.4)
for c, x_, y_ in zip(cs, xs, ys):
    ax.annotate(str(c), (x_, y_), xytext=(3, 2), textcoords='offset points', fontsize=7,
                weight='bold' if c in (_best, _worst) else 'normal')
lo_ = min(np.nanmin(xs), min(ys)) - 0.01; hi_ = max(np.nanmax(xs), max(ys)) + 0.005
ax.plot([lo_, hi_], [lo_, hi_], 'k--', lw=0.7); ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_)
ax.set_xlabel('ADMM seed 2 vs ADMM (FLAMINGO seed floor)'); ax.set_ylabel('network vs ADMM')
if MAP:
    plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02).set_label('network map near Spearman', fontsize=8)
ax.set_title(f'All {len(cs)} cells: Spearman of pairwise distances (different-cell control: '
             f'{np.mean(ctl):.2f} +- {np.std(ctl):.2f})', fontsize=10)
fig.suptitle('Network-predicted vs ADMM-150 3D structures of K562 chr22', fontsize=15, y=0.995)
plt.savefig(OUT, dpi=150, bbox_inches='tight')
print('wrote', OUT)
