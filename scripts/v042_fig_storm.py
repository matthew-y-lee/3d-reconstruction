"""v042 figure: do the chr21 structures of the 4-chromosome and full networks recover the STORM imaging data?

Reads output/v042_storm_chr21_per_cell.tsv, _summary.tsv and .npz (v042_storm_chr21.py).
    python v042_fig_storm.py [out.png]
Panels: a) median imaged distance map vs the median structure maps (rank-scaled); b) per-cell matched score, paper
protocol (lines join one cell; dashed = paper median 0.56); c) all (structure, matched imaged cell) Spearman values
pooled, for the three matching variants; d, e) bulk K562 Hi-C Accuracy (global) and (measured subset), as the
paper; f) separation-corrected agreement with the imaged median; g) network structure vs ADMM structure in the region
(seed floor = ADMM rerun with another seed); h) one cell: its best-matched imaged cell and its structures.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/output/v042_fig_storm_chr21.png'
TAGS = ['admm', 'net4', 'netfull', 'netval21', 'admm_seed2', 'admm_pipeline', 'published', 'genomic']
LAB = {'admm': 'ADMM-150', 'net4': 'Net 4-chrom', 'netfull': 'Net full', 'netval21': 'Net chr21\nheld out', 'admm_seed2': 'ADMM seed 2',
       'admm_pipeline': 'Pipeline run', 'published': 'Published', 'genomic': 'Genomic\ndistance'}
COL = {'admm': '#4a4a4a', 'net4': '#1f77b4', 'netfull': '#d62728', 'netval21': '#2ca02c', 'admm_seed2': '#9a9a9a',
       'admm_pipeline': '#8c6d31', 'published': '#9467bd', 'genomic': '#c7c7c7'}
VAR = {'paper': 'own input, all pairs\n(primary)', 'paper_obs': 'own input,\nobserved pairs', 'pair': 'partner-pair\ninput (v005)'}

rows = [l.rstrip('\n').split('\t') for l in open(f'{ROOT}/output/v042_storm_chr21_per_cell.tsv')]
hdr, rows = rows[0], rows[1:]
T = {}
for r in rows:
    T.setdefault(r[0], {})[int(r[1])] = {h: float(x) for h, x in zip(hdr[3:], r[3:])}
Z = np.load(f'{ROOT}/output/v042_storm_chr21.npz')
summ = {}
for l in open(f'{ROOT}/output/v042_storm_chr21_summary.tsv'):
    if l.startswith('#') or l.startswith('structure'):
        continue
    f = l.rstrip('\n').split('\t')
    summ[(f[0], f[1])] = f


def get(t, m, cells):
    return np.array([T.get(t, {}).get(c, {}).get(m, np.nan) for c in cells])


def rankmap(d):
    r = np.full(d.shape, np.nan)
    ok = np.isfinite(d)
    r[ok] = rankdata(d[ok]) / ok.sum()
    return squareform(np.nan_to_num(r, nan=np.nan), checks=False)


cells_p = sorted(int(k.split('_')[-1]) for k in Z.files if k.startswith('match_paper_') and
                 not k.startswith('match_paper_obs'))
fig = plt.figure(figsize=(18, 18.5))
gs = fig.add_gridspec(4, 4, height_ratios=[1, 1.05, 1.05, 1], hspace=0.5, wspace=0.32)

# a) median maps
for i, (key, name) in enumerate([('storm_med', f'STORM median\n({int(Z["n_storm"])} imaged cells)'),
                                 ('ens_admm', 'ADMM-150\n(median of 19 structures)'),
                                 ('ens_net4', 'Net 4-chrom'), ('ens_netfull', 'Net full')]):
    ax = fig.add_subplot(gs[0, i])
    if key in Z.files:
        ax.imshow(rankmap(Z[key]), cmap='RdYlBu', vmin=0, vmax=1, extent=[29.37, 31.32, 31.32, 29.37])
    t = key.replace('ens_', '')
    extra = ''
    if (t, 'ensemble_median_rho') in summ:
        extra = (f'\nvs STORM: ρ {float(summ[(t, "ensemble_median_rho")][3]):.2f}, separation-corrected '
                 f'{float(summ[(t, "ensemble_median_rho_resid")][3]):.2f}')
    ax.set_title(name + extra, fontsize=9)
    ax.set_xlabel('chr21 (Mb, hg19)', fontsize=8); ax.tick_params(labelsize=7)
    if i == 0:
        ax.set_ylabel('a   distance rank (blue = far)', fontsize=9)

# b) per-cell matched score, primary variant
ax = fig.add_subplot(gs[1, :2])
show = ['admm', 'net4', 'netfull', 'netval21', 'admm_seed2', 'admm_pipeline', 'published', 'genomic']
M = np.array([get(t, 'storm_matched_paper', cells_p) for t in show])
for j, c in enumerate(cells_p):
    ax.plot(range(len(show)), M[:, j], color='#bbbbbb', lw=0.7, zorder=1)
for i, t in enumerate(show):
    ax.scatter(np.full(len(cells_p), i), M[i], color=COL[t], s=28, zorder=2, edgecolor='k', lw=0.3)
    ax.text(i, np.nanmax(M) + 0.02, f'{np.nanmedian(M[i]):.2f}', ha='center', fontsize=8)
ax.set_ylim(np.nanmin(M) - 0.03, np.nanmax(M) + 0.07)
ax.axhline(0.56, ls='--', color='k', lw=0.8); ax.text(len(show) - 0.5, 0.565, 'paper median 0.56', fontsize=7, ha='right')
ax.set_xticks(range(len(show))); ax.set_xticklabels([LAB[t] for t in show], fontsize=8)
ax.set_ylabel('mean Spearman with the 20\nmatched STORM cells', fontsize=9)
ax.set_title(f'b  STORM, paper protocol: {len(cells_p)} snHi-C cells x 20 matched imaged cells (medians above)',
             fontsize=9, loc='left')

# c) pooled pairs, three variants
ax = fig.add_subplot(gs[1, 2:])
show_c = ['admm', 'net4', 'netfull', 'netval21', 'admm_seed2', 'published', 'genomic']
w = 0.26
for k, v in enumerate(VAR):
    for i, t in enumerate(show_c):
        pr = np.concatenate([Z[f] for f in Z.files if f.startswith(f'pairs_{t}_{v}_')] or [np.array([])])
        pr = pr[np.isfinite(pr)]
        if not len(pr):
            continue
        x = i + (k - 1) * w
        vp = ax.violinplot(pr, positions=[x], widths=w * 0.9, showmedians=True, showextrema=False)
        for b in vp['bodies']:
            b.set_facecolor(COL[t]); b.set_alpha([0.85, 0.55, 0.3][k]); b.set_edgecolor('k'); b.set_linewidth(0.3)
        vp['cmedians'].set_color('k')
ax.axhline(0.56, ls='--', color='k', lw=0.8)
ax.set_xticks(range(len(show_c))); ax.set_xticklabels([LAB[t] for t in show_c], fontsize=8)
ax.set_ylabel('Spearman, structure vs matched STORM cell', fontsize=9)
from matplotlib.patches import Patch
ax.legend([Patch(facecolor='#777777', alpha=a) for a in (0.85, 0.55, 0.3)], list(VAR.values()), fontsize=7,
          loc='lower left', title='matching', title_fontsize=7, ncol=3)
ax.set_title('c  All (structure, matched cell) pairs; three matching variants', fontsize=9, loc='left')

def strip(ax, metric, show_, ttl, ylab, cells=range(1, 20), ref=None):
    for i, t in enumerate(show_):
        v = get(t, metric, list(cells))
        ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, color=COL[t], s=14, edgecolor='k', lw=0.2)
        ax.plot([i - 0.28, i + 0.28], [np.nanmedian(v)] * 2, color='k')
        ax.text(i, np.nanmax(v) + 0.01, f'{np.nanmedian(v):.3f}', ha='center', fontsize=7)
    if ref is not None:
        ax.axhline(ref, color='k', lw=0.5)
    ax.set_xticks(range(len(show_))); ax.set_xticklabels([LAB[t] for t in show_], fontsize=7, rotation=35)
    ax.set_ylabel(ylab, fontsize=8); ax.set_title(ttl, fontsize=9, loc='left')


show_b = ['admm', 'net4', 'netfull', 'netval21', 'admm_seed2', 'admm_pipeline', 'published', 'genomic']
strip(fig.add_subplot(gs[2, 0]), 'acc_global', show_b, 'd  Bulk Hi-C, Accuracy (global)', 'Spearman, 3D distance vs\nbulk K562 Hi-C distance')
measured_cells = [c for c in range(1, 20) if np.isfinite(T['admm'].get(c, {}).get('acc_measured', np.nan))]
strip(fig.add_subplot(gs[2, 1]), 'acc_measured', show_b[:-1],
      f'e  Bulk Hi-C, Accuracy (measured subset), {len(measured_cells)} cells', 'Spearman on pairs observed\nin the cell\'s input',
      cells=measured_cells)
strip(fig.add_subplot(gs[2, 2]), 'pop_rho_resid', ['admm', 'net4', 'netfull', 'netval21', 'admm_seed2', 'published'],
      'f  STORM median, separation removed', 'Spearman vs STORM median,\nseparation removed', ref=0)
strip(fig.add_subplot(gs[2, 3]), 'vs_admm', ['net4', 'netfull', 'netval21', 'admm_seed2'],
      'g  Structure vs its ADMM target (region)', 'Spearman with the\nADMM-150 structure')

# h) example cell
cbest = max(cells_p, key=lambda c: Z['raw_in'][c - 1].sum())
sub = gs[3, :].subgridspec(1, 5, wspace=0.08)
for k, (key, name) in enumerate([('storm', 'best-matched STORM cell'), ('admm', 'ADMM-150'), ('net4', 'Net 4-chrom'),
                                 ('netfull', 'Net full'), ('netval21', 'Net chr21 held out')]):
    ax = fig.add_subplot(sub[0, k])
    if key == 'storm':
        d = Z['storm_best_d'][cbest - 1]
    elif f'cell_{key}_{cbest}' in Z.files:
        d = Z[f'cell_{key}_{cbest}']
    else:
        ax.axis('off'); continue
    ax.imshow(rankmap(d), cmap='RdYlBu', vmin=0, vmax=1)
    ttl = name
    if key != 'storm':
        ttl += f'\nmatched {T[key][cbest]["storm_matched_paper"]:.2f}'
    ax.set_title(ttl, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    if k == 0:
        ax.set_ylabel(f'h  structure Cell_{cbest}\n(input {int(Z["raw_in"][cbest - 1].sum())} contacts in region)', fontsize=8)

fig.subplots_adjust(top=0.925, bottom=0.06)
fig.text(0.5, 0.035, 'Structure Cell_4 is degenerate in every method (its input, raw Cell_12, has 8 chr21 contacts; '
         'shared 300 kb backbone): the near-zero points in d.', ha='center', fontsize=8)
fig.suptitle('K562 chr21:29.37-31.32 Mb (hg19): 30 kb Tensor-FLAMINGO structures vs Bintu et al. 2018 STORM '
             'traces.\nchr21 is a training chromosome of the 4-chrom and full networks; held out from the green one.', fontsize=11, y=0.97)
fig.savefig(OUT, dpi=150, bbox_inches='tight')
print('wrote', OUT)
