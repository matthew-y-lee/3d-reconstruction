"""v024: show the R6 ATAC LSI embedding used for the v023 metapixels (out/v023_r6_metapixels/metapixels.tsv: 1,501 QC
pixels, 30 LSI components of v021 30 kb Tn5 insertions, variant lsi_rc = barcode row/column means removed).

Panels: LSI1 vs LSI2 and LSI2 vs LSI3 coloured by Allen class; tissue map by class; tissue map with LSI1-3 as RGB
(rank-scaled); IT-ET Glut metapixels on the tissue; 15-NN class agreement in the full 30-component cosine space
per class vs chance (= the class's share of pixels).

    python v024_plot_lsi_embedding.py metapixels.tsv out.png
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

INK, INK2, GRID = '#1f2328', '#59636e', '#d0d7de'
PAL = ['#4269d0', '#efb118', '#ff725c', '#6cc5b0', '#3ca951', '#ff8ab7', '#a463f2']


def main(path, out):
    d = pd.read_csv(path, sep='\t')
    L = d[[f'LSI{i}' for i in range(1, 31)]].to_numpy()
    U = L / np.linalg.norm(L, axis=1, keepdims=True)
    classes = d.cls.value_counts().index.tolist()
    col = dict(zip(classes, PAL))
    c = d.cls.map(col).to_numpy()
    S = U @ U.T; np.fill_diagonal(S, -np.inf)
    nb = np.argsort(-S, axis=1)[:, :15]
    agree = (d.cls.to_numpy()[nb] == d.cls.to_numpy()[:, None]).mean(1)
    share = d.cls.map(d.cls.value_counts(normalize=True)).to_numpy()

    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.2))
    for a, (i, j) in zip(ax[0, :2], ((1, 2), (2, 3))):
        a.scatter(d[f'LSI{i}'], d[f'LSI{j}'], c=c, s=5, lw=0, alpha=0.8)
        a.set_xlabel(f'LSI{i}'); a.set_ylabel(f'LSI{j}')
    ax[0, 0].set_title('LSI components 1 vs 2, coloured by Allen class', color=INK, loc='left')
    ax[0, 1].set_title('LSI components 2 vs 3', color=INK, loc='left')
    for k in classes:
        ax[0, 0].scatter([], [], c=col[k], s=20, label=f'{k} ({(d.cls == k).sum()})')
    ax[0, 0].legend(frameon=False, fontsize=7, loc='best', handletextpad=0.2)

    def tissue(a, colors, title):
        a.scatter(d.array_col, -d.array_row, c=colors, s=9, marker='s', lw=0)
        a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        a.set_title(title, color=INK, loc='left')

    tissue(ax[0, 2], c, 'Tissue: Allen class (QC pixels)')
    rgb = np.stack([(rankdata(d[f'LSI{i}']) - 1) / (len(d) - 1) for i in (1, 2, 3)], 1)
    tissue(ax[1, 0], rgb, 'Tissue: LSI1-3 as red/green/blue (ranks)')
    m = d.cls == 'IT-ET Glut'
    tab = plt.get_cmap('tab20', 20)
    ax[1, 1].scatter(d.array_col, -d.array_row, c='#eaeef2', s=9, marker='s', lw=0)
    ax[1, 1].scatter(d.array_col[m], -d.array_row[m], c=[tab(s % 20) for s in d.slice[m]], s=9, marker='s', lw=0)
    ax[1, 1].set_aspect('equal'); ax[1, 1].set_xticks([]); ax[1, 1].set_yticks([])
    for s in ax[1, 1].spines.values():
        s.set_visible(False)
    ax[1, 1].set_title(f'IT-ET Glut metapixels ({d.slice[m].nunique()}), colour = metapixel', color=INK, loc='left')

    g = pd.DataFrame({'cls': d.cls, 'agree': agree, 'share': share}).groupby('cls').mean().loc[classes]
    y = np.arange(len(classes))
    ax[1, 2].barh(y + 0.2, g.agree, height=0.38, color=[col[k] for k in classes], label='15-NN same class')
    ax[1, 2].barh(y - 0.2, g.share, height=0.38, color=GRID, label='chance (class share)')
    ax[1, 2].set_yticks(y, classes); ax[1, 2].invert_yaxis()
    ax[1, 2].set_xlabel('fraction of 15 nearest neighbours (cosine, 30 LSI comps)')
    ax[1, 2].set_title(f'15-NN same class: {agree.mean():.2f} (chance {share.mean():.2f})', color=INK, loc='left')
    ax[1, 2].legend(frameon=False, fontsize=7, loc='lower right')
    fig.suptitle('R6 ATAC LSI embedding used for the v023 metapixels (1,501 QC pixels, lsi_rc, 30 components)',
                 color=INK, x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f'15-NN class agreement {agree.mean():.4f}, chance {share.mean():.4f}')
    print(g.round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:3])
