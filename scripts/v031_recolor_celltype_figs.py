"""v031: high-contrast redraws of the R6 cell-type figures (review PDF Figures 2, 5, 7 and the snap_spatial column of 10).

The originals used ggplot/tab20 hues for 16-18 labels at near-equal lightness. Here every map uses the 8 categorical
slots of the dataviz reference palette for the 8 largest labels and grey for the rest ("other"); the same biological
label keeps the same colour in every figure (v017 Allen classes as in output/v029_r6_tensor_groups.png, and the v015
groups mapped to their nearest class colour). Eight hues cannot all stay distinct when any two can touch on a map,
so the label figures add one small map per coloured label (identity never rests on colour alone).

Outputs (out dir):
  v031_fig2_v015_projection.png      v015 projection (16 groups -> 8 + other): tissue, pixels on the reference UMAP,
                                     one map per group (prediction score not shown; see v015 PDF)
  v031_fig5_v016_sct_vs_projection.png  GAS and GAD SCTransform clusters (unsupervised) next to the v015 projection
  v031_fig7_v017_classes.png         v017 Allen-class projection, same layout as fig2
  v031_fig10_snap_spatial.png        snap_spatial (v026): UMAP by Allen class, UMAP by Leiden, Leiden on tissue, and
                                     the Leiden x class table (fraction of each cluster's pixels per class)
The grey reference-nucleus cloud of the original UMAP panels is not redrawn (reference UMAP coordinates were not saved);
pixel positions on the reference UMAP are the saved refUMAP1/2.

    python v031_recolor_celltype_figs.py --v015 v015_r6_pixel_celltypes.tsv --v016 v016_r6_variant_clusters.tsv \
        --v017 v017_r6_pixel_celltypes.tsv --v026 out/v026_r6_atac_embeddings --out DIR
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
OTHER, BG, INK, MS = '#a6a6a6', '#ececec', '#222222', 9
V017_COL = {'IT-ET Glut': PAL[0], 'CNU-LGE GABA': PAL[1], 'OPC-Oligo': PAL[2], 'Astro-Epen': PAL[3],
            'NP-CT-L6b Glut': PAL[4], 'CNU-HYa GABA': PAL[5], 'LSX GABA': PAL[6], 'CNU-HYa Glut': PAL[7]}
V015_COL = {'L2/3 IT': PAL[0], 'STR D2': PAL[1], 'Oligo': PAL[2], 'Astrocyte': PAL[3], 'L6 CT/L6b/NP': PAL[4],
            'Other neuron': PAL[5], 'Microglia/PVM': PAL[6], 'L4/5 IT': PAL[7]}
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#cccccc', 'axes.spines.top': False,
                     'axes.spines.right': False})


def tissue(ax, bg, title):
    ax.scatter(bg.array_col, -bg.array_row, s=MS, marker='s', color=BG, lw=0)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, loc='left', color=INK)


def colours(lab, cmap):
    return np.array([cmap.get(x, OTHER) for x in lab])


def legend(ax, cmap, counts, n_other, **kw):
    for c, h in cmap.items():
        ax.scatter([], [], color=h, s=25, marker='s', label=f'{c} ({counts.get(c, 0)})')
    if n_other:
        ax.scatter([], [], color=OTHER, s=25, marker='s', label=f'other labels ({n_other})')
    ax.legend(frameon=False, fontsize=7, handletextpad=0.2, **kw)


def label_figure(t, labcol, cmap, title, out):
    """tissue map + pixels on the reference UMAP + one map per coloured label."""
    lab = t[labcol].fillna('none').to_numpy()
    cnt = pd.Series(lab).value_counts()
    n_other = int((~pd.Series(lab).isin(list(cmap))).sum())
    fig = plt.figure(figsize=(16, 11.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.35, 1, 1], hspace=0.25, wspace=0.05)
    ax = fig.add_subplot(gs[0, :2]); tissue(ax, t, 'predicted label on the tissue')
    c = colours(lab, cmap); o = c == OTHER
    ax.scatter(t.array_col[o], -t.array_row[o], s=MS, marker='s', color=OTHER, lw=0)
    ax.scatter(t.array_col[~o], -t.array_row[~o], s=MS, marker='s', c=c[~o], lw=0)
    legend(ax, cmap, cnt, n_other, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax = fig.add_subplot(gs[0, 2:])
    ok = t.refUMAP1.notna().to_numpy()
    ax.scatter(t.refUMAP1[ok & o], t.refUMAP2[ok & o], s=5, color=OTHER, lw=0)
    ax.scatter(t.refUMAP1[ok & ~o], t.refUMAP2[ok & ~o], s=5, c=c[ok & ~o], lw=0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('reference UMAP 1'); ax.set_ylabel('reference UMAP 2')
    ax.set_title('pixels on the reference UMAP (MapQuery)', loc='left', color=INK)
    for k, (name, h) in enumerate(cmap.items()):
        ax = fig.add_subplot(gs[1 + k // 4, k % 4]); tissue(ax, t, f'{name} (n={cnt.get(name, 0)})')
        m = lab == name
        ax.scatter(t.array_col[m], -t.array_row[m], s=MS, marker='s', color=h, lw=0)
    fig.suptitle(title, x=0.02, ha='left', fontsize=12, color=INK)
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close(fig)


def cluster_cmap(cl):
    order = pd.Series(cl).value_counts().index.tolist()
    return {k: (PAL[i] if i < len(PAL) else OTHER) for i, k in enumerate(order)}


def main():
    ap = argparse.ArgumentParser()
    for k in ('v015', 'v016', 'v017', 'v026', 'out'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t15 = pd.read_csv(a.v015, sep='\t'); t15 = t15[t15.in_tissue == 1]
    t17 = pd.read_csv(a.v017, sep='\t'); t17 = t17[t17.in_tissue == 1]

    label_figure(t15, 'major', V015_COL, 'Figure 2 (recoloured). v015: label transfer from BICCN snATAC slice 6, '
                 '16 groups made here (8 largest coloured)', f'{a.out}/v031_fig2_v015_projection.png')
    label_figure(t17, 'class', V017_COL, 'Figure 7 (recoloured). v017: label transfer at the Allen class level '
                 '(8 largest coloured)', f'{a.out}/v031_fig7_v017_classes.png')

    # Figure 5: SCTransform clusters (no labels used) next to the v015 projection
    v = pd.read_csv(a.v016, sep='\t')
    pos = t15.set_index('barcode')[['array_row', 'array_col']]
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.8))
    for ax, (mod, ttl) in zip(axs[:2], [('gas', 'GAS (ATAC gene activity) SCTransform clusters'),
                                         ('gad', 'GAD (Hi-C gene-associating domain) SCTransform clusters')]):
        d = v[(v.modality == mod) & (v.variant == 'sct')].set_index('barcode').join(pos, how='inner')
        cm = cluster_cmap(d.cluster.astype(str))
        tissue(ax, t15, ttl)
        ax.scatter(d.array_col, -d.array_row, s=MS, marker='s', c=colours(d.cluster.astype(str), cm), lw=0)
        legend(ax, {f'cluster {k}': h for k, h in cm.items()},
               {f'cluster {k}': n for k, n in d.cluster.astype(str).value_counts().items()}, 0,
               loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4)
    ax = axs[2]; tissue(ax, t15, 'v015 projected label (8 largest coloured)')
    lab = t15.major.fillna('none').to_numpy(); c = colours(lab, V015_COL); o = c == OTHER
    ax.scatter(t15.array_col[o], -t15.array_row[o], s=MS, marker='s', color=OTHER, lw=0)
    ax.scatter(t15.array_col[~o], -t15.array_row[~o], s=MS, marker='s', c=c[~o], lw=0)
    legend(ax, V015_COL, pd.Series(lab).value_counts(), int(o.sum()), loc='upper center', bbox_to_anchor=(0.5, 0.0),
           ncol=3)
    fig.suptitle('Figure 5 (recoloured). Unsupervised SCTransform clusters (left, middle; cluster colours are '
                 'arbitrary IDs) vs label transfer (right)', x=0.02, ha='left', fontsize=12, color=INK)
    fig.savefig(f'{a.out}/v031_fig5_v016_sct_vs_projection.png', dpi=150, bbox_inches='tight'); plt.close(fig)

    # Figure 10, snap_spatial column
    import umap
    z = np.load(f'{a.v026}/embeddings.npz', allow_pickle=True)
    emb = pd.DataFrame(z['snap_spatial'], index=z['barcode'])
    lei = pd.read_csv(f'{a.v026}/leiden.tsv', sep='\t', index_col=0)
    bc = lei.index.to_numpy()
    E = emb.loc[bc].to_numpy()
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    Y = umap.UMAP(n_neighbors=15, metric='cosine', random_state=0).fit_transform(E)  # as v026 (seed 0)
    p = t17.set_index('barcode').loc[bc]
    cls = p['class'].to_numpy(); cl = lei.snap_spatial.astype(str).to_numpy(); cm = cluster_cmap(cl)
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.15)
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(Y[:, 0], Y[:, 1], s=5, c=colours(cls, V017_COL), lw=0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title('UMAP coloured by Allen class (v017 label)', loc='left')
    legend(ax, {k: h for k, h in V017_COL.items() if k in set(cls)}, pd.Series(cls).value_counts(), 0, loc='best')
    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(Y[:, 0], Y[:, 1], s=5, c=colours(cl, cm), lw=0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title('UMAP coloured by Leiden cluster (no labels used)', loc='left')
    legend(ax, {f'L{k}': h for k, h in cm.items()}, {f'L{k}': n for k, n in pd.Series(cl).value_counts().items()}, 0,
           loc='best')
    ax = fig.add_subplot(gs[0, 2]); tissue(ax, t17, 'Leiden clusters on the tissue')
    ax.scatter(p.array_col, -p.array_row, s=MS, marker='s', c=colours(cl, cm), lw=0)
    ax = fig.add_subplot(gs[1, 0]); tissue(ax, t17, 'Allen class on the tissue (same pixels)')
    ax.scatter(p.array_col, -p.array_row, s=MS, marker='s', c=colours(cls, V017_COL), lw=0)
    ax = fig.add_subplot(gs[1, 1:])
    tab = pd.crosstab(pd.Series(cl, name='Leiden'), pd.Series(cls, name='class'), normalize='index')
    tab = tab.loc[list(cm), [k for k in V017_COL if k in tab.columns]]
    im = ax.imshow(tab.to_numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.set_yticks(range(len(tab))); ax.set_yticklabels([f'L{k} (n={int((cl == k).sum())})' for k in tab.index])
    ax.set_xticks(range(tab.shape[1])); ax.set_xticklabels(tab.columns, rotation=30, ha='right')
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v_ = tab.iat[i, j]
            ax.text(j, i, f'{v_:.2f}', ha='center', va='center', fontsize=7, color='white' if v_ > 0.55 else INK)
    ax.set_title('fraction of each Leiden cluster\'s pixels in each Allen class', loc='left')
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.suptitle('Figure 10, snap_spatial (recoloured). SnapATAC2 spectral embedding averaged over 8 grid neighbours, '
                 'Leiden clustering; 1,501 QC pixels', x=0.02, ha='left', fontsize=12, color=INK)
    fig.savefig(f'{a.out}/v031_fig10_snap_spatial.png', dpi=150, bbox_inches='tight'); plt.close(fig)
    print('done')


if __name__ == '__main__':
    main()
