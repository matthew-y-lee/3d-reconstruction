"""v040: validate R6 cell-type 3D structures (v038 Tensor-FLAMINGO on ADMM completions) against Takei et al. 2021
DNA seqFISH+ of mouse cortex (25 kb loci, 20 regions of 60 loci, one per chromosome).

reference: per Takei cell type (excitatory neurons = cluster 9, oligodendrocytes = 8, astrocytes = 5) and region, the
  median over homolog traces (finalcellID x labelID) of each locus-pair 3D distance (nm; voxel 103 nm xy, 250 nm z;
  repeated spots of one locus in one trace averaged). -> <out>/takei_reference.npz, loci.tsv
compare: R6 structure distances for the loci (each 25 kb locus -> the 30 kb bead holding its midpoint; pairs in one
  bead dropped). Each structure's distances are divided by its median (FLAMINGO units are arbitrary), then the median
  over a tensor's slices (pseudobulk: the slice of the matched class). Per region and R6 source:
    raw    Spearman(R6, Takei) over locus pairs
    obsexp Spearman after removing genomic-distance decay from both (log distance minus the mean of its genomic-
           separation bin; 12 log-spaced bins): structure beyond the polymer decay, where cell-type differences live
    dod    difference of differences: Spearman(log R6_A - log R6_B, log Takei_A - log Takei_B) for type pairs A, B;
           shared structure cancels, so > 0 means the R6 sources carry the Takei cell-type difference
  R6 sources per Takei type: cell-type metapixels, class pseudobulk (v037), same-class random pixels (3 replicates),
  random-mix pixels (3 replicates; ctrl_<class>: random pixels of mixed classes, size-matched).
  -> <out>/{per_region.tsv, specificity.tsv, dod.tsv, summary.txt, fig_*.png}

    python v040_takei_compare.py reference --takei DIR --windows TSV --out DIR
    python v040_takei_compare.py compare --flamingo out/v038_r6_flamingo --assign assignments.tsv --out DIR
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

TYPES = {'neuron': 9, 'oligo': 8, 'astro': 5}
R6 = {'neuron': ['IT-ET_Glut', 'NP-CT-L6b_Glut'], 'oligo': ['OPC-Oligo'], 'astro': ['Astro-Epen']}
VOX = np.array([103.0, 103.0, 250.0])


def reference(a):
    loci = pd.read_csv(f'{a.takei}/TableS1_25kb_loci.csv')
    loci['idx'] = loci.groupby('Chrom ID').cumcount() + 1
    loci['bin30'] = ((loci.Start + loci.End) // 2) // 30000
    w = pd.read_csv(a.windows, sep='\t').set_index('chrom')
    s8 = pd.read_csv(f'{a.takei}/TableS8_brain_DNAseqFISH_25kb_voxel_coordinates_2762cells.csv',
                     usecols=['finalcellID', 'cluster label', 'chromID', 'regionID_chrom', 'x', 'y', 'z', 'labelID'])
    s8 = s8[s8['cluster label'].isin(TYPES.values())]
    out = {}
    os.makedirs(a.out, exist_ok=True)
    for cid, L in loci.groupby('Chrom ID'):
        chrom = L.Chrom.iloc[0]; n = len(L)
        assert (L.bin30 >= w.loc[chrom, 'lo']).all() and (L.bin30 < w.loc[chrom, 'hi']).all(), chrom
        for t, cl in TYPES.items():
            d = s8[(s8.chromID == cid) & (s8['cluster label'] == cl)]
            g = d.groupby(['finalcellID', 'labelID', 'regionID_chrom'])[['x', 'y', 'z']].mean().reset_index()
            keys = g[['finalcellID', 'labelID']].drop_duplicates().reset_index(drop=True)
            keys['tr'] = np.arange(len(keys))
            g = g.merge(keys, on=['finalcellID', 'labelID'])
            P = np.full((len(keys), n, 3), np.nan)
            P[g.tr.values, g.regionID_chrom.values - 1] = g[['x', 'y', 'z']].values * VOX
            D = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1)
            out[f'{chrom}|{t}|median'] = np.nanmedian(D, 0)
            out[f'{chrom}|{t}|n'] = np.isfinite(D).sum(0)
        print(chrom, n, 'loci', {t: int(np.median(out[f'{chrom}|{t}|n'])) for t in TYPES}, flush=True)
    np.savez_compressed(f'{a.out}/takei_reference.npz', **out)
    loci.to_csv(f'{a.out}/loci.tsv', sep='\t', index=False)


def spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return np.nan
    return pd.Series(x[m]).rank().corr(pd.Series(y[m]).rank())


def decay_resid(logd, sep, edges):
    r = np.full_like(logd, np.nan)
    b = np.digitize(sep, edges)
    for k in np.unique(b):
        m = (b == k) & np.isfinite(logd)
        if m.sum() > 2:
            r[m] = logd[m] - logd[m].mean()
    return r


def struct_dist(D, k, beads):
    """median-normalised distances among `beads` (30 kb bin index within the aligned window) for one slice"""
    f = f'{D}/struct/Cell_{k}.txt'
    if not os.path.exists(f):
        return None
    s = pd.read_csv(f, sep='\t')
    xyz = np.full((int(s.frag_id.max()) + 1, 3), np.nan)
    xyz[s.frag_id.values] = s[['x', 'y', 'z']].values
    idx = beads + 1                                           # frag_id is 1-based over the aligned window
    P = np.where((idx < len(xyz))[:, None], xyz[np.minimum(idx, len(xyz) - 1)], np.nan)
    M = np.linalg.norm(P[:, None] - P[None], axis=-1)
    iu = np.triu_indices(len(beads), 1)
    return M / np.nanmedian(M[iu])


def compare(a):
    os.makedirs(a.out, exist_ok=True)
    ref = np.load(f'{a.out}/takei_reference.npz'); loci = pd.read_csv(f'{a.out}/loci.tsv', sep='\t')
    asg = pd.read_csv(a.assign, sep='\t')
    pb = asg[asg.kind == 'pseudobulk'][['matched_class', 'slice']].drop_duplicates()
    pb_slice = {r.matched_class.replace(' ', '_').replace('/', '-'): int(r.slice) for r in pb.itertuples()}

    def sources(t):
        cls = R6[t]
        s = {'celltype': [(c, None) for c in cls], 'pseudobulk': [('pseudobulk', c) for c in cls]}
        for r in range(3):
            s[f'sameclass_r{r}'] = [(f'{c}_sameclass_rand{r}', None) for c in cls]
            s[f'randmix_r{r}'] = [(f'ctrl_{c}_r{r}', None) for c in cls]
        return s

    rows, mats = [], {}
    for chrom, L in loci.groupby('Chrom'):
        n = len(L); iu = np.triu_indices(n, 1)
        mid = ((L.Start + L.End) // 2).values; sep = np.abs(mid[:, None] - mid[None])[iu]
        edges = np.logspace(np.log10(max(sep.min(), 1)), np.log10(sep.max()), 13)[1:-1]
        bins = L.bin30.values; same = (bins[:, None] == bins[None])[iu]
        tk = {t: np.log(ref[f'{chrom}|{t}|median'][iu]) for t in TYPES}
        for t in TYPES:
            for src, members in sources(t).items():
                per_member = []
                for tensor, cls in members:
                    D = f'{a.flamingo}/{tensor}/{chrom}'
                    if not os.path.exists(f'{D}/window.json'):
                        continue
                    J = json.load(open(f'{D}/window.json'))
                    beads = bins - J['aligned_lo']
                    if (beads < 0).any() or (beads >= J['aligned_hi'] - J['aligned_lo']).any():
                        raise SystemExit(f'{chrom}: Takei loci outside aligned window')
                    ks = [pb_slice[cls] + 1] if cls else range(1, J['slices'] + 1)
                    Ms = [m for m in (struct_dist(D, k, beads) for k in ks) if m is not None]
                    if len(Ms) < len(ks):
                        continue                                  # incomplete tensor-window: skip, rerun later
                    per_member.append(np.nanmedian(np.stack(Ms), 0)[iu])
                if not per_member:
                    continue
                x = np.log(np.nanmean(np.stack(per_member), 0)); x[same] = np.nan
                mats[(chrom, t, src)] = x
                y = tk[t].copy(); y[same] = np.nan
                rows.append(dict(chrom=chrom, takei_type=t, source=src, n_pairs=int(np.isfinite(x).sum()),
                                 raw=spearman(x, y),
                                 obsexp=spearman(decay_resid(x, sep, edges), decay_resid(y, sep, edges))))
        # specificity matrix (cell-type metapixels and pseudobulk): R6 class i vs Takei type j
        for src in ('celltype', 'pseudobulk'):
            for ti in TYPES:
                if (chrom, ti, src) not in mats:
                    continue
                for tj in TYPES:
                    x = mats[(chrom, ti, src)]; y = tk[tj].copy(); y[same] = np.nan
                    rows.append(dict(chrom=chrom, takei_type=tj, source=f'spec_{src}', r6_class=ti,
                                     obsexp=spearman(decay_resid(x, sep, edges), decay_resid(y, sep, edges)),
                                     raw=spearman(x, y)))
    df = pd.DataFrame(rows)
    df.to_csv(f'{a.out}/per_region.tsv', sep='\t', index=False)

    dod = []
    for chrom in loci.Chrom.unique():
        iu = np.triu_indices((loci.Chrom == chrom).sum(), 1)
        tk = {t: np.log(ref[f'{chrom}|{t}|median'][iu]) for t in TYPES}
        for A, B in (('neuron', 'oligo'), ('neuron', 'astro'), ('oligo', 'astro')):
            for src in sorted({k[2] for k in mats if k[0] == chrom}):
                if (chrom, A, src) in mats and (chrom, B, src) in mats:
                    dod.append(dict(chrom=chrom, pair=f'{A}-{B}', source=src,
                                    dod=spearman(mats[(chrom, A, src)] - mats[(chrom, B, src)], tk[A] - tk[B])))
    dod = pd.DataFrame(dod); dod.to_csv(f'{a.out}/dod.tsv', sep='\t', index=False)
    summarize(a, df, dod)


def group(src):
    return src.rsplit('_r', 1)[0] if src.startswith(('sameclass', 'randmix')) else src


def summarize(a, df, dod):
    from scipy.stats import wilcoxon
    lines = []
    m = df[~df.source.str.startswith('spec_')].copy(); m['group'] = m.source.map(group)
    g = m.groupby(['takei_type', 'group', 'chrom'])[['raw', 'obsexp']].mean().reset_index()
    tab = g.groupby(['takei_type', 'group'])[['raw', 'obsexp']].agg(['mean', 'count']).round(3)
    lines += ['Spearman R6 vs Takei per region (mean over regions; replicates averaged first)', tab.to_string(), '']
    for t in TYPES:
        p = g[g.takei_type == t].pivot(index='chrom', columns='group', values='obsexp')
        for other in ('pseudobulk', 'sameclass', 'randmix'):
            if 'celltype' in p and other in p:
                q = p[['celltype', other]].dropna()
                if len(q) >= 5:
                    d = q.celltype - q[other]
                    lines.append(f'{t}: celltype - {other} obsexp: mean {d.mean():+.3f}, {int((d > 0).sum())}/{len(d)} '
                                 f'regions higher, Wilcoxon p = {wilcoxon(d).pvalue:.3g}')
    s = df[df.source.str.startswith('spec_')]
    if len(s):
        lines += ['', 'Specificity (obsexp; rows R6 class, columns Takei type; mean over regions)']
        for src in s.source.unique():
            mat = s[s.source == src].groupby(['r6_class', 'takei_type']).obsexp.mean().unstack().round(3)
            lines += [src, mat.to_string()]
            mat.to_csv(f'{a.out}/specificity_{src}.tsv', sep='\t')
    if len(dod):
        dod = dod.copy(); dod['group'] = dod.source.map(group)
        dg = dod.groupby(['pair', 'group', 'chrom']).dod.mean().reset_index()
        lines += ['', 'Difference of differences (Spearman; mean over regions; > 0 = carries Takei cell-type difference)',
                  dg.groupby(['pair', 'group']).dod.agg(['mean', 'count']).round(3).to_string()]
        for grp in dg.group.unique():
            v = dg[dg.group == grp].groupby('chrom').dod.mean().dropna()
            if len(v) >= 5:
                lines.append(f'{grp}: mean over pairs and regions {v.mean():+.3f}, Wilcoxon vs 0 p = {wilcoxon(v).pvalue:.3g}')
    txt = '\n'.join(lines); print(txt)
    open(f'{a.out}/summary.txt', 'w').write(txt + '\n')
    figures(a, g, dod)


def figures(a, g, dod):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
    ORDER = ['celltype', 'pseudobulk', 'sameclass', 'randmix']
    COL = dict(zip(ORDER, ['#257de0', '#f47230', '#00b894', '#f2a600']))
    LAB = {'celltype': 'Cell-type metapixels (ATAC)', 'pseudobulk': 'Class pseudobulk', 'sameclass': 'Same-class random pixels',
           'randmix': 'Random mixed-class pixels'}

    def style(ax, title, ylab):
        ax.set_title(title, loc='left', fontsize=10.5, color=INK, pad=8); ax.set_ylabel(ylab, color=INK2, fontsize=9)
        ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8.5); ax.axhline(0, color=AXIS, lw=0.8)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, metric, title in ((axs[0], 'raw', 'a  Raw distances'),
                              (axs[1], 'obsexp', 'b  After removing genomic-distance decay')):
        types = list(TYPES)
        for j, grp in enumerate(ORDER):
            for i, t in enumerate(types):
                v = g[(g.takei_type == t) & (g.group == grp)][metric].dropna()
                if not len(v):
                    continue
                x = i + (j - 1.5) * 0.19
                ax.scatter(np.full(len(v), x) + np.random.default_rng(i * 10 + j).uniform(-0.04, 0.04, len(v)), v,
                           s=9, color=COL[grp], alpha=0.45, lw=0)
                ax.plot([x - 0.07, x + 0.07], [v.mean()] * 2, color=COL[grp], lw=2.5,
                        label=LAB[grp] if i == 0 else None)
        ax.set_xticks(range(len(types)), ['Excitatory neurons', 'Oligodendrocytes', 'Astrocytes'])
        style(ax, title, 'Spearman, R6 vs Takei (per region)')
    axs[1].legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper right')
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_accuracy.png', dpi=200, facecolor='white'); plt.close(fig)

    if len(dod):
        dg = dod.groupby(['pair', 'group', 'chrom']).dod.mean().reset_index()
        fig, ax = plt.subplots(figsize=(7.5, 4))
        pairs = ['neuron-oligo', 'neuron-astro', 'oligo-astro']
        for j, grp in enumerate(ORDER):
            for i, p in enumerate(pairs):
                v = dg[(dg.pair == p) & (dg.group == grp)].dod.dropna()
                if not len(v):
                    continue
                x = i + (j - 1.5) * 0.19
                ax.scatter(np.full(len(v), x) + np.random.default_rng(i * 10 + j).uniform(-0.04, 0.04, len(v)), v,
                           s=9, color=COL[grp], alpha=0.45, lw=0)
                ax.plot([x - 0.07, x + 0.07], [v.mean()] * 2, color=COL[grp], lw=2.5, label=LAB[grp] if i == 0 else None)
        ax.set_xticks(range(3), ['Neuron - oligo', 'Neuron - astro', 'Oligo - astro'])
        style(ax, 'c  Cell-type difference recovered (difference of differences)', 'Spearman of log-distance differences')
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        fig.tight_layout(); fig.savefig(f'{a.out}/fig_dod.png', dpi=200, facecolor='white'); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['reference', 'compare'])
    p.add_argument('--takei'); p.add_argument('--windows'); p.add_argument('--flamingo'); p.add_argument('--assign')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    reference(a) if a.cmd == 'reference' else compare(a)


if __name__ == '__main__':
    main()
