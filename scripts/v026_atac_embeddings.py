"""v026: published scATAC denoising / embedding methods on the R6 Spatial-ATAC-Hi-C pixels, scored on how well they
separate cell types, and metapixel groups for Tensor-FLAMINGO from the best one (replacing the v023 LSI groups).

Why: the v023 LSI (30 kb bins, TF-IDF + SVD) barely separates classes (v024: 15-NN class agreement 0.33 vs chance 0.20).

Embeddings (all on the 1,966 in-tissue pixels; scored on the 1,501 v023 QC pixels):
  lsi_v023     v023 baseline (out/v023_r6_metapixels/metapixels.tsv, lsi_rc), QC pixels only
  snapatac2    SnapATAC2 2.6.4 (Zhang et al. 2024 Nat Methods): 500 bp tile matrix, select_features, spectral embedding
               (cosine, matrix-free), the package's standard clustering embedding
  scopen       scOpen 1.0.1 (Li et al. 2021 Nat Commun): binarised selected tiles, TF-IDF, regularised NMF (30
               components, alpha 1); embedding = cell factors H (the package's dimension-reduced output)
  magic        MAGIC 3.0.0 (van Dijk et al. 2018; used for scATAC smoothing in ArchR): diffusion (t = 3, knn 15) of the
               scOpen-imputed accessibility (W H) restricted to the 5,000 most variable tiles, then PCA 30
  gas_pca      gene-activity scores (v014 GAS: promoter + gene body), log-normalise, 2,000 HVG, PCA 30. CIRCULAR for class
               agreement: the Allen labels were projected from these scores (v015/v017)
  snap_spatial snapatac2 embedding averaged with its 8 grid neighbours (spatial smoothing, as spatial-ATAC denoisers do).
               Uses tissue position, so spatial coherence is not a fair score for it
Each embedding is also scored after removing barcode row/column means ('_rc', v016/v023 channel stripes).

Scores (QC pixels): 15-NN Allen-class agreement (cosine) vs chance; Leiden at the resolution giving ~8 clusters: ARI vs
class, spatial coherence (fraction of 4-neighbour pixel pairs in the same cluster) vs chance (sum of squared cluster
shares); depth confound (max |Spearman| of components vs log insertions); stripe confound (max over components of the
fraction of variance explained by barcode-column means).

Each embedding is also scored with its depth-correlated components (|Spearman| >= 0.5 vs log insertions) dropped
('_nodepth'). Groups: the '_nodepth' embedding with remaining depth |rho| < 0.3 and the highest 15-NN class agreement
among those not using gene activity or position is used (row/column removal is not used for groups: R6 regions run along barcode rows/columns, so it also
removes real regional signal) to rebuild metapixels exactly as v023 (same classes, pixels and slice counts; balanced
k-means on unit vectors, spectral seriation; v023_metapixels.py functions). Controls: random groups of the SAME class
with the same sizes (3 per class): the test of ATAC beyond the class label, missing from v023 (whose controls mix classes).

Outputs (--out): embeddings.npz, scores.tsv, leiden.tsv, summary.txt, v026_r6_atac_embeddings.png,
assignments.tsv (v023 format: tensor, kind, matched_class, slice, barcode; kinds celltype_v026, sameclass_random).

    python v026_atac_embeddings.py --frag_h5ad atac_fragments.h5ad --gas_dir out/v014_r6/matrices/gas \
        --pixels v017_r6_pixel_celltypes.tsv --v023 out/v023_r6_metapixels --scripts DIR --out DIR [--threads 16]
"""
import argparse
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

INK, INK2, GRID = '#1f2328', '#59636e', '#d0d7de'
PAL = ['#4269d0', '#efb118', '#ff725c', '#6cc5b0', '#3ca951', '#ff8ab7', '#a463f2', '#97bbf5', '#9c6b4e', '#9498a0']


def unit(E):
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def remove_rc(E, row, col, n_iter=10):
    E = E.copy()
    for _ in range(n_iter):
        for g in (row, col):
            E -= pd.DataFrame(E).groupby(g).transform('mean').to_numpy()
    return E


def knn_agree(E, lab, k=15):
    U = unit(E); S = U @ U.T; np.fill_diagonal(S, -np.inf)
    nb = np.argsort(-S, axis=1)[:, :k]
    return float((lab[nb] == lab[:, None]).mean())


def leiden(E, target=8, seed=0):
    import scanpy as sc
    import anndata as ad
    a = ad.AnnData(np.zeros((len(E), 1)), obsm={'E': unit(E)})
    sc.pp.neighbors(a, use_rep='E', n_neighbors=15, metric='cosine', random_state=seed)
    best = None
    for r in np.round(np.arange(0.05, 2.01, 0.05), 2):
        sc.tl.leiden(a, resolution=r, random_state=seed, flavor='igraph', n_iterations=2, directed=False)
        n = a.obs.leiden.nunique()
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (a.obs.leiden.to_numpy().astype(int), n, r)
        if n > target + 3:
            break
    return best


def coherence(lab, row, col):
    pos = {(r, c): i for i, (r, c) in enumerate(zip(row, col))}
    same = tot = 0
    for (r, c), i in pos.items():
        for dr, dc in ((0, 1), (1, 0)):
            j = pos.get((r + dr, c + dc))
            if j is not None:
                tot += 1; same += lab[i] == lab[j]
    share = pd.Series(lab).value_counts(normalize=True).to_numpy()
    return same / max(tot, 1), float((share ** 2).sum())


def confounds(E, depth, col):
    rho = max(abs(spearmanr(E[:, k], depth)[0]) for k in range(E.shape[1]))
    eta = 0.0
    for k in range(E.shape[1]):
        v = E[:, k]; m = pd.Series(v).groupby(col).transform('mean').to_numpy()
        eta = max(eta, float(((m - v.mean()) ** 2).sum() / max(((v - v.mean()) ** 2).sum(), 1e-12)))
    return rho, eta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frag_h5ad', required=True)
    p.add_argument('--gas_dir', required=True)
    p.add_argument('--pixels', required=True)
    p.add_argument('--v023', required=True)
    p.add_argument('--scripts', required=True, help='Tensor-FLAMINGO/scripts (for v023_metapixels functions)')
    p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--n_features', type=int, default=100000)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import snapatac2 as snap
    log = open(f'{a.out}/v026_log.txt', 'w')

    def say(*x):
        s = ' '.join(str(y) for y in x); print(s, flush=True); log.write(s + '\n'); log.flush()

    pix = pd.read_csv(a.pixels, sep='\t')
    pix = pix[pix.in_tissue == 1].reset_index(drop=True)
    mp = pd.read_csv(f'{a.v023}/metapixels.tsv', sep='\t')
    qc = pix.barcode.isin(mp.barcode).to_numpy()
    say(f'in-tissue pixels {len(pix)}, v023 QC pixels {qc.sum()}')

    # ---- SnapATAC2 tiles + spectral (read into memory: the v014 file is not modified)
    t0 = time.time()
    keep = [f'{b}-1' for b in pix.barcode]
    d = snap.read(a.frag_h5ad, backed=None)
    names = pd.Series(np.arange(d.n_obs), index=list(d.obs_names))
    d = d[names[keep].to_numpy()].copy()
    assert list(d.obs_names) == keep
    snap.pp.add_tile_matrix(d, bin_size=500, n_jobs=a.threads)
    snap.pp.select_features(d, n_features=a.n_features, n_jobs=a.threads)
    snap.tl.spectral(d, features='selected', n_comps=30, random_state=a.seed)
    E = {'snapatac2': np.asarray(d.obsm['X_spectral'])}
    say(f'snapatac2: tiles {d.n_vars}, selected {int(d.var.selected.sum())}, spectral {E["snapatac2"].shape} '
        f'{time.time() - t0:.0f}s')
    Xsel = sp.csr_matrix(d.X[:, np.flatnonzero(d.var.selected.to_numpy())])

    # ---- scOpen on binarised selected tiles (features x cells, as the package expects)
    t0 = time.time()
    from scopen.Main import tf_idf_transform, run_nmf
    B = Xsel.copy(); B.data[:] = 1
    tfidf = tf_idf_transform(sp.csr_matrix(B.T))
    W, H, err = run_nmf((tfidf, 30, 1.0, 200, 0, 42, 'nndsvd'))
    E['scopen'] = np.asarray(H).T
    say(f'scopen: NMF 30 on {B.shape[1]} tiles x {B.shape[0]} pixels, error {err:.4g}, {time.time() - t0:.0f}s')

    # ---- MAGIC on scOpen-imputed accessibility of the most variable tiles
    t0 = time.time()
    import magic
    imp = (np.asarray(W) @ np.asarray(H)).T                      # pixels x tiles (imputed)
    var = imp.var(0); top = np.argsort(-var)[:5000]
    Xm = magic.MAGIC(t=3, knn=15, random_state=a.seed, n_jobs=a.threads, verbose=0).fit_transform(imp[:, top])
    Xm = np.asarray(Xm); Xm = Xm - Xm.mean(0)
    U, s, _ = np.linalg.svd(Xm, full_matrices=False)
    E['magic'] = U[:, :30] * s[:30]
    say(f'magic: {time.time() - t0:.0f}s')
    del imp, W

    # ---- gene activity PCA (circular for class agreement)
    import scanpy as sc
    import anndata as ad
    G = scipy.io.mmread(f'{a.gas_dir}/matrix.mtx.gz').tocsr()
    gbc = [l.strip() for l in open(f'{a.gas_dir}/barcodes.tsv')]
    if G.shape[0] != len(gbc):
        G = G.T.tocsr()
    gi = pd.Series(np.arange(len(gbc)), index=gbc)
    g = ad.AnnData(G[gi[pix.barcode].to_numpy()].astype(np.float32))
    sc.pp.normalize_total(g, target_sum=1e4); sc.pp.log1p(g)
    sc.pp.highly_variable_genes(g, n_top_genes=2000); g = g[:, g.var.highly_variable].copy()
    sc.pp.scale(g, max_value=10); sc.tl.pca(g, n_comps=30, random_state=a.seed)
    E['gas_pca'] = g.obsm['X_pca']

    # ---- spatial smoothing (8 grid neighbours) of snapatac2
    pos = {(r, c): i for i, (r, c) in enumerate(zip(pix.array_row, pix.array_col))}
    Es = E['snapatac2'].copy()
    for i, (r, c) in enumerate(zip(pix.array_row, pix.array_col)):
        nb = [pos[(r + dr, c + dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (r + dr, c + dc) in pos]
        Es[i] = E['snapatac2'][nb].mean(0)
    E['snap_spatial'] = Es
    np.savez_compressed(f'{a.out}/embeddings.npz', barcode=pix.barcode.to_numpy(), **E)

    # ---- scores on QC pixels
    lab = pix['class'].to_numpy()[qc]
    row, col = pix.array_row.to_numpy()[qc], pix.array_col.to_numpy()[qc]
    depth = np.log(pix.atac_n_fragment.to_numpy()[qc])
    base = mp.set_index('barcode').loc[pix.barcode[qc], [f'LSI{i}' for i in range(1, 31)]].to_numpy()
    cands = {'lsi_v023': base}
    for k, v in E.items():
        cands[k] = v[qc]; cands[k + '_rc'] = remove_rc(v[qc], row, col)
        rh = np.array([abs(spearmanr(v[qc][:, j], depth)[0]) for j in range(v.shape[1])])
        if (rh >= 0.5).any() and (rh < 0.5).sum() >= 5:
            cands[k + '_nodepth'] = v[qc][:, rh < 0.5]          # drop depth components only (as v023's 'lsi')
    chance = float((pd.Series(lab).value_counts(normalize=True) ** 2).sum())
    rows, lei = [], {}
    for k, v in cands.items():
        ag = knn_agree(v, lab)
        cl, n, r = leiden(v, seed=a.seed)
        coh, cch = coherence(cl, row, col)
        rho, eta = confounds(v, depth, col)
        rows.append(dict(embedding=k, knn15_class=ag, chance=chance, leiden_clusters=n, resolution=r,
                         ari_vs_class=adjusted_rand_score(lab, cl), spatial_coherence=coh, coherence_chance=cch,
                         max_rho_depth=rho, max_eta2_column=eta,
                         uses=('gene activity (circular)' if k.startswith('gas') else
                               'position' if k.startswith('snap_spatial') else '')))
        lei[k] = cl
        say(f'{k:18s} knn15 {ag:.3f} (chance {chance:.3f}) leiden {n} ARI {rows[-1]["ari_vs_class"]:.3f} '
            f'coherence {coh:.3f} (chance {cch:.3f}) depth rho {rho:.2f} column eta2 {eta:.2f}')
    S = pd.DataFrame(rows)
    S.to_csv(f'{a.out}/scores.tsv', sep='\t', index=False, float_format='%.4f')
    pd.DataFrame(lei, index=pix.barcode[qc]).to_csv(f'{a.out}/leiden.tsv', sep='\t')

    # pick: depth components dropped (not row/column removal, which also removes real regional signal where tissue
    # regions run along barcode rows/columns), no gene activity / position, highest 15-NN class agreement
    ok = S[(S.uses == '') & S.embedding.str.endswith('_nodepth') & (S.max_rho_depth < 0.3)]
    pick = ok.sort_values('knn15_class', ascending=False).embedding.iloc[0]
    say(f'picked for metapixels: {pick} (depth components dropped, remaining depth |rho| < 0.3; highest 15-NN class agreement without gene activity / position)')

    # ---- figure
    import umap
    show = ['lsi_v023', 'snapatac2', 'scopen', 'magic', 'gas_pca', 'snap_spatial']
    best_var = {s: (s + '_nodepth' if s + '_nodepth' in cands else s) for s in show}
    classes = pd.Series(lab).value_counts().index.tolist(); col_of = dict(zip(classes, PAL))
    plt.rcParams.update({'font.size': 7, 'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(3, len(show), figsize=(3.1 * len(show), 9.3))
    for j, s in enumerate(show):
        k = best_var[s]; v = cands[k]; r_ = S.set_index('embedding').loc[k]
        Y = umap.UMAP(n_neighbors=15, metric='cosine', random_state=a.seed).fit_transform(unit(v))
        ax[0, j].scatter(Y[:, 0], Y[:, 1], c=[col_of[c] for c in lab], s=3, lw=0)
        ax[0, j].set_xticks([]); ax[0, j].set_yticks([])
        ax[0, j].set_title(f'{k}\nkNN class {r_.knn15_class:.2f} (chance {chance:.2f})', color=INK, loc='left')
        cl = lei[k]; cc = plt.get_cmap('tab20', 20)
        ax[1, j].scatter(Y[:, 0], Y[:, 1], c=[cc(x % 20) for x in cl], s=3, lw=0)
        ax[1, j].set_xticks([]); ax[1, j].set_yticks([])
        ax[1, j].set_title(f'Leiden {r_.leiden_clusters} clusters, ARI vs class {r_.ari_vs_class:.2f}', color=INK, loc='left')
        ax[2, j].scatter(col, -row, c=[cc(x % 20) for x in cl], s=6, marker='s', lw=0)
        ax[2, j].set_aspect('equal'); ax[2, j].set_xticks([]); ax[2, j].set_yticks([])
        for sp_ in ax[2, j].spines.values():
            sp_.set_visible(False)
        ax[2, j].set_title(f'tissue, coherence {r_.spatial_coherence:.2f} (chance {r_.coherence_chance:.2f})',
                           color=INK, loc='left')
    for c in classes:
        ax[0, 0].scatter([], [], c=col_of[c], s=15, label=c)
    ax[0, 0].legend(frameon=False, fontsize=6, loc='lower left', handletextpad=0.1)
    fig.suptitle('R6 ATAC embeddings: rows = UMAP by Allen class, UMAP by Leiden cluster, Leiden on tissue '
                 '(gas_pca is circular with the labels; snap_spatial uses position)', color=INK, x=0.01, ha='left',
                 fontsize=9)
    fig.tight_layout(); fig.savefig(f'{a.out}/v026_r6_atac_embeddings.png', dpi=140)

    # ---- metapixels from the picked embedding, v023 classes/pixels/slice counts; same-class random controls
    sys.path.insert(0, a.scripts)
    from v023_metapixels import balanced_kmeans, seriate
    Epick = cands[pick]
    sl = pd.read_csv(f'{a.v023}/slices.tsv', sep='\t')
    qbc = pix.barcode[qc].to_numpy()
    rng = np.random.default_rng(a.seed)
    out_rows = []
    for c, gq in mp.groupby('cls'):
        K = int((sl.cls == c).sum())
        ix = np.flatnonzero(np.isin(qbc, gq.barcode.to_numpy()))
        labk, C = balanced_kmeans(unit(Epick[ix]), K, a.seed)
        order = seriate(C); rank = {o: r for r, o in enumerate(order)}
        tname = c.replace(' ', '_').replace('/', '_')
        for b, l in zip(qbc[ix], labk):
            out_rows.append((f'{tname}_v026', 'celltype_v026', c, rank[l], b))
        sizes = np.bincount(labk, minlength=K)
        for rep in range(3):
            perm = rng.permutation(qbc[ix]); s0 = 0
            for k, n in enumerate(sizes):
                for b in perm[s0:s0 + n]:
                    out_rows.append((f'{tname}_sameclass_rand{rep}', 'sameclass_random', c, k, b))
                s0 += n
    A = pd.DataFrame(out_rows, columns=['tensor', 'kind', 'matched_class', 'slice', 'barcode'])
    A.to_csv(f'{a.out}/assignments.tsv', sep='\t', index=False)
    old = mp.set_index('barcode').slice
    agree = []
    for c, g_ in A[A.kind == 'celltype_v026'].groupby('matched_class'):
        agree.append(f'{c}: ARI v026 vs v023 metapixels {adjusted_rand_score(old.loc[g_.barcode], g_.slice):.3f}')
    lines = [S.round(3).to_string(index=False), '', f'picked: {pick}', *agree,
             f'assignments: {A.tensor.nunique()} tensors ({A.groupby("kind").tensor.nunique().to_dict()})']
    open(f'{a.out}/summary.txt', 'w').write('\n'.join(lines) + '\n')
    say('\n'.join(lines))


if __name__ == '__main__':
    main()
