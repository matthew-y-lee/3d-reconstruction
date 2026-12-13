"""v023: R6 metapixels = groups of pixels with the same Allen class and similar chromatin accessibility.

Each metapixel becomes one slice of that class's Tensor-FLAMINGO tensor (one tensor per class), so completion
borrows only within a cell type, and slices have K562-like counts (16-32 per class) and contact density.

Steps
1. ATAC LSI of the in-tissue pixels (Signac-style) on v021 per-pixel Tn5 insertions in 30 kb bins: bins detected in
   >= --min_detect of pixels; TF-IDF (tf = count / pixel total, idf = pixels / bin total, log1p(tf idf 1e4));
   truncated SVD to 30 components. Components with |Spearman| >= 0.5 against log insertions are dropped (depth).
   Variant 'lsi_rc' also removes each component's per-barcode-row and per-barcode-column means (channel stripes,
   v016). The variant with the higher 15-NN Allen class agreement among those with max |rho depth| < 0.3 is used.
2. Pixel QC: class with >= --min_class pixels, class_score >= --min_score, not in a stripe column (array column
   where >= 50% of pixels are OPC-Oligo and the median insertions < 0.6 x the tissue median; v017 caveat).
3. Per class: K = clip(round(n / --px_per_slice), 16, 32) metapixels by balanced k-means on unit-length LSI
   vectors (cosine; exact capacity-constrained assignment, sizes floor/ceil(n / K)), seeded k-means++.
   Slice order = spectral seriation of the centroid cosine similarities (Fiedler vector), so neighbouring slices
   are similar (the t-SVD Fourier transform runs along the slice axis).

4. Tensor assignments (assignments.tsv: tensor, kind, matched_class, slice, barcode) for v023_class_tensors.py:
   - celltype: one tensor per class, slices = its metapixels;
   - pseudobulk: one tensor, slice = class (all QC pixels of the class summed), for class pseudobulk structures;
   - random_mix: --n_ctrl controls per class with the same slice count and slice sizes, pixels drawn at random
     (without replacement within a tensor) from all QC pixels of all classes, i.e. mixed cell types. Same
     coverage and tensor shape, no cell-type identity: the reference for cell-type-specific effects.

Outputs (--out): metapixels.tsv (barcode, class, slice, LSI), slices.tsv (per class x slice diagnostics),
assignments.tsv, controls.tsv, lsi_variants.tsv, summary.txt.
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr


def tfidf_lsi(X, n_comp, seed):
    X = X.tocsr().astype(np.float64)
    rs = np.asarray(X.sum(1)).ravel()
    cs = np.asarray(X.sum(0)).ravel()
    T = sp.diags(1.0 / rs) @ X @ sp.diags(X.shape[0] / cs)
    T.data = np.log1p(T.data * 1e4)
    rng = np.random.default_rng(seed)
    U, S, Vt = svds(T, k=n_comp, v0=rng.standard_normal(min(T.shape)))
    o = np.argsort(S)[::-1]
    return U[:, o] * S[o]


def remove_rc(L, row, col, n_iter=10):
    L = L.copy()
    for _ in range(n_iter):                    # two-way mean removal (alternating), per component
        for g in (row, col):
            m = pd.DataFrame(L).groupby(g).transform('mean').to_numpy()
            L -= m
    return L


def knn_agreement(E, lab, k=15):
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    S = En @ En.T
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1)[:, :k]
    return float((lab[nn] == lab[:, None]).mean())


def balanced_kmeans(E, K, seed, n_iter=60):
    n = len(E)
    rng = np.random.default_rng(seed)
    c = [rng.integers(n)]                      # k-means++ (cosine distance)
    for _ in range(1, K):
        d = np.min(1 - E @ E[c].T, axis=1).clip(0)
        c.append(rng.choice(n, p=d / d.sum()))
    C = E[c].copy()
    cap = np.full(K, n // K); cap[: n % K] += 1
    slots = np.repeat(np.arange(K), cap)
    lab = None
    for _ in range(n_iter):
        D = 1 - E @ C.T                         # (n, K)
        r, s = linear_sum_assignment(D[:, slots])
        new = np.empty(n, int); new[r] = slots[s]
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        C = np.stack([E[lab == k].mean(0) for k in range(K)])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    return lab, C


def seriate(C):
    S = np.clip(C @ C.T, 0, None)
    Lp = np.diag(S.sum(1)) - S
    w, v = np.linalg.eigh(Lp)
    return np.argsort(v[:, 1])                  # order of clusters along the Fiedler vector


def slug(c):
    return c.replace(' ', '_').replace('/', '-')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--atac', required=True, help='v021 out dir (atac_30kb.npz, pixels.tsv)')
    p.add_argument('--celltypes', required=True, help='v017 v017_r6_pixel_celltypes.tsv')
    p.add_argument('--out', required=True)
    p.add_argument('--min_detect', type=float, default=0.10)
    p.add_argument('--n_comp', type=int, default=30)
    p.add_argument('--min_class', type=int, default=80)
    p.add_argument('--min_score', type=float, default=0.30)
    p.add_argument('--px_per_slice', type=float, default=10.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_ctrl', type=int, default=3, help='random mixed-type control tensors per class')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = []

    def say(s):
        print(s, flush=True); log.append(s)

    pix = pd.read_csv(f'{a.atac}/pixels.tsv', sep='\t')
    ct = pd.read_csv(a.celltypes, sep='\t').set_index('barcode')
    X = sp.load_npz(f'{a.atac}/atac_30kb.npz').tocsc()
    assert X.shape[0] == len(pix)
    ct = ct.loc[pix.barcode]
    det = np.diff(X.indptr) / X.shape[0]
    keep_bins = det >= a.min_detect
    Xk = X[:, keep_bins].tocsr()
    ins = np.asarray(X.sum(1)).ravel()
    say(f'pixels {len(pix)}; 30 kb bins {X.shape[1]}, used {int(keep_bins.sum())} (detected in >= {a.min_detect:.0%})')

    # ---- 1. LSI variants
    L = tfidf_lsi(Xk, a.n_comp, a.seed)
    lab_all = ct['class'].fillna('').to_numpy()
    row, col = pix.array_row.to_numpy(), pix.array_col.to_numpy()
    rows = []
    variants = {}
    for name, M in (('lsi', L), ('lsi_rc', remove_rc(L, row, col))):
        rho = np.array([spearmanr(M[:, j], np.log(ins))[0] for j in range(M.shape[1])])
        use = np.abs(rho) < 0.5
        E = M[:, use]
        agree = knn_agreement(E, lab_all)
        rows.append(dict(variant=name, comps_used=int(use.sum()), dropped=','.join(str(j + 1) for j in np.flatnonzero(~use)),
                         max_abs_rho_depth_used=float(np.abs(rho[use]).max()), knn15_class_agreement=agree))
        variants[name] = E
    vt = pd.DataFrame(rows)
    vt.to_csv(f'{a.out}/lsi_variants.tsv', sep='\t', index=False, float_format='%.4f')
    say(vt.to_string(index=False))
    ok = vt[vt.max_abs_rho_depth_used < 0.3]
    best = (ok if len(ok) else vt).sort_values('knn15_class_agreement').variant.iloc[-1]
    E = variants[best]
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    say(f'LSI variant used: {best} ({E.shape[1]} components)')

    # ---- 2. QC
    med = np.median(ins)
    stripe = []
    for c, g in pd.DataFrame(dict(col=col, cls=lab_all, ins=ins)).groupby('col'):
        if (g.cls == 'OPC-Oligo').mean() >= 0.5 and g.ins.median() < 0.6 * med:
            stripe.append(int(c))
    say(f'stripe columns excluded: {stripe if stripe else "none"}')
    score = ct['class_score'].to_numpy(float)
    counts = pd.Series(lab_all).value_counts()
    classes = [c for c in counts.index if c and counts[c] >= a.min_class]
    qc = np.isin(lab_all, classes) & (score >= a.min_score) & ~np.isin(col, stripe)
    say(f'classes (>= {a.min_class} pixels before QC): {", ".join(classes)}')

    # ---- 3. metapixels per class
    out = []
    srows = []
    for cl in classes:
        ix = np.flatnonzero(qc & (lab_all == cl))
        n = len(ix)
        K = int(np.clip(round(n / a.px_per_slice), 16, 32))
        if n < 3 * 16:
            say(f'{cl}: {n} pixels after QC (< 48): skipped'); continue
        lab, C = balanced_kmeans(E[ix], K, a.seed)
        order = seriate(C)
        rank = np.empty(K, int); rank[order] = np.arange(K)
        sl = rank[lab]
        Cs = C[order]
        own = np.einsum('ij,ij->i', E[ix], Cs[sl])
        other = np.array([np.max(np.delete(E[i] @ Cs.T, s)) for i, s in zip(ix, sl)])
        # spatial compactness: mean grid distance within slices vs random slices of the same sizes
        xy = np.c_[row[ix], col[ix]].astype(float)
        def mdist(lb):
            return np.mean([np.mean(np.linalg.norm(xy[lb == k][:, None] - xy[lb == k][None], axis=-1)[np.triu_indices((lb == k).sum(), 1)])
                            for k in range(K) if (lb == k).sum() > 1])
        rng = np.random.default_rng(a.seed)
        sp_ratio = mdist(sl) / np.mean([mdist(rng.permutation(sl)) for _ in range(20)])
        for i, s in zip(ix, sl):
            out.append((pix.barcode[i], cl, int(s), int(row[i]), int(col[i]), float(score[i]), ct['subclass'].iloc[i], int(ins[i]),
                        float(ct['hic_n_fragment'].iloc[i]) if 'hic_n_fragment' in ct else np.nan))
        for s in range(K):
            m = sl == s
            sub = ct['subclass'].iloc[ix[m]].value_counts()
            srows.append(dict(cls=cl, slice=s, pixels=int(m.sum()), atac_insertions=int(ins[ix[m]].sum()),
                              geo_hic_fragments=float(ct['hic_n_fragment'].iloc[ix[m]].sum()) if 'hic_n_fragment' in ct else np.nan,
                              mean_class_score=float(score[ix[m]].mean()), top_subclass=sub.index[0],
                              top_subclass_frac=float(sub.iloc[0] / m.sum()),
                              cos_own=float(own[m].mean()), cos_next_best=float(other[m].mean())))
        say(f'{cl}: {counts[cl]} pixels -> {n} after QC -> {K} metapixels of {n // K}-{-(-n // K)}; '
            f'cosine to own centroid {own.mean():.3f} vs next best {other.mean():.3f}; '
            f'within-slice grid distance / random {sp_ratio:.2f}')
    mp = pd.DataFrame(out, columns=['barcode', 'cls', 'slice', 'array_row', 'array_col', 'class_score', 'subclass',
                                    'atac_insertions', 'geo_hic_fragments'])
    lsi = pd.DataFrame(E, columns=[f'LSI{j+1}' for j in range(E.shape[1])])
    lsi.insert(0, 'barcode', pix.barcode)
    mp = mp.merge(lsi, on='barcode')
    mp.to_csv(f'{a.out}/metapixels.tsv', sep='\t', index=False, float_format='%.5g')
    st = pd.DataFrame(srows)
    st.to_csv(f'{a.out}/slices.tsv', sep='\t', index=False, float_format='%.4g')
    say(f'pixels assigned {len(mp)} of {len(pix)}; slices {len(st)}')

    # ---- 4. tensor assignments for the builder: cell-type metapixels, class pseudobulk, random mixed-type controls
    asg = [mp[['barcode']].assign(tensor=mp.cls.map(slug), kind='celltype', matched_class=mp.cls, slice=mp.slice)]
    cls_order = list(st.cls.drop_duplicates())
    asg.append(mp[['barcode']].assign(tensor='pseudobulk', kind='pseudobulk', matched_class=mp.cls,
                                      slice=mp.cls.map({c: k for k, c in enumerate(cls_order)})))
    pool = mp.barcode.to_numpy()
    rng = np.random.default_rng(a.seed + 1)
    crow = []
    for cl in cls_order:
        sizes = st[st.cls == cl].pixels.to_numpy()
        for r in range(a.n_ctrl):
            draw = rng.choice(pool, sizes.sum(), replace=False)
            sl = np.repeat(np.arange(len(sizes)), sizes)
            asg.append(pd.DataFrame(dict(barcode=draw, tensor=f'ctrl_{slug(cl)}_r{r}', kind='random_mix',
                                         matched_class=cl, slice=sl)))
            mix = mp.set_index('barcode').loc[draw, 'cls']
            crow.append(dict(cls=cl, rep=r, pixels=int(sizes.sum()), frac_matched_class=float((mix == cl).mean()),
                             mean_classes_per_slice=float(pd.DataFrame(dict(s=sl, c=mix.to_numpy())).groupby('s').c.nunique().mean())))
    A = pd.concat(asg, ignore_index=True)[['tensor', 'kind', 'matched_class', 'slice', 'barcode']]
    A.to_csv(f'{a.out}/assignments.tsv', sep='\t', index=False)
    ct_ = pd.DataFrame(crow)
    ct_.to_csv(f'{a.out}/controls.tsv', sep='\t', index=False, float_format='%.3f')
    say(f'tensors: {A.tensor.nunique()} ({(A.drop_duplicates("tensor").kind.value_counts()).to_dict()}); '
        f'random controls: {a.n_ctrl} per class, same slice count and sizes, drawn from all {len(pool)} QC pixels; '
        f'mean distinct classes per control slice {ct_.mean_classes_per_slice.mean():.2f}')
    open(f'{a.out}/summary.txt', 'w').write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
