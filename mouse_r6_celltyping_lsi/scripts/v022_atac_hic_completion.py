"""v022: does same-pixel ATAC improve completion of sparse per-pixel Hi-C beyond contacts-only ADMM? Mouse brain R6
(Spatial-ATAC-Hi-C, Wang et al. 2026, mm10). Validation only on excitatory neurons (Allen IT-ET Glut + NP-CT-L6b Glut),
oligodendrocytes (OPC-Oligo) and astrocytes (Astro-Epen); all in-tissue pixels enter the completion.

Windows (100 kb bins): the 20 Takei 2021 DNA seqFISH+ 25-kb regions (cortex, Zenodo 4708112; Table S1) +- 1 Mb =
TEST windows; 20 windows of the same size elsewhere on the same chromosomes (>= 5 Mb from the region) = TUNE windows.
Hyperparameters of every method are picked by held-out-contact AUROC on TUNE windows only; TEST windows (and the
optical data) are scored once with the picked settings.

Input per window: tensor (pixels, N, N) of depth-normalised counts (cis contacts >= 1 kb; counts x mean/total per pixel,
genome-wide totals; diagonal dropped, as tflamingo's linear transformation drops it; the K562 regression part of
that transformation is not applied: its coefficients are fitted on human 30 kb data). 20% of each validation pixel's
observed bins (upper triangle, mirrored) are held out of the input.

Methods (all ADMM runs = the faithful Tensor-FLAMINGO t-SVT ADMM, scripts/v006_admm_lean.py schedule: mu0 1e-4,
rho 1.1, 150 iterations; vectorised here, checked equal to v006 Lean on random tensors, --selftest):
  observed      the masked input itself (floor)
  admm          contacts-only ADMM = current Tensor-FLAMINGO
  atac_pool     ATAC integration: each pixel's input + beta x mean input of its k nearest pixels in ATAC space
                (TF-IDF + truncated SVD (LSI) of genome-wide 100 kb ATAC insertions, component 1 dropped, cosine), then ADMM
  rand_pool     control: same pooling with k random pixels of the same Allen class (does ATAC similarity matter beyond
                cell-type pooling?)
  hic_pool      control: same pooling with neighbours from the pixels' own (masked) Hi-C, LSI the same way
  class_mean    every pixel = mean masked input of its class (no per-pixel information)
Metrics, validation pixels only:
  held-out AUROC: each held-out bin vs a never-observed bin of the same pixel at the same |i-j| (distance decay removed)
  optical (TEST windows): per class, mean completed map vs Takei median 3D distance (25-kb loci -> 100 kb bins by midpoint;
     pairwise distances per homolog trace, median over traces of the matching cluster: 9 excitatory, 8 oligodendrocytes,
     5 astrocytes); Spearman(-contact, distance) over bin pairs inside the imaged region, raw and with each diagonal
     z-scored (distance-corrected); class differences: Spearman of z-scored (neuron - oligo), (neuron - astro), (oligo -
     astro) predicted contact vs -(distance difference).

    python v022_atac_hic_completion.py --pairs P1.pairs.gz [P2 ...] --atac_dir out/v021_r6_atac_bins \
        --pixels v017_r6_pixel_celltypes.tsv --takei_dir data/takei2021_seqfish_cortex --out DIR
    python v022_atac_hic_completion.py --selftest
"""
import argparse
import gzip
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.stats import spearmanr

RES = 100_000
FLANK = 1_000_000
VAL = {'neuron': ['IT-ET Glut', 'NP-CT-L6b Glut'], 'oligo': ['OPC-Oligo'], 'astro': ['Astro-Epen']}
TAKEI = {'neuron': [9], 'oligo': [8], 'astro': [5]}
SIZES = {'chr1': 195471971, 'chr2': 182113224, 'chr3': 160039680, 'chr4': 156508116, 'chr5': 151834684,
         'chr6': 149736546, 'chr7': 145441459, 'chr8': 129401213, 'chr9': 124595110, 'chr10': 130694993,
         'chr11': 122082543, 'chr12': 120129022, 'chr13': 120421639, 'chr14': 124902244, 'chr15': 104043685,
         'chr16': 98207768, 'chr17': 94987271, 'chr18': 90702639, 'chr19': 61431566, 'chrX': 171031299}


# ----------------------------------------------------------------------------- ADMM (faithful, vectorised)

def plan(I):
    """v006 faithful_plan: own decompositions and conj copies; slices 1 and I-1 are not reconstructed."""
    h = math.ceil(I / 2)
    work = [0] + list(range(2, h + 1)) + ([h + 1] if I % 2 == 0 else [])
    eff = {}
    for i in work:
        eff[i] = (i, False)
        if i not in (0,) and not (I % 2 == 0 and i == h + 1):
            eff[I - i] = (i, True)
    return sorted(work), eff


def admm(M, iters=150, mu=1e-4, rho=1.1, max_mu=1e10):
    """Faithful t-SVT ADMM on M (I, N, N) float; omega = (M != 0) transposed, as the published code. Returns X float32."""
    I, N, _ = M.shape
    om = np.transpose(M != 0, (0, 2, 1))
    nz = tuple(torch.from_numpy(x.astype(np.int64)) for x in np.nonzero(om))
    Mo = torch.from_numpy(M[np.nonzero(om)].astype(np.float64))
    own, eff = plan(I)
    own_t = torch.tensor(own)
    src = torch.tensor([eff[j][0] for j in sorted(eff)]); dst = torch.tensor(sorted(eff))
    cj = torch.tensor([eff[j][1] for j in sorted(eff)])
    pos = {s: k for k, s in enumerate(own)}
    srci = torch.tensor([pos[int(s)] for s in src])
    X = torch.zeros(I, N, N, dtype=torch.float32); X[nz] = Mo.float()
    Yo = torch.zeros_like(Mo)
    tril = torch.tril(torch.ones(N, N, dtype=torch.bool))
    for _ in range(iters):
        P = X.clone(); P[nz] = (Mo + Yo / mu).float()
        Pf = torch.fft.fft(P.to(torch.complex64), dim=0)[own_t]               # exp(-2 pi i k c / I), as v006
        H = torch.where(tril, Pf, torch.zeros((), dtype=Pf.dtype))
        H = H + torch.tril(Pf, -1).conj().transpose(1, 2)
        w, V = torch.linalg.eigh(H)
        d = torch.sign(w) * torch.relu(w.abs() - 1.0 / mu)
        F = (V * d.to(V.dtype)[:, None, :]) @ V.conj().transpose(1, 2)
        G = torch.zeros(I, N, N, dtype=F.dtype)
        Fs = F[srci]
        G[dst] = torch.where(cj[:, None, None], Fs.conj(), Fs)
        Xn = torch.fft.ifft(G, dim=0).real.float()
        chg = max(float((Xn - X).abs().max()), float((Mo - Xn[nz].double()).abs().max()))
        X = Xn
        if chg < 1e-4:
            break
        Yo += mu * (Mo - X[nz].double())
        mu = min(rho * mu, max_mu)
    return X.numpy()


def selftest():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from v006_admm_lean import Lean
    rng = np.random.default_rng(0)
    for I in (7, 8, 12):
        N = 9
        M = np.zeros((I, N, N))
        for c in range(I):
            A = (rng.random((N, N)) < 0.3) * rng.gamma(2, 2, (N, N)); A = np.triu(A, 1); M[c] = A + A.T
        S = Lean(M, torch.float64, 'cpu'); X = S.init_X(); Yo = torch.zeros(len(S.Mo), dtype=torch.float64); mu = 1e-4
        for _ in range(150):
            X, _, _, chgX, dY = S.step(X, Yo, mu)
            if max(chgX, float(dY.abs().max())) < 1e-4:
                break
            Yo += mu * dY; mu = min(1.1 * mu, 1e10)
        Xv = admm(M)
        rel = np.abs(Xv - X.numpy()).max() / max(np.abs(X.numpy()).max(), 1e-12)
        print(f'I={I}: max rel diff vectorised vs v006 Lean = {rel:.2e}')
        assert rel < 1e-3, 'vectorised ADMM differs from v006'
    print('SELFTEST_OK')


# ----------------------------------------------------------------------------- data

def windows(takei_loci, rng):
    L = pd.read_csv(takei_loci)
    test = []
    for ch, g in L.groupby('Chrom', sort=False):
        lo = (int(g.Start.min()) - FLANK) // RES * RES; hi = -(-(int(g.End.max()) + FLANK) // RES) * RES
        test.append(dict(chrom=ch, lo=lo, hi=hi, kind='test', r_lo=int(g.Start.min()), r_hi=int(g.End.max())))
    tune = []
    for w in test:
        size, n = w['hi'] - w['lo'], SIZES[w['chrom']]
        for _ in range(1000):
            lo = int(rng.integers(3_000_000 // RES, (n - size - 3_000_000) // RES)) * RES
            if lo + size < w['lo'] - 5_000_000 or lo > w['hi'] + 5_000_000:
                tune.append(dict(chrom=w['chrom'], lo=lo, hi=lo + size, kind='tune')); break
    return test + tune


def read_pairs(files, wins, pixels_bc):
    """Cis contacts >= 1 kb inside any window, plus genome-wide contact totals per barcode (both orders)."""
    byc = {}
    for k, w in enumerate(wins):
        byc.setdefault(w['chrom'], []).append((w['lo'], w['hi'], k))
    rows = {k: [] for k in range(len(wins))}
    tot = {}
    for f in files:
        t0 = time.time()
        for df in pd.read_csv(f, sep='\t', comment='#', header=None, usecols=[0, 1, 2, 3, 4],
                              names=['bc', 'c1', 'p1', 'c2', 'p2'], chunksize=5_000_000,
                              dtype={'bc': str, 'c1': str, 'p1': np.int64, 'c2': str, 'p2': np.int64}):
            con = (df.c1 != df.c2) | ((df.p2 - df.p1).abs() >= 1000)
            df = df[con]
            vc = df.bc.value_counts()
            for b, v in vc.items():
                tot[b] = tot.get(b, 0) + int(v)
            cis = df[df.c1 == df.c2]
            for ch, ws in byc.items():
                s = cis[cis.c1 == ch]
                if not len(s):
                    continue
                p1, p2 = s.p1.to_numpy(), s.p2.to_numpy()
                for lo, hi, k in ws:
                    m = (p1 >= lo) & (p1 < hi) & (p2 >= lo) & (p2 < hi)
                    if m.any():
                        rows[k].append(pd.DataFrame({'bc': s.bc.to_numpy()[m], 'i': (p1[m] - lo) // RES,
                                                     'j': (p2[m] - lo) // RES}))
        print(f'  read {os.path.basename(f)} {time.time() - t0:.0f}s', flush=True)
    rows = {k: (pd.concat(v) if v else pd.DataFrame(columns=['bc', 'i', 'j'])) for k, v in rows.items()}
    return rows, pd.Series(tot)


def barcode_order(tot, pix):
    swap = lambda b: b[8:] + b[:8]
    g = pix.set_index('barcode').hic_n_fragment
    ab = spearmanr(g.reindex(tot.index).dropna(), tot.reindex(g.reindex(tot.index).dropna().index))[0]
    ts = pd.Series(tot.values, index=[swap(b) for b in tot.index])
    ba = spearmanr(g.reindex(ts.index).dropna(), ts.reindex(g.reindex(ts.index).dropna().index))[0]
    return ('A+B', ab, ba, None) if ab >= ba else ('B+A', ab, ba, swap)


def lsi(Mcounts, n_comp=30, seed=0):
    """TF-IDF + truncated SVD, component 1 dropped, rows L2-normalised (cosine)."""
    A = sp.csr_matrix(Mcounts, dtype=np.float64)
    keep = np.asarray((A > 0).sum(0)).ravel() >= max(5, int(0.01 * A.shape[0]))
    A = A[:, keep]
    tf = sp.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    idf = np.log1p(A.shape[0] / np.maximum(np.asarray((A > 0).sum(0)).ravel(), 1))
    T = sp.csr_matrix(tf @ sp.diags(idf)) * 1e4
    T.data = np.log1p(T.data)
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((T.shape[1], n_comp + 10))
    Y = T @ Q
    for _ in range(3):
        Y = T @ (T.T @ Y)
    Qy, _ = np.linalg.qr(Y)
    B = Qy.T @ T
    Ub, s, _ = np.linalg.svd(B, full_matrices=False)
    U = (Qy @ Ub)[:, :n_comp] * s[:n_comp]
    U = U[:, 1:]
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def knn(E, k):
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1)[:, :k]


# ----------------------------------------------------------------------------- methods and metrics

def pooled(Min, nb, beta):
    return Min + beta * Min[nb].mean(1)


def heldout_auroc(Xhat, held, negs):
    """held/negs: arrays (c, i, j) matched one-to-one (same pixel, same |i-j|). AUROC with ties = 0.5."""
    a = Xhat[held[:, 0], held[:, 1], held[:, 2]]; b = Xhat[negs[:, 0], negs[:, 1], negs[:, 2]]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def zdiag(A):
    Z = np.full(A.shape, np.nan)
    n = A.shape[0]
    for d in range(1, n):
        idx = (np.arange(n - d), np.arange(d, n))
        v = A[idx]
        ok = np.isfinite(v)
        if ok.sum() > 2 and np.nanstd(v) > 0:
            Z[idx] = (v - np.nanmean(v)) / np.nanstd(v)
    return Z


def takei_distances(takei_dir, win, clusters):
    """Median pairwise 3D distance (um) per 100 kb bin pair of the window, over homolog traces of the given clusters."""
    D = TK['spots']; L = TK['loci']
    loc = L[L.Chrom == win['chrom']]
    cid = int(loc['Chrom ID'].iloc[0])
    mid = ((loc.Start + loc.End) // 2).to_numpy()
    lbin = (mid - win['lo']) // RES
    s = D[(D.chromID == cid) & D['cluster label'].isin(clusters)]
    g = s.groupby(['finalcellID', 'labelID', 'regionID_chrom'])[['X', 'Y', 'Z']].mean().reset_index()
    N = (win['hi'] - win['lo']) // RES
    keys, vals = [], []
    for _, t in g.groupby(['finalcellID', 'labelID']):
        b = lbin[t.regionID_chrom.to_numpy() - 1]
        p = t[['X', 'Y', 'Z']].to_numpy()
        bi, bj = np.triu_indices(len(b), 1)
        x, y = b[bi], b[bj]
        m = x != y
        keys.append(np.minimum(x, y)[m] * N + np.maximum(x, y)[m])
        vals.append(np.sqrt(((p[bi] - p[bj]) ** 2).sum(-1))[m])
    med = pd.Series(np.concatenate(vals)).groupby(np.concatenate(keys)).median()
    Dm = np.full((N, N), np.nan)
    x, y = med.index.to_numpy() // N, med.index.to_numpy() % N
    Dm[x, y] = med.to_numpy(); Dm[y, x] = med.to_numpy()
    return Dm


TK = {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--pairs', nargs='*', default=[])
    p.add_argument('--atac_dir')
    p.add_argument('--pixels')
    p.add_argument('--takei_dir')
    p.add_argument('--out')
    p.add_argument('--holdout', type=float, default=0.2)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if a.selftest:
        selftest(); return
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    log = open(f'{a.out}/v022_log.txt', 'w')

    def say(*x):
        s = ' '.join(str(y) for y in x); print(s, flush=True); log.write(s + '\n'); log.flush()

    # pixels, classes
    pix = pd.read_csv(a.pixels, sep='\t')
    pix = pix[pix.in_tissue == 1].reset_index(drop=True)
    apix = pd.read_csv(f'{a.atac_dir}/pixels.tsv', sep='\t')
    assert list(apix.barcode) == list(pix.barcode), 'ATAC pixel order differs from pixel table'
    vclass = np.array([next((k for k, v in VAL.items() if c in v), '') for c in pix['class']])
    say('pixels', len(pix), 'validation pixels', {k: int((vclass == k).sum()) for k in VAL})

    # windows and contacts
    wins = windows(f'{a.takei_dir}/TableS1_25kb_loci.csv', rng)
    rows, tot = read_pairs(a.pairs, wins, pix.barcode)
    order, ab, ba, sw = barcode_order(tot, pix)
    say(f'barcode order {order} (Spearman vs GEO hic_n_fragment: A+B {ab:.3f}, B+A {ba:.3f}); input files {len(a.pairs)}')
    if sw is not None:
        tot.index = [sw(b) for b in tot.index]
        for k in rows:
            rows[k]['bc'] = rows[k]['bc'].map(sw)
    bidx = pd.Series(np.arange(len(pix)), index=pix.barcode)
    ptot = tot.reindex(pix.barcode).fillna(0).to_numpy()
    scale = np.where(ptot > 0, ptot[ptot > 0].mean() / np.maximum(ptot, 1), 0)
    say(f'genome-wide contacts per pixel: median {np.median(ptot):.0f} (validation pixels {np.median(ptot[vclass != ""]):.0f})')

    # neighbour graphs
    A = sp.load_npz(f'{a.atac_dir}/atac_100kb.npz')
    Ea = lsi(A)
    classes = pix['class'].to_numpy()

    def rand_nb(k):
        nb = np.zeros((len(pix), k), int)
        for i in range(len(pix)):
            same = np.flatnonzero(classes == classes[i]); same = same[same != i]
            if len(same) == 0:
                same = np.delete(np.arange(len(pix)), i)
            nb[i] = rng.choice(same, k, replace=len(same) < k)
        return nb

    # tensors, masks
    T = []
    for k, w in enumerate(wins):
        N = (w['hi'] - w['lo']) // RES
        r = rows[k]
        r = r[r.bc.isin(bidx.index)]
        c = bidx[r.bc].to_numpy(); i = r.i.to_numpy().astype(int); j = r.j.to_numpy().astype(int)
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        off = lo != hi
        C = np.zeros((len(pix), N, N))
        np.add.at(C, (c[off], lo[off], hi[off]), 1.0)
        C = C * scale[:, None, None]
        full = C + C.transpose(0, 2, 1)
        # hold out 20% of observed upper-triangle bins of validation pixels; matched negatives (never observed)
        oc, oi, oj = np.nonzero(np.triu(full, 1) > 0)
        isval = vclass[oc] != ''
        h = isval & (rng.random(len(oc)) < a.holdout)
        held = np.c_[oc[h], oi[h], oj[h]]
        negs = []
        keep_h = []
        for t, (cc, ii, jj) in enumerate(held):
            d = jj - ii
            cand = np.arange(N - d)
            cand = cand[full[cc, cand, cand + d] == 0]
            if len(cand):
                x = rng.choice(cand); negs.append((cc, x, x + d)); keep_h.append(t)
        held = held[keep_h]; negs = np.array(negs, int).reshape(-1, 3)
        Min = full.copy()
        Min[held[:, 0], held[:, 1], held[:, 2]] = 0; Min[held[:, 0], held[:, 2], held[:, 1]] = 0
        T.append(dict(win=w, full=full, Min=Min, held=held, negs=negs))
        say(f"window {k} {w['kind']} {w['chrom']}:{w['lo']}-{w['hi']} N={N}: observed bins/pixel (validation) "
            f"{(np.triu(full, 1) > 0)[vclass != ''].sum((1, 2)).mean():.1f}, held out {len(held)}")

    # Hi-C neighbour graph from masked inputs of all windows (flattened upper triangles)
    Hfeat = sp.hstack([sp.csr_matrix(t['Min'][:, *np.triu_indices(t['Min'].shape[1], 1)]) for t in T]).tocsr()
    Eh = lsi(Hfeat, n_comp=min(30, Hfeat.shape[1] - 1))

    def run(method, t, k=10, beta=0.5):
        Min = t['Min']
        if method == 'observed':
            return Min
        if method == 'class_mean':
            X = np.zeros_like(Min)
            for c in np.unique(classes):
                m = classes == c; X[m] = Min[m].mean(0)
            return X
        if method == 'admm':
            return admm(Min)
        if (method, k) not in NB:
            NB[(method, k)] = {'atac_pool': lambda: knn(Ea, k), 'hic_pool': lambda: knn(Eh, k),
                               'rand_pool': lambda: rand_nb(k)}[method]()
        return admm(pooled(Min, NB[(method, k)], beta))

    NB = {}
    grid = [dict(k=k, beta=b) for k in (5, 10, 20) for b in (0.5, 1.0)]
    methods = ['observed', 'admm', 'class_mean', 'atac_pool', 'rand_pool', 'hic_pool']
    tune = [t for t in T if t['win']['kind'] == 'tune']
    test = [t for t in T if t['win']['kind'] == 'test']
    best = {}
    tune_rows = []
    for m in methods:
        cfgs = grid if m.endswith('_pool') else [{}]
        scores = []
        for cfg in cfgs:
            t0 = time.time()
            au = [heldout_auroc(run(m, t, **cfg), t['held'], t['negs']) for t in tune if len(t['held'])]
            scores.append(np.mean(au)); tune_rows.append(dict(method=m, **cfg, tune_auroc=np.mean(au)))
            say(f'tune {m} {cfg}: held-out AUROC {np.mean(au):.4f} ({time.time() - t0:.0f}s)')
        best[m] = cfgs[int(np.argmax(scores))]
    pd.DataFrame(tune_rows).to_csv(f'{a.out}/v022_tune.tsv', sep='\t', index=False, float_format='%.4f')
    say('picked', json.dumps(best))

    # test windows: held-out AUROC per class + optical
    D = pd.read_csv(f'{a.takei_dir}/TableS8_brain_DNAseqFISH_25kb_voxel_coordinates_2762cells.csv')
    D['X'], D['Y'], D['Z'] = D.x * 0.103, D.y * 0.103, D.z * 0.25
    TK['spots'] = D; TK['loci'] = pd.read_csv(f'{a.takei_dir}/TableS1_25kb_loci.csv')
    dist = {(t['win']['chrom'], c): takei_distances(a.takei_dir, t['win'], TAKEI[c]) for t in test for c in VAL}
    res_rows, opt_rows, diff_rows = [], [], []
    for m in methods:
        for t in test:
            X = run(m, t, **best[m])
            w = t['win']
            hc = vclass[t['held'][:, 0]]
            for c in VAL:
                s = hc == c
                if s.sum():
                    res_rows.append(dict(method=m, chrom=w['chrom'], cls=c, n=int(s.sum()),
                                         auroc=heldout_auroc(X, t['held'][s], t['negs'][s])))
            N = X.shape[1]
            b0, b1 = (w['r_lo'] - w['lo']) // RES, (w['r_hi'] - 1 - w['lo']) // RES + 1
            pred = {}
            for c in VAL:
                P = X[vclass == c].mean(0)[b0:b1, b0:b1]; Dm = dist[(w['chrom'], c)][b0:b1, b0:b1]
                pred[c] = P
                iu = np.triu_indices(b1 - b0, 1)
                ok = np.isfinite(Dm[iu])
                raw = spearmanr(-P[iu][ok], Dm[iu][ok])[0] if ok.sum() > 3 else np.nan
                zp, zd = zdiag(P), zdiag(Dm)
                ok2 = np.isfinite(zp[iu]) & np.isfinite(zd[iu])
                cor = spearmanr(-zp[iu][ok2], zd[iu][ok2])[0] if ok2.sum() > 3 else np.nan
                opt_rows.append(dict(method=m, chrom=w['chrom'], cls=c, spearman_raw=raw, spearman_distcorr=cor))
            for c1, c2 in (('neuron', 'oligo'), ('neuron', 'astro'), ('oligo', 'astro')):
                dp = zdiag(pred[c1]) - zdiag(pred[c2])
                dd = zdiag(dist[(w['chrom'], c1)][b0:b1, b0:b1]) - zdiag(dist[(w['chrom'], c2)][b0:b1, b0:b1])
                iu = np.triu_indices(b1 - b0, 1)
                ok = np.isfinite(dp[iu]) & np.isfinite(dd[iu])
                diff_rows.append(dict(method=m, chrom=w['chrom'], pair=f'{c1}-{c2}',
                                      spearman=spearmanr(-dp[iu][ok], dd[iu][ok])[0] if ok.sum() > 3 else np.nan))
        say(f'test {m} done')
    R = pd.DataFrame(res_rows); O = pd.DataFrame(opt_rows); Df = pd.DataFrame(diff_rows)
    R.to_csv(f'{a.out}/v022_test_heldout.tsv', sep='\t', index=False, float_format='%.4f')
    O.to_csv(f'{a.out}/v022_test_optical.tsv', sep='\t', index=False, float_format='%.4f')
    Df.to_csv(f'{a.out}/v022_test_optical_classdiff.tsv', sep='\t', index=False, float_format='%.4f')
    # summary (mean over the 20 test windows; held-out AUROC weighted by number of held-out bins)
    S1 = R.assign(w=R.auroc * R.n).groupby(['method', 'cls'])[['w', 'n']].sum()
    S1 = (S1.w / S1.n).unstack()
    S2 = O.groupby(['method', 'cls'])[['spearman_raw', 'spearman_distcorr']].mean().unstack()
    S3 = Df.groupby(['method', 'pair']).spearman.mean().unstack()
    # paired comparison vs admm across windows x classes (sign test count)
    lines = ['held-out AUROC (test windows, validation classes)', S1.round(4).to_string(), '',
             'optical: Spearman(-contact, Takei distance), mean over 20 regions', S2.round(4).to_string(), '',
             'optical class differences: Spearman, mean over 20 regions', S3.round(4).to_string(), '']
    for m in methods:
        if m == 'admm':
            continue
        a1 = O[O.method == m].set_index(['chrom', 'cls']).spearman_distcorr
        a0 = O[O.method == 'admm'].set_index(['chrom', 'cls']).spearman_distcorr
        dlt = (a1 - a0).dropna()
        lines.append(f'{m} vs admm, distance-corrected optical Spearman: better in {(dlt > 0).sum()}/{len(dlt)} '
                     f'(window x class), mean difference {dlt.mean():+.4f}')
    lines.append('picked hyperparameters (tune windows): ' + json.dumps(best))
    open(f'{a.out}/v022_summary.txt', 'w').write('\n'.join(lines) + '\n')
    say('\n'.join(lines))


if __name__ == '__main__':
    main()
