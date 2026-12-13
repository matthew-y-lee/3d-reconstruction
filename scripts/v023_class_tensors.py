"""v023: per-pixel R6 Hi-C contact counts at 300 kb and 30 kb, and the slice-level coverage of every v023 tensor.

Reads the v018 pairs (readID column = 16-nt pixel barcode), keeps cis contacts on chr1-19, X with |pos2 - pos1| >=
--min_dist (v018 contact definition), and stores them once per pixel: <out>/pixel_contacts_<R>kb.npz with, per
chromosome, arrays <chrom>_pix (row of pixels.tsv), <chrom>_i <= <chrom>_j (bins), <chrom>_n (counts), plus
<out>/pixels.tsv (barcode, contacts_cis, contacts_all). Tensors are not written out (disk): load_slices() sums any
tensor of v023_metapixels.py's assignments.tsv (cell-type metapixels, class pseudobulk, random mixed-type controls)
from the per-pixel counts, as tflamingo_prep SparseSym slices ready for linear_transform (same path as K562).

Barcode order: the whitelist is symmetric, so both A+B and B+A match GEO barcodes. Pass 1 counts contacts per raw
readID and keeps the order whose per-pixel counts correlate best with GEO hic_n_fragment (as v018_pixel_stats.py).

Coverage: <out>/coverage_<R>kb.tsv = tensor x slice x chromosome contacts and nonzero upper-triangle entries;
<out>/coverage_summary.txt per tensor kind.

    python v023_class_tensors.py --pairs P.pairs.gz [...] --assign assignments.tsv --celltypes v017.tsv --out DIR
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import tflamingo_prep as tp  # noqa: E402

CHROMS = [f'chr{k}' for k in range(1, 20)] + ['chrX']
swap = lambda b: b[8:] + b[:8]  # noqa: E731


def read_pairs(paths, chunk):
    for p in paths:
        for df in pd.read_csv(p, sep='\t', comment='#', header=None, usecols=[0, 1, 2, 3, 4],
                              names=['bc', 'c1', 'p1', 'c2', 'p2'], dtype={'bc': str, 'c1': str, 'p1': np.int64,
                                                                           'c2': str, 'p2': np.int64}, chunksize=chunk):
            yield df


def load_slices(out, assign, tensor, chrom, res):
    """[SparseSym per slice] (slice order 0..I-1) of `tensor` on `chrom` at `res`, summed from per-pixel counts."""
    R = res // 1000
    z = np.load(f'{out}/pixel_contacts_{R}kb.npz')
    pix = pd.read_csv(f'{out}/pixels.tsv', sep='\t')
    A = assign[assign.tensor == tensor]
    row = pd.Index(pix.barcode).get_indexer(A.barcode)
    sl = np.full(len(pix), -1); sl[row] = A.slice.to_numpy()
    I = int(A.slice.max()) + 1
    N = tp.n_bins('mm10', chrom, res)
    p, i, j, n = (z[f'{chrom}_{k}'] for k in ('pix', 'i', 'j', 'n'))
    s = sl[p]; k = s >= 0
    out_ = []
    for t in range(I):
        m = k & (s == t)
        key = i[m].astype(np.int64) * N + j[m]
        u, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv, weights=n[m]).astype(np.float64)
        lo, hi = u // N, u % N
        off = lo != hi
        out_.append(tp.SparseSym(np.concatenate([lo, hi[off]]), np.concatenate([hi, lo[off]]),
                                 np.concatenate([cnt, cnt[off]]), N))
    return out_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', nargs='+', required=True)
    ap.add_argument('--assign', required=True)
    ap.add_argument('--celltypes', required=True, help='v017 pixel table (barcode, hic_n_fragment)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--res', default='300000,30000')
    ap.add_argument('--min_dist', type=int, default=1000)
    ap.add_argument('--chunk', type=int, default=5_000_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = [int(r) for r in a.res.split(',')]
    log = []

    def say(s):
        print(s, flush=True); log.append(s)

    ct = pd.read_csv(a.celltypes, sep='\t')
    ct = ct[ct.in_tissue == 1] if 'in_tissue' in ct else ct
    bcs = ct.barcode.to_numpy()

    # ---- pass 1: barcode order
    t0 = time.time()
    raw = {}
    for df in read_pairs(a.pairs, a.chunk):
        ok = (df.c1 != df.c2) | ((df.p2 - df.p1).abs() >= a.min_dist)
        for b, c in df.bc[ok].value_counts().items():
            raw[b] = raw.get(b, 0) + c
    raw = pd.Series(raw)
    geo = ct.set_index('barcode').hic_n_fragment
    r_ab = spearmanr(raw.reindex(bcs).fillna(0), geo.loc[bcs])[0]
    sw = raw.copy(); sw.index = [swap(b) for b in sw.index]
    r_ba = spearmanr(sw.reindex(bcs).fillna(0), geo.loc[bcs])[0]
    order = 'A+B' if r_ab >= r_ba else 'B+A'
    say(f'pass 1 {time.time()-t0:.0f}s: {int(raw.sum())} contacts (trans or cis >= {a.min_dist}); Spearman vs GEO '
        f'hic_n_fragment A+B {r_ab:.3f}, B+A {r_ba:.3f} -> {order}')
    if raw.sum() < 1_000_000:
        raise SystemExit(f'only {int(raw.sum())} contacts in {a.pairs}: input looks empty or truncated, stopping')

    # ---- pass 2: per-pixel cis counts
    pix_ix = pd.Index(bcs)
    ch_ix = pd.Index(CHROMS)
    N = {r: {c: tp.n_bins('mm10', c, r) for c in CHROMS} for r in res}
    keys = {r: {c: [] for c in CHROMS} for r in res}
    tot_all = np.zeros(len(bcs), np.int64)
    t0 = time.time(); n_cis = 0
    for df in read_pairs(a.pairs, a.chunk):
        b = df.bc if order == 'A+B' else df.bc.map(swap)
        pi = pix_ix.get_indexer(b)
        ok = (pi >= 0) & ((df.c1 != df.c2) | ((df.p2 - df.p1).abs() >= a.min_dist)).to_numpy()
        tot_all += np.bincount(pi[ok], minlength=len(bcs))
        ci = ch_ix.get_indexer(df.c1)
        cis = ok & (df.c1 == df.c2).to_numpy() & (ci >= 0)
        pi, ci = pi[cis], ci[cis]
        p1, p2 = df.p1.to_numpy()[cis], df.p2.to_numpy()[cis]
        n_cis += int(cis.sum())
        for k, c in enumerate(CHROMS):
            m = ci == k
            if not m.any():
                continue
            for r in res:
                b1, b2 = p1[m] // r, p2[m] // r
                lo, hi = np.minimum(b1, b2), np.maximum(b1, b2)
                Nc = N[r][c]
                keys[r][c].append(np.unique(pi[m].astype(np.int64) * Nc * Nc + lo * Nc + hi, return_counts=True))
    say(f'pass 2 {time.time()-t0:.0f}s: {n_cis} cis contacts >= {a.min_dist} on chr1-19, X in in-tissue pixels')

    cis_pp = np.zeros(len(bcs), np.int64)
    for r in res:
        arrs = {}
        for c in CHROMS:
            Nc = N[r][c]
            if keys[r][c]:
                k = np.concatenate([x[0] for x in keys[r][c]]); w = np.concatenate([x[1] for x in keys[r][c]])
                u, inv = np.unique(k, return_inverse=True); n = np.bincount(inv, weights=w).astype(np.int32)
            else:
                u = np.zeros(0, np.int64); n = np.zeros(0, np.int32)
            p = (u // (Nc * Nc)).astype(np.int16); rem = u % (Nc * Nc)
            arrs.update({f'{c}_pix': p, f'{c}_i': (rem // Nc).astype(np.int32), f'{c}_j': (rem % Nc).astype(np.int32),
                         f'{c}_n': n})
            if r == res[0]:
                cis_pp += np.bincount(p, weights=n, minlength=len(bcs)).astype(np.int64)
            keys[r][c] = None
        np.savez_compressed(f'{a.out}/pixel_contacts_{r//1000}kb.npz', **arrs)
    pd.DataFrame(dict(barcode=bcs, contacts_cis=cis_pp, contacts_all=tot_all)).to_csv(f'{a.out}/pixels.tsv', sep='\t',
                                                                                      index=False)
    say(f'per-pixel contacts: cis median {np.median(cis_pp):.0f}, all median {np.median(tot_all):.0f}; '
        f'Spearman all vs GEO {spearmanr(tot_all, geo.loc[bcs])[0]:.3f}')

    # ---- coverage of every tensor slice
    assign = pd.read_csv(a.assign, sep='\t')
    kinds = assign.drop_duplicates('tensor').set_index('tensor').kind
    for r in res:
        rows = []
        for tname in kinds.index:
            for c in CHROMS:
                S = load_slices(a.out, assign, tname, c, r)
                for t, s in enumerate(S):
                    up = s.i <= s.j
                    rows.append((tname, kinds[tname], t, c, s.N, float(s.v[up].sum()), int(up.sum())))
        cov = pd.DataFrame(rows, columns=['tensor', 'kind', 'slice', 'chrom', 'N', 'contacts', 'nonzero_upper'])
        cov.to_csv(f'{a.out}/coverage_{r//1000}kb.tsv', sep='\t', index=False)
        g = cov.groupby(['kind', 'tensor']).agg(slices=('slice', 'nunique'), med_contacts_slice_chrom=('contacts', 'median'),
                                                med_nonzero_slice_chrom=('nonzero_upper', 'median'),
                                                min_contacts_slice_chrom=('contacts', 'min'))
        say(f'--- {r//1000} kb coverage per tensor (per slice per chromosome):\n{g.to_string()}')
    open(f'{a.out}/coverage_summary.txt', 'w').write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
