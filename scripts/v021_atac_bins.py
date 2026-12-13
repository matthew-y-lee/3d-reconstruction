"""v021: per-pixel ATAC tracks for Spatial-ATAC-Hi-C mouse brain R6 (Wang et al. 2026, GSM9228169, mm10), binned on the
same genomic grid as the Hi-C (bins = floor(pos / res), chr1-19 + chrX), for ATAC-informed completion of the per-pixel
Hi-C maps (v018 pairs). Prep for: does same-pixel accessibility improve completion beyond contacts-only ADMM?

Counts Tn5 insertions = both fragment ends (start, end - 1) of the Cell Ranger-style fragment file, in-tissue pixels only
(GEO tissue_positions_list, in_tissue == 1; '-1' barcode suffix stripped). Pixel order = the v017 pixel table if given
(class labels attached), else the position list.

Writes, per resolution R (kb):
  <out>/atac_<R>kb.npz         scipy CSR (pixels x bins) int32 insertion counts
  <out>/atac_<R>kb_bins.tsv    bin index, chrom, start, end
  <out>/atac_<R>kb_class_cpm.tsv  per-class pseudobulk (CPM of insertions per bin; classes with >= 10 pixels)
and <out>/pixels.tsv (order of rows; barcode, array_row, array_col, class, insertions, GEO atac_n_fragment),
<out>/summary.txt (totals, in-tissue fraction, check against GEO fragment counts).

    python v021_atac_bins.py --frag F.fragments.tsv.gz --pos POS.csv.gz --sizes mm10.chrom.sizes \
        [--pixels v017_r6_pixel_celltypes.tsv] --res 30000,100000,300000 --out DIR
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

CHROMS = [f'chr{i}' for i in range(1, 20)] + ['chrX']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frag', required=True)
    p.add_argument('--pos', required=True)
    p.add_argument('--sizes', required=True)
    p.add_argument('--pixels', default='')
    p.add_argument('--res', default='30000,100000,300000')
    p.add_argument('--out', required=True)
    p.add_argument('--chunk', type=int, default=20_000_000)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = [int(r) for r in a.res.split(',')]

    pos = pd.read_csv(a.pos, header=None, names=['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col'])
    pos = pos[pos.in_tissue == 1]
    if a.pixels:
        pix = pd.read_csv(a.pixels, sep='\t')
        pix = pix[pix.in_tissue == 1][['barcode', 'array_row', 'array_col', 'class', 'atac_n_fragment']]
        missing = set(pos.barcode) - set(pix.barcode)
        print(f'in-tissue pixels: {len(pos)}; in pixel table: {len(pix)}; in-tissue but not in table: {len(missing)}', flush=True)
    else:
        pix = pos[['barcode', 'array_row', 'array_col']].assign(**{'class': '', 'atac_n_fragment': np.nan})
    pix = pix.reset_index(drop=True)
    P = len(pix)

    sizes = dict(l.split()[:2] for l in open(a.sizes))
    sizes = {c: int(sizes[c]) for c in CHROMS}
    nb = {r: {c: sizes[c] // r + 1 for c in CHROMS} for r in res}
    off = {r: dict(zip(CHROMS, np.cumsum([0] + [nb[r][c] for c in CHROMS[:-1]]))) for r in res}
    tot = {r: sum(nb[r].values()) for r in res}
    acc = {r: np.zeros(P * tot[r], np.int64) for r in res}
    print('bins per resolution', tot, flush=True)

    bc_ix = pd.Index([b + '-1' for b in pix.barcode])
    ch_ix = pd.Index(CHROMS)
    n_all = n_keep = 0
    t0 = time.time()
    for df in pd.read_csv(a.frag, sep='\t', comment='#', header=None, usecols=[0, 1, 2, 3],
                          names=['chrom', 'start', 'end', 'bc'], dtype={'chrom': str, 'start': np.int64, 'end': np.int64,
                                                                        'bc': str}, chunksize=a.chunk):
        n_all += len(df)
        pi = bc_ix.get_indexer(df.bc)       # -1 = not an in-tissue pixel
        ci = ch_ix.get_indexer(df.chrom)    # -1 = chrY, chrM, unplaced
        k = (pi >= 0) & (ci >= 0)
        n_keep += int(k.sum())
        pi, ci = pi[k].astype(np.int64), ci[k]
        s, e = df.start.to_numpy()[k], df.end.to_numpy()[k] - 1
        for r in res:
            o = np.array([off[r][c] for c in CHROMS], np.int64)[ci]
            for x in (s, e):
                idx = pi * tot[r] + o + x // r
                acc[r] += np.bincount(idx, minlength=P * tot[r])
        print(f'  {n_all/1e6:.0f} M fragments read, {n_keep/1e6:.0f} M kept, {time.time()-t0:.0f}s', flush=True)

    lines = [f'fragments read {n_all}; in-tissue on chr1-19,X {n_keep} ({n_keep/max(n_all,1):.3f})']
    for r in res:
        M = sp.csr_matrix(acc[r].reshape(P, tot[r]).astype(np.int32)); del acc[r]
        R = r // 1000
        sp.save_npz(f'{a.out}/atac_{R}kb.npz', M)
        bins = pd.DataFrame([(c, i * r, min((i + 1) * r, sizes[c])) for c in CHROMS for i in range(nb[r][c])],
                            columns=['chrom', 'start', 'end'])
        bins.index.name = 'bin'
        bins.to_csv(f'{a.out}/atac_{R}kb_bins.tsv', sep='\t')
        ins = np.asarray(M.sum(1)).ravel()
        if r == res[0]:
            pix['insertions'] = ins
        cls = pix['class'].value_counts()
        cls = [c for c in cls.index if c and cls[c] >= 10]
        if cls:
            cpm = {c: np.asarray(M[np.flatnonzero(pix['class'].to_numpy() == c)].sum(0)).ravel() for c in cls}
            cpm = pd.DataFrame({c: v / v.sum() * 1e6 for c, v in cpm.items()})
            pd.concat([bins.reset_index(), cpm], axis=1).to_csv(f'{a.out}/atac_{R}kb_class_cpm.tsv', sep='\t', index=False,
                                                                float_format='%.4g')
        lines.append(f'{R} kb: {tot[r]} bins, nonzero {M.nnz} ({M.nnz/(P*tot[r]):.3f}), insertions per pixel median '
                     f'{np.median(ins):.0f} (min {ins.min()}, max {ins.max()}); classes with >= 10 pixels: {len(cls)}')
    pix.to_csv(f'{a.out}/pixels.tsv', sep='\t', index=False)
    if pix['atac_n_fragment'].notna().any():
        g = pix['atac_n_fragment'].to_numpy(float)
        rho = pd.Series(pix['insertions']).corr(pd.Series(g), method='spearman')
        lines.append(f'insertions / (2 x GEO atac_n_fragment): median {np.median(pix.insertions / (2 * g)):.3f}; '
                     f'Spearman {rho:.4f}')
    lines.append('pixels per class: ' + ', '.join(f'{k} {v}' for k, v in pix['class'].value_counts().items()))
    open(f'{a.out}/summary.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
