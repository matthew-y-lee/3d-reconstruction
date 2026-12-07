"""v014: per-pixel gene score matrices for Spatial-ATAC-Hi-C mouse brain R6 (Wang et al. 2026, Nat Methods 23:2015),
following the paper's Methods ("Embedding and clustering") and its repository script snapatac2_genecount_matrix.py:

  GAS (ATAC): SnapATAC2 2.6.4 make_gene_matrix on the ATAC fragments = Tn5 insertions in each gene's promoter (2 kb
              upstream of the TSS) + gene body, raw counts, genes kept if seen in >= 5 pixels.
  GAD (Hi-C): the same function on the Hi-C fragment file (one line per contact end, as the paper describes).

Also: barcode overlap between the two files and the tissue position list (the Hi-C file header says MouseBrainR8),
fragments per pixel. Matrices are written for Seurat (Matrix Market + barcodes + genes) restricted to in-tissue pixels.

Usage: python v014_gene_matrices.py --data DIR --out DIR [--threads 8]
Writes <out>/{gas,gad}/{matrix.mtx.gz,barcodes.tsv,genes.tsv}, <out>/pixel_qc.tsv, <out>/barcode_overlap.txt
"""
import argparse
import gzip
import os

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import snapatac2 as snap

S = 'GSM9228169'
ATAC = f'{S}_MBR6merge.fragments.tsv.gz'
HIC = f'{S}_MBR6merge.hic.fragments.sorted.header.tsv.gz'
POS = f'{S}_MouseBrainR6_tissue_positions_list.csv.gz'


def gene_matrix(frag, work, name, threads):
    h5 = os.path.join(work, f'{name}_fragments.h5ad')
    if os.path.exists(h5):
        os.remove(h5)
    d = snap.pp.import_data(frag, chrom_sizes=snap.genome.mm10, file=h5, min_num_fragments=0,
                            sorted_by_barcode=False, n_jobs=threads)
    bc = [b[:-2] if b.endswith('-1') else b for b in d.obs_names]   # ATAC file has Cell Ranger '-1' suffixes
    nfrag = pd.Series(np.asarray(d.obs['n_fragment']), index=bc, name=f'{name}_n_fragment')
    g = snap.pp.make_gene_matrix(d, snap.genome.mm10)          # promoter (2 kb upstream) + gene body, raw counts
    d.close()
    g.obs_names = bc
    return g, nfrag


def write_mtx(g, barcodes, outdir):
    os.makedirs(outdir, exist_ok=True)
    g = g[[b for b in barcodes if b in set(g.obs_names)]].copy()
    X = sp.csr_matrix(g.X)
    keep = np.asarray((X > 0).sum(0)).ravel() >= 5                 # sc.pp.filter_genes(min_cells=5), as the repo
    X, genes = X[:, keep], np.asarray(g.var_names)[keep]
    with gzip.open(f'{outdir}/matrix.mtx.gz', 'wb') as fh:
        scipy.io.mmwrite(fh, X.T.tocoo().astype(np.int64))   # R readMM rejects "unsigned-integer"                            # genes x pixels, Seurat's ReadMtx layout
    pd.Series(g.obs_names).to_csv(f'{outdir}/barcodes.tsv', index=False, header=False)
    pd.Series(genes).to_csv(f'{outdir}/genes.tsv', index=False, header=False)
    return X.shape


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pos = pd.read_csv(os.path.join(a.data, POS), header=None,
                      names=['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col']).set_index('barcode')
    gas, nf_a = gene_matrix(os.path.join(a.data, ATAC), a.out, 'atac', a.threads)
    gad, nf_h = gene_matrix(os.path.join(a.data, HIC), a.out, 'hic', a.threads)

    qc = pos.join(nf_a, how='left').join(nf_h, how='left').fillna({'atac_n_fragment': 0, 'hic_n_fragment': 0})
    qc.to_csv(os.path.join(a.out, 'pixel_qc.tsv'), sep='\t')
    P, A, H = set(pos.index), set(nf_a.index), set(nf_h.index)
    tis = set(pos.index[pos.in_tissue == 1])
    lines = [f'positions {len(P)} (in tissue {len(tis)}); ATAC barcodes {len(A)}; Hi-C barcodes {len(H)}',
             f'ATAC & positions {len(A & P)}; Hi-C & positions {len(H & P)}; ATAC & Hi-C {len(A & H)}',
             f'in-tissue pixels with ATAC {len(A & tis)}, with Hi-C {len(H & tis)}',
             'fragments per in-tissue pixel, median: ATAC %.0f, Hi-C ends %.0f' % (
                 qc.loc[list(tis), 'atac_n_fragment'].median(), qc.loc[list(tis), 'hic_n_fragment'].median()),
             'Spearman(ATAC, Hi-C fragments per in-tissue pixel) = %.3f' % (
                 qc.loc[list(tis), ['atac_n_fragment', 'hic_n_fragment']].corr(method='spearman').iloc[0, 1])]
    open(os.path.join(a.out, 'barcode_overlap.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)

    bc = [b for b in pos.index if pos.loc[b, 'in_tissue'] == 1]
    print('GAS', write_mtx(gas, bc, os.path.join(a.out, 'gas')), 'GAD', write_mtx(gad, bc, os.path.join(a.out, 'gad')),
          '(pixels x genes)', flush=True)


if __name__ == '__main__':
    main()
