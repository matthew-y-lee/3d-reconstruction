"""v015: gene activity (GAS) matrix for the BICCN snATAC-seq reference of mouse brain dissection slice 6 (Zu et al. 2023,
Nature 624:378; GEO GSE246791), for projecting Spatial-ATAC-Hi-C R6 pixels onto it as in Wang et al. 2026 Fig. 2e,f
("approximately 10% of cells ... gene count matrices generated the same way").

The GEO h5ad files are from an old SnapATAC2 (<= 2.3): per-cell Tn5 insertion counts in obsm['insertion'] (cells x
concatenated genome positions, order in uns['reference_sequences']), which SnapATAC2 2.6 no longer reads. GAS is
therefore computed here with SnapATAC2's make_gene_matrix definition: insertions in gene body + 2 kb upstream of the
TSS (strand-aware), per gene name, from the same mm10 annotation SnapATAC2 uses (GENCODE vM25 GFF3) (snap.genome.mm10.annotation).
Cell labels: Zu et al. Supplementary Table 2 (all 2.3 M nuclei; Sample, Barcode, Subclass, NeuronTransmitter).
Only labelled nuclei are kept; 10% are sampled per sample (seed 0).

Usage: python v015_biccn_gene_matrix.py --h5ad_dir DIR --meta FILE --out DIR [--frac 0.1]
Writes <out>/{matrix.mtx.gz,barcodes.tsv,genes.tsv,cells.tsv}  (genes x cells, Seurat ReadMtx layout)
"""
import argparse
import glob
import gzip
import os
import re

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import snapatac2 as snap

UP = 2000


def gene_regions():
    gtf = str(snap.genome.mm10.annotation)
    rows = []
    with (gzip.open(gtf, 'rt') if gtf.endswith('.gz') else open(gtf)) as fh:
        for ln in fh:
            if ln.startswith('#'):
                continue
            f = ln.rstrip('\n').split('\t')
            if len(f) < 9 or f[2] != 'gene':
                continue
            m = re.search(r'gene_name[= ]"?([^";]+)', f[8])     # GFF3 (gene_name=X) or GTF (gene_name "X")
            if not m:
                continue
            s, e = int(f[3]) - 1, int(f[4])                      # 0-based half-open
            s, e = (max(0, s - UP), e) if f[6] == '+' else (s, e + UP)
            rows.append((f[0], s, e, m.group(1)))
    g = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'gene'])
    print(f'{len(g)} genes from {os.path.basename(gtf)}', flush=True)
    return g


def read_sample(path, keep_barcodes, frac, rng):
    with h5py.File(path, 'r') as f:
        obs = f['obs']
        bc = np.array([b.decode() if isinstance(b, bytes) else b for b in obs[obs.attrs['_index']][:]])
        rs = f['uns/reference_sequences']
        names = [x.decode() if isinstance(x, bytes) else x for x in rs['reference_seq_name'][:]]
        lens = rs['reference_seq_length'][:].astype(np.int64)
        lab = np.flatnonzero(np.isin(bc, list(keep_barcodes)))
        take = np.sort(rng.choice(lab, size=max(1, int(round(frac * len(lab)))), replace=False))
        g = f['obsm/insertion']
        indptr = g['indptr'][:]
        rows, cols, vals = [], [], []
        for k, i in enumerate(take):                            # read only the sampled rows
            a, b = indptr[i], indptr[i + 1]
            cols.append(g['indices'][a:b]); vals.append(g['data'][a:b].astype(np.int32))
            rows.append(np.full(b - a, k, np.int32))
    offs = dict(zip(names, np.concatenate([[0], np.cumsum(lens)[:-1]])))
    return bc[take], np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), offs, len(lab)


def count_genes(rows, cols, vals, offs, genes, n_cells):
    o = np.argsort(cols, kind='stable'); rows, cols, vals = rows[o], cols[o], vals[o]
    gi, ci, vi = [], [], []
    for j, (c, s, e) in enumerate(zip(genes.chrom.values, genes.start.values, genes.end.values)):
        if c not in offs:
            continue
        a, b = np.searchsorted(cols, [offs[c] + s, offs[c] + e])
        if b > a:
            gi.append(np.full(b - a, j, np.int32)); ci.append(rows[a:b]); vi.append(vals[a:b])
    M = sp.coo_matrix((np.concatenate(vi), (np.concatenate(ci), np.concatenate(gi))), shape=(n_cells, len(genes)))
    return M.tocsr()                                            # duplicates summed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--h5ad_dir', required=True); p.add_argument('--meta', required=True)
    p.add_argument('--out', required=True); p.add_argument('--frac', type=float, default=0.1)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    meta = pd.read_csv(a.meta, sep='\t', usecols=['Sample', 'Barcode', 'Subclass', 'NeuronTransmitter', 'L1', 'L2'])
    meta = meta[meta.Sample.str.contains(r'_6[A-H]$')]
    genes = gene_regions()
    mats, cells = [], []
    for path in sorted(glob.glob(os.path.join(a.h5ad_dir, '*_6[A-H]_rm_dlt.h5ad'))):
        sample = re.search(r'(CEMBA\d+_6[A-H])_rm_dlt', path).group(1)
        m = meta[meta.Sample == sample].set_index('Barcode')
        bc, r, c, v, offs, n_lab = read_sample(path, set(m.index), a.frac, rng)
        mats.append(count_genes(r, c, v, offs, genes, len(bc)))
        cells.append(m.loc[bc].assign(CellID=[f'{sample}.{b}' for b in bc]).reset_index())
        print(f'{sample}: {n_lab} labelled nuclei, sampled {len(bc)}, insertions {v.sum()}', flush=True)
    X = sp.vstack(mats).tocsr()
    cells = pd.concat(cells, ignore_index=True)
    # one row per gene name (sum duplicates), genes seen in >= 5 cells (as for the pixels)
    G = sp.csr_matrix((np.ones(len(genes)), (pd.factorize(genes.gene)[0], np.arange(len(genes)))))
    names = pd.factorize(genes.gene)[1]
    X = (X @ G.T).tocsr()
    keep = np.asarray((X > 0).sum(0)).ravel() >= 5
    X, names = X[:, keep], np.asarray(names)[keep]
    with gzip.open(f'{a.out}/matrix.mtx.gz', 'wb') as fh:
        scipy.io.mmwrite(fh, X.T.tocoo().astype(np.int64))   # R readMM rejects "unsigned-integer"
    pd.Series(cells.CellID).to_csv(f'{a.out}/barcodes.tsv', index=False, header=False)
    pd.Series(names).to_csv(f'{a.out}/genes.tsv', index=False, header=False)
    cells.to_csv(f'{a.out}/cells.tsv', sep='\t', index=False)
    print(f'reference GAS: {X.shape[0]} cells x {X.shape[1]} genes; {cells.Subclass.nunique()} subclasses', flush=True)


if __name__ == '__main__':
    main()
