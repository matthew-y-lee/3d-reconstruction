import sys, gzip, numpy as np, pandas as pd, scipy.io, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
M, out = sys.argv[1], sys.argv[2]
qc = pd.read_csv(f'{M}/pixel_qc.tsv', sep='\t', index_col=0)
genes = ['Mbp', 'Plp1', 'Ppp1r1b', 'Penk', 'Satb2', 'Neurod6', 'Gfap', 'Rbfox3']
fig, ax = plt.subplots(3, 6, figsize=(24, 12))
for r, mod in enumerate(['gas', 'gad']):
    X = scipy.io.mmread(gzip.open(f'{M}/{mod}/matrix.mtx.gz')).tocsr()  # genes x pixels
    g = pd.read_csv(f'{M}/{mod}/genes.tsv', header=None)[0].values
    b = pd.read_csv(f'{M}/{mod}/barcodes.tsv', header=None)[0].values
    tot = np.asarray(X.sum(0)).ravel()
    xy = qc.loc[b, ['array_row', 'array_col']].values
    ax[r, 0].scatter(xy[:, 1], -xy[:, 0], c=np.log10(tot), s=12, marker='s'); ax[r, 0].set_title(f'{mod} log10 total counts')
    for k, gene in enumerate(['Mbp', 'Ppp1r1b', 'Satb2', 'Gfap', 'Neurod6']):
        i = np.flatnonzero(g == gene)
        v = np.log1p(1e4 * np.asarray(X[i].sum(0)).ravel() / tot) if len(i) else np.zeros(len(b))
        ax[r, k + 1].scatter(xy[:, 1], -xy[:, 0], c=v, s=12, marker='s', cmap='magma'); ax[r, k + 1].set_title(f'{mod} {gene}')
cl = pd.read_csv(sys.argv[3], sep='\t', index_col=0)
xy = cl[['array_row', 'array_col']].values
for k, (col, ttl) in enumerate([('atac_n_fragment', 'ATAC fragments'), ('hic_n_fragment', 'Hi-C ends')]):
    ax[2, k].scatter(xy[:, 1], -xy[:, 0], c=np.log10(cl[col] + 1), s=12, marker='s'); ax[2, k].set_title(ttl)
ax[2, 2].scatter(np.log10(cl.atac_n_fragment + 1), np.log10(cl.hic_n_fragment + 1), s=3); ax[2, 2].set_title('ATAC vs Hi-C per pixel')
for a in ax.ravel(): a.set_aspect('equal') if a not in [ax[2, 2]] else None
plt.tight_layout(); plt.savefig(out, dpi=70)
