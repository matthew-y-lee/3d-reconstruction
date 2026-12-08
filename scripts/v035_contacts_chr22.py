"""v035: 3D contacts of the chr22 30 kb structures that are reproducible in the network and the ADMM-150 structure.

For each cell and structure, every bead pair 2..33 bins apart (60 kb - 1 Mb, the enhancer-promoter range at 30 kb) gets
a z-score of log 3D distance within its genomic separation (pairs at the same separation). Contact = z <= -1.645 (the
closest 5% at that separation). Reproducible = contact in both the network and the ADMM structure of the cell; also
reported: in all four structures (2 cells x 2 tensors) and the overlap expected by chance (independent calls: 5% x 5%).
Writes output/v035_contacts_chr22.tsv (every pair: bins, separation, z per structure, flags) and a summary on stdout.
Usage: python v035_contacts_chr22.py 9 17
"""
import os
import sys

import numpy as np

V = os.path.join(os.environ.get("TFL_EXT", "data"), 'v035_k562_3d')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = [int(c) for c in sys.argv[1:]]
DMIN, DMAX, ZC = 2, 33, -1.645
Z = {}
for c in cells:
    for tag in ('admm', 'net'):
        P = np.load(f'{V}/aligned/Cell{c}_{tag}.npy'); N = len(P)
        z = np.full((N, N), np.nan)
        for d in range(DMIN, DMAX + 1):
            i = np.arange(N - d); ld = np.log(np.linalg.norm(P[i] - P[i + d], axis=1))
            ok = np.isfinite(ld); m, s = ld[ok].mean(), ld[ok].std()
            z[i, i + d] = (ld - m) / s
        Z[(c, tag)] = z
N = Z[(cells[0], 'admm')].shape[0]
I, J = np.nonzero(np.isfinite(np.sum([Z[k] for k in Z], axis=0)))
cols = [f'z_{tag}_cell{c}' for c in cells for tag in ('admm', 'net')]
vals = np.array([Z[(c, tag)][I, J] for c in cells for tag in ('admm', 'net')]).T
call = vals <= ZC
rep = {c: call[:, 2 * k] & call[:, 2 * k + 1] for k, c in enumerate(cells)}
allfour = call.all(1)
with open(f'{ROOT}/output/v035_contacts_chr22.tsv', 'w') as fh:
    fh.write(f'# contact = z(log 3D distance | separation) <= {ZC}; pairs {DMIN}-{DMAX} bins (30 kb) apart; '
             'rep_cellK = contact in both network and ADMM structures of cell K\n')
    fh.write('bin_i\tbin_j\tstart_i\tstart_j\tsep_kb\t' + '\t'.join(cols) + '\t' + '\t'.join(f'rep_cell{c}' for c in cells)
             + '\tall_four\n')
    for r in range(len(I)):
        fh.write(f'{I[r]}\t{J[r]}\t{I[r] * 30000}\t{J[r] * 30000}\t{(J[r] - I[r]) * 30}\t' + '\t'.join(f'{x:.3f}' for x in vals[r])
                 + '\t' + '\t'.join(str(int(rep[c][r])) for c in cells) + f'\t{int(allfour[r])}\n')
print('pairs', len(I))
for k, c in enumerate(cells):
    a, n = call[:, 2 * k], call[:, 2 * k + 1]
    print(f'cell {c}: contacts admm {a.sum()} net {n.sum()} both {rep[c].sum()} '
          f'(Jaccard {rep[c].sum() / (a | n).sum():.3f}; P(net | admm) {rep[c].sum() / a.sum():.3f}, chance {n.mean():.3f}); '
          f'corr z {np.corrcoef(vals[:, 2 * k], vals[:, 2 * k + 1])[0, 1]:.3f}')
print('contact in all', call.shape[1], 'structures:', allfour.sum())
