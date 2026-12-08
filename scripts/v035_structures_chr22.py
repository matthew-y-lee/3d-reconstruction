"""v035: compare the chr22 30 kb Tensor-FLAMINGO structures from the network tensor and from ADMM-150, and export
them to legacy VTK for ParaView.

Per cell (FLAMINGO numbering): structures <V>/{admm,net}/Cell_<k>.txt (frag_id x y z; frag k = 30 kb bin k-1).
Both are scaled to unit RMS radius and the network structure is rigidly aligned onto the ADMM one (Kabsch, with
reflection allowed: FLAMINGO structures are defined up to a mirror image). Metrics on the common beads:
  RMSD after alignment (unit RMS radius), Spearman of all pairwise distances, Spearman of pairwise distances for pairs
  < 2 Mb apart, and the distance-matrix correlation by genomic-separation band.
VTK: one polyline per structure; point arrays 'bin' (0-based 30 kb bin) and 'tad' (index of the shared population TAD
from v035_tads_chr22_boundaries.tsv, -1 outside); <V>/vtk/Cell<k>_{admm,net}.vtk, plus Cell<k>_{admm,net}_bnd.vtk
(points of the shared boundary beads).
Controls: ADMM vs ADMM with another FLAMINGO seed (<V>/admm_seed2, same backbone) and network vs ADMM of
another cell.
Writes output/v035_structure_agreement_chr22.tsv and <V>/aligned/Cell<k>_{admm,net}.npy (N x 3, NaN = no bead).
Usage: python v035_structures_chr22.py 9 17   (or all 19 cells: $(seq 1 19))
"""
import os
import sys

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(os.environ.get("TFL_EXT", "data"), 'v035_k562_3d')
N, RES = 1711, 30000
cells = [int(c) for c in sys.argv[1:]]
os.makedirs(f'{V}/vtk', exist_ok=True); os.makedirs(f'{V}/aligned', exist_ok=True)

# shared population boundaries -> TAD ids
sb = sorted(int(l.split('\t')[2]) for l in open(f'{ROOT}/output/v035_tads_chr22_boundaries.tsv')
            if l.startswith('pop\tadmm') and l.rstrip().endswith('\t1'))
tad = np.full(N, -1)
for t, (lo, hi) in enumerate(zip(sb[:-1], sb[1:])):
    tad[lo + 1:hi] = t   # bins strictly between two boundaries; the boundary bin itself stays -1


def load(tag, c):
    a = np.loadtxt(f'{V}/{tag}/Cell_{c}.txt', skiprows=1)
    P = np.full((N, 3), np.nan); P[a[:, 0].astype(int) - 1] = a[:, 1:4]
    return P


def unit(P):
    Y = P - np.nanmean(P, 0)
    return Y / np.sqrt(np.nanmean((Y ** 2).sum(1)))


def write_vtk(path, P, name):
    ok = np.nonzero(np.isfinite(P).all(1))[0]
    with open(path, 'w') as f:
        f.write(f'# vtk DataFile Version 3.0\n{name}\nASCII\nDATASET POLYDATA\nPOINTS {len(ok)} float\n')
        np.savetxt(f, P[ok], fmt='%.5f')
        f.write(f'LINES 1 {len(ok) + 1}\n{len(ok)} ' + ' '.join(map(str, range(len(ok)))) + '\n')
        f.write(f'POINT_DATA {len(ok)}\nSCALARS bin float 1\nLOOKUP_TABLE default\n')
        np.savetxt(f, ok, fmt='%d')
        f.write('SCALARS tad float 1\nLOOKUP_TABLE default\n'); np.savetxt(f, tad[ok], fmt='%d')


def write_pts(path, P, idx, name):
    idx = [i for i in idx if np.isfinite(P[i]).all()]
    with open(path, 'w') as f:
        f.write(f'# vtk DataFile Version 3.0\n{name}\nASCII\nDATASET POLYDATA\nPOINTS {len(idx)} float\n')
        np.savetxt(f, P[idx], fmt='%.5f')
        f.write(f'VERTICES {len(idx)} {2 * len(idx)}\n' + ''.join(f'1 {i}\n' for i in range(len(idx))))
        f.write(f'POINT_DATA {len(idx)}\nSCALARS bin float 1\nLOOKUP_TABLE default\n'); np.savetxt(f, idx, fmt='%d')


def compare(A, B):
    """A, B unit-radius structures; B is aligned onto A on their common beads. Returns metrics and aligned B."""
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    A = A - A[ok].mean(0); B = B - B[ok].mean(0)
    u, _, vt = np.linalg.svd(B[ok].T @ A[ok]); Bal = B @ u @ vt   # Kabsch, reflection allowed
    rmsd = float(np.sqrt(np.mean(((Bal[ok] - A[ok]) ** 2).sum(1))))
    da, db = pdist(A[ok]), pdist(Bal[ok])
    ii = np.nonzero(ok)[0]; sep = np.abs(np.subtract.outer(ii, ii))[np.triu_indices(len(ii), 1)] * RES
    band = {f'{lo}-{hi}Mb': spearmanr(da[(sep >= lo * 1e6) & (sep < hi * 1e6)], db[(sep >= lo * 1e6) & (sep < hi * 1e6)])[0]
            for lo, hi in ((0, 0.3), (0.3, 1), (1, 3), (3, 10), (10, 60))}
    return dict(beads_a=int(np.isfinite(A).all(1).sum()), beads_b=int(np.isfinite(B).all(1).sum()), common=int(ok.sum()),
                rmsd=rmsd, spearman_all=spearmanr(da, db)[0], spearman_lt2Mb=spearmanr(da[sep < 2e6], db[sep < 2e6])[0],
                **band), A, Bal


rows = []
for c in cells:
    m, A, Bal = compare(unit(load('admm', c)), unit(load('net', c)))
    rows.append(dict(cell=c, comparison='net_vs_admm', **m))
    if os.path.exists(f'{V}/admm_seed2/Cell_{c}.txt'):   # FLAMINGO seed floor: ADMM vs ADMM with another seed
        rows.append(dict(cell=c, comparison='admm_seed2_vs_admm', **compare(A, unit(load('admm_seed2', c)))[0]))
    np.save(f'{V}/aligned/Cell{c}_admm.npy', A); np.save(f'{V}/aligned/Cell{c}_net.npy', Bal)
    for tag, P in (('admm', A), ('net', Bal)):
        write_vtk(f'{V}/vtk/Cell{c}_{tag}.vtk', P, f'chr22 30kb Tensor-FLAMINGO Cell {c} {tag}')
        write_pts(f'{V}/vtk/Cell{c}_{tag}_bnd.vtk', P, sb, f'shared TAD boundaries Cell {c} {tag}')
# cross-cell control: network structure of each cell vs the ADMM structure of the next cell in the list (shared nothing)
if len(cells) >= 2:
    for a_, b_ in zip(cells, cells[1:] + cells[:1]):
        rows.append(dict(cell=f'{b_}/{a_}', comparison=f'net{b_}_vs_admm{a_} (different cells, shared nothing)',
                         **compare(unit(load('admm', a_)), unit(load('net', b_)))[0]))
keys = list(rows[0].keys())
with open(f'{ROOT}/output/v035_structure_agreement_chr22.tsv', 'w') as fh:
    fh.write('# network vs ADMM-150 30 kb structures, unit RMS radius, network aligned onto ADMM (Kabsch with reflection); '
             'shared backbone per cell\n' + '\t'.join(keys) + '\n')
    for r in rows:
        fh.write('\t'.join(f'{r[k]:.4f}' if isinstance(r.get(k), float) else str(r.get(k, '')) for k in keys) + '\n')
print(open(f'{ROOT}/output/v035_structure_agreement_chr22.tsv').read())
print('shared boundaries', len(sb), 'TADs', tad.max() + 1)
