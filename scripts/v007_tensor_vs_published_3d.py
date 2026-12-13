"""v007: how close the ADMM 30 kb tensors are to the published K562 3D coordinates.

Published structures: predictions/30kb/K562_snHi-C/FLAMINGO_Cell_k.txt (frag id f = 30 kb bin f-1) and
predictions/10kb/K562_snHi-C/FLAMINGO_Cell_k.txt (10 kb frag f -> 30 kb bin (f-1)//3, coordinates averaged per
30 kb bin). Both cover chr21 only (bins 350-1604); there are no published chr22 structures.
Reference: the pipeline's own Tensor-FLAMINGO structures from the same tensor (pipeline3/Tensor-FLAMINGO_results),
which show how close a structure built from this tensor gets to it at best.

Tensor: pipeline3/LRTC_high_res_contact_maps/high_resolution.npy (19 x 1605 x 1605). FLAMINGO Cell_k = slice k-1
(slices s and 19-s are near-copies in faithful mode).

The tensor is mostly 0 or numerical noise (about 37% exact zeros, about 62% |x| ~ 1e-11; chr21 slice 0). Every
correlation is therefore over the pairs where the tensor carries signal, x > 1e-8 * max(x) ("signal pairs"); the
v003 convention (x > 0, which keeps the positive noise) is reported as rho_all_gt0.
Per cell and structure set, over bead pairs i<j present in the structure:
  frac_signal   fraction of bead pairs that are signal pairs of the matched slice
  rho_all       Spearman(-distance, X[slice]) over signal pairs
  rho_oe        same after dividing each diagonal of X and of the distance by its median (removes the shared
                |i-j| decay)
  rho_pop       Spearman(-distance, mean over slices of X)
  rho_other     mean rho_all over the 18 non-matching slices; specificity = rho_all - rho_other
  rho_genomic   Spearman(-distance, -|i-j|)  (baseline: genomic distance alone)
Writes output/v007_tensor_vs_published_3d_per_cell.tsv and _summary.tsv.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import glob
import os

import numpy as np
from scipy.stats import rankdata, wilcoxon

ROOT = _REPO
EXT = os.environ.get('TFL_EXT', 'data')
X = np.real(np.load(f'{EXT}/pipeline3/LRTC_high_res_contact_maps/high_resolution.npy', mmap_mode='r'))
I, N = X.shape[0], X.shape[1]
Xs = [np.array(X[s]) for s in range(I)]
Xs = [0.5 * (A + A.T) for A in Xs]
Xpop = np.mean(Xs, 0)


def load(f, per30):
    a = np.loadtxt(f, skiprows=1 if open(f).readline().startswith('"') else 0)
    b = (a[:, 0].astype(int) - 1) // per30
    u = np.unique(b)
    P = np.array([a[b == k, 1:4].mean(0) for k in u])
    return u, P


def sets(c):
    return {'published_30kb': (f'{ROOT}/predictions/30kb/K562_snHi-C/FLAMINGO_Cell_{c}.txt', 1),
            'published_10kb_to_30kb': (f'{ROOT}/predictions/10kb/K562_snHi-C/FLAMINGO_Cell_{c}.txt', 3),
            'pipeline_own_30kb': (f'{EXT}/pipeline3/Tensor-FLAMINGO_results/Cell_{c}.txt', 1)}


def sp(a, b):
    ra, rb = rankdata(a), rankdata(b)
    return np.corrcoef(ra, rb)[0, 1]


def sig(x):
    return x > 1e-8 * x.max()


def spm(D, x):
    m = sig(x)
    return sp(-D[m], x[m]) if m.sum() > 10 else np.nan


def oe(vals, d):
    out = np.empty_like(vals)
    for k in np.unique(d):
        m = d == k
        med = np.median(vals[m])
        out[m] = vals[m] / med if med != 0 else vals[m]
    return out


rows = []
for c in range(1, I + 1):
    for name, (f, per30) in sets(c).items():
        if not os.path.exists(f):
            continue
        u, P = load(f, per30)
        iu, ju = np.triu_indices(len(u), 1)
        bi, bj = u[iu], u[ju]
        D = np.linalg.norm(P[iu] - P[ju], axis=1)
        gd = bj - bi
        Doe = oe(D, gd)
        s0 = c - 1
        r = {}
        for s in range(I):
            r[s] = spm(D, Xs[s][bi, bj])
        x0 = Xs[s0][bi, bj]
        m0 = sig(x0)
        xp = Xpop[bi, bj]
        mp = sig(xp)
        rows.append(dict(cell=c, set=name, n_beads=len(u), frac_signal=m0.mean(), rho_all=r[s0],
                         rho_all_gt0=sp(-D[x0 > 0], x0[x0 > 0]),
                         rho_mirror=r[(I - s0) % I],
                         rho_oe=sp(-oe(D[m0], gd[m0]), oe(x0[m0], gd[m0])),
                         rho_pop=sp(-D[mp], xp[mp]),
                         rho_pop_oe=sp(-oe(D[mp], gd[mp]), oe(xp[mp], gd[mp])),
                         rho_other=np.nanmean([r[s] for s in range(I) if s not in (s0, (I - s0) % I)]),
                         best_slice=max(r, key=lambda k: -np.inf if np.isnan(r[k]) else r[k]),
                         rho_genomic=sp(-D[m0], -gd[m0].astype(float)),
                         rho_genomic_allpairs=sp(-D, -gd.astype(float))))
        rows[-1]['specificity'] = rows[-1]['rho_all'] - rows[-1]['rho_other']
        print(c, name, {k: round(float(v), 3) for k, v in rows[-1].items() if k not in ('set',)}, flush=True)

cols = ['cell', 'set', 'n_beads', 'frac_signal', 'rho_all', 'rho_all_gt0', 'rho_mirror', 'rho_oe', 'rho_pop', 'rho_pop_oe', 'rho_other',
        'specificity', 'best_slice', 'rho_genomic', 'rho_genomic_allpairs']
with open(f'{ROOT}/output/v007_tensor_vs_published_3d_per_cell.tsv', 'w') as fh:
    fh.write('\t'.join(cols) + '\n')
    for r in rows:
        fh.write('\t'.join(f'{r[k]:.4f}' if isinstance(r[k], float) else str(r[k]) for k in cols) + '\n')
with open(f'{ROOT}/output/v007_tensor_vs_published_3d_summary.tsv', 'w') as fh:
    fh.write('set\tmetric\tn_cells\tmedian\tmean\tnote\n')
    for name in dict.fromkeys(r['set'] for r in rows):
        R = [r for r in rows if r['set'] == name]
        for m in cols[3:]:
            if m == 'best_slice':
                v = [r[m] == r['cell'] - 1 or r[m] == (I - r['cell'] + 1) % I for r in R]
                fh.write(f'{name}\tbest_slice_is_matched\t{len(R)}\t{np.mean(v):.4f}\t{np.mean(v):.4f}\tfraction\n')
                continue
            v = np.array([r[m] for r in R])
            note = ''
            if m == 'specificity':
                note = f'Wilcoxon >0 p={wilcoxon(v, alternative="greater").pvalue:.2g}'
            if m == 'rho_all':
                g = np.array([r['rho_genomic'] for r in R])
                note = f'vs rho_genomic Wilcoxon p={wilcoxon(v - g).pvalue:.2g}'
            fh.write(f'{name}\t{m}\t{len(R)}\t{np.median(v):.4f}\t{np.mean(v):.4f}\t{note}\n')
print(open(f'{ROOT}/output/v007_tensor_vs_published_3d_summary.tsv').read())
