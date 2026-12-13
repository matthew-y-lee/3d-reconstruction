"""v002: compare FLAMINGO backbone structures (300 kb, chr21) built from network-predicted tensors with
those built from the ADMM tensor, using the metrics of the FLAMINGO paper (Wang et al. 2022, Nat Commun
13:2645) and the comparison to the published Tensor-FLAMINGO K562 structures used in v001.

Structures (final FLAMINGO iteration, same seed per cell, set.seed(cell)):
  admm_full    ADMM tensor, unmasked (K562_run/figures/flamingo_backbone_trace)
  admm_masked  ADMM tensor with the networks' coverage mask (|i-j| < 96 bins): the matched control
  nn_raw_dna_pop, nn_x10_conv5_pop   network-predicted tensors (out-of-fold)
Only the bins with reads in some cell (valid bins) are scored; FLAMINGO places the others arbitrarily.

Metrics per cell:
  rho_all_<ref>     Spearman(3D distance, observed distance IF^-0.5) over all valid pairs with IF > 0
                    ("all-points" accuracy of FLAMINGO), refs: admm = that cell's ADMM-completed map,
                    pooled = pooled raw contacts of all 19 cells (pseudo-bulk, independent of completion)
  rho_intra_<ref>   same, pairs inside one TAD (TADs from the ADMM population map, v002_call_tads.py)
  rho_struct        Spearman of the pairwise-distance vectors vs the admm_masked structure of the cell
  rel_dist_err      FLAMINGO's relative distance error ||R - D||^2 / ||D||^2 vs the admm_masked structure,
                    each structure scaled to unit RMS radius
  rmsd              Kabsch RMSD vs admm_masked (unit RMS radius; also the mirror image, min reported)
  rho_published     Spearman of pairwise distances vs the published Tensor-FLAMINGO structure of the same
                    cell (30 kb beads averaged into 300 kb bins), shared bins only
  curvature test    FLAMINGO's boundary test: curvature |r'' x r'| / |r'|^3 at TAD boundary bins vs bins
                    2-4 away, one-sided Mann-Whitney, all cells pooled (boundaries of that source's
                    population map)
Writes output/v002_structure_metrics_per_cell.tsv and output/v002_structure_metrics_summary.tsv.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import os

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = _REPO
EXT = os.environ.get('TFL_EXT', 'data')
O = f'{EXT}/v002_nn_flamingo'
RES = 300000
TRACES = {'admm_full': f'{ROOT}/K562_run/figures/flamingo_backbone_trace',
          'admm_masked': f'{O}/admm_masked/backbone_trace',
          'nn_raw_dna_pop': f'{O}/nn_raw_dna_pop/backbone_trace',
          'nn_x10_conv5_pop': f'{O}/nn_x10_conv5_pop/backbone_trace'}
TAD_SRC = {'admm_full': 'admm', 'admm_masked': 'admm', 'nn_raw_dna_pop': 'nn_raw_dna_pop',
           'nn_x10_conv5_pop': 'nn_x10_conv5_pop'}
I, N = 19, 161
ins = np.load(f'{ROOT}/output/v002_insulation.npz')
valid = ins['valid_bin']
vb = np.nonzero(valid)[0]
s = np.load(f'{EXT}/pipeline3/LRTC_low_res_contact_maps/low_resolution_instrumented/input_sparse.npz')
Mraw = np.zeros((I, N, N)); Mraw[tuple(s['idx'].T)] = s['val']
pooled = Mraw.sum(0); pooled = pooled + pooled.T
X = np.real(np.load(f'{EXT}/pipeline3/LRTC_low_res_contact_maps/low_resolution.npy'))
bounds = {}
for l in open(f'{ROOT}/output/v002_tad_boundaries.tsv'):
    if l.startswith('#') or l.startswith('source'):
        continue
    f = l.rstrip('\n').split('\t')
    bounds[f[0]] = np.array([int(x) for x in f[7].split(',') if x])
tad_id = np.searchsorted(bounds['admm'], np.arange(N), side='right')   # TAD index of each bin
iu = np.triu_indices(len(vb), 1)
gi, gj = vb[iu[0]], vb[iu[1]]
intra = tad_id[gi] == tad_id[gj]
intra &= ~np.isin(gi, bounds['admm']) & ~np.isin(gj, bounds['admm'])  # boundary bins belong to neither side


def final_coords(d, c):
    f = f'{d}/P_Cell_{c}.tsv.gz'
    if not os.path.exists(f):
        return None
    P = np.loadtxt(f, skiprows=1)
    return P[P[:, 0] == P[:, 0].max()][:, 2:5]


def unit(Y):
    Y = Y - Y.mean(0)
    return Y / np.sqrt((Y ** 2).sum(1).mean())


def kabsch_rmsd(A, B):
    best = np.inf
    for sgn in (1, -1):
        Am = A * np.array([1, 1, sgn])
        U, _, Vt = np.linalg.svd(Am.T @ B)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        best = min(best, np.sqrt(((Am @ U @ D @ Vt - B) ** 2).sum(1).mean()))
    return best


def published(c):
    a = np.loadtxt(f'{ROOT}/predictions/30kb/K562_snHi-C/FLAMINGO_Cell_{c}.txt')
    b = (a[:, 0].astype(int) * 30000) // RES
    out = np.full((N, 3), np.nan)
    for k in np.unique(b):
        out[k] = a[b == k, 1:4].mean(0)
    return out


def curvature(Y):
    d1 = np.gradient(Y, axis=0); d2 = np.gradient(d1, axis=0)
    return np.linalg.norm(np.cross(d2, d1), axis=1) / np.linalg.norm(d1, axis=1) ** 3


rows, curv = [], {}
pubs = {c: published(c) for c in range(1, I + 1)}
coords = {k: {c: final_coords(d, c) for c in range(1, I + 1)} for k, d in TRACES.items()}
for k in TRACES:
    cb, cf = [], []
    for c in range(1, I + 1):
        P = coords[k][c]
        if P is None:
            continue
        Y = unit(P[vb]); D = pdist(Y)
        r = dict(structure=k, flamingo_cell=f'Cell_{c}')
        for ref, F in (('admm', X[c - 1]), ('pooled', pooled)):
            Fs = 0.5 * (F + F.T)[gi, gj]
            ok = Fs > 0
            od = Fs[ok] ** -0.5
            r[f'rho_all_{ref}'] = spearmanr(D[ok], od)[0]
            r[f'rho_intra_{ref}'] = spearmanr(D[ok & intra], Fs[ok & intra] ** -0.5)[0]
        R0 = coords['admm_masked'][c]
        if R0 is not None:
            Y0 = unit(R0[vb]); D0 = pdist(Y0)
            r['rho_struct_vs_admm_masked'] = spearmanr(D, D0)[0]
            r['rel_dist_err_vs_admm_masked'] = ((D - D0) ** 2).sum() / (D0 ** 2).sum()
            r['rmsd_vs_admm_masked'] = kabsch_rmsd(Y, Y0)
        pub = pubs[c]
        sh = [i for i, b in enumerate(vb) if np.isfinite(pub[b]).all()]
        if len(sh) > 10:
            r['rho_published_same_cell'] = spearmanr(pdist(Y[sh]), pdist(pub[vb[sh]]))[0]
            r['n_bins_published'] = len(sh)
            oth = []
            for c2 in range(1, I + 1):
                if c2 == c:
                    continue
                p2 = pubs[c2]; sh2 = [i for i, b in enumerate(vb) if np.isfinite(p2[b]).all()]
                if len(sh2) > 10:
                    oth.append(spearmanr(pdist(Y[sh2]), pdist(p2[vb[sh2]]))[0])
            r['rho_published_other_cells_mean'] = float(np.mean(oth))
            r['published_cell_specificity'] = r['rho_published_same_cell'] - r['rho_published_other_cells_mean']
        rows.append(r)
        # curvature at boundaries of this source's population map vs bins 2-4 away (valid, contiguous runs)
        kap = np.full(N, np.nan)
        run = np.split(vb, np.nonzero(np.diff(vb) > 1)[0] + 1)
        for seg in run:
            if len(seg) >= 5:
                kap[seg] = curvature(P[seg])
        b = bounds[TAD_SRC[k]]
        fl = np.unique(np.concatenate([b + o for o in (-4, -3, -2, 2, 3, 4)]))
        fl = fl[(fl >= 0) & (fl < N) & ~np.isin(fl, b)]
        cb += list(kap[b][np.isfinite(kap[b])]); cf += list(kap[fl][np.isfinite(kap[fl])])
    if cb:
        curv[k] = (np.median(cb), np.median(cf), mannwhitneyu(cb, cf, alternative='greater').pvalue, len(cb), len(cf))

cols = list(dict.fromkeys(c for r in rows for c in r))
with open(f'{ROOT}/output/v002_structure_metrics_per_cell.tsv', 'w') as fh:
    fh.write('\t'.join(cols) + '\n')
    for r in rows:
        fh.write('\t'.join(f'{r[c]:.4f}' if isinstance(r.get(c), float) else str(r.get(c, '')) for c in cols) + '\n')
num = [c for c in cols if c not in ('structure', 'flamingo_cell', 'n_bins_published')]
with open(f'{ROOT}/output/v002_structure_metrics_summary.tsv', 'w') as fh:
    fh.write('# mean +- sd over cells; wilcoxon_p = paired signed-rank test vs admm_masked over the same cells\n')
    fh.write('structure\tn_cells\tmetric\tmean\tsd\twilcoxon_p_vs_admm_masked\n')
    for k in TRACES:
        rk = {r['flamingo_cell']: r for r in rows if r['structure'] == k}
        r0 = {r['flamingo_cell']: r for r in rows if r['structure'] == 'admm_masked'}
        for m in num:
            v = [rk[c][m] for c in rk if m in rk[c]]
            if not v:
                continue
            pv = ''
            if k != 'admm_masked' and not m.endswith('admm_masked'):
                pairs = [(rk[c][m], r0[c][m]) for c in rk if c in r0 and m in rk[c] and m in r0[c]]
                if len(pairs) >= 5:
                    pv = f'{wilcoxon(*zip(*pairs)).pvalue:.3g}'
            fh.write(f'{k}\t{len(v)}\t{m}\t{np.mean(v):.4f}\t{np.std(v):.4f}\t{pv}\n')
        if k in curv:
            mb, mf, pv, nb, nf = curv[k]
            fh.write(f'{k}\t\tcurvature_boundary_vs_flank\t{mb:.4f} vs {mf:.4f}\t\tMann-Whitney p={pv:.3g} (n={nb},{nf})\n')
print(open(f'{ROOT}/output/v002_structure_metrics_summary.tsv').read())
