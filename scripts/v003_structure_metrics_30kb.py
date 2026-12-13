"""v003: metrics of the 30 kb Tensor-FLAMINGO structures (K562 chr21), as in v002 at 300 kb.

Structures (v003_tflamingo_30kb.R; all share the same ADMM 30 kb intra-domain structures per cell and
differ only in the 300 kb backbone): admm_full, admm_masked, nn_raw_dna_pop, nn_x10_conv5_pop; plus
admm_pipeline (the original pipeline run, pipeline3/Tensor-FLAMINGO_results: same inputs as admm_full,
independent random domains/backbone = run-to-run noise floor) and published (predictions/30kb).
Valid bins only (raw read in some cell); frag_id k = row k-1; each structure scaled to unit RMS radius.
Per cell:
  rho_all / rho_intra / rho_local / rho_long   Spearman(3D distance, IF^-0.5 of that cell's ADMM 30 kb map)
        over pairs with IF > 0: all pairs, pairs inside one admm_hr 30 kb TAD (boundary bins excluded),
        pairs <= 10 bins apart (inside the reach of one 300 kb domain), pairs > 10 bins apart
  rho_struct / rel_dist_err / rmsd vs admm_masked (shared beads), long-range rho_struct (> 10 bins)
  rho_published_same_cell, other-cells mean, specificity (same - other)
  curvature at admm_hr 30 kb boundaries vs bins 2-4 away (pooled over cells, one-sided Mann-Whitney)
FLAMINGO's backbone occasionally collapses for a given seed (long-range rho ~ 0 while the 30 kb domains are
fine; e.g. the pipeline's Cell 14). Such cells are kept (no seed shopping); the summary gives the median
next to the mean and counts failed backbones (rho_long_admm_hr < 0.3) per structure.
Writes output/v003_structure_metrics_30kb_per_cell.tsv and output/v003_structure_metrics_30kb_summary.tsv.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import os

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = _REPO
EXT = os.environ.get('TFL_EXT', 'data')
O = f'{EXT}/v003_tflamingo_30kb'
I = 19
SRC = {'admm_full': f'{O}/admm_full/Cell_{{}}.txt', 'admm_masked': f'{O}/admm_masked/Cell_{{}}.txt',
       'nn_raw_dna_pop': f'{O}/nn_raw_dna_pop/Cell_{{}}.txt', 'nn_x10_conv5_pop': f'{O}/nn_x10_conv5_pop/Cell_{{}}.txt',
       'admm_pipeline': f'{EXT}/pipeline3/Tensor-FLAMINGO_results/Cell_{{}}.txt',
       'published': f'{ROOT}/predictions/30kb/K562_snHi-C/FLAMINGO_Cell_{{}}.txt'}
ins = np.load(f'{ROOT}/output/v003_insulation_30kb.npz')
valid = ins['valid_bin']; N = len(valid)
for l in open(f'{ROOT}/output/v003_tad_boundaries_30kb.tsv'):
    if l.startswith('admm_hr\t'):
        bnd = np.array([int(x) for x in l.rstrip('\n').split('\t')[6].split(',')])
tad_id = np.searchsorted(bnd, np.arange(N), side='right')
X = np.load(f'{EXT}/pipeline3/LRTC_high_res_contact_maps/high_resolution.npy', mmap_mode='r')


def load(tag, c):
    f = SRC[tag].format(c)
    if not os.path.exists(f):
        return None
    a = np.loadtxt(f, skiprows=0 if tag == 'published' else 1)
    P = np.full((N, 3), np.nan); P[a[:, 0].astype(int) - 1] = a[:, 1:4]
    P[~valid] = np.nan
    return P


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


def curvature(Y):
    d1 = np.gradient(Y, axis=0); d2 = np.gradient(d1, axis=0)
    return np.linalg.norm(np.cross(d2, d1), axis=1) / np.linalg.norm(d1, axis=1) ** 3


def pair_rho(PA, PB, sel=None):
    """Spearman of pairwise distances over beads present in both (optionally only pairs > 10 bins apart)"""
    k = np.nonzero(np.isfinite(PA).all(1) & np.isfinite(PB).all(1))[0]
    dA, dB = pdist(unit(PA[k])), pdist(unit(PB[k]))
    if sel == 'long':
        iu = np.triu_indices(len(k), 1); m = (k[iu[1]] - k[iu[0]]) > 10
        dA, dB = dA[m], dB[m]
    return spearmanr(dA, dB)[0], k, dA, dB


S = {t: {c: load(t, c) for c in range(1, I + 1)} for t in SRC}
rows, curv = [], {}
for t in SRC:
    cb, cf = [], []
    for c in range(1, I + 1):
        P = S[t][c]
        if P is None:
            continue
        k = np.nonzero(np.isfinite(P).all(1))[0]
        D = pdist(unit(P[k])); iu = np.triu_indices(len(k), 1); gi, gj = k[iu[0]], k[iu[1]]
        F = np.asarray(X[c - 1]); F = 0.5 * (F + F.T)[gi, gj]; ok = F > 0; od = np.where(ok, F, 1) ** -0.5
        sep = gj - gi
        intra = (tad_id[gi] == tad_id[gj]) & ~np.isin(gi, bnd) & ~np.isin(gj, bnd)
        r = dict(structure=t, flamingo_cell=f'Cell_{c}', n_beads=len(k))
        for nm, m in (('all', ok), ('intra', ok & intra), ('local', ok & (sep <= 10)), ('long', ok & (sep > 10))):
            r[f'rho_{nm}_admm_hr'] = spearmanr(D[m], od[m])[0]
        R0 = S['admm_masked'][c]
        if R0 is not None and t != 'admm_masked':
            rs, kk, dA, dB = pair_rho(P, R0)
            r['rho_struct_vs_admm_masked'] = rs
            r['rho_struct_long_vs_admm_masked'] = pair_rho(P, R0, 'long')[0]
            r['rel_dist_err_vs_admm_masked'] = ((dA - dB) ** 2).sum() / (dB ** 2).sum()
            r['rmsd_vs_admm_masked'] = kabsch_rmsd(unit(P[kk]), unit(R0[kk]))
        if t != 'published':
            r['rho_published_same_cell'] = pair_rho(P, S['published'][c])[0]
            oth = [pair_rho(P, S['published'][c2])[0] for c2 in range(1, I + 1) if c2 != c]
            r['rho_published_other_cells_mean'] = float(np.mean(oth))
            r['published_cell_specificity'] = r['rho_published_same_cell'] - r['rho_published_other_cells_mean']
        rows.append(r)
        kap = np.full(N, np.nan)
        for seg in np.split(k, np.nonzero(np.diff(k) > 1)[0] + 1):
            if len(seg) >= 5:
                kap[seg] = curvature(P[seg])
        fl = np.unique(np.concatenate([bnd + o for o in (-4, -3, -2, 2, 3, 4)]))
        fl = fl[(fl >= 0) & (fl < N) & ~np.isin(fl, bnd)]
        cb += list(kap[bnd][np.isfinite(kap[bnd])]); cf += list(kap[fl][np.isfinite(kap[fl])])
    if cb:
        curv[t] = (np.median(cb), np.median(cf), mannwhitneyu(cb, cf, alternative='greater').pvalue, len(cb), len(cf))
    print(t, 'done', flush=True)

cols = list(dict.fromkeys(c for r in rows for c in r))
with open(f'{ROOT}/output/v003_structure_metrics_30kb_per_cell.tsv', 'w') as fh:
    fh.write('\t'.join(cols) + '\n')
    for r in rows:
        fh.write('\t'.join(f'{r[c]:.4f}' if isinstance(r.get(c), float) else str(r.get(c, '')) for c in cols) + '\n')
num = [c for c in cols if c not in ('structure', 'flamingo_cell', 'n_beads')]
with open(f'{ROOT}/output/v003_structure_metrics_30kb_summary.tsv', 'w') as fh:
    fh.write('# mean +- sd over cells; wilcoxon_p = paired signed-rank vs admm_masked over the same cells\n')
    fh.write('structure\tn_cells\tmetric\tmean\tsd\tmedian\twilcoxon_p_vs_admm_masked\n')
    r0 = {r['flamingo_cell']: r for r in rows if r['structure'] == 'admm_masked'}
    for t in SRC:
        rk = {r['flamingo_cell']: r for r in rows if r['structure'] == t}
        for m in num:
            v = [rk[c][m] for c in rk if m in rk[c]]
            if not v:
                continue
            pv = ''
            if t != 'admm_masked' and not m.endswith('admm_masked'):
                pr = [(rk[c][m], r0[c][m]) for c in rk if c in r0 and m in rk[c] and m in r0[c]]
                if len(pr) >= 5:
                    pv = f'{wilcoxon(*zip(*pr)).pvalue:.3g}'
            fh.write(f'{t}\t{len(v)}\t{m}\t{np.mean(v):.4f}\t{np.std(v):.4f}\t{np.median(v):.4f}\t{pv}\n')
        fail = [c for c in rk if rk[c]['rho_long_admm_hr'] < 0.3]
        fh.write(f'{t}\t{len(rk)}\tfailed_backbones(rho_long<0.3)\t{len(fail)}\t\t\t{",".join(fail)}\n')
        if t in curv:
            mb, mf, pv, nb, nf = curv[t]
            fh.write(f'{t}\t\tcurvature_boundary_vs_flank\t{mb:.4f} vs {mf:.4f}\t\t\tMann-Whitney p={pv:.3g} (n={nb},{nf})\n')
print(open(f'{ROOT}/output/v003_structure_metrics_30kb_summary.tsv').read())
