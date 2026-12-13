"""v002: TAD boundaries from the generated 300 kb chr21 Hi-C maps (insulation score, Crane et al. 2015).

Sources (each a (19, N, N) IF tensor, symmetrised (X + X^T)/2 because the faithful LRTC slices are
transposed in pairs):
  pooled_raw        pooled raw input of all 19 cells (pseudo-bulk; independent of any completion)
  admm              ADMM-completed tensor (150 iterations), same coverage mask as the networks
  nn_raw_dna_pop    network from raw input only (+ DNA + pooled input), out-of-fold
  nn_x10_conv5_pop  network from ADMM iterate X_10 (+ score conv + pooled input), out-of-fold
  <src>_3d          contact map of the FLAMINGO backbone structure of that tensor, IF = dist^-4
                    (only when the FLAMINGO traces exist)
Population map = mean of the 19 cell maps (pooled sum for pooled_raw).

Insulation: for bin i, mean of log10(1 + IF) over the w x w square [i-w, i) x (i, i+w], w = 5 bins
(1.5 Mb); needs >= 50% of the square to be valid. Normalised: log2(IS / mean IS). Boundaries: local
minima of the normalised score (+-2 bins) with boundary strength (mean of the maxima within 5 bins on
each side minus the minimum) >= 0.1. Bins with no read in any cell are invalid.

Writes output/v002_tad_boundaries.tsv (population boundaries per source), output/v002_tad_per_cell.tsv
(per-cell boundary counts and agreement with the ADMM cell), output/v002_insulation.npz, and BED files
for HOMER in <ext>/v002_nn_flamingo/tads/.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import glob
import os

import numpy as np
from scipy.spatial.distance import pdist, squareform

ROOT = _REPO
EXT = os.environ.get('TFL_EXT', 'data')
O = f'{EXT}/v002_nn_flamingo'
RES, W, MINVALID, STRENGTH = 300000, 5, 0.5, 0.1
cover = np.load(f'{O}/v002_coverage_mask.npy')
s = np.load(f'{EXT}/pipeline3/LRTC_low_res_contact_maps/low_resolution_instrumented/input_sparse.npz')
I, N, _ = (int(x) for x in s['shape'])
M = np.zeros((I, N, N)); M[tuple(s['idx'].T)] = s['val']
valid_bin = (M != 0).any(axis=(0, 1)) | (M != 0).any(axis=(0, 2))


def sym(T):
    return 0.5 * (T + T.transpose(0, 2, 1))


def struct_tensor(tag):
    """(I, N, N) IF = dist^-4 of the final FLAMINGO backbone, or None."""
    d = f'{O}/{tag}/backbone_trace'
    out = np.full((I, N, N), np.nan)
    for c in range(I):
        f = f'{d}/P_Cell_{c + 1}.tsv.gz'
        if not os.path.exists(f):
            return None
        P = np.loadtxt(f, skiprows=1)
        last = P[P[:, 0] == P[:, 0].max()]
        D = squareform(pdist(last[:, 2:5]))
        with np.errstate(divide='ignore'):
            m = D ** -4.0
        m[~np.outer(valid_bin, valid_bin)] = np.nan
        np.fill_diagonal(m, np.nan)
        out[c] = m
    # put on the same overall scale as the input tensor (structure units are arbitrary)
    return out


def insulation(m):
    lm = np.log10(1 + np.clip(m, 0, None))
    lm[~np.outer(valid_bin, valid_bin)] = np.nan
    ins = np.full(N, np.nan)
    for i in range(W, N - W):
        sq = lm[i - W:i, i + 1:i + 1 + W]
        if valid_bin[i] and np.isfinite(sq).mean() >= MINVALID:
            ins[i] = np.nanmean(sq)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.log2(ins / np.nanmean(ins))


def boundaries(ins):
    b, st = [], []
    for i in range(N):
        if not np.isfinite(ins[i]):
            continue
        nb = ins[max(0, i - 2):i + 3]
        if ins[i] > np.nanmin(nb):
            continue
        L, R = ins[max(0, i - 5):i], ins[i + 1:i + 6]
        if not (np.isfinite(L).any() and np.isfinite(R).any()):
            continue
        strength = 0.5 * (np.nanmax(L) + np.nanmax(R)) - ins[i]
        if strength >= STRENGTH:
            b.append(i); st.append(strength)
    return np.array(b, int), np.array(st)


def match(a, b, tol=1):
    """fraction of boundaries in a within tol bins of one in b"""
    if len(a) == 0:
        return np.nan
    return float(np.mean([np.min(np.abs(b - x)) <= tol for x in a])) if len(b) else 0.0


X = np.real(np.load(f'{EXT}/pipeline3/LRTC_low_res_contact_maps/low_resolution.npy'))
src = {'pooled_raw': None,
       'admm': np.where(cover[None], X, np.nan),
       'nn_raw_dna_pop': np.load(f'{O}/nn_raw_dna_pop/v002_pred_tensor.npy').astype(float),
       'nn_x10_conv5_pop': np.load(f'{O}/nn_x10_conv5_pop/v002_pred_tensor.npy').astype(float)}
for tag, d3 in [('admm', 'admm_masked'), ('nn_raw_dna_pop', 'nn_raw_dna_pop'), ('nn_x10_conv5_pop', 'nn_x10_conv5_pop')]:
    T = struct_tensor(d3)
    if T is not None:
        src[f'{tag}_3d'] = T
    else:
        print('no complete FLAMINGO trace yet for', d3)

pop_ins, pop_b, cell_ins, cell_b = {}, {}, {}, {}
for k, T in src.items():
    if k == 'pooled_raw':
        Ms = sym(M)
        pop = Ms.sum(0); cells = Ms
    else:
        Ts = sym(T); cells = Ts
        pop = np.nanmean(Ts, 0)
    pop_ins[k] = insulation(pop); pop_b[k] = boundaries(pop_ins[k])
    cell_ins[k] = np.array([insulation(c) for c in cells])
    cell_b[k] = [boundaries(ci)[0] for ci in cell_ins[k]]

os.makedirs(f'{O}/tads', exist_ok=True)
ref = pop_b['admm'][0]
with open(f'{ROOT}/output/v002_tad_boundaries.tsv', 'w') as fh:
    fh.write(f'# insulation w={W} bins ({W * RES / 1e6:.1f} Mb), strength >= {STRENGTH}; population maps; '
             f'match = within 1 bin (300 kb)\n')
    fh.write('source\tn_boundaries\tn_TADs\tmedian_TAD_Mb\tfrac_matching_admm\tfrac_matching_pooled_raw\t'
             'corr_insulation_vs_admm\tboundary_bins_0based\tboundary_starts_hg19\n')
    for k, (b, st) in pop_b.items():
        sizes = np.diff(b) * RES / 1e6
        ok = np.isfinite(pop_ins[k]) & np.isfinite(pop_ins['admm'])
        r = np.corrcoef(pop_ins[k][ok], pop_ins['admm'][ok])[0, 1]
        fh.write(f'{k}\t{len(b)}\t{max(len(b) - 1, 0)}\t{np.median(sizes) if len(sizes) else np.nan:.2f}\t'
                 f'{match(b, ref):.3f}\t{match(b, pop_b["pooled_raw"][0]):.3f}\t{r:.3f}\t'
                 + ','.join(map(str, b)) + '\t' + ','.join(str(x * RES) for x in b) + '\n')
        # BED of boundary bins and of the other valid bins (background) for HOMER
        with open(f'{O}/tads/{k}_boundaries.bed', 'w') as bf:
            for x in b:
                bf.write(f'chr21\t{x * RES}\t{(x + 1) * RES}\t{k}_b{x}\t.\t+\n')
        far = [x for x in range(N) if np.isfinite(pop_ins[k][x]) and np.min(np.abs(b - x)) > 1] if len(b) else []
        with open(f'{O}/tads/{k}_background.bed', 'w') as bf:
            for x in far:
                bf.write(f'chr21\t{x * RES}\t{(x + 1) * RES}\t{k}_bg{x}\t.\t+\n')

with open(f'{ROOT}/output/v002_tad_per_cell.tsv', 'w') as fh:
    fh.write('source\tflamingo_cell\tn_boundaries\tfrac_matching_same_cell_admm\tfrac_matching_population_admm\t'
             'corr_insulation_vs_same_cell_admm\n')
    for k in cell_b:
        for c in range(I):
            a, ci, ca = cell_b[k][c], cell_ins[k][c], cell_ins['admm'][c]
            ok = np.isfinite(ci) & np.isfinite(ca)
            r = np.corrcoef(ci[ok], ca[ok])[0, 1] if ok.sum() > 5 else np.nan
            fh.write(f'{k}\tCell_{c + 1}\t{len(a)}\t{match(a, cell_b["admm"][c]):.3f}\t{match(a, ref):.3f}\t{r:.3f}\n')
np.savez(f'{ROOT}/output/v002_insulation.npz', valid_bin=valid_bin,
         **{f'pop_{k}': v for k, v in pop_ins.items()}, **{f'cell_{k}': v for k, v in cell_ins.items()})
for k, (b, st) in pop_b.items():
    print(f'{k:>22}: {len(b)} boundaries, match admm {match(b, ref):.2f}, bins {list(b)}')
