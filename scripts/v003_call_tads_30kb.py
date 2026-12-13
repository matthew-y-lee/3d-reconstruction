"""v003: TAD boundaries at 30 kb on K562 chr21 (insulation score, Crane et al. 2015).

Sources:
  admm_hr        ADMM-completed 30 kb tensor (LRTC_high_res_contact_maps/high_resolution.npy), symmetrised;
                 identical input for every v003 structure (the networks predict only 300 kb)
  <tag>_3d       contact map of the 30 kb Tensor-FLAMINGO structure, IF = dist^-4 (structure scaled to
                 unit RMS radius first): admm_full, admm_masked, nn_raw_dna_pop, nn_x10_conv5_pop
                 (v003_tflamingo_30kb.R) and published (predictions/30kb/K562_snHi-C)
Population map = mean of the 19 cell maps.
Insulation: mean log10(1 + IF) over the w x w square, w = 10 bins (300 kb), >= 50% valid; log2(IS/mean).
Boundaries: local minima within +-3 bins with strength >= 0.1 (as v002, scaled to 30 kb).
Valid bins = bins with a raw read in some cell. frag_id k of a structure = matrix row k-1.
Also: distance from every v002 300 kb network/ADMM boundary to the nearest 30 kb admm_hr boundary.
Writes output/v003_tad_boundaries_30kb.tsv, output/v003_insulation_30kb.npz and BED files in
<ext>/v003_tflamingo_30kb/tads/ (boundary bins; background = valid bins > 2 bins from a boundary).
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import os

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import binomtest

ROOT = _REPO
EXT = os.environ.get('TFL_EXT', 'data')
O = f'{EXT}/v003_tflamingo_30kb'
HR = f'{EXT}/pipeline3/LRTC_high_res_contact_maps'
RES, W, MINVALID, STRENGTH, NB = 30000, 10, 0.5, 0.1, 3
I = 19
s = np.load(f'{HR}/high_resolution_instrumented/input_sparse.npz')
N = int(s['shape'][1])
valid = np.zeros(N, bool); valid[s['idx'][:, 1]] = True; valid[s['idx'][:, 2]] = True
VV = np.outer(valid, valid)
STRUCT = {t: f'{O}/{t}' for t in ('admm_full', 'admm_masked', 'nn_raw_dna_pop', 'nn_x10_conv5_pop')}
STRUCT['published'] = f'{ROOT}/predictions/30kb/K562_snHi-C'


def load_struct(tag, c):
    f = f'{STRUCT[tag]}/Cell_{c}.txt' if tag != 'published' else f'{STRUCT[tag]}/FLAMINGO_Cell_{c}.txt'
    if not os.path.exists(f):
        return None
    a = np.loadtxt(f, skiprows=1 if tag != 'published' else 0)
    P = np.full((N, 3), np.nan); P[a[:, 0].astype(int) - 1] = a[:, 1:4]
    return P


def struct_map(P):
    Y = P - np.nanmean(P, 0); Y /= np.sqrt(np.nanmean((Y ** 2).sum(1)))
    ok = np.isfinite(Y).all(1)
    m = np.full((N, N), np.nan)
    D = squareform(pdist(Y[ok]))
    with np.errstate(divide='ignore'):
        m[np.ix_(ok, ok)] = D ** -4.0
    np.fill_diagonal(m, np.nan)
    return m


def insulation(m):
    lm = np.log10(1 + np.clip(m, 0, None)); lm[~VV] = np.nan
    ins = np.full(N, np.nan)
    for i in range(W, N - W):
        sq = lm[i - W:i, i + 1:i + 1 + W]
        if valid[i] and np.isfinite(sq).mean() >= MINVALID:
            ins[i] = np.nanmean(sq)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.log2(ins / np.nanmean(ins))


def boundaries(ins):
    b = []
    for i in range(N):
        if not np.isfinite(ins[i]) or ins[i] > np.nanmin(ins[max(0, i - NB):i + NB + 1]):
            continue
        L, R = ins[max(0, i - 10):i], ins[i + 1:i + 11]
        if np.isfinite(L).any() and np.isfinite(R).any() and 0.5 * (np.nanmax(L) + np.nanmax(R)) - ins[i] >= STRENGTH:
            b.append(i)
    return np.array(b, int)


def match(a, b, tol):
    return float(np.mean([np.min(np.abs(b - x)) <= tol for x in a])) if len(a) and len(b) else np.nan


X = np.load(f'{HR}/high_resolution.npy', mmap_mode='r')
pops = {}
acc = np.zeros((N, N))
for c in range(I):
    acc += 0.5 * (X[c] + X[c].T)
pops['admm_hr'] = acc / I
for tag in STRUCT:
    ms = []
    for c in range(1, I + 1):
        P = load_struct(tag, c)
        if P is None:
            break
        ms.append(struct_map(P))
    if len(ms) == I:
        pops[f'{tag}_3d'] = np.nanmean(ms, 0)
    else:
        print(f'{tag}: only {len(ms)} cells, skipped')
ins = {k: insulation(m) for k, m in pops.items()}
bnd = {k: boundaries(v) for k, v in ins.items()}
ref = bnd['admm_hr']
os.makedirs(f'{O}/tads', exist_ok=True)
with open(f'{ROOT}/output/v003_tad_boundaries_30kb.tsv', 'w') as fh:
    fh.write(f'# 30 kb insulation, w={W} bins ({W * RES / 1e3:.0f} kb), local min +-{NB} bins, strength >= {STRENGTH}; '
             f'{valid.sum()} valid bins; match = within 1 / 3 bins of an admm_hr boundary\n')
    fh.write('source\tn_boundaries\tmedian_TAD_kb\tmatch_admm_hr_1bin\tmatch_admm_hr_3bin\tcorr_insulation_vs_admm_hr\tboundary_bins_0based\n')
    for k, b in bnd.items():
        ok = np.isfinite(ins[k]) & np.isfinite(ins['admm_hr'])
        r = np.corrcoef(ins[k][ok], ins['admm_hr'][ok])[0, 1]
        sz = np.diff(b) * RES / 1e3
        fh.write(f'{k}\t{len(b)}\t{np.median(sz) if len(sz) else np.nan:.0f}\t{match(b, ref, 1):.3f}\t{match(b, ref, 3):.3f}\t'
                 f'{r:.3f}\t' + ','.join(map(str, b)) + '\n')
        with open(f'{O}/tads/{k}_boundaries.bed', 'w') as bf:
            for x in b:
                bf.write(f'chr21\t{x * RES}\t{(x + 1) * RES}\t{k}_b{x}\t.\t+\n')
        with open(f'{O}/tads/{k}_background.bed', 'w') as bf:
            for x in range(N):
                if np.isfinite(ins[k][x]) and (len(b) == 0 or np.min(np.abs(b - x)) > 2):
                    bf.write(f'chr21\t{x * RES}\t{(x + 1) * RES}\t{k}_bg{x}\t.\t+\n')
    # v002 300 kb boundaries vs the 30 kb ADMM boundaries: distance from the 300 kb bin to the nearest 30 kb boundary
    fh.write('#\n# v002 300 kb population boundaries: distance (kb) from the 300 kb boundary bin to the nearest 30 kb '
             'admm_hr boundary (0 = inside the bin); fraction within the bin or 1 bin either side\n')
    pos = ref * RES + RES // 2
    v3 = np.nonzero(np.load(f'{ROOT}/output/v002_insulation.npz')['valid_bin'])[0]

    def dist300(x):
        lo, hi = x * 300000, (x + 1) * 300000
        return 0 if ((pos >= lo) & (pos < hi)).any() else min(abs(pos - lo).min(), abs(pos - hi).min()) / 1e3
    chance_in = np.mean([dist300(x) == 0 for x in v3]); chance_nb = np.mean([dist300(x) <= 300 for x in v3])
    fh.write(f'# chance (all {len(v3)} valid 300 kb bins): {chance_in:.3f} contain a 30 kb boundary, {chance_nb:.3f} within 1 bin\n')
    fh.write('v002_source\tn\tmedian_dist_kb\tfrac_containing\tfrac_within_300kb_neighbourhood\tbinomial_p_containing_vs_chance\n')
    for l in open(f'{ROOT}/output/v002_tad_boundaries.tsv'):
        if l.startswith('#') or l.startswith('source'):
            continue
        f = l.rstrip('\n').split('\t'); b3 = [int(x) for x in f[7].split(',') if x]
        d = np.array([dist300(x) for x in b3])
        pb = binomtest(int((d == 0).sum()), len(d), chance_in, alternative='greater').pvalue
        fh.write(f'{f[0]}\t{len(d)}\t{np.median(d):.0f}\t{np.mean(d == 0):.3f}\t{np.mean(d <= 300):.3f}\t{pb:.3g}\n')
np.savez(f'{ROOT}/output/v003_insulation_30kb.npz', valid_bin=valid, **{f'pop_{k}': v for k, v in ins.items()})
print(open(f'{ROOT}/output/v003_tad_boundaries_30kb.tsv').read())
