"""v005: the benchmarks of the FLAMINGO (Wang et al. 2022, Nat Commun 13:2645) and Tensor-FLAMINGO
(Nat Commun 2025, 16:3435) papers, applied to the K562 chr21 30 kb structure sets of v003 and to the
published structures.

Structure sets (frag_id k = bin k-1): admm_full, admm_masked, nn_raw_dna_pop, nn_x10_conv5_pop (v003: same ADMM
30 kb intra-domain structures, different 300 kb backbones), admm_pipeline (original pipeline run), published.
Baseline 'genomic': distance = |i - j| (any increasing function of genomic separation gives the same Spearman).

1. STORM (Bintu et al. 2018, K562 chr21:28-30 Mb hg38 = chr21:29,372,390-31,322,257 hg19, 65 x 30 kb segments;
   segment k -> 30 kb bin 978 + k, i.e. bins 979-1043). Imaged cells with > 50% missing segments are dropped.
   a. storm_matched: for each snHi-C cell, the 20 imaged cells whose distances correlate best (Spearman) with
      the cell's input map (pipeline highres_contact_maps_transformed, observed pairs in the region,
      distance ~ -IF) are its benchmark; score = mean Spearman(predicted, imaged distances) over those 20.
      Cells with < 10 observed pairs in the region are skipped.
      Inputs of structure Cell_k = tensor input slices {k-1, I-(k-1)} (see the note in the code). Control: the same structure scored against the
      matched sets of the other cells (storm_matched_other) -> storm_matched_specificity.
   b. storm_n_support: number of QC imaged cells with Spearman(predicted, imaged) > 0.8 (paper: mean 73).
2. Bulk Hi-C (GSE63525 K562 combined_30.hic, KR, 30 kb, chr21, streamed with hicstraw):
   acc_global = Spearman(3D distance, -IF) over all pairs of valid beads with finite IF > 0;
   acc_measured = the same restricted to pairs observed in that cell's raw input (Omega).
   acc_global_gt10 / acc_measured_gt10: only pairs > 10 bins apart (beyond one 300 kb domain).
3. Curvature (FLAMINGO): kappa = |r'' x r'| / |r'|^3, normalised by the structure's median, at TAD boundaries vs
   bins 2-4 away; two-sided Mann-Whitney, pooled over cells. Boundaries: bulk K562 Arrowhead domains
   (orthogonal) and the admm_hr 30 kb boundaries of v003. The paper reports boundaries LOWER than flanks.
4. Loop anchors (FLAMINGO's ChIA-PET/Capture-C test, with bulk K562 HiCCUPS loops on chr21): for each loop and
   cell, the percentile of the anchor-anchor 3D distance among all bead pairs with the same bin separation
   (0.5 = chance, lower = closer). Per structure: mean percentile and one-sample Wilcoxon of the per-loop
   cell-averaged percentiles vs 0.5.
Writes output/v005_benchmark_papers_per_cell.tsv and output/v005_benchmark_papers_summary.tsv.
"""
import gzip
import os

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.environ.get("TFL_EXT", "data")
B = f'{EXT}/v005_benchmarks'
P3 = f'{EXT}/pipeline3'
O3 = f'{EXT}/v003_tflamingo_30kb'
I, RES = 19, 30000
SRC = {'admm_full': f'{O3}/admm_full/Cell_{{}}.txt', 'admm_masked': f'{O3}/admm_masked/Cell_{{}}.txt',
       'nn_raw_dna_pop': f'{O3}/nn_raw_dna_pop/Cell_{{}}.txt', 'nn_x10_conv5_pop': f'{O3}/nn_x10_conv5_pop/Cell_{{}}.txt',
       'admm_pipeline': f'{P3}/Tensor-FLAMINGO_results/Cell_{{}}.txt',
       'published': f'{ROOT}/predictions/30kb/K562_snHi-C/FLAMINGO_Cell_{{}}.txt'}
ins = np.load(f'{ROOT}/output/v003_insulation_30kb.npz')
valid = ins['valid_bin']; N = len(valid)
for l in open(f'{ROOT}/output/v003_tad_boundaries_30kb.tsv'):
    if l.startswith('admm_hr\t'):
        bnd_admm = np.array([int(x) for x in l.rstrip('\n').split('\t')[6].split(',')])


def load(tag, c):
    f = SRC[tag].format(c)
    if not os.path.exists(f):
        return None
    a = np.loadtxt(f, skiprows=0 if tag == 'published' else 1)
    P = np.full((N, 3), np.nan); P[a[:, 0].astype(int) - 1] = a[:, 1:4]
    P[~valid] = np.nan
    return P


S = {t: {c: load(t, c) for c in range(1, I + 1)} for t in SRC}
# Inputs behind each structure. FLAMINGO's Cell_k is tensor slice k-1 of the ADMM output (slices are stacked in
# file-name order: Cell_1, Cell_10, ..., Cell_19, Cell_2, ...), and in faithful mode output slices s and I-s are
# near-copies driven by both inputs. So the inputs of structure Cell_k = tensor input slices {k-1, I-(k-1)}.
_sp = np.load(f'{P3}/LRTC_high_res_contact_maps/high_resolution_instrumented/input_sparse.npz')
_Min = np.zeros((I, N, N)); _Min[tuple(_sp['idx'].T)] = _sp['val']
trans = {}
for c in range(1, I + 1):
    s0 = c - 1
    T_ = sum(_Min[m] for m in {s0, (I - s0) % I})
    trans[c] = 0.5 * (T_ + T_.T)
del _Min
raw = {c: (trans[c] != 0).astype(float) for c in trans}

# ---------------------------------------------------------------- bulk Hi-C (cached)
bulk_f = f'{B}/k562_bulk_chr21_30kb_KR.npy'
if not os.path.exists(bulk_f):
    import hicstraw
    url = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63525/suppl/GSE63525_K562_combined_30.hic'
    recs = None
    for ch in ('21', 'chr21'):
        try:
            recs = hicstraw.straw('observed', 'KR', url, ch, ch, 'BP', 10000)   # no 30 kb level in the file
            if recs:
                break
        except Exception as e:
            print('straw', ch, e)
    H = np.zeros((N, N)); n = np.zeros((N, N))
    for r in recs:                                   # sum the 3 x 3 10 kb KR blocks of each 30 kb pair
        i, j = r.binX // RES, r.binY // RES
        if i < N and j < N and np.isfinite(r.counts):
            H[i, j] += r.counts; n[i, j] += 1
            if i != j:
                H[j, i] += r.counts; n[j, i] += 1
    H[n == 0] = np.nan
    np.save(bulk_f, H)
H = np.load(bulk_f)
print('bulk chr21 finite pairs', np.isfinite(H).sum() // 2)

# ---------------------------------------------------------------- STORM
storm = {}
for l in open(f'{B}/K562_chr21-28-30Mb.csv'):
    f = l.strip().split(',')
    if len(f) != 5 or not f[0].isdigit():
        continue
    storm.setdefault(int(f[0]), {})[int(f[1])] = [float(x) for x in f[2:]]
NS = 65
Sx = np.array([[storm[k].get(s, [np.nan] * 3) for s in range(1, NS + 1)] for k in sorted(storm)])
keep = np.isnan(Sx[:, :, 0]).mean(1) <= 0.5
Sx = Sx[keep]
SD = np.array([pdist(x) for x in Sx])                      # (n_storm, 65*64/2), nan where a segment is missing
REG = np.arange(979, 979 + NS)
iu = np.triu_indices(NS, 1)
gsep = (iu[1] - iu[0]).astype(float)
print('STORM cells', len(keep), 'QC kept', keep.sum())


def rho_nan(a, b, minn=20):
    m = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[m], b[m])[0] if m.sum() >= minn else np.nan


match = {}
for c in range(1, I + 1):
    t = trans[c][np.ix_(REG, REG)][iu]
    obs = t != 0
    if obs.sum() < 10:
        continue
    r = np.array([rho_nan(-t[obs], d[obs], minn=5) for d in SD])
    match[c] = np.argsort(-np.nan_to_num(r, nan=-9))[:20]
print('cells with a STORM match set:', sorted(match))


def storm_scores(dpred, c):
    out = {}
    if c in match:
        out['storm_matched'] = np.nanmean([rho_nan(dpred, SD[s]) for s in match[c]])
        oth = [np.nanmean([rho_nan(dpred, SD[s]) for s in match[c2]]) for c2 in match if c2 != c]
        out['storm_matched_other'] = np.nanmean(oth)
        out['storm_matched_specificity'] = out['storm_matched'] - out['storm_matched_other']
    allr = np.array([rho_nan(dpred, d) for d in SD])
    out['storm_n_support'] = int(np.nansum(allr > 0.8))
    out['storm_median_rho_all'] = float(np.nanmedian(allr))
    return out


# ---------------------------------------------------------------- bulk accuracy helpers
vb = np.nonzero(valid)[0]
gi, gj = np.triu_indices(len(vb), 1)
bi, bj = vb[gi], vb[gj]
hv = H[bi, bj]
okb = np.isfinite(hv) & (hv > 0)
far = (bj - bi) > 10


def bulk_scores(D, c):
    om = (raw[c] + raw[c].T)[bi, bj] > 0
    out = {}
    for name, m in (('acc_global', okb), ('acc_measured', okb & om), ('acc_global_gt10', okb & far),
                    ('acc_measured_gt10', okb & om & far)):
        mm = m & np.isfinite(D)
        out[name] = spearmanr(D[mm], -hv[mm])[0] if mm.sum() > 10 else np.nan
        if name == 'acc_measured':
            out['n_measured_pairs'] = int(mm.sum())
    return out


# ---------------------------------------------------------------- TAD boundaries and loops
arrow = set()
with gzip.open(f'{B}/GSE63525_K562_Arrowhead_domainlist.txt.gz', 'rt') as fh:
    next(fh)
    for l in fh:
        f = l.split('\t')
        if f[0] in ('21', 'chr21'):
            arrow.update([int(f[1]) // RES, int(f[2]) // RES])
bnd_arrow = np.array(sorted(arrow))
loops = []
with gzip.open(f'{B}/GSE63525_K562_HiCCUPS_looplist_with_motifs.txt.gz', 'rt') as fh:
    next(fh)
    for l in fh:
        f = l.split('\t')
        if f[0] in ('21', 'chr21') and f[3] in ('21', 'chr21'):
            a = (int(f[1]) + int(f[2])) // 2 // RES; b = (int(f[4]) + int(f[5])) // 2 // RES
            if b - a >= 2 and valid[a] and valid[b]:
                loops.append((a, b))
print('Arrowhead chr21 boundaries', len(bnd_arrow), '| HiCCUPS chr21 loops used', len(loops))


def curvature(Y):
    d1 = np.gradient(Y, axis=0); d2 = np.gradient(d1, axis=0)
    return np.linalg.norm(np.cross(d2, d1), axis=1) / np.linalg.norm(d1, axis=1) ** 3


def kappa(P):
    k = np.full(N, np.nan)
    ok = np.nonzero(np.isfinite(P).all(1))[0]
    for seg in np.split(ok, np.nonzero(np.diff(ok) > 1)[0] + 1):
        if len(seg) >= 5:
            k[seg] = curvature(P[seg])
    return k / np.nanmedian(k)


def flanks(b):
    fl = np.unique(np.concatenate([b + o for o in (-4, -3, -2, 2, 3, 4)]))
    return fl[(fl >= 0) & (fl < N) & ~np.isin(fl, b)]


def loop_pct(Dm):
    out = []
    for a, b in loops:
        s = b - a
        ii = np.arange(N - s); ctrl = Dm[ii, ii + s]; ctrl = ctrl[np.isfinite(ctrl)]
        d = Dm[a, b]
        out.append(np.mean(ctrl < d) + 0.5 * np.mean(ctrl == d) if np.isfinite(d) and len(ctrl) > 20 else np.nan)
    return np.array(out)


# ---------------------------------------------------------------- run
rows, curv, lp = [], {}, {}
sets = list(SRC) + ['genomic']
for t in sets:
    cb = {'arrow': ([], []), 'admm_hr': ([], [])}
    lp[t] = []
    for c in range(1, I + 1):
        if t == 'genomic':
            dreg = gsep.copy()
            D = (bj - bi).astype(float)
            Dm = np.abs(np.subtract.outer(np.arange(N), np.arange(N))).astype(float)
            P = None
        else:
            P = S[t][c]
            if P is None:
                continue
            Y = P[REG]
            dreg = pdist(Y)                                  # nan where a bead is missing
            D = np.linalg.norm(P[bi] - P[bj], axis=1)
            Dm = squareform(pdist(np.nan_to_num(P))); bad = ~np.isfinite(P).all(1)
            Dm[bad] = np.nan; Dm[:, bad] = np.nan
        r = dict(structure=t, flamingo_cell=f'Cell_{c}')
        r.update(storm_scores(dreg, c))
        r.update(bulk_scores(D, c))
        pc = loop_pct(Dm); lp[t].append(pc)
        r['loop_anchor_percentile'] = float(np.nanmean(pc))
        rows.append(r)
        if P is not None:
            k = kappa(P)
            for name, b in (('arrow', bnd_arrow), ('admm_hr', bnd_admm)):
                fl = flanks(b)
                cb[name][0].extend(k[b][np.isfinite(k[b])]); cb[name][1].extend(k[fl][np.isfinite(k[fl])])
    if t != 'genomic':
        curv[t] = {n: (np.median(x), np.median(y), mannwhitneyu(x, y, alternative='two-sided').pvalue,
                       mannwhitneyu(x, y, alternative='less').pvalue, len(x), len(y)) for n, (x, y) in cb.items()}

cols = list(dict.fromkeys(k for r in rows for k in r))
with open(f'{ROOT}/output/v005_benchmark_papers_per_cell.tsv', 'w') as fh:
    fh.write('\t'.join(cols) + '\n')
    for r in rows:
        fh.write('\t'.join(f'{r[k]:.4f}' if isinstance(r.get(k), float) else str(r.get(k, '')) for k in cols) + '\n')

num = [k for k in cols if k not in ('structure', 'flamingo_cell', 'n_measured_pairs')]
with open(f'{ROOT}/output/v005_benchmark_papers_summary.tsv', 'w') as fh:
    fh.write(f'# STORM QC cells {keep.sum()}/{len(keep)}; STORM-matched snHi-C cells {sorted(match)}; '
             f'bulk Arrowhead chr21 boundaries {len(bnd_arrow)}; HiCCUPS chr21 loops {len(loops)}\n')
    fh.write('# median and mean over cells; wilcoxon_p = paired signed-rank vs admm_masked; '
             'paper (Tensor-FLAMINGO, K562 30 kb): storm_matched median 0.56, storm_n_support mean 73\n')
    fh.write('structure\tmetric\tn\tmedian\tmean\twilcoxon_p_vs_admm_masked\n')
    ref = {r['flamingo_cell']: r for r in rows if r['structure'] == 'admm_masked'}
    for t in sets:
        rk = {r['flamingo_cell']: r for r in rows if r['structure'] == t}
        for m in num:
            v = [rk[c][m] for c in rk if m in rk[c] and np.isfinite(rk[c][m])]
            if not v:
                continue
            pv = ''
            if t != 'admm_masked':
                pr = [(rk[c][m], ref[c][m]) for c in rk if c in ref and m in rk[c] and m in ref[c]
                      and np.isfinite(rk[c][m]) and np.isfinite(ref[c][m])]
                if len(pr) >= 5 and any(a != b for a, b in pr):
                    pv = f'{wilcoxon(*zip(*pr)).pvalue:.3g}'
            fh.write(f'{t}\t{m}\t{len(v)}\t{np.median(v):.4f}\t{np.mean(v):.4f}\t{pv}\n')
        L = np.nanmean(np.array(lp[t]), 0)
        L = L[np.isfinite(L)]
        if len(L) >= 5:
            fh.write(f'{t}\tloop_anchor_percentile_per_loop\t{len(L)}\t{np.median(L):.4f}\t{np.mean(L):.4f}\t'
                     f'one-sample Wilcoxon vs 0.5 p={wilcoxon(L - 0.5).pvalue:.3g}\n')
        for n, (mb, mf, p2, pl, nb, nf) in curv.get(t, {}).items():
            fh.write(f'{t}\tcurvature_{n}_boundary_vs_flank\t{nb},{nf}\t{mb:.4f} vs {mf:.4f}\t\t'
                     f'two-sided p={p2:.3g}; boundary<flank p={pl:.3g}\n')
print(open(f'{ROOT}/output/v005_benchmark_papers_summary.tsv').read())
