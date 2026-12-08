"""v042: do the chr21 structures from the 4-chromosome network and the full network recover the STORM imaging data?

Imaging: Bintu et al. 2018 (Science 362:eaau1783), K562 chr21:28-30 Mb hg38 (= chr21:29,372,390-31,322,257 hg19),
65 x 30 kb segments traced by multiplexed STORM; segment k -> 30 kb bin 978 + k (bins 979-1043), as in v005.
Imaged cells with > 50% missing segments are dropped (v005 QC).

Structures (v042_tflamingo_chr21.R; one 300 kb backbone per cell, shared by every tag):
  net4       30 kb map predicted by the v009 4-chromosome network (train chr17, 18, 19, 21)
  netfull    30 kb map predicted by the v009 full network (train chr1-19, 21)
  netval21   30 kb map from the v012 CV fold with chr21 HELD OUT (train chr18, 19, 20; val chr21; K = 9): the only
             network for which chr21 is unseen
  admm       30 kb ADMM-150 map of the pipeline (the networks' training target)
  admm_seed2 same as admm, intra-domain solve with seed 1000 + cell (FLAMINGO's own run-to-run floor)
References scored the same way (from v005): admm_pipeline (the pipeline's own run, its own backbone) and published
(the Tensor-FLAMINGO paper's structures), and 'genomic' (distance = genomic separation). chr21 is a TRAINING chromosome of both networks: this is not a held-out test.

Metrics per structure (distances between the 65 beads of the imaged region):
  storm_matched_<v> mean Spearman with the cell's 20 matched imaged cells (the Tensor-FLAMINGO paper's single-cell
                    test, paper median 0.56); matching variants <v> paper / paper_obs / pair, see the matching block
  storm_specificity_<v>  storm_matched minus the same structure scored against the other cells' matched sets
  pooled_pairs_<v>  (summary) all (structure, matched imaged cell) Spearman values pooled, as the paper's Fig. 3c
  storm_median_rho_all  median Spearman over all QC imaged cells
  storm_n_support   imaged cells with Spearman > 0.8 (paper mean 73)
  pop_rho           Spearman with the median imaged distance matrix
  pop_rho_resid     the same after removing genomic separation (log distance z-scored within each separation, both sides)
  vs_admm           Spearman with the admm structure (region only): how close the network structure is to its target
Ensemble (19 structures pooled): Spearman of the median structure distance with the median imaged distance, raw and
separation-corrected; baseline 'genomic' = separation alone.
Faithful ADMM pairs slices s and I-s (Cell_k with Cell_21-k; Cell 1 alone), so the 19 cells are about 10 independent
units: the paired tests use the 10 unit means.
Bulk Hi-C (Tensor-FLAMINGO Methods): K562 GSE63525 KR 30 kb chr21 (v005 cache); contact frequency -> distance by a
monotone decreasing transform, so the Spearman equals Spearman(3D distance, -IF). Whole chromosome, valid beads:
  acc_global    over all pairs with finite bulk IF > 0
  acc_measured  restricted to the pairs observed (Omega) in the raw input map behind the structure (FILES[k-1])
Writes output/v042_storm_chr21_per_cell.tsv, output/v042_storm_chr21_summary.tsv, output/v042_storm_chr21.npz.
"""
import os

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.environ.get("TFL_EXT", "data")
V = f'{EXT}/v042_storm_chr21'
B = f'{EXT}/v005_benchmarks'
P3 = f'{EXT}/pipeline3'
I, NS = 19, 65
REG = np.arange(979, 979 + NS)
TAGS = ['net4', 'netfull', 'netval21', 'admm', 'admm_seed2', 'admm_pipeline', 'published', 'genomic']
SRC = {t: f'{V}/{t}/Cell_{{}}.txt' for t in TAGS[:5]}
SRC['admm_pipeline'] = f'{P3}/Tensor-FLAMINGO_results/Cell_{{}}.txt'
SRC['published'] = f'{ROOT}/predictions/30kb/K562_snHi-C/FLAMINGO_Cell_{{}}.txt'
UNIT = {c: min(c, (I + 2 - c) if c > 1 else 1) for c in range(1, I + 1)}   # Cell_k ~ Cell_(21-k)
iu = np.triu_indices(NS, 1)
gsep = (iu[1] - iu[0]).astype(float)


def load(tag, c):
    if tag == 'genomic':                       # baseline: distance = genomic separation (polymer scaling only)
        return gsep.copy()
    f = SRC[tag].format(c)
    if not os.path.exists(f):
        return None
    a = np.loadtxt(f, skiprows=0 if tag == 'published' else 1)
    fid = a[:, 0].astype(int) - (0 if tag == 'published' else 1)        # published ids are 0-based
    P = np.full((REG[-1] + 1, 3), np.nan)
    k = fid <= REG[-1]
    P[fid[k]] = a[k, 1:4]
    return pdist(P[REG])                                                 # nan where a bead is missing


def rho_nan(a, b, minn=20):
    m = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[m], b[m])[0] if m.sum() >= minn else np.nan


def sep_z(d):
    """log distance z-scored within each genomic separation (removes the polymer scaling)."""
    z = np.full_like(d, np.nan)
    ld = np.log(d)
    for s in np.unique(gsep):
        m = (gsep == s) & np.isfinite(ld)
        if m.sum() > 2:
            z[m] = (ld[m] - ld[m].mean()) / (ld[m].std() + 1e-12)
    return z


# ---------------------------------------------------------------- STORM (as v005)
storm = {}
for l in open(f'{B}/K562_chr21-28-30Mb.csv'):
    f = l.strip().split(',')
    if len(f) != 5 or not f[0].isdigit():
        continue
    storm.setdefault(int(f[0]), {})[int(f[1])] = [float(x) for x in f[2:]]
Sx = np.array([[storm[k].get(s, [np.nan] * 3) for s in range(1, NS + 1)] for k in sorted(storm)])
keep = np.isnan(Sx[:, :, 0]).mean(1) <= 0.5
SD = np.array([pdist(x) for x in Sx[keep]])
storm_med = np.nanmedian(SD, axis=0)
storm_med_z = sep_z(storm_med)
print('STORM cells', len(keep), 'QC kept', keep.sum())

# ---------------------------------------------------------------- matched STORM cells (paper protocol)
# Tensor-FLAMINGO (Nat Commun 2025) Methods: for each snHi-C cell, the 20 QC STORM structures with the highest
# correlation to the cell's INPUT snHi-C contact map are its matched benchmark structures; every method's structure
# for that cell is scored by Spearman against the same 20.
# Which input belongs to which structure: the pipeline stacks the input files in file-name order
# (high_resolution_input_file_index.csv: slice 0 = Cell_1, 1 = Cell_10, ..., 10 = Cell_19, 11 = Cell_2, ...) and
# Extract_matrix_from_LRTC.py writes slice s as structure Cell_(s+1). So structure Cell_k is driven by the raw map
# of file FILES[k-1], not raw Cell_k. Primary ('paper'): that raw 30 kb count map, region pairs, Spearman of counts
# with -distance over all pairs (zeros included), snHi-C cells with >= MINC region contacts. Sensitivity:
# 'paper_obs' = observed pairs only; 'pair' = v005 (transformed input of slices s and I-s, observed pairs), which
# credits each structure with its faithful-ADMM partner's input.
MINC = 10
FILES = [l.strip().split(',')[1].replace('RawCount_', '') for l in
         open(f'{P3}/LRTC_high_res_contact_maps/high_resolution_input_file_index.csv') if l[0].isdigit()]
raw_in = {}
for c in range(1, I + 1):
    M = np.loadtxt(f'{P3}/highres_contact_maps/chr21/{FILES[c - 1]}')[np.ix_(REG, REG)]
    if np.allclose(np.tril(M, -1), 0):
        M = M + np.triu(M, 1).T
    raw_in[c] = M[iu]
_sp = np.load(f'{P3}/LRTC_high_res_contact_maps/high_resolution_instrumented/input_sparse.npz')
idx, val = _sp['idx'], _sp['val']
inreg = np.isin(idx[:, 1], REG) & np.isin(idx[:, 2], REG)
Min = np.zeros((I, NS, NS))
Min[idx[inreg, 0], idx[inreg, 1] - REG[0], idx[inreg, 2] - REG[0]] = val[inreg]
pair_in = {}
for c in range(1, I + 1):
    T_ = sum(Min[m] for m in {c - 1, (I - c + 1) % I})
    pair_in[c] = (0.5 * (T_ + T_.T))[iu]


def top20(t, obs_only, minc):
    obs = t != 0
    if (t.sum() if minc else obs.sum()) < (minc or 10):
        return None
    m = obs if obs_only else np.ones_like(obs)
    r = np.array([rho_nan(-t[m], d[m], minn=5) for d in SD])
    return np.argsort(-np.nan_to_num(r, nan=-9))[:20], np.sort(np.nan_to_num(r, nan=-9))[::-1][:20]


VARIANTS = {'paper': (raw_in, False, MINC), 'paper_obs': (raw_in, True, MINC), 'pair': (pair_in, True, 0)}
MATCH, MATCH_R = {}, {}
for v, (src, oo, mc) in VARIANTS.items():
    MATCH[v], MATCH_R[v] = {}, {}
    for c in range(1, I + 1):
        res = top20(src[c], oo, mc)
        if res is not None:
            MATCH[v][c], MATCH_R[v][c] = res
    allm = np.concatenate(list(MATCH[v].values()))
    print(f'{v}: {len(MATCH[v])} snHi-C cells {sorted(MATCH[v])}; {len(allm)} matched, {len(set(allm))} unique STORM '
          f'cells; matching rho median {np.median(np.concatenate(list(MATCH_R[v].values()))):.3f}')
print('region contacts of the input behind each structure:',
      {c: int(raw_in[c].sum()) for c in range(1, I + 1)}, 'files', FILES)


def scores(d, c, d_admm):
    out = {}
    for v, match in MATCH.items():
        if c in match:
            rr = np.array([rho_nan(d, SD[s]) for s in match[c]])
            out[f'storm_matched_{v}'] = np.nanmean(rr)
            out[f'_pairs_{v}'] = rr
            oth = np.nanmean([np.nanmean([rho_nan(d, SD[s]) for s in match[c2]]) for c2 in match if c2 != c])
            out[f'storm_specificity_{v}'] = out[f'storm_matched_{v}'] - oth
    allr = np.array([rho_nan(d, x) for x in SD])
    out['storm_median_rho_all'] = float(np.nanmedian(allr))
    out['storm_n_support'] = int(np.nansum(allr > 0.8))
    out['pop_rho'] = rho_nan(d, storm_med)
    out['pop_rho_resid'] = rho_nan(sep_z(d), storm_med_z)
    out['vs_admm'] = rho_nan(d, d_admm) if d_admm is not None else np.nan
    return out


D = {t: {c: load(t, c) for c in range(1, I + 1)} for t in TAGS}

# ---------------------------------------------------------------- bulk Hi-C accuracy (whole chr21)
Hb = np.load(f'{B}/k562_bulk_chr21_30kb_KR.npy')
NB = Hb.shape[0]
valid = np.load(f'{ROOT}/output/v003_insulation_30kb.npz')['valid_bin'][:NB]
vb = np.nonzero(valid)[0]
gi, gj = np.triu_indices(len(vb), 1)
bi, bj = vb[gi], vb[gj]
hv = Hb[bi, bj]
okb = np.isfinite(hv) & (hv > 0)
omega = {}
for c in range(1, I + 1):
    Mf = np.loadtxt(f'{P3}/highres_contact_maps/chr21/{FILES[c - 1]}')
    omega[c] = ((Mf + Mf.T) > 0)[bi, bj]


def load_full(tag, c):
    if tag == 'genomic':
        return (bj - bi).astype(float)
    f = SRC[tag].format(c)
    if not os.path.exists(f):
        return None
    a = np.loadtxt(f, skiprows=0 if tag == 'published' else 1)
    fid = a[:, 0].astype(int) - (0 if tag == 'published' else 1)
    P = np.full((NB, 3), np.nan)
    k = fid < NB
    P[fid[k]] = a[k, 1:4]
    return np.linalg.norm(P[bi] - P[bj], axis=1)


BULK = {}
for t in TAGS:
    for c in range(1, I + 1):
        dd = load_full(t, c)
        if dd is None:
            continue
        m = okb & np.isfinite(dd)
        mo = m & omega[c]
        BULK[(t, c)] = {'acc_global': spearmanr(dd[m], -hv[m])[0],
                        'acc_measured': spearmanr(dd[mo], -hv[mo])[0] if mo.sum() > 10 else np.nan,
                        'n_measured': int(mo.sum())}
print('bulk Hi-C: valid beads', len(vb), 'pairs with bulk IF', int(okb.sum()))
rows = []
for t in TAGS:
    for c in range(1, I + 1):
        if D[t][c] is None:
            continue
        sc = scores(D[t][c], c, D['admm'][c])
        if t == 'genomic':
            sc = {k: v for k, v in sc.items() if not k.startswith(('pop_rho_resid', 'storm_specificity'))}
        sc.update({k: v for k, v in BULK.get((t, c), {}).items() if k != 'n_measured'})
        rows.append(dict(structure=t, cell=c, unit=UNIT[c], **sc))
METRICS = [f'storm_{k}_{v}' for v in MATCH for k in ('matched', 'specificity')] + [
    'storm_median_rho_all', 'storm_n_support', 'pop_rho', 'pop_rho_resid', 'vs_admm', 'acc_global', 'acc_measured']
with open(f'{ROOT}/output/v042_storm_chr21_per_cell.tsv', 'w') as fh:
    fh.write('structure\tcell\tunit\t' + '\t'.join(METRICS) + '\n')
    for r in rows:
        fh.write(f"{r['structure']}\t{r['cell']}\t{r['unit']}\t" +
                 '\t'.join(f"{r.get(m, np.nan):.4f}" for m in METRICS) + '\n')


def unit_means(t, m):
    u = {}
    for r in rows:
        if r['structure'] == t and np.isfinite(r.get(m, np.nan)):
            u.setdefault(r['unit'], []).append(r[m])
    return {k: np.mean(v) for k, v in u.items()}


# ensemble: median structure distance over the 19 cells vs median imaged distance
ens = {}
for t in TAGS:
    M = np.array([D[t][c] for c in range(1, I + 1) if D[t][c] is not None])
    if len(M):
        med = np.nanmedian(M, axis=0)
        ens[t] = (rho_nan(med, storm_med), rho_nan(sep_z(med), storm_med_z), len(M), med)
ens_gen = spearmanr(gsep, storm_med)[0]

with open(f'{ROOT}/output/v042_storm_chr21_summary.tsv', 'w') as fh:
    fh.write(f'# STORM QC cells {keep.sum()}/{len(keep)}; matched snHi-C cells { {v: sorted(m) for v, m in MATCH.items()} }; region bins '
             f'{REG[0]}-{REG[-1]} (30 kb); chr21 is a training chromosome of both networks\n')
    fh.write('# per-cell metrics: median / mean over cells; units = 10 transposed-pair units; p = two-sided paired '
             'Wilcoxon over unit means vs admm (and net4, netval21 vs netfull)\n')
    fh.write('structure\tmetric\tn_cells\tmedian\tmean\tunit_mean\tp_vs_admm\tp_vs_netfull\n')
    for t in TAGS:
        for m in METRICS:
            v = np.array([r[m] for r in rows if r['structure'] == t and np.isfinite(r.get(m, np.nan))])
            if not len(v):
                continue
            um = unit_means(t, m)
            p = p2 = np.nan
            for ref, name in (('admm', 'p'), ('netfull', 'p2')):
                if t == ref or (name == 'p2' and t not in ('net4', 'netval21')):
                    continue
                ur = unit_means(ref, m)
                ks = sorted(set(um) & set(ur))
                dif = np.array([um[k] - ur[k] for k in ks])
                if len(ks) >= 5 and np.any(dif != 0):
                    pv = wilcoxon(dif)[1]
                    if name == 'p':
                        p = pv
                    else:
                        p2 = pv
            fh.write(f'{t}\t{m}\t{len(v)}\t{np.median(v):.4f}\t{v.mean():.4f}\t{np.mean(list(um.values())):.4f}\t'
                     f'{p:.3g}\t{p2:.3g}\n')
    for v in MATCH:                       # pooled over all (structure, matched STORM cell) pairs, as Fig. 3c
        for t in TAGS:
            pr = np.concatenate([r[f'_pairs_{v}'] for r in rows if r['structure'] == t and f'_pairs_{v}' in r] or [[]])
            pr = pr[np.isfinite(pr)]
            if len(pr):
                fh.write(f'{t}\tpooled_pairs_{v}\t{len(pr)}\t{np.median(pr):.4f}\t{pr.mean():.4f}\t\t\t\n')
    for t, (r1, r2, n, _) in ens.items():
        fh.write(f'{t}\tensemble_median_rho\t{n}\t{r1:.4f}\t\t\t\t\n{t}\tensemble_median_rho_resid\t{n}\t{r2:.4f}\t\t\t\t\n')
    fh.write(f'genomic\tensemble_median_rho\t\t{ens_gen:.4f}\t\t\t\t\n')
np.savez(f'{ROOT}/output/v042_storm_chr21.npz', storm_med=storm_med, n_storm=keep.sum(),
         **{f'ens_{t}': v[3] for t, v in ens.items()},
         **{f'cell_{t}_{c}': D[t][c] for t in ('net4', 'netfull', 'netval21', 'admm') for c in range(1, I + 1)
            if D[t][c] is not None},
         storm_best_d=np.array([SD[MATCH['paper'][c][0]] if c in MATCH['paper'] else np.full(len(iu[0]), np.nan)
                                for c in range(1, I + 1)]),
         raw_in=np.array([raw_in[c] for c in range(1, I + 1)]),
         **{f'match_{v}_{c}': m[c] for v, m in MATCH.items() for c in m},
         **{f'pairs_{r["structure"]}_{v}_{r["cell"]}': r[f'_pairs_{v}'] for r in rows for v in MATCH
            if f'_pairs_{v}' in r})
print(open(f'{ROOT}/output/v042_storm_chr21_summary.tsv').read())
