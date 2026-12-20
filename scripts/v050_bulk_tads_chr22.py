"""v050: do the chr22 TADs of Fig. 4 (network / ADMM-150 imputed maps, v035_tads_chr22.py) match bulk K562 Hi-C?

Bulk: Rao et al. 2014 (GSE63525) K562 in situ combined map, hg19, streamed with hic-straw from the public Juicebox file
  https://hicfiles.s3.amazonaws.com/hiseq/k562/in-situ/combined.hic
  KR-normalised observed at 10 kb (the file has no 30 kb level), summed 3 x 3 into the 30 kb bins of the tensors.
  Rao's own Arrowhead domains, GSE63525_K562_Arrowhead_domainlist.txt.gz (GEO), as a second, independent reference.
Bulk boundaries: the v035 insulation caller unchanged (mean log10(1 + IF) over the 10 x 10-bin square, >= 50% valid,
  log2(IS / mean), local minimum within +-3 bins, strength >= 0.1). Valid bins = v035 valid bins (raw read in some cell)
  that also have bulk coverage, so the bulk caller sees the same bins as the single-cell caller.
Arrowhead boundaries: every domain start and end, as the 30 kb bin holding it (nested domains share many).
Match = a boundary within 1 bin (30 kb) of a reference boundary. Chance = query boundaries circularly shifted over the
  valid bins (1000 draws), as v035.
Writes output/v050_bulk_tads_chr22.tsv (one row per query set x reference), output/v050_bulk_boundaries_chr22.tsv and
output/v050_bulk_chr22_30kb.npz (bulk matrix, insulation, valid).
Usage: python v050_bulk_tads_chr22.py [--refetch]
"""
import gzip
import os
import sys
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = f'{ROOT}/output'
HIC = 'https://hicfiles.s3.amazonaws.com/hiseq/k562/in-situ/combined.hic'
ARROW = ('https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63525/suppl/'
         'GSE63525_K562_Arrowhead_domainlist.txt.gz')
RES, N, W, MINVALID, STRENGTH, NB, TOL = 30000, 1711, 10, 0.5, 0.1, 3, 1
CACHE = f'{O}/v050_bulk_chr22_30kb.npz'

# v035_tads_chr22.npz (212 MB, not in the repository) or its extract with the arrays used here
_SC = f'{O}/v035_tads_chr22.npz'
sc = np.load(_SC if os.path.exists(_SC) else f'{O}/v050_v035_insulation_chr22.npz')
valid_sc = sc['valid']

# ---------------------------------------------------------------- bulk matrix
if os.path.exists(CACHE) and '--refetch' not in sys.argv:
    B = np.load(CACHE)['bulk']
else:
    import hicstraw
    f = hicstraw.HiCFile(HIC)
    print('genome', f.getGenomeID(), 'resolutions', f.getResolutions())
    name = '22' if '22' in [c.name for c in f.getChromosomes()] else 'chr22'
    mzd = f.getMatrixZoomData(name, name, 'observed', 'KR', 'BP', 10000)
    B = np.zeros((N, N))
    step = 5_000_000                      # fetch in 5 Mb row blocks, columns up to +1.5 Mb past the block
    for s in range(0, N * RES, step):
        e = min(s + step, N * RES) - 1
        for r in mzd.getRecords(s, e, s, min(e + 1_500_000, N * RES - 1)):
            if not np.isfinite(r.counts):
                continue
            i, j = r.binX // RES, r.binY // RES
            if i < N and j < N:
                B[i, j] += r.counts
                if r.binX != r.binY:
                    B[j, i] += r.counts
        print(f'  fetched to {e / 1e6:.0f} Mb', flush=True)
    # 3x3 sums double-count nothing: each 10 kb record lands in exactly one 30 kb cell (mirrored once off-diagonal);
    # records whose two ends fall in the same 30 kb bin but different 10 kb bins were mirrored onto the same cell
    # (B[i, i] += twice), which only affects the diagonal, unused by the insulation square.

bulk_cov = (B > 0).sum(1) > 0
valid = valid_sc & bulk_cov
VV = np.outer(valid, valid)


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
        if np.isfinite(L).any() and np.isfinite(R).any():
            if 0.5 * (np.nanmax(L) + np.nanmax(R)) - ins[i] >= STRENGTH:
                b.append(i)
    return np.array(b, int)


ins_bulk = insulation(B)
b_bulk = boundaries(ins_bulk)
np.savez_compressed(CACHE, bulk=B, ins_bulk=ins_bulk, valid=valid)

# ---------------------------------------------------------------- Arrowhead
ap = f'{O}/v050_GSE63525_K562_Arrowhead_domainlist.txt.gz'
if not os.path.exists(ap):
    urllib.request.urlretrieve(ARROW, ap)
arrow = set()
for l in gzip.open(ap, 'rt'):
    t = l.split('\t')
    if t[0] in ('22', 'chr22'):
        arrow.update((int(t[1]) // RES, min(int(t[2]) // RES, N - 1)))
b_arrow = np.array(sorted(arrow), int)

# ---------------------------------------------------------------- single-cell / imputed boundary sets (v035)
rows = [l.rstrip('\n').split('\t') for l in open(f'{O}/v035_tads_chr22_boundaries.tsv')][1:]


def bset(mp, method, shared_only=False):
    return np.array(sorted(int(r[2]) for r in rows if r[0] == mp and r[1] == method and (not shared_only or r[5] == '1')),
                    int)


vb = np.nonzero(valid)[0]
rng = np.random.default_rng(0)


def match(q, ref):
    q = q[valid[q]] if len(q) else q
    if not len(q) or not len(ref):
        return np.nan, np.nan, np.nan, 0
    obs = np.mean([np.min(np.abs(ref - x)) <= TOL for x in q])
    pos = np.searchsorted(vb, q); ch = []
    for _ in range(1000):
        sh = vb[(pos + rng.integers(len(vb))) % len(vb)]
        ch.append(np.mean([np.min(np.abs(ref - x)) <= TOL for x in sh]))
    ch = np.array(ch)
    return obs, ch.mean(), (np.sum(ch >= obs) + 1) / (len(ch) + 1), len(q)


queries = {'shared_pop (Fig. 4 TADs)': bset('pop', 'admm', True), 'admm_pop': bset('pop', 'admm'),
           'net_pop': bset('pop', 'net')}
out = []
for ref_name, ref in (('bulk_insulation', b_bulk), ('arrowhead', b_arrow)):
    for qn, q in queries.items():
        obs, ch, p, n = match(q, ref)
        out.append((qn, ref_name, n, len(ref), obs, ch, p))
    # reverse direction: fraction of bulk boundaries recovered by the Fig. 4 shared set
    obs, ch, p, n = match(ref, queries['shared_pop (Fig. 4 TADs)'])
    out.append((f'{ref_name} -> shared_pop', 'shared_pop', n, len(queries['shared_pop (Fig. 4 TADs)']), obs, ch, p))
    for method in ('admm', 'net'):
        v = [match(bset(f'cell{c}', method), ref) for c in range(1, 20)]
        o = np.array([x[0] for x in v]); c_ = np.array([x[1] for x in v])
        out.append((f'{method}_single_cells (median of 19)', ref_name, int(np.median([x[3] for x in v])), len(ref),
                    float(np.median(o)), float(np.median(c_)), np.nan))

ok = np.isfinite(ins_bulk)
corr = {k: np.corrcoef(ins_bulk[ok & np.isfinite(sc[f'ins_{k}_pop'])],
                       sc[f'ins_{k}_pop'][ok & np.isfinite(sc[f'ins_{k}_pop'])])[0, 1] for k in ('admm', 'net')}
with open(f'{O}/v050_bulk_tads_chr22.tsv', 'w') as fh:
    fh.write(f'# chr22 30 kb; bulk = Rao 2014 K562 combined KR 10 kb summed to 30 kb; {valid.sum()} valid bins; '
             f'match within {TOL} bin; chance = circular shift over valid bins (1000 draws); p = P(chance >= observed)\n')
    fh.write(f'# insulation Pearson r, bulk vs population: admm {corr["admm"]:.3f}, net {corr["net"]:.3f}\n')
    fh.write('query\treference\tn_query\tn_reference\tfrac_matched\tfrac_chance\tp\n')
    for r in out:
        fh.write('\t'.join(str(x) if not isinstance(x, float) else f'{x:.4f}' for x in r) + '\n')
with open(f'{O}/v050_bulk_boundaries_chr22.tsv', 'w') as fh:
    fh.write('source\tbin\tpos_hg19\n')
    for nm, bb in (('bulk_insulation', b_bulk), ('arrowhead', b_arrow)):
        for b in bb:
            fh.write(f'{nm}\t{b}\t{b * RES}\n')
print(open(f'{O}/v050_bulk_tads_chr22.tsv').read())
