"""v035: enhancer-promoter (E-P) contacts in the chr22 30 kb structures that are reproducible in the network and the
ADMM-150 structure, against K562 annotation and CRISPRi-validated enhancer-gene pairs.

Inputs (<V>/annotations, downloaded 2026-12-08 with the user's permission):
  refGene.txt.gz                      UCSC hg19 RefSeq genes (TSS = txStart on +, txEnd on -)
  wgEncodeBroadHmmK562HMM.bed.gz      ENCODE Broad ChromHMM, K562, hg19 (Ernst et al. 2011)
  EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz
                                      K562 CRISPRi enhancer-gene benchmark (EngreitzLab/CRISPR_comparison; chr22 pairs are
                                      all from Gasperini et al. 2019), lifted to hg19 with
  hg38ToHg19.over.chain.gz            UCSC liftOver chain (point liftover, own parser)
Contact z-scores: as v035_contacts_chr22.py (z of log 3D distance among pairs at the same separation), here for
separations 2..40 bins (60 kb - 1.2 Mb). Contact = z <= -1.645; reproducible in a cell = contact in both its network
and ADMM structures.
Bins: promoter bin = holds the TSS of a RefSeq gene and overlaps ChromHMM 1_Active_Promoter; enhancer bin = >= 1 kb of
4/5_Strong_Enhancer and no active-promoter state. E-P pair = (promoter bin, enhancer bin).
Writes output/v035_ep_chr22.tsv (reproducible E-P contacts with genes), output/v035_ep_benchmark_chr22.tsv (every chr22
benchmark pair with its z in each structure), output/v035_ep_summary_chr22.tsv, and <V>/vtk/Cell<k>_<tag>_ep.vtk.
Usage: python v035_ep_chr22.py <cells...>   (e.g. $(seq 1 19))
"""
import os
import gzip
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(os.environ.get("TFL_EXT", "data"), 'v035_k562_3d')
A = f'{V}/annotations'
RES, N, DMIN, DMAX, ZC = 30000, 1711, 2, 40, -1.645
cells = [int(c) for c in sys.argv[1:]]
TAGS = [(c, t) for c in cells for t in ('admm', 'net')]

# ---- structures -> z(log distance | separation)
Z = {}
for c, t in TAGS:
    P = np.load(f'{V}/aligned/Cell{c}_{t}.npy'); z = np.full((N, N), np.nan)
    for d in range(DMIN, DMAX + 1):
        i = np.arange(N - d); ld = np.log(np.linalg.norm(P[i] - P[i + d], axis=1)); ok = np.isfinite(ld)
        z[i, i + d] = (ld - ld[ok].mean()) / ld[ok].std()
    Z[(c, t)] = np.fmin(z, z.T) if False else np.where(np.isnan(z), z.T, z)


def zs(i, j):
    return [Z[k][i, j] for k in TAGS]


# ---- annotation
hmm = defaultdict(list)
for l in gzip.open(f'{A}/wgEncodeBroadHmmK562HMM.bed.gz', 'rt'):
    f = l.split('\t')
    if f[0] == 'chr22':
        hmm[f[3]].append((int(f[1]), int(f[2])))
cov = {k: np.zeros(N) for k in ('prom', 'enh')}
for st, iv in hmm.items():
    key = 'prom' if st == '1_Active_Promoter' else 'enh' if st in ('4_Strong_Enhancer', '5_Strong_Enhancer') else None
    if key:
        for s, e in iv:
            for b in range(s // RES, min(e // RES, N - 1) + 1):
                cov[key][b] += max(0, min(e, (b + 1) * RES) - max(s, b * RES))
genes = defaultdict(set)
for l in gzip.open(f'{A}/refGene.txt.gz', 'rt'):
    f = l.split('\t')
    if f[2] != 'chr22' or not f[1].startswith('NM_'):
        continue
    tss = int(f[4]) if f[3] == '+' else int(f[5]) - 1
    genes[tss // RES].add(f[12])
prom = np.zeros(N, bool); enh = np.zeros(N, bool)
for b in genes:
    prom[b] = cov['prom'][b] > 0
enh = (cov['enh'] >= 1000) & (cov['prom'] == 0)

# ---- chain liftover hg38 -> hg19 (chr22 only)
blocks = []
with gzip.open(f'{A}/hg38ToHg19.over.chain.gz', 'rt') as fh:
    cur = None
    for l in fh:
        f = l.split()
        if not f:
            cur = None; continue
        if f[0] == 'chain':
            cur = None
            if f[2] == 'chr22' and f[7] == 'chr22' and f[4] == '+' and f[9] == '+':
                cur = [int(f[5]), int(f[10])]
            continue
        if cur is None:
            continue
        size = int(f[0]); blocks.append((cur[0], cur[0] + size, cur[1] - cur[0]))
        if len(f) == 3:
            cur[0] += size + int(f[1]); cur[1] += size + int(f[2])
blocks.sort(); bs = np.array([b[0] for b in blocks])


def lift(p):
    k = np.searchsorted(bs, p, 'right') - 1
    if k >= 0 and blocks[k][0] <= p < blocks[k][1]:
        return p + blocks[k][2]
    return None


# ---- benchmark pairs on chr22
bench = []
hdr = None
for l in gzip.open(f'{A}/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz', 'rt'):
    f = l.rstrip('\n').split('\t')
    if hdr is None:
        hdr = f; continue
    r = dict(zip(hdr, f))
    if r['chrom'] != 'chr22':
        continue
    e = lift((int(r['chromStart']) + int(r['chromEnd'])) // 2); t = lift(int(r['startTSS']))
    if e is None or t is None:
        continue
    bi, bj = sorted((e // RES, t // RES))
    z = zs(bi, bj) if DMIN <= bj - bi <= DMAX else [np.nan] * len(TAGS)
    bench.append(dict(gene=r['measuredGeneSymbol'], element_hg19=f'chr22:{e - 250}-{e + 250}', tss_hg19=t, bin_e=e // RES,
                      bin_tss=t // RES, sep_bins=bj - bi, regulated=r['Regulated'], effect=float(r['EffectSize']),
                      reference=r['Reference'], z=z))
with open(f'{ROOT}/output/v035_ep_benchmark_chr22.tsv', 'w') as fh:
    fh.write('gene\telement_hg19_mid500\ttss_hg19\tbin_element\tbin_tss\tsep_bins\tregulated\teffect_size\treference\t'
             + '\t'.join(f'z_{t}_cell{c}' for c, t in TAGS) + '\t' + '\t'.join(f'rep_cell{c}' for c in cells)
             + '\tn_cells_reproducible\n')
    for b in bench:
        z = b['z']; rep = [int(z[2 * k] <= ZC and z[2 * k + 1] <= ZC) for k in range(len(cells))]
        rep.append(sum(rep))
        fh.write(f"{b['gene']}\t{b['element_hg19']}\t{b['tss_hg19']}\t{b['bin_e']}\t{b['bin_tss']}\t{b['sep_bins']}\t"
                 f"{b['regulated']}\t{b['effect']:.4f}\t{b['reference']}\t" + '\t'.join(f'{x:.3f}' for x in z) + '\t'
                 + '\t'.join(map(str, rep)) + '\n')

# ---- all pairs: reproducible contacts and E-P enrichment (distance-matched)
rows, summ = [], []
iu, ju = [], []
for d in range(DMIN, DMAX + 1):
    i = np.arange(N - d); iu.append(i); ju.append(i + d)
I, J = np.concatenate(iu), np.concatenate(ju)
ZZ = np.array([Z[k][I, J] for k in TAGS]).T
ok = np.isfinite(ZZ).all(1); I, J, ZZ = I[ok], J[ok], ZZ[ok]
C = ZZ <= ZC
ep = (prom[I] & enh[J]) | (enh[I] & prom[J])
sep = J - I
for k, c in enumerate(cells):
    rep = C[:, 2 * k] & C[:, 2 * k + 1]
    # expected E-P fraction among reproducible contacts if contacts kept the separation mix but ignored annotation
    exp = sum(rep[sep == d].sum() * ep[sep == d].mean() for d in np.unique(sep))
    summ.append((f'cell{c}', int(rep.sum()), int((rep & ep).sum()), exp, (rep & ep).sum() / max(exp, 1e-9)))
    for tag_k, tag in ((2 * k, 'admm'), (2 * k + 1, 'net')):
        cc = C[:, tag_k]; e_ = sum(cc[sep == d].sum() * ep[sep == d].mean() for d in np.unique(sep))
        summ.append((f'cell{c}_{tag}_only_structure', int(cc.sum()), int((cc & ep).sum()), e_, (cc & ep).sum() / max(e_, 1e-9)))
REP = np.array([C[:, 2 * k] & C[:, 2 * k + 1] for k in range(len(cells))]).T   # pairs x cells
nrep = REP.sum(1)
for r in np.nonzero(nrep > 0)[0]:
    if not ep[r]:
        continue
    i, j = I[r], J[r]; pb, eb = (i, j) if prom[i] else (j, i)
    rows.append((pb, eb, (j - i) * 30, ','.join(sorted(genes[pb])), int(nrep[r]), float(ZZ[r, 0::2].mean()),
                 float(ZZ[r, 1::2].mean())))
rows.sort(key=lambda r: (-r[4], (r[5] + r[6]) / 2))
# null for the per-pair cell count: same separation, any annotation
null_n = {d: np.bincount(nrep[sep == d], minlength=len(cells) + 1) / (sep == d).sum() for d in np.unique(sep)}
with open(f'{ROOT}/output/v035_ep_chr22.tsv', 'w') as fh:
    fh.write('# E-P contacts (active-promoter bin with RefSeq TSS x strong-enhancer bin, ChromHMM K562) reproducible in the '
             f'network and ADMM structures of at least one of {len(cells)} cells; sorted by the number of such cells; '
             'p_ge = fraction of all pairs at the same separation reproducible in at least as many cells\n')
    fh.write('promoter_bin\tenhancer_bin\tsep_kb\tgenes\tn_cells_reproducible\tmean_z_admm\tmean_z_net\tp_ge\n')
    for r in rows:
        pge = null_n[r[2] // 30][r[4]:].sum()
        fh.write('\t'.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in r) + f'\t{pge:.4f}\n')
tot = [sum(x[k] for x in summ if x[0].startswith('cell') and x[0][4:].isdigit()) for k in (1, 2, 3)]
summ.append(('all_cells_reproducible', tot[0], tot[1], tot[2], tot[1] / max(tot[2], 1e-9)))
for tg in ('admm', 'net'):
    t_ = [sum(x[k] for x in summ if x[0].endswith(f'_{tg}_only_structure')) for k in (1, 2, 3)]
    summ.append((f'all_cells_{tg}_structure', t_[0], t_[1], t_[2], t_[1] / max(t_[2], 1e-9)))
with open(f'{ROOT}/output/v035_ep_summary_chr22.tsv', 'w') as fh:
    fh.write(f'# separations {DMIN}-{DMAX} bins; promoter bins {prom.sum()}, enhancer bins {enh.sum()}; E-P pairs '
             f'{ep.sum()} of {len(ep)}; expected = distance-matched E-P fraction x contacts\n')
    fh.write('set\tn_contacts\tn_EP\texpected_EP\tenrichment\n')
    for s in summ:
        fh.write(f'{s[0]}\t{s[1]}\t{s[2]}\t{s[3]:.1f}\t{s[4]:.2f}\n')
# ---- VTK of highlighted beads: benchmark positives (testable) and the top reproducible E-P contacts in all four
hl = [(b['bin_e'], b['bin_tss']) for b in bench if b['regulated'] == 'TRUE' and DMIN <= b['sep_bins'] <= DMAX]
hl += [(r[1], r[0]) for r in rows][:2]
hl = list(dict.fromkeys(hl))[:9]
for c, t in TAGS:
    P = np.load(f'{V}/aligned/Cell{c}_{t}.npy'); pts, ids = [], []
    for pid, (e, p) in enumerate(hl):
        for b in (e, p):
            if np.isfinite(P[b]).all():
                pts.append(P[b]); ids.append(pid)
    with open(f'{V}/vtk/Cell{c}_{t}_ep.vtk', 'w') as f:
        f.write(f'# vtk DataFile Version 3.0\nEP anchors\nASCII\nDATASET POLYDATA\nPOINTS {len(pts)} float\n')
        np.savetxt(f, np.array(pts), fmt='%.5f')
        f.write(f'VERTICES {len(pts)} {2 * len(pts)}\n' + ''.join(f'1 {i}\n' for i in range(len(pts))))
        f.write(f'POINT_DATA {len(pts)}\nSCALARS bin float 1\nLOOKUP_TABLE default\n'); np.savetxt(f, ids, fmt='%d')
with open(f'{V}/vtk/ep_highlight_pairs.tsv', 'w') as f:
    f.write('pair_id\tenhancer_bin\tpromoter_bin\n' + ''.join(f'{k}\t{e}\t{p}\n' for k, (e, p) in enumerate(hl)))
print(open(f'{ROOT}/output/v035_ep_summary_chr22.tsv').read())
print(open(f'{ROOT}/output/v035_ep_benchmark_chr22.tsv').read().split('\n')[0])
for l in open(f'{ROOT}/output/v035_ep_benchmark_chr22.tsv'):
    if '\tTRUE\t' in l:
        print(l.rstrip())
print('highlight', hl)
print('\n'.join(open(f'{ROOT}/output/v035_ep_chr22.tsv').read().split('\n')[:14]))
print('null P(n_cells >= k), all separations pooled:', np.round(np.cumsum(np.bincount(nrep, minlength=len(cells) + 1)[::-1])[::-1] / len(nrep), 4)[:8])
