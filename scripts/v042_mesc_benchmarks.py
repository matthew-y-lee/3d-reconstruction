"""v042 mESC: benchmark contact maps for chr19 at 30 kb (mm10), as used by Tensor-FLAMINGO (Nat Commun 2025) for its
mESC predictions.

  hic_atacpalm  GSE126112 (Xie et al. 2020, the 3D ATAC-PALM series): in situ Hi-C of CTCF-AID mESC, untreated (UT),
                GSE126112_CTCF-UT.hic, KR, streamed with hicstraw at 10 kb and summed 3 x 3 into 30 kb
  hic_4dn       4DN 4DNFI5IAH9H1 (GRCm38, mESC bulk Hi-C), same procedure
  gam           GSE64881 (Beagrie et al. 2017) chr19 30 kb NPMI matrix (mm9); every mm9 30 kb bin is lifted to mm10
                by its midpoint (UCSC mm9ToMm10 chain), kept only if it stays on chr19 and lands in a unique mm10 bin
Writes $E/v042_mesc/bench/{hic_atacpalm,hic_4dn,gam}_chr19_30kb.npy (N x N, NaN = no data; Hi-C KR counts, GAM NPMI).
    python v042_mesc_benchmarks.py          (needs hicstraw: ~/miniforge3/envs/nndl_hw1)
"""
import gzip
import os
import subprocess

import numpy as np

EXT = os.path.join(os.environ.get("TFL_EXT", "data"), 'v042_mesc/bench')
RES, CH = 30000, 'chr19'
N = 61431566 // RES + 1
URL = {'hic_atacpalm': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126112/suppl/GSE126112_CTCF-UT.hic',
       'hic_4dn': 'https://data.4dnucleome.org/files-processed/4DNFI5IAH9H1/@@download/4DNFI5IAH9H1.hic'}


def stream(url):
    import hicstraw
    if '4dnucleome' in url:                        # portal redirects to a signed S3 URL
        url = subprocess.run(['curl', '-sIL', '-o', '/dev/null', '-w', '%{url_effective}', url],
                             capture_output=True, text=True).stdout.strip()
    recs = None
    for ch in (CH, CH[3:]):
        try:
            recs = hicstraw.straw('observed', 'KR', url, ch, ch, 'BP', 10000)
            if recs:
                break
        except Exception as e:
            print('straw', ch, e)
    H = np.zeros((N, N)); n = np.zeros((N, N))
    for r in recs:
        i, j = r.binX // RES, r.binY // RES
        if i < N and j < N and np.isfinite(r.counts):
            H[i, j] += r.counts; n[i, j] += 1
            if i != j:
                H[j, i] += r.counts; n[j, i] += 1
    H[n == 0] = np.nan
    return H


def liftover_bins():
    """mm9 30 kb bin -> mm10 30 kb bin by midpoint, from the UCSC chain (chr19 blocks only)."""
    blocks = []
    with gzip.open(f'{EXT}/mm9ToMm10.over.chain.gz', 'rt') as fh:
        cur = None
        for l in fh:
            f = l.split()
            if not f:
                continue
            if f[0] == 'chain':
                cur = (f[2], int(f[5]), f[7], int(f[10]), f[9]) if f[2] == CH else None
                ts, qs = (int(f[5]), int(f[10])) if cur else (0, 0)
                continue
            if cur is None:
                continue
            size = int(f[0])
            if cur[2] == CH and cur[4] == '+':
                blocks.append((ts, ts + size, qs))
            if len(f) == 3:
                ts += size + int(f[1]); qs += size + int(f[2])
    blocks.sort()
    starts = np.array([b[0] for b in blocks])
    m = {}
    for b9 in range(N + 200):
        mid = b9 * RES + RES // 2
        k = np.searchsorted(starts, mid, side='right') - 1
        if k >= 0 and blocks[k][0] <= mid < blocks[k][1]:
            m[b9] = (blocks[k][2] + mid - blocks[k][0]) // RES
    return m


def gam():
    with gzip.open(f'{EXT}/GSE64881_chr19_chr19.30kb.txt.gz', 'rt') as fh:
        cols = fh.readline().rstrip('\n').split('\t')[1:]
        G = np.array([[float(x) for x in l.rstrip('\n').split('\t')[1:]] for l in fh])
    b9 = np.array([int(c.split(':')[1].split('-')[0]) // RES for c in cols])
    m = liftover_bins()
    tgt = np.array([m.get(b, -1) for b in b9])
    u, cnt = np.unique(tgt[tgt >= 0], return_counts=True)
    ok = (tgt >= 0) & (tgt < N) & np.isin(tgt, u[cnt == 1])
    print(f'GAM: {len(b9)} mm9 bins, {ok.sum()} lifted to unique mm10 bins')
    out = np.full((N, N), np.nan)
    s = np.nonzero(ok)[0]
    out[np.ix_(tgt[s], tgt[s])] = G[np.ix_(s, s)]
    return out


if __name__ == '__main__':
    for name, url in URL.items():
        f = f'{EXT}/{name}_chr19_30kb.npy'
        if not os.path.exists(f):
            H = stream(url); np.save(f, H)
            print(name, 'finite pairs', int(np.isfinite(H).sum() // 2), 'total', np.nansum(H) / 2)
    f = f'{EXT}/gam_chr19_30kb.npy'
    if not os.path.exists(f):
        G = gam(); np.save(f, G)
        print('gam finite pairs', int(np.isfinite(G).sum() // 2))
