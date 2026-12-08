"""v035: TAD boundaries on the 30 kb imputed chr22 maps (test chromosome), network vs ADMM-150.

Same caller as v003_call_tads_30kb.py (insulation, Crane et al. 2015): mean log10(1 + IF) over the w x w square,
w = 10 bins (300 kb), >= 50% valid; log2(IS / mean); boundaries = local minima within +-3 bins with strength >= 0.1.
Maps: population (mean of the 19 symmetrised cell maps) and the single cells given by --cells (FLAMINGO numbering:
Cell k = tensor index k-1). Valid bins = bins with a raw read in some cell (Python input builder, as for the tensors).
Shared boundary = a network boundary within --tol bins (default 1) of an ADMM boundary.
Writes <out>/v035_tads_chr22.tsv (one row per map), v035_tads_chr22_boundaries.tsv (every boundary, shared flag),
v035_tads_chr22.npz (insulation tracks, valid bins, population maps in slog).
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [f'{ROOT}/scripts', f'{ROOT}/src']
from v006_admm_lean import build_input  # noqa: E402

E = os.environ.get("TFL_EXT", "data")
p = argparse.ArgumentParser()
p.add_argument('--admm', default=f'{E}/high_resolution_chr22.npy')
p.add_argument('--net', default=f'{E}/v035_k562_3d/net_chr22.npy')
p.add_argument('--cells', default='9,17')
p.add_argument('--tol', type=int, default=1)
p.add_argument('--out', default=f'{ROOT}/output')
a = p.parse_args()
RES, W, MINVALID, STRENGTH, NB = 30000, 10, 0.5, 0.1, 3
M, _ = build_input('chr22', RES)
I, N = M.shape[0], M.shape[1]
valid = (M != 0).any(axis=(0, 2)) | (M != 0).any(axis=(0, 1))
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
    b, s = [], []
    for i in range(N):
        if not np.isfinite(ins[i]) or ins[i] > np.nanmin(ins[max(0, i - NB):i + NB + 1]):
            continue
        L, R = ins[max(0, i - 10):i], ins[i + 1:i + 11]
        if np.isfinite(L).any() and np.isfinite(R).any():
            st = 0.5 * (np.nanmax(L) + np.nanmax(R)) - ins[i]
            if st >= STRENGTH:
                b.append(i); s.append(st)
    return np.array(b, int), np.array(s)


cells = [int(c) for c in a.cells.split(',') if c]
maps, pops = {}, {}
for tag, path in (('admm', a.admm), ('net', a.net)):
    X = np.load(path, mmap_mode='r')
    acc = np.zeros((N, N))
    for c in range(I):
        x = np.real(np.asarray(X[c], dtype=np.float64)); x = 0.5 * (x + x.T); acc += x
        if c + 1 in cells:
            maps[f'{tag}_cell{c + 1}'] = x
    maps[f'{tag}_pop'] = pops[tag] = acc / I
ins = {k: insulation(m) for k, m in maps.items()}
bnd = {k: boundaries(v) for k, v in ins.items()}
os.makedirs(a.out, exist_ok=True)
rows, brows = [], []
for k in maps:
    if not k.startswith('net'):
        continue
    kr = 'admm' + k[3:]
    bn, sn = bnd[k]; ba, sa = bnd[kr]
    shared_n = np.array([len(ba) and np.min(np.abs(ba - x)) <= a.tol for x in bn], bool)
    shared_a = np.array([len(bn) and np.min(np.abs(bn - x)) <= a.tol for x in ba], bool)
    ok = np.isfinite(ins[k]) & np.isfinite(ins[kr])
    r = np.corrcoef(ins[k][ok], ins[kr][ok])[0, 1]
    # chance: shift the network boundaries by random offsets (circular over valid bins) and recount
    rng = np.random.default_rng(0); vb = np.nonzero(valid)[0]; ch = []
    for _ in range(200):
        pos = np.searchsorted(vb, bn); sh = vb[(pos + rng.integers(len(vb))) % len(vb)]
        ch.append(np.mean([np.min(np.abs(ba - x)) <= a.tol for x in sh]) if len(ba) else np.nan)
    rows.append((k[4:], len(ba), len(bn), int(shared_n.sum()), shared_n.mean(), shared_a.mean(), float(np.mean(ch)), r))
    for b, s, sh in zip(ba, sa, shared_a):
        brows.append((k[4:], 'admm', b, b * RES, s, int(sh)))
    for b, s, sh in zip(bn, sn, shared_n):
        brows.append((k[4:], 'net', b, b * RES, s, int(sh)))
with open(f'{a.out}/v035_tads_chr22.tsv', 'w') as fh:
    fh.write(f'# chr22 30 kb, insulation w={W}, local min +-{NB}, strength >= {STRENGTH}; {valid.sum()} valid of {N} bins; '
             f'shared = within {a.tol} bin; chance = net boundaries circularly shifted over valid bins (200 draws)\n')
    fh.write('map\tn_admm\tn_net\tn_shared\tfrac_net_shared\tfrac_admm_shared\tfrac_shared_chance\tcorr_insulation\n')
    for r_ in rows:
        fh.write('\t'.join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in r_) + '\n')
with open(f'{a.out}/v035_tads_chr22_boundaries.tsv', 'w') as fh:
    fh.write('map\tsource\tbin0\tstart_bp\tstrength\tshared\n')
    for r_ in brows:
        fh.write('\t'.join(f'{x:.4f}' if isinstance(x, float) else str(x) for x in r_) + '\n')
slog = lambda m: np.sign(m) * np.log1p(np.abs(m))
np.savez_compressed(f'{a.out}/v035_tads_chr22.npz', valid=valid, n_raw=(M != 0).sum(0),
                    **{f'ins_{k}': v for k, v in ins.items()},
                    **{f'slog_{k}': slog(m).astype(np.float32) for k, m in maps.items()})
print(open(f'{a.out}/v035_tads_chr22.tsv').read())
