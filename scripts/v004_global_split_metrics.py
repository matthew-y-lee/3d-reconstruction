"""v004: per-fold train vs held-out (test) metrics of the global unrolled network on the 30 kb tensor.

For each finished fold f (<run_dir>/fold{f}/v004_global_pred_tensor.npy), per cell vs the final ADMM tensor:
slog Spearman over unobserved pairs (|i-j| < 128 'near' sample, all-pairs sample) and agree1 (X >= 1 agreement).
Train = cells in the fold's loss; test = the fold's held-out cells. No validation set exists (fixed step count,
no early stopping). Reference: ADMM stopped at the same number of eigendecompositions (10) and at 22.
Writes output/v004_global_split_metrics_per_cell.tsv and output/v004_global_split_summary.tsv.
"""
import json, math, os, sys
import numpy as np, torch
from scipy.stats import spearmanr
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts')
from lrtc_dataset_utils import LRTCRun
from lrtc_model import slog
from v004_global_unrolled import HI
torch.set_num_threads(1)
RD = os.path.join(os.environ.get('TFL_EXT', 'data'), 'v004_nn30kb/global_K10_dualfit')
ONE = math.log1p(1.0)
run = LRTCRun(f'{HI}/high_resolution_instrumented'); I, N = run.I, run.N
M_np, mask = run.observed(); om = M_np.transpose(0, 2, 1) != 0
occ = np.nonzero(mask.any(axis=(0, 1)))[0]; lo, hi = int(occ.min()), int(occ.max()) + 1
fin = slog(torch.from_numpy(np.asarray(np.load(f'{HI}/high_resolution.npy', mmap_mode='r')[:], np.float32))).numpy()
r2 = np.random.default_rng(1)
ei = r2.integers(lo, hi, 300000); ej = ei + r2.integers(1, 128, 300000); k_ = ej < hi; near = (ei[k_], ej[k_])
ai = r2.integers(lo, hi, 300000); aj = r2.integers(lo, hi, 300000); k_ = ai < aj; allp = (ai[k_], aj[k_])

def row(Xs, c):
    out = []
    for pr in (near, allp):
        u = ~om[c][pr]; out.append(spearmanr(Xs[pr][u], fin[c][pr][u])[0])
    out.append(np.mean((Xs[allp] >= ONE) == (fin[c][allp] >= ONE)))
    return out

def cl(X):
    return np.where(om, M_np.transpose(0, 2, 1), X)

ref = {f'admm_{t+1}eig': slog(torch.from_numpy(cl(run.X(t)))).numpy() for t in (9, 21)}
rows = []
folds = [f for f in range(5) if os.path.exists(f'{RD}/fold{f}/v004_global_pred_tensor.npy')]
for f in folds:
    val = set(json.load(open(f'{RD}/fold{f}/history.json'))['val_cells'])
    P = slog(torch.from_numpy(np.load(f'{RD}/fold{f}/v004_global_pred_tensor.npy'))).numpy()
    for c in range(I):
        sp = 'test' if c in val else 'train'
        rows.append(['network', f, sp, c] + row(P[c], c))
        for m, X in ref.items():
            rows.append([m, f, sp, c] + row(X[c], c))
    del P
OUT = f'{ROOT}/output'
with open(f'{OUT}/v004_global_split_metrics_per_cell.tsv', 'w') as fh:
    fh.write('method\tfold\tsplit\tcell\tspearman_unobs_near\tspearman_unobs_all\tagree1\n')
    for r in rows:
        fh.write('\t'.join(map(str, r[:4])) + '\t' + '\t'.join(f'{v:.4f}' for v in r[4:]) + '\n')
with open(f'{OUT}/v004_global_split_summary.tsv', 'w') as fh:
    fh.write(f'# global network K10 dualfit, folds {folds}; mean over cells; vs final ADMM 30 kb\n')
    fh.write('method\tfold\tsplit\tn_cells\tspearman_unobs_near\tspearman_unobs_all\tagree1\n')
    for m in ['network', 'admm_10eig', 'admm_22eig']:
        for f in folds + ['all']:
            for sp in ('train', 'test'):
                v = np.array([r[4:] for r in rows if r[0] == m and r[2] == sp and (f == 'all' or r[1] == f)])
                fh.write(f'{m}\t{f}\t{sp}\t{len(v)}\t' + '\t'.join(f'{x:.4f}' for x in np.nanmean(v, 0)) + '\n')
print(open(f'{OUT}/v004_global_split_summary.tsv').read())
