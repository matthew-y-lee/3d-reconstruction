"""v004: evaluate the global unrolled t-SVT network (v004_global_unrolled.py, 5 folds) on the 30 kb tensor.

1. Out-of-fold tensor: each cell taken from the fold where it was a validation cell
   (<run_dir>/fold{f}/v004_global_pred_tensor.npy) -> <run_dir>/v004_global_oof_pred_tensor.npy.
2. Per-cell metrics vs the final ADMM tensor (slog Spearman over unobserved pairs, |i-j| < 128
   sample = 'near' and all-pairs sample = 'all'; agree1 = agreement of X >= 1 over all sampled pairs),
   for the network and for truncated ADMM (X_t, observed entries set to the input) with t + 1 =
   10, 22, 30 eigendecompositions.
3. Accuracy vs number of eigendecompositions: network layers (fold histories, validation cells) and
   ADMM snapshots (all cells) -> output/v004_global_vs_admm_eigs.png and .tsv.
4. Inference wall-clock: forward pass of the fold-0 model (all layers), --threads threads, with the
   time after each layer.
Writes output/v004_global_oof_metrics_per_cell.tsv, v004_global_oof_summary.tsv, v004_global_timing.tsv.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts')
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import slog  # noqa: E402
from v004_global_unrolled import Faithful, Layer, HI  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--run_dir', default=os.path.join(os.environ.get('TFL_EXT', 'data'), 'v004_nn30kb/global_K10_dualfit'))
p.add_argument('--threads', type=int, default=2)
p.add_argument('--skip_timing', action='store_true')
cli = p.parse_args()
torch.set_num_threads(cli.threads)
ONE = math.log1p(1.0)
OUT = f'{ROOT}/output'

run = LRTCRun(f'{HI}/high_resolution_instrumented')
I, N = run.I, run.N
M_np, mask = run.observed()
M = torch.from_numpy(M_np); om = M.transpose(1, 2) != 0; Mt = M.transpose(1, 2)
om_np = om.numpy()
occ = np.nonzero(mask.any(axis=(0, 1)))[0]; lo, hi = int(occ.min()), int(occ.max()) + 1
final = np.asarray(np.load(f'{HI}/high_resolution.npy', mmap_mode='r')[:], dtype=np.float32)
fin_s = slog(torch.from_numpy(final)).numpy()
r2 = np.random.default_rng(1)
ei = r2.integers(lo, hi, 300000); ej = ei + r2.integers(1, 128, 300000); k_ = ej < hi
near = (ei[k_], ej[k_])
ai = r2.integers(lo, hi, 300000); aj = r2.integers(lo, hi, 300000); k_ = ai < aj
allp = (ai[k_], aj[k_])


def clamp(X):
    return np.where(om_np, M_np.transpose(0, 2, 1), X)


def cell_row(Xs, c):
    """Xs: slog (N, N) map of cell c."""
    out = []
    for pr in (near, allp):
        u = ~om_np[c][pr]
        out.append(spearmanr(Xs[pr][u], fin_s[c][pr][u])[0])
    q, t = Xs[allp], fin_s[c][allp]
    out.append(np.mean((q >= ONE) == (t >= ONE)))
    return out


# ---- 1/2: OOF tensor and per-cell metrics
hists = [json.load(open(f'{cli.run_dir}/fold{f}/history.json')) for f in range(5)]
oof = np.zeros((I, N, N), np.float32); fold_of = {}
for f, h in enumerate(hists):
    P = np.load(f'{cli.run_dir}/fold{f}/v004_global_pred_tensor.npy', mmap_mode='r')
    for c in h['val_cells']:
        oof[c] = P[c]; fold_of[c] = f
assert len(fold_of) == I
np.save(f'{cli.run_dir}/v004_global_oof_pred_tensor.npy', oof)
K = len(hists[0]['layers'])
rows = []
oof_s = slog(torch.from_numpy(oof)).numpy()
for c in range(I):
    rows.append(['network', c, fold_of[c]] + cell_row(oof_s[c], c))
del oof_s
for t in (9, 21, 29):
    Xt = slog(torch.from_numpy(clamp(run.X(t)))).numpy()
    for c in range(I):
        rows.append([f'admm_{t + 1}eig', c, fold_of[c]] + cell_row(Xt[c], c))
    del Xt
with open(f'{OUT}/v004_global_oof_metrics_per_cell.tsv', 'w') as fh:
    fh.write(f'# global unrolled t-SVT network ({K} layers, {K} eigendecompositions), out-of-fold; vs final ADMM 30 kb\n')
    fh.write('method\tcell\tfold\tspearman_unobs_near\tspearman_unobs_all\tagree1\n')
    for r in rows:
        fh.write('\t'.join([r[0], str(r[1]), str(r[2])] + [f'{v:.4f}' for v in r[3:]]) + '\n')
methods = ['network'] + [f'admm_{t + 1}eig' for t in (9, 21, 29)]
summ = {m: np.nanmean(np.array([r[3:] for r in rows if r[0] == m], float), 0) for m in methods}

# ---- 3: accuracy vs eigendecompositions
net_curve = []
for k in range(K):
    v = [h['layers'][k]['net_vs_final_near'] for h in hists]; n = [len(h['val_cells']) for h in hists]
    net_curve.append((k + 1, float(np.average(v, weights=n)), float(np.min(v)), float(np.max(v))))
admm_curve = []
for t in [0, 1, 2, 4, 6, 9, 13, 18, 21, 24, 29, 39, 49, 74, 99, 149]:
    Xt = clamp(final) if t == 149 else clamp(run.X(t))
    Xs = slog(torch.from_numpy(Xt)).numpy()
    sp = np.mean([spearmanr(Xs[c][near][~om_np[c][near]], fin_s[c][near][~om_np[c][near]])[0] for c in range(I)])
    admm_curve.append((t + 1, float(sp)))
    del Xt, Xs
with open(f'{OUT}/v004_global_vs_admm_eigs.tsv', 'w') as fh:
    fh.write('method\teigendecompositions\tspearman_unobs_near\tfold_min\tfold_max\n')
    for e, v, a_, b_ in net_curve:
        fh.write(f'network\t{e}\t{v:.4f}\t{a_:.4f}\t{b_:.4f}\n')
    for e, v in admm_curve:
        fh.write(f'admm\t{e}\t{v:.4f}\t\t\n')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
BLUE, ORANGE, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
ae = [e for e, _ in admm_curve if e <= 60]; av = [v for e, v in admm_curve if e <= 60]
ax.plot(ae, av, color=ORANGE, lw=2, marker='o', ms=4, label='ADMM (150-iteration reference run)')
ne = [e for e, *_ in net_curve]; nv = [v for _, v, *_ in net_curve]
ax.fill_between(ne, [x[2] for x in net_curve], [x[3] for x in net_curve], color=BLUE, alpha=0.15, lw=0)
ax.plot(ne, nv, color=BLUE, lw=2, marker='o', ms=4, label='Global network (5 folds, validation cells)')
ax.text(ne[-1] + 1, nv[-1], f'network {nv[-1]:.3f}', color=INK, va='center', fontsize=8)
ax.set_xlabel('eigendecomposition rounds (≈ 50 s each, 2 threads)', color=INK2)
ax.set_ylabel('Spearman vs final ADMM (slog, unobserved, |i−j|<128)', color=INK2, fontsize=8)
ax.set_title('30 kb K562 chr21: accuracy per global SVT round', color=INK, fontsize=10, loc='left')
ax.set_ylim(0.3, 1.01); ax.set_xlim(0, 61)
ax.grid(color='#e6e6e6', lw=0.6); [s.set_visible(False) for s in ax.spines.values()]
ax.tick_params(colors=INK2, labelsize=8)
ax.legend(frameon=False, fontsize=8, loc='lower right')
fig.tight_layout(); fig.savefig(f'{OUT}/v004_global_vs_admm_eigs.png'); plt.close(fig)

# ---- 4: inference timing (fold-0 model, plain forward)
timing = []
if not cli.skip_timing:
    del final, fin_s
    ck = torch.load(f'{cli.run_dir}/fold0/model.pt', weights_only=False)
    a0 = ck['args']; h0 = hists[0]
    layers = torch.nn.ModuleList([Layer(1.0, a0['hidden'], not a0['no_mlp']) for _ in range(ck['n_layers'])])
    layers.load_state_dict(ck['layers'])
    fs = Faithful(I)
    X = torch.zeros(I, N, N); D = torch.zeros(I, N, N)
    t0 = time.time()
    with torch.no_grad():
        for k, layer in enumerate(layers):
            w, V = fs.eig(torch.where(om, Mt + D, X))
            Xn = fs.recon(V, layer.shrink(w, fs.freq)); del V
            cf = h0['layers'][k]['dual_coef']
            if cf is not None:
                D = torch.where(om, cf[0] * D + cf[1] * (Mt - Xn), torch.zeros_like(D))
            X = Xn
            timing.append((k + 1, time.time() - t0))
            print('layer', k + 1, f'{timing[-1][1]:.0f}s', flush=True)
    ref = np.load(f'{cli.run_dir}/fold0/v004_global_pred_tensor.npy', mmap_mode='r')
    dev = float(np.abs(clamp(X.numpy()) - ref).max() / np.abs(ref).max())
    with open(f'{OUT}/v004_global_timing.tsv', 'w') as fh:
        fh.write(f'# fold-0 model forward, {cli.threads} threads (machine shared); max rel. deviation from the '
                 f'training-time prediction {dev:.2e}; ADMM 30 kb reference: 10723 s for 150 iterations (6 cores)\n')
        fh.write('layers\tseconds\n')
        for k, s in timing:
            fh.write(f'{k}\t{s:.1f}\n')

with open(f'{OUT}/v004_global_oof_summary.tsv', 'w') as fh:
    fh.write(f'# out-of-fold, all 19 cells; network = {K} global layers' +
             (f', inference {timing[-1][1]:.0f} s ({cli.threads} threads)' if timing else '') + '\n')
    fh.write('method\tspearman_unobs_near\tspearman_unobs_all\tagree1\n')
    for m in methods:
        fh.write(m + '\t' + '\t'.join(f'{v:.4f}' for v in summ[m]) + '\n')
print(open(f'{OUT}/v004_global_oof_summary.tsv').read())
print(open(f'{OUT}/v004_global_vs_admm_eigs.tsv').read())
