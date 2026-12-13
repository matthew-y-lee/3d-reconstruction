"""v007: train / val / test evaluation of the global unrolled t-SVT network (v004_global_unrolled.py) with a
chromosome-level test set.

Split
  train = chr21 training cells of the chosen fold (the cells in the layer-wise loss)
  val   = chr21 held-out cells of that fold; used only to choose the number of layers K* (best val Spearman
          in history.json)
  test  = all 19 cells of chr22 (never used in training or selection); target = the Colab whole-chromosome
          faithful ADMM tensor (150 iterations), cells in the pipeline's tensor order (checked: slice 0 equals
          the input on omega, other slices on the lower triangle of omega, as for chr21)
Forward pass = the frozen fold model on the chromosome's own input (no clamping of observed entries; metrics
are over unobserved pairs, agree1 over all sampled pairs).
Baseline: ADMM stopped after the same number of eigendecomposition rounds (chr21: pipeline snapshots; chr22:
scripts/v006_admm_lean.py float32 run with snapshots).
Writes output/v007_chrsplit_summary.tsv, v007_chrsplit_per_cell.tsv, v007_chrsplit_per_layer.tsv,
v007_chrsplit_per_layer.png.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import argparse
import json
import math
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = _REPO
sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts')
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import slog  # noqa: E402
from v004_global_unrolled import Faithful, Layer, HI  # noqa: E402

E = os.environ.get('TFL_EXT', 'data')
p = argparse.ArgumentParser()
p.add_argument('--fold_dir', default=f'{E}/v004_nn30kb/global_K10_dualfit/fold4')
p.add_argument('--test_final', default=f'{E}/high_resolution_chr22.npy')
p.add_argument('--test_inst', default=f'{E}/v006_admm_lean_iter22/chr22_30kb/high_resolution_instrumented')
p.add_argument('--threads', type=int, default=2)
cli = p.parse_args()
torch.set_num_threads(cli.threads)
ONE = math.log1p(1.0)
OUT = f'{ROOT}/output'

hist = json.load(open(f'{cli.fold_dir}/history.json'))
ck = torch.load(f'{cli.fold_dir}/model.pt', weights_only=False)
a0 = ck['args']
layers = torch.nn.ModuleList([Layer(1.0, a0['hidden'], not a0['no_mlp']) for _ in range(ck['n_layers'])])
layers.load_state_dict(ck['layers'])
val_cells = hist['val_cells']
val_curve = [L['net_vs_final_near'] for L in hist['layers']]
Kstar = int(np.argmax(val_curve)) + 1
print(f'fold {a0["fold"]}: val cells {val_cells}; val Spearman per layer {np.round(val_curve, 4).tolist()}; K* = {Kstar}',
      flush=True)


def sample_pairs(lo, hi, seed=1):
    r = np.random.default_rng(seed)
    ei = r.integers(lo, hi, 300000); ej = ei + r.integers(1, 128, 300000); k = ej < hi
    ai = r.integers(lo, hi, 300000); aj = r.integers(lo, hi, 300000); k2 = ai < aj
    return (ei[k], ej[k]), (ai[k2], aj[k2])


class Chrom:
    def __init__(self, name, run, final_path):
        self.name, self.run = name, run
        M, mask = run.observed()                     # values at omega positions (= transposed input pattern)
        self.Mt = torch.from_numpy(M)                # M^T in the training script's notation
        self.om = torch.from_numpy(mask)
        occ = np.nonzero(mask.any(axis=(0, 1)))[0]
        self.near, self.allp = sample_pairs(int(occ.min()), int(occ.max()) + 1)
        self.fin = slog(torch.from_numpy(np.asarray(np.load(final_path, mmap_mode='r')[:], np.float32))).numpy()
        self.I, self.N = run.I, run.N

    def metrics(self, Xs, c):
        """Xs: slog (I, N, N) tensor; metrics of cell c."""
        Xs = Xs[c]; om = self.om[c].numpy(); out = []
        for pr in (self.near, self.allp):
            u = ~om[pr]; out.append(spearmanr(Xs[pr][u], self.fin[c][pr][u])[0])
        out.append(np.mean((Xs[self.allp] >= ONE) == (self.fin[c][self.allp] >= ONE)))
        return out


def forward(ch, K, cells_by_split):
    """Frozen model forward; per-layer mean near-Spearman per split; returns X after K* layers, seconds/layer."""
    fs = Faithful(ch.I)
    X = torch.zeros(ch.I, ch.N, ch.N); D = torch.zeros_like(X)
    curve, secs, XK = [], [], None
    with torch.no_grad():
        for k, layer in enumerate(layers):
            t0 = time.time()
            w, V = fs.eig(torch.where(ch.om, ch.Mt + D, X))
            Xn = fs.recon(V, layer.shrink(w, fs.freq)); del V
            cf = hist['layers'][k]['dual_coef']
            if cf is not None:
                D = torch.where(ch.om, cf[0] * D + cf[1] * (ch.Mt - Xn), torch.zeros_like(D))
            X = Xn
            secs.append(time.time() - t0)
            Xs = slog(X).numpy()
            row = {sp: float(np.nanmean([ch.metrics(Xs, c)[0] for c in cells])) for sp, cells in cells_by_split.items()}
            curve.append(row)
            print(ch.name, 'layer', k + 1, {s: round(v, 4) for s, v in row.items()}, f'{secs[-1]:.0f}s', flush=True)
            if k + 1 == K:
                XK = Xs.copy()
    return XK, curve, secs


def admm_rows(ch, cells_by_split, ts):
    rows, curve = [], {}
    for t in ts:
        if not ch.run.has_snapshot(t):
            continue
        Xs = slog(torch.from_numpy(ch.run.X(t))).numpy()
        for sp, cells in cells_by_split.items():
            ms = [ch.metrics(Xs, c) for c in cells]
            curve[(t + 1, sp)] = float(np.nanmean([m[0] for m in ms]))
            rows += [(f'admm_{t + 1}eig', ch.name, sp, c, m) for c, m in zip(cells, ms)]
    return rows, curve


per_cell, layer_rows, timing = [], [], {}
admm_ts = [0, 1, 2, 4, 6, 9, 13, 18, 21]
chr21 = Chrom('chr21', LRTCRun(f'{HI}/high_resolution_instrumented'), f'{HI}/high_resolution.npy')
splits21 = {'train': [c for c in range(chr21.I) if c not in val_cells], 'val': val_cells}
XK, curve, secs = forward(chr21, Kstar, splits21)
for sp, cells in splits21.items():
    per_cell += [(f'network_K{Kstar}', 'chr21', sp, c, chr21.metrics(XK, c)) for c in cells]
r, ac21 = admm_rows(chr21, splits21, admm_ts); per_cell += r
layer_rows += [('chr21', sp, k + 1, row[sp]) for k, row in enumerate(curve) for sp in row]
timing['chr21'] = secs
del XK, chr21

chr22 = Chrom('chr22', LRTCRun(cli.test_inst), cli.test_final)
splits22 = {'test': list(range(chr22.I))}
XK, curve, secs = forward(chr22, Kstar, splits22)
per_cell += [(f'network_K{Kstar}', 'chr22', 'test', c, chr22.metrics(XK, c)) for c in range(chr22.I)]
r, ac22 = admm_rows(chr22, splits22, admm_ts); per_cell += r
layer_rows += [('chr22', 'test', k + 1, row['test']) for k, row in enumerate(curve)]
timing['chr22'] = secs
n_obs22 = [int(chr22.om[c].sum()) for c in range(chr22.I)]

with open(f'{OUT}/v007_chrsplit_per_cell.tsv', 'w') as fh:
    fh.write('method\tchrom\tsplit\tcell\tspearman_unobs_near\tspearman_unobs_all\tagree1\n')
    for m, chn, sp, c, v in per_cell:
        fh.write(f'{m}\t{chn}\t{sp}\t{c}\t' + '\t'.join(f'{x:.4f}' for x in v) + '\n')
with open(f'{OUT}/v007_chrsplit_summary.tsv', 'w') as fh:
    fh.write(f'# global network, fold {a0["fold"]} model ({len(layers)} layers trained on chr21 train cells); K* = {Kstar} '
             f'chosen on chr21 val cells; test = chr22 (19 cells, observed entries per cell {n_obs22}); mean over cells\n')
    fh.write(f'# inference seconds per layer ({cli.threads} threads, shared machine): chr21 '
             f'{np.round(timing["chr21"], 0).tolist()}, chr22 {np.round(timing["chr22"], 0).tolist()}\n')
    fh.write('method\tchrom\tsplit\tn_cells\tspearman_unobs_near\tspearman_unobs_all\tagree1\n')
    keys = []
    for m, chn, sp, _, _ in per_cell:
        if (m, chn, sp) not in keys:
            keys.append((m, chn, sp))
    for m, chn, sp in keys:
        v = np.array([x[4] for x in per_cell if x[:3] == (m, chn, sp)])
        fh.write(f'{m}\t{chn}\t{sp}\t{len(v)}\t' + '\t'.join(f'{x:.4f}' for x in np.nanmean(v, 0)) + '\n')
with open(f'{OUT}/v007_chrsplit_per_layer.tsv', 'w') as fh:
    fh.write('method\tchrom\tsplit\teigendecompositions\tspearman_unobs_near\n')
    for chn, sp, k, v in layer_rows:
        fh.write(f'network\t{chn}\t{sp}\t{k}\t{v:.4f}\n')
    for chn, ac in (('chr21', ac21), ('chr22', ac22)):
        for (e, sp), v in sorted(ac.items()):
            fh.write(f'admm\t{chn}\t{sp}\t{e}\t{v:.4f}\n')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
BLUE, AQUA, ORANGE, INK, INK2 = '#257de0', '#1baf9c', '#f47230', '#191919', '#666666'
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
for (chn, sp, col, ls, lab) in [('chr21', 'train', BLUE, '-', 'network, train (chr21 train cells)'),
                                ('chr21', 'val', AQUA, '-', 'network, val (chr21 held-out cells)'),
                                ('chr22', 'test', BLUE, '--', 'network, test (chr22, unseen)')]:
    xs = [k for c_, s_, k, _ in layer_rows if (c_, s_) == (chn, sp)]
    ys = [v for c_, s_, _, v in layer_rows if (c_, s_) == (chn, sp)]
    ax.plot(xs, ys, color=col, ls=ls, lw=2, marker='o', ms=4, label=lab)
xs = sorted(e for (e, s) in ac22); ax.plot(xs, [ac22[(e, 'test')] for e in xs], color=ORANGE, ls='--', lw=2,
                                           marker='o', ms=4, label='ADMM stopped early, chr22')
xs = sorted({e for (e, s) in ac21}); ax.plot(xs, [ac21[(e, 'val')] for e in xs], color=ORANGE, lw=2, marker='o',
                                            ms=4, label='ADMM stopped early, chr21 val cells')
ax.axvline(Kstar, color='#c8c8c8', lw=1); ax.text(Kstar + 0.2, 0.32, f'K* = {Kstar} (val)', color=INK2, fontsize=8)
ax.set_xlabel('eigendecomposition rounds (network layers or ADMM iterations)', color=INK2)
ax.set_ylabel('Spearman vs final ADMM (slog, unobserved, |i−j|<128)', color=INK2, fontsize=8)
ax.set_title('Global network trained on chr21, tested on chr22 (30 kb K562)', color=INK, fontsize=10, loc='left')
ax.set_ylim(0.3, 1.0); ax.grid(color='#e6e6e6', lw=0.6); [s.set_visible(False) for s in ax.spines.values()]
ax.tick_params(colors=INK2, labelsize=8); ax.legend(frameon=False, fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig(f'{OUT}/v007_chrsplit_per_layer.png'); plt.close(fig)
print(open(f'{OUT}/v007_chrsplit_summary.tsv').read())
