"""v004: out-of-fold 30 kb tensor from the 5-fold surrogate (scripts/v004_train_30kb.py) + evaluation.

Each cell is predicted by the fold in which it was a validation cell. Windows (W bins, stride
--stride) over the data range are averaged in slog space; observed entries are set to the input
(as in training, and as in the ADMM solution). Pairs with |i - j| >= W or outside the data range
are not covered: they are reported as uncovered and set to 0 in the saved tensor.

Metrics per cell over covered pairs i<j (slog space), vs the ADMM 30 kb tensor:
  spearman, spearman_unobs (unobserved pairs only), agree1 (agreement of X >= 1, what FLAMINGO keeps),
  frac1_pred / frac1_admm (fraction of pairs with X >= 1).
Baselines with the same coverage and observed-entry copy:
  zero        0 off omega
  pseudobulk  slog(mean_c M[c])
  dist_pb     a * d(|i-j|) + b * pseudobulk + c, d = mean slog ADMM profile of the training cells, a,b,c
              least squares on the training cells' unobserved pairs (fit per fold, no validation cells)
  admm_iterN  the ADMM iterate the network started from (--start_iter runs only)
Timing: wall-clock of one full-chromosome prediction (all 19 cells, one model), vs ADMM 10,723 s.

Writes <run_dir>/v004_oof_pred_tensor.npy and output/v004_oof_metrics_per_cell.tsv, v004_oof_summary.tsv.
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
from lrtc_model import LRTCSurrogate, slog, sexp  # noqa: E402
import importlib  # noqa: E402
tr = importlib.import_module('v004_train_30kb')

p = argparse.ArgumentParser()
p.add_argument('--run_dir', default=os.path.join(os.environ.get('TFL_EXT', 'data'), 'v004_nn30kb/ctx300_pop_W128'))
p.add_argument('--stride', type=int, default=16)
p.add_argument('--threads', type=int, default=2)
p.add_argument('--tag', default='ctx300_pop_W128')
cli = p.parse_args()
torch.set_num_threads(cli.threads)
ONE = math.log1p(1.0)

h0 = json.load(open(f'{cli.run_dir}/fold0/history.json'))
a = tr.parse(['--out_dir', 'x'] + sum([[f'--{k}', str(v)] for k, v in h0['args'].items()
                                        if k in ('ctx', 'pop', 'window', 'res', 'ctx_factor', 'start_iter')], []))
M, X, ctx, pop, I, N = tr.load_data(a)
Mt = torch.from_numpy(M); om_all = Mt.transpose(1, 2) != 0
lo, hi = h0['info']['data_bins']; W = h0['info']['window']
Xs = slog(torch.from_numpy(np.asarray(X, dtype=np.float32)))
starts = sorted(set(list(range(lo, hi - W + 1, cli.stride)) + [hi - W]))

cnt = torch.zeros(N, N)
for st in starts:
    cnt[st:st + W, st:st + W] += 1
cover = (cnt > 0).numpy()
iu = np.triu_indices(N, 1); cm = cover[iu]
ci, cj = iu[0][cm], iu[1][cm]
pred = torch.zeros(I, N, N)
times, folds = [], []
for f in range(5):
    fd = f'{cli.run_dir}/fold{f}'
    h = json.load(open(f'{fd}/history.json')); info = h['info']
    ck = torch.load(f'{fd}/best.pt', weights_only=False, map_location='cpu')
    model = LRTCSurrogate(**ck['model_cfg']); model.load_state_dict(ck['model']); model.eval()
    acc = torch.zeros(I, N, N)
    t0 = time.time()
    with torch.no_grad():
        for st in starts:
            sl = slice(st, st + W)
            y = model.decode(Mt[:, sl, sl].contiguous(), om_all[:, sl, sl].contiguous(), a.res, a.mode,
                             pop[:, sl, sl].contiguous() if pop is not None else None, None,
                             ctx[:, sl, sl].contiguous() if ctx is not None else None)
            acc[:, sl, sl] += y
    y = acc / cnt.clamp(min=1)
    y = torch.where(om_all, slog(Mt.transpose(1, 2)), y)
    times.append(time.time() - t0)
    for c in info['val_cells']:
        pred[c] = y[c]
    folds.append(info)
    print(f'fold {f} val {info["val_cells"]} best epoch {h.get("best_epoch")} predict {times[-1]:.1f}s', flush=True)
pred[:, ~torch.from_numpy(cover)] = 0.0

# ---- baselines
pb = slog(Mt.mean(0)).numpy()
d_all = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))


def obs_copy(base_map, c):
    return np.where(om_all[c].numpy(), slog(Mt[c].T).numpy(), base_map)


def metrics(pm, c):
    t = Xs[c].numpy()[ci, cj]; q = pm[ci, cj]; u = ~om_all[c].numpy()[ci, cj]
    return [spearmanr(q, t)[0], spearmanr(q[u], t[u])[0], np.mean((q >= ONE) == (t >= ONE)),
            np.mean(q >= ONE), np.mean(t >= ONE)]


rows = []
for info in folds:
    trc = info['train_cells']
    prof = np.zeros(W)
    for dd in range(W):
        prof[dd] = np.mean([np.diagonal(Xs[c].numpy(), dd)[lo:hi - dd].mean() for c in trc])
    dmap = prof[np.minimum(d_all, W - 1)]
    A, b = [], []
    for c in trc:
        u = ~om_all[c].numpy()[ci, cj]
        A.append(np.c_[dmap[ci, cj][u], pb[ci, cj][u], np.ones(u.sum())]); b.append(Xs[c].numpy()[ci, cj][u])
    coef = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]
    dpb = coef[0] * dmap + coef[1] * pb + coef[2]
    for c in info['val_cells']:
        for name, mp in [('network', pred[c].numpy()), ('zero', obs_copy(np.zeros((N, N), np.float32), c)),
                         ('pseudobulk', obs_copy(pb, c)), ('dist_pb', obs_copy(dpb, c))] + (
                         [(f'admm_iter{a.start_iter}', obs_copy(ctx[c].numpy(), c))] if a.start_iter >= 0 else []):
            rows.append([name, c, info['fold']] + metrics(mp, c))

os.makedirs(f'{ROOT}/output', exist_ok=True)
hdr = 'method\tcell\tfold\tspearman\tspearman_unobs\tagree1\tfrac1_pred\tfrac1_admm\n'
with open(f'{ROOT}/output/v004_oof_metrics_per_cell.tsv', 'w') as fh:
    fh.write(f'# {cli.tag}: covered pairs |i-j|<{W} in data bins [{lo},{hi}); {cm.sum()} pairs per cell\n' + hdr)
    for r in rows:
        fh.write('\t'.join([r[0], str(r[1]), str(r[2])] + [f'{v:.4f}' for v in r[3:]]) + '\n')
with open(f'{ROOT}/output/v004_oof_summary.tsv', 'w') as fh:
    fh.write(f'# {cli.tag}; network full-chromosome prediction per model: mean {np.mean(times):.1f} s '
             f'({cli.threads} threads, stride {cli.stride}); ADMM 30 kb: 10723 s\n')
    fh.write('method\tspearman\tspearman_unobs\tagree1\tfrac1_pred\tfrac1_admm\n')
    for m in ['network', 'zero', 'pseudobulk', 'dist_pb'] + ([f'admm_iter{a.start_iter}'] if a.start_iter >= 0 else []):
        rr = np.array([r[3:] for r in rows if r[0] == m], float)
        fh.write(m + '\t' + '\t'.join(f'{v:.4f}' for v in np.nanmean(rr, 0)) + '\n')
print(open(f'{ROOT}/output/v004_oof_summary.tsv').read())
np.save(f'{cli.run_dir}/v004_oof_pred_tensor.npy', sexp(pred).numpy().astype(np.float32))
np.save(f'{cli.run_dir}/v004_coverage_mask.npy', cover)
