"""v019: the unrolled t-SVT network (v004/v008 architecture) on the 300 kb K562 chr21 tensor, scored with EXACTLY the
protocol of the earlier transformer / DNA / conv surrogates (src/train_single_tensor.py), so all architectures can be
put on the same axes.

Same as the transformer runs:
  data      300 kb chr21 ADMM run (pipeline3/LRTC_low_res_contact_maps), target = final 150-iteration tensor
  folds     train_single_tensor.make_folds(split=cells, k_folds=5, es_set=inner): val cells of fold f, the next fold's
            cells held out as the early-stopping set, the rest train. The unrolled net trains on the SAME train cells.
  metrics   evaluated on the same 96-bin windows (stride 24) and cell groups: loss = band-balanced smooth-L1 in slog
            (train_lrtc_model.loss_fn, w_obs = 2), spearman, auroc (top 10% of observed/expected), auroc_unobs.
The network: layer k = one global faithful t-SVT step, eigenvalue shrinkage tau_k * exp(MLP), trained greedily to the
ADMM iterate X_{t_k}; dual update fitted to ADMM's dual (as v004 --dual_fit / v008). Output clamped to the input on omega.

Modes
  train   python scripts/v019_unrolled_300kb.py train --fold 0 --name base --out_dir DIR [--targets ...] [--hidden 16]
          [--lr 0.03] [--steps 60] [--no_mlp] [--no_dual_fit]   -> DIR/<name>/fold<f>.json
          per layer: train/val/stop metrics; per step: training loss; every --val_every steps: protocol train/val loss
  admm    python scripts/v019_unrolled_300kb.py admm --fold 0 --out_dir DIR -> DIR/admm/fold<f>.json
          the same metrics for ADMM stopped after t+1 iterations (t = 0..149)
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import slog  # noqa: E402
from train_lrtc_model import loss_fn  # noqa: E402
from train_single_tensor import cell_metrics, make_folds, mean_metrics  # noqa: E402
from v004_global_unrolled import Faithful, Layer, band_weights  # noqa: E402

LO = os.path.join(os.environ.get('TFL_EXT', 'data'), 'pipeline3/LRTC_low_res_contact_maps')


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['train', 'admm'])
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--name', default='base')
    p.add_argument('--targets', default='2,5,10,14,19,25,32,40,50,149')
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.03)
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--rows', type=int, default=64)
    p.add_argument('--no_mlp', action='store_true')
    p.add_argument('--no_dual_fit', action='store_true')
    p.add_argument('--rho', type=float, default=1.1)
    p.add_argument('--val_every', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    a = parse()
    torch.set_num_threads(2); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    run = LRTCRun(f'{LO}/low_resolution_instrumented')
    I, N = run.I, run.N
    M_np, _ = run.observed()
    M = torch.from_numpy(M_np); Mt = M.transpose(1, 2); om = Mt != 0
    occ = np.nonzero((M_np != 0).any(axis=(0, 1)))[0]; lo, hi = int(occ.min()), int(occ.max()) + 1
    fa = SimpleNamespace(split='cells', k_folds=5, fold=a.fold, mode='faithful', window=96, stride=1, eval_stride=0,
                         es_set='inner')
    train_cells, val_cells, _, eval_sets, W = make_folds(fa, I, lo, hi)
    stop_cells = fa.stop_cells
    final = torch.from_numpy(np.asarray(np.load(f'{LO}/low_resolution.npy'), dtype=np.float32))
    Tsl = slog(final)
    starts = eval_sets[0][1]
    groups = [('train', train_cells), ('val', val_cells), ('stop', stop_cells)]

    def evaluate(X, loss_only=False):
        """X: full (I, N, N) prediction (raw scale). Same windows / groups / metrics as train_single_tensor."""
        y_all = slog(X)
        acc = {g: dict(loss=[], rows=[]) for g, _ in groups}
        for st in starts:
            sl = slice(st, st + W)
            y, t, o = y_all[:, sl, sl], Tsl[:, sl, sl], om[:, sl, sl]
            for g, cells in groups:
                acc[g]['loss'].append(float(loss_fn(y[cells], t[cells], o[cells], 2.0)))
                if not loss_only:
                    yn, tn, un = y.numpy(), t.numpy(), (~o).numpy()
                    acc[g]['rows'] += [cell_metrics(yn[c], tn[c], un[c], 0.1) for c in cells]
        return {g: dict(loss=float(np.mean(v['loss'])), **(mean_metrics(v['rows']) if v['rows'] else {}))
                for g, v in acc.items()}

    def clamp(X):
        return torch.where(om, Mt, X)

    os.makedirs(os.path.join(a.out_dir, a.name if a.mode == 'train' else 'admm'), exist_ok=True)
    out = dict(args=vars(a), fold=a.fold, train_cells=train_cells, val_cells=val_cells, stop_cells=stop_cells,
               data=[lo, hi], window=W, eval_starts=starts)
    if a.mode == 'admm':
        out['admm'] = []
        for t in range(150):
            r = evaluate(clamp(torch.from_numpy(run.X(t))))
            out['admm'].append(dict(iters=t + 1, **r))
        json.dump(out, open(os.path.join(a.out_dir, 'admm', f'fold{a.fold}.json'), 'w'))
        print('admm done fold', a.fold, out['admm'][9]['val'], out['admm'][24]['val'])
        return

    targets = [int(t) for t in a.targets.split(',')]
    fs = Faithful(I)
    X = torch.zeros(I, N, N); D = torch.zeros(I, N, N)
    cols = torch.arange(lo, hi); tr = torch.tensor(train_cells)
    out['layers'] = []; out['n_params'] = 0
    prev_t = -1; t_all = time.time()
    for k, tk in enumerate(targets):
        P = torch.where(om, Mt + D, X)
        w, V = fs.eig(P); del P
        T = final if tk >= 149 else torch.from_numpy(run.X(tk))
        Ts = slog(T)
        layer = Layer(run.threshold(min(tk, 149)), a.hidden, not a.no_mlp)
        out['n_params'] += sum(p.numel() for p in layer.parameters())
        opt = torch.optim.Adam(layer.parameters(), lr=a.lr)
        losses, proto = [], []

        def proto_loss(s):
            with torch.no_grad():
                r = evaluate(clamp(fs.recon(V, layer.shrink(w, fs.freq))), loss_only=True)
            proto.append([s, r['train']['loss'], r['val']['loss']])

        proto_loss(0)
        for s in range(1, a.steps + 1):
            ri = torch.from_numpy(np.sort(rng.choice(np.arange(lo, hi), min(a.rows, hi - lo), replace=False)))
            Xr = fs.recon(V, layer.shrink(w, fs.freq), ri)[:, :, lo:hi][tr]
            y = slog(Xr); t = Ts[:, ri][:, :, lo:hi][tr]
            wgt = band_weights(ri, cols, lo)[None].expand_as(y)
            loss = (F.smooth_l1_loss(y, t, reduction='none', beta=0.5) * wgt).sum() / wgt.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
            if s % a.val_every == 0:
                proto_loss(s)
        with torch.no_grad():
            Xn = fs.recon(V, layer.shrink(w, fs.freq))
        del V
        coef = None
        if not a.no_dual_fit and tk < 149:
            y_obs, mu_next = run.dual(tk)
            Dtrue = torch.zeros(I, N, N); Dtrue[run.idx] = torch.from_numpy((y_obs / mu_next).astype(np.float32))
            sel = om.clone(); sel[[c for c in range(I) if c not in train_cells]] = False
            A = torch.stack([D[sel], (Mt - Xn)[sel]], 1).double(); b = Dtrue[sel].double()
            coef = torch.linalg.lstsq(A, b[:, None]).solution.squeeze(1).float()
            D = torch.where(om, coef[0] * D + coef[1] * (Mt - Xn), torch.zeros_like(D))
        else:
            s_k = tk - prev_t if prev_t >= 0 else 1
            D = torch.where(om, (D + s_k * (Mt - Xn)) / a.rho ** s_k, torch.zeros_like(D))
        X = Xn; prev_t = tk
        rec = dict(layer=k + 1, target_iter=tk, tau=float(layer.log_tau.detach().exp()),
                   tau_admm=run.threshold(min(tk, 149)), dual_coef=coef.tolist() if coef is not None else None,
                   loss_steps=losses, proto_loss_steps=proto, **evaluate(clamp(X)))
        out['layers'].append(rec)
        print(f"fold {a.fold} {a.name} layer {k + 1} t={tk} val loss {rec['val']['loss']:.4f} "
              f"auroc {rec['val']['auroc']:.4f} sp {rec['val']['spearman']:.4f}", flush=True)
    out['seconds'] = time.time() - t_all
    json.dump(out, open(os.path.join(a.out_dir, a.name, f'fold{a.fold}.json'), 'w'))


if __name__ == '__main__':
    main()
