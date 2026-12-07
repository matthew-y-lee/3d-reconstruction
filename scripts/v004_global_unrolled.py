"""v004: global 30 kb surrogate = deep-unfolded t-SVT network (learned ADMM), K layers, whole chromosome.

Why: the windowed transformer (v004_train_30kb.py) cannot reproduce the 30 kb ADMM tensor (Spearman
~0.04) because ADMM's map is a global function of the input (FFT across cells + eigendecomposition of
whole 1605 x 1605 slices). Each layer here is one such global step, with learned parameters.

Layer k (state X_k, scaled dual D_k on omega; X_0 = 0, D_0 = 0):
    P_k     = M + D_k on omega, X_k elsewhere
    H_k     = faithful Hermitian slices of fft_cells(P_k) (as the published code: lower triangle,
              slices 1 and I-1 skipped) = V diag(w) V^H        (exact eigendecomposition, no gradient)
    d       = sign(w) relu(|w| - tau_k) exp(g_k(log(|w| / tau_k), slice frequency))
    X_{k+1} = ifft_cells(V diag(d) V^H)                         (faithful structure exact)
    D_{k+1} = (D_k + s_k (M - X_{k+1})) / rho^s_k  on omega,  s_k = t_k - t_{k-1}
tau_k (init: ADMM's threshold at iteration t_k) and the MLP g_k (zero-initialised) are learned.
Layer k is trained to reproduce the ADMM snapshot X_{t_k} (--targets; the last target 149 = the
final tensor), greedily: the eigendecomposition of P_k does not depend on layer k's parameters, so
it is computed once and each gradient step only rebuilds a random subset of rows.
Loss: band-balanced (log2 |i-j| bands) smooth-L1 in slog space, TRAINING cells only (fold split as
everywhere: cells units, train = not validation), unobserved and observed pairs (observed x w_obs).

Output = X_K with observed entries set to the input (the final ADMM tensor satisfies X = M there).
Evaluation after each layer on the validation cells, vs the final ADMM tensor and vs the layer's
target snapshot, Spearman (slog) over unobserved pairs: a sample with |i-j| < 128 (comparable to the
windowed network) and a sample over all pairs in the data range. Reference: ADMM itself after the
same number of eigendecompositions (snapshot X_{k}), and the ADMM snapshot X_{t_k}.

Writes to --out_dir: model.pt (all layer parameters + config), history.json, and with --save_pred
the predicted tensor (v004_global_pred_tensor.npy, float32).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')), 'src'))
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import faithful_slices, slog  # noqa: E402
from train_single_tensor import cell_units  # noqa: E402

HI = os.path.join(os.environ.get('TFL_EXT', 'data'), 'pipeline3/LRTC_high_res_contact_maps')


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--inst_dir', default=f'{HI}/high_resolution_instrumented')
    p.add_argument('--final', default=f'{HI}/high_resolution.npy')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--targets', default='2,5,10,18,30,149', help='ADMM iteration targeted by each layer')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--k_folds', type=int, default=5)
    p.add_argument('--steps', type=int, default=60, help='gradient steps per layer')
    p.add_argument('--rows', type=int, default=256, help='rows rebuilt per gradient step')
    p.add_argument('--lr', type=float, default=0.03)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--no_mlp', action='store_true', help='learn only tau_k (plain soft threshold)')
    p.add_argument('--w_obs', type=float, default=1.0)
    p.add_argument('--rho', type=float, default=1.1)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dual_fit', action='store_true',
                   help='D_{k+1} = a_k D_k + c_k (M - X_{k+1}) with (a_k, c_k) least squares to the ADMM dual '
                        'Y/mu at iteration t_k on the training cells observed entries (else the fixed rule)')
    p.add_argument('--save_pred', action='store_true')
    return p.parse_args(argv)


class Layer(nn.Module):
    def __init__(self, tau0, hidden, mlp=True):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau0), dtype=torch.float32))
        self.mlp = None
        if mlp:
            self.mlp = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.mlp[2].weight); nn.init.zeros_(self.mlp[2].bias)

    def shrink(self, w, freq):
        """w (S, N) eigenvalues, freq (S,) slice frequency in [0, 0.5] -> d (S, N)."""
        tau = self.log_tau.exp()
        d = torch.sign(w) * F.relu(w.abs() - tau)
        if self.mlp is not None:
            z = torch.stack([torch.log(w.abs() / tau + 1e-6).clamp(-10, 10) / 5,
                             freq[:, None].expand_as(w), torch.sign(w)], -1)
            d = d * torch.exp(self.mlp(z).squeeze(-1).clamp(-5, 5))
        return d


class Faithful:
    """FFT across cells + the published code's per-slice Hermitian eigendecomposition."""

    def __init__(self, I):
        self.I = I
        self.work = faithful_slices(I)
        self.idx = torch.tensor([i for i, _ in self.work])
        self.part = [(k, p) for k, (_, p) in enumerate(self.work) if p is not None]
        self.freq = torch.tensor([min(i, I - i) / I for i, _ in self.work], dtype=torch.float32)

    def eig(self, P):
        Pf = torch.fft.fft(P.to(torch.complex64), dim=0)
        A = Pf[self.idx]; del Pf
        H = torch.tril(A) + torch.tril(A, -1).conj().transpose(-1, -2); del A
        w, V = torch.linalg.eigh(H, UPLO='L')
        return w, V

    def recon(self, V, d, rows=None):
        """-> real (I, R, N) rows of X (all rows if rows is None)."""
        Vr = V if rows is None else V[:, rows]
        Xs = (Vr * d.to(V.dtype).unsqueeze(-2)) @ V.conj().transpose(-1, -2)          # (S, R, N)
        Xf = torch.zeros((self.I,) + Xs.shape[1:], dtype=Xs.dtype)
        Xf = Xf.index_copy(0, self.idx, Xs)
        if self.part:
            pk = torch.tensor([k for k, _ in self.part]); pp = torch.tensor([p for _, p in self.part])
            Xf = Xf.index_copy(0, pp, Xs[pk].conj())
        return torch.fft.ifft(Xf, dim=0).real


def band_weights(ri, cols, lo):
    off = (cols[None, :] - ri[:, None]).abs()
    band = torch.floor(torch.log2(off.float() + 1)).long()
    cnt = torch.bincount(band.flatten()).float()
    return (1.0 / cnt[band]) / (cnt > 0).sum()


def main(argv=None):
    a = parse(argv)
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    run = LRTCRun(a.inst_dir)
    I, N = run.I, run.N
    M_np, mask = run.observed()
    M = torch.from_numpy(M_np)
    om = M.transpose(1, 2) != 0                                   # omega as in the ADMM code
    occ = np.nonzero(mask.any(axis=(0, 1)))[0]; lo, hi = int(occ.min()), int(occ.max()) + 1
    # folds: same units / seed as train_single_tensor.make_folds
    import random
    units = cell_units(I, 'faithful'); random.Random(1234).shuffle(units)
    val_cells = sorted(c for k, u in enumerate(units) if k % a.k_folds == a.fold for c in u)
    train_cells = [c for c in range(I) if c not in val_cells]
    targets = [int(t) for t in a.targets.split(',')]
    final = torch.from_numpy(np.asarray(np.load(a.final, mmap_mode='r')[:], dtype=np.float32))
    fs = Faithful(I)
    # fixed evaluation samples (unobserved pairs, val cells)
    r2 = np.random.default_rng(1)
    ei = r2.integers(lo, hi, 300000); ej = ei + r2.integers(1, 128, 300000); k_ = ej < hi
    near = (ei[k_], ej[k_])
    ai = r2.integers(lo, hi, 300000); aj = r2.integers(lo, hi, 300000); k_ = ai < aj
    allp = (ai[k_], aj[k_])

    def spear(X, T, cells, pairs):
        out = []
        for c in cells:
            u = ~om[c].numpy()[pairs]
            out.append(spearmanr(slog(X[c]).numpy()[pairs][u], slog(T[c]).numpy()[pairs][u])[0])
        return float(np.mean(out))

    def clamp(X):
        return torch.where(om, M.transpose(1, 2), X)

    print(json.dumps(dict(I=I, N=N, data=[lo, hi], val_cells=val_cells, train_cells=train_cells,
                          targets=targets)), flush=True)
    X = torch.zeros(I, N, N); D = torch.zeros(I, N, N)
    Mt = M.transpose(1, 2)                                        # values aligned with om
    hist = dict(args=vars(a), val_cells=val_cells, layers=[])
    layers = nn.ModuleList()
    cols = torch.arange(lo, hi)
    tr = torch.tensor(train_cells)
    prev_t = -1
    t_all = time.time()
    for k, tk in enumerate(targets):
        t0 = time.time()
        P = torch.where(om, Mt + D, X)
        w, V = fs.eig(P); del P
        t_eig = time.time() - t0
        T = final if tk >= 149 else torch.from_numpy(run.X(tk))
        Ts = slog(T)
        layer = Layer(run.threshold(min(tk, 149)), a.hidden, not a.no_mlp)
        layers.append(layer)
        opt = torch.optim.Adam(layer.parameters(), lr=a.lr)
        losses = []
        for s in range(a.steps):
            ri = torch.from_numpy(np.sort(rng.choice(np.arange(lo, hi), a.rows, replace=False)))
            Xr = fs.recon(V, layer.shrink(w, fs.freq), ri)[:, :, lo:hi][tr]        # (Itr, R, L)
            omr = om[:, ri][:, :, lo:hi][tr]
            y = slog(Xr)
            t = Ts[:, ri][:, :, lo:hi][tr]
            wgt = band_weights(ri, cols, lo)[None] * (1 + (a.w_obs - 1) * omr.float())
            loss = (F.smooth_l1_loss(y, t, reduction='none', beta=0.5) * wgt).sum() / wgt.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        with torch.no_grad():
            Xn = fs.recon(V, layer.shrink(w, fs.freq))
        del V
        s_k = tk - prev_t if prev_t >= 0 else 1
        coef = None
        if a.dual_fit and tk < 149:
            y_obs, mu_next = run.dual(tk)                       # ADMM state after iteration tk, at run.idx
            Dtrue = torch.zeros(I, N, N); Dtrue[run.idx] = torch.from_numpy((y_obs / mu_next).astype(np.float32))
            sel = om.clone(); sel[[c for c in range(I) if c not in train_cells]] = False
            A = torch.stack([D[sel], (Mt - Xn)[sel]], 1).double(); b = Dtrue[sel].double()
            coef = torch.linalg.lstsq(A, b[:, None]).solution.squeeze(1).float()
            D = torch.where(om, coef[0] * D + coef[1] * (Mt - Xn), torch.zeros_like(D))
            del Dtrue
        else:
            D = torch.where(om, (D + s_k * (Mt - Xn)) / a.rho ** s_k, torch.zeros_like(D))
        X = Xn; prev_t = tk
        Xc = clamp(X)
        ref = torch.from_numpy(run.X(k)); reft = T if tk >= 149 else torch.from_numpy(run.X(tk))
        rec = dict(layer=k, target_iter=tk, dual_coef=coef.tolist() if coef is not None else None,
                   tau=float(layer.log_tau.detach().exp()), tau_admm=run.threshold(min(tk, 149)),
                   loss_first=float(np.mean(losses[:5])), loss_last=float(np.mean(losses[-5:])),
                   sec_eig=t_eig, sec_layer=time.time() - t0,
                   net_vs_final_near=spear(Xc, final, val_cells, near), net_vs_final_all=spear(Xc, final, val_cells, allp),
                   net_vs_target_near=spear(X, reft, val_cells, near),
                   admm_same_eigs_vs_final_near=spear(clamp(ref), final, val_cells, near),
                   admm_target_vs_final_near=spear(clamp(reft), final, val_cells, near) if tk < 149 else 1.0)
        hist['layers'].append(rec)
        print(json.dumps(rec), flush=True)
        del ref, reft, T, Ts
        torch.save(dict(layers=layers.state_dict(), args=vars(a), n_layers=len(layers)),
                   os.path.join(a.out_dir, 'model.pt'))
        json.dump(hist, open(os.path.join(a.out_dir, 'history.json'), 'w'), indent=1)
    hist['seconds_total'] = time.time() - t_all
    json.dump(hist, open(os.path.join(a.out_dir, 'history.json'), 'w'), indent=1)
    if a.save_pred:
        np.save(os.path.join(a.out_dir, 'v004_global_pred_tensor.npy'), clamp(X).numpy())
    print('done', a.out_dir, f'{hist["seconds_total"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
