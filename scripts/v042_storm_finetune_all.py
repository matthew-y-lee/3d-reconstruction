"""v042: supervised fine-tuning of ALL layers of a trained unrolled network against matched STORM imaging data (chr21).

v042_storm_finetune.py refit only the last layer (its eigendecomposition fixed) and the STORM loss did not move. Here
every layer's shrinkage (log tau + eigenvalue MLP) and the dual coefficients stay as in the package except that all
layer parameters are trainable, and the whole K-layer forward pass on the full chr21 tensor is differentiated,
including each layer's eigendecomposition. Eigendecomposition gradient: the standard Hermitian formula
gA = V (diag(gL) + F o skew(V^H gV)) V^H with F_ij = 1/(L_j - L_i) replaced by a Lorentzian E/(E^2 + eps^2),
eps = 1e-4 x max|L| per slice, so near-degenerate eigenvalues (common in low-rank maps) do not give inf/NaN;
gradients clipped to norm 1. Loss (as v042_storm_finetune.py):
  mean over training cells c of [1 - Pearson(slog X_c[R, R], -log Dmed_c)] + lam * band-weighted smooth-L1(slog X,
  slog X_orig) on random rows (X_orig = the package's own output).
One fold per call (cells of the fold held out); writes FLAMINGO inputs for the held-out cells, region Pearson before /
after for all matched cells, the fine-tuned layers, and a JSON record.
    python v042_storm_finetune_all.py --pkg P.pt --tag net4 --targets storm_targets.npz --out_dir D --fold 0
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
from v013_global_model import Faithful, load_package  # noqa: E402
from v004_global_unrolled import band_weights  # noqa: E402
from v042_storm_finetune import recon_rows, pearson  # noqa: E402

slog = lambda x: torch.sign(x) * torch.log1p(torch.abs(x))


class SafeEigh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, H):
        L, V = torch.linalg.eigh(H)
        ctx.save_for_backward(L, V)
        return L, V

    @staticmethod
    def backward(ctx, gL, gV):
        L, V = ctx.saved_tensors
        Vh = V.conj().transpose(-1, -2)
        inner = torch.zeros_like(V)
        if gV is not None:
            VhgV = Vh @ gV
            VhgV = 0.5 * (VhgV - VhgV.conj().transpose(-1, -2))
            E = L.unsqueeze(-2) - L.unsqueeze(-1)                       # E_ij = L_j - L_i
            eps = 1e-4 * L.abs().amax(-1, keepdim=True).unsqueeze(-1)
            Fm = E / (E ** 2 + eps ** 2)
            inner = Fm.to(V.dtype) * VhgV
        if gL is not None:
            inner = inner + torch.diag_embed(gL.to(V.dtype))
        return V @ inner @ Vh


def eig_safe(fs, P):
    Pf = torch.fft.fft(P.to(torch.complex64), dim=0)
    A = Pf[fs.idx]
    H = torch.tril(A) + torch.tril(A, -1).conj().transpose(-1, -2)
    return SafeEigh.apply(H)


def forward(fs, layers, coefs, idx, mt, I, N, grad=True):
    D = torch.zeros_like(mt); X = torch.zeros(I, N, N)
    with torch.set_grad_enabled(grad):
        for k, layer in enumerate(layers):
            P = X.clone(); P[idx] = mt + D
            w, V = eig_safe(fs, P) if grad else fs.eig(P)
            del P
            X = fs.recon(V, layer.shrink(w, fs.freq))
            c = coefs[k]
            if c is not None and k < len(layers) - 1:
                D = c[0] * D + c[1] * (mt - X[idx])
    return X


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pkg', required=True); p.add_argument('--tag', required=True)
    p.add_argument('--targets', required=True); p.add_argument('--out_dir', required=True)
    p.add_argument('--fold', type=int, required=True); p.add_argument('--steps', type=int, default=40)
    p.add_argument('--lr', type=float, default=0.02); p.add_argument('--lam', type=float, default=1.0)
    p.add_argument('--rows', type=int, default=256); p.add_argument('--threads', type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    from v006_admm_lean import build_input
    pkg = load_package(a.pkg)
    K = pkg['layers_to_use']
    T = np.load(a.targets)
    cells, folds, lo, ns = T['cells'], T['folds'], int(T['reg_lo']), int(T['ns'])
    R = torch.arange(lo, lo + ns)
    iu = torch.triu_indices(ns, ns, 1)
    tgt = {int(c): torch.from_numpy(-np.log(T['dmed'][k])).float() for k, c in enumerate(cells)}
    train = [int(c) for c, ff in zip(cells, folds) if ff != a.fold]
    test = [int(c) for c, ff in zip(cells, folds) if ff == a.fold]

    M, _ = build_input('chr21')
    I, N, _ = M.shape
    om = np.transpose(M != 0, (0, 2, 1)); nz = np.nonzero(om)
    idx = tuple(torch.from_numpy(x.astype(np.int64)) for x in nz)
    mt = torch.from_numpy(M.transpose(0, 2, 1)[nz].astype(np.float32)); del M
    occ = np.nonzero(om.any(axis=(0, 1)))[0]; clo, chi = int(occ.min()), int(occ.max()) + 1
    fs = Faithful(I)
    base = [pkg['modules'][k] for k in range(K)]
    coefs = pkg['coefs']
    t0 = time.time()
    X0 = forward(fs, base, coefs, idx, mt, I, N, grad=False)
    print(f'reference forward {time.time() - t0:.0f}s', flush=True)

    def region_r(X):
        y = slog(X[:, R][:, :, R])
        out = {}
        for c in tgt:
            t = tgt[c]; v = y[c - 1][iu[0], iu[1]]; m = torch.isfinite(t)
            out[c] = float(pearson(v[m], t[m]))
        return out

    r0 = region_r(X0)
    layers = torch.nn.ModuleList([copy.deepcopy(m) for m in base])
    for q in layers.parameters():
        q.requires_grad_(True)
    opt = torch.optim.Adam(layers.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.fold)
    hist = []
    for s in range(a.steps):
        t1 = time.time()
        X = forward(fs, layers, coefs, idx, mt, I, N, grad=True)
        y = slog(X[:, R][:, :, R])
        ls = 0.0
        for c in train:
            t = tgt[c]; v = y[c - 1][iu[0], iu[1]]; m = torch.isfinite(t)
            ls = ls + (1 - pearson(v[m], t[m])) / len(train)
        ri = torch.from_numpy(np.sort(rng.choice(np.arange(clo, chi), a.rows, replace=False)))
        cols = torch.arange(clo, chi)
        yr = slog(X[:, ri][:, :, clo:chi]); tr = slog(X0[:, ri][:, :, clo:chi])
        wgt = band_weights(ri, cols, clo)[None].expand_as(yr)
        lreg = (F.smooth_l1_loss(yr, tr, reduction='none', beta=0.5) * wgt).sum() / wgt.sum()
        loss = ls + a.lam * lreg
        opt.zero_grad(); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(layers.parameters(), 1.0))
        ok = np.isfinite(gn)
        if ok:
            opt.step()
        else:
            opt.zero_grad()
        hist.append((float(ls), float(lreg), gn))
        print(f'fold {a.fold} step {s}: storm {float(ls):.4f} reg {float(lreg):.4f} |grad| {gn:.3g}'
              f'{"" if ok else " (skipped: non-finite)"} {time.time() - t1:.0f}s', flush=True)
        del X, y, yr, loss
    with torch.no_grad():
        Xf = forward(fs, layers, coefs, idx, mt, I, N, grad=False)
        r1 = region_r(Xf)
        change = float((slog(Xf) - slog(X0)).abs().mean())
        od = os.path.join(a.out_dir, f'high_{a.tag}_stormall_f{a.fold}')
        os.makedirs(od, exist_ok=True)
        for c in test:
            m_ = Xf[c - 1].double().numpy().copy(); m_[m_ < 1] = np.nan
            np.savetxt(os.path.join(od, f'IF_Cell_{c}.txt.gz'), m_)
            np.savetxt(os.path.join(od, f'PD_Cell_{c}.txt.gz'), m_ ** -0.25)
    print(f'fold {a.fold}: train', {c: (round(r0[c], 3), round(r1[c], 3)) for c in train}, flush=True)
    print(f'fold {a.fold}: test ', {c: (round(r0[c], 3), round(r1[c], 3)) for c in test},
          f'| mean |dslog| {change:.4f}', flush=True)
    torch.save(dict(layers=layers.state_dict(), fold=a.fold, train=train, test=test),
               os.path.join(a.out_dir, f'{a.tag}_stormall_f{a.fold}_layers.pt'))
    json.dump(dict(args=vars(a), K=K, train=train, test=test, r_region_before=r0, r_region_after=r1,
                   mean_abs_slog_change=change, loss=hist),
              open(os.path.join(a.out_dir, f'{a.tag}_stormall_f{a.fold}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
