"""v042: fine-tune the last layer of a trained unrolled network against matched STORM imaging data (chr21).

Layers 1..K-1 of the package are frozen and run as in v013 predict. The input of layer K is eigendecomposed once (no
gradient through the eigendecomposition, as in v008 training) and layer K's shrinkage (log tau + eigenvalue MLP,
starting from its ADMM-trained weights) is refit with
  loss = mean over training cells c of [1 - Pearson(slog X_c[R, R], -log Dmed_c)]      (R = the 65 STORM bins)
       + lam * band-weighted smooth-L1(slog X, slog X_orig) on random rows, all cells     (keep the rest ADMM-like)
X_c = output slice c-1 (structure Cell_c is written from slice c-1). Dmed_c = median distance of the cell's 20
matched STORM cells (v042_storm_targets.py). FLAMINGO uses PD = IF^-0.25, i.e. log IF = -4 log PD + const, so a
scale-free correlation with -log D is the matching target. Cross-validation: for fold f the 6 cells outside f train;
the 3 cells of f are held out. Per fold writes FLAMINGO inputs (IF/PD .txt.gz) for the held-out cells only, and
region Pearson before / after for every matched cell.
    python v042_storm_finetune.py --pkg P.pt --tag net4 --targets storm_targets.npz --out_dir D [--folds 0,1,2]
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

slog = lambda x: torch.sign(x) * torch.log1p(torch.abs(x))


def recon_rows(fs, V, d, rows):
    Xs = (V[:, rows] * d.to(V.dtype).unsqueeze(-2)) @ V.conj().transpose(-1, -2)
    Xf = torch.zeros((fs.I,) + Xs.shape[1:], dtype=Xs.dtype)
    Xf = Xf.index_copy(0, fs.idx, Xs)
    if fs.part:
        pk = torch.tensor([k for k, _ in fs.part]); pp = torch.tensor([p for _, p in fs.part])
        Xf = Xf.index_copy(0, pp, Xs[pk].conj())
    return torch.fft.ifft(Xf, dim=0).real


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pkg', required=True); p.add_argument('--tag', required=True)
    p.add_argument('--targets', required=True); p.add_argument('--out_dir', required=True)
    p.add_argument('--folds', default='0,1,2'); p.add_argument('--steps', type=int, default=150)
    p.add_argument('--lr', type=float, default=0.01); p.add_argument('--lam', type=float, default=1.0)
    p.add_argument('--rows', type=int, default=256); p.add_argument('--threads', type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    from v006_admm_lean import build_input
    pkg = load_package(a.pkg)
    T = np.load(a.targets)
    cells, folds, lo, ns = T['cells'], T['folds'], int(T['reg_lo']), int(T['ns'])
    R = torch.arange(lo, lo + ns)
    iu = torch.triu_indices(ns, ns, 1)
    tgt = {int(c): torch.from_numpy(-np.log(T['dmed'][k])).float() for k, c in enumerate(cells)}

    M, _ = build_input('chr21')
    I, N, _ = M.shape
    om = np.transpose(M != 0, (0, 2, 1)); nz = np.nonzero(om)
    idx = tuple(torch.from_numpy(x.astype(np.int64)) for x in nz)
    mt = torch.from_numpy(M.transpose(0, 2, 1)[nz].astype(np.float32)); del M
    occ = np.nonzero(om.any(axis=(0, 1)))[0]; clo, chi = int(occ.min()), int(occ.max()) + 1
    D = torch.zeros_like(mt); X = torch.zeros(I, N, N)
    fs = Faithful(I)
    K = pkg['layers_to_use']
    t0 = time.time()
    with torch.no_grad():
        for k in range(K):
            P = X.clone(); P[idx] = mt + D
            w, V = fs.eig(P); del P
            if k == K - 1:
                break
            X = fs.recon(V, pkg['modules'][k].shrink(w, fs.freq)); del V, w
            c = pkg['coefs'][k]
            if c is not None:
                D = c[0] * D + c[1] * (mt - X[idx])
        del X
        base = pkg['modules'][K - 1]
        X0 = fs.recon(V, base.shrink(w, fs.freq))                       # the package's own output (regulariser)
    print(f'layers 1..{K - 1} + eig of layer {K}: {time.time() - t0:.0f}s', flush=True)

    def region_r(layer):
        with torch.no_grad():
            y = slog(recon_rows(fs, V, layer.shrink(w, fs.freq), R)[:, :, R])
            out = {}
            for c in tgt:
                t = tgt[c][...]; v = y[c - 1][iu[0], iu[1]]; m = torch.isfinite(t)
                out[c] = float(pearson(v[m], t[m]))
            return out

    r0 = region_r(base)
    os.makedirs(a.out_dir, exist_ok=True)
    rec = dict(args=vars(a), K=K, split=pkg.get('split'), r_region_before=r0, folds={})
    rng = np.random.default_rng(0)
    for f in map(int, a.folds.split(',')):
        train = [int(c) for c, ff in zip(cells, folds) if ff != f]
        test = [int(c) for c, ff in zip(cells, folds) if ff == f]
        layer = copy.deepcopy(base)
        for q in layer.parameters():
            q.requires_grad_(True)
        opt = torch.optim.Adam(layer.parameters(), lr=a.lr)
        hist = []
        for s in range(a.steps):
            d = layer.shrink(w, fs.freq)
            y = slog(recon_rows(fs, V, d, R)[:, :, R])
            ls = 0.0
            for c in train:
                t = tgt[c]; v = y[c - 1][iu[0], iu[1]]; m = torch.isfinite(t)
                ls = ls + (1 - pearson(v[m], t[m])) / len(train)
            ri = torch.from_numpy(np.sort(rng.choice(np.arange(clo, chi), a.rows, replace=False)))
            cols = torch.arange(clo, chi)
            yr = slog(recon_rows(fs, V, d, ri)[:, :, clo:chi])
            tr = slog(X0[:, ri][:, :, clo:chi])
            wgt = band_weights(ri, cols, clo)[None].expand_as(yr)
            lr_ = (F.smooth_l1_loss(yr, tr, reduction='none', beta=0.5) * wgt).sum() / wgt.sum()
            loss = ls + a.lam * lr_
            opt.zero_grad(); loss.backward()
            gn = float(torch.sqrt(sum((q.grad ** 2).sum() for q in layer.parameters() if q.grad is not None)))
            opt.step()
            hist.append((float(ls), float(lr_)))
            if s % 25 == 0 or s == a.steps - 1:
                print(f'fold {f} step {s}: storm {float(ls):.4f} reg {float(lr_):.4f} |grad| {gn:.3g} '
                      f'tau {float(layer.log_tau.exp()):.4g}', flush=True)
        r1 = region_r(layer)
        with torch.no_grad():
            Xf = fs.recon(V, layer.shrink(w, fs.freq))
            change = float((slog(Xf) - slog(X0)).abs().mean())
            od = os.path.join(a.out_dir, f'high_{a.tag}_storm_f{f}')
            os.makedirs(od, exist_ok=True)
            for c in test:
                m_ = Xf[c - 1].double().numpy().copy(); m_[m_ < 1] = np.nan
                np.savetxt(os.path.join(od, f'IF_Cell_{c}.txt.gz'), m_)
                np.savetxt(os.path.join(od, f'PD_Cell_{c}.txt.gz'), m_ ** -0.25)
        rec['folds'][f] = dict(train=train, test=test, r_region_after=r1, mean_abs_slog_change=change,
                               loss=hist, tau_before=float(base.log_tau.exp()), tau_after=float(layer.log_tau.exp()))
        print(f'fold {f}: test {test}  region r before', {c: round(r0[c], 3) for c in test},
              'after', {c: round(r1[c], 3) for c in test}, f'| mean |dslog| {change:.4f}', flush=True)
        torch.save(dict(layer=layer.state_dict(), fold=f, train=train, test=test),
                   os.path.join(a.out_dir, f'{a.tag}_storm_f{f}_layer.pt'))
    json.dump(rec, open(os.path.join(a.out_dir, f'{a.tag}_storm_finetune.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
