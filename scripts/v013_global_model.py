"""v013: save / load / run the trained global unrolled LRTC network (v008 architecture, v012 CV) without ADMM.

Self-contained: the layer and the faithful t-SVT step are copied here (from v004_global_unrolled / v008), so the saved
package does not depend on the training scripts. Only src/lrtc_model.faithful_slices (slice plan) and, for --chrom,
scripts/v006_admm_lean.build_input (raw contacts -> 30 kb input tensor) are imported.

Subcommands
  pack     bundle a trained model dir (model.pt + history.json) into one package file
           python scripts/v013_global_model.py pack --model_dir <dir> --layers K --out <pkg.pt> [--cv_summary tsv]
  predict  completed tensor (I, N, N) float32, same orientation as the ADMM high_resolution_*.npy tensors
           python scripts/v013_global_model.py predict --pkg <pkg.pt> --chrom chr22 --out X.npy [--check]
           python scripts/v013_global_model.py predict --pkg <pkg.pt> --input M.npy --out X.npy
           (--input: the 30 kb input tensor (I, N, N) from the pipeline's linear transform, cells in tensor order)
  --check  with --chrom: Spearman of slog on unobserved pairs vs the chromosome's final ADMM tensor (near / all),
           using the same evaluation pairs as v008, to confirm the package reproduces the training-run numbers.

Python API
  pkg = load_package(path); X = predict(pkg, M)          # M: (I, N, N) numpy input tensor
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

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
from lrtc_model import faithful_slices  # noqa: E402

FORMAT = 'tflamingo-global-unrolled-v1'


class Layer(nn.Module):
    """One unrolled t-SVT step: soft threshold tau (learned) times an eigenvalue-rescaling MLP."""

    def __init__(self, tau0=1.0, hidden=16, mlp=True):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau0), dtype=torch.float32))
        self.mlp = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, 1)) if mlp else None

    def shrink(self, w, freq):
        tau = self.log_tau.exp()
        d = torch.sign(w) * F.relu(w.abs() - tau)
        if self.mlp is not None:
            z = torch.stack([torch.log(w.abs() / tau + 1e-6).clamp(-10, 10) / 5,
                             freq[:, None].expand_as(w), torch.sign(w)], -1)
            d = d * torch.exp(self.mlp(z).squeeze(-1).clamp(-5, 5))
        return d


class Faithful:
    """FFT across cells + the published code's per-slice Hermitian (lower-triangle) eigendecomposition."""

    def __init__(self, I):
        self.I = I
        work = faithful_slices(I)
        self.idx = torch.tensor([i for i, _ in work])
        self.part = [(k, p) for k, (_, p) in enumerate(work) if p is not None]
        self.freq = torch.tensor([min(i, I - i) / I for i, _ in work], dtype=torch.float32)

    def eig(self, P):
        Pf = torch.fft.fft(P.to(torch.complex64), dim=0)
        A = Pf[self.idx]; del Pf
        H = torch.tril(A) + torch.tril(A, -1).conj().transpose(-1, -2); del A
        return torch.linalg.eigh(H, UPLO='L')

    def recon(self, V, d):
        Xs = (V * d.to(V.dtype).unsqueeze(-2)) @ V.conj().transpose(-1, -2)
        Xf = torch.zeros((self.I,) + Xs.shape[1:], dtype=Xs.dtype)
        Xf = Xf.index_copy(0, self.idx, Xs)
        if self.part:
            pk = torch.tensor([k for k, _ in self.part]); pp = torch.tensor([p for _, p in self.part])
            Xf = Xf.index_copy(0, pp, Xs[pk].conj())
        return torch.fft.ifft(Xf, dim=0).real


def load_package(path):
    pkg = torch.load(path, map_location='cpu', weights_only=False)
    assert pkg.get('format') == FORMAT, f'not a {FORMAT} package: {path}'
    layers = nn.ModuleList([Layer(1.0, pkg['hidden'], True) for _ in range(pkg['n_layers_saved'])])
    layers.load_state_dict(pkg['layers'])
    pkg['modules'] = layers.eval()
    return pkg


def predict(pkg, M, layers=None, verbose=True):
    """M: (I, N, N) input tensor (numpy). Returns the network's completed tensor (I, N, N) float32 numpy."""
    K = layers or pkg['layers_to_use']
    I, N, _ = M.shape
    om = np.transpose(M != 0, (0, 2, 1)); nz = np.nonzero(om)           # same indexing as v008 Chrom
    idx = tuple(torch.from_numpy(x.astype(np.int64)) for x in nz)
    mt = torch.from_numpy(M.transpose(0, 2, 1)[nz].astype(np.float32))
    D = torch.zeros_like(mt); X = torch.zeros(I, N, N)
    fs = Faithful(I)
    with torch.no_grad():
        for k in range(K):
            t0 = time.time()
            P = X.clone(); P[idx] = mt + D
            w, V = fs.eig(P); del P
            X = fs.recon(V, pkg['modules'][k].shrink(w, fs.freq)); del V, w
            c = pkg['coefs'][k]
            if c is not None:
                D = c[0] * D + c[1] * (mt - X[idx])
            if verbose:
                print(f'layer {k + 1}/{K} {time.time() - t0:.0f}s', flush=True)
    return X.numpy()


def cmd_pack(a):
    m = torch.load(os.path.join(a.model_dir, 'model.pt'), map_location='cpu', weights_only=False)
    h = json.load(open(os.path.join(a.model_dir, 'history.json')))
    K = a.layers or h.get('K_star') or m['n_layers']
    assert 1 <= K <= m['n_layers']
    pkg = dict(format=FORMAT, layers=m['layers'], coefs=m['coefs'], n_layers_saved=m['n_layers'], layers_to_use=int(K),
               hidden=m['args']['hidden'], I=19, train_args=m['args'], split=h.get('split'),
               targets=[L['target_iter'] for L in h['layers']],
               metrics_per_layer=[{k: v for k, v in L.items() if k != 'per_cell'} for L in h['layers']],
               admm_schedule=dict(mu0=1e-4, rho=1.1, max_mu=1e10, note='layer k target = ADMM iterate t_k (0-based); '
                                  'threshold init 1/(mu0*rho^t_k)'),
               cv_summary=open(a.cv_summary).read() if a.cv_summary and os.path.exists(a.cv_summary) else None,
               source_dir=os.path.abspath(a.model_dir), created=time.strftime('%Y-%m-%d %H:%M:%S'),
               usage='python scripts/v013_global_model.py predict --pkg <this file> --chrom chrN --out X.npy')
    torch.save(pkg, a.out)
    print(f'saved {a.out}: {m["n_layers"]} layers saved, use {K}; train {h.get("split")}')


def cmd_predict(a):
    pkg = load_package(a.pkg)
    if a.chrom:
        from v006_admm_lean import build_input
        M, _ = build_input(a.chrom)
    else:
        M = np.load(a.input)
    assert M.shape[0] == pkg['I'], f'package trained with I={pkg["I"]} cells, input has {M.shape[0]}'
    t0 = time.time()
    X = predict(pkg, M, a.layers)
    print(f'predicted {X.shape} in {time.time() - t0:.0f}s')
    if a.out:
        np.save(a.out, X.astype(np.float32)); print('wrote', a.out)
    if a.check and a.chrom:
        import v008_global_multichrom as V
        from scipy.stats import spearmanr
        ch = V.Chrom.__new__(V.Chrom)  # reuse v008's evaluation pairs without loading its ADMM run
        ch.name, ch.I, ch.N = a.chrom, M.shape[0], M.shape[1]
        om = np.transpose(M != 0, (0, 2, 1))
        occ = np.nonzero(om.any(axis=(0, 1)))[0]; lo, hi = int(occ.min()), int(occ.max()) + 1
        r = np.random.default_rng(1)
        ei = r.integers(lo, hi, 300000); ej = ei + r.integers(1, 128, 300000); k = ej < hi
        ai = r.integers(lo, hi, 300000); aj = r.integers(lo, hi, 300000); k2 = ai < aj
        pairs = {'near': (ei[k], ej[k]), 'all': (ai[k2], aj[k2])}
        fin = V.load_final(a.chrom)
        sl = lambda x: np.sign(x) * np.log1p(np.abs(x))
        res = {}
        for s, pr in pairs.items():
            v = []
            for c in range(ch.I):
                u = ~om[c, pr[0], pr[1]]
                if u.sum() > 50:
                    v.append(spearmanr(sl(X[c][pr])[u], sl(np.asarray(fin[c])[pr])[u])[0])
            res[s] = float(np.nanmean(v))
        print(f'check {a.chrom} vs final ADMM: near {res["near"]:.4f}  all {res["all"]:.4f}')


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    q = sp.add_parser('pack'); q.add_argument('--model_dir', required=True); q.add_argument('--layers', type=int)
    q.add_argument('--out', required=True); q.add_argument('--cv_summary')
    q = sp.add_parser('predict'); q.add_argument('--pkg', required=True); q.add_argument('--chrom'); q.add_argument('--input')
    q.add_argument('--out'); q.add_argument('--layers', type=int); q.add_argument('--check', action='store_true')
    q.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(getattr(a, 'threads', 2))
    if a.cmd == 'pack':
        cmd_pack(a)
    else:
        assert a.chrom or a.input, 'give --chrom or --input'
        cmd_predict(a)


if __name__ == '__main__':
    main()
