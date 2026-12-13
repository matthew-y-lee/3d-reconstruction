"""v006: memory-lean faithful ADMM (Tensor-FLAMINGO LRTC, t-SVT) for a whole 30 kb chromosome on CPU, float32.

Same iteration as src/LRTC_instrumented.py --mode faithful (the published code, including its quirks: per-slice
np.linalg.svd(hermitian=True) = eigh of the lower triangle with signed soft-thresholding; slices 1 and I-1 never
thresholded; the conjugate-partner overwrite order), but it stores only:
  X      dense (I, N, N) float32
  Y_obs  dual on omega (float64), M_obs input on omega
using the exact structure of that ADMM (off omega Y == 0 and E == -X; on omega E == 0), so
  prox input P = X off omega, M + Y/mu on omega;   dY = M - X on omega, 0 elsewhere;
  chg = max(max|X_new - X_old|, max_omega |M - X_new|);   resid = ||M - X_new||_omega.
The FFT across cells is done one Fourier slice at a time; peak memory is about X + 9 complex slices
(chr20, N = 2101: about 1 GB) instead of ~7 GB for the float64 dense code.

Outputs in <out_dir>/<chrom>_30kb/ (LRTCRun-compatible: src/lrtc_dataset_utils.py):
  high_resolution_instrumented/input_sparse.npz, meta.json, iter_log.csv,
  high_resolution_instrumented/snapshots/X_iter{last:04d}.npy   final X, float32 upper triangle (lossless in
                                                                faithful mode since X[n] = X[I-n]^T)
  high_resolution_instrumented/final_dual.npz                  Y_obs, mu_next, n_iter, converged
  checkpoint.pt (every --ckpt_every iterations, resumable; deleted when done)
Usage: python v006_admm_lean.py --chrom chr22 --out_dir DIR [--threads 6] [--crop lo:hi] [--check_iters 3] [--device cuda]
v023: --r6_tensor NAME --r6_dir DIR --r6_assign TSV [--res 300000] runs the same ADMM on a mouse R6 tensor (cell-type
metapixels, class pseudobulk or random mixed-type control of scripts/v023_metapixels.py), built from the per-pixel
counts of scripts/v023_class_tensors.py with the same tflamingo_prep linear transform as K562, slices in the
metapixel order (no RawCount file-name reordering). Output <out_dir>/<NAME>/<chrom>_<res>kb[_crop..]/.
Paths: the data root defaults to the external drive; set TFL_EXT=<dir holding cell_manifest.tsv and gen_test/raw> to
run elsewhere (e.g. the cluster). src/ is found next to this script's folder.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/src')
import generate_training_data as g  # noqa: E402
import tflamingo_prep as tp  # noqa: E402
sys.path.insert(0, f'{ROOT}/scripts')

EXT = os.environ.get('TFL_EXT', 'data')
PAPER_CELLS = [l.split('\t')[2] for l in open(f'{EXT}/cell_manifest.tsv')][1:]   # Cell_1..Cell_19


def build_input(chrom, res=30000):
    """Pipeline input (tflamingo_prep port, checked on chr21 by v005_prep_chr_30kb.py), tensor order."""
    contacts, cells = g.load_contacts('k562_snhic', f'{EXT}/gen_test/raw', [chrom])
    have = [c['gsm'] for c in cells]
    idx = [have.index(x) for x in PAPER_CELLS]
    N = tp.n_bins('hg19', chrom, res)
    binned = [tp.bin_contacts(contacts[chrom][k], res, N) for k in idx]
    trans = tp.linear_transform(binned, res)
    order = tp.lrtc_order(len(idx))
    M = np.stack([tp.to_dense(trans[o], N) for o in order])
    return M, [f'RawCount_Cell_{o + 1}.txt' for o in order]


def build_input_r6(tensor, chrom, res, r6_dir, assign_path, lo=0, hi=None, depth_to_metapixel=False):
    """v023: R6 tensor input (slice order = metapixel order), same binning/transform path as build_input.
    The transform uses the whole chromosome (totals, missing rate, diagonal); only [lo:hi] is made dense.
    v037 depth_to_metapixel: before the transform, scale every slice's counts so its total equals the mean total of a
    cell-type metapixel slice on this chromosome (= all QC-pixel contacts / number of cell-type slices). For the class
    pseudobulk, whose slices pool whole classes: the K562 regression in linear_transform (exp of ... + B4 d1[i] d1[j])
    explodes at pooled depth (300 kb inputs up to 1e50); scaled to metapixel depth it stays in the range of the
    cell-type tensors. Counts become fractional; the nonzero pattern (missing rate) is unchanged."""
    import pandas as pd
    from v023_class_tensors import load_slices
    A = pd.read_csv(assign_path, sep='\t')
    slices = load_slices(r6_dir, A, tensor, chrom, res)
    N = slices[0].N
    if depth_to_metapixel:
        ct = A[A.kind == 'celltype']
        n_ref = len(ct.drop_duplicates(['tensor', 'slice']))
        pool = sum(sum(x.total() for x in load_slices(r6_dir, A, t, chrom, res)) for t in ct.tensor.unique())
        ref = pool / n_ref
        for x in slices:
            if x.total() > 0:
                x.v = x.v * (ref / x.total())
        print(f'{chrom}: slices scaled to the mean cell-type metapixel total {ref:.0f} (pool {pool:.0f} / {n_ref} slices)',
              flush=True)
    trans = tp.linear_transform(slices, res)
    M = np.stack([tp.to_dense(t, N, lo, hi) for t in trans])
    return M, [f'{tensor}_slice{k}' for k in range(len(slices))]


def faithful_plan(I):
    """Emulate the original slice loop: which slices get an own decomposition and which end up as conj copies."""
    halfn3 = math.ceil(I / 2)
    work = [(0, 1.0, None)] + [(i, 2.0, I - i) for i in range(2, halfn3 + 1)]
    if I % 2 == 0:
        work.append((halfn3 + 1, 1.0, None))
    eff = {}
    for i, _, p in work:
        eff[i] = (i, False)
        if p is not None:
            eff[p] = (i, True)
    return work, eff


class Lean:
    def __init__(self, M, dtype=torch.float32, device='cpu'):
        self.I, self.N, _ = M.shape
        self.dev = torch.device(device)
        self.rdt = dtype
        self.cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
        om = np.transpose(M != 0, (0, 2, 1))                       # original: omega = transposed pattern
        nz = np.nonzero(om)
        self.oc, self.oi, self.oj = (torch.from_numpy(x.astype(np.int64)).to(self.dev) for x in nz)
        self.Mo = torch.from_numpy(M[nz].astype(np.float64)).to(self.dev)
        self.work, self.eff = faithful_plan(self.I)
        self.own = sorted({s for s, _ in self.eff.values()})        # slices needing an eigendecomposition
        self.lin = (self.oi * self.N + self.oj)

    def init_X(self):
        X = torch.zeros(self.I, self.N, self.N, dtype=self.rdt, device=self.dev)
        X[self.oc, self.oi, self.oj] = self.Mo.to(self.rdt)
        return X

    def step(self, X, Yo, mu):
        """One ADMM iteration in place on X. Returns X, tnn, ranks, chgX, dY_obs (float64)."""
        I, N = self.I, self.N
        tau = 1.0 / mu
        corr = (self.Mo + Yo / mu) - X[self.oc, self.oi, self.oj].double()      # P - X on omega
        F, spec = {}, {}
        for k in self.own:
            ph = torch.exp(-2j * math.pi * torch.arange(I, dtype=torch.float64, device=self.dev) * k / I)
            phl = ph.tolist()
            Pf = torch.zeros(N, N, dtype=self.cdt, device=self.dev)
            for c in range(I):
                Pf.add_(X[c].to(self.cdt), alpha=phl[c])
            pc = (corr * ph[self.oc]).to(self.cdt)
            Pf.view(-1).index_add_(0, self.lin, pc)
            H = torch.tril(Pf) + torch.tril(Pf, -1).conj().transpose(0, 1)
            del Pf
            w, V = torch.linalg.eigh(H)                              # = svd(hermitian=True) on the lower triangle
            del H
            d = torch.sign(w) * torch.relu(w.abs() - tau)
            keep = d != 0
            spec[k] = (float(d.abs().sum()), int(keep.sum()))
            Vk = V[:, keep]; del V
            F[k] = (Vk * d[keep].to(self.cdt)) @ Vk.conj().transpose(0, 1)
            del Vk
        wsum = {i: w for i, w, _ in self.work}
        tnn = sum(wsum[i] * spec[i][0] for i in wsum if i in spec) / I     # logging only, as the original
        ranks = [spec[i][1] for i, _, _ in self.work if i in spec]
        chgX = 0.0
        for c in range(I):
            acc = torch.zeros(N, N, dtype=self.cdt, device=self.dev)
            for j, (s, cj) in self.eff.items():
                ph = complex(np.exp(2j * np.pi * c * j / I))
                acc.add_(F[s].conj() if cj else F[s], alpha=ph)
            xn = (acc.real / I).to(self.rdt)
            chgX = max(chgX, float((xn - X[c]).abs().max()))
            X[c] = xn
        del F
        dY = self.Mo - X[self.oc, self.oi, self.oj].double()
        return X, tnn, ranks, chgX, dY


def upper(X):
    iu = np.triu_indices(X.shape[-1])
    return X[:, iu[0], iu[1]].astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--chrom', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--max_iter', type=int, default=150)
    p.add_argument('--tol', type=float, default=1e-4)
    p.add_argument('--mu', type=float, default=1e-4)
    p.add_argument('--rho', type=float, default=1.1)
    p.add_argument('--max_mu', type=float, default=1e10)
    p.add_argument('--dtype', default='float32', choices=['float32', 'float64'])
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', default='cpu', help='cpu or cuda')
    p.add_argument('--ckpt_every', type=int, default=10)
    p.add_argument('--ckpt_dir', default='', help='where checkpoint.pt goes (default: the output folder)')
    p.add_argument('--crop', default='', help='lo:hi bins (testing only)')
    p.add_argument('--save_dual', action='store_true', help='save dual/dual_iter{t:04d}.npz (Y_obs, mu_next) every iteration')
    p.add_argument('--snap_iters', default='', help='comma list of iterations at which to also save X (upper triangle)')
    p.add_argument('--dual_iters', default='', help='v033: comma list of iterations at which to save dual/dual_iter{t:04d}.npz '
                   '(as --save_dual, but only these iterations)')
    p.add_argument('--r6_tensor', default='', help='v023: R6 tensor name from assignments.tsv')
    p.add_argument('--r6_dir', default='', help='v023: v023_class_tensors.py output dir')
    p.add_argument('--r6_assign', default='', help='v023: v023_metapixels.py assignments.tsv')
    p.add_argument('--res', type=int, default=30000, help='v023 R6 input only (K562 input is 30 kb)')
    p.add_argument('--r6_depth_to_metapixel', action='store_true',
                   help='v037: scale slices to the mean cell-type metapixel depth before the transform (class pseudobulk)')
    p.add_argument('--check_iters', type=int, default=0,
                   help='chr21 only: run this many iterations, compare with the pipeline snapshots, stop')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dt = torch.float32 if a.dtype == 'float32' else torch.float64
    crop = f'_crop{a.crop.replace(":", "-")}' if a.crop else ''
    out = (os.path.join(a.out_dir, a.r6_tensor, f'{a.chrom}_{a.res // 1000}kb{crop}') if a.r6_tensor
           else os.path.join(a.out_dir, f'{a.chrom}_30kb{crop}'))
    inst = os.path.join(out, 'high_resolution_instrumented')
    os.makedirs(f'{inst}/snapshots', exist_ok=True)
    if os.path.exists(f'{inst}/final_dual.npz') and not a.check_iters:
        print('done already:', out); return
    t0 = time.time()
    if a.r6_tensor:
        lo, hi = map(int, a.crop.split(':')) if a.crop else (0, None)
        M, files = build_input_r6(a.r6_tensor, a.chrom, a.res, a.r6_dir, a.r6_assign, lo, hi, a.r6_depth_to_metapixel)
    else:
        M, files = build_input(a.chrom)
    if a.crop and not a.r6_tensor:
        lo, hi = map(int, a.crop.split(':')); M = M[:, lo:hi, lo:hi].copy()
    I, N = M.shape[0], M.shape[1]
    S = Lean(M, dt, a.device)
    print(f'{a.chrom}: I={I} N={N} |omega|={len(S.Mo)} input {time.time() - t0:.0f}s, own slices {S.own}', flush=True)
    if len(S.Mo) == 0:
        raise SystemExit(f'{a.chrom}: empty input tensor (no observed entries), stopping')
    nz = np.argwhere(M != 0)
    np.savez_compressed(f'{inst}/input_sparse.npz', idx=nz.astype(np.int32), val=M[M != 0],
                        shape=np.array(M.shape), files=np.array(files))
    with open(f'{out}/high_resolution_input_file_index.csv', 'w') as fh:
        fh.write(',0\n' + ''.join(f'{k},{f}\n' for k, f in enumerate(files)))
    meta = dict(vars(a), I=I, N=N, n_obs=len(S.Mo), files=files, mode='faithful', solver='v006_admm_lean.py',
                snapshot_layout='float32 (I, N*(N+1)/2): upper triangle incl. diagonal, np.triu_indices(N) order',
                iteration_semantics='snapshot at iter t = X after ADMM iteration t (0-based)')
    json.dump(meta, open(f'{inst}/meta.json', 'w'), indent=2, default=str)
    del M

    ck = os.path.join(a.ckpt_dir or out, f'checkpoint_{a.chrom}.pt')
    if os.path.exists(ck) and not a.check_iters:
        s = torch.load(ck, weights_only=False, map_location=S.dev)
        X, Yo, mu, start, rows = s['X'], s['Yo'], s['mu'], s['it'] + 1, s['rows']
        print('resumed after iteration', s['it'], flush=True)
    else:
        X, Yo, mu, start, rows = S.init_X(), torch.zeros(len(S.Mo), dtype=torch.float64, device=S.dev), a.mu, 0, []
    n_iter = a.check_iters or a.max_iter
    snaps = {int(x) for x in a.snap_iters.split(',') if x.strip()}
    dual_its = {int(x) for x in a.dual_iters.split(',') if x.strip()}
    converged, it = False, start - 1
    tstart = time.time()
    for it in range(start, n_iter):
        ts = time.time(); mu_used = mu
        X, tnn, ranks, chgX, dY = S.step(X, Yo, mu)
        res = float(torch.linalg.vector_norm(dY)); chg = max(chgX, float(dY.abs().max()))
        if chg < a.tol:
            converged = True
        else:
            Yo += mu * dY
            mu = min(a.rho * mu, a.max_mu)
        rows.append(dict(iter=it, mu=mu_used, threshold=1.0 / mu_used, resid_norm=res, chg=chg, tnn=tnn,
                         max_tubal_rank=max(ranks), seconds=round(time.time() - ts, 2)))
        print(f'iter {it} mu={mu_used:.3g} res={res:.4g} chg={chg:.4g} rank={max(ranks)} {time.time() - ts:.1f}s',
              flush=True)
        if a.check_iters:
            ref = np.load(f'{EXT}/pipeline3/LRTC_high_res_contact_maps/high_resolution_instrumented/snapshots/'
                          f'X_iter{it:04d}.npy')
            u = upper(X.cpu().numpy())
            print(f'  vs pipeline X_iter{it:04d}: max rel. diff {np.abs(u - ref).max() / np.abs(ref).max():.2e}',
                  flush=True)
        if a.save_dual or it in dual_its:
            os.makedirs(f'{inst}/dual', exist_ok=True)
            np.savez(f'{inst}/dual/dual_iter{it:04d}.npz', Y_obs=Yo.cpu().numpy(), mu_next=mu, iter=it)
        if it in snaps:
            np.save(f'{inst}/snapshots/X_iter{it:04d}.npy', upper(X.cpu().numpy()))
        if a.ckpt_every and (it + 1) % a.ckpt_every == 0 and not a.check_iters and it + 1 < n_iter:
            torch.save(dict(X=X, Yo=Yo, mu=mu, it=it, rows=rows), ck + '.tmp'); os.replace(ck + '.tmp', ck)
        if converged:
            break
    import pandas as pd
    pd.DataFrame(rows).to_csv(f'{inst}/iter_log.csv', index=False)
    if a.check_iters:
        return
    np.save(f'{inst}/snapshots/X_iter{it:04d}.npy', upper(X.cpu().numpy()))
    np.savez(f'{inst}/final_dual.npz', Y_obs=Yo.cpu().numpy(), mu_next=mu, n_iter=it + 1, converged=converged)
    if os.path.exists(ck):
        os.remove(ck)
    print(f'done {out}: {it + 1} iterations, converged={converged}, {time.time() - tstart:.0f}s', flush=True)
    if S.dev.type == 'cuda':
        print(f'peak GPU memory {torch.cuda.max_memory_allocated(S.dev) / 1e9:.2f} GB', flush=True)


if __name__ == '__main__':
    main()
