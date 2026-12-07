"""v005: whole-chromosome 30 kb Tensor-FLAMINGO tensor completion (ADMM t-SVD) on a GPU, for K562 snHi-C.

Builds the input exactly like the pipeline (tflamingo_prep port of tflamingo.linear_transformation; checked against
pipeline3 chr21 to 1.6e-10 by v005_prep_chr_30kb.py), stacks the cells in the pipeline's tensor order (file names
RawCount_Cell_1..n sorted as strings) and runs the faithful ADMM with the per-iteration numerics of
lrtc_gpu.admm_batch (= lrtc_core.admm = LRTC_instrumented.py) for one problem, keeping the GPU memory to one problem.

Outputs in <out_dir>/<chrom>_<res//1000>kb/ (same layout as pipeline3/LRTC_high_res_contact_maps):
  high_resolution.npy                 final X (I, N, N) float64, tensor order
  high_resolution_input_file_index.csv tensor slice -> RawCount_Cell_k (Cell_k = k-th GSM of --cells)
  high_resolution_instrumented/
     input_sparse.npz                 idx (n, 3), val, shape of the input tensor
     iter_log.csv                     iter, mu, resid, chg, tnn, rank per thresholded slice, seconds
     snapshots/X_iter{t:04d}.npy      X after iteration t (upper triangle incl. diagonal, float32) for --snap_iters
                                      and the final iteration
     dual/Y_obs.npy, mu_next.npy      (--save_dual) dual on omega for every iteration, float32
     checkpoint.pt                    X, E, Y, mu, iteration, logs every --ckpt_every iterations (resume after a
                                      disconnect; deleted at the end unless --keep_ckpt)
     meta.json
Usage: python v005_solve_fullchrom_gpu.py --chrom chr22 --data_dir RAW --out_dir OUT [--dtype float64]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_training_data as g  # noqa: E402
import lrtc_gpu as lg  # noqa: E402
import tflamingo_prep as tp  # noqa: E402

PAPER_CELLS = 'GSM2109974,GSM2109985,GSM2109990,GSM2109993,GSM2110002,GSM2110017,GSM2110018,GSM2110026,GSM2110031,GSM2110076,GSM2110082,GSM2110084,GSM2110086,GSM2110087,GSM2110090,GSM2110092,GSM2110097,GSM2110101,GSM2110109'   # cell_manifest.tsv order: Cell_1..Cell_19 of the pipeline


def build_input(chrom, data_dir, cells_gsm, res):
    contacts, cells = g.load_contacts('k562_snhic', data_dir, [chrom])
    have = [c['gsm'] for c in cells]
    idx = [have.index(x) for x in cells_gsm]
    N = tp.n_bins('hg19', chrom, res)
    binned = [tp.bin_contacts(contacts[chrom][k], res, N) for k in idx]          # R order: Cell_1..Cell_n
    trans = tp.linear_transform(binned, res)
    order = tp.lrtc_order(len(idx))                                               # tensor slice -> Cell index
    M = np.stack([tp.to_dense(trans[o], N) for o in order])
    files = [f'RawCount_Cell_{o + 1}.txt' for o in order]
    return M, files, N


def upper(X):
    iu = np.triu_indices(X.shape[-1])
    return X[:, iu[0], iu[1]].astype(np.float32)


def need_gb(I, N, dtype):
    return I * N * N * (16 if dtype == torch.float64 else 8) * 14 / 1e9


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--chrom', required=True)
    p.add_argument('--data_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--cells', default=PAPER_CELLS, help="comma list of GSMs = Cell_1..Cell_n (default: the paper's 19)")
    p.add_argument('--res', type=int, default=30000)
    p.add_argument('--mode', default='faithful', choices=['faithful', 'corrected'])
    p.add_argument('--max_iter', type=int, default=150)
    p.add_argument('--tol', type=float, default=1e-4)
    p.add_argument('--mu', type=float, default=1e-4)
    p.add_argument('--rho', type=float, default=1.1)
    p.add_argument('--max_mu', type=float, default=1e10)
    p.add_argument('--dtype', default='float64', choices=['float64', 'float32'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--snap_iters', default='0,1,2,3,5,10,15,20,30,50,75,100,125')
    p.add_argument('--save_dual', action='store_true')
    p.add_argument('--ckpt_every', type=int, default=10)
    p.add_argument('--keep_ckpt', action='store_true')
    p.add_argument('--crop', default='', help='lo:hi bins, for testing only (diagonal block)')
    a = p.parse_args()
    dt = torch.float64 if a.dtype == 'float64' else torch.float32
    dev = torch.device(a.device)
    out = os.path.join(a.out_dir, f'{a.chrom}_{a.res // 1000}kb')
    inst = os.path.join(out, 'high_resolution_instrumented')
    for d in (inst, f'{inst}/snapshots', f'{inst}/dual'):
        os.makedirs(d, exist_ok=True)
    if os.path.exists(f'{out}/high_resolution.npy'):
        print('done already:', out); return

    t0 = time.time()
    M_np, files, N = build_input(a.chrom, a.data_dir, a.cells.split(','), a.res)
    if a.crop:
        lo, hi = map(int, a.crop.split(':'))
        M_np = M_np[:, lo:hi, lo:hi].copy(); N = hi - lo
    I = M_np.shape[0]
    print(f'{a.chrom}: I={I} cells, N={N} bins, {int((M_np != 0).sum())} observed entries; '
          f'input built in {time.time() - t0:.0f}s', flush=True)
    if dev.type == 'cuda':
        tot = torch.cuda.get_device_properties(dev).total_memory / 1e9
        print(f'GPU {torch.cuda.get_device_name(dev)} {tot:.0f} GB; estimated need {need_gb(I, N, dt):.1f} GB '
              f'({a.dtype})', flush=True)
    with open(f'{out}/high_resolution_input_file_index.csv', 'w') as fh:
        fh.write(',0\n' + ''.join(f'{k},{f}\n' for k, f in enumerate(files)))
    nz = np.argwhere(M_np != 0)
    np.savez_compressed(f'{inst}/input_sparse.npz', idx=nz.astype(np.int32), val=M_np[M_np != 0],
                        shape=np.array(M_np.shape))

    M = torch.from_numpy(M_np).to(dev, dt)
    del M_np
    omega = (M != 0).transpose(1, 2).contiguous()               # original: transposed observed pattern
    prox = lg._Prox(I, a.mode, dev)
    snap_iters = {int(x) for x in a.snap_iters.split(',') if x.strip()}
    ck = f'{inst}/checkpoint.pt'
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        X, E, Y, mu, start, logs = s['X'], s['E'], s['Y'], s['mu'], s['it'] + 1, s['logs']
        Yobs = s.get('Yobs', [])
        print('resumed from iteration', start, flush=True)
    else:
        X = torch.where(omega, M, torch.zeros_like(M)); E = torch.zeros_like(M); Y = torch.zeros_like(M)
        mu, start, logs, Yobs = a.mu, 0, [], []
    converged, it = False, start - 1
    for it in range(start, a.max_iter):
        ts = time.time()
        mu_used = mu
        Xn, tnn, rank = prox((-E + M + Y / mu)[None], torch.tensor([1.0 / mu], device=dev, dtype=torch.float64))
        Xn = Xn[0]
        chgX = float((X - Xn).abs().max())
        En = M - Xn + Y / mu
        En[omega] = 0
        chgE = float((E - En).abs().max())
        dY = M - Xn - En
        res = float(torch.linalg.vector_norm(dY.flatten()))
        chg = max(chgX, chgE, float(dY.abs().max()))
        X, E = Xn, En
        del Xn, En
        if chg < a.tol:
            converged = True
        else:
            Y = Y + mu * dY
            mu = min(a.rho * mu, a.max_mu)
        del dY
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        logs.append(dict(iter=it, mu=mu_used, resid=res, chg=chg, tnn=float(tnn[0]),
                         rank=[int(r) for r in rank[0].cpu()], seconds=round(time.time() - ts, 2)))
        if a.save_dual:
            Yobs.append(Y[omega].float().cpu().numpy())
        if it in snap_iters:
            np.save(f'{inst}/snapshots/X_iter{it:04d}.npy', upper(X.double().cpu().numpy()))
        print(f'iter {it:3d}  mu {mu_used:.3g}  resid {res:.4g}  chg {chg:.4g}  {logs[-1]["seconds"]:.1f}s', flush=True)
        if converged:
            break
        if a.ckpt_every and (it + 1) % a.ckpt_every == 0:
            torch.save(dict(X=X, E=E, Y=Y, mu=mu, it=it, logs=logs, Yobs=Yobs), ck + '.tmp')
            os.replace(ck + '.tmp', ck)

    Xf = X.double().cpu().numpy()
    np.save(f'{inst}/snapshots/X_iter{it:04d}.npy', upper(Xf))
    import csv
    with open(f'{inst}/iter_log.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['iter', 'mu', 'resid', 'chg', 'tnn', 'rank', 'seconds'])
        for L in logs:
            w.writerow([L['iter'], L['mu'], L['resid'], L['chg'], L['tnn'], ';'.join(map(str, L['rank'])), L['seconds']])
    if a.save_dual and Yobs:
        np.save(f'{inst}/dual/Y_obs.npy', np.stack(Yobs))
        np.save(f'{inst}/dual/mu_next.npy', np.array([L['mu'] for L in logs[1:]] + [mu]))
    json.dump(dict(chrom=a.chrom, res=a.res, I=I, N=N, mode=a.mode, dtype=a.dtype, max_iter=a.max_iter, tol=a.tol,
                   mu=a.mu, rho=a.rho, max_mu=a.max_mu, n_iter=it + 1, converged=converged, cells=a.cells.split(','),
                   tensor_files=files, seconds_total=round(time.time() - t0, 1),
                   device=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'),
              open(f'{inst}/meta.json', 'w'), indent=1)
    np.save(f'{out}/high_resolution.npy.tmp.npy', Xf)
    os.replace(f'{out}/high_resolution.npy.tmp.npy', f'{out}/high_resolution.npy')
    if os.path.exists(ck) and not a.keep_ckpt:
        os.remove(ck)
    print(f'finished {a.chrom}: {it + 1} iterations, converged={converged}, {time.time() - t0:.0f}s total', flush=True)


if __name__ == '__main__':
    main()
