"""Instrumented, memory-lean version of Paralized_Low_rank_tensor_completion_FFTW.py.

Runs the same ADMM tubal-rank (t-SVD) tensor completion and, in addition to the final
completed tensor, records intermediate quantities that are useful as training data for a
learned surrogate (e.g. a transformer that maps the sparse input tensor to the completed one):

  <out>/<suffix>.npy                    final completed tensor X (real float64, shape I x N x N);
                                        drop-in replacement for the original output, readable by
                                        Extract_matrix_from_LRTC.py
  <out>/<suffix>.txt                    iteration log in the original format (iter, ||dY||, chg)
  <out>/<suffix>_input_file_index.csv   tensor index -> input file (same as the original)
  <out>/<suffix>_instrumented/
      input_sparse.npz                  observed entries: idx (n,3) int32 [cell,row,col], val (n,) float64,
                                        shape; omega = these indices
      iter_log.csv                      per-iteration scalars: mu, threshold, ||dY||, chgX, chgE, chg,
                                        tnn, max tubal rank, n_obs, rel change, wall time
      spectra.npz                       per-iteration singular values of every Fourier slice that was
                                        thresholded: sv[iter, slice, :] (float32, before shrinkage),
                                        rank[iter, slice] (number kept after soft-threshold)
      snapshots/X_iter{t:04d}.npy       X after iteration t, float32, upper triangle (incl. diagonal)
                                        of each cell's matrix, shape (I, N*(N+1)/2)
      dual/dual_iter{t:04d}.npz         every iteration: Y_obs = Y on omega (float64, input_sparse idx
                                        order) after iteration t, mu_next = mu used by iteration t+1
      states/state_iter{t:04d}.npz      full ADMM state (X, E, Y as float32 full tensors, mu) at
                                        selected iterations (redundant spot-checks, see below)

ADMM structure (verified exactly): off omega Y == 0 and E == -X; on omega E == 0. Hence the
input of the prox (low-rank) step of iteration t+1,  P = M - E_t + Y_t / mu_next, is
  P = X_t off omega,   P = M + Y_t / mu_next on omega
so snapshots/X_iter{t} + dual/dual_iter{t} give every iteration's (input -> output) pair;
see src/lrtc_dataset_utils.py. Iteration 0's input is M itself (X_init = M on omega, E=Y=0).
In faithful mode X[n] == X[I-n]^T (tensor index mod I), so the upper-triangle snapshots are
lossless; in corrected mode every X[n] is symmetric.
      final_state.npz                   final E, Y (float32), mu, n_iter, converged flag (final X is <suffix>.npy)
      meta.json                         all parameters + array layout description

Numerics: by default (--mode faithful) this reproduces the original script exactly, including
two quirks of its t-SVD step:
  * Fourier slices 1 and I-1 are never thresholded (left at zero); the loop starts at 2
    (off-by-one from the 1-indexed MATLAB reference implementation).
  * np.linalg.svd(..., hermitian=True) is applied to every slice although slices other than
    the DC (and Nyquist) slice are complex-symmetric, not Hermitian.
--mode corrected uses the textbook t-SVT (all slices, general complex SVD).

Memory: X, E, Y and M are stored as real float64 arrays (the original keeps them complex128;
their imaginary parts are pure FFT round-off because conjugate symmetry along the cell axis is
preserved). Only truncated factors of each slice's SVD are kept. Peak memory is about
4 real + 2 complex tensors instead of ~8 complex tensors.
"""
import argparse
import json
import logging
import math
import os
import time

import numpy as np
import pandas as pd
import scipy.fft as sfft

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)
logger = logging.getLogger("LRTC")

DEFAULT_SNAPSHOTS = "0,1,2,3,4,5,7,10,15,20,30,40,50,60,75,90,100,110,125,140"
DEFAULT_STATES = "10,50,100"


def parse_args():
    p = argparse.ArgumentParser("")
    p.add_argument("-i", help="input folder of transformed dense contact maps", required=True)
    p.add_argument("-o", help="output folder", required=True)
    p.add_argument("-s", help="suffix", required=True)
    p.add_argument("-t", help="tolerance", default=1e-4, type=float)
    p.add_argument("-max_iter", default=500, type=int)
    p.add_argument("-mu", default=1e-4, type=float)
    p.add_argument("-max_mu", default=1e10, type=float)
    p.add_argument("-rho", default=1.1, type=float)
    p.add_argument("-n_core", default=8, type=int)
    p.add_argument("--mode", choices=["faithful", "corrected"], default="faithful")
    p.add_argument("--snapshot_iters", default=DEFAULT_SNAPSHOTS,
                   help="comma list of iterations at which to save X (upper-tri float32); "
                        "'all' for every iteration; the final iterate is always saved")
    p.add_argument("--state_iters", default=DEFAULT_STATES,
                   help="comma list of iterations at which to save full (X,E,Y,mu) state")
    return p.parse_args()


def parse_iters(s):
    if s.strip().lower() == "all":
        return "all"
    return set(int(x) for x in s.split(",") if x.strip() != "")


def slices_faithful(I):
    """(slice, weight) pairs thresholded by the original code, and conjugate partners."""
    halfn3 = math.ceil(I / 2)
    work = [(0, 1.0, None)]
    for i in range(2, halfn3 + 1):
        work.append((i, 2.0, I - i))
    if I % 2 == 0:
        work.append((halfn3 + 1, 1.0, None))
    return work


def slices_corrected(I):
    work = [(0, 1.0, None)]
    for i in range(1, (I + 1) // 2):
        work.append((i, 2.0, I - i))
    if I % 2 == 0:
        work.append((I // 2, 1.0, None))
    return work


def prox_tnn(Yin, rho, work, hermitian, n_cores, N):
    """Singular value thresholding in the Fourier domain along the cell axis.
    Returns real X, tnn, and per-slice (sv, rank) for logging."""
    I = Yin.shape[0]
    Yf = sfft.fft(Yin, axis=0, workers=n_cores)
    factors = {}
    tnn = 0.0
    spec = {}
    for (i, w, partner) in work:
        U, S, V = np.linalg.svd(Yf[i], hermitian=hermitian)
        r = int(np.sum(S > rho))
        spec[i] = (S.astype(np.float32), r)
        if r >= 1:
            Sr = S[:r] - rho
            factors[i] = (U[:, :r] * Sr, V[:r, :])
            tnn += w * float(np.sum(Sr))
        del U, V
    del Yf
    Xf = np.zeros((I, N, N), dtype=np.complex128)
    for (i, w, partner) in work:
        if i in factors:
            US, V = factors[i]
            Xf[i] = US @ V
        if partner is not None:
            Xf[partner] = Xf[i].conjugate()
    tnn /= I
    X = sfft.ifft(Xf, axis=0, workers=n_cores, overwrite_x=True)
    del Xf
    imag_max = float(np.max(np.abs(X.imag)))
    return np.ascontiguousarray(X.real), tnn, spec, imag_max


def upper_tri(X, iu):
    return np.stack([x[iu] for x in X]).astype(np.float32)


def main():
    a = parse_args()
    out = a.o
    inst = os.path.join(out, a.s + "_instrumented")
    os.makedirs(os.path.join(inst, "snapshots"), exist_ok=True)
    os.makedirs(os.path.join(inst, "states"), exist_ok=True)
    os.makedirs(os.path.join(inst, "dual"), exist_ok=True)
    snap_iters = parse_iters(a.snapshot_iters)
    state_iters = parse_iters(a.state_iters)

    # ---- read input exactly like the original (lexicographic file order) ----
    files = sorted(f for f in os.listdir(a.i) if not f.startswith("."))  # skip ._* (FAT/exFAT metadata)
    logger.info("These files are in use: %s", files)
    pd.DataFrame(files).to_csv(os.path.join(out, a.s + "_input_file_index.csv"))
    first = pd.read_csv(os.path.join(a.i, files[0]), header=None, sep="\t").values
    N = first.shape[0]
    I = len(files)
    M = np.empty((I, N, N), dtype=np.float64)
    for idx, f in enumerate(files):
        tmp = pd.read_csv(os.path.join(a.i, f), header=None, sep="\t").values
        if tmp.shape[0] != N:
            raise ValueError("scHi-C in this chromosome has different dimensions")
        M[idx] = tmp
    if np.isnan(M).any():
        raise ValueError("NaN in input tensor")
    # omega: original uses {(i,k,j) : M[i,j,k] != 0}, i.e. the transposed pattern
    omega = np.transpose(M != 0, (0, 2, 1)).copy()
    nz = np.argwhere(omega)
    np.savez_compressed(os.path.join(inst, "input_sparse.npz"),
                        idx=nz.astype(np.int32), val=M[omega], shape=np.array(M.shape),
                        files=np.array(files))
    n_obs = int(omega.sum())
    logger.info("I=%d N=%d |omega|=%d (%.4f%% observed)", I, N, n_obs, 100 * n_obs / M.size)

    work = slices_faithful(I) if a.mode == "faithful" else slices_corrected(I)
    hermitian = a.mode == "faithful"
    slice_ids = [w[0] for w in work]
    iu = np.triu_indices(N)

    meta = dict(vars(a), I=I, N=N, n_obs=n_obs, files=files, thresholded_slices=slice_ids,
                svd_hermitian=hermitian,
                snapshot_layout="float32 (I, N*(N+1)/2): upper triangle incl. diagonal, "
                                "np.triu_indices(N) order, per cell in tensor order",
                state_layout="float32 full (I,N,N) X, E, Y; mu scalar used for the NEXT iteration",
                iteration_semantics="snapshot/state at iter t = values after ADMM iteration t "
                                    "(0-based) has finished, including the Y/mu update")
    with open(os.path.join(inst, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    # ---- ADMM (same update order as the original opt()) ----
    X = np.where(omega, M, 0.0)
    E = np.zeros_like(M)
    Y = np.zeros_like(M)
    mu = a.mu
    log, rows, sv_hist, rank_hist = [], [], [], []
    converged = False
    t_start = time.time()
    it = -1
    for it in range(a.max_iter):
        t0 = time.time()
        mu_used = mu
        Xk = X
        X, tnn, spec, imag_max = prox_tnn(-E + M + Y / mu, 1.0 / mu, work, hermitian, a.n_core, N)
        chgX = float(np.max(np.abs(Xk - X)))
        del Xk
        Enew = M - X + Y / mu
        Enew[omega] = 0.0
        chgE = float(np.max(np.abs(E - Enew)))
        E = Enew
        dY = M - X - E
        res = float(np.linalg.norm(dY.ravel()))
        chg = max(chgX, chgE, float(np.max(np.abs(dY))))
        sv_hist.append(np.stack([spec[i][0] for i in slice_ids]))
        rank_hist.append([spec[i][1] for i in slice_ids])
        xnorm = float(np.linalg.norm(X.ravel()))
        if chg < a.t:
            converged = True
        else:
            Y += mu * dY
            mu = min(a.rho * mu, a.max_mu)
            log.append([it, res, chg])
        del dY
        dt = time.time() - t0
        rows.append(dict(iter=it, mu=mu_used, threshold=1.0 / mu_used, resid_norm=res,
                         chgX=chgX, chgE=chgE, chg=chg, tnn=tnn,
                         max_tubal_rank=max(r for r in rank_hist[-1]), X_norm=xnorm,
                         fft_imag_max=imag_max, seconds=dt))
        logger.info("iter %d mu=%.3g res=%.4g chg=%.4g tnn=%.4g rank=%s %.1fs",
                    it, mu_used, res, chg, tnn, rank_hist[-1], dt)
        pd.DataFrame(rows).to_csv(os.path.join(inst, "iter_log.csv"), index=False)
        # dual variable on the observed entries (Y is exactly 0 elsewhere) + mu for the next
        # iteration: with the X snapshot this determines the next prox input exactly
        np.savez(os.path.join(inst, "dual", f"dual_iter{it:04d}.npz"), Y_obs=Y[omega], mu_next=mu,
                 iter=it)
        if snap_iters == "all" or it in snap_iters:
            np.save(os.path.join(inst, "snapshots", f"X_iter{it:04d}.npy"), upper_tri(X, iu))
        if state_iters == "all" or it in state_iters:
            np.savez(os.path.join(inst, "states", f"state_iter{it:04d}.npz"),
                     X=X.astype(np.float32), E=E.astype(np.float32), Y=Y.astype(np.float32),
                     mu=mu, iter=it)
        if converged:
            break

    # always keep the final iterate as a snapshot too
    np.save(os.path.join(inst, "snapshots", f"X_iter{it:04d}.npy"), upper_tri(X, iu))
    np.savez_compressed(os.path.join(inst, "spectra.npz"), slices=np.array(slice_ids),
                        sv=np.stack(sv_hist), rank=np.array(rank_hist, dtype=np.int32))
    # final X is <out>/<suffix>.npy (float64); keep the rest of the ADMM state compactly
    np.savez(os.path.join(inst, "final_state.npz"), E=E.astype(np.float32),
             Y=Y.astype(np.float32), mu=mu, n_iter=it + 1, converged=converged)
    np.save(os.path.join(out, a.s), X)
    pd.DataFrame(log).to_csv(os.path.join(out, a.s + ".txt"), sep="\t")
    logger.info("done: %d iterations, converged=%s, %.1f s", it + 1, converged, time.time() - t_start)


if __name__ == "__main__":
    main()
