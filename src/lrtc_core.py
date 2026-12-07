"""Importable ADMM tubal-rank tensor completion (same numerics as LRTC_instrumented.py, whose
validated prox_tnn / slice selection it reuses) for generating many small training problems."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from LRTC_instrumented import prox_tnn, slices_faithful, slices_corrected  # noqa: E402


def admm(M, mode="faithful", max_iter=150, tol=1e-4, mu=1e-4, rho=1.1, max_mu=1e10, n_cores=1,
         traj_every=0):
    """Complete tensor M (I, N, N); observed set = transposed non-zero pattern (as the original).

    Returns dict with X (float64), per-iteration scalars and, if traj_every > 0, X snapshots every
    `traj_every` iterations (+ the last one), Y on omega and mu_next for every iteration.
    The prox input of iteration t+1 is X_t off omega and M + Y_t/mu_next on omega.
    """
    I, N, _ = M.shape
    omega = np.transpose(M != 0, (0, 2, 1)).copy()
    work = slices_faithful(I) if mode == "faithful" else slices_corrected(I)
    hermitian = mode == "faithful"
    slice_ids = [w[0] for w in work]
    X = np.where(omega, M, 0.0)
    E = np.zeros_like(M)
    Y = np.zeros_like(M)
    log = dict(iter=[], mu=[], resid=[], chg=[], tnn=[], rank=[], Y_obs=[], mu_next=[])
    snaps, snap_iters = [], []
    converged = False
    it = -1
    for it in range(max_iter):
        mu_used = mu
        Xk = X
        X, tnn, spec, _ = prox_tnn(-E + M + Y / mu, 1.0 / mu, work, hermitian, n_cores, N)
        chgX = float(np.max(np.abs(Xk - X)))
        Enew = M - X + Y / mu
        Enew[omega] = 0.0
        chgE = float(np.max(np.abs(E - Enew)))
        E = Enew
        dY = M - X - E
        res = float(np.linalg.norm(dY.ravel()))
        chg = max(chgX, chgE, float(np.max(np.abs(dY))))
        if chg < tol:
            converged = True
        else:
            Y += mu * dY
            mu = min(rho * mu, max_mu)
        log["iter"].append(it); log["mu"].append(mu_used); log["resid"].append(res)
        log["chg"].append(chg); log["tnn"].append(tnn)
        log["rank"].append([spec[i][1] for i in slice_ids])
        if traj_every:
            log["Y_obs"].append(Y[omega].astype(np.float32)); log["mu_next"].append(mu)
            if it % traj_every == 0:
                snaps.append(X.copy()); snap_iters.append(it)
        if converged:
            break
    if traj_every and (not snap_iters or snap_iters[-1] != it):
        snaps.append(X.copy()); snap_iters.append(it)
    return dict(X=X, omega=omega, n_iter=it + 1, converged=converged, log=log,
                snaps=snaps, snap_iters=snap_iters, slice_ids=slice_ids)


def encode_f16(X):
    """float16 storage of values spanning ~1e-3..1e6: sign(x) * log1p(|x|) (no overflow)."""
    return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float16)


def decode_f16(Z):
    Z = Z.astype(np.float32)
    return np.sign(Z) * np.expm1(np.abs(Z))


def upper(X):
    """(I, N, N) -> (I, N(N+1)/2) upper triangle; lossless for both modes (see lrtc_dataset_utils)."""
    iu = np.triu_indices(X.shape[-1])
    return X[:, iu[0], iu[1]]


def from_upper(U, N, mode):
    I = U.shape[0]
    iu = np.triu_indices(N)
    X = np.zeros((I, N, N), U.dtype)
    X[:, iu[0], iu[1]] = U
    lo = np.tril_indices(N, -1)
    for n in range(I):
        p = (I - n) % I if mode == "faithful" else n
        X[n][lo] = X[p].T[lo]
    return X
