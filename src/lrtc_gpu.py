"""Batched PyTorch (GPU) version of lrtc_core.admm: solves B tensor-completion problems of the same
shape (I, N, N) at once. Numerics follow lrtc_core.admm / LRTC_instrumented.prox_tnn exactly:
same thresholded Fourier slices (faithful: slice 0, 2..ceil(I/2) [+ ceil(I/2)+1 if I even], with
eigh of the lower triangle as np.linalg.svd(hermitian=True) does; corrected: every slice, full
complex SVD), conjugate partners filled in, same convergence test, mu schedule and logs.

Each problem stops at its own convergence iteration: its X, E, Y, mu are frozen from then on and its
logs end there, so the results match running lrtc_core.admm on each problem separately.

    rs = admm_batch([M1, M2, ...], mode="faithful", max_iter=150, traj_every=[20, 0, ...],
                    device="cuda", dtype=torch.float64)
returns a list of dicts with the same keys as lrtc_core.admm.
"""
import math

import numpy as np
import torch


def work_slices(I, mode):
    """[(slice, weight, partner)] exactly as LRTC_instrumented.slices_faithful / slices_corrected."""
    if mode == "faithful":
        h = math.ceil(I / 2)
        work = [(0, 1.0, None)] + [(i, 2.0, I - i) for i in range(2, h + 1)]
        if I % 2 == 0:
            work.append((h + 1, 1.0, None))
    else:
        work = [(0, 1.0, None)] + [(i, 2.0, I - i) for i in range(1, (I + 1) // 2)]
        if I % 2 == 0:
            work.append((I // 2, 1.0, None))
    return work


SVD_STATS = dict(calls=0, redone=0)


def _np_svd(m):
    return [torch.from_numpy(x) for x in np.linalg.svd(m.cpu().numpy(), full_matrices=False)]


def _svd(A, driver=None, rtol=None):
    """Batched SVD with a correctness check. LAPACK/cuSOLVER can fail to converge, or silently return
    an inaccurate factorisation, on ill-conditioned slices (seen with torch's CPU gesdd on K562 data
    where numpy's zgesdd is fine). Every slice is checked by its reconstruction error; failing slices
    are redone with numpy (zgesdd, exactly what lrtc_core uses)."""
    SVD_STATS["calls"] += 1
    shp = A.shape
    flat = A.reshape(-1, shp[-2], shp[-1])
    try:
        U, S, Vh = torch.linalg.svd(flat, full_matrices=False, driver=driver)
        ok = torch.isfinite(S).all(-1)
    except torch.linalg.LinAlgError:
        U = torch.zeros_like(flat); Vh = torch.zeros_like(flat)
        S = torch.zeros(flat.shape[:-1], dtype=flat.real.dtype, device=flat.device)
        ok = torch.zeros(flat.shape[0], dtype=torch.bool, device=flat.device)
    if rtol is None:
        rtol = 1e-10 if A.dtype == torch.complex128 else 1e-4
    rec = (U * S.to(U.dtype).unsqueeze(-2)) @ Vh
    err = torch.linalg.matrix_norm(rec - flat) / torch.linalg.matrix_norm(flat).clamp_min(1e-300)
    ok = ok & (err <= rtol)
    bad = (~ok).nonzero().flatten().tolist()
    if bad:
        SVD_STATS["redone"] += len(bad)
        for k in bad:
            u, sv, vh = _np_svd(flat[k])
            U[k] = u.to(U.device, U.dtype); S[k] = sv.to(S.device, S.dtype); Vh[k] = vh.to(Vh.device, Vh.dtype)
    return U.reshape(shp), S.reshape(shp[:-1]), Vh.reshape(shp)


def _eigh(H, rtol=None):
    """Batched Hermitian eigendecomposition (lower triangle), checked like _svd; failing slices are
    redone with numpy.linalg.eigh (what np.linalg.svd(hermitian=True) uses)."""
    SVD_STATS["calls"] += 1
    shp = H.shape
    flat = H.reshape(-1, shp[-2], shp[-1])
    try:
        w, V = torch.linalg.eigh(flat, UPLO="L")
        ok = torch.isfinite(w).all(-1)
    except torch.linalg.LinAlgError:
        V = torch.zeros_like(flat)
        w = torch.zeros(flat.shape[:-1], dtype=flat.real.dtype, device=flat.device)
        ok = torch.zeros(flat.shape[0], dtype=torch.bool, device=flat.device)
    if rtol is None:
        rtol = 1e-10 if H.dtype == torch.complex128 else 1e-4
    rec = (V * w.to(V.dtype).unsqueeze(-2)) @ V.conj().transpose(-1, -2)
    err = torch.linalg.matrix_norm(rec - flat) / torch.linalg.matrix_norm(flat).clamp_min(1e-300)
    ok = ok & (err <= rtol)
    bad = (~ok).nonzero().flatten().tolist()
    if bad:
        SVD_STATS["redone"] += len(bad)
        for k in bad:
            ww, vv = np.linalg.eigh(flat[k].cpu().numpy(), UPLO="L")
            w[k] = torch.from_numpy(ww).to(w.device, w.dtype); V[k] = torch.from_numpy(vv).to(V.device, V.dtype)
    return w.reshape(shp[:-1]), V.reshape(shp)


class _Prox:
    """Batched singular value thresholding in the Fourier domain (cell axis = dim 1)."""

    def __init__(self, I, mode, device, svd_driver=None):
        self.I, self.mode, self.svd_driver = I, mode, svd_driver
        work = work_slices(I, mode)
        self.idx = torch.tensor([w[0] for w in work], device=device)
        self.wt = torch.tensor([w[1] for w in work], device=device)
        part = [(k, w[2]) for k, w in enumerate(work) if w[2] is not None]
        self.pk = torch.tensor([k for k, _ in part], device=device, dtype=torch.long)
        self.pp = torch.tensor([p for _, p in part], device=device, dtype=torch.long)

    def __call__(self, P, tau):
        """P: (B, I, N, N) real; tau: (B,) -> X (B, I, N, N) real, tnn (B,), rank (B, S)."""
        cdt = torch.complex128 if P.dtype == torch.float64 else torch.complex64
        Pf = torch.fft.fft(P.to(cdt), dim=1)
        A = Pf[:, self.idx]                                        # (B, S, N, N)
        t = tau.to(P.dtype)[:, None, None]
        if self.mode == "faithful":
            H = torch.tril(A) + torch.tril(A, -1).conj().transpose(-1, -2)
            w, V = _eigh(H)
            a = w.abs()
            keep = a > t
            d = torch.where(keep, torch.sign(w) * (a - t), torch.zeros_like(w))
            Xs = (V * d.to(cdt).unsqueeze(-2)) @ V.conj().transpose(-1, -2)
            excess = torch.where(keep, a - t, torch.zeros_like(a))
            del H, w, V
        else:
            U, S, Vh = _svd(A, self.svd_driver)
            keep = S > t
            excess = torch.where(keep, S - t, torch.zeros_like(S))
            Xs = (U * excess.to(cdt).unsqueeze(-2)) @ Vh
            del U, S, Vh
        del A
        Xf = torch.zeros_like(Pf)
        Xf[:, self.idx] = Xs
        if len(self.pk):
            Xf[:, self.pp] = Xs[:, self.pk].conj()
        del Pf, Xs
        X = torch.fft.ifft(Xf, dim=1).real.contiguous()
        tnn = (excess.sum(-1) * self.wt).sum(-1) / self.I
        return X, tnn, keep.sum(-1)


def admm_batch(Ms, mode="faithful", max_iter=150, tol=1e-4, mu=1e-4, rho=1.1, max_mu=1e10,
               traj_every=0, device="cuda", dtype=torch.float64, svd_driver=None):
    B = len(Ms)
    if isinstance(traj_every, int):
        traj_every = [traj_every] * B
    I, N, _ = Ms[0].shape
    assert all(m.shape == (I, N, N) for m in Ms), "a batch must share one shape"
    dev = torch.device(device)
    M = torch.from_numpy(np.stack(Ms).astype(np.float64)).to(dev, dtype)
    omega = (M != 0).transpose(2, 3).contiguous()                  # original: transposed pattern
    X = torch.where(omega, M, torch.zeros_like(M))
    E = torch.zeros_like(M)
    Y = torch.zeros_like(M)
    mu_t = torch.full((B,), mu, device=dev, dtype=torch.float64)   # mu kept in float64 (as numpy)
    prox = _Prox(I, mode, dev, svd_driver)
    omega_np = omega.cpu().numpy()
    active = torch.ones(B, dtype=torch.bool, device=dev)
    logs = [dict(iter=[], mu=[], resid=[], chg=[], tnn=[], rank=[], Y_obs=[], mu_next=[]) for _ in range(B)]
    snaps = [[] for _ in range(B)]
    snap_iters = [[] for _ in range(B)]
    n_iter = [0] * B
    converged = [False] * B
    for it in range(max_iter):
        mu_used = mu_t.clone()
        mub = mu_t.to(dtype)[:, None, None, None]
        Xn, tnn, rank = prox(-E + M + Y / mub, (1.0 / mu_t))
        a4 = active[:, None, None, None]
        chgX = (X - Xn).abs().amax(dim=(1, 2, 3))
        Xn = torch.where(a4, Xn, X)
        En = M - Xn + Y / mub
        En = torch.where(omega, torch.zeros_like(En), En)
        chgE = (E - En).abs().amax(dim=(1, 2, 3))
        En = torch.where(a4, En, E)
        dY = M - Xn - En
        res = torch.linalg.vector_norm(dY.flatten(1), dim=1)
        chg = torch.maximum(torch.maximum(chgX, chgE), dY.abs().amax(dim=(1, 2, 3)))
        conv = chg < tol
        upd = active & ~conv
        Y = torch.where(upd[:, None, None, None], Y + mub * dY, Y)
        mu_t = torch.where(upd, torch.clamp(rho * mu_t, max=max_mu), mu_t)
        X, E = Xn, En
        # ---- logs (host side) for problems that were active this iteration
        act = active.cpu().numpy()
        vals = torch.stack([mu_used, res.double(), chg.double(), tnn.double(), mu_t]).cpu().numpy()
        rk = rank.cpu().numpy()
        cv = conv.cpu().numpy()
        need_y = [b for b in range(B) if act[b] and traj_every[b]]
        need_x = [b for b in need_y if it % traj_every[b] == 0]
        Yc = Y[need_y].cpu().numpy() if need_y else None
        Xc = X[need_x].double().cpu().numpy() if need_x else None
        for b in range(B):
            if not act[b]:
                continue
            L = logs[b]
            L["iter"].append(it); L["mu"].append(float(vals[0, b])); L["resid"].append(float(vals[1, b]))
            L["chg"].append(float(vals[2, b])); L["tnn"].append(float(vals[3, b]))
            L["rank"].append([int(r) for r in rk[b]])
            if traj_every[b]:
                L["Y_obs"].append(Yc[need_y.index(b)][omega_np[b]].astype(np.float32))
                L["mu_next"].append(float(vals[4, b]))
                if b in need_x:
                    snaps[b].append(Xc[need_x.index(b)]); snap_iters[b].append(it)
            n_iter[b] = it + 1
            if cv[b]:
                converged[b] = True
        active = active & ~conv
        if not bool(active.any()):
            break
    Xf = X.double().cpu().numpy()
    out = []
    slice_ids = [w[0] for w in work_slices(I, mode)]
    for b in range(B):
        if traj_every[b] and (not snap_iters[b] or snap_iters[b][-1] != n_iter[b] - 1):
            snaps[b].append(Xf[b].copy()); snap_iters[b].append(n_iter[b] - 1)
        out.append(dict(X=Xf[b], omega=omega_np[b], n_iter=n_iter[b], converged=converged[b], log=logs[b],
                        snaps=snaps[b], snap_iters=snap_iters[b], slice_ids=slice_ids))
    return out


def batch_size_for(I, N, budget_gb, dtype=torch.float64):
    """problems per batch that fit a memory budget (~14 complex/real (I,N,N) buffers per problem)."""
    per = I * N * N * (16 if dtype == torch.float64 else 8) * 14
    return max(1, int(budget_gb * 1e9 // per))
