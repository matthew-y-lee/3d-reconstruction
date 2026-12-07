"""LRTC surrogate: axial transformer encoder -> low-rank decoder -> unrolled ADMM refinement.

Input  : one completion problem = observed tensor M (I cells x W bins x W bins), mask omega.
Output : completed tensor X (I, W, W) approximating the ADMM t-SVD solution (faithful or corrected).

Pipeline
  1. Bin tokens (I x W): distance-banded pooling of each row of slog(M) (sum / count per log-spaced
     offset band, both sides), row statistics, cell statistics, cross-cell means, resolution.
  2. Axial transformer: blocks alternate attention along the genome (RoPE on bin index; batch =
     cells) and across cells (circular cell-order encoding; batch = bins), each followed by an MLP.
  3. Decoder (signed-log space): y[c,i,j] = <U h_ci, V h_cj>/sqrt(r) + g(|i-j|) + a_ci + b_cj, then
     the exact target structure is imposed: corrected -> symmetric; faithful -> y[n] = y[-n]^T
     (cell index mod I), which the published code satisfies exactly.
  4. Unrolled ADMM (K steps, linear space): P = X off omega / M + Y/mu on omega; X = prox_tau(P)
     (t-SVT; faithful variant reproduces the published quirks); Y += mu (M - X) on omega;
     mu *= rho. tau_k, mu_0, rho_k are learned.
slog(x) = sign(x) log1p|x| (targets and losses live in this space; values span ~1e-3 .. 1e6).
"""
import os
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def slog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def sexp(y):
    return torch.sign(y) * torch.expm1(torch.abs(y).clamp(max=30.0))


# ----------------------------------------------------------------------------- t-SVT (prox)
def faithful_slices(I):
    half = math.ceil(I / 2)
    work = [(0, None)] + [(i, I - i) for i in range(2, half + 1)]
    if I % 2 == 0:
        work.append((half + 1, None))
    return [(i, p) for i, p in work if i < I]


def prox_tsvt(P, tau, mode):
    """Singular value soft-thresholding in the Fourier domain along the cell axis.
    P: (I, N, N) real float32/64. faithful = published code (eigh on the lower triangle of each
    slice, slices 1 and I-1 skipped); corrected = full complex SVD of every slice."""
    I = P.shape[0]
    Pf = torch.fft.fft(P.to(torch.complex64 if P.dtype == torch.float32 else torch.complex128), dim=0)
    # Gradients: the singular/eigen basis is computed without gradient and the spectrum is taken as
    # the (differentiable) projection diag(U^H A V). The forward value is identical; the backward
    # pass ignores basis rotation (first-order SVT derivative) but is stable with repeated or zero
    # singular values and free of the complex phase ambiguity that breaks svd/eigh backward.
    if mode == "corrected":
        with torch.no_grad():
            U, _, Vh = torch.linalg.svd(Pf, full_matrices=False)
        S = torch.einsum("bij,bjk,bki->bi", U.conj().transpose(-1, -2), Pf, Vh.conj().transpose(-1, -2)).real
        S = F.relu(S - tau).to(Pf.dtype)
        Xf = (U * S.unsqueeze(-2)) @ Vh
    else:
        work = faithful_slices(I)
        idx = torch.tensor([i for i, _ in work], device=P.device)
        A = Pf[idx]
        # Hermitian matrix that eigh(UPLO='L') actually decomposes: lower triangle + its conj. transpose
        Lw = torch.tril(A)
        H = Lw + torch.tril(A, -1).conj().transpose(-1, -2)
        with torch.no_grad():
            _, V = torch.linalg.eigh(H, UPLO="L")
        w = torch.einsum("bij,bjk,bki->bi", V.conj().transpose(-1, -2), H, V).real
        # np.linalg.svd(hermitian=True): S=|w|, U=V, Vh=(V*sign(w))^H -> V diag(sign(w)(|w|-tau)+) V^H
        d = (torch.sign(w) * F.relu(torch.abs(w) - tau)).to(Pf.dtype)
        Xs = (V * d.unsqueeze(-2)) @ V.conj().transpose(-1, -2)
        Xf = torch.zeros_like(Pf)
        Xf = Xf.index_copy(0, idx, Xs)
        part = [(k, p) for k, (_, p) in enumerate(work) if p is not None]
        if part:
            pk = torch.tensor([k for k, _ in part], device=P.device)
            pp = torch.tensor([p for _, p in part], device=P.device)
            Xf = Xf.index_copy(0, pp, Xs[pk].conj())
    return torch.fft.ifft(Xf, dim=0).real


# ----------------------------------------------------------------------------- features
BAND_EDGES = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 1e9]


def band_matrix(W, device):
    """(2K, W, W) indicators: offset j-i in band k, left (j<i) and right (j>i)."""
    off = torch.arange(W, device=device)[None, :] - torch.arange(W, device=device)[:, None]
    a = off.abs()
    mats = []
    for k in range(len(BAND_EDGES) - 1):
        inb = (a >= BAND_EDGES[k]) & (a < BAND_EDGES[k + 1])
        mats += [(inb & (off < 0)), (inb & (off > 0))]
    return torch.stack(mats).float()


def bin_features(m, mask, res):
    """m = slog(M) (I,W,W), mask (I,W,W) bool -> (I, W, F) features."""
    I, W, _ = m.shape
    B = band_matrix(W, m.device)                                   # (2K, W, W)
    mf = m * mask
    s = torch.einsum("ciw,kiw->cik", mf, B)                        # band sums
    n = torch.einsum("ciw,kiw->cik", mask.float(), B)              # band counts
    mean = s / n.clamp(min=1)
    cnt = torch.log1p(n)
    diag = torch.diagonal(mf, dim1=1, dim2=2).unsqueeze(-1)
    rows = torch.log1p(mask.sum(-1, keepdim=True).float())
    rsum = torch.log1p(mf.clamp(min=0).sum(-1, keepdim=True))
    cell_tot = torch.log1p(mask.flatten(1).sum(1).float())[:, None, None].expand(I, W, 1)
    cell_miss = (1 - mask.flatten(1).float().mean(1))[:, None, None].expand(I, W, 1)
    per = torch.cat([mean, cnt, diag, rows, rsum], -1)
    xcell = per.mean(0, keepdim=True).expand(I, W, per.shape[-1])
    glob = torch.tensor([math.log10(res) - 4.0, math.log(W) / 8, math.log(I) / 6],
                        device=m.device).expand(I, W, 3)
    return torch.cat([per, xcell, cell_tot / 10, cell_miss, glob], -1)


N_FEAT = 2 * (4 * (len(BAND_EDGES) - 1) + 3) + 2 + 3   # (band mean+count per side + 3 row stats) x (cell, cross-cell) + 2 cell + 3 global


# ----------------------------------------------------------------------------- transformer
def rope(x, pos):
    """x: (B, H, L, Dh); rotary embedding over integer positions pos (L,)."""
    Dh = x.shape[-1]
    half = Dh // 2
    freq = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    ang = pos.float()[:, None] * freq[None, :]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return torch.cat([out, x[..., 2 * half:]], -1) if Dh % 2 else out


class Attn(nn.Module):
    """Multi-head attention. With score_conv=k (> 0) the attention logits of the genome axis, viewed as
    one (cell, bin, bin) volume per head, get a residual 3-D convolution before the softmax: a k x k
    filter over (i, j) within each cell's bin-bin score map and width 3 across neighbouring cells
    (circular in the cell index, the axis the t-SVD FFT runs along); heads are the channels, so the
    filter also mixes heads. Zero-initialised, so it starts as plain attention."""

    def __init__(self, d, h, dropout, score_conv=0):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.drop = dropout
        self.sc = None
        if score_conv:
            self.k = score_conv
            self.sc = nn.Conv3d(h, h, (3, score_conv, score_conv))
            nn.init.zeros_(self.sc.weight); nn.init.zeros_(self.sc.bias)

    def forward(self, x, pos=None):                               # x (B, L, d)
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if pos is not None:
            q, k = rope(q, pos), rope(k, pos)
        if self.sc is None:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        else:
            s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])   # (B=cells, H, L, L)
            z = s.permute(1, 0, 2, 3).unsqueeze(0)                   # (1, H, cells, L, L)
            if B > 1:
                z = torch.cat([z[:, :, -1:], z, z[:, :, :1]], 2)     # circular across cells
            else:
                z = torch.cat([torch.zeros_like(z), z, torch.zeros_like(z)], 2)
            p = self.k // 2
            z = F.pad(z, (p, self.k - 1 - p, p, self.k - 1 - p))     # zero padding within the map
            s = s + self.sc(z)[0].permute(1, 0, 2, 3)
            a = torch.softmax(s, -1)
            if self.training and self.drop:
                a = F.dropout(a, self.drop)
            y = a @ v
        return self.o(y.transpose(1, 2).reshape(B, L, d))


class AxialBlock(nn.Module):
    def __init__(self, d, h, dropout=0.0, score_conv=0, resid_dropout=0.0):
        super().__init__()
        self.n1, self.a1 = nn.LayerNorm(d), Attn(d, h, dropout, score_conv)   # genome axis (+ score conv)
        self.n2, self.a2 = nn.LayerNorm(d), Attn(d, h, dropout)
        self.n3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.rd = resid_dropout                                   # dropout on each residual branch + MLP hidden

    def _d(self, x):
        return F.dropout(x, self.rd, self.training) if self.rd else x

    def forward(self, x, pos):                                    # x (I, W, d)
        x = x + self._d(self.a1(self.n1(x), pos))                 # along genome, batch = cells
        xt = x.transpose(0, 1)
        x = x + self._d(self.a2(self.n2(xt))).transpose(0, 1)     # across cells, batch = bins
        hid = self.mlp[1](self.mlp[0](self.n3(x)))
        return x + self._d(self.mlp[2](self._d(hid)))


# ----------------------------------------------------------------------------- full model
class LRTCSurrogate(nn.Module):
    def __init__(self, d_model=192, heads=6, layers=8, rank=128, refine_steps=2, dropout=0.0,
                 n_cell_freq=4, grad_ckpt=False, pop=False, score_conv=0, n_dna=0, start=False,
                 resid_dropout=0.0):
        super().__init__()
        self.cfg = dict(d_model=d_model, heads=heads, layers=layers, rank=rank,
                        refine_steps=refine_steps, dropout=dropout, n_cell_freq=n_cell_freq,
                        pop=pop, score_conv=score_conv, n_dna=n_dna, start=start, resid_dropout=resid_dropout)
        self.grad_ckpt = grad_ckpt
        self.inp = nn.Sequential(nn.Linear(N_FEAT, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cell_pe = nn.Linear(2 * n_cell_freq, d_model)
        self.mode_emb = nn.Embedding(2, d_model)                  # 0 faithful, 1 corrected
        self.blocks = nn.ModuleList([AxialBlock(d_model, heads, dropout, score_conv, resid_dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.U = nn.Linear(d_model, rank)
        self.V = nn.Linear(d_model, rank)
        self.bias = nn.Linear(d_model, 2)
        self.dist = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 1))
        # population map (I, W, W), slog space: its bin features are added to the tokens (= concatenated
        # before the input projection) and the map itself is the decoder's starting point,
        # y = pop_scale * pop + residual, with the residual zero-initialised.
        # start map (I, W, W), slog space: an intermediate ADMM iterate X_n of the same problem, used
        # the same way (tokens + decoder starting point). With both, the decoder starts from the
        # ADMM iterate (start_scale 1, pop_scale 0).
        if start:
            self.inp_start = nn.Sequential(nn.Linear(N_FEAT, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.start_scale = nn.Parameter(torch.ones(()))
        if pop:
            self.inp_pop = nn.Sequential(nn.Linear(N_FEAT, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.pop_scale = nn.Parameter(torch.zeros(()) if start else torch.ones(()))
        if pop or start:
            nn.init.zeros_(self.U.weight); nn.init.zeros_(self.U.bias)
            nn.init.zeros_(self.bias.weight); nn.init.zeros_(self.bias.bias)
            nn.init.zeros_(self.dist[2].weight); nn.init.zeros_(self.dist[2].bias)
        if n_dna:                                                 # per-bin DNA sequence features (W, n_dna)
            self.inp_dna = nn.Sequential(nn.Linear(n_dna, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.rank = rank
        K = refine_steps
        self.log_tau = nn.Parameter(torch.zeros(max(K, 1)))       # tau_k = exp(log_tau_k)
        self.log_mu0 = nn.Parameter(torch.tensor(math.log(1.0)))
        self.log_rho = nn.Parameter(torch.full((max(K, 1),), math.log(1.1)))
        self.n_cell_freq = n_cell_freq

    # ---- encoder + decoder (signed-log output)
    def decode(self, M, mask, res, mode, pop=None, dna=None, start=None):
        I, W, _ = M.shape
        m = slog(M)
        x = self.inp(bin_features(m, mask, res))
        if self.cfg.get("pop"):
            pop = pop.expand(I, W, W)
            x = x + self.inp_pop(bin_features(pop, torch.ones_like(mask), res))
        if self.cfg.get("n_dna"):
            x = x + self.inp_dna(dna)[None]
        if self.cfg.get("start"):
            x = x + self.inp_start(bin_features(start, torch.ones_like(mask), res))
        c = torch.arange(I, device=M.device, dtype=torch.float32)[:, None]
        k = torch.arange(1, self.n_cell_freq + 1, device=M.device, dtype=torch.float32)[None, :]
        ang = 2 * math.pi * c * k / I
        x = x + self.cell_pe(torch.cat([ang.sin(), ang.cos()], -1))[:, None, :]
        x = x + self.mode_emb.weight[0 if mode == "faithful" else 1]
        if self.cfg.get("resid_dropout"):                         # token-embedding dropout
            x = F.dropout(x, self.cfg["resid_dropout"], self.training)
        pos = torch.arange(W, device=M.device)
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, pos, use_reentrant=False)
            else:
                x = blk(x, pos)
        h = self.norm(x)
        u, v = self.U(h), self.V(h)
        y = torch.einsum("cir,cjr->cij", u, v) / math.sqrt(self.rank)
        ab = self.bias(h)
        y = y + ab[..., 0:1] + ab[..., 1].unsqueeze(1)
        off = (torch.arange(W, device=M.device)[None, :] - torch.arange(W, device=M.device)[:, None]).abs().float()
        dfeat = torch.stack([torch.log1p(off) / 8, (off == 0).float(),
                             torch.full_like(off, math.log10(res) - 4.0),
                             torch.full_like(off, 1.0 if mode == "corrected" else 0.0)], -1)
        y = y + self.dist(dfeat.to(y.dtype)).squeeze(-1)
        y = y.float()
        if self.cfg.get("pop"):
            y = y + self.pop_scale * pop
        if self.cfg.get("start"):
            y = y + self.start_scale * start
        if mode == "corrected":
            y = 0.5 * (y + y.transpose(1, 2))
        else:
            partner = (-torch.arange(I, device=M.device)) % I
            y = 0.5 * (y + y[partner].transpose(1, 2))
        return y

    # ---- unrolled ADMM in linear space
    def refine(self, X, M, omega, mode, Y=None, mu=None, steps=None):
        K = self.cfg["refine_steps"] if steps is None else steps
        if K == 0:
            return X
        dev = X.device
        pdev = torch.device("cpu") if dev.type == "mps" else dev  # complex eigh/svd not on MPS
        X, M, om = X.to(pdev), M.to(pdev), omega.to(pdev)
        Y = torch.zeros_like(X) if Y is None else Y.to(pdev)
        mu = self.log_mu0.exp().to(pdev) if mu is None else torch.as_tensor(mu, device=pdev, dtype=X.dtype)
        for k in range(K):
            P = torch.where(om, M + Y / mu, X)
            X = prox_tsvt(P, self.log_tau[k].exp().to(pdev), mode)
            Y = Y + mu * torch.where(om, M - X, torch.zeros_like(X))
            mu = mu * self.log_rho[k].exp().to(pdev)
        return X.to(dev)

    def forward(self, M, omega, res, mode, refine=True):
        y0 = self.decode(M, omega, res, mode)
        if not refine or self.cfg["refine_steps"] == 0:
            return y0, y0
        X = self.refine(sexp(y0), M.float(), omega, mode)
        return y0, slog(X)


# ----------------------------------------------------------------------------- data helpers
def problem_tensors(z, mode, device="cpu"):
    """npz problem -> (M, omega, target X or None, meta) as torch tensors (linear scale)."""
    import lrtc_core as lc
    meta = json.loads(z["meta"].item())
    W, I = meta["n_bins"], meta["n_cells"]
    M = np.zeros((I, W, W), np.float32)
    M[tuple(z["obs_idx"].T)] = z["obs_val"]
    omega = np.transpose(M != 0, (0, 2, 1))
    T = lc.from_upper(z[f"{mode}_X"], W, mode) if f"{mode}_X" in z.files else None
    tt = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    return tt(M), tt(omega), (tt(T.astype(np.float32)) if T is not None else None), meta


def save_checkpoint(path, model, extra):
    import os
    state = dict(model=model.state_dict(), model_cfg=model.cfg, **extra)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = LRTCSurrogate(**ck["model_cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


@torch.no_grad()
def predict_problem(model, z, mode="corrected", refine=True):
    dev = next(model.parameters()).device
    M, om, _, meta = problem_tensors(z, mode, dev)
    y0, yk = model(M, om, meta["res"], mode, refine=refine)
    return sexp(yk).cpu().numpy()
