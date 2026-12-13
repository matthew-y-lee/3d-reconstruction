"""Learned multi-iteration ADMM step: state(n) -> state(n + delta).

ADMM state after n iterations (exact identities of the algorithm: Y = 0 and E = -X off the observed
set omega, E = 0 on it):
    X_n                         output of the low-rank step of iteration n-1   (all entries)
    D_n = Y_n / mu_{n+1}        scaled dual, on omega only
    mu_n = mu0 * rho^n          deterministic
The next prox input is X_n off omega and M + D_n on omega, so (X_n, D_n, n) is the complete state.
Initial state (n = 0): X_0 = M on omega (0 elsewhere), D_0 = 0.

StepModel predicts (X_{n+delta}, D_{n+delta}) from (M, omega, X_n, D_n, n, delta). Since the output
has the input's form it can be chained: state(0) -> state(20) -> state(40) -> ... .

A learned gate (an MLP of log mu_n, n, delta; separate values on and off omega, and for X and D) scales
how much of the current state is carried through: near 1 for late, near-identity jumps; free to go
to 0 for the first jump, where the state is just the sparse input and the map must be built from
scratch.

Architecture: tokens per (cell, bin) from distance-banded row summaries of slog(M), slog(X_n) and
slog(D_n) plus scalars (log mu_n, n, delta); the axial transformer encoder of lrtc_model; two
residual bilinear heads in signed-log space:
    slog X_{n+delta} = gate * slog X_n + <U h_ci, V h_cj>/sqrt(r) + a_ci + b_cj + g(|i-j|, n, delta)
    slog D_{n+delta} = slog D_n + (same form, separate weights)            (used on omega only)
and the faithful-mode structure y[c] = y[-c]^T (cell index mod I) imposed on both.
"""
import math

import torch
import torch.nn as nn

from lrtc_model import AxialBlock, N_FEAT, bin_features, slog


class StepModel(nn.Module):
    def __init__(self, d_model=64, heads=2, layers=4, rank=64, n_cell_freq=4, mu0=1e-4, rho=1.1):
        super().__init__()
        self.cfg = dict(d_model=d_model, heads=heads, layers=layers, rank=rank, n_cell_freq=n_cell_freq,
                        mu0=mu0, rho=rho)
        self.inp = nn.Sequential(nn.Linear(3 * N_FEAT + 3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cell_pe = nn.Linear(2 * n_cell_freq, d_model)
        self.blocks = nn.ModuleList([AxialBlock(d_model, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.heads_ = nn.ModuleDict({k: nn.Linear(d_model, 2 * rank + 2) for k in ("X", "D")})
        self.dist = nn.ModuleDict({k: nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 1))
                                   for k in ("X", "D")})
        for k in ("X", "D"):                     # start as the identity step (residual = 0)
            nn.init.zeros_(self.heads_[k].weight); nn.init.zeros_(self.heads_[k].bias)
            nn.init.zeros_(self.dist[k][2].weight); nn.init.zeros_(self.dist[k][2].bias)
        self.gate = nn.ModuleDict({k: nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 2))
                                   for k in ("X", "D")})
        for k in ("X", "D"):
            nn.init.zeros_(self.gate[k][2].weight); nn.init.constant_(self.gate[k][2].bias, 4.0)  # ~identity
        self.rank = rank
        self.n_cell_freq = n_cell_freq

    def scalars(self, n, delta):
        mu = self.cfg["mu0"] * self.cfg["rho"] ** n
        return [math.log10(mu) / 10, n / 150, delta / 20]

    def forward(self, M, omega, X, D, n, delta, res, mode="faithful"):
        """M, X, D: (I, W, W) linear scale; omega (I, W, W) bool. Returns slog X', slog D'."""
        I, W, _ = M.shape
        full = torch.ones_like(omega)
        sx, sd = slog(X), slog(D) * omega
        f = torch.cat([bin_features(slog(M), omega, res), bin_features(sx, full, res),
                       bin_features(sd, omega, res),
                       torch.tensor(self.scalars(n, delta), device=M.device).expand(I, W, 3)], -1)
        x = self.inp(f)
        c = torch.arange(I, device=M.device, dtype=torch.float32)[:, None]
        k = torch.arange(1, self.n_cell_freq + 1, device=M.device, dtype=torch.float32)[None, :]
        ang = 2 * math.pi * c * k / I
        x = x + self.cell_pe(torch.cat([ang.sin(), ang.cos()], -1))[:, None, :]
        pos = torch.arange(W, device=M.device)
        for blk in self.blocks:
            x = blk(x, pos)
        h = self.norm(x)
        off = (torch.arange(W, device=M.device)[None, :] - torch.arange(W, device=M.device)[:, None]).abs().float()
        sc = self.scalars(n, delta)
        dfeat = torch.stack([torch.log1p(off) / 8, torch.full_like(off, sc[0]), torch.full_like(off, sc[1]),
                             torch.full_like(off, sc[2])], -1)
        partner = (-torch.arange(I, device=M.device)) % I
        out = []
        for key, base in (("X", sx), ("D", sd)):
            z = self.heads_[key](h)
            u, v, a, b = z[..., :self.rank], z[..., self.rank:2 * self.rank], z[..., -2:-1], z[..., -1:]
            g = torch.sigmoid(self.gate[key](torch.tensor(sc, device=M.device)))   # (2,): on / off omega
            gate = torch.where(omega, g[0], g[1])
            y = gate * base + torch.einsum("cir,cjr->cij", u, v) / math.sqrt(self.rank) + a + b.transpose(1, 2)
            y = y + self.dist[key](dfeat).squeeze(-1)
            if mode == "corrected":
                y = 0.5 * (y + y.transpose(1, 2))
            else:
                y = 0.5 * (y + y[partner].transpose(1, 2))
            out.append(y)
        return out[0], out[1] * omega
