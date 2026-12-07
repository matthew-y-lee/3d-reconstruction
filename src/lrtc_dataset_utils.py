"""Load the per-iteration ADMM data written by LRTC_instrumented.py.

    from lrtc_dataset_utils import LRTCRun
    run = LRTCRun(".../LRTC_high_res_contact_maps/high_resolution_instrumented")
    M, mask = run.observed()              # sparse input as dense (I,N,N) float32 + bool mask
    X_t = run.X(t)                        # output of the low-rank (prox) step of iteration t
    P_t = run.prox_input(t)               # input of the low-rank step of iteration t
    for t, P, X in run.pairs(): ...       # (input -> output) of every saved iteration

Uses the exact ADMM identities (Y == 0 and E == -X off the observed set omega, E == 0 on it):
the prox input of iteration t is X_{t-1} off omega and M + Y_{t-1}/mu_t on omega; for t = 0 it
is M. Snapshots are float32, so reconstructed inputs carry float32 rounding.

v020: a snapshot may instead be stored compactly as snapshots/X_iter{t:04d}.slog16.npy = float16
slog(X) = sign(X) log1p|X| of the same upper triangle (scripts/v020_snapshots_to_slog16.py). slog16(t)
gives the full float16 slog(X_t) tensor, bit-identical to slog(torch X(t)).half() of the float32 file;
X(t) from such a file is the inverse transform (relative error <= ~0.4%, not the float32 values).
"""
import json
import os

import numpy as np


class LRTCRun:
    def __init__(self, inst_dir):
        self.d = inst_dir
        self.meta = json.load(open(os.path.join(inst_dir, "meta.json")))
        s = np.load(os.path.join(inst_dir, "input_sparse.npz"))
        self.idx = tuple(s["idx"].T.astype(np.intp))
        self.val = s["val"]
        self.I, self.N, _ = (int(x) for x in s["shape"])
        self.iu = np.triu_indices(self.N)
        self.symmetric_pairing = self.meta.get("mode", "faithful") == "faithful"

    def observed(self):
        M = np.zeros((self.I, self.N, self.N), np.float32)
        M[self.idx] = self.val
        mask = np.zeros(M.shape, bool)
        mask[self.idx] = True
        return M, mask

    def _snap(self, t, slog16=False):
        return os.path.join(self.d, "snapshots", f"X_iter{t:04d}{'.slog16' if slog16 else ''}.npy")

    def has_snapshot(self, t):
        return os.path.exists(self._snap(t)) or os.path.exists(self._snap(t, True))

    def has_slog16(self, t):
        """True if iteration t is stored only as float16 slog (v020)."""
        return not os.path.exists(self._snap(t)) and os.path.exists(self._snap(t, True))

    def _full(self, U, dtype):
        X = np.zeros((self.I, self.N, self.N), dtype)
        for n in range(self.I):
            X[n][self.iu] = U[n]
        lo = np.tril_indices(self.N, -1)
        for n in range(self.I):
            partner = (self.I - n) % self.I if self.symmetric_pairing else n
            X[n][lo] = X[partner].T[lo]
        return X

    def slog16(self, t):
        """Full (I,N,N) float16 slog(X_t) from a .slog16 snapshot (the v008 layer target, exactly)."""
        return self._full(np.load(self._snap(t, True)), np.float16)

    def X(self, t):
        """Full (I,N,N) float32 X after iteration t, rebuilt from the upper-triangle snapshot."""
        if self.has_slog16(t):
            S = np.load(self._snap(t, True)).astype(np.float32)
            return self._full(np.sign(S) * np.expm1(np.abs(S)), np.float32)
        U = np.load(self._snap(t))
        X = np.zeros((self.I, self.N, self.N), np.float32)
        for n in range(self.I):
            X[n][self.iu] = U[n]
        lo = np.tril_indices(self.N, -1)
        for n in range(self.I):
            # faithful mode: X[n] = X[-n]^T ; corrected mode: X[n] symmetric (partner = itself)
            partner = (self.I - n) % self.I if self.symmetric_pairing else n
            X[n][lo] = X[partner].T[lo]
        return X

    def dual(self, t):
        z = np.load(os.path.join(self.d, "dual", f"dual_iter{t:04d}.npz"))
        return z["Y_obs"], float(z["mu_next"])

    def prox_input(self, t):
        """Input of the low-rank (singular-value-thresholding) step of iteration t."""
        if t == 0:
            return self.observed()[0]
        P = self.X(t - 1)
        y, mu = self.dual(t - 1)
        P[self.idx] = (self.val + y / mu).astype(np.float32)
        return P

    def threshold(self, t):
        """Soft-threshold 1/mu applied in iteration t."""
        return 1.0 / (self.meta["mu"] if t == 0 else self.dual(t - 1)[1])

    def pairs(self):
        t = 0
        while self.has_snapshot(t) and (t == 0 or self.has_snapshot(t - 1)):
            yield t, self.prox_input(t), self.X(t)
            t += 1
