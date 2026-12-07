"""Baselines that use ONLY the raw sparse input (no ADMM output of any cell as input), scored against
the ADMM tensor with exactly the trainer's folds, windows, loss and metrics.
  python raw_input_baselines.py --inst_dir ... --final ... --res 300000 --out baselines.json [--k_folds 5]

  input              slog(M[c]) itself (no completion)
  pseudobulk         slog(mean over cells of M): pooled raw contacts, one map for every cell
  linear_raw         per genomic distance d, least squares fit on the TRAINING cells' ADMM targets of
                       y = a_d + b_d slog(pseudobulk) + c_d slog(M_c + M_c^T) + e_d [M_c + M_c^T > 0]
                     (4 numbers per distance; the cell's own contacts plus the pooled contacts, put on
                     the target's scale). Applied to held-out cells it needs only their raw input.
Writes {fold: {name: {loss, auroc, auroc_unobs, spearman}}} plus the mean over folds.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lrtc_model import slog  # noqa: E402
from train_lrtc_model import loss_fn  # noqa: E402
from train_single_tensor import cell_metrics, make_folds, mean_metrics, parse  # noqa: E402


def main():
    argv = sys.argv[1:]
    k = argv.index("--out"); out_path = argv[k + 1]; argv = argv[:k] + argv[k + 2:]
    b = argparse.Namespace(out=out_path, k_folds=parse(argv + ["--out_dir", "x"]).k_folds)
    argv = [x for i, x in enumerate(argv) if x != "--k_folds" and (i == 0 or argv[i - 1] != "--k_folds")]
    s = np.load(os.path.join(parse(argv + ["--out_dir", "x"]).inst_dir, "input_sparse.npz"))
    I, N, _ = (int(x) for x in s["shape"])
    M = np.zeros((I, N, N), np.float32)
    M[tuple(s["idx"].T)] = s["val"]
    X = np.load(parse(argv + ["--out_dir", "x"]).final).astype(np.float32)
    occ = np.nonzero((M != 0).any(axis=(0, 1)))[0]
    lo, hi = int(occ.min()), int(occ.max()) + 1
    T = slog(torch.from_numpy(X)).numpy()
    pb = slog(torch.from_numpy(M.mean(0))).numpy()                     # (N, N)
    own = M + M.transpose(0, 2, 1)
    own_s, own_o = slog(torch.from_numpy(own)).numpy(), (own > 0).astype(np.float32)
    off = np.abs(np.arange(N)[None, :] - np.arange(N)[:, None])
    rng = np.zeros((N, N), bool); rng[lo:hi, lo:hi] = True
    res = {}
    for f in range(b.k_folds):
        a = parse(argv + ["--out_dir", "x", "--fold", str(f), "--k_folds", str(b.k_folds)])
        train_cells, val_cells, _, eval_sets, W = make_folds(a, I, lo, hi)
        # ---- fit linear_raw per distance on the training cells (data range only)
        coef = np.zeros((N, 4))
        for d in range(N):
            m = rng & (off == d)
            if not m.any():
                continue
            A = np.stack([np.ones((len(train_cells), m.sum())), np.broadcast_to(pb[m], (len(train_cells), m.sum())),
                          own_s[train_cells][:, m], own_o[train_cells][:, m]], -1).reshape(-1, 4)
            y = T[train_cells][:, m].reshape(-1)
            coef[d] = np.linalg.lstsq(A, y, rcond=None)[0]
        lin = (coef[off, 0] + coef[off, 1] * pb)[None] + coef[off, 2][None] * own_s + coef[off, 3][None] * own_o
        preds = {"input": slog(torch.from_numpy(M)).numpy(), "pseudobulk": np.broadcast_to(pb, (I, N, N)),
                 "linear_raw": lin}
        out = {}
        for name, P in preds.items():
            loss, rows = [], []
            for _, sts, _ in eval_sets:
                for st in sts:
                    sl = (slice(None), slice(st, st + W), slice(st, st + W))
                    y = torch.from_numpy(np.ascontiguousarray(P[sl]).astype(np.float32))
                    t = torch.from_numpy(T[sl])
                    om = torch.from_numpy(M[sl]).transpose(1, 2) != 0
                    loss.append(float(loss_fn(y[val_cells], t[val_cells], om[val_cells], a.w_obs)))
                    rows += [cell_metrics(y[c].numpy(), t[c].numpy(), (~om[c]).numpy(), a.auroc_q) for c in val_cells]
            out[name] = dict(loss=float(np.mean(loss)), **mean_metrics(rows))
        res[f] = out
        print(f, json.dumps({k: {m: round(v, 4) for m, v in d.items()} for k, d in out.items()}), flush=True)
    res["mean"] = {n: {m: float(np.mean([res[f][n][m] for f in range(b.k_folds)])) for m in res[0][n]}
                   for n in res[0]}
    json.dump(res, open(b.out, "w"), indent=1)
    print("mean", json.dumps(res["mean"]))


if __name__ == "__main__":
    main()
