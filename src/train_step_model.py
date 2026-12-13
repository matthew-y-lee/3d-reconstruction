"""Train lrtc_step_model.StepModel on the saved ADMM trajectory of ONE tensor (every iteration's X
snapshot and dual, from LRTC_instrumented.py), with held-out cells, and test chained prediction.

Training example: true state(n) -> true state(n + delta), delta in {10, 20}, random n, random diagonal
window. With probability --p_chain a second jump is taken from the model's OWN prediction
(state(n) -> pred(n + d1) -> pred(n + d1 + d2)), so the model learns to continue from its outputs.
The loss uses only training cells (X: band-balanced smooth-L1 in slog space as elsewhere; D: smooth-L1
on observed entries).

Evaluation (held-out cells, whole data range of the chromosome), after every epoch:
  one-step  true state(n) -> pred(n+20), n = 0, 20, ..., 120, and true state(140) -> pred(150)
  rollout   state(0) -> pred(20) -> pred(40) -> ... -> pred(140) -> pred(150), feeding predictions back
  copy      baseline: X(n) used as the prediction of X(n+20)
  cellmean  baseline: mean of the training cells' true X(n+20)
metrics vs the true ADMM X at the same iteration: loss, Spearman, AUROC (contact enrichment, as in
train_single_tensor.py).
Outputs in --out_dir: history.json, steps.csv, last.pt / best.pt (best = lowest rollout loss at the
final iteration), eval.json and plots (rollout_vs_iteration.png, loss_curves.png, maps.png).
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import save_checkpoint, sexp, slog  # noqa: E402
from lrtc_step_model import StepModel  # noqa: E402
from train_lrtc_model import loss_fn  # noqa: E402
from train_single_tensor import cell_metrics, cell_units, mean_metrics  # noqa: E402

warnings.filterwarnings("ignore", message=".*constant.*")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--inst_dir", required=True)
    p.add_argument("--res", type=int, required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--k_folds", type=int, default=5)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--jump", type=int, default=20)
    p.add_argument("--min_window", type=int, default=64)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps_per_epoch", type=int, default=150)
    p.add_argument("--p_chain", type=float, default=0.5)
    p.add_argument("--p_start", type=float, default=0.0,
                   help="probability that a training example starts at n = 0 (the hard first jump); "
                        "otherwise n is uniform over 0..T-1")
    p.add_argument("--w_obs", type=float, default=2.0)
    p.add_argument("--w_dual", type=float, default=0.5)
    p.add_argument("--auroc_q", type=float, default=0.1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    run = LRTCRun(a.inst_dir)
    mode = run.meta.get("mode", "faithful")
    M, omega = run.observed()
    I, N = run.I, run.N
    T = run.meta["max_iter"]
    n_states = T + 1
    while not run.has_snapshot(n_states - 2):
        n_states -= 1
    T = n_states - 1                                     # last state index (= iterations done)
    print(f"loading {n_states} states (I={I}, N={N}) ...", flush=True)
    Xs = np.empty((n_states, I, N, N), np.float32)
    Xs[0] = np.where(omega, M, 0)
    Ds = np.zeros((n_states, len(run.val)), np.float32)
    for n in range(1, n_states):
        Xs[n] = run.X(n - 1)
        y, mu = run.dual(n - 1)
        Ds[n] = y / mu
    occ = np.nonzero(omega.any(axis=(0, 1)))[0]
    lo, hi = int(occ.min()), int(occ.max()) + 1
    units = cell_units(I, mode)
    random.Random(1234).shuffle(units)
    val_cells = sorted(c for k, u in enumerate(units) if k % a.k_folds == a.fold for c in u)
    train_cells = [c for c in range(I) if c not in val_cells]
    print(json.dumps(dict(mode=mode, iterations=T, data_bins=[lo, hi], train_cells=train_cells,
                          val_cells=val_cells)), flush=True)
    oi = run.idx

    def state(n, st, W):
        sl = slice(st, st + W)
        D = np.zeros((I, N, N), np.float32)
        D[oi] = Ds[n]
        return torch.from_numpy(np.ascontiguousarray(Xs[n][:, sl, sl])), torch.from_numpy(np.ascontiguousarray(D[:, sl, sl]))

    def inputs(st, W):
        sl = slice(st, st + W)
        return (torch.from_numpy(np.ascontiguousarray(M[:, sl, sl])),
                torch.from_numpy(np.ascontiguousarray(omega[:, sl, sl])))

    model = StepModel(a.d_model, a.heads, a.layers, a.rank, mu0=run.meta["mu"], rho=run.meta["rho"])
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    def step_loss(yX, yD, n_t, st, W, om, cells):
        Xt, Dt = state(n_t, st, W)
        lx = loss_fn(yX[cells], slog(Xt)[cells], om[cells], a.w_obs)
        m = om[cells]
        ld = F.smooth_l1_loss(yD[cells][m], slog(Dt)[cells][m], beta=0.5) if m.any() else yX.new_zeros(())
        return lx + a.w_dual * ld

    # ---- evaluation on the whole data range
    Wf = hi - lo
    Mf, omf = inputs(lo, Wf)
    jumps = [(n, min(n + a.jump, T)) for n in range(0, T, a.jump)]

    def metrics(pred_slog, n_t, cells):
        Xt, _ = state(n_t, lo, Wf)
        t = slog(Xt)
        loss = float(loss_fn(pred_slog[cells], t[cells], omf[cells], a.w_obs))
        rows = [cell_metrics(pred_slog[c].numpy(), t[c].numpy(), (~omf[c]).numpy(), a.auroc_q) for c in cells]
        return dict(loss=loss, **mean_metrics(rows))

    @torch.no_grad()
    def evaluate(full=False):
        model.eval()
        out = dict(onestep={}, rollout={}, onestep_train={})
        if full:
            out.update(copy={}, cellmean={})
        X, D = state(0, lo, Wf)
        maps = {}
        for n0, n1 in jumps:
            Xt, Dt = state(n0, lo, Wf)
            yX, _ = model(Mf, omf, Xt, Dt, n0, n1 - n0, a.res, mode)           # teacher-forced
            out["onestep"][n1] = metrics(yX, n1, val_cells)
            out["onestep_train"][n1] = metrics(yX, n1, train_cells)
            rX, rD = model(Mf, omf, X, D, n0, n1 - n0, a.res, mode)             # chained
            out["rollout"][n1] = metrics(rX, n1, val_cells)
            X, D = sexp(rX), sexp(rD)
            if full:
                maps[n1] = rX[val_cells[0]].numpy()
                out["copy"][n1] = metrics(slog(Xt), n1, val_cells)
                Xn1, _ = state(n1, lo, Wf)
                cm = slog(Xn1)[train_cells].mean(0, keepdim=True).expand(I, Wf, Wf)
                out["cellmean"][n1] = metrics(cm, n1, val_cells)
        model.train()
        return out, maps

    hist = dict(args=vars(a), n_params=n_params, train_cells=train_cells, val_cells=val_cells, epochs=[])
    last = os.path.join(a.out_dir, "last.pt")
    epoch, step, best = 0, 0, float("inf")
    if os.path.exists(last):
        ck = torch.load(last, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        epoch, step, best, hist = ck["epoch"], ck["step"], ck["best"], ck["history"]
        print(f"resumed after epoch {epoch}", flush=True)
    print(f"parameters {n_params / 1e3:.0f}k", flush=True)

    def ckpt(path):
        save_checkpoint(path, model, dict(optimizer=opt.state_dict(), scheduler=sched.state_dict(), epoch=epoch,
                                          step=step, best=best, history=hist))

    sw = csv.writer(open(os.path.join(a.out_dir, "steps.csv"), "a", newline=""))
    t0 = time.time()
    model.train()
    while epoch < a.epochs:
        run_l = []
        for _ in range(a.steps_per_epoch):
            W = random.randint(min(a.min_window, Wf), Wf)
            st = random.randint(lo, hi - W)
            Mc, om = inputs(st, W)
            n0 = 0 if random.random() < a.p_start else random.randint(0, T - 1)
            d1 = min(random.choice([10, 20]), T - n0)
            X0, D0 = state(n0, st, W)
            yX, yD = model(Mc, om, X0, D0, n0, d1, a.res, mode)
            loss = step_loss(yX, yD, n0 + d1, st, W, om, train_cells)
            n1 = n0 + d1
            if n1 < T and random.random() < a.p_chain:
                d2 = min(random.choice([10, 20]), T - n1)
                yX2, yD2 = model(Mc, om, sexp(yX), sexp(yD), n1, d2, a.res, mode)
                loss = 0.5 * (loss + step_loss(yX2, yD2, n1 + d2, st, W, om, train_cells))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run_l.append(loss.item()); sw.writerow([step, epoch + 1, f"{run_l[-1]:.5f}"])
        epoch += 1
        ev, _ = evaluate()
        fin = ev["rollout"][T]
        rec = dict(epoch=epoch, step=step, train_loss_running=float(np.mean(run_l)),
                   train_onestep_loss=float(np.mean([v["loss"] for v in ev["onestep_train"].values()])),
                   val_onestep_loss=float(np.mean([v["loss"] for v in ev["onestep"].values()])),
                   val_rollout_final=fin, val_onestep=ev["onestep"], val_rollout=ev["rollout"],
                   seconds=time.time() - t0)
        hist["epochs"].append(rec)
        if fin["loss"] < best:
            best = fin["loss"]; ckpt(os.path.join(a.out_dir, "best.pt"))
        ckpt(last)
        json.dump(hist, open(os.path.join(a.out_dir, "history.json"), "w"))
        print(f"epoch {epoch:3d} train loss {rec['train_loss_running']:.4f} (one-step {rec['train_onestep_loss']:.4f}) | "
              f"val one-step {rec['val_onestep_loss']:.4f} | rollout@{T}: loss {fin['loss']:.4f} "
              f"auroc {fin['auroc']:.3f} spearman {fin['spearman']:.3f}  {rec['seconds']:.0f}s", flush=True)

    # ---- final evaluation with the best checkpoint + plots
    ck = torch.load(os.path.join(a.out_dir, "best.pt"), weights_only=False)
    model.load_state_dict(ck["model"])
    ev, maps = evaluate(full=True)
    ev = {k: {int(n): v for n, v in d.items()} for k, d in ev.items()}
    json.dump(dict(best_epoch=ck["epoch"], **ev), open(os.path.join(a.out_dir, "eval.json"), "w"), indent=1)
    print("\nheld-out cells vs true ADMM state (best checkpoint, epoch %d)" % ck["epoch"])
    print(f"{'iter':>5} | {'rollout':^23} | {'one-step':^23} | {'copy X(n-20)':^23} | {'train-cell mean':^23}")
    print(f"{'':>5} | " + " | ".join(["loss   auroc  spearman"] * 4))
    for n in sorted(ev["rollout"]):
        print(f"{n:5d} | " + " | ".join(f"{ev[k][n]['loss']:.3f}  {ev[k][n]['auroc']:.3f}  {ev[k][n]['spearman']:.3f}"
                                        for k in ("rollout", "onestep", "copy", "cellmean")))
    plots(a.out_dir, hist, ev, Xs, maps, lo, hi, val_cells, T)


def plots(out, hist, ev, Xs, maps, lo, hi, val_cells, T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
                         "lines.linewidth": 2, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666", "figure.dpi": 130})
    # 1. metrics vs iteration
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    names = [("rollout", "chained (own predictions fed back)"), ("onestep", "one jump from the true state"),
             ("copy", "baseline: copy X(n-20)"), ("cellmean", "baseline: training-cell mean")]
    for ax, (m, lab) in zip(axes, [("loss", "loss vs true X(n) (lower is better)"), ("auroc", "AUROC vs true X(n)"),
                                   ("spearman", "Spearman vs true X(n)")]):
        for c, (k, name) in enumerate(names):
            ns = sorted(ev[k])
            ax.plot(ns, [ev[k][n][m] for n in ns], color=SERIES[c], marker="o", markersize=4,
                    linestyle="--" if k in ("copy", "cellmean") else "-", label=name)
        ax.set_xlabel("ADMM iteration n"); ax.set_ylabel(lab)
    axes[2].legend(fontsize=7)
    fig.suptitle("Held-out cells: predicted vs true ADMM state, 20 iterations per model step", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rollout_vs_iteration.png"), bbox_inches="tight"); plt.close(fig)
    # 2. loss curves per epoch
    e = hist["epochs"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ep = [r["epoch"] for r in e]
    axes[0].plot(ep, [r["train_onestep_loss"] for r in e], color=SERIES[0], label="train cells, one jump")
    axes[0].plot(ep, [r["val_onestep_loss"] for r in e], color=SERIES[1], label="held-out cells, one jump")
    axes[0].plot(ep, [r["val_rollout_final"]["loss"] for r in e], color=SERIES[2],
                 label=f"held-out cells, chained to iteration {T}")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(fontsize=7)
    axes[1].plot(ep, [r["val_rollout_final"]["auroc"] for r in e], color=SERIES[2], label="AUROC")
    axes[1].plot(ep, [r["val_rollout_final"]["spearman"] for r in e], color=SERIES[3], label="Spearman")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel(f"held-out cells, chained to iteration {T}")
    axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "loss_curves.png"), bbox_inches="tight"); plt.close(fig)
    # 3. maps: true vs chained prediction for one held-out cell
    c = val_cells[0]
    ns = [20, 60, 100, T]
    fig, axes = plt.subplots(2, len(ns) + 1, figsize=(2.6 * (len(ns) + 1), 5.2))
    sl = slice(lo, hi)
    true0 = slog(torch.from_numpy(Xs[0][c, sl, sl])).numpy()
    vmax = float(np.percentile(slog(torch.from_numpy(Xs[T][c, sl, sl])).numpy(), 99.5))
    for r in range(2):
        axes[r][0].imshow(true0, cmap="Blues", vmin=0, vmax=vmax); axes[r][0].set_title("input (n=0)", fontsize=8)
    for j, n in enumerate(ns):
        axes[0][j + 1].imshow(slog(torch.from_numpy(Xs[n][c, sl, sl])).numpy(), cmap="Blues", vmin=0, vmax=vmax)
        axes[0][j + 1].set_title(f"true ADMM, n={n}", fontsize=8)
    for j, n in enumerate(ns):
        P = maps.get(n)
        if P is not None:
            axes[1][j + 1].imshow(P, cmap="Blues", vmin=0, vmax=vmax)
        axes[1][j + 1].set_title(f"chained prediction, n={n}", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"held-out cell {c}: slog contact values, bins {lo}-{hi}", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "maps.png"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
