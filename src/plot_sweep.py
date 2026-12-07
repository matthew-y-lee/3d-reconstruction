"""Summarize and plot a sweep made by sweep_single_tensor.py.
  python plot_sweep.py <sweep_dir> [--out <dir>]      (default out: <sweep_dir>/plots)
Writes
  epoch_metrics.csv          one row per (config, fold, epoch): train/val loss, AUROC, Spearman
  summary.csv                one row per config: mean +- sd over folds at each fold's best epoch
  loss_curves.png            train vs val loss per epoch (mean +- sd over folds), one panel per config
  auroc_curves.png           train vs val AUROC per epoch, one panel per config
  hyperparameter_effects.png validation loss / AUROC / Spearman vs d_model (lines = heads) and
                             vs heads (lines = d_model), at the best epoch of each fold
"""
import argparse
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# reference categorical palette (light mode), assigned in fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 130})


def load(sweep_dir):
    runs = {}
    for hp in sorted(glob.glob(os.path.join(sweep_dir, "d*_h*_L*", "fold*", "history.json"))):
        h = json.load(open(hp))
        if not h["epochs"]:
            continue
        m = re.match(r"d(\d+)_h(\d+)_L(\d+)", os.path.basename(os.path.dirname(os.path.dirname(hp))))
        key = tuple(int(x) for x in m.groups())
        runs.setdefault(key, []).append(h)
    return runs


def curves(hs, part, metric):
    """mean/sd over folds per epoch; folds that stopped early contribute up to their last epoch."""
    n = max(len(h["epochs"]) for h in hs)
    a = np.full((len(hs), n), np.nan)
    for k, h in enumerate(hs):
        v = [e[part][metric] for e in h["epochs"]]
        a[k, :len(v)] = v
    return np.arange(1, n + 1), np.nanmean(a, 0), np.nanstd(a, 0)


def best_epoch(h):
    """the epoch whose weights are reported: the monitored best (early-stopping set when one was used,
    so validation cells are not used for selection), else lowest validation loss."""
    if h.get("monitor") == "stop":
        return h["epochs"][h["best_epoch"] - 1]
    return min(h["epochs"], key=lambda e: e["val"]["loss"])


def base_key(h):
    return "train_cell_mean" if "train_cell_mean" in h["baselines"] else "distance_profile"


def curve_grid(runs, metric, ylabel, fname, out, title):
    ds = sorted({k[0] for k in runs}); hs_ = sorted({k[1] for k in runs})
    fig, axes = plt.subplots(len(ds), len(hs_), figsize=(2.6 * len(hs_) + 0.6, 2.1 * len(ds) + 0.9),
                             sharex=True, sharey=True, squeeze=False)
    for i, d in enumerate(ds):
        for j, hd in enumerate(hs_):
            ax = axes[i][j]
            key = next((k for k in runs if k[0] == d and k[1] == hd), None)
            if key is None:
                ax.set_visible(False); continue
            hl = runs[key]
            for c, (part, lab) in enumerate([("train", "train"), ("val", "validation")]):
                x, m, s = curves(hl, part, metric)
                ax.fill_between(x, m - s, m + s, color=SERIES[c], alpha=0.15, linewidth=0)
                ax.plot(x, m, color=SERIES[c], label=lab)
            bk = base_key(hl[0])
            b = np.mean([h["baselines"][bk][metric] for h in hl])
            ax.axhline(b, color=BASE, linestyle="--", linewidth=1.2, label=f"baseline ({bk.replace('_', ' ')})")
            ax.set_title(f"d_model {d}, heads {hd}  ({hl[0]['n_params'] / 1e3:.0f}k params, {len(hl)} folds)",
                         fontsize=8)
            if i == len(ds) - 1:
                ax.set_xlabel("epoch")
            if j == 0:
                ax.set_ylabel(ylabel)
    h0, l0 = axes[0][0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=1.04, color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, fname), bbox_inches="tight"); plt.close(fig)


def effects(runs, out, title):
    ds = sorted({k[0] for k in runs}); hs_ = sorted({k[1] for k in runs})
    metrics = [("loss", "validation loss (lower is better)"), ("auroc", "validation AUROC"),
               ("spearman", "validation Spearman")]
    stat = {}
    for k, hl in runs.items():
        be = [best_epoch(h)["val"] for h in hl]
        stat[k] = {m: (np.mean([b[m] for b in be]), np.std([b[m] for b in be])) for m, _ in metrics}
    h0 = next(iter(runs.values()))[0]
    bk = base_key(h0)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), squeeze=False)
    for col, (m, lab) in enumerate(metrics):
        b = np.mean([h["baselines"][bk][m] for hl in runs.values() for h in hl])
        for row, (xs, ls, xname, lname, kf) in enumerate([
                (ds, hs_, "d_model (width)", "heads", lambda x, l: (x, l)),
                (hs_, ds, "attention heads", "d_model", lambda x, l: (l, x))]):
            ax = axes[row][col]
            for c, l in enumerate(ls):
                pts = [(x, *stat[kf(x, l) + (h0["args"]["layers"],)][m]) for x in xs
                       if kf(x, l) + (h0["args"]["layers"],) in stat]
                if not pts:
                    continue
                x, mu, sd = map(np.array, zip(*pts))
                ax.errorbar(x, mu, yerr=sd, color=SERIES[c], marker="o", capsize=3, label=f"{lname} {l}")
            ax.axhline(b, color=BASE, linestyle="--", linewidth=1.2, label=f"baseline ({bk.replace('_', ' ')})")
            ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(v) for v in xs])
            ax.minorticks_off()
            ax.set_xlabel(xname)
            ax.set_ylabel(lab)
            if col == 2:
                ax.legend(fontsize=7, loc="best")
    fig.suptitle(title + "\nmean ± sd over folds, at each fold's best epoch (lowest validation loss)",
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hyperparameter_effects.png"), bbox_inches="tight"); plt.close(fig)
    return stat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep_dir")
    p.add_argument("--out")
    p.add_argument("--title", default="")
    a = p.parse_args()
    out = a.out or os.path.join(a.sweep_dir, "plots")
    os.makedirs(out, exist_ok=True)
    runs = load(a.sweep_dir)
    if not runs:
        raise SystemExit("no histories found")
    h0 = next(iter(runs.values()))[0]
    title = a.title or (f"{h0['args']['split']} split, {h0['info']['k_folds']}-fold CV, "
                        f"{h0['args']['res'] // 1000} kb, {h0['args']['mode']} target")

    with open(os.path.join(out, "epoch_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d_model", "heads", "layers", "params", "fold", "epoch", "train_loss", "train_loss_running",
                    "val_loss", "train_auroc", "val_auroc", "val_auroc_unobs", "train_spearman", "val_spearman"])
        for k, hl in sorted(runs.items()):
            for h in sorted(hl, key=lambda h: h["info"]["fold"]):
                for e in h["epochs"]:
                    w.writerow([*k, h["n_params"], h["info"]["fold"], e["epoch"],
                                *(f"{v:.5f}" for v in (e["train"]["loss"], e["train_loss_running"], e["val"]["loss"],
                                                       e["train"]["auroc"], e["val"]["auroc"],
                                                       e["val"]["auroc_unobs"], e["train"]["spearman"],
                                                       e["val"]["spearman"]))])

    curve_grid(runs, "loss", "loss (slog smooth-L1)", "loss_curves.png", out, "Training vs validation loss — " + title)
    curve_grid(runs, "auroc", "AUROC", "auroc_curves.png", out, "Training vs validation AUROC — " + title)
    stat = effects(runs, out, title)

    bk = base_key(h0)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d_model", "heads", "layers", "params", "folds", "val_loss", "val_loss_sd", "val_auroc",
                    "val_auroc_sd", "val_spearman", "val_spearman_sd", "best_epoch_mean"])
        for k, hl in sorted(runs.items()):
            s = stat[k]
            w.writerow([*k, hl[0]["n_params"], len(hl), *(f"{v:.4f}" for m in ("loss", "auroc", "spearman") for v in s[m]),
                        f"{np.mean([best_epoch(h)['epoch'] for h in hl]):.1f}"])
        for name in h0["baselines"]:
            bs = [h["baselines"][name] for hl in runs.values() for h in hl]
            w.writerow([f"baseline:{name}", "", "", "", "", *(f"{np.mean([b[m] for b in bs]):.4f}" if i == 0 else ""
                                                             for m in ("loss", "auroc", "spearman") for i in (0, 1)), ""])
    print(open(os.path.join(out, "summary.csv")).read())
    print("plots in", out)


if __name__ == "__main__":
    main()
