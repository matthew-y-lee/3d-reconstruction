"""Compare model variants (each a sweep dir of one config, k folds) on the same CV split.
  python plot_variants.py --out DIR name=path [name=path ...]
path = a config dir containing fold*/history.json (e.g. .../d64_h4_L4).
Writes summary.csv, loss_curves.png, auroc_curves.png, variant_comparison.png into --out.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_sweep import BASE, SERIES, TEXT, best_epoch, curves, plt  # noqa: E402

METRICS = [("loss", "validation loss (lower is better)"), ("auroc", "validation AUROC"),
           ("spearman", "validation Spearman")]


def load(path):
    hs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(path, "fold*", "history.json")))]
    return [h for h in hs if h.get("finished")]


def h_base(hs):
    return hs[0]["baselines"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--baselines", required=True, help="raw_input_baselines.py output (raw-input-only references)")
    p.add_argument("variants", nargs="+")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    V = []
    for s in a.variants:
        name, path = s.split("=", 1)
        hs = load(path)
        if hs:
            V.append((name, hs))
        else:
            print("skip (no finished folds):", name)
    # references: raw-input-only baselines (no ADMM output used), plus, for variants that start from an
    # ADMM iterate, the copy of that iterate (shown separately; it needs those ADMM iterations)
    raw = json.load(open(a.baselines))["mean"]
    base = {"linear_raw": raw["linear_raw"], "pseudobulk": raw["pseudobulk"]}
    cp = [h["baselines"]["admm_start_copy"] for _, hs in V for h in hs if "admm_start_copy" in h["baselines"]]
    if cp:
        base["admm_start_copy"] = {m: float(np.mean([b[m] for b in cp])) for m, _ in METRICS}
    LAB = {"linear_raw": "raw-input baseline (per-distance linear fit)", "pseudobulk": "raw pooled input",
           "admm_start_copy": "copy of ADMM iterate X_37"}

    # ---- curves: one panel per variant
    for metric, ylab, fname in [("loss", "loss (slog smooth-L1)", "loss_curves.png"), ("auroc", "AUROC", "auroc_curves.png")]:
        n = len(V); cols = min(3, n); rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows + 0.8), sharey=True, squeeze=False)
        for k, (name, hs) in enumerate(V):
            ax = axes[k // cols][k % cols]
            for c, (part, lab) in enumerate([("train", "train"), ("val", "validation")]):
                x, m, s = curves(hs, part, metric)
                ax.fill_between(x, m - s, m + s, color=SERIES[c], alpha=0.15, linewidth=0)
                ax.plot(x, m, color=SERIES[c], label=lab)
            ax.axhline(base["linear_raw"][metric], color=BASE, ls="--", lw=1.2, label=LAB["linear_raw"])
            if "admm_start_copy" in h_base(hs):
                ax.axhline(base["admm_start_copy"][metric], color=SERIES[2], ls=":", lw=1.4, label=LAB["admm_start_copy"])
            ax.set_title(f"{name}  ({hs[0]['n_params'] / 1e3:.0f}k params, {len(hs)} folds)", fontsize=9)
            ax.set_xlabel("epoch")
            if k % cols == 0:
                ax.set_ylabel(ylab)
        for k in range(len(V), rows * cols):
            axes[k // cols][k % cols].set_visible(False)
        h0, l0 = [], []
        for axr in axes:
            for ax_ in axr:
                for hh, ll in zip(*ax_.get_legend_handles_labels()):
                    if ll not in l0:
                        h0.append(hh); l0.append(ll)
        fig.legend(h0, l0, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
        fig.suptitle(f"Training vs validation {metric} per epoch (mean ± sd over folds), held-out cells",
                     y=1.05, color=TEXT, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(os.path.join(a.out, fname), bbox_inches="tight"); plt.close(fig)

    # ---- summary at each fold's best epoch
    stat = {}
    for name, hs in V:
        be = [best_epoch(h) for h in hs]
        stat[name] = {m: (np.mean([b["val"][m] for b in be]), np.std([b["val"][m] for b in be])) for m, _ in METRICS}
        stat[name]["epoch"] = float(np.mean([b["epoch"] for b in be]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.5 * len(V) + 2.2), sharey=True)
    ys = np.arange(len(V))[::-1]
    for ax, (m, lab) in zip(axes, METRICS):
        mu = [stat[n][m][0] for n, _ in V]; sd = [stat[n][m][1] for n, _ in V]
        ax.errorbar(mu, ys, xerr=sd, fmt="o", color=SERIES[0], capsize=3, ms=7)
        for bn, col, ls in [("linear_raw", BASE, "--"), ("pseudobulk", SERIES[1], ":"), ("admm_start_copy", SERIES[2], "-.")]:
            if bn in base and not (m == "loss" and bn == "pseudobulk"):
                ax.axvline(base[bn][m], color=col, ls=ls, lw=1.3, label=LAB[bn])
        ax.set_yticks(ys); ax.set_yticklabels([n for n, _ in V])
        ax.set_xlabel(lab)
    axes[2].legend(fontsize=7.5, loc="best")
    fig.suptitle("Validation metrics on held-out cells, mean ± sd over 5 folds at each fold's best epoch",
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "variant_comparison.png"), bbox_inches="tight"); plt.close(fig)

    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "params", "folds", "val_loss", "val_loss_sd", "val_auroc", "val_auroc_sd",
                    "val_spearman", "val_spearman_sd", "best_epoch_mean"])
        for name, hs in V:
            s = stat[name]
            w.writerow([name, hs[0]["n_params"], len(hs), *(f"{v:.4f}" for m, _ in METRICS for v in s[m]),
                        f"{s['epoch']:.1f}"])
        for bn, b in base.items():
            w.writerow([f"baseline:{bn}", "", "", f"{b['loss']:.4f}", "", f"{b['auroc']:.4f}", "",
                        f"{b['spearman']:.4f}", "", ""])
    print(open(os.path.join(a.out, "summary.csv")).read())


if __name__ == "__main__":
    main()
