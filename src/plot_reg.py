"""Dropout x weight-decay grid: did regularisation reduce overfitting / improve validation?
  python plot_reg.py --reg_dir D/single_tensor_reg --es_dir D/single_tensor_es --baselines raw_input_baselines.json --out DIR
Groups (reg_dir/<group>/<variant>/do<p>_wd<w>/d64_h4_L4/fold*): the (0, 0) cell is taken from es_dir.
Writes reg_grid.png (heatmaps of val loss / AUROC / Spearman and the train-val loss gap at the selected
epoch), reg_curves.png (unregularised vs best regularised, train/val/early-stop curves), reg_summary.csv,
and arch_<group>.png for each group's best setting.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_sweep import BASE, SERIES, TEXT, best_epoch, curves, plt  # noqa: E402
from plot_variants import load  # noqa: E402

GROUPS = [("raw", "dna_pop_input", "raw input only", "+ DNA + pooled input", ""),
          ("start10", "conv5_pop_input", "from ADMM iterate X_10", "+ attention-score conv + pooled input", "start10/")]
PS, WS = ["0", "0.1", "0.3"], ["0", "0.05", "0.2"]


def stats(hs):
    be = [best_epoch(h) for h in hs]
    out = {m: (float(np.mean([b["val"][m] for b in be])), float(np.std([b["val"][m] for b in be])))
           for m in ("loss", "auroc", "spearman")}
    out["gap"] = (float(np.mean([b["val"]["loss"] - b["train"]["loss"] for b in be])),
                  float(np.std([b["val"]["loss"] - b["train"]["loss"] for b in be])))
    # overfitting after the selected epoch: val-loss rise from its selected value to the last epoch run
    out["rise"] = (float(np.mean([h["epochs"][-1]["val"]["loss"] - b["val"]["loss"] for h, b in zip(hs, be)])), 0.0)
    out["epoch"] = (float(np.mean([b["epoch"] for b in be])), 0.0)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reg_dir", required=True)
    p.add_argument("--es_dir", required=True)
    p.add_argument("--baselines", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = json.load(open(a.baselines))["mean"]
    res, rows = {}, []
    for gk, v, gname, vname, esp in GROUPS:
        for pp in PS:
            for w in WS:
                d = (os.path.join(a.es_dir, esp + v, "d64_h4_L4") if pp == "0" and w == "0"
                     else os.path.join(a.reg_dir, gk, v, f"do{pp}_wd{w}", "d64_h4_L4"))
                hs = load(d)
                if len(hs) == 5:
                    st = stats(hs)
                    res[(gk, pp, w)] = (st, hs, d)
                    rows.append([gname, vname, pp, w, *(f"{st[m][0]:.4f}" for m in ("loss", "auroc", "spearman", "gap", "rise", "epoch"))])
    if not res:
        raise SystemExit("no complete settings yet")

    # ---- heatmaps
    mets = [("loss", "val loss (lower better)", "viridis_r"), ("auroc", "val AUROC", "viridis"),
            ("spearman", "val Spearman", "viridis"), ("gap", "val − train loss at selected epoch", "magma_r")]
    fig, axes = plt.subplots(len(GROUPS), 4, figsize=(15, 3.4 * len(GROUPS) + 0.8), squeeze=False)
    for r, (gk, v, gname, vname, _) in enumerate(GROUPS):
        for c, (m, lab, cmap) in enumerate(mets):
            ax = axes[r][c]
            Z = np.full((len(PS), len(WS)), np.nan)
            for i, pp in enumerate(PS):
                for j, w in enumerate(WS):
                    if (gk, pp, w) in res:
                        Z[i, j] = res[(gk, pp, w)][0][m][0]
            im = ax.imshow(Z, cmap=cmap, aspect="auto")
            for i in range(len(PS)):
                for j in range(len(WS)):
                    if np.isfinite(Z[i, j]):
                        ax.text(j, i, f"{Z[i, j]:.3f}", ha="center", va="center", fontsize=9,
                                color="white" if im.norm(Z[i, j]) < 0.5 else "black")
                    else:
                        ax.text(j, i, "running", ha="center", va="center", fontsize=8, color=TEXT)
            ax.set_xticks(range(len(WS))); ax.set_xticklabels(WS); ax.set_yticks(range(len(PS))); ax.set_yticklabels(PS)
            ax.set_xlabel("weight decay"); ax.set_ylabel(f"{gname}\n{vname}\ndropout" if c == 0 else "dropout", fontsize=8.5)
            ax.set_title(lab, fontsize=9.5); ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Dropout × weight decay, best architecture per group: validation metrics at the early-stopping epoch "
                 "(mean over 5 held-out-cell folds)", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "reg_grid.png"), bbox_inches="tight"); plt.close(fig)

    # ---- curves: unregularised vs best regularised (by val loss)
    best = {}
    for gk, v, gname, vname, _ in GROUPS:
        cand = [(res[k][0]["loss"][0], k) for k in res if k[0] == gk and k[1:] != ("0", "0")]
        if cand and (gk, "0", "0") in res:
            best[gk] = min(cand)[1]
    if best:
        fig, axes = plt.subplots(len(best), 3, figsize=(14, 3.3 * len(best) + 0.9), squeeze=False)
        for r, (gk, v, gname, vname, _) in enumerate([g for g in GROUPS if g[0] in best]):
            k = best[gk]
            for c, (m, lab) in enumerate([("loss", "loss (slog smooth-L1)"), ("auroc", "AUROC"), ("spearman", "Spearman")]):
                ax = axes[r][c]
                for key, ls, tag in [((gk, "0", "0"), ":", "no reg."), (k, "-", f"dropout {k[1]}, wd {k[2]}")]:
                    st, hs, _ = res[key]
                    for s_, (part, pl) in enumerate([("train", "train"), ("val", "validation")]):
                        x, mu, sd = curves(hs, part, m)
                        if ls == "-":
                            ax.fill_between(x, mu - sd, mu + sd, color=SERIES[s_], alpha=0.12, linewidth=0)
                        ax.plot(x, mu, color=SERIES[s_], ls=ls, lw=2 if ls == "-" else 1.4, label=f"{pl}, {tag}")
                cp = [h["baselines"].get("admm_start_copy") for h in res[k][1]]
                ref = ({mm: float(np.mean([q[mm] for q in cp])) for mm in ("loss", "auroc", "spearman")}, "copy of X_10") \
                    if cp[0] else (raw["linear_raw"], "raw-input linear baseline")
                ax.axhline(ref[0][m], color=BASE, ls="--", lw=1.1, label="reference: " + ref[1])
                s0, s1 = res[(gk, "0", "0")][0][m][0], res[k][0][m][0]
                ax.set_title(f"val {m}: {s0:.3f} (no reg.) → {s1:.3f} (best reg.)", fontsize=9)
                ax.set_ylabel(f"{gname}\n{vname}\n{lab}" if c == 0 else lab, fontsize=8.5)
                if r == len(best) - 1:
                    ax.set_xlabel("epoch")
                if c == 2:
                    ax.legend(fontsize=7, loc="best")
        fig.suptitle("Unregularised (dotted) vs best dropout / weight-decay setting (solid): train and validation per epoch, "
                     "mean ± sd over 5 folds", color=TEXT, fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "reg_curves.png"), bbox_inches="tight"); plt.close(fig)
        for gk, v, gname, vname, _ in GROUPS:
            if gk in best:
                st, hs, d = res[best[gk]]
                subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_architecture.py"),
                                d, "--out", os.path.join(a.out, f"arch_{gk}.png"),
                                "--title", f"Best regularised, {gname}: {vname}, dropout {best[gk][1]}, wd {best[gk][2]}  "
                                           f"(val loss {st['loss'][0]:.3f}, AUROC {st['auroc'][0]:.3f}, Spearman {st['spearman'][0]:.3f})"],
                               check=True, stdout=subprocess.DEVNULL)

    with open(os.path.join(a.out, "reg_summary.csv"), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["group", "variant", "dropout", "weight_decay", "val_loss", "val_auroc", "val_spearman",
                     "val_minus_train_loss", "val_rise_after_selected", "selected_epoch"])
        w_.writerows(rows)
    print(open(os.path.join(a.out, "reg_summary.csv")).read())


if __name__ == "__main__":
    main()
