"""Best architecture per input group, train/val curves in one figure + each winner's architecture diagram.
  python plot_best.py --variants_dir D/single_tensor_variants --baseline_dir D/single_tensor_sweep/low_cells/d64_h4_L4 \
      --baselines raw_input_baselines.json --out DIR
Groups: raw input only (no ADMM), and starting from ADMM iterate X_n for each start<n>/ subdirectory.
Best = lowest mean validation loss over folds at each fold's best epoch (the training objective:
reconstruction of the ADMM tensor). Writes best_curves.png, best_summary.csv, arch_<group>.png.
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

NAMES = {"base": "transformer", "baseline": "transformer", "pop_input": "+ pooled input", "dna": "+ DNA",
         "dna_pop_input": "+ DNA + pooled input", "conv5": "+ attention-score conv",
         "conv5_pop_input": "+ attention-score conv + pooled input"}


def stat(hs):
    be = [best_epoch(h) for h in hs]
    return {m: (float(np.mean([b["val"][m] for b in be])), float(np.std([b["val"][m] for b in be])))
            for m in ("loss", "auroc", "spearman")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants_dir", required=True)
    p.add_argument("--baseline_dir", default="", help="optional extra raw-input model dir")
    p.add_argument("--baselines", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    groups = {"raw input only": ({"baseline": a.baseline_dir} if a.baseline_dir else {})}
    for d in sorted(glob.glob(os.path.join(a.variants_dir, "*", "d64_h4_L4"))):
        n = d.split(os.sep)[-2]
        if n in NAMES and "target" not in n:
            groups["raw input only"][n] = d
    starts = sorted(glob.glob(os.path.join(a.variants_dir, "start*")), key=lambda s: int(re.sub(r"\D", "", os.path.basename(s))))
    for s in starts:
        n = int(re.sub(r"\D", "", os.path.basename(s)))
        g = groups.setdefault(f"from ADMM iterate X_{n}", {})
        for d in sorted(glob.glob(os.path.join(s, "*", "d64_h4_L4"))):
            v = d.split(os.sep)[-2]
            if v in NAMES:
                g[v] = d
    raw = json.load(open(a.baselines))["mean"]
    best, rows = [], []
    for gname, vs in groups.items():
        cand = []
        for v, d in vs.items():
            hs = load(d)
            if len(hs) == 5:                      # only complete 5-fold results compete
                st = stat(hs)
                cand.append((st["loss"][0], v, d, hs, st))
                rows.append([gname, NAMES[v], hs[0]["n_params"], *(f"{x:.4f}" for m in ("loss", "auroc", "spearman") for x in st[m])])
        if cand:
            best.append((gname, *min(cand)[1:]))
    if not best:
        raise SystemExit("no complete variants yet")

    fig, axes = plt.subplots(len(best), 3, figsize=(14, 3.0 * len(best) + 0.9), squeeze=False)
    for r, (gname, v, d, hs, st) in enumerate(best):
        cp = [h["baselines"].get("admm_start_copy") for h in hs]
        ref = ({m: float(np.mean([c[m] for c in cp])) for m in ("loss", "auroc", "spearman")}, f"copy of X_{gname.split('_')[-1]}") \
            if cp[0] else (raw["linear_raw"], "raw-input baseline (per-distance linear fit)")
        for c, (metric, lab) in enumerate([("loss", "loss (slog smooth-L1)"), ("auroc", "AUROC"), ("spearman", "Spearman")]):
            ax = axes[r][c]
            parts = [("train", "train"), ("val", "validation")]
            if "stop" in hs[0]["epochs"][0]:
                parts.append(("stop", "early-stopping cells"))
            for k, (part, pl) in enumerate(parts):
                x, m, s = curves(hs, part, metric)
                ax.fill_between(x, m - s, m + s, color=SERIES[k], alpha=0.15, linewidth=0)
                ax.plot(x, m, color=SERIES[k], label=pl, lw=2 if part != "stop" else 1.4)
            be = np.mean([best_epoch(h)["epoch"] for h in hs])
            ax.axvline(be, color=TEXT, lw=0.8, ls=":", label=f"selected epoch (mean {be:.1f})")
            ax.axhline(ref[0][metric], color=BASE, ls="--", lw=1.2, label="reference: " + ref[1])
            if c == 0:
                ax.set_ylabel(f"{gname}\nbest: {NAMES[v]} ({hs[0]['n_params'] / 1e3:.0f}k)\n{lab}", fontsize=8.5)
            else:
                ax.set_ylabel(lab)
            ax.set_title(f"validation {metric} {st[metric][0]:.3f} ± {st[metric][1]:.3f}  "
                         f"(reference {ref[0][metric]:.3f})", fontsize=9)
            if r == len(best) - 1:
                ax.set_xlabel("epoch")
            if c == 2:
                ax.legend(fontsize=7, loc="best")
    reg = best[0][3][0]["args"]
    regime = (f"{reg.get('optimizer', 'adamw')}, clip {reg.get('clip', 1.0)}, "
              + (f"early stopping patience {reg['patience']} on held-out training cells" if reg.get("patience") else "fixed epochs"))
    fig.suptitle(f"Best architecture per input group ({regime}): training vs validation per epoch "
                 "(mean ± sd over 5 held-out-cell folds); target = ADMM tensor", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "best_curves.png"), bbox_inches="tight"); plt.close(fig)

    with open(os.path.join(a.out, "best_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "variant", "params", "val_loss", "val_loss_sd", "val_auroc", "val_auroc_sd",
                    "val_spearman", "val_spearman_sd"])
        w.writerows(rows)
    for gname, v, d, hs, st in best:
        tag = re.sub(r"\W+", "_", gname).strip("_")
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_architecture.py"),
                        d, "--out", os.path.join(a.out, f"arch_{tag}.png"),
                        "--title", f"Best, {gname}: {NAMES[v]}  (val loss {st['loss'][0]:.3f}, AUROC "
                                   f"{st['auroc'][0]:.3f}, Spearman {st['spearman'][0]:.3f})"], check=True)
        print("best", gname, "->", v, st)
    print(open(os.path.join(a.out, "best_summary.csv")).read())


if __name__ == "__main__":
    main()
