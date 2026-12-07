"""Draw the exact LRTCSurrogate architecture of a train_single_tensor.py run, hyperparameters labelled.
  python plot_architecture.py <run_dir or variant_dir> [--out file.png] [--title "..."]
Reads args / n_params from history.json (first fold found). Components added on top of the baseline
model (population map, DNA features, attention-score convolution) are drawn with an orange outline.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lrtc_model import N_FEAT  # noqa: E402

TEXT, TEXT2 = "#191919", "#555555"
FILL = {"input": "#e3effc", "enc": "#eeeeee", "dec": "#e0f5ef", "out": "#fff4d6"}
EDGE = {"input": "#257de0", "enc": "#8c8c8c", "dec": "#00b894", "out": "#f2a600"}
NEW = "#f47230"


def find_history(path):
    if os.path.isfile(os.path.join(path, "history.json")):
        return os.path.join(path, "history.json")
    hs = sorted(glob.glob(os.path.join(path, "**", "history.json"), recursive=True))
    if not hs:
        raise SystemExit("no history.json under " + path)
    return hs[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--out")
    p.add_argument("--title", default="")
    a = p.parse_args()
    h = json.load(open(find_history(a.path)))
    g = h["args"]
    d, H, L, r = g["d_model"], g["heads"], g["layers"], g["rank"]
    pop, sc, dna = g.get("pop", "none"), g.get("score_conv", 0), g.get("dna", "")
    I, W = h["info"]["I"], h["info"]["window"]

    fig, ax = plt.subplots(figsize=(14.5, 12.5))
    ax.set_xlim(0, 138); ax.set_ylim(-6, 112); ax.axis("off")

    def box(x, y, w, hgt, title, sub, kind, new=False):
        ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc=FILL[kind], ec=NEW if new else EDGE[kind], lw=2.4 if new else 1.4))
        ax.text(x + w / 2, y + hgt - 1.6, title, ha="center", va="top", fontsize=9.5, weight="bold", color=TEXT)
        if sub:
            ax.text(x + w / 2, y + hgt - 4.4, sub, ha="center", va="top", fontsize=8, color=TEXT2, linespacing=1.35)
        return (x, y, w, hgt)

    def arrow(b0, b1, side0="bottom", side1="top", label=None):
        def pt(b, s):
            x, y, w, hh = b
            return {"bottom": (x + w / 2, y - 0.3), "top": (x + w / 2, y + hh + 0.3),
                    "right": (x + w + 0.3, y + hh / 2), "left": (x - 0.3, y + hh / 2)}[s]
        p0, p1 = pt(b0, side0), pt(b1, side1)
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, color="#666666", lw=1.2))
        if label:
            ax.text((p0[0] + p1[0]) / 2 + 1, (p0[1] + p1[1]) / 2, label, fontsize=7.5, color=TEXT2, va="center")

    # ---- inputs (one column per input stream)
    y0 = 98
    si = g.get("start_iter", -1)
    cols = [("M", False)] + ([("pop", True)] if pop != "none" else []) + ([("start", True)] if si >= 0 else []) \
        + ([("dna", True)] if dna else [])
    wc = 28 if len(cols) <= 3 else 22.5
    gap = (97 - 3 - wc * len(cols)) / max(1, len(cols) - 1) if len(cols) > 1 else 0
    feats = []
    for k, (kind, new) in enumerate(cols):
        x = 3 + k * (wc + gap)
        if kind == "M":
            t1, s1 = ("Observed tensor M, mask Ω" if len(cols) <= 3 else "Observed M, mask Ω"), f"I={I} cells × W={W} bins × W\n300 kb, slog(x)=sign·log(1+|x|)"
            t2, s2 = "Bin features", f"distance-banded row pooling,\nrow/cell stats, cross-cell mean\n{N_FEAT} per bin"
        elif kind == "pop":
            t1 = f"Population map ({pop})"
            s1 = ("pooled raw contacts\nslog(mean over cells of M)" if pop == "input" else
                  "mean of TRAINING cells'\ncompleted maps (own unit out)")
            t2, s2 = "Population features", f"same {N_FEAT} features\nMLP {N_FEAT}→{d}→{d}"
        elif kind == "start":
            t1, s1 = f"ADMM iterate X_{si}", f"after {si + 1} ADMM iterations\n(I × W × W, slog)"
            t2, s2 = "Iterate features", f"same {N_FEAT} features\nMLP {N_FEAT}→{d}→{d}"
        else:
            t1, s1 = "DNA sequence (hg19)", "GC, CpG o/e, repeats,\n32 canonical 3-mers / bin"
            t2, s2 = "DNA projection", f"MLP 36→{d}→{d}"
        b1 = box(x, y0, wc, 10, t1, s1, "input", new=new)
        b2 = box(x, y0 - 15, wc, 10, t2, s2, "input", new=new)
        arrow(b1, b2); feats.append(b2)

    bT = box(18, 66, 64, 9, "Token embedding (I × W tokens, d_model = %d)" % d,
             "sum of input-stream projections"
             + " + circular cell-index encoding (4 freqs, summed)", "enc")
    for b in feats:
        arrow(b, bT)

    # ---- encoder block
    ax.add_patch(FancyBboxPatch((10, 22), 80, 39, boxstyle="round,pad=0.3,rounding_size=1.5", fc="white",
                                ec="#8c8c8c", lw=1.2, ls="--"))
    ax.text(12, 59.7, f"Axial transformer block  × {L} layers", fontsize=10, weight="bold", color=TEXT, va="top")
    gsub = f"LayerNorm → {H} heads × {d // H} dims, RoPE on bin index\nbatch = cells; residual"
    bA1 = box(13, 44, 37, 11, "Attention along genome", gsub, "enc")
    if sc:
        bC = box(53, 44, 35, 11, "Conv on attention scores",
                 f"pre-softmax, Conv3d {H}→{H} heads\nkernel 3 cells (circular) × {sc}×{sc} bins\n"
                 f"between- + within-cell; zero-init residual", "enc", new=True)
        arrow(bA1, bC, "right", "left")
    bA2 = box(14, 30.5, 34, 9.5, "Attention across cells", f"LayerNorm → {H} heads, batch = bins; residual", "enc")
    bMLP = box(53, 30.5, 34, 9.5, "Feed-forward", f"LayerNorm → {d}→{4 * d}→{d}, GELU; residual", "enc")
    arrow(bA1, bA2)
    arrow(bA2, bMLP, "right", "left")
    ax.text(50, 25, "token mixing: genome axis → cell axis → per token", ha="center", fontsize=7.5, color=TEXT2)
    arrow(bT, (14, 44, 34, 11))

    # ---- decoder
    dsub = (f"LayerNorm h → U h, V h (rank {r});  y_cij = ⟨U h_ci, V h_cj⟩/√{r} + a_ci + b_cj + g(|i−j|)\n"
            "distance MLP 4→64→1")
    if si >= 0:
        dsub += f";  + s · X_{si} (s init 1; residual zero-init)" + ("  + s' · population (init 0)" if pop != "none" else "")
    elif pop != "none":
        dsub += ";  + s · population map (s learned, init 1; residual zero-init)"
    bDec = box(10, 8, 80, 10, "Low-rank bilinear decoder (signed-log space)", dsub, "dec", new=pop != "none" or si >= 0)
    arrow((10, 22, 80, 39), bDec)
    bO = box(25, -3.5, 50, 7.5, "Completed tensor  X̂ (I × W × W)",
             "faithful structure: y[n] = y[−n]ᵀ (cell index mod I)", "out")
    arrow(bDec, bO)

    # ---- hyperparameter table
    hp = [("d_model", d), ("heads", H), ("layers", L), ("rank", r), ("parameters", f"{h['n_params']:,}"),
          ("population input", pop), ("score conv", f"3×{sc}×{sc}" if sc else "none"),
          ("DNA features", "hg19 chr21, 36/bin" if dna else "none"),
          ("ADMM start", f"X_{si}" if si >= 0 else "none (raw input only)"),
          ("window", f"{W} bins"),
          ("epochs", f"max {g['epochs']}, early stop patience {g['patience']}" if g.get("patience") else g["epochs"]),
          ("optimizer", (f"Adam, lr {g['lr']:g}" if g.get("optimizer") == "adam" else f"AdamW, lr {g['lr']:g}")
           + f", clip {g.get('clip', 1.0):g}"),
          ("weight decay", 0 if g.get("optimizer") == "adam" else
           f"{g['weight_decay']:g}" + (" (matrices only)" if g.get("wd_matrices_only") else "")),
          ("dropout", f"attn {g.get('dropout', 0):g}, residual/embed {g.get('resid_dropout', 0):g}"),
          ("schedule", f"plateau ×0.5 after {g.get('lr_patience', 2)}" if g.get("lr_schedule") == "plateau"
           else f"warmup {g['warmup_frac']:g}, cosine"),
          ("stop set", "held-out training cells" if g.get("es_set") == "inner" else "validation cells"),
          ("loss", f"smooth-L1 (slog), w_obs {g['w_obs']:g}"),
          ("CV", f"{h['info']['k_folds']}-fold, {g['split']} split"), ("target", f"{g['mode']} ADMM")]
    ty = 108
    ax.add_patch(FancyBboxPatch((101, ty - 4.5 - 3.1 * len(hp)), 36, 3.1 * len(hp) + 5.5,
                                boxstyle="round,pad=0.3,rounding_size=1.2", fc="#fafafa", ec="#d0d0d0", lw=1))
    ax.text(102.5, ty, "Hyperparameters", fontsize=10, weight="bold", color=TEXT, va="top")
    for k, (n, v) in enumerate(hp):
        ax.text(102.5, ty - 3.5 - 3.1 * k, f"{n}", fontsize=8, color=TEXT2, va="top")
        ax.text(115, ty - 3.5 - 3.1 * k, str(v), fontsize=8, color=TEXT, va="top", wrap=True)
    ax.text(102.5, 10, "orange outline = component added\nto the baseline model", fontsize=8, color=NEW, va="top")
    title = a.title or ("Model: " + os.path.basename(os.path.normpath(a.path)))
    ax.set_title(title, fontsize=12.5, color=TEXT, loc="left")
    out = a.out or os.path.join(a.path if os.path.isdir(a.path) else os.path.dirname(a.path), "architecture.png")
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
