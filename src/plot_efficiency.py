"""Plot bench_efficiency.py output: network forward pass vs numerical ADMM.
  python plot_efficiency.py efficiency.json --out efficiency.png
Top row, the real problem (19 cells x 161 bins): multiply-adds, peak memory, wall time, sequential steps.
Networks that start from an ADMM iterate X_n are stacked: the n+1 ADMM iterations (grey hatch) + the pass.
Bottom row: how each cost grows with the number of bins N (log-log; N > 161 synthetic, see bench script).
"""
import argparse
import json
import os
import sys

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_sweep import BASE, SERIES, TEXT, TEXT2, plt  # noqa: E402

METHODS = [  # key, label, admm iterations used, network key, colour
    ("admm150", "ADMM, 150 iterations\n(produces the training targets)", 150, None, "#4d4d4d"),
    ("admm38", "ADMM, 38 iterations\n(residual stalls)", 38, None, BASE),
    ("net_raw", "network, raw input only", 0, "net_raw", SERIES[0]),
    ("net_x5", "network from X_5\n(6 ADMM it. + 1 pass)", 6, "net_x5", SERIES[1]),
    ("net_x10", "network from X_10\n(11 ADMM it. + 1 pass)", 11, "net_x10", SERIES[2]),
    ("net_x10conv", "network from X_10, + score conv\n(11 ADMM it. + 1 pass)", 11, "net_x10conv", SERIES[3]),
]


def costs(rec, iters, net):
    ad = rec["admm"]
    a_mac = float(np.sum(ad["macs_per_iter"][:iters])) if iters else 0.0
    a_t = float(np.sum(ad["time_per_iter"][:iters])) if iters else 0.0
    a_mem = ad["mem"] if iters else 0.0
    if net is None:
        return dict(macs=(a_mac, 0.0), time=(a_t, 0.0), mem=(a_mem, 0.0), steps=(iters, 0))
    n = rec[net]
    # memory: ADMM iterations and the pass run one after the other -> peak is the larger of the two
    return dict(macs=(a_mac, n["macs"]), time=(a_t, n["time"]), mem=(0.0, max(a_mem, n["mem"])),
                steps=(iters, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("json")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    E = json.load(open(a.json))
    S = {int(k): v for k, v in E["sizes"].items()}
    r0 = S[161]
    meths = [m for m in METHODS if m[3] is None or m[3] in r0]

    fig = plt.figure(figsize=(16, 11))
    gs_t = fig.add_gridspec(1, 4, top=0.90, bottom=0.55, wspace=0.08)
    gs_b = fig.add_gridspec(1, 4, top=0.41, bottom=0.06, wspace=0.34)
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    panels = [("macs", "multiply-add operations", 1.0, ""), ("mem", "peak memory (MB)", 2 ** -20, ""),
              ("time", "wall time (s, 1 CPU thread)", 1.0, ""), ("steps", "sequential steps", 1.0, "")]
    ys = np.arange(len(meths))[::-1]
    for c, (key, lab, scale, _) in enumerate(panels):
        ax = fig.add_subplot(gs_t[0, c])
        for y, (mk, ml, it, net, col) in zip(ys, meths):
            v = costs(r0, it, net)[key]
            a_part, n_part = v[0] * scale, v[1] * scale
            if net is None:
                ax.barh(y, a_part, color=col, height=0.62)
                tot = a_part
            else:
                if a_part > 0:
                    ax.barh(y, a_part, color="#d9d9d9", edgecolor="#9a9a9a", hatch="///", height=0.62, lw=0.6)
                ax.barh(y, n_part, left=a_part, color=col, height=0.62)
                tot = a_part + n_part
            txt = (f"{tot / 1e9:.2f} G" if key == "macs" else f"{tot:.0f}" if key in ("mem", "steps")
                   else f"{tot:.2f}")
            if key == "steps" and net is not None and it:
                txt = f"{it} + 1"
            ax.text(tot * 1.12 if key != "steps" else tot + 2, y, txt, va="center", fontsize=8.5, color=TEXT)
        if key != "steps":
            ax.set_xscale("log")
            if key != "macs":
                ax.xaxis.set_major_locator(LogLocator(10, subs=(1, 2, 5))); ax.xaxis.set_major_formatter(plain); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(right=ax.get_xlim()[1] * (4 if key != "steps" else 1.18))
        ax.set_yticks(ys)
        ax.set_yticklabels([m[1] for m in meths] if c == 0 else [], fontsize=8.5)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        if c == 3:
            ax.text(0.98, 0.02, "ADMM iterations depend on each other;\na forward pass is one step "
                    "(4 layers)", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=TEXT2)
    fig.text(0.125, 0.925, "Real problem: K562 chr21, 19 cells × 161 bins (300 kb). Grey hatch = ADMM iterations "
             "needed to make the network's starting iterate.", fontsize=9.5, color=TEXT2)

    # ---- scaling with N
    Ns = sorted(S)
    for c, (key, lab, scale) in enumerate([("macs", "multiply-adds", 1.0), ("mem", "peak memory (MB)", 2 ** -20),
                                           ("time", "wall time (s, 1 thread)", 1.0)]):
        ax = fig.add_subplot(gs_b[0, c])
        for mk, ml, it, net, col in meths:
            xs, vs = [], []
            for N in Ns:
                if net is not None and net not in S[N]:
                    continue
                v = costs(S[N], it, net)[key]
                xs.append(N); vs.append((v[0] + v[1]) * scale)
            ax.plot(xs, vs, "o-", color=col, lw=2, ms=6, label=ml.replace("\n", " "))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns]); ax.minorticks_off()
        if key != "macs":
            ax.yaxis.set_major_locator(LogLocator(10, subs=(1, 2, 5))); ax.yaxis.set_major_formatter(plain); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("bins N (19 cells)")
        ax.set_ylabel(lab)
    ax = fig.add_subplot(gs_b[0, 3]); ax.axis("off")
    h, l = fig.axes[-2].get_legend_handles_labels()
    ax.legend(h, l, loc="center left", fontsize=8.5, frameon=False, title="method", title_fontsize=9)
    ax.text(0.0, 0.05, "N > 161: synthetic tensor, same density and cells;\nADMM time = measured per "
            "iteration × iterations;\nscore-conv network only up to its memory limit", fontsize=7.5,
            color=TEXT2, transform=ax.transAxes)
    fig.text(0.125, 0.45, "Scaling with problem size", fontsize=10.5, color=TEXT, weight="bold")
    fig.suptitle("Cost of one network forward pass vs numerical ADMM tensor completion", fontsize=13,
                 color=TEXT, y=0.965)
    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    main()
