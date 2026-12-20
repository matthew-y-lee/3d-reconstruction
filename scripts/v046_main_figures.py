"""v046: four main figures (Fig. 2a/b from output/v046_neurips_draft/panels_fixed: v019_fig_architecture.py redrawn
with the corrected diagram, exported by v043_panel_export.py) for the NeurIPS-style draft, assembled from the per-panel exports of the K562 review
(output/v043_k562_figures_editable/panels/<figure>/panel_NN.png), plus one new panel (Fig. 3f: K562 network on mouse R6,
whole held-out chromosomes, from records of v034 eval_test_whole30).

    python v046_main_figures.py [--out output/v046_neurips_draft]
Writes fig1.png ... fig4.png (and .pdf) at 300 dpi, 7.0 in wide.
"""
import argparse
import csv
import glob
import os
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAN = os.path.join(ROOT, 'output/v043_k562_figures_editable/panels')
W = 7.0          # figure width, inches
GAP = 0.08       # gap between panels, inches
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 7})


FIXED = os.path.join(ROOT, 'output/v046_neurips_draft/panels_fixed')   # panels redrawn for v046 (Fig. 2a)


def P(stem, k):
    f = os.path.join(FIXED, stem, f'panel_{k:02d}.png')
    return f if os.path.exists(f) else os.path.join(PAN, stem, f'panel_{k:02d}.png')


def load(src):
    return mpimg.imread(src) if isinstance(src, str) else src


def layout(rows):
    """rows: list of lists of (image or path, letter). Every row is scaled to the full width at equal panel height."""
    rows = [[(load(s), l) for s, l in r] for r in rows]
    heights = []
    for r in rows:
        asp = [im.shape[1] / im.shape[0] for im, _ in r]
        heights.append((W - GAP * (len(r) - 1)) / sum(asp))
    H = sum(heights) + GAP * (len(rows) + 1)
    fig = plt.figure(figsize=(W, H))
    y = H - GAP
    for r, h in zip(rows, heights):
        y -= h
        x = 0.0
        for im, letter in r:
            w = h * im.shape[1] / im.shape[0]
            ax = fig.add_axes([x / W, y / H, w / W, h / H])
            ax.imshow(im, interpolation='lanczos')
            ax.axis('off')
            if letter:
                fig.text(x / W + 0.002, (y + h) / H - 0.002, letter, fontsize=10, fontweight='bold', va='top', ha='left')
            x += w + GAP
        y -= GAP
    return fig


def mouse_panel(dpi=300, style=None):
    """Fig. 3f: near-pair Spearman per layer on held-out whole mouse chromosomes (30 kb, 6 problems)."""
    d = os.environ.get('V046_EVAL', os.path.join(ROOT, 'records/cluster/v034_r6_finetune/eval_test_whole30'))
    series = [('eval_k562_test.tsv', 'K562 network, zero-shot', '#6a3dc9'),
              ('eval_scratch_full_30_test.tsv', 'trained on mouse only', '#1f77b4'),
              ('eval_ft_30_test.tsv', 'K562, fine-tuned on mouse', '#e8702a')]
    fig, ax = plt.subplots(figsize=(2.6, 2.0), dpi=dpi)
    for f, lab, c in series:
        R = list(csv.DictReader(open(os.path.join(d, f)), delimiter='\t'))
        L = sorted({int(r['layer']) for r in R})
        m = [st.mean(float(r['near']) for r in R if int(r['layer']) == k) for k in L]
        ax.plot(L, m, '-o', ms=2.5, lw=1.2, color=c, label=lab)
    R = list(csv.DictReader(open(os.path.join(d, 'eval_admm_early_test.tsv')), delimiter='\t'))
    for k in ('10', '22'):
        v = st.mean(float(r['near']) for r in R if r['admm_iters_used'] == k)
        ax.axhline(v, ls='--', lw=0.8, color='0.4')
        ax.text(10.4, v, f'ADMM {k}', fontsize=6, va='center', color='0.3')
    ax.set_xlabel('layer')
    ax.set_ylabel('Spearman vs ADMM-150 (near pairs)')
    ax.set_title('mouse brain R6, held-out whole chromosomes', fontsize=7)
    ax.set_xlim(0.5, 12)
    ax.set_ylim(0.5, 1.0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=5.5, frameon=False, loc='lower right')
    if style:
        style(fig)
    fig.tight_layout()
    fig.canvas.draw()
    import numpy as np
    im = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=os.path.join(ROOT, 'output/v046_neurips_draft'))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    figs = {
        # 1. Reference pipeline, numerical validation, the ADMM bottleneck
        'fig1': [[(P('v019_fig5_admm_in_tflamingo', 0), 'a')],
                 [(P('pre_lrtc_progression_300kb', i), 'b' if i == 0 else '') for i in (0, 1, 2, 7)],
                 [(P('v001_chr21_comparison_Cell1', 2), 'c'), (P('v001_chr21_comparison_Cell1', 3), 'd')]],
        # 2. The unrolled ADMM architecture and comparison with other surrogates
        'fig2': [[(P('v019_fig1_architecture', 0), 'a'), (P('v019_fig1_architecture', 1), 'b')],
                 [(P('v032_k562_architecture_lineage', 0), 'c')],
                 [(P('v032_k562_architecture_lineage', 1), 'd'), (P('v019_fig2_architecture_comparison', 2), 'e')]],
        # 3. Accuracy vs the numerical method, cost, generalization
        'fig3': [[(P('v019_fig4_admm_benchmark', 2), 'a'), (P('v019_fig4_admm_benchmark', 3), 'b'),
                  (P('v012_cv_curves', 0), 'c')],
                 [(P('v039_k562_training_set_comparison', 0), 'd'), (P('v039_k562_training_set_comparison', 4), 'e'),
                  (mouse_panel(), 'f')]],
        # 4. Biological read-outs: 3D structures, TADs, imaging and bulk Hi-C
        'fig4': [[(P('v035_fig1_structures_best_worst', i), 'a' if i == 0 else '') for i in (0, 1, 2)]
                 + [(P('v035_fig1_structures_best_worst', 9), 'b')],
                 [(P('v035_fig2_shared_tads', 3), 'c'), (P('v035_fig2_shared_tads', 5), 'd'),
                  (P('v035_fig2_shared_tads', 6), 'e')],
                 [(P('v042_fig_storm_chr21', i), 'f' if i == 0 else '') for i in (0, 1, 2, 3)],
                 [(P('v042_fig_storm_chr21', 4), 'g'), (P('v042_fig_storm_chr21', 6), 'h'),
                  (P('v042_fig_storm_chr21', 8), 'i')]],
    }
    for name, rows in figs.items():
        fig = layout(rows)
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(a.out, f'{name}.{ext}'), dpi=300)
        print(name, fig.get_size_inches().round(2))
        plt.close(fig)


if __name__ == '__main__':
    main()
