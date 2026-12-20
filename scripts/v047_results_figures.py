"""v047: main figures for the redrafted Results (four sections, one figure each, panels in the order the text cites
them). Same panels and layout code as scripts/v046_main_figures.py (imported), regrouped:
  Fig. 1  comparable to Tensor-FLAMINGO: pipeline, architecture, learned thresholds, test chr22 vs ADMM, time, CV
  Fig. 2  better than other architectures: 300 kb surrogates, 30 kb windowed transformer, train vs val loss
  Fig. 3  transfer: 3 / 4 / 20 training chromosomes (mean, per cell), mouse brain R6
  Fig. 4  biological read-outs (as v046 Fig. 4)
Panels redrawn at 600 dpi (v043_panel_export.py with V043_DPI=600) are taken from <out>/panels_hires when present;
the v035 panels (Fig. 4a-e) need the external drive and stay at their 200 dpi export. Figures are written as 600 dpi
JPEG (quality 95), PNG and PDF.
    V046_EVAL=<records/cluster/v034_r6_finetune/eval_test_whole30> python v047_results_figures.py [--out DIR]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
from v049_restyle import restyle  # noqa: E402
from v046_main_figures import P as P_v046, ROOT, layout, mouse_panel  # noqa: E402

HIRES = os.path.join(ROOT, 'output/v047_results_draft/panels_hires')
DPI = 600


def cv_key(width_px, dpi=DPI):
    """Key for Fig. 1f (v012 CV curves): fold colours = validation chromosome; solid / dotted / dashed."""
    import numpy as np
    from matplotlib.lines import Line2D
    col = {'chr18': '#257de0', 'chr19': '#6a4ce2', 'chr20': '#f47230', 'chr21': '#00b894'}
    h = [Line2D([], [], color=c, lw=2, marker='o', ms=4, mec='white', label=f'Fold validated on {v}')
         for v, c in col.items()]
    h += [Line2D([], [], color='black', lw=1.5, ls='-', marker='o', ms=4, mec='white', label='Validation chromosome'),
          Line2D([], [], color='black', lw=1.5, ls=':', label='Training chromosomes'),
          Line2D([], [], color='black', lw=2, ls='--', label='Test chr22, mean of folds')]
    w = width_px / dpi
    fig = plt.figure(figsize=(w, 0.62), dpi=dpi)
    fig.legend(handles=h, loc='center', ncol=3, frameon=False, handlelength=2.6, columnspacing=1.2,
               labelcolor='black', prop=dict(family='DejaVu Sans', size=7))
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, transparent=True, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    return np.asarray(Image.open(buf).convert('RGBA')).copy()


def with_key(panel, key, gap=0.04):
    """panel image with its figure-level legend (exporter overlay) underneath, scaled to the panel's width."""
    import matplotlib.image as mpimg
    import numpy as np
    from PIL import Image
    A = (mpimg.imread(panel) * 255).astype(np.uint8)
    K = Image.fromarray(key) if not isinstance(key, str) else Image.open(key).convert('RGBA')
    if K.width > A.shape[1]:
        K = K.resize((A.shape[1], round(K.height * A.shape[1] / K.width)), Image.LANCZOS)
    K = np.asarray(K)
    out = np.zeros((A.shape[0] + int(gap * A.shape[0]) + K.shape[0], A.shape[1], 4), np.uint8)
    out[:A.shape[0]] = A
    x0 = (A.shape[1] - K.shape[1]) // 2
    out[-K.shape[0]:, x0:x0 + K.shape[1]] = K
    return out


def ep_panel(dpi=DPI):
    """Fig. 4f: one promoter-enhancer pair (PLXNB2, v035_fig3_ep_contacts panels 15-18: Cell 1 / Cell 12, ADMM-150 and
    network structures) with its row heading from the v035 figure."""
    import io
    import numpy as np
    import matplotlib.image as mpimg
    from PIL import Image
    ims = [mpimg.imread(P('v035_fig3_ep_contacts', k)) for k in (15, 16, 17, 18)]
    h = max(im.shape[0] for im in ims)
    ws = [im.shape[1] * h / im.shape[0] for im in ims]
    W_in = 4.2
    H_in = W_in * h / sum(ws) * 1.22
    with plt.rc_context({'font.family': 'DejaVu Sans'}):
        fig = plt.figure(figsize=(W_in, H_in), dpi=dpi)
        fig.text(0.5, 0.985, 'PLXNB2 promoter – strong enhancer (240 kb):\ncontact in both structures in 6/19 cells (per-pair p = 0.005)',
                 ha='center', va='top', fontsize=7.5, color='black')
        x = 0.0
        for im, w in zip(ims, ws):
            ax = fig.add_axes([x / sum(ws), 0.0, w / sum(ws), 1 / 1.22])
            ax.imshow(im, interpolation='lanczos'); ax.axis('off')
            x += w
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, transparent=True)
        plt.close(fig)
    return np.asarray(Image.open(buf).convert('RGBA')).copy()


def mouse_panel_sans():
    """v046 mouse panel (Fig. 3c) in the panels' sans-serif font, v049 style."""
    with plt.rc_context({'font.family': 'DejaVu Sans'}):
        return mouse_panel(DPI, restyle)


def pad_left(f, frac):
    """image with a transparent margin on the left (room for the panel letter)."""
    import matplotlib.image as mpimg
    import numpy as np
    A = mpimg.imread(f)
    if A.shape[2] == 3:
        A = np.concatenate([A, np.ones(A.shape[:2] + (1,), A.dtype)], 2)
    return np.concatenate([np.zeros((A.shape[0], int(frac * A.shape[1]), 4), A.dtype), A], 1)


def pad_sides(A, aspect):
    """centre an RGBA array in transparent margins so that width / height = aspect."""
    import numpy as np
    w = int(round(A.shape[0] * aspect))
    if w <= A.shape[1]:
        return A
    out = np.zeros((A.shape[0], w, A.shape[2]), A.dtype)
    x0 = (w - A.shape[1]) // 2
    out[:, x0:x0 + A.shape[1]] = A
    return out


def mpimg_width(f):
    from PIL import Image
    return Image.open(f).width


def P(stem, k):
    f = os.path.join(HIRES, stem, f'panel_{k:02d}.png')
    return f if os.path.exists(f) else P_v046(stem, k)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=os.path.join(ROOT, 'output/v047_results_draft'))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    figs = {
        # Fig. 1a: both pipelines (published, and with the unrolled network), scripts/v048_fig_pipeline_pair.py
        'fig1': [[(os.path.join(ROOT, 'output/v048_fig_pipeline_pair.png'), 'a')],
                 [(P('v019_fig1_architecture', 0), 'b'), (P('v019_fig1_architecture', 1), 'c')],
                 [(P('v019_fig4_admm_benchmark', 2), 'd'), (P('v019_fig4_admm_benchmark', 3), 'e'),
                  (with_key(P('v012_cv_curves', 0), cv_key(mpimg_width(P('v012_cv_curves', 0)))), 'f')]],
        'fig2': [[(P('v032_k562_architecture_lineage', 0), 'a')],
                 [(P('v032_k562_architecture_lineage', 1), 'b'), (P('v019_fig2_architecture_comparison', 2), 'c')]],
        'fig3': [[(P('v039_k562_training_set_comparison', 0), 'a'), (P('v039_k562_training_set_comparison', 4), 'b'),
                  (mouse_panel_sans(), 'c')]],
        # Fig. 4: 3D structures (v035_fig1), Cell 1 map with shared TADs (v035_fig2), STORM medians (v042), structures
        # coloured by shared TAD (v035_fig2), bulk Hi-C accuracy on observed pairs (v042)
        'fig4': [[(pad_left(P('v035_fig1_structures_best_worst', 0), 0.12), 'a')]
                 + [(P('v035_fig1_structures_best_worst', i), '') for i in (1, 2)],
                 [(P('v035_fig2_shared_tads', 2), 'b')]
                 + [(P('v042_fig_storm_chr21', i), 'c' if i == 0 else '') for i in (0, 1, 2, 3)],
                 [(P('v035_fig2_shared_tads', 0), 'd'), (P('v035_fig2_shared_tads', 1), ''), (P('v042_fig_storm_chr21', 7), 'e')]],
    }
    for name, rows in figs.items():
        fig = layout(rows)
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(a.out, f'{name}.{ext}'), dpi=DPI)
        fig.savefig(os.path.join(a.out, f'{name}.jpg'), dpi=DPI, pil_kwargs=dict(quality=95, subsampling=0))
        print(name, fig.get_size_inches().round(2))
        plt.close(fig)


if __name__ == '__main__':
    main()
