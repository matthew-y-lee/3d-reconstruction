"""v048: Tensor-FLAMINGO pipeline drawn twice, as published (ADMM at both resolutions) and with the 30 kb ADMM
replaced by the unrolled ADMM network, for Fig. 1a of the v047 Results draft. Same facts as
scripts/v019_fig_admm_pipeline.py (tflamingo_pipeline.sh, FLAMINGO_reconstruct.R, ADMM run metadata, v013/v019 timings
on test chr22 with 2 CPU threads), without that figure's inner panel letters.
    python v048_fig_pipeline_pair.py  ->  output/v048_fig_pipeline_pair.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TEXT, TEXT2 = '#191919', '#555555'
BLUE, ORANGE, GREEN, GRAY, PURPLE = '#257de0', '#f47230', '#00b894', '#8c8c8c', '#6a4ce2'
fig, ax = plt.subplots(figsize=(16, 4.85))
ax.set_xlim(0, 100); ax.set_ylim(0, 76); ax.axis('off')


def box(x, y, w, h, txt, fc='#f4f4f4', ec=GRAY, fs=9.5, lw=1.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=TEXT,
            fontweight='bold' if bold else 'normal', linespacing=1.3)


def arrow(x0, y0, x1, y1, c=GRAY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=12, color=c, lw=1.3))


def lane(y0, title, tcolor, c30):
    """One pipeline: rows at y0 + 12 (300 kb) and y0 (30 kb); c30 = (text, face, edge) of the 30 kb completion."""
    ax.text(2.2, y0 + 25.5, title, fontsize=12.5, color=tcolor, fontweight='bold', va='bottom')
    yt, yb, h = y0 + 12.5, y0, 10
    box(0.5, yb, 11, 22.5, 'scHi-C contacts\n19 K562 cells,\none chromosome', fc='#e3effc', ec=BLUE)
    box(15, yt, 15, h, 'bin at 300 kb\nsparse tensor 19 × n × n')
    box(15, yb, 15, h, 'bin at 30 kb\nsparse tensor 19 × N × N')
    box(34, yt, 22, h, 'ADMM, 150 iterations\n(seconds)', fc='#ececff', ec=PURPLE, lw=1.6)
    box(34, yb, 22, h, c30[0], fc=c30[1], ec=c30[2], lw=2.0, bold=True)
    box(60, yt, 17, h, 'FLAMINGO backbone\n(IF → distance IF^-0.25)', fc='#e0f5ef', ec=GREEN)
    box(60, yb, 17, h, 'FLAMINGO structures\nwithin 300 kb domains', fc='#e0f5ef', ec=GREEN)
    box(81, yb, 18.5, 22.5, 'assemble domains\non the backbone\n→ 30 kb 3D structure\nper cell', fc='#e0f5ef', ec=GREEN, lw=1.6)
    arrow(11.9, yt + 5, 14.6, yt + 5); arrow(11.9, yb + 5, 14.6, yb + 5)
    for y in (yt + 5, yb + 5):
        for xa, xb in [(30.4, 33.6), (56.4, 59.6)]:
            arrow(xa, y, xb, y)
        arrow(77.4, y, 80.6, y)


lane(42, 'Tensor-FLAMINGO (published)', PURPLE,
     ('ADMM, 150 iterations\n1.9 h', '#ececff', PURPLE))
lane(5, 'Tensor-FLAMINGO with the unrolled ADMM network (this work)', ORANGE,
     ('unrolled ADMM network\n9 layers, 3.4 min', '#fff1e8', ORANGE))
ax.text(0.3, 0.2, 'Identical steps in both pipelines; only the 30 kb tensor completion is replaced. '
        'Times: test chr22 (K562, 30 kb), 2 CPU threads.', fontsize=9.5, color=TEXT2)
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v049_restyle import restyle  # noqa: E402
restyle(fig)
out = f'{ROOT}/output/v048_fig_pipeline_pair.png'
fig.savefig(out, dpi=600, bbox_inches='tight')
print('wrote', out)
