"""v019 figure 5: how ADMM (low-rank tensor completion) is used in Tensor-FLAMINGO to build the 300 kb backbone and the
30 kb structure, and how the unrolled network differs from it.
Facts from tflamingo_pipeline.sh, FLAMINGO_reconstruct.R, tFlamingorLite/R/tflamingo.main_func.R, the ADMM run metadata
(meta.json / iter_log.csv) and the v012/v013 results.
Output: output/v019_fig5_admm_in_tflamingo.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TEXT, TEXT2 = '#191919', '#555555'
BLUE, ORANGE, GREEN, GRAY, PURPLE = '#257de0', '#f47230', '#00b894', '#8c8c8c', '#6a4ce2'
fig, ax = plt.subplots(figsize=(16, 10.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')


def box(x, y, w, h, txt, fc='#f4f4f4', ec=GRAY, fs=8.3, lw=1.2, bold=False, ha='center'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1', fc=fc, ec=ec, lw=lw))
    ax.text(x + (w / 2 if ha == 'center' else 1), y + h / 2, txt, ha=ha, va='center', fontsize=fs, color=TEXT,
            fontweight='bold' if bold else 'normal', linespacing=1.35)


def arrow(x0, y0, x1, y1, c=GRAY, ls='-', rad=0.0, lw=1.3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=11, color=c, lw=lw,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}'))


ax.text(0, 99.5, '(a)  Tensor-FLAMINGO: where ADMM is used (tflamingo_pipeline.sh)', fontsize=11.5, va='top', color=TEXT)
# ---- pipeline, two resolution lanes
box(0.5, 70, 11, 16, 'scHi-C contacts\n19 K562 cells\none chromosome\n(raw pairs)', fc='#e3effc', ec=BLUE)
box(15, 79.5, 14, 9, 'bin at 300 kb\n+ linear transform\n(data_preprocess.R)')
box(15, 66.5, 14, 9, 'bin at 30 kb\n+ linear transform\n(data_preprocess.R)')
box(33, 79.5, 14, 9, 'sparse tensor\n19 × 161 × 161\n(chr21, ~1.7 % observed)', fc='#e3effc', ec=BLUE)
box(33, 66.5, 14, 9, 'sparse tensor\n19 × N × N, N≈1600–2700\n(30 kb; very sparse)', fc='#e3effc', ec=BLUE)
box(51, 79.5, 15, 9, 'LRTC by ADMM\n150 iterations\n≈ 0.07 s / iteration', fc='#ececff', ec=PURPLE, lw=1.6)
box(51, 66.5, 15, 9, 'LRTC by ADMM\n150 iterations\n45–130 s / iteration (≈2–5.5 h)', fc='#ececff', ec=PURPLE, lw=1.6)
box(70, 79.5, 13, 9, 'completed 300 kb\ntensor → per-cell\nIF / PD maps')
box(70, 66.5, 13, 9, 'completed 30 kb\ntensor → per-cell\nIF / PD maps')
box(87, 79.5, 12.5, 9, 'FLAMINGO backbone\n1 point per 300 kb\ndomain', fc='#e0f5ef', ec=GREEN)
box(87, 66.5, 12.5, 9, 'divide into 300 kb\ndomains; intra-domain\nstructures (10 × 30 kb)', fc='#e0f5ef', ec=GREEN)
box(70, 54, 29.5, 9, 'assemble: place each domain\'s 30 kb structure\non the backbone and refine (flamingo.assemble_structure)\n→ 30 kb 3D structure per cell', fc='#e0f5ef', ec=GREEN, lw=1.6, fs=8)
for yl in (84, 71):
    for xa, xb in [(29.4, 32.6), (47.4, 50.6), (66.4, 69.6), (83.4, 86.6)]:
        arrow(xa, yl, xb, yl)
arrow(11.9, 80, 14.6, 84); arrow(11.9, 76, 14.6, 71)
arrow(93, 79.2, 93, 76); arrow(93, 66.2, 88, 62.9)
ax.text(51, 92, 'the same ADMM solver runs twice, once per resolution', fontsize=8.5, color=PURPLE)
ax.text(51, 63.7, 'replaced by the unrolled network  ↓', fontsize=8.5, color=ORANGE, fontweight='bold')

# ---- (b) one ADMM iteration
ax.text(0, 51, '(b)  One ADMM iteration of low-rank tensor completion (t-SVT; published code, faithful mode)', fontsize=11.5,
        va='top', color=TEXT)
yb = 33
box(0.5, yb, 17, 12, 'input to the prox step\nP_t = M + Y_t / μ_t on Ω\n       X_t off Ω', fc='#f4f4f4')
box(21, yb, 15, 12, 'FFT across cells\n→ 10 Hermitian slices\neigh: V diag(w) V^H', fc='#f4f4f4')
box(40, yb, 19, 12, 'fixed soft threshold\nd = sign(w)·max(|w| − 1/μ_t, 0)\n(nuclear-norm prox)', fc='#ececff', ec=PURPLE, lw=1.6)
box(63, yb, 15, 12, 'X_{t+1} = inverse FFT\nof V diag(d) V^H', fc='#f4f4f4')
box(82, yb, 17.5, 12, 'dual + penalty update\nY ← Y + μ_t (M − X_{t+1}) on Ω\nμ_{t+1} = min(1.1 μ_t, 10^10)', fc='#ececff', ec=PURPLE, lw=1.6)
for xa, xb in [(17.9, 20.6), (36.4, 39.6), (59.4, 62.6), (78.4, 81.6)]:
    arrow(xa, yb + 6, xb, yb + 6)
ax.plot([90, 90, 9, 9], [32.6, 30, 30, 32.4], color=GRAY, lw=1.2, ls='--')
ax.text(33, 27.6, 'repeat 150 times; threshold 1/μ_t falls from 10^4 (t = 0) to 6.8·10^-3 (t = 149); '
        'μ_0 = 10^-4, ρ = 1.1; no learning, nothing data-specific', fontsize=8.2, color=TEXT2)

# ---- (c) differences
ax.text(0, 23.5, '(c)  ADMM vs the unrolled network (30 kb step only; the cheap 300 kb ADMM is kept)', fontsize=11.5,
        va='top', color=TEXT)
rows = [('', 'ADMM (Tensor-FLAMINGO)', 'unrolled ADMM network (this work)'),
        ('steps', '150 iterations (each: 1 eigendecomposition round)', '9 layers (each: 1 eigendecomposition round)'),
        ('threshold', 'fixed schedule 1/μ_t', 'learned τ_k per layer (1.9–4.1× ADMM\'s in layers 1–5: bigger jumps)'),
        ('spectral rule', 'soft threshold only', 'soft threshold × exp(MLP of eigenvalue, slice frequency, sign)'),
        ('dual update', 'Y ← Y + μ (M − X), μ ← 1.1 μ', 'D ← a_k D + c_k (M − X), (a_k, c_k) fitted to ADMM\'s dual'),
        ('parameters', 'none (μ_0, ρ, iteration count)', '756, trained on chr18–21 to match ADMM iterates X_{t_k}'),
        ('time, chr22 30 kb', '≈ 45 s / iteration × 150 ≈ 1.9 h', '≈ 22 s / layer × 9 ≈ 3.4 min (2 CPU threads)'),
        ('accuracy, test chr22', 'reference (final tensor)', 'near Spearman 0.80, all 0.62, AUROC 0.95 (≈ ADMM stopped at 19 iterations)')]
x0, xc1, xc2 = 1, 15, 50
for i, (a, b, c) in enumerate(rows):
    y = 19.5 - i * 2.55
    if i == 0:
        ax.text(xc1, y, b, fontsize=9, color=PURPLE, fontweight='bold')
        ax.text(xc2, y, c, fontsize=9, color=ORANGE, fontweight='bold')
        continue
    if i % 2:
        ax.add_patch(plt.Rectangle((0.5, y - 1.1), 98.5, 2.4, color='#f7f7f7', zorder=0))
    ax.text(x0, y, a, fontsize=8.5, color=TEXT2, va='center')
    ax.text(xc1, y, b, fontsize=8.5, color=TEXT, va='center')
    ax.text(xc2, y, c, fontsize=8.5, color=TEXT, va='center')
fig.savefig(f'{ROOT}/output/v019_fig5_admm_in_tflamingo.png', dpi=150, bbox_inches='tight')
print('wrote output/v019_fig5_admm_in_tflamingo.png')
