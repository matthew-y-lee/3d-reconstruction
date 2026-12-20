"""v019 figure 1: the best unrolled-ADMM architecture (v012 final model, chr18-21, 9 layers; output/v012_global_model.pt).

(a) diagram: whole network, and one layer k in detail (learned parts in orange)
(b) learned soft threshold tau_k vs ADMM's threshold at the layer's target iteration t_k
(c) test chr22 per layer vs ADMM given the same number of eigendecomposition rounds
Output: output/v019_fig1_architecture.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
E = os.environ.get('TFL_EXT', 'data')
pkg = torch.load(f'{ROOT}/output/v012_global_model.pt', weights_only=False)
L = pkg['metrics_per_layer']
K = pkg['layers_to_use']
adm = json.load(open(f'{E}/v012_cv/val_chr18/history.json'))['admm_test']   # chr22, ADMM after n iterations

TEXT, TEXT2, GRID = '#191919', '#555555', '#eeeeee'
BLUE, ORANGE, GREEN, GRAY, PURPLE = '#257de0', '#f47230', '#00b894', '#8c8c8c', '#6a4ce2'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.labelcolor': TEXT})

fig = plt.figure(figsize=(16, 8.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.25, 1], height_ratios=[1, 1], wspace=0.28, hspace=0.42)
ax = fig.add_subplot(gs[:, :2]); ax.set_xlim(0, 100); ax.set_ylim(-5, 100); ax.axis('off')


def box(x, y, w, h, txt, fc='#f4f4f4', ec=GRAY, fs=8.5, lw=1.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=TEXT,
            fontweight='bold' if bold else 'normal', linespacing=1.35)


def arrow(x0, y0, x1, y1, c=GRAY, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}'))


ax.text(0, 99, '(a)  Unrolled ADMM network (deep-unfolded t-SVT), final model: train chr18–21, 9 layers',
        fontsize=11, color=TEXT, va='top')
# ---- row 1: whole network
y1 = 80
box(0.5, y1, 13, 10, 'input tensor M\n19 cells × N × N\n30 kb bins\n(observed set Ω)', fc='#e3effc', ec=BLUE)
xs = [17.5, 27.5, 37.5]
for i, x in enumerate(xs):
    box(x, y1 + 1.5, 7.5, 7, f'layer {i + 1}', fc='#fff1e8', ec=ORANGE, bold=True)
ax.text(49.3, y1 + 5, '· · ·', fontsize=14, ha='center', va='center', color=TEXT2)
box(54, y1 + 1.5, 7.5, 7, f'layer {K}', fc='#fff1e8', ec=ORANGE, bold=True)
box(65.5, y1, 13, 10, 'output X_K\n(no projection:\nentries on Ω are\nnot reset to M)', fc='#f4f4f4')
box(82.5, y1, 17, 10, 'completed 30 kb tensor\n→ per-cell IF / PD maps\n→ FLAMINGO intra-\ndomain structures', fc='#e0f5ef', ec=GREEN)
for xa, xb in [(14.5, 17.2), (25.3, 27.2), (35.3, 37.2), (45.3, 47.0), (51.5, 53.7), (61.8, 65.2), (79, 82.2)]:
    arrow(xa, y1 + 5, xb, y1 + 5)
ax.text(24, y1 - 2.6, 'state passed between layers: estimate X_k (I × N × N) and scaled dual D_k (on Ω only); X_0 = 0, D_0 = 0',
        fontsize=8, color=TEXT2)
# zoom lines from layer k
ax.plot([27.5, 3], [y1 + 1.2, 66], color='#dddddd', lw=1, ls='--')
ax.plot([35, 97], [y1 + 1.2, 66], color='#dddddd', lw=1, ls='--')
# ---- row 2: one layer in detail
ax.add_patch(FancyBboxPatch((1.5, 13), 96.5, 52, boxstyle='round,pad=0.4,rounding_size=2', fc='white', ec='#cccccc', lw=1))
ax.text(3, 63, 'layer k (one global step; exact ADMM structure, learned spectral rule)', fontsize=9.5, color=TEXT, va='top')
yy = 44
box(3, yy, 14, 12, 'P_k = M + D_k on Ω\n       X_k elsewhere', fc='#f4f4f4')
box(21, yy, 13, 12, 'FFT across\nthe 19 cells;\nslices 0, 2–10\n(1, 18 set to 0,\nas published)', fc='#f4f4f4')
box(38, yy, 15, 12, 'Hermitian eigh\nper slice\nH = V diag(w) V^H\n(N × N, global)', fc='#f4f4f4')
box(57, yy, 19, 12, 'learned shrinkage\nd = sign(w)·relu(|w| − τ_k)\n      · exp(g_k(·))', fc='#fff1e8', ec=ORANGE, lw=1.6)
box(80, yy, 16.5, 12, 'X_{k+1} =\ninverse FFT of\nV diag(d) V^H', fc='#f4f4f4')
for xa, xb in [(17.4, 20.6), (34.4, 37.6), (53.4, 56.6), (76.4, 79.6)]:
    arrow(xa, yy + 6, xb, yy + 6)
box(48, 19, 29.5, 10, 'fitted dual update (on Ω)\nD_{k+1} = a_k D_k + c_k (M − X_{k+1})', fc='#fff1e8', ec=ORANGE, lw=1.6, fs=8)
arrow(86, yy - 0.5, 77.6, 25, rad=-0.25)
ax.plot([63, 63, 6, 6], [18.4, 15.6, 15.6, 30], color=GRAY, lw=1.3, ls='--')
arrow(6, 30, 6, yy - 0.6, ls='--')
ax.text(46.5, 13.4, 'to layer k+1 (D_{k+1}, X_{k+1})', fontsize=8, color=TEXT2)
# MLP inset
mx = 24
box(mx, 18.5, 20, 21, '', fc='white', ec=ORANGE, lw=1)
ax.text(mx + 10, 37.6, 'g_k: MLP 3 → 16 (tanh) → 1', fontsize=7.5, ha='center', color=TEXT)
inp = ['log(|w| / τ_k)', 'slice frequency', 'sign(w)']
for i, t in enumerate(inp):
    yi = 33 - i * 5
    ax.text(mx + 0.8, yi, t, fontsize=6.8, color=TEXT2, va='center')
    for j in range(5):
        ax.plot([mx + 9.6, mx + 14.5], [yi, 22.5 + j * 2.8], color='#f7c6ab', lw=0.6)
for j in range(5):
    ax.plot([mx + 14.5, mx + 18], [22.5 + j * 2.8, 28.1], color='#f7c6ab', lw=0.6)
    ax.add_patch(plt.Circle((mx + 14.5, 22.5 + j * 2.8), 0.55, color=ORANGE))
ax.add_patch(plt.Circle((mx + 18, 28.1), 0.7, color=ORANGE))
ax.text(mx + 14.5, 20, '16 hidden (5 drawn)', fontsize=6.5, ha='center', color=TEXT2)
ax.annotate('', xy=(60, yy - 0.3), xytext=(mx + 20.3, 32), arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1, ls=':'))
# training / size notes
notes = ('Training (greedy, one layer at a time): layer k is fitted to ADMM iterate X_{t_k},  t_k = '
         + ', '.join(str(t) for t in pkg['targets'][:K]) + '\n'
         '60 Adam steps, lr 0.03, 256 random rows per step; band-balanced smooth-L1 (β 0.5) on slog(x) = sign·log(1+|x|);'
         ' no gradient through eigh.\n'
         'τ_k starts at ADMM\'s threshold 1/(μ0·ρ^t_k); g_k starts at 0 (layer k starts as a plain ADMM step).'
         ' (a_k, c_k): least squares to ADMM\'s dual Y/μ.\n'
         f'Learned: per layer τ_k + 81 MLP weights = 82;  {K} layers = {82 * K} + {2 * K} dual coefficients = '
         f'{84 * K} parameters.   K = {K} chosen by 4-fold chromosome CV.')
ax.text(2, 10, notes, fontsize=7.8, color=TEXT2, va='top', linespacing=1.55)
ax.text(2, -3, 'orange = learned / fitted;  grey = fixed, identical to the published ADMM step', fontsize=7.8, color=ORANGE)

# ---- (b) tau
ab = fig.add_subplot(gs[0, 2])
k = np.arange(1, K + 1)
ab.semilogy(k, [L[i]['tau_admm'] for i in range(K)], 'o--', color=GRAY, lw=1.6, ms=5, mec='white', label='ADMM threshold at t_k')
ab.semilogy(k, [L[i]['tau'] for i in range(K)], 'o-', color=ORANGE, lw=2, ms=6, mec='white', label='learned τ_k')
ab.set_xticks(k); ab.set_xticklabels([f'{i}\n({pkg["targets"][i - 1]})' for i in k], fontsize=7.5)
ab.set_xlabel('layer k  (target ADMM iteration t_k)')
ab.set_ylabel('soft threshold on eigenvalues')
ab.set_title('(b) learned thresholds vs ADMM', loc='left', fontsize=10)
ab.legend(frameon=False, fontsize=8)
# ---- (c) per-layer test chr22 vs ADMM, same eigendecompositions
ac = fig.add_subplot(gs[1, 2])
net = np.array([L[i]['test_chr22'] for i in range(len(L))])
an = sorted((int(n), v) for n, v in adm.items())
ac.plot(np.arange(1, len(L) + 1), net[:, 0], 'o-', color=BLUE, lw=2, ms=5, mec='white', label='network, near-pair Spearman')
ac.plot(np.arange(1, len(L) + 1), net[:, 3], 's-', color=PURPLE, lw=2, ms=5, mec='white', label='network, AUROC (final ≥ 1)')
ac.plot([n for n, _ in an], [v[0] for _, v in an], 'o:', color=BLUE, lw=1.5, ms=4, label='ADMM, same number of iterations')
ac.plot([n for n, _ in an], [v[3] for _, v in an], 's:', color=PURPLE, lw=1.5, ms=4, label='ADMM, AUROC')
ac.axvline(K, color='#bbbbbb', lw=1)
ac.text(K + 0.2, 0.975, f'K = {K}', fontsize=8, color=TEXT2)
ac.set_xlim(0.5, 22.5); ac.set_ylim(0.2, 1.0)
ac.set_xlabel('eigendecomposition rounds (network layers / ADMM iterations)')
ac.set_ylabel('test chr22, vs final ADMM (unobserved)')
ac.set_title('(c) test chr22: per layer vs ADMM, equal compute', loc='left', fontsize=10)
ac.legend(frameon=False, fontsize=7.2, loc='lower right')
for a in (ab, ac):
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
fig.savefig(f'{ROOT}/output/v019_fig1_architecture.png', dpi=150, bbox_inches='tight')
print('wrote output/v019_fig1_architecture.png')
