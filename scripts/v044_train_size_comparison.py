"""v044: does training the K562 30 kb global network on more chromosomes help?

Compares three runs of the same method (v008_global_multichrom.py: 10 layers, targets ADMM t = 2,5,10,14,19,25,32,40,
50 and the final tensor; 60 steps, 256 rows, hidden 16, lr 0.03), identical except for the training chromosomes:
  3 chromosomes   chr18, chr19, chr21                  (local run, v008)
  4 chromosomes   chr17, chr18, chr19, chr21           (Insomnia, v009_train_v008_insomnia.sh)
  20 chromosomes  chr1-chr19, chr21                    (Insomnia, v009_train_v008_full_insomnia.sh, job 14279520)
All three: val chr20 (chooses K*), test chr22 (19 cells), scored against each chromosome's final 150-iteration ADMM
tensor on unobserved pairs. Baseline: ADMM on chr22 stopped after the same number of eigendecomposition rounds.
AUROC is not compared: the 3- and 4-chromosome runs predate it (their histories hold near, all, agree1 only).

Inputs: history.json of each run (copied from the cluster), default folder $TFL_EXT/figures_review_2026-12-07/inputs.
Outputs: output/v044_train_size_comparison.png, output/v044_train_size_comparison.tsv
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.environ.get('TFL_EXT', 'data')
BLUE, AQUA, ORANGE, PURPLE = '#257de0', '#1baf9c', '#f47230', '#8a5cd6'   # validated categorical order (light)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'

p = argparse.ArgumentParser()
p.add_argument('--inputs', default=f'{E}/figures_review_2026-12-07/inputs')
p.add_argument('--out', default=f'{ROOT}/output')
a = p.parse_args()

RUNS = [  # label, file, color (fixed: entity -> color; ADMM stays orange as in v025)
    ('20 chromosomes', 'v009_full_history.json', BLUE),
    ('4 chromosomes', 'v009_4chrom_history.json', AQUA),
    ('3 chromosomes', 'v008_local_3chrom_history.json', PURPLE),
]
H = {lab: json.load(open(f'{a.inputs}/{f}')) for lab, f, _ in RUNS}
for lab, h in H.items():
    assert h['split']['val'] == 'chr20' and h['split']['test'] == 'chr22', lab
VAL, TEST = 'chr20', 'chr22'
nL = len(H['20 chromosomes']['layers']); ks = np.arange(1, nL + 1)
admm = {int(e): v for e, v in H['20 chromosomes']['admm_test'].items()}
ae = sorted(admm)


def curve(h, key, m):
    return np.array([L[key][m] for L in h['layers']])


def kstar(h):
    return h.get('K_star') or int(np.argmax(curve(h, f'val_{VAL}', 0))) + 1


def style(ax, title):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_title(title, loc='left', fontsize=11, color=INK, pad=8)


plt.rcParams.update({'font.family': 'DejaVu Sans'})
fig, axs = plt.subplots(2, 3, figsize=(17, 9.6))
fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.08, wspace=0.24, hspace=0.42)


def layer_panel(ax, key, m, title, with_admm):
    style(ax, title)
    ends = []
    for lab, _, col in RUNS:
        y = curve(H[lab], key, m)
        ax.plot(ks, y, color=col, lw=2, marker='o', ms=5, mec='white', mew=1, label=lab, zorder=3)
        ends.append((y[-1], lab, col))
    if with_admm:
        ax.plot(ae, [admm[e][m] for e in ae], color=ORANGE, lw=2, ls='--', marker='s', ms=5, mec='white', mew=1,
                label='ADMM stopped early (chr22)', zorder=2)
        ax.annotate(f'ADMM, 22 it.\n{admm[22][m]:.3f}', (22, admm[22][m]), textcoords='offset points',
                    xytext=(0, -38), ha='center', fontsize=8.5, color=INK2)
    # direct labels at the right end of the network curves, nudged apart
    ends.sort(); ys = [e[0] for e in ends]
    rng_ = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.055
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + rng_)
    for (y0, lab, col), yl in zip(ends, ys):
        ax.annotate(f'{lab.split()[0]} chr  {y0:.3f}', (nL, y0), xytext=(nL + 0.35, yl), textcoords='data',
                    fontsize=8.5, color=INK, va='center',
                    arrowprops=dict(arrowstyle='-', color=col, lw=1) if abs(yl - y0) > 1e-9 else None)
    ax.set_xlabel('eigendecomposition rounds (network layers or ADMM iterations)', fontsize=9, color=INK2)
    ax.set_xticks([1, 3, 5, 7, 9, 10, 14, 19, 22] if with_admm else ks)
    ax.set_xlim(0.5, 25.5 if with_admm else nL + 3.2)


layer_panel(axs[0, 0], f'test_{TEST}', 0, f'A  Test ({TEST}): Spearman, near pairs (|i−j| < 128)', True)
layer_panel(axs[0, 1], f'test_{TEST}', 1, f'B  Test ({TEST}): Spearman, all pairs', True)
layer_panel(axs[0, 2], f'val_{VAL}', 0, f'C  Validation ({VAL}): Spearman, near pairs', False)
axs[0, 0].legend(loc='lower right', fontsize=8.5, frameon=False)

# D: per-cell test scores at K*, paired across the three runs (same 19 cells)
ax = axs[1, 0]; style(ax, f'D  Test ({TEST}) per cell at K*, near pairs (19 cells)')
pc = {lab: np.array([c[0] for c in H[lab]['layers'][kstar(H[lab]) - 1]['per_cell'][TEST]]) for lab, _, _ in RUNS}
order = ['3 chromosomes', '4 chromosomes', '20 chromosomes']; xs = np.arange(3)
for i in range(len(pc[order[0]])):
    ax.plot(xs, [pc[o][i] for o in order], color='#c4c4c4', lw=0.9, zorder=1)
for x, o in zip(xs, order):
    col = dict((l, c) for l, _, c in RUNS)[o]
    ax.scatter(np.full(len(pc[o]), x), pc[o], s=22, color=col, edgecolor='white', lw=0.6, zorder=2)
    ax.plot([x - 0.18, x + 0.18], [np.median(pc[o])] * 2, color=INK, lw=2, zorder=3)
    ax.annotate(f'median {np.median(pc[o]):.3f}', (x, pc[o].min()), xytext=(0, -16), textcoords='offset points',
                ha='center', fontsize=8.5, color=INK2)
ax.axhline(admm[22][0], color=ORANGE, ls='--', lw=1.5)
ax.annotate(f'ADMM 22 it. (mean {admm[22][0]:.3f})', (2.45, admm[22][0]), xytext=(0, 4), textcoords='offset points',
            ha='right', fontsize=8.5, color=INK2)
ax.set_xticks(xs, [o.replace(' chromosomes', ' chr') for o in order], fontsize=9.5)
ax.set_xlim(-0.5, 2.5); ax.set_ylim(pc[order[0]].min() - 0.06, max(max(v.max() for v in pc.values()), admm[22][0]) + 0.02)
tests = {}
for o in ('3 chromosomes', '4 chromosomes'):
    tests[o] = wilcoxon(pc['20 chromosomes'], pc[o])
better = {o: int((pc['20 chromosomes'] > pc[o]).sum()) for o in tests}
ax.text(0.0, -0.17, '20 vs 4 chr: 20 better in {}/19 cells, Wilcoxon p = {:.2g}   ·   20 vs 3 chr: {}/19, p = {:.2g}'.format(
    better['4 chromosomes'], tests['4 chromosomes'].pvalue, better['3 chromosomes'], tests['3 chromosomes'].pvalue),
    transform=ax.transAxes, fontsize=8.5, color=INK2)

# E: train / val / test at K*, near pairs
ax = axs[1, 1]; style(ax, 'E  Train vs held-out at K*, near pairs')
groups = ['train (mean of\ntraining chroms)', f'val ({VAL})', f'test ({TEST})']
w = 0.24
rows = []
for j, (lab, _, col) in enumerate(RUNS[::-1]):
    h = H[lab]; L = h['layers'][kstar(h) - 1]
    trk = [k for k in L if k.startswith('train_')]
    v = [np.mean([L[k][0] for k in trk]), L[f'val_{VAL}'][0], L[f'test_{TEST}'][0]]
    x = np.arange(3) + (j - 1) * w
    ax.bar(x, v, width=w - 0.03, color=col, label=lab, zorder=2)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 0.006, f'{vi:.3f}', ha='center', fontsize=7.5, color=INK, rotation=90, va='bottom')
    rows.append((lab, len(trk), kstar(h), v))
ax.set_xticks(np.arange(3), groups, fontsize=9)
ax.set_ylim(0.6, 1.0); ax.legend(loc='upper right', fontsize=8.5, frameon=False, ncol=3, bbox_to_anchor=(1, 1.02))
ax.set_ylabel('Spearman (axis starts at 0.6)', fontsize=9, color=INK2)

# F: test score vs training cost
ax = axs[1, 2]; style(ax, f'F  Test ({TEST}) near pairs at K* vs training size')
for lab, _, col in RUNS:
    h = H[lab]; L = h['layers'][kstar(h) - 1]
    n = len([k for k in L if k.startswith('train_')])
    ax.scatter(n, L[f'test_{TEST}'][0], s=90, color=col, edgecolor='white', lw=1.5, zorder=3)
    right = n >= 10
    ax.annotate(f'{lab}\nK* = {kstar(h)},  {L[f"test_{TEST}"][0]:.3f}', (n, L[f'test_{TEST}'][0]),
                xytext=(-10 if right else 10, -6), textcoords='offset points', ha='right' if right else 'left',
                va='top', fontsize=8.5, color=INK)
ax.axhline(admm[22][0], color=ORANGE, ls='--', lw=1.5); ax.axhline(admm[10][0], color=ORANGE, ls=':', lw=1.5)
ax.text(24.5, admm[22][0] + 0.004, 'ADMM 22 it.', ha='right', fontsize=8.5, color=INK2)
ax.text(24.5, admm[10][0] + 0.004, 'ADMM 10 it. (same cost as the network)', ha='right', fontsize=8.5, color=INK2)
ax.set_xscale('log'); ax.set_xticks([3, 4, 10, 20], ['3', '4', '10', '20']); ax.minorticks_off()
ax.set_xlim(2.4, 26); ax.set_ylim(0.5, 0.9)
ax.set_xlabel('number of training chromosomes (log scale)', fontsize=9, color=INK2)

full4 = rows
fig.suptitle('K562 30 kb global network: trained on 3, 4 or 20 chromosomes  ·  same method, val chr20, test chr22',
             x=0.05, ha='left', fontsize=14, color=INK, y=0.975)
fig.text(0.05, 0.925, 'Scores vs each chromosome\'s final 150-iteration ADMM tensor, unobserved pairs, mean over 19 cells '
         '(D: per cell). K* chosen on chr20. More training chromosomes did not raise the chr22 test score.',
         fontsize=10, color=INK2)
os.makedirs(a.out, exist_ok=True)
png = f'{a.out}/v044_train_size_comparison.png'
fig.savefig(png, dpi=150); print('wrote', png)

with open(f'{a.out}/v044_train_size_comparison.tsv', 'w') as fh:
    fh.write('model\tn_train_chroms\tK_star\tsplit\tchrom\tlayer\tspearman_near\tspearman_all\n')
    for lab, _, _ in RUNS:
        h = H[lab]; n = len([k for k in h['layers'][0] if k.startswith('train_')])
        for L in h['layers']:
            for key in [f'val_{VAL}', f'test_{TEST}']:
                sp, ch = key.split('_')
                fh.write(f'{lab}\t{n}\t{kstar(h)}\t{sp}\t{ch}\t{L["layer"]}\t{L[key][0]:.4f}\t{L[key][1]:.4f}\n')
            trk = [k for k in L if k.startswith('train_')]
            fh.write(f'{lab}\t{n}\t{kstar(h)}\ttrain_mean\t{len(trk)} chroms\t{L["layer"]}\t'
                     f'{np.mean([L[k][0] for k in trk]):.4f}\t{np.mean([L[k][1] for k in trk]):.4f}\n')
    for e in ae:
        fh.write(f'ADMM stopped early\t0\t\ttest\t{TEST}\t{e}\t{admm[e][0]:.4f}\t{admm[e][1]:.4f}\n')
print('wrote', f'{a.out}/v044_train_size_comparison.tsv')
for lab, o in tests.items():
    print(f'20 vs {lab}: 20 better in {better[lab]}/19, Wilcoxon p={o.pvalue:.3g}')
