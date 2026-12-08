"""v025: figures for the full-dataset K562 global network (v009_train_v008_full_insomnia.sh, cluster job 14279520):
train chr1-19 + chr21, val chr20 (chooses K*), test chr22, 30 kb, 10 layers.

Inputs (copied from the cluster): out/v009_v008_full/history.json, optionally the 4-chromosome run
out/v009_v008_multichrom/history.json (train chr17+18+19+21) for comparison, and the per-cell table
out/v009_v008_full_tables/v008_multichrom_per_cell.tsv (written when the job ends).
Works on a partial history (training still running: no test or ADMM rows yet).

Metrics (v008 Chrom.metrics, per cell then mean over cells; all against each chromosome's final 150-iteration ADMM):
  near   Spearman on unobserved pairs with |i-j| < 128 bins (slog scale)
  all    Spearman on unobserved random pairs over the whole chromosome
  agree1 fraction of random pairs where (X >= 1) agrees with (final ADMM >= 1)
  AUROC  near / all: score = network output, positive = final ADMM >= 1, unobserved pairs
Outputs: output/v025_k562_full_{training,per_chrom,layers}.png, output/v025_k562_full_{per_layer,summary}.tsv
Usage: python v025_plot_full_training.py <full history.json> [--four <history.json>] [--per_cell <tsv>] [--out <dir>]
"""
import argparse
import csv
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

BLUE, AQUA, ORANGE, PURPLE = '#257de0', '#1baf9c', '#f47230', '#8a5cd6'   # validated categorical order (light mode)
INK, INK2, GRID, BAND = '#191919', '#666666', '#e6e6e6', '#cfe3fa'
M = ['near', 'all', 'agree1', 'auroc_near', 'auroc_all']
MLAB = {'near': 'Spearman, near pairs (|i−j| < 128)', 'all': 'Spearman, all pairs',
        'agree1': 'agreement on X ≥ 1', 'auroc_near': 'AUROC, near pairs', 'auroc_all': 'AUROC, all pairs'}

p = argparse.ArgumentParser()
p.add_argument('history')
p.add_argument('--four', default='')
p.add_argument('--per_cell', default='')
p.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output'))
a = p.parse_args()

H = json.load(open(a.history))
F = json.load(open(a.four)) if a.four and os.path.exists(a.four) else None
L = H['layers']; nL = len(L); ks = np.arange(1, nL + 1)
cnum = lambda c: int(re.sub(r'\D', '', c) or 0)
train = sorted([k[6:] for k in L[0] if k.startswith('train_')], key=cnum)
val = H['split']['val']; test = H['split']['test']
has_test = f'test_{test}' in L[0]
Kstar = H.get('K_star') or int(np.argmax([x[f'val_{val}'][0] for x in L])) + 1
kstar_final = 'K_star' in H
admm = {int(e): v for e, v in H.get('admm_test', {}).items()}

tr = np.array([[x[f'train_{c}'] for c in train] for x in L])        # (layers, chroms, 5)
va = np.array([x[f'val_{val}'] for x in L])                           # (layers, 5)
te = np.array([x[f'test_{test}'] for x in L]) if has_test else None


def style(ax, title=None):
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(colors=INK2, labelsize=8)
    if title:
        ax.set_title(title, color=INK, fontsize=9.5, loc='left')


def kline(ax):
    ax.axvline(Kstar, color='#bdbdbd', lw=1, zorder=0)


# ---------------- figure 1: loss + per-layer metrics ----------------
fig, axs = plt.subplots(2, 3, figsize=(15, 8.2), dpi=150)
ax = axs[0, 0]
g0 = 0
for x in L:
    s = np.array(x['loss_steps']); n = len(s); gx = np.arange(g0 + 1, g0 + n + 1)
    ax.plot(gx, s, color='#9dc8f7', lw=1, label='train loss, every step' if g0 == 0 else None)
    w = 5; sm = np.convolve(s, np.ones(w) / w, mode='valid')
    ax.plot(gx[w - 1:], sm, color=BLUE, lw=2, label='train loss, 5-step mean' if g0 == 0 else None)
    v = np.array(x.get('val_loss_steps') or [])
    if v.size:
        ax.plot(g0 + v[:, 0], v[:, 1], 'o', color=AQUA, ms=5, mec='white', mew=1,
                label=f'val loss ({val})' if not any(l.get_label().startswith('val') for l in ax.lines) else None)
    ax.axvline(g0 + 0.5, color=GRID, lw=0.8)
    ax.text(g0 + n / 2, 1.0, f'L{x["layer"]}', transform=ax.get_xaxis_transform(), ha='center', va='bottom',
            fontsize=7, color=INK2)
    g0 += n
ax.set_xlabel('training step (layers trained one after another, 60 steps each)', color=INK2, fontsize=8)
ax.set_ylabel('band-weighted smooth-L1 loss vs ADMM iterate', color=INK2, fontsize=8)
style(ax); ax.set_title('Training loss per layer', color=INK, fontsize=9.5, loc='left', pad=14)
ax.legend(frameon=False, fontsize=7, loc='upper right')

for ax, mi in zip([axs[0, 1], axs[0, 2], axs[1, 0], axs[1, 1], axs[1, 2]], [0, 1, 3, 4, 2]):
    lo, hi = tr[:, :, mi].min(1), tr[:, :, mi].max(1)
    ax.fill_between(ks, lo, hi, color=BAND, lw=0, label=f'train, range over {len(train)} chromosomes')
    ax.plot(ks, tr[:, :, mi].mean(1), color=BLUE, lw=2, marker='o', ms=4, label='train, mean')
    ax.plot(ks, va[:, mi], color=AQUA, lw=2, marker='o', ms=4, label=f'val ({val})')
    if has_test:
        ax.plot(ks, te[:, mi], color=PURPLE, lw=2, marker='o', ms=4, label=f'test ({test})')
    if admm:
        es = sorted(admm)
        ax.plot(es, [admm[e][mi] for e in es], color=ORANGE, lw=2, ls='--', marker='s', ms=4,
                label=f'ADMM stopped early ({test})')
    if F is not None and f'test_{test}' in F['layers'][0] and len(F['layers'][0][f'test_{test}']) > mi:
        fk = np.arange(1, len(F['layers']) + 1)
        ax.plot(fk, [x[f'test_{test}'][mi] for x in F['layers']], color='#9a9a9a', lw=1.5, ls=':', marker='o', ms=3,
                label=f'4-chromosome model, test ({test})')
    kline(ax)
    ax.set_xlabel('eigendecomposition rounds (network layers or ADMM iterations)', color=INK2, fontsize=8)
    style(ax, MLAB[M[mi]])
    xmax = max(nL, max(admm) if admm else 0, len(F['layers']) if F is not None else 0)
    ax.set_xticks(range(1, xmax + 1, 1 if xmax <= 12 else 2))
axs[0, 1].legend(frameon=False, fontsize=7, loc='lower right')
ttl = (f'K562 30 kb global network, full dataset: train chr1–19 + chr21, val {val}, test {test}  ·  '
       f'{nL} layers trained' + (f'  ·  K* = {Kstar} (best val near Spearman)' if kstar_final else
                                  f'  ·  training in progress (best val so far: layer {Kstar})'))
fig.suptitle(ttl, x=0.01, ha='left', color=INK, fontsize=11)
fig.text(0.01, 0.005, 'All scores against each chromosome\'s final 150-iteration ADMM tensor, mean over 19 cells; '
         'unobserved pairs only. Grey vertical line = K*. Validation loss is only available where the validation '
         'chromosome has the matching ADMM iterate (chr20 has the final one only).', color=INK2, fontsize=7.5)
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
fig.savefig(f'{a.out}/v025_k562_full_training.png'); plt.close(fig)

# ---------------- figure 2: per-chromosome scores at K* (+ per-cell test distribution) ----------------
LK = L[Kstar - 1]
chroms = [(c, 'train') for c in train] + [(val, 'val')] + ([(test, 'test')] if has_test else [])
chroms.sort(key=lambda t: cnum(t[0]))
col = {'train': BLUE, 'val': AQUA, 'test': PURPLE}
pc = None
if a.per_cell and os.path.exists(a.per_cell):
    pc = list(csv.DictReader(open(a.per_cell), delimiter='\t'))
nrow = 5 if pc else 4
fig, axs = plt.subplots(nrow, 1, figsize=(12, 2.3 * nrow + 0.6), dpi=150)
for ax, mi in zip(axs[:4], [0, 1, 3, 4]):
    for i, (c, sp) in enumerate(chroms):
        cells = np.array(LK['per_cell'][c])[:, mi]
        cells = cells[np.isfinite(cells)]
        ax.plot(np.full(cells.size, i) + np.random.default_rng(i).uniform(-0.18, 0.18, cells.size), cells, 'o',
                color=col[sp], ms=2.5, alpha=0.35, mew=0)
        ax.plot([i - 0.3, i + 0.3], [LK[f'{sp}_{c}'][mi]] * 2, color=col[sp], lw=2.5, solid_capstyle='round')
    if has_test and admm:
        e = max(e for e in admm if e <= 22)
        ax.axhline(admm[e][mi], color=ORANGE, lw=1.2, ls='--')
        ax.text(len(chroms) - 0.5, admm[e][mi], f' ADMM {e} it. ({test})', color=INK2, fontsize=7, va='center')
    ax.set_xticks(range(len(chroms))); ax.set_xticklabels([c.replace('chr', '') for c, _ in chroms])
    ax.set_xlim(-0.6, len(chroms) + 1.6)
    style(ax, MLAB[M[mi]])
axs[0].plot([], [], 'o', color=BLUE, label='train'); axs[0].plot([], [], 'o', color=AQUA, label=f'val')
if has_test:
    axs[0].plot([], [], 'o', color=PURPLE, label='test')
axs[0].legend(frameon=False, fontsize=7, ncol=3, loc='lower left')
axs[3].set_xlabel('chromosome (bar = mean over cells, dots = cells)', color=INK2, fontsize=8)
if pc:
    ax = axs[4]
    meth = sorted({r['method'] for r in pc if r['chrom'] == test}, key=lambda m: (not m.startswith('network'), m))
    keys = ['spearman_unobs_near', 'spearman_unobs_all', 'auroc_near', 'auroc_all']
    w = 0.8 / len(meth)
    mcol = {m: (PURPLE if m.startswith('network') else ORANGE if '22' in m else '#f7b48f') for m in meth}
    for j, m in enumerate(meth):
        for i, kk in enumerate(keys):
            v = np.array([float(r[kk]) for r in pc if r['chrom'] == test and r['method'] == m and r[kk] not in ('', 'nan')])
            v = v[np.isfinite(v)]
            x0 = i + (j - (len(meth) - 1) / 2) * w
            ax.bar(x0, v.mean(), width=w * 0.85, color=mcol[m], edgecolor='white', lw=2)
            ax.plot(x0 + np.random.default_rng(i * 7 + j).uniform(-w * 0.25, w * 0.25, v.size), v, 'o', color=INK,
                    ms=2, alpha=0.5, mew=0)
            ax.text(x0, v.mean() + 0.015, f'{v.mean():.3f}', ha='center', va='bottom', fontsize=6.5, color=INK2)
        ax.plot([], [], 's', color=mcol[m], label=m.replace('_', ' ').replace('eig', ' iterations'))
    ax.set_ylim(0, 1.08)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(['Spearman near', 'Spearman all', 'AUROC near', 'AUROC all'])
    style(ax, f'Test {test}, per-cell scores: network at K* vs ADMM stopped early')
    ax.legend(frameon=False, fontsize=7, ncol=3, loc='upper left', bbox_to_anchor=(0, -0.12))
fig.suptitle(f'Per-chromosome scores at layer {Kstar}' + ('' if kstar_final else ' (training in progress)'),
             x=0.01, ha='left', color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(f'{a.out}/v025_k562_full_per_chrom.png'); plt.close(fig)

# ---------------- figure 3: learned layer parameters and cost ----------------
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), dpi=150)
ax = axs[0]
ax.semilogy(ks, [x['tau'] for x in L], color=BLUE, lw=2, marker='o', ms=4, label='learned threshold τ')
ax.semilogy(ks, [x['tau_admm'] for x in L], color=ORANGE, lw=2, ls='--', marker='s', ms=4,
            label='ADMM threshold 1/μ at the target iteration')
for x in L:
    ax.annotate(f't={x["target_iter"]}', (x['layer'], x['tau']), textcoords='offset points', xytext=(0, 6),
                fontsize=6.5, color=INK2, ha='center')
ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel('threshold (log scale)', color=INK2, fontsize=8)
style(ax, 'Singular-value threshold per layer'); ax.legend(frameon=False, fontsize=7, loc='lower left'); kline(ax)
ax = axs[1]
dc = [(x['layer'], x['dual_coef']) for x in L if x['dual_coef'] is not None]
ax.plot([d[0] for d in dc], [d[1][0] for d in dc], color=BLUE, lw=2, marker='o', ms=4, label='dual carry-over a')
ax.plot([d[0] for d in dc], [d[1][1] for d in dc], color=AQUA, lw=2, marker='o', ms=4, label='residual gain b')
style(ax, 'Fitted dual update  D ← a·D + b·(M − X)'); ax.legend(frameon=False, fontsize=7); kline(ax)
ax = axs[2]
ax.bar(ks, [x['sec_layer'] / 60 for x in L], color=BLUE, width=0.6, label='train + forward, 20 chromosomes')
if 'test_seconds_per_layer' in H:
    ax.text(0.98, 0.97, f'inference on {test}: {np.mean(H["test_seconds_per_layer"]):.0f} s per layer',
            transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color=INK2)
ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
style(ax, 'Minutes per layer (64 CPU threads)'); ax.legend(frameon=False, fontsize=7, loc='upper left', ncol=2)
for ax in axs:
    ax.set_xlabel('layer', color=INK2, fontsize=8); ax.set_xticks(ks)
fig.tight_layout()
fig.savefig(f'{a.out}/v025_k562_full_layers.png'); plt.close(fig)

# ---------------- tables ----------------
with open(f'{a.out}/v025_k562_full_per_layer.tsv', 'w') as fh:
    fh.write('layer\ttarget_iter\tsplit\tchrom\t' + '\t'.join(M) + '\n')
    for k, x in enumerate(L):
        for c, sp in chroms:
            fh.write(f'{k + 1}\t{x["target_iter"]}\t{sp}\t{c}\t' + '\t'.join(f'{v:.4f}' for v in x[f'{sp}_{c}']) + '\n')
        fh.write(f'{k + 1}\t{x["target_iter"]}\ttrain_mean\tall_train\t' + '\t'.join(f'{v:.4f}' for v in tr[k].mean(0)) + '\n')
with open(f'{a.out}/v025_k562_full_summary.tsv', 'w') as fh:
    fh.write(f'# {nL} layers trained; K* = {Kstar}' + ('' if kstar_final else ' (provisional, training running)') + '\n')
    fh.write('model\tsplit\tchrom\t' + '\t'.join(M) + '\n')
    fh.write(f'full_K{Kstar}\ttrain_mean\t{len(train)} chroms\t' + '\t'.join(f'{v:.4f}' for v in tr[Kstar - 1].mean(0)) + '\n')
    fh.write(f'full_K{Kstar}\tval\t{val}\t' + '\t'.join(f'{v:.4f}' for v in va[Kstar - 1]) + '\n')
    if has_test:
        fh.write(f'full_K{Kstar}\ttest\t{test}\t' + '\t'.join(f'{v:.4f}' for v in te[Kstar - 1]) + '\n')
    for e in (10, 22):
        if e in admm:
            fh.write(f'admm_{e}it\ttest\t{test}\t' + '\t'.join(f'{v:.4f}' for v in admm[e]) + '\n')
    if F is not None and 'K_star' in F:
        FK = F['layers'][F['K_star'] - 1]
        if f'test_{test}' in FK:
            fh.write(f'four_chrom_K{F["K_star"]}\ttest\t{test}\t' + '\t'.join(f'{v:.4f}' for v in FK[f'test_{test}']) + '\n')
print(open(f'{a.out}/v025_k562_full_summary.tsv').read())
