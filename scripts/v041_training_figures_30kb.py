"""v041: training figures for the R6 (mouse) unrolled networks at 30 kb: from scratch (v033 full_30, few_chrom_30) and
fine-tuned from the K562 network (v034 ft_30), with the K562 network zero-shot (v033 k562_full_30) and ADMM stopped
at 10 / 22 iterations as references. Metric: near-diagonal Spearman against ADMM-150 (mean over units); higher is
better. Rerun after the v033 whole-30 and v034 eval jobs finish; each panel uses what exists and states its n.

Panels (one PNG each + one combined):
  a  training loss per step, from scratch (60 steps per layer, layers trained in sequence)
  b  validation loss every 5 steps, fine-tuned (v034 records validation, not per-step training loss)
  c  per-layer validation Spearman, chr16/17 30 kb windows (200 bins)
  d  per-layer Spearman, whole chromosomes at 30 kb (v036 ADMM references): chr16/17 (val) and chr1 (v033 *_whole),
     held-out chr18/19 (v034 eval_test_whole30)
Writes out/v041_training_figures_30kb/{fig_*.png, curves.tsv}.

    python v041_training_figures_30kb.py --work $WORK
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
# fixed categorical order (dataviz reference palette, light): entity -> slot, never by rank
COL = {'full_30': '#257de0', 'few_chrom_30': '#00b894', 'ft_30': '#f47230', 'k562': '#6a4ce2'}
LAB = {'full_30': 'From scratch, chr1-15', 'few_chrom_30': 'From scratch, 3 chromosomes',
       'ft_30': 'Fine-tuned from K562', 'k562': 'K562 network, zero-shot'}
LAYERS = np.arange(1, 11)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc='left', fontsize=10.5, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9); ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)


def line(ax, x, y, key, **kw):
    ax.plot(x, y, color=COL[key], lw=2, marker='o', ms=4.5, mec='white', mew=1, label=LAB[key], **kw)


def ref(ax, y, text):
    ax.plot([0.6, 10.3], [y, y], color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(10.45, y, text, color=INK2, fontsize=8, va='center', ha='left')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    a = p.parse_args()
    W = a.work; U = f'{W}/out/v033_r6_unrolled'; F = f'{W}/out/v034_r6_finetune'
    out = f'{W}/out/v041_training_figures_30kb'; os.makedirs(out, exist_ok=True)
    rows = []
    hs = {k: json.load(open(f'{U}/{k}/history.json')) for k in ('full_30', 'few_chrom_30')}
    hf = json.load(open(f'{F}/ft_30/history.json'))

    figs = {}
    # a: from-scratch training loss per step
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for k, h in hs.items():
        y = np.concatenate([L['loss_steps'] for L in h['layers']])
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, color=COL[k], lw=1.2, alpha=0.9, label=LAB[k])
        for i, L in enumerate(h['layers']):
            rows.append(dict(panel='a', model=k, layer=i + 1, metric='train_loss_last5', value=L['loss_last']))
    n = len(hs['full_30']['layers'][0]['loss_steps'])
    for i in range(1, 10):
        ax.axvline(i * n + 0.5, color=GRID, lw=0.8)
    ax.set_xticks([i * n + n / 2 for i in range(10)], [str(i) for i in LAYERS])
    ax.set_yscale('log')
    style(ax, 'a  Training loss, from scratch (60 steps per layer)', 'Layer (trained in sequence)', 'Training loss (log)')
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    figs['a'] = fig

    # b: fine-tuned validation loss every 5 steps
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    nf = hf['args']['steps']
    for i, L in enumerate(hf['layers']):
        s, v = np.array(L['val_loss_steps']).T
        ax.plot(i * nf + s, v, color=COL['ft_30'], lw=2, label=LAB['ft_30'] if i == 0 else None)
        ax.plot(i * nf + L['best_step'], L['val_loss_best'], 'o', color=COL['ft_30'], ms=5, mec='white', mew=1)
        rows.append(dict(panel='b', model='ft_30', layer=i + 1, metric='val_loss_best', value=L['val_loss_best']))
        rows.append(dict(panel='b', model='ft_30', layer=i + 1, metric='val_loss_init', value=L['val_loss_init']))
    for i in range(1, 10):
        ax.axvline(i * nf, color=GRID, lw=0.8)
    ax.set_xticks([i * nf + nf / 2 for i in range(10)], [str(i) for i in LAYERS])
    ax.set_yscale('log')
    style(ax, 'b  Validation loss, fine-tuned from K562 (every 5 steps; dot = kept weights)',
          'Layer (trained in sequence)', 'Validation loss (log)')
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    figs['b'] = fig

    # c: per-layer validation Spearman on chr16/17 30 kb windows
    fig, ax = plt.subplots(figsize=(6.4, 4))
    nval = {}
    for k in ('full_30', 'few_chrom_30', 'k562'):
        d = 'k562_full_30' if k == 'k562' else k
        pu = pd.read_csv(f'{U}/{d}/per_unit.tsv', sep='\t')
        v = pu[(pu.split == 'val') & (pu.method.isin(['network', 'transfer']))].groupby('layer').near.mean()
        nval[k] = pu[(pu.split == 'val') & (pu.layer == 1) & pu.method.isin(['network', 'transfer'])].shape[0]
        line(ax, v.index, v.values, k)
        rows += [dict(panel='c', model=k, layer=int(l), metric='val_near', value=float(y)) for l, y in v.items()]
    vf = [L['val_metrics'][0] for L in hf['layers']]
    line(ax, LAYERS, vf, 'ft_30')
    rows += [dict(panel='c', model='ft_30', layer=int(l), metric='val_near', value=float(y)) for l, y in zip(LAYERS, vf)]
    pu = pd.read_csv(f'{U}/full_30/per_unit.tsv', sep='\t')
    for it in (10, 22):
        y = pu[(pu.split == 'val') & (pu.method == f'admm_{it}iter')].near.mean()
        ref(ax, y, f'ADMM {it} it.'); rows.append(dict(panel='c', model=f'admm_{it}', layer=it, metric='val_near', value=y))
    ax.set_xticks(LAYERS); ax.set_xlim(0.6, 11.6); ax.set_ylim(0.5, 1.0)
    style(ax, f'c  Validation, chr16/17 30 kb windows (n = {nval["full_30"]} units)', 'Layer',
          'Spearman vs ADMM-150 (near diagonal)')
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc='lower right')
    figs['c'] = fig

    # d: whole chromosomes at 30 kb
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    ax = axs[0]; got = False
    for k, d in (('full_30', 'full_30_whole'), ('few_chrom_30', 'few_chrom_30_whole'), ('k562', 'k562_full_30_whole')):
        f = f'{U}/{d}/per_unit.tsv'
        if not os.path.exists(f):
            continue
        pu = pd.read_csv(f, sep='\t'); pu = pu[pu.method.isin(['network', 'transfer'])]
        v = pu.groupby('layer').near.mean(); got = True
        line(ax, v.index, v.values, k)
        rows += [dict(panel='d1', model=k, layer=int(l), metric='whole30_v036_near', value=float(y)) for l, y in v.items()]
    style(ax, 'd1  Whole chromosome 30 kb: chr16/17 (val) + chr1' + ('' if got else '\n(pending: v033 tasks 10-13)'),
          'Layer', 'Spearman vs ADMM-150 (near diagonal)')
    ax.set_xticks(LAYERS); ax.set_xlim(0.6, 11.6); ax.set_ylim(0.5, 1.0)
    if got:
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc='lower right')
    ax = axs[1]; E = f'{F}/eval_test_whole30'; nprob = None
    for k, fn in (('full_30', 'scratch_full_30'), ('few_chrom_30', 'scratch_few_chrom_30'), ('ft_30', 'ft_30'),
                  ('k562', 'k562')):
        f = f'{E}/eval_{fn}_test.tsv'
        if not os.path.exists(f):
            continue
        ev = pd.read_csv(f, sep='\t'); ev = ev[ev.kind == 'celltype']
        nprob = ev.problem.nunique() if nprob is None else min(nprob, ev.problem.nunique())
        v = ev.groupby('layer').near.mean()
        line(ax, v.index, v.values, k)
        rows += [dict(panel='d2', model=k, layer=int(l), metric='whole30_test_near', value=float(y)) for l, y in v.items()]
    f = f'{E}/eval_admm_early_test.tsv'
    if os.path.exists(f):
        ev = pd.read_csv(f, sep='\t'); ev = ev[ev.kind == 'celltype']
        for it in (10, 22):
            y = ev[ev.admm_iters_used == it].near.mean()
            if np.isfinite(y):
                ref(ax, y, f'ADMM {it} it.')
                rows.append(dict(panel='d2', model=f'admm_{it}', layer=it, metric='whole30_test_near', value=y))
    style(ax, f'd2  Held-out chr18/19, whole chr. 30 kb (n = {nprob})', 'Layer', '')
    ax.set_xticks(LAYERS); ax.set_xlim(0.6, 11.6)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc='lower right')
    figs['d'] = fig

    for k, fig in figs.items():
        fig.tight_layout(); fig.savefig(f'{out}/fig_{k}.png', dpi=200, facecolor='white'); plt.close(fig)
    pd.DataFrame(rows).to_csv(f'{out}/curves.tsv', sep='\t', index=False)
    # combined sheet
    from matplotlib.image import imread
    ims = [imread(f'{out}/fig_{k}.png') for k in 'abcd']
    fig, axs = plt.subplots(4, 1, figsize=(11, 18), gridspec_kw=dict(height_ratios=[i.shape[0] / i.shape[1] for i in ims]))
    for ax, im in zip(axs, ims):
        ax.imshow(im); ax.axis('off')
    fig.suptitle('R6 unrolled networks at 30 kb: training and validation', x=0.02, ha='left', color=INK, fontsize=13)
    fig.tight_layout(); fig.savefig(f'{out}/fig_all.png', dpi=150, facecolor='white')
    print('wrote', out, len(rows), 'curve rows')


if __name__ == '__main__':
    main()
