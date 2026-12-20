"""v012: summarise the chromosome-level 4-fold CV of the v008 global network (v012_run_cv.sh).

Folds: validate on one of chr18/19/20/21, train on the other three. K_cv = argmax over layers of the validation
near-pair Spearman averaged over the 4 folds. Test chr22 is reported per fold and for the final model trained on all
four chromosomes, at K_cv (test never used for selection).
Outputs: output/v012_cv_per_layer.tsv, output/v012_cv_summary.tsv, output/v012_cv_curves.png (Spearman + AUROC per layer),
output/v012_cv_loss_steps.tsv and output/v012_cv_loss_curves.png (train loss every step, val loss every --val_every steps)
"""
import json
import os

import numpy as np

E = os.environ.get('TFL_EXT', 'data')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output')
ALL = ['chr18', 'chr19', 'chr20', 'chr21']
H = {}
for v in ALL:
    p = f'{E}/v012_cv/val_{v}/history.json'
    if os.path.exists(p):
        H[v] = json.load(open(p))
FIN = json.load(open(f'{E}/v012_cv/final_all4/history.json')) if os.path.exists(f'{E}/v012_cv/final_all4/history.json') else None
nL = min(len(h['layers']) for h in H.values())
val = {v: np.array([h['layers'][k][f'val_{v}'] for k in range(nL)]) for v, h in H.items()}      # (layers, 3)
trn = {v: np.array([np.mean([h['layers'][k][key] for key in h['layers'][k] if key.startswith('train_')], 0)
                    for k in range(nL)]) for v, h in H.items()}
tst = {v: np.array([h['layers'][k]['test_chr22'] for k in range(nL)]) for v, h in H.items() if 'test_chr22' in h['layers'][0]}
vmean = np.mean([val[v][:, 0] for v in H], 0)
Kcv = int(np.argmax(vmean)) + 1

with open(f'{OUT}/v012_cv_per_layer.tsv', 'w') as fh:
    fh.write('fold_val\tlayer\ttrain_near\ttrain_all\tval_near\tval_all\ttest_chr22_near\ttest_chr22_all\t'
             'train_auroc_near\ttrain_auroc_all\tval_auroc_near\tval_auroc_all\ttest_auroc_near\ttest_auroc_all\n')
    for v in H:
        for k in range(nL):
            t = tst[v][k] if v in tst else [np.nan] * 5
            g = lambda x, i: x[i] if len(x) > i else np.nan
            fh.write(f'{v}\t{k + 1}\t{trn[v][k][0]:.4f}\t{trn[v][k][1]:.4f}\t{val[v][k][0]:.4f}\t{val[v][k][1]:.4f}\t'
                     f'{t[0]:.4f}\t{t[1]:.4f}\t' + '\t'.join(f'{g(x, i):.4f}' for x in (trn[v][k], val[v][k], t) for i in (3, 4)) + '\n')
with open(f'{OUT}/v012_cv_summary.tsv', 'w') as fh:
    fh.write(f'# chromosome 4-fold CV over {",".join(H)}; K_cv = {Kcv} (argmax of mean val near-pair Spearman over folds); '
             f'Spearman of slog on unobserved pairs vs final ADMM, mean over cells\n')
    fh.write('row\tsplit\tchrom\tnear\tall\tagree1\tauroc_near\tauroc_all\n')
    for v in H:
        fh.write(f'fold_val_{v}\ttrain\t{"+".join(c for c in ALL if c != v)}\t' + '\t'.join(f'{x:.4f}' for x in trn[v][Kcv - 1]) + '\n')
        fh.write(f'fold_val_{v}\tval\t{v}\t' + '\t'.join(f'{x:.4f}' for x in val[v][Kcv - 1]) + '\n')
        if v in tst:
            fh.write(f'fold_val_{v}\ttest\tchr22\t' + '\t'.join(f'{x:.4f}' for x in tst[v][Kcv - 1]) + '\n')
    V = np.array([val[v][Kcv - 1] for v in H])
    fh.write('cv_mean\tval\tall folds\t' + '\t'.join(f'{m:.4f}' for m in V.mean(0)) + '\n')
    fh.write('cv_sd\tval\tall folds\t' + '\t'.join(f'{s:.4f}' for s in V.std(0, ddof=1)) + '\n')
    if tst:
        T = np.array([tst[v][Kcv - 1] for v in tst])
        fh.write('fold_mean\ttest\tchr22\t' + '\t'.join(f'{m:.4f}' for m in T.mean(0)) + '\n')
        fh.write('fold_sd\ttest\tchr22\t' + '\t'.join(f'{s:.4f}' for s in T.std(0, ddof=1)) + '\n')
    if FIN is not None and len(FIN['layers']) >= Kcv and 'test_chr22' in FIN['layers'][Kcv - 1]:
        fh.write(f'final_all4_K{Kcv}\ttest\tchr22\t' + '\t'.join(f'{x:.4f}' for x in FIN['layers'][Kcv - 1]['test_chr22']) + '\n')
    adm = next(iter(H.values())).get('admm_test', {})
    for e in ('10', '22'):
        if e in adm:
            fh.write(f'admm_{e}it\ttest\tchr22\t' + '\t'.join(f'{x:.4f}' for x in adm[e]) + '\n')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
COL = {'chr18': '#257de0', 'chr19': '#6a4ce2', 'chr20': '#f47230', 'chr21': '#00b894'}
nm = min(val[v].shape[1] for v in H)
panels = [(0, 'Spearman, unobserved near pairs (|i−j|<128)'), (1, 'Spearman, all unobserved pairs')]
if nm >= 5:
    panels += [(3, 'AUROC (final ≥ 1), near pairs'), (4, 'AUROC (final ≥ 1), all pairs')]
fig, ax = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.4), sharey=False)
ks = np.arange(1, nL + 1)
for a, (j, ttl) in zip(ax, panels):
    for v in H:
        a.plot(ks, val[v][:, j], '-', color=COL[v], lw=2, marker='o', ms=5, mec='white', mew=1.2, label=f'val {v}')
        a.plot(ks, trn[v][:, j], ':', color=COL[v], lw=1.5, label=f'train (fold val {v})')
    if tst:
        a.plot(ks, np.mean([tst[v][:, j] for v in tst], 0), '--', color='#191919', lw=2, label='test chr22, mean of folds')
    a.axvline(Kcv, color='#bbbbbb', lw=1)
    a.set_title(ttl + ' vs final ADMM', loc='left', fontsize=10)
    a.set_xlabel('layer'); a.set_xticks(ks)
    a.set_ylabel(('AUROC' if j >= 3 else 'Spearman') + ' vs final ADMM')
    a.grid(color='#eeeeee', lw=0.8); a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
hl = ax[0].get_legend_handles_labels()
fig.legend(*hl, frameon=False, fontsize=8, ncol=5, loc='lower center')
ax[0].text(Kcv - 0.15, ax[0].get_ylim()[0] + 0.02, f'K_cv = {Kcv}', ha='right', fontsize=8, color='#666666')
fig.suptitle('v008 global network, chromosome 4-fold CV (solid = validation chromosome, dotted = its training chromosomes)',
             x=0.01, ha='left', fontsize=11)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(f'{OUT}/v012_cv_curves.png', dpi=150)
print(open(f'{OUT}/v012_cv_summary.tsv').read())

# ---- step-level loss curves (train every step, val every --val_every steps), layers concatenated
if all('loss_steps' in h['layers'][0] for h in H.values()):
    with open(f'{OUT}/v012_cv_loss_steps.tsv', 'w') as fh:
        fh.write('fold_val\tlayer\ttarget_iter\tstep_in_layer\tglobal_step\ttrain_loss\tval_loss\n')
        for v, h in H.items():
            g0 = 0
            for L in h['layers']:
                vl = dict(L['val_loss_steps'])
                fh.write(f'{v}\t{L["layer"]}\t{L["target_iter"]}\t0\t{g0}\t\t{vl.get(0, float("nan")):.5f}\n')
                for s_, x in enumerate(L['loss_steps'], 1):
                    fh.write(f'{v}\t{L["layer"]}\t{L["target_iter"]}\t{s_}\t{g0 + s_}\t{x:.5f}\t'
                             + (f'{vl[s_]:.5f}' if s_ in vl else '') + '\n')
                g0 += len(L['loss_steps'])
    fig, ax = plt.subplots(len(H), 1, figsize=(13, 2.6 * len(H)), sharex=True, squeeze=False)
    for a, (v, h) in zip(ax[:, 0], H.items()):
        g0 = 0
        for L in h['layers']:
            n = len(L['loss_steps'])
            a.plot(np.arange(g0 + 1, g0 + n + 1), L['loss_steps'], '-', color='#9dc8f7', lw=1.2,
                   label='train loss (every step)' if g0 == 0 else None)
            vs = np.array(L['val_loss_steps'])
            if len(vs):
                a.plot(g0 + vs[:, 0], vs[:, 1], '-', color='#f47230', lw=2, marker='o', ms=3,
                       label=f'val loss ({v})' if g0 == 0 else None)
            a.axvline(g0, color='#dddddd', lw=0.8)
            a.text(g0 + n / 2, 1.0, f't={L["target_iter"]}', transform=a.get_xaxis_transform(), ha='center', va='bottom',
                   fontsize=7, color='#666666')
            g0 += n
        a.set_ylabel('smooth-L1 loss'); a.grid(color='#eeeeee', lw=0.8); a.set_axisbelow(True)
        for s_ in ('top', 'right'):
            a.spines[s_].set_visible(False)
        a.legend(frameon=False, fontsize=7, loc='upper right')
        a.set_title(f'fold: validate on {v}', loc='left', fontsize=9, pad=12)
    ax[-1, 0].set_xlabel('training step (layers concatenated; each block = one layer, labelled by its ADMM target iteration)')
    fig.tight_layout()
    fig.savefig(f'{OUT}/v012_cv_loss_curves.png', dpi=150)
