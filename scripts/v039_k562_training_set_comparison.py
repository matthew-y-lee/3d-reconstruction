"""v039: the unrolled ADMM network (v008 architecture, 30 kb, K* = 10) trained on 3, 4 or 20 chromosomes, compared
directly on the same validation (chr20) and test (chr22) chromosomes and scorer (Spearman of slog on unobserved pairs
against each chromosome's final 150-iteration ADMM, near = |i-j| < 128 bins; AUROC of final >= 1).

Models (training histories; same targets 2,5,10,14,19,25,32,40,50,149, 60 steps x 256 rows per layer, lr 0.03):
  3 chromosomes   chr18, 19, 21           v008_local_3chrom_history.json  (local CPU run)
  4 chromosomes   chr17, 18, 19, 21       v009_4chrom_history.json        (Insomnia)
  20 chromosomes  chr1-19, 21             v009_full_history.json          (Insomnia; the model used in v035)
  plus, from the lineage table (v032): the 4-fold chromosome CV over chr18-21 (fold mean) and the final chr18-21 model
  (9 layers, v012 package), and ADMM stopped at 10 and 22 iterations on chr22.
Panels: (a) test chr22 near Spearman per layer, (b) val chr20 near Spearman per layer, (c) test chr22 all-pair Spearman
per layer, (d) every model at K*, (e) test chr22 per cell at K* (paired across models), (f) chromosomes trained on by all
three models (chr18, 19, 21) at K*, (g) training time and train-test gap.
Usage: python v039_k562_training_set_comparison.py <inputs dir> <out.png> [out.tsv]
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

I, OUT = sys.argv[1], sys.argv[2]
TSV = sys.argv[3] if len(sys.argv) > 3 else OUT.rsplit('.', 1)[0] + '.tsv'
M = [('3 chromosomes\n(chr18, 19, 21)', 'v008_local_3chrom_history.json', '#9ecae1'),
     ('4 chromosomes\n(chr17, 18, 19, 21)', 'v009_4chrom_history.json', '#3182bd'),
     ('20 chromosomes\n(chr1-19, 21)', 'v009_full_history.json', '#08306b')]
H = {lab: json.load(open(f'{I}/{f}')) for lab, f, _ in M}
COL = {lab: c for lab, _, c in M}
METR = ['near', 'all', 'agree1', 'auroc_near', 'auroc_all']


def curve(h, key, k):
    return [L[key][k] if key in L and len(L[key]) > k else np.nan for L in h['layers']]


admm = H[M[2][0]]['admm_test']
a10, a22 = admm['10'], admm['22']
lin = [l.rstrip('\n').split('\t') for l in open(f'{I}/v032_k562_architecture_lineage.tsv')]
lin = [dict(zip(lin[0], r)) for r in lin[1:] if r[0] == 'c']
fin = [r for r in lin if 'final model' in r.get('model', '')][0]
cv = [l.rstrip('\n').split('\t') for l in open(f'{I}/v012_cv_summary.tsv') if not l.startswith('#')]
cv = {r[0]: dict(zip(cv[0], r)) for r in cv[1:]}
cvt = {m: float(cv['fold_mean'][m]) for m in ('near', 'all', 'auroc_near')}
cvv = float(cv['cv_mean']['near'])
fin_all = float(cv['final_all4_K9']['all'])

fig = plt.figure(figsize=(17, 13))
gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.28)
for p, (title, key, k, ref) in enumerate([('a  Test chr22: near-pair Spearman', 'test_chr22', 0, (a10[0], a22[0])),
                                         ('b  Validation chr20: near-pair Spearman', 'val_chr20', 0, None),
                                         ('c  Test chr22: all-pair Spearman', 'test_chr22', 1, (a10[1], a22[1]))]):
    ax = fig.add_subplot(gs[0, p])
    for lab, h in H.items():
        y = curve(h, key, k); ax.plot(range(1, len(y) + 1), y, 'o-', color=COL[lab], ms=4, label=lab.replace('\n', ' '))
    if ref:
        ax.axhline(ref[0], color='0.5', ls=':', lw=1); ax.text(10.1, ref[0], 'ADMM-10', fontsize=8, va='center', color='0.4')
        ax.axhline(ref[1], color='k', ls='--', lw=1); ax.text(10.1, ref[1], 'ADMM-22', fontsize=8, va='center')
    ax.set_xlabel('layer'); ax.set_xticks(range(1, 11)); ax.set_xlim(0.6, 11.3); ax.set_title(title, fontsize=11, loc='left')
    ax.set_ylabel('Spearman'); ax.grid(alpha=0.25)
    if p == 0:
        ax.legend(fontsize=8, loc='lower right')
# (d) every model at K*
ax = fig.add_subplot(gs[1, :2])
rows = []
for lab, h in H.items():
    L = h['layers'][h['K_star'] - 1]
    tr = np.mean([L[k_][0] for k_ in L if k_.startswith('train_')])
    rows.append((lab.replace('\n', ' '), L['val_chr20'][0], L['test_chr22'][0], L['test_chr22'][1],
                 L['test_chr22'][3] if len(L['test_chr22']) > 3 else np.nan, tr, h['seconds_train'] / 60,
                 len([k_ for k_ in L if k_.startswith('train_')])))
extra = [('4-fold CV, chr18-21 (fold mean; val = held-out fold)', cvv, cvt['near'], cvt['all'], cvt['auroc_near'],
          np.nan, np.nan, 3),
         ('final chr18-21 model (9 layers)', np.nan, float(fin['value']), fin_all, float(fin['note'].split('AUROC near ')[1]),
          np.nan, np.nan, 4)]
allr = rows[:2] + extra + rows[2:]
x = np.arange(len(allr)); w = 0.26
for j, (idx, lab_, col) in enumerate(((1, 'val chr20 near', '#fdae6b'), (2, 'test chr22 near', '#e6550d'),
                                      (3, 'test chr22 all', '#756bb1'))):
    v = [r[idx] for r in allr]
    ax.bar(x + (j - 1) * w, v, w, color=col, label=lab_)
    for xi, vi in zip(x, v):
        if np.isfinite(vi):
            ax.text(xi + (j - 1) * w, vi + 0.006, f'{vi:.3f}', ha='center', fontsize=7.5, rotation=90)
ax.axhline(a22[0], color='k', ls='--', lw=1); ax.text(-0.45, a22[0] + 0.005, f'ADMM-22 test near {a22[0]:.3f}', fontsize=8, ha='left')
ax.axhline(a10[0], color='0.5', ls=':', lw=1); ax.text(-0.45, a10[0] + 0.005, f'ADMM-10 test near {a10[0]:.3f}', fontsize=8, ha='left', color='0.4')
ax.set_xticks(x); ax.set_xticklabels([r[0].replace(' (', '\n(').replace('; ', '\n') for r in allr], fontsize=8); ax.set_ylim(0.5, 1.02)
ax.set_ylabel('Spearman at K*'); ax.legend(fontsize=8, loc='upper right', ncol=3)
ax.set_title('d  Every model at its final layer (val chr20 and test chr22)', fontsize=11, loc='left')
# (e) per-cell test chr22 at K*, paired
ax = fig.add_subplot(gs[1, 2])
pc = {lab: np.array([c[0] for c in h['layers'][h['K_star'] - 1]['per_cell']['chr22']]) for lab, h in H.items()}
labs = list(H)
for i in range(len(pc[labs[0]])):
    ax.plot(range(3), [pc[l][i] for l in labs], color='0.7', lw=0.7)
for j, l in enumerate(labs):
    ax.scatter(np.full(len(pc[l]), j), pc[l], color=COL[l], s=18, zorder=3)
d34 = pc[labs[1]] - pc[labs[2]]
ax.set_xticks(range(3)); ax.set_xticklabels([l.split('\n')[0] for l in labs], fontsize=9); ax.set_ylabel('test chr22 near Spearman')
ax.set_title(f'e  Test chr22 per cell (19 cells, lines = same cell)\n4-chrom minus 20-chrom: {d34.mean():+.3f} '
             f'(higher in {int((d34 > 0).sum())}/19 cells)', fontsize=10, loc='left')
# (f) chromosomes trained on by all three models
ax = fig.add_subplot(gs[2, 0])
sh = ['chr18', 'chr19', 'chr21']
for j, l in enumerate(labs):
    L = H[l]['layers'][H[l]['K_star'] - 1]
    ax.bar(np.arange(3) + (j - 1) * 0.26, [L[f'train_{c}'][0] for c in sh], 0.26, color=COL[l], label=l.split('\n')[0])
ax.set_xticks(range(3)); ax.set_xticklabels(sh); ax.set_ylim(0.75, 0.96); ax.set_ylabel('near Spearman at K* (training chromosome)')
ax.legend(fontsize=8); ax.set_title('f  Chromosomes in every training set', fontsize=11, loc='left')
# (g) all-chromosome training scores of the 20-chromosome model vs its val/test
ax = fig.add_subplot(gs[2, 1])
L = H[labs[2]]['layers'][H[labs[2]]['K_star'] - 1]
ch = sorted([k_[6:] for k_ in L if k_.startswith('train_')], key=lambda c: int(c[3:]))
v = [L[f'train_{c}'][0] for c in ch] + [L['val_chr20'][0], L['test_chr22'][0]]
cl = ['#08306b'] * len(ch) + ['#fdae6b', '#e6550d']
ax.bar(range(len(v)), v, color=cl); ax.set_xticks(range(len(v))); ax.set_xticklabels([c[3:] for c in ch] + ['20\nval', '22\ntest'], fontsize=7.5)
ax.set_ylim(0.75, 0.95); ax.set_ylabel('near Spearman at K*'); ax.set_xlabel('chromosome')
ax.set_title('g  20-chromosome model: every chromosome', fontsize=11, loc='left')
# (h) cost and gap
ax = fig.add_subplot(gs[2, 2])
for r in rows:
    c = [COL[l] for l in labs if l.replace('\n', ' ') == r[0]][0]
    ax.scatter(r[6], r[5] - r[2], s=80, color=c, edgecolor='k', zorder=3)
    ax.annotate(f"{r[0].split(' (')[0]}\ntest {r[2]:.3f}", (r[6], r[5] - r[2]), xytext=(9, -4), textcoords='offset points', fontsize=8, ha='left')
ax.set_xscale('log'); ax.set_xlim(10, 1500); ax.set_xlabel('training time, min (3-chrom: laptop, 2 threads; others: cluster)')
ax.set_ylabel('mean train near - test chr22 near'); ax.set_title('h  Generalization gap vs training cost', fontsize=11, loc='left')
yl = ax.get_ylim(); ax.set_ylim(yl[0] - 0.004, yl[1] + 0.004)
ax.grid(alpha=0.25)
fig.suptitle('Unrolled ADMM network trained on 3, 4 or 20 chromosomes: same validation (chr20) and test (chr22) chromosome',
             fontsize=14, y=0.995)
plt.savefig(OUT, dpi=150, bbox_inches='tight')
with open(TSV, 'w') as fh:
    fh.write('model\tval_chr20_near\ttest_chr22_near\ttest_chr22_all\ttest_chr22_auroc_near\ttrain_mean_near\ttrain_minutes\tn_train_chrom\n')
    for r in allr:
        fh.write('\t'.join(f'{x:.4f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    fh.write(f'ADMM-10\t\t{a10[0]:.4f}\t{a10[1]:.4f}\t{a10[3] if len(a10) > 3 else ""}\n'
             f'ADMM-22\t\t{a22[0]:.4f}\t{a22[1]:.4f}\t{a22[3] if len(a22) > 3 else ""}\n')
    fh.write(f'# per-cell test chr22 near at K*: 4-chrom minus 20-chrom mean {d34.mean():+.4f}, higher in {int((d34 > 0).sum())}/19 cells; '
             f'3-chrom minus 20-chrom mean {(pc[labs[0]] - pc[labs[2]]).mean():+.4f}\n')
print(open(TSV).read()); print('wrote', OUT)
