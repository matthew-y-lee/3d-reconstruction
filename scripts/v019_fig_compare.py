"""v019 figure 2: unrolled ADMM network vs the attention (transformer), DNA-sequence and convolution surrogates.

Same data, folds, windows and metric code for every model (checked: the v019 scorer reproduces the transformer run's own
baseline numbers to all digits).
  300 kb chr21 (cells split, 5 folds): transformer runs in single_tensor_es/<variant>/d64_h4_L4/fold*/history.json
      (best epoch = lowest early-stopping-set loss), unrolled = v019_300kb/base/fold*.json (10 layers),
      ADMM stopped early = v019_300kb/admm/fold*.json.
  30 kb chr21 (folds 0-2): output/v019_30kb_protocol.tsv (windowed transformer vs unrolled vs ADMM).
Metrics on the validation cells: AUROC (top 10% of observed/expected), Spearman (slog), loss = band-balanced smooth-L1
in slog (the transformers' training loss, w_obs 2).
Output: output/v019_fig2_architecture_comparison.png, output/v019_fig2_architecture_comparison.tsv
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
E = os.environ.get('TFL_EXT', 'data')
ES = f'{E}/single_tensor_es'
TEXT, TEXT2, GRID = '#191919', '#555555', '#eeeeee'
BLUE, ORANGE, GREEN, GRAY, PURPLE, PINK = '#257de0', '#f47230', '#00b894', '#8c8c8c', '#6a4ce2', '#d6457a'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'xtick.color': TEXT2, 'ytick.color': TEXT2})

TR = [('base', 'transformer (attention)', BLUE), ('conv5', '+ attention-score conv', PURPLE),
      ('dna', '+ DNA sequence', GREEN), ('pop_input', '+ pooled input', '#4fa3f7'),
      ('conv5_pop_input', '+ conv + pooled input', '#9b85f0'), ('dna_pop_input', '+ DNA + pooled input', '#5fd3b4')]


def tr_runs(v, start=''):
    out = []
    for p in sorted(glob.glob(f'{ES}/{start}{v}/d64_h4_L4/fold*/history.json')):
        h = json.load(open(p))
        if h.get('finished'):
            out.append(h)
    return out


def best(h):
    return h['epochs'][h['best_epoch'] - 1]


rows = []   # name, group, val_auroc mean/sd, val_spearman mean/sd, train_loss, val_loss, n
T = {}
for v, lab, c in TR:
    hs = tr_runs(v); T[v] = hs
    b = [best(h) for h in hs]
    rows.append(dict(name=lab, group='raw input only', color=c, n=len(b),
                     auroc=[x['val']['auroc'] for x in b], spearman=[x['val']['spearman'] for x in b],
                     train_loss=[x['train']['loss'] for x in b], val_loss=[x['val']['loss'] for x in b]))
U = [json.load(open(p)) for p in sorted(glob.glob(f'{E}/v019_300kb/base/fold*.json'))]
rows.append(dict(name='unrolled ADMM network (10 layers)', group='raw input only', color=ORANGE, n=len(U),
                 auroc=[u['layers'][-1]['val']['auroc'] for u in U], spearman=[u['layers'][-1]['val']['spearman'] for u in U],
                 train_loss=[u['layers'][-1]['train']['loss'] for u in U], val_loss=[u['layers'][-1]['val']['loss'] for u in U]))
s10 = tr_runs('base', 'start10/')
b = [best(h) for h in s10]
rows.append(dict(name='transformer started from ADMM X_10', group='needs ADMM iterations', color='#a9cdf5', n=len(b),
                 auroc=[x['val']['auroc'] for x in b], spearman=[x['val']['spearman'] for x in b],
                 train_loss=[x['train']['loss'] for x in b], val_loss=[x['val']['loss'] for x in b]))
A = [json.load(open(p)) for p in sorted(glob.glob(f'{E}/v019_300kb/admm/fold*.json'))]
for it in (10, 25):
    r = [a['admm'][it - 1] for a in A]
    rows.append(dict(name=f'ADMM stopped at {it} iterations', group='needs ADMM iterations', color='#b8b8b8' if it == 10 else GRAY,
                     n=len(r), auroc=[x['val']['auroc'] for x in r], spearman=[x['val']['spearman'] for x in r],
                     train_loss=[x['train']['loss'] for x in r], val_loss=[x['val']['loss'] for x in r]))
with open(f'{ROOT}/output/v019_fig2_architecture_comparison.tsv', 'w') as fh:
    fh.write('# 300 kb chr21, cells split, mean (sd) over folds of the validation-cell metrics; train_loss = training cells\n')
    fh.write('model\tgroup\tn_folds\tval_auroc\tval_auroc_sd\tval_spearman\tval_spearman_sd\ttrain_loss\tval_loss\n')
    for r in rows:
        fh.write(f"{r['name']}\t{r['group']}\t{r['n']}\t{np.mean(r['auroc']):.4f}\t{np.std(r['auroc'], ddof=1):.4f}\t"
                 f"{np.mean(r['spearman']):.4f}\t{np.std(r['spearman'], ddof=1):.4f}\t{np.mean(r['train_loss']):.4f}\t"
                 f"{np.mean(r['val_loss']):.4f}\n")

fig, ax = plt.subplots(3, 3, figsize=(17, 13.5))
fig.subplots_adjust(hspace=0.55, wspace=0.62, left=0.13, right=0.98, top=0.93, bottom=0.05)
yy = np.arange(len(rows))[::-1].astype(float)
yy[-3:] -= 0.6            # gap before the ADMM-dependent group (last three rows are at the bottom)
yy[: len(rows) - 3] += 0.0


def hbars(a, key, title, xlim):
    for y, r in zip(yy, rows):
        m, s = np.mean(r[key]), np.std(r[key], ddof=1) if len(r[key]) > 1 else 0
        a.barh(y, m, height=0.7, color=r['color'], xerr=s, error_kw=dict(ecolor='#555555', lw=1, capsize=2))
        a.text(m + s + (xlim[1] - xlim[0]) * 0.015, y, f'{m:.3f}', va='center', fontsize=7.5, color=TEXT)
    a.set_yticks(yy); a.set_yticklabels([r['name'] for r in rows], fontsize=8)
    a.set_xlim(*xlim); a.set_title(title, loc='left', fontsize=10)
    a.axhline(yy[-3] + 0.8, color='#cccccc', lw=0.8, ls='--')


hbars(ax[0, 0], 'auroc', '(a) validation AUROC, 300 kb chr21', (0.5, 1.04))
hbars(ax[0, 1], 'spearman', '(b) validation Spearman (slog)', (0.3, 1.08))
ax[0, 0].text(1.03, yy[-3] + 0.62, 'below: need ADMM iterations at inference', fontsize=7, color=TEXT2, ha='right')
# (c) train vs val loss dumbbell
a = ax[0, 2]
for y, r in zip(yy, rows):
    tl, vl = np.mean(r['train_loss']), np.mean(r['val_loss'])
    a.plot([tl, vl], [y, y], color='#cccccc', lw=2, zorder=1)
    a.scatter([tl], [y], s=40, color='white', edgecolor=r['color'], lw=1.8, zorder=2)
    a.scatter([vl], [y], s=40, color=r['color'], zorder=3)
a.set_yticks(yy); a.set_yticklabels([r['name'] for r in rows], fontsize=8)
a.set_xlim(0, 1.5); a.set_title('(c) loss: train cells (open) vs validation cells (filled)', loc='left', fontsize=10)
a.set_xlabel('band-balanced smooth-L1 (slog), lower is better')
a.axhline(yy[-3] + 0.8, color='#cccccc', lw=0.8, ls='--')

# (d) transformer validation AUROC vs epoch (fold mean)
a = ax[1, 0]
for v, lab, c in TR:
    hs = T[v]
    n = min(len(h['epochs']) for h in hs)
    a.plot(np.arange(1, n + 1), np.mean([[e['val']['auroc'] for e in h['epochs'][:n]] for h in hs], 0), '-', color=c, lw=1.8, label=lab)
    a.plot(np.arange(1, n + 1), np.mean([[e['train']['auroc'] for e in h['epochs'][:n]] for h in hs], 0), ':', color=c, lw=1.2)
a.axhline(np.mean(rows[6]['auroc']), color=ORANGE, lw=1.5, ls='--')
a.text(1, np.mean(rows[6]['auroc']) - 0.025, 'unrolled network (10 layers), val', fontsize=7.5, color=TEXT)
a.set_xlabel('epoch'); a.set_ylabel('AUROC (solid = val, dotted = train)'); a.set_ylim(0.5, 1.0)
a.set_title('(d) transformer variants: AUROC per epoch (mean of folds)', loc='left', fontsize=10)
a.legend(frameon=False, fontsize=6.8, loc='upper left', bbox_to_anchor=(0.0, 0.93), ncol=2)
# (e) unrolled AUROC vs layer, with ADMM vs iterations
a = ax[1, 1]
nl = len(U[0]['layers'])
k = np.arange(1, nl + 1)
a.plot(k, np.mean([[L['val']['auroc'] for L in u['layers']] for u in U], 0), 'o-', color=ORANGE, lw=2, ms=5, mec='white', label='unrolled, val (per layer)')
a.plot(k, np.mean([[L['train']['auroc'] for L in u['layers']] for u in U], 0), ':', color=ORANGE, lw=1.4, label='unrolled, train')
it = np.arange(1, 51)
a.plot(it, np.mean([[a_['admm'][i - 1]['val']['auroc'] for i in it] for a_ in A], 0), '-', color=GRAY, lw=1.6, label='ADMM stopped after n iterations, val')
best_tr = max(rows[:6], key=lambda r: np.mean(r['auroc']))
a.axhline(np.mean(best_tr['auroc']), color=BLUE, lw=1.2, ls='--')
a.text(30, np.mean(best_tr['auroc']) - 0.025, f'best raw-input transformer variant', fontsize=7.5, color=TEXT)
for n in (10, 25):
    a.axvline(n, color='#dddddd', lw=1)
a.set_xlabel('eigendecomposition rounds (layers / ADMM iterations)'); a.set_ylim(0.5, 1.0)
a.set_title('(e) unrolled network per layer vs ADMM per iteration', loc='left', fontsize=10)
a.legend(frameon=False, fontsize=7, loc='lower right')

# 30 kb
P = list(csv.DictReader((ln for ln in open(f'{ROOT}/output/v019_30kb_protocol.tsv') if not ln.startswith('#')), delimiter='\t'))
M30 = [('windowed_transformer', 'windowed\ntransformer*', BLUE),
       ('unrolled_10_layers', 'unrolled\n(10 layers)', ORANGE), ('admm_10it', 'ADMM\n10 it.', '#b8b8b8'),
       ('admm_22it', 'ADMM\n22 it.', '#a0a0a0'), ('admm_25it', 'ADMM\n25 it.', GRAY)]


def g30(m, grp, key):
    return np.array([float(r[key]) for r in P if r['method'] == m and r['group'] == grp])


a = ax[1, 2]
x = np.arange(len(M30))
for j, (key, lab, off, hatch) in enumerate([('auroc', 'AUROC', -0.2, None), ('spearman', 'Spearman', 0.2, '//')]):
    for i, (m, _, c) in enumerate(M30):
        v = g30(m, 'val', key)
        a.bar(i + off, v.mean(), width=0.38, color=c, hatch=hatch, edgecolor='white', lw=0.5,
              yerr=v.std(ddof=1), error_kw=dict(ecolor='#555555', lw=1, capsize=2), label=lab if i == 1 else None)
        a.text(i + off, v.mean() + 0.03, f'{v.mean():.2f}', ha='center', fontsize=6.8, color=TEXT)
a.set_xticks(x); a.set_xticklabels([l for _, l, _ in M30], fontsize=7)
a.set_ylim(0, 1.25); a.set_ylabel('validation cells, folds 0–2')
a.text(0, -0.2, '* attention + pooled input + 300 kb ADMM context, 128-bin windows', transform=a.transAxes, fontsize=7, color=TEXT2)
a.set_title('(f) 30 kb chr21: AUROC / Spearman (hatched)', loc='left', fontsize=10)
a.legend(frameon=False, fontsize=7.5, loc='upper left', ncol=2)

# (g) transformer train/val loss per epoch
a = ax[2, 0]
for v, lab, c in TR[:3]:
    hs = T[v]; n = min(len(h['epochs']) for h in hs)
    a.plot(np.arange(1, n + 1), np.mean([[e['val']['loss'] for e in h['epochs'][:n]] for h in hs], 0), '-', color=c, lw=1.8, label=f'{lab}, val')
    a.plot(np.arange(1, n + 1), np.mean([[e['train']['loss'] for e in h['epochs'][:n]] for h in hs], 0), ':', color=c, lw=1.3, label=f'{lab}, train')
a.axhline(np.mean(rows[6]['val_loss']), color=ORANGE, lw=1.5, ls='--')
a.text(1, np.mean(rows[6]['val_loss']) * 1.12, 'unrolled network, val', fontsize=7.5, color=TEXT)
a.set_yscale('log'); a.set_xlabel('epoch'); a.set_ylabel('loss (log scale)')
a.set_title('(g) transformer variants: train / val loss per epoch', loc='left', fontsize=10)
a.legend(frameon=False, fontsize=6.8, loc='upper right', ncol=1)
# (h) unrolled train/val loss per step (protocol loss on the evaluation windows), mean over folds, layers concatenated
a = ax[2, 1]
g0 = 0
for li in range(nl):
    pr = np.array([u['layers'][li]['proto_loss_steps'] for u in U])          # folds x points x [step, train, val]
    st = pr[0, :, 0] + g0
    a.plot(st, pr[:, :, 1].mean(0), ':', color=ORANGE, lw=1.3, label='train cells' if li == 0 else None)
    a.plot(st, pr[:, :, 2].mean(0), '-', color=ORANGE, lw=1.8, label='validation cells' if li == 0 else None)
    a.axvline(g0, color='#eeeeee', lw=0.8)
    a.text(g0 + 30, 1.0, f'{U[0]["layers"][li]["target_iter"]}', transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=6.5, color=TEXT2)
    g0 += pr[0, -1, 0]
a.set_yscale('log'); a.set_xlabel('training step (layers concatenated; label = target ADMM iteration)')
a.set_ylabel('loss (log scale)')
a.set_title('(h) unrolled network: train / val loss per step', loc='left', fontsize=10, pad=12)
a.legend(frameon=False, fontsize=7.5)
# (i) 30 kb train vs val loss
a = ax[2, 2]
for i, (m, lab, c) in enumerate(M30):
    tl, vl = g30(m, 'train', 'loss').mean(), g30(m, 'val', 'loss').mean()
    a.plot([i, i], [tl, vl], color='#cccccc', lw=2)
    a.scatter([i], [tl], s=40, color='white', edgecolor=c, lw=1.8, zorder=3)
    a.scatter([i], [vl], s=40, color=c, zorder=3)
    a.text(i + 0.12, vl, f'{vl:.2f}', fontsize=7, va='center', color=TEXT)
a.set_xticks(x); a.set_xticklabels([l for _, l, _ in M30], fontsize=7); a.set_yscale('log')
a.set_ylabel('loss (log scale)'); a.set_title('(i) 30 kb: train (open) vs validation (filled) loss', loc='left', fontsize=10)
for a in ax.flat:
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
nf = min(r['n'] for r in rows)
fig.suptitle(f'Unrolled ADMM network vs attention / DNA / convolution surrogates (same folds, windows and metric code; '
             f'300 kb chr21: {nf} cell folds; 30 kb chr21: folds 0–2)', x=0.01, ha='left', fontsize=12)
fig.savefig(f'{ROOT}/output/v019_fig2_architecture_comparison.png', dpi=150)
print(open(f'{ROOT}/output/v019_fig2_architecture_comparison.tsv').read())
