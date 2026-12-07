"""v019 figure 3: how the unrolled architecture was found, by varying the unfolding hyperparameters.

Top row, the actual 30 kb development path (chr21 held-out cells, then chromosome CV):
  (a) per-layer held-out near-pair Spearman for the successive designs: 2-layer pilot, 7 layers with the fixed ADMM dual
      rule, 10 layers with the fitted dual rule (folds 0-2), vs ADMM stopped after the same number of iterations
  (b) depth K chosen by 4-fold chromosome CV (v012): validation near-pair Spearman per layer, K_cv = argmax of the mean
  (c) the design steps and their held-out scores
Bottom rows, a controlled sweep at 300 kb chr21 (v019_run_sweep.sh: one knob changed at a time from the chosen
configuration, 5 cell folds, transformer protocol): spectral rule / MLP width, learning rate, steps per layer, dual
update rule, layer schedule (depth and target iterations); validation AUROC (bars, mean +- sd over folds) and
validation loss (numbers); (i) per-layer validation AUROC of the schedules.
Output: output/v019_fig3_hparam_search.png, output/v019_fig3_hparam_sweep_300kb.tsv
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
TEXT, TEXT2, GRID = '#191919', '#555555', '#eeeeee'
BLUE, ORANGE, GREEN, GRAY, PURPLE = '#257de0', '#f47230', '#00b894', '#8c8c8c', '#6a4ce2'
LIGHT = '#f7c6ab'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'xtick.color': TEXT2, 'ytick.color': TEXT2})


def load(name):
    return [json.load(open(p)) for p in sorted(glob.glob(f'{E}/v019_300kb/{name}/fold*.json'))]


S = {n: load(n) for n in ('base', 'no_mlp', 'h4', 'h64', 'lr003', 'lr01', 'lr1', 'steps20', 'steps150', 'fixed_dual',
                          'K5', 'K7', 'K15', 'sched_linear')}
S = {n: v for n, v in S.items() if v}
nb = len(S['base'])


def stat(n, key='auroc', folds=None):
    v = [r['layers'][-1]['val'][key] for r in S[n] if folds is None or r['fold'] in folds]
    return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else 0.0), len(v)


common = set.intersection(*[{r['fold'] for r in v} for v in S.values()])   # compare on the folds every config has
with open(f'{ROOT}/output/v019_fig3_hparam_sweep_300kb.tsv', 'w') as fh:
    fh.write(f'# 300 kb chr21 unrolled network sweep, final layer, validation cells; folds used = {sorted(common)}\n')
    fh.write('config\tn_folds\tval_auroc\tval_auroc_sd\tval_spearman\tval_loss\ttrain_loss\tn_params\n')
    for n in S:
        m, s, k = stat(n, folds=common)
        sp = stat(n, 'spearman', common)[0]; vl = stat(n, 'loss', common)[0]
        tl = np.mean([r['layers'][-1]['train']['loss'] for r in S[n] if r['fold'] in common])
        fh.write(f'{n}\t{k}\t{m:.4f}\t{s:.4f}\t{sp:.4f}\t{vl:.4f}\t{tl:.4f}\t{S[n][0]["n_params"]}\n')

fig = plt.figure(figsize=(17, 13))
gs = fig.add_gridspec(3, 5, height_ratios=[1.05, 0.9, 0.9], hspace=0.6, wspace=0.45)
# ---- (a) 30 kb development path
a = fig.add_subplot(gs[0, :2])
V = f'{E}/v004_nn30kb'
pil = json.load(open(f'{V}/global_pilot/history.json'))['layers']
k7 = json.load(open(f'{V}/global_K7/history.json'))['layers']
k10 = [json.load(open(f'{V}/global_K10_dualfit/fold{f}/history.json'))['layers'] for f in (0, 1, 2)]
a.plot(np.arange(1, 11), [r['admm_same_eigs_vs_final_near'] for r in k10[0]], 'o:', color=GRAY, ms=4, lw=1.4,
       label='ADMM stopped after k iterations (equal compute)')
a.plot(np.arange(1, 3), [r['net_vs_final_near'] for r in pil], 'D-', color='#9b85f0', ms=6, lw=1.6, label='1. pilot: 2 layers, 30 steps')
a.plot(np.arange(1, 8), [r['net_vs_final_near'] for r in k7], 's-', color=PURPLE, ms=5, lw=1.8,
       label='2. 7 layers, fixed ADMM dual rule D ← (D + s(M−X))/ρ^s')
for f, L in enumerate(k10):
    a.plot(np.arange(1, 11), [r['net_vs_final_near'] for r in L], 'o-', color=ORANGE, ms=4, lw=2 if f == 0 else 1, alpha=1 if f == 0 else 0.6,
           mec='white', label='3. 10 layers, dual update fitted to ADMM\'s dual (folds 0–2)' if f == 0 else None)
a.annotate('fixed dual rule drifts:\nlayers 6–7 get worse', (6, k7[5]['net_vs_final_near']), xytext=(7.6, 0.56),
           fontsize=7.5, color=TEXT2, arrowprops=dict(arrowstyle='-', color='#bbbbbb'))
a.set_xlabel('layer k'); a.set_ylabel('held-out cells, near-pair Spearman vs final')
a.set_xticks(range(1, 11)); a.set_ylim(0.35, 1.0)
a.set_title('(a) 30 kb chr21: successive designs, per layer', loc='left', fontsize=10)
a.legend(frameon=False, fontsize=7.3, loc='lower right')
# ---- (b) depth by chromosome CV
a = fig.add_subplot(gs[0, 2:4])
R = list(csv.DictReader(open(f'{ROOT}/output/v012_cv_per_layer.tsv'), delimiter='\t'))
COL = {'chr18': BLUE, 'chr19': PURPLE, 'chr20': ORANGE, 'chr21': GREEN}
folds = sorted({r['fold_val'] for r in R})
vals = {}
for v in folds:
    rr = [r for r in R if r['fold_val'] == v]
    vals[v] = np.array([float(r['val_near']) for r in rr])
    a.plot(np.arange(1, len(rr) + 1), vals[v], '-', color=COL[v], lw=1.2, alpha=0.8, label=f'validate on {v}')
mean = np.mean([vals[v] for v in folds], 0)
a.plot(np.arange(1, len(mean) + 1), mean, 'o-', color=TEXT, lw=2.2, ms=5, mec='white', label='mean of the 4 folds')
tst = np.mean([[float(r['test_chr22_near']) for r in R if r['fold_val'] == v] for v in folds], 0)
a.plot(np.arange(1, len(tst) + 1), tst, '--', color=GRAY, lw=1.6, label='test chr22 (not used for choice)')
kcv = int(np.argmax(mean)) + 1
a.axvline(kcv, color='#bbbbbb', lw=1); a.text(kcv + 0.1, 0.96, f'K_cv = {kcv}', fontsize=8, color=TEXT2)
a.set_xlabel('layers used, K'); a.set_ylabel('near-pair Spearman vs final')
a.set_xticks(range(1, len(mean) + 1)); a.set_ylim(0.25, 1.0)
a.set_title('(b) depth chosen by 4-fold chromosome CV (30 kb)', loc='left', fontsize=10)
a.legend(frameon=False, fontsize=7.3, loc='lower right')
# ---- (c) design steps
a = fig.add_subplot(gs[0, 4]); a.axis('off')
steps = [('windowed transformer, 30 kb', 'Spearman 0.03', 'cannot see global FFT + eigh'),
         ('global layer = exact t-SVT step', 'pilot 2 layers', 'learned τ_k + MLP; 0.61'),
         ('7 layers, fixed dual rule', 'peak 0.83, ends 0.79', 'dual drifts from ADMM\'s'),
         ('10 layers, fitted dual', '0.942 (folds 0–2)', '≈ ADMM 22 iterations'),
         ('chromosome split, 4-fold CV', f'K = {kcv}', 'test chr22 0.81 ± 0.03'),
         ('final: train chr18–21', 'test chr22 0.803', 'AUROC 0.952')]
a.set_title('(c) design steps (held-out score)', loc='left', fontsize=10)
for i, (s1, s2, s3) in enumerate(steps):
    y = 0.95 - i * 0.165
    a.text(0, y, f'{i}. {s1}', fontsize=8.2, color=TEXT, fontweight='bold', transform=a.transAxes, va='top')
    a.text(0.06, y - 0.06, f'{s2};  {s3}', fontsize=7.6, color=TEXT2, transform=a.transAxes, va='top')

# ---- 300 kb sweep panels
groups = [('(d) spectral rule', [('no_mlp', 'τ only\n(no MLP)'), ('h4', 'MLP 4'), ('base', 'MLP 16'), ('h64', 'MLP 64')]),
          ('(e) learning rate', [('lr003', '0.003'), ('lr01', '0.01'), ('base', '0.03'), ('lr1', '0.1')]),
          ('(f) Adam steps per layer', [('steps20', '20'), ('base', '60'), ('steps150', '150')]),
          ('(g) dual update', [('fixed_dual', 'fixed\nADMM rule'), ('base', 'fitted\n(a_k, c_k)')]),
          ('(h) layer schedule', [('K5', 'K5'), ('K7', 'K7'), ('base', 'K10'), ('sched_linear', 'K10\nlinear'), ('K15', 'K15')])]
for gi, (title, items) in enumerate(groups):
    a = fig.add_subplot(gs[1, gi])
    items = [(n, l) for n, l in items if n in S]
    for i, (n, l) in enumerate(items):
        m, s, k = stat(n, folds=common)
        a.bar(i, m, width=0.65, color=ORANGE if n == 'base' else LIGHT, yerr=s, error_kw=dict(ecolor='#555555', lw=1, capsize=2))
        a.text(i, m + s + 0.006, f'{m:.3f}', ha='center', fontsize=7.2, color=TEXT)
        a.text(i, 0.705, f'loss\n{stat(n, "loss", common)[0]:.2f}', ha='center', fontsize=6.8, color=TEXT2)
    a.set_xticks(range(len(items))); a.set_xticklabels([l for _, l in items], fontsize=7.5)
    a.set_ylim(0.7, 1.0); a.set_title(title, loc='left', fontsize=10)
    if gi == 0:
        a.set_ylabel('validation AUROC, 300 kb\n(numbers at bottom: val loss)')
# ---- (i) per-layer curves of the schedules
a = fig.add_subplot(gs[2, :2])
SCH = [('K5', '#f7c6ab'), ('K7', '#f4a070'), ('base', ORANGE), ('sched_linear', PURPLE), ('K15', '#a8430f')]
for n, c in SCH:
    if n not in S:
        continue
    tk = [L['target_iter'] for L in S[n][0]['layers']]
    y = np.mean([[L['val']['auroc'] for L in r['layers']] for r in S[n] if r['fold'] in common], 0)
    a.plot(np.arange(1, len(tk) + 1), y, 'o-', color=c, ms=4, lw=1.8, mec='white',
           label=f'{"K10 (chosen)" if n == "base" else n}: t = {",".join(map(str, tk[:-1]))},149')
a.set_xlabel('layer k'); a.set_ylabel('validation AUROC, 300 kb'); a.set_ylim(0.7, 1.0)
a.set_title('(i) per-layer validation AUROC for each layer schedule', loc='left', fontsize=10)
a.legend(frameon=False, fontsize=7, loc='lower right')
# ---- (j) learned thresholds of all folds vs ADMM (300 kb, chosen config)
a = fig.add_subplot(gs[2, 2:4])
for r in S['base']:
    tk = [L['target_iter'] for L in r['layers']][:-1]
    a.semilogy(range(1, len(tk) + 1), [L['tau'] for L in r['layers'][:-1]], '-', color=ORANGE, lw=1, alpha=0.7)
a.semilogy(range(1, len(tk) + 1), [L['tau_admm'] for L in S['base'][0]['layers'][:-1]], 'o--', color=GRAY, lw=1.6, ms=4, label='ADMM threshold at t_k')
a.plot([], [], '-', color=ORANGE, label='learned τ_k (each fold)')
a.set_xticks(range(1, len(tk) + 1)); a.set_xticklabels([f'{i}\n({t})' for i, t in enumerate(tk, 1)], fontsize=7.5)
a.set_xlabel('layer k (target iteration)'); a.set_ylabel('threshold')
a.set_title('(j) 300 kb: learned thresholds, all folds', loc='left', fontsize=10)
a.legend(frameon=False, fontsize=7.5)
# ---- (k) takeaways
a = fig.add_subplot(gs[2, 4]); a.axis('off')
tk_ = {n: stat(n, folds=common)[0] for n in S}
g = lambda n: tk_.get(n, np.nan)
lines = ['(k) what the sweep shows (300 kb, val AUROC)',
         f'eigenvalue MLP: {g("base"):.3f} vs τ only {g("no_mlp"):.3f}',
         f'dual rule: fitted {g("base"):.3f} vs fixed {g("fixed_dual"):.3f}',
         f'MLP width 4 / 16 / 64: {g("h4"):.3f} / {g("base"):.3f} / {g("h64"):.3f}',
         f'lr 0.003 / 0.01 / 0.03 / 0.1: {g("lr003"):.3f} / {g("lr01"):.3f} / {g("base"):.3f} / {g("lr1"):.3f}',
         f'steps 20 / 60 / 150: {g("steps20"):.3f} / {g("base"):.3f} / {g("steps150"):.3f}',
         f'layers 5 / 7 / 10 / 15: {g("K5"):.3f} / {g("K7"):.3f} / {g("base"):.3f} / {g("K15"):.3f}',
         'orange = configuration fixed at 30 kb before this sweep']
better = [lab for n, lab in (('steps150', '150 steps'), ('K15', '15 layers'), ('lr1', 'lr 0.1'), ('h4', 'MLP 4')) if g(n) > g('base')]
if better:
    lines += ['beat it here: ' + ', '.join(better), '→ layers are under-trained more than under-sized']
lines += [f'folds compared: {len(common)} of 5 (same folds for every bar)']
for i, t in enumerate(lines):
    a.text(0, 0.97 - i * 0.092, t, fontsize=8.6 if i == 0 else 7.6, color=TEXT if i == 0 else TEXT2,
           transform=a.transAxes, va='top')
for a in fig.axes:
    if a.axison:
        a.grid(color=GRID, lw=0.8, axis='y'); a.set_axisbelow(True)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
fig.suptitle('How the unrolled architecture was found: hyperparameters varied during the unfolding', x=0.01, ha='left', fontsize=12.5)
fig.savefig(f'{ROOT}/output/v019_fig3_hparam_search.png', dpi=150, bbox_inches='tight')
print(open(f'{ROOT}/output/v019_fig3_hparam_sweep_300kb.tsv').read())
