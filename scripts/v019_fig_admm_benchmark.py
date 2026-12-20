"""v019 figure 4: how the unrolled network was benchmarked against ADMM stopped early, and why 10 and 22 / 25 iterations.

(a) ADMM accuracy vs iterations on three problems, with the network at its number of layers:
    300 kb chr21 (validation cells, transformer protocol; v019_300kb), 30 kb chr21 (held-out cells; v004 K10 fold 0),
    30 kb chr22 (test chromosome; v012 CV histories, ADMM run stopped at 22 iterations).
(b) accuracy vs wall-clock time on test chr22 (2 CPU threads): ADMM cumulative time from its iter_log, network from the
    measured per-layer inference time.
(c) the reasons for the two reference points.
Output: output/v019_fig4_admm_benchmark.png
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
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'xtick.color': TEXT2, 'ytick.color': TEXT2})

A = [json.load(open(p)) for p in sorted(glob.glob(f'{E}/v019_300kb/admm/fold*.json'))]
U = [json.load(open(p)) for p in sorted(glob.glob(f'{E}/v019_300kb/base/fold*.json'))]
g21 = json.load(open(f'{E}/v004_nn30kb/global_K10_dualfit/fold0/history.json'))['layers']
H = {v: json.load(open(f'{E}/v012_cv/val_{v}/history.json')) for v in ('chr18', 'chr19', 'chr20', 'chr21')}
adm22 = sorted((int(n), v) for n, v in H['chr18']['admm_test'].items())
fin = json.load(open(f'{E}/v012_cv/final_all4/history.json'))
net22 = np.array([L['test_chr22'] for L in fin['layers']])
import re  # noqa: E402
# per-layer inference time of the saved package (v013 predict --check on chr22, 2 threads)
sec_layer = [float(x) for x in re.findall(r'layer \d+/\d+ (\d+)s', open(f'{E}/v013_final_check.log').read())]


def cum_seconds(p):
    c, out = 0.0, []
    for x in csv.DictReader(open(p)):
        c += float(x['seconds']); out.append(c)
    return np.array(out)


t22 = cum_seconds(f'{E}/v006_admm_lean_iter22/chr22_30kb/high_resolution_instrumented/iter_log.csv')

fig = plt.figure(figsize=(17, 9.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.78], hspace=0.42, wspace=0.32)
# ---- (a) three problems
panels = []
a = fig.add_subplot(gs[0, 0])
it = np.arange(1, 151)
a.plot(it, np.mean([[x['admm'][i - 1]['val']['auroc'] for i in it] for x in A], 0), '-', color=GRAY, lw=2, label='ADMM, AUROC')
a.plot(it, np.mean([[x['admm'][i - 1]['val']['spearman'] for i in it] for x in A], 0), '--', color=GRAY, lw=1.6, label='ADMM, Spearman')
nl = len(U[0]['layers'])
a.plot(np.arange(1, nl + 1), np.mean([[L['val']['auroc'] for L in u['layers']] for u in U], 0), 'o-', color=ORANGE, ms=4, mec='white', lw=2, label='network, AUROC')
a.plot(np.arange(1, nl + 1), np.mean([[L['val']['spearman'] for L in u['layers']] for u in U], 0), 's--', color=ORANGE, ms=4, mec='white', lw=1.6, label='network, Spearman')
a.set_xscale('log'); a.set_title('(a1) 300 kb chr21, validation cells', loc='left', fontsize=10, pad=14)
a.set_ylabel('vs final ADMM tensor'); panels.append(a)
a = fig.add_subplot(gs[0, 1])
ts = [r['target_iter'] for r in g21[:-1]]
a.plot([t + 1 for t in ts] + [150], [r['admm_target_vs_final_near'] for r in g21], 'o-', color=GRAY, ms=4, lw=2, label='ADMM stopped after n iterations')
a.plot(np.arange(1, 11), [r['admm_same_eigs_vs_final_near'] for r in g21], 'o:', color=GRAY, ms=3, lw=1)
a.plot(np.arange(1, 11), [r['net_vs_final_near'] for r in g21], 'o-', color=ORANGE, ms=4, mec='white', lw=2, label='network after k layers')
a.set_xscale('log'); a.set_title('(a2) 30 kb chr21, held-out cells (fold 0)', loc='left', fontsize=10, pad=14)
a.set_ylabel('near-pair Spearman vs final'); panels.append(a)
a = fig.add_subplot(gs[0, 2])
a.plot([n for n, _ in adm22], [v[0] for _, v in adm22], 'o-', color=GRAY, ms=4, lw=2, label='ADMM, near Spearman')
a.plot([n for n, _ in adm22], [v[3] for _, v in adm22], 's--', color=GRAY, ms=4, lw=1.6, label='ADMM, AUROC')
a.plot(np.arange(1, len(net22) + 1), net22[:, 0], 'o-', color=ORANGE, ms=4, mec='white', lw=2, label='network, near Spearman')
a.plot(np.arange(1, len(net22) + 1), net22[:, 3], 's--', color=ORANGE, ms=4, mec='white', lw=1.6, label='network, AUROC')
a.set_xscale('log'); a.set_title('(a3) 30 kb chr22, test chromosome', loc='left', fontsize=10, pad=14)
a.set_ylabel('near-pair Spearman / AUROC vs final ADMM')
a.text(1.1, 0.45, 'ADMM run\nstopped at 22', fontsize=7.5, color=TEXT2, va='top'); panels.append(a)
for a in panels:
    for n, lab in ((10, '10'), (22, '22'), (25, '25')):
        a.axvline(n, color='#cfcfcf', lw=1, ls='-' if n == 10 else '--')
        a.text(n, 1.01, lab, transform=a.get_xaxis_transform(), ha={10: 'center', 22: 'right', 25: 'left'}[n], fontsize=7.5, color=TEXT2)
    a.set_xlabel('rounds (layers / iterations), log scale')
    a.set_ylim(0.2, 1.02); a.set_xticks([1, 2, 5, 10, 25, 50, 150]); a.set_xticklabels(['1', '2', '5', '10', '25', '50', '150'])
    a.legend(frameon=False, fontsize=7, loc='lower right')
# ---- (b) time
a = fig.add_subplot(gs[0, 3])
a.plot(t22[[n - 1 for n, _ in adm22]] / 60, [v[0] for _, v in adm22], 'o-', color=GRAY, ms=4, lw=2, label='ADMM (lean solver)')
tn = np.cumsum(sec_layer + [np.median(sec_layer)] * (len(net22) - len(sec_layer)))[:len(net22)] / 60
a.plot(tn, net22[:, 0], 'o-', color=ORANGE, ms=4, mec='white', lw=2, label='unrolled network')
for n in (10, 22):
    i = [m for m, _ in adm22].index(n)
    a.annotate(f'ADMM {n} it.\n{t22[n - 1] / 60:.0f} min', (t22[n - 1] / 60, adm22[i][1][0]), xytext=(6, -22),
               textcoords='offset points', fontsize=7.5, color=TEXT2)
a.annotate(f'9 layers\n{tn[8]:.1f} min', (tn[8], net22[8, 0]), xytext=(4, 8), textcoords='offset points', fontsize=7.5, color=TEXT)
a.text(0.98, 0.05, f'full 150-iteration ADMM ≈ {150 * np.median(np.diff(t22)) / 3600:.1f} h', transform=a.transAxes,
       ha='right', fontsize=7.5, color=TEXT2)
a.set_xlabel('wall-clock minutes, 2 CPU threads'); a.set_ylabel('test chr22 near-pair Spearman')
a.set_title('(b) accuracy vs time, test chr22', loc='left', fontsize=10, pad=14); a.set_ylim(0.2, 1.0)
a.legend(frameon=False, fontsize=7.5, loc='lower right', bbox_to_anchor=(1, 0.1))
panels.append(a)
for a in panels:
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
# ---- (c) why
a = fig.add_subplot(gs[1, :]); a.axis('off')
r300 = {n: np.mean([x['admm'][n - 1]['val']['auroc'] for x in A]) for n in (10, 22, 25)}
un = np.mean([u['layers'][-1]['val']['auroc'] for u in U])
i10 = [m for m, _ in adm22].index(10); i22 = [m for m, _ in adm22].index(22)
txt = [
    ('(c)  Why these two reference points', TEXT, 11.5, 'normal'),
    ('ADMM stopped at 10 iterations = equal compute.', BLUE, 10, 'bold'),
    ('  Each network layer is one global eigendecomposition round, the same expensive operation as one ADMM iteration (chr22: '
     f'≈{np.median(sec_layer):.0f} s per layer vs ≈{np.median(np.diff(t22)):.0f} s per ADMM iteration). The network has 10 layers '
     '(9 used), so ADMM given the same 10 rounds is the fair "same budget" baseline.', TEXT, 9, 'normal'),
    (f'  Result: the network is far ahead at equal compute. Test chr22 near Spearman {net22[8, 0]:.3f} vs {adm22[i10][1][0]:.3f}, '
     f'AUROC {net22[8, 3]:.3f} vs {adm22[i10][1][3]:.3f}; 300 kb chr21 AUROC {un:.3f} vs {r300[10]:.3f}.', TEXT, 9, 'normal'),
    ('ADMM stopped at 22 (≈25) iterations = where plain ADMM catches up.', PURPLE, 10, 'bold'),
    ('  On chr21 (30 kb) the network reached 0.94 near-pair Spearman after 7 layers, which ADMM needs about 22 iterations for '
     '(X_19 0.915, X_25 0.957). So the chr22 reference ADMM run was stopped at 22 iterations (v006_admm_lean_iter22); it is the '
     '"how many iterations does the network save" baseline.', TEXT, 9, 'normal'),
    (f'  Result: on test chr22 the 9-layer network ({net22[8, 0]:.3f}) matches ADMM at 19 iterations ({adm22[[m for m, _ in adm22].index(19)][1][0]:.3f}) and is just below '
     f'ADMM at 22 ({adm22[i22][1][0]:.3f}); i.e. 9 rounds instead of ~20, about {t22[18] / 60 / tn[8]:.0f}× faster than ADMM to equal accuracy.', TEXT, 9, 'normal'),
    ('  25 iterations is not available on chr22 (its run stops at 22). Where all snapshots exist it is shown: 300 kb chr21 ADMM '
     f'AUROC at 22 / 25 iterations {r300[22]:.3f} / {r300[25]:.3f} vs network {un:.3f}; 30 kb chr21 X_25 = 0.957 near Spearman vs network 0.942. '
     'ADMM past ~25 iterations is closer to its own final tensor than the network is.', TEXT, 9, 'normal'),
]
import textwrap  # noqa: E402
y = 0.97
for t, c, fs, fw in txt:
    t = '\n  '.join(textwrap.wrap(t, 205)) if fs < 10 else t
    a.text(-0.07, y, t, color=c, fontsize=fs, fontweight=fw, va='top', transform=a.transAxes, linespacing=1.4)
    y -= 0.075 * (t.count('\n') + 1) + 0.035
fig.suptitle('Benchmarking the unrolled network against ADMM stopped early', x=0.01, ha='left', fontsize=12.5)
fig.savefig(f'{ROOT}/output/v019_fig4_admm_benchmark.png', dpi=150, bbox_inches='tight')
print('wrote output/v019_fig4_admm_benchmark.png')
