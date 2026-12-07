"""v011: why is the v008 network's Spearman high on near pairs (|i-j|<128) and low on all pairs?

For a test (chr22) and a train (chr18) chromosome: forward the local v008 model (train chr18+19+21), then, per
log2 distance band of |i-j| and over unobserved pairs (mean over cells), Spearman vs the final ADMM tensor of
  - the network after all layers,
  - ADMM stopped early (the run's last snapshot: chr22 iteration 21, chr18 iteration 50 = the deepest network target),
  - ADMM stopped at 10 iterations,
  - a distance-only predictor (-|i-j|),
plus the spread of the final tensor within the band. Also: the near/all metrics of the distance-only predictor, and the
share of 'all' pairs falling in each band.

Output: output/v011_near_vs_all_by_band.tsv, output/v011_near_vs_all_summary.tsv, output/v011_near_vs_all_by_band.png
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
import v008_global_multichrom as V  # noqa: E402
from lrtc_model import slog  # noqa: E402

E = os.environ.get('TFL_EXT', 'data')
OUT = os.path.join(ROOT, 'output')
torch.set_num_threads(2)
M = torch.load(f'{E}/v008_multichrom_local/model.pt', weights_only=False)
NPB = 30000  # pairs per band
rows_band, rows_sum = [], []

PLOT_ONLY = '--plot_only' in sys.argv   # redraw the figure from output/v011_near_vs_all_by_band.tsv
if PLOT_ONLY:
    for ln in open(f'{OUT}/v011_near_vs_all_by_band.tsv'):
        if ln.startswith(('#', 'chrom')):
            continue
        f = ln.rstrip('\n').split('\t')
        rows_band.append([f[0], int(f[1]), int(f[2])] + [float(x) for x in f[3:]])
for name, admm_t in (() if PLOT_ONLY else (('chr22', 21), ('chr18', 50))):
    t0 = time.time()
    ch = V.Chrom(name)
    fs = V.FaithfulDev(ch.I)
    layers = nn.ModuleList([V.Layer(1.0, M['args']['hidden'], True) for _ in range(M['n_layers'])])
    layers.load_state_dict(M['layers'])
    for k, layer in enumerate(layers):
        V.step_forward(ch, fs, layer, M['coefs'][k])
    Xn = ch.X.numpy()
    print(name, 'forward', f'{time.time() - t0:.0f}s', flush=True)
    fin = V.load_final(name)
    Xa = ch.run.X(admm_t)
    X10 = ch.run.X(9) if ch.run.has_snapshot(9) else None
    om = np.zeros((ch.I, ch.N, ch.N), bool); om[tuple(x.numpy() for x in ch.idx)] = True
    lo, hi = ch.lo, ch.hi
    r = np.random.default_rng(2)

    def spear(a, b):
        return float(spearmanr(a, b)[0]) if len(a) > 50 else np.nan

    # distance-only predictor on the v008 near / all evaluation pairs
    for s in ('near', 'all'):
        pi, pj = ch.pairs[s]
        d = -(pj - pi).astype(float)
        vals = [spear(d[ch.unobs[s][c]], ch.fin[s][c][ch.unobs[s][c]]) for c in range(ch.I)]
        rows_sum.append((name, s, 'distance_only', np.nanmean(vals)))
    off_all = ch.pairs['all'][1] - ch.pairs['all'][0]

    b = 0
    while 2 ** b < hi - lo:
        a0, a1 = 2 ** b, min(2 ** (b + 1), hi - lo)
        i = r.integers(lo, hi, NPB * 2); j = i + r.integers(a0, a1, NPB * 2); k = j < hi
        i, j = i[k][:NPB], j[k][:NPB]
        res = {m: [] for m in ('network', f'admm_{admm_t + 1}it', 'admm_10it', 'distance_only')}
        sd, sdn, small = [], [], []
        for c in range(ch.I):
            u = ~om[c, j, i] & ~om[c, i, j]
            f = slog(torch.from_numpy(np.asarray(fin[c])[i, j][u].astype(np.float32))).numpy()
            res['network'].append(spear(slog(torch.from_numpy(Xn[c][i, j][u])).numpy(), f))
            res[f'admm_{admm_t + 1}it'].append(spear(slog(torch.from_numpy(Xa[c][i, j][u])).numpy(), f))
            if X10 is not None:
                res['admm_10it'].append(spear(slog(torch.from_numpy(X10[c][i, j][u])).numpy(), f))
            res['distance_only'].append(spear(-(j - i)[u].astype(float), f))
            sd.append(f.std()); sdn.append(slog(torch.from_numpy(Xn[c][i, j][u])).numpy().std())
            small.append(np.mean(np.abs(f) < 0.01))
        share = float(np.mean((off_all >= a0) & (off_all < a1)))
        rows_band.append([name, a0, a1 - 1, share] + [np.nanmean(v) if v else np.nan for v in res.values()]
                         + [np.mean(sd), np.mean(sdn), np.mean(small)])
        print(rows_band[-1], flush=True)
        b += 1
    del ch, Xn, Xa, X10, om

if not PLOT_ONLY:
  hdr = ['chrom', 'band_lo', 'band_hi', 'share_of_all_pairs', 'sp_network', 'sp_admm_last', 'sp_admm_10it',
         'sp_distance_only', 'sd_final_slog', 'sd_network_slog', 'frac_final_abs_lt_0.01']
  with open(f'{OUT}/v011_near_vs_all_by_band.tsv', 'w') as fh:
      fh.write('# per log2 band of |i-j| (bins, 30 kb), unobserved pairs, mean over cells; sp_* = Spearman of slog vs final '
               'ADMM; sp_admm_last = chr22 iteration 21 / chr18 iteration 50 (deepest network target)\n')
      fh.write('\t'.join(hdr) + '\n')
      for row in rows_band:
          fh.write('\t'.join(str(x) if isinstance(x, (str, int, np.integer)) else f'{x:.4f}' for x in row) + '\n')
  with open(f'{OUT}/v011_near_vs_all_summary.tsv', 'w') as fh:
      fh.write('chrom\tpairs\tpredictor\tspearman_unobs\n')
      for row in rows_sum:
          fh.write(f'{row[0]}\t{row[1]}\t{row[2]}\t{row[3]:.4f}\n')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
styles = [(4, 'network (10 layers)', '#257de0', '-'), (5, 'ADMM, last snapshot', '#f47230', '-'),
          (6, 'ADMM, 10 iterations', '#f47230', ':'), (7, 'distance only (−|i−j|)', '#666666', '--')]
for a, name in zip(ax, ('chr22', 'chr18')):
    R = [x for x in rows_band if x[0] == name]
    xs = np.arange(len(R))
    for col, lab, c, ls in styles:
        if name == 'chr22' and col == 5:
            lab = 'ADMM, 22 iterations'
        if name == 'chr18' and col == 5:
            lab = 'ADMM, 51 iterations (deepest target)'
        a.plot(xs, [x[col] for x in R], ls, color=c, lw=2, marker='o', ms=5, mec='white', mew=1.2, label=lab)
    a.axvspan(-0.5, 6.5, color='#f2f2f2', zorder=0)
    a.text(0, 0.03, 'near band (|i−j|<128)', fontsize=8, color='#666666')
    a.set_xticks(xs)
    a.set_xticklabels([f'{x[1]}–{x[2]}\n{100 * x[3]:.0f}%' for x in R], fontsize=7)
    a.set_xlabel('|i−j| band, bins of 30 kb  (second line: share of the "all" pairs)', fontsize=9)
    a.set_title(f'{name} ({"test" if name == "chr22" else "train"})', loc='left', fontsize=10)
    a.grid(color='#eeeeee', lw=0.8); a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    a.legend(frameon=False, fontsize=8, loc='center left', bbox_to_anchor=(0.0, 0.45))
ax[0].set_ylabel('Spearman vs final ADMM, within band')
ax[0].set_ylim(-0.1, 1.0)
fig.suptitle('Within-band Spearman of slog values on unobserved pairs (mean over cells)', x=0.01, ha='left', fontsize=11)
fig.tight_layout()
fig.savefig(f'{OUT}/v011_near_vs_all_by_band.png', dpi=150)
print(open(f'{OUT}/v011_near_vs_all_summary.tsv').read()) if not PLOT_ONLY else None
