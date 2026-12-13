"""Visualize FLAMINGO's backbone matrix completion (the step after tensor completion).

At each gradient iteration t FLAMINGO holds 3D coordinates P_t (161 x 3); P_t P_t^T is the
completed rank-3 Gram matrix. We show it as contact frequency IF_t = dist(P_t)^-4,
the inverse of the PD = IF^-0.25 conversion used to build FLAMINGO's input, so it is
on the same scale as the tensor-completion output.

Column 1: FLAMINGO's input = completed tensor slice, only the entries FLAMINGO samples (Omega).
Then iterations 1, 25, 50, 75, 100, 125, 150 and the final iteration. A cell that has already
converged keeps its final coordinates. Bins with no reads in any cell are grey (they are
dropped by FLAMINGO).

Usage: python plot_flamingo_progression.py --trace <dir> --if_dir <low_res_contact_maps_FLAMINGO> --out <png> [--cell 1]
"""
import argparse, glob, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial.distance import pdist, squareform

p = argparse.ArgumentParser()
p.add_argument('--trace', required=True); p.add_argument('--if_dir', required=True)
p.add_argument('--out', required=True); p.add_argument('--cell', type=int, default=1)
p.add_argument('--table', default=None)
a = p.parse_args()

cells = sorted(int(re.findall(r'P_Cell_(\d+)', f)[0]) for f in glob.glob(f'{a.trace}/P_Cell_*.tsv.gz'))
steps = [1, 25, 50, 75, 100, 125, 150]

def load(c):
    df = np.loadtxt(f'{a.trace}/P_Cell_{c}.tsv.gz', skiprows=1)
    T = int(df[:, 0].max()); n = int(df[:, 1].max())
    P = df[:, 2:5].reshape(T, n, 3)
    IF = np.loadtxt(f'{a.if_dir}/IF_Cell_{c}.txt.gz')
    om = np.loadtxt(f'{a.trace}/omega_Cell_{c}.tsv', dtype=int) - 1
    log = np.loadtxt(f'{a.trace}/log_Cell_{c}.tsv', skiprows=1, ndmin=2)  # iter, coord_change, loss, rel_fit_err
    return P, IF, om, log

def to_if(P):
    D = squareform(pdist(P))
    with np.errstate(divide='ignore'):
        m = D ** -4.0
    np.fill_diagonal(m, np.nan)
    return m

data = {c: load(c) for c in cells}
n = next(iter(data.values()))[0].shape[1]
valid = ~np.all(np.isnan(next(iter(data.values()))[1]), axis=0)          # bins with any completed IF
mask2 = np.outer(valid, valid) & ~np.eye(n, dtype=bool)

def dens(m):  # % of the full n x n matrix (incl. empty bins) that is a contact
    return float(np.nansum(np.where(mask2, m, 0) >= 1) / n ** 2)

def omega_mat(IF, om):
    m = np.full((n, n), np.nan); m[om[:, 0], om[:, 1]] = IF[om[:, 0], om[:, 1]]
    m[om[:, 1], om[:, 0]] = IF[om[:, 0], om[:, 1]]
    return m

col_titles = ['FLAMINGO input\n(sampled Ω entries)'] + [f'Iter {s}' for s in steps] + ['Final']
cell_cols, pop_cols, cell_d, pop_d = [], [], [], []
per_cell_d = {c: [] for c in cells}
for k, title in enumerate(col_titles):
    mats = {}
    for c, (P, IF, om, log) in data.items():
        if k == 0: m = omega_mat(IF, om)
        else:
            t = len(P) if title == 'Final' else min(steps[k - 1], len(P))
            m = to_if(P[t - 1])
        m[~mask2] = np.nan
        mats[c] = m; per_cell_d[c].append(dens(m))
    cell_cols.append(mats[a.cell]); cell_d.append(per_cell_d[a.cell][-1])
    pop = np.nanmean(np.stack([np.nan_to_num(m, nan=0) if k == 0 else m for m in mats.values()]), 0)
    pop[~mask2] = np.nan
    pop_cols.append(pop); pop_d.append(np.mean([per_cell_d[c][-1] for c in cells]))

if a.table:
    with open(a.table, 'w') as fh:
        fh.write('flamingo_cell\titerations\tfinal_rel_fit_err\t' + '\t'.join(t.replace('\n', ' ') for t in col_titles) + '\n')
        for c in cells:
            fh.write(f'Cell_{c}\t{len(data[c][3])}\t{data[c][3][-1, 3]:.4f}\t' +
                     '\t'.join(f'{100*v:.2f}' for v in per_cell_d[c]) + '\n')
        fh.write('mean_per_cell\t\t\t' + '\t'.join(f'{100*v:.2f}' for v in pop_d) + '\n')

tf = lambda m: np.log10(1 + np.clip(m, 0, None))
cmap = plt.get_cmap('Reds').copy(); cmap.set_bad('0.82')
vc = np.nanpercentile(tf(cell_cols[0]), 99.5); vp = np.nanpercentile(tf(cell_cols[0]), 99.5)
nc = len(col_titles)
fig = plt.figure(figsize=(2.25 * nc, 8.8))
gs = GridSpec(3, nc + 1, height_ratios=[1, 1, 0.95], width_ratios=[1] * nc + [0.06], hspace=0.38, wspace=0.08)
for j in range(nc):
    for r, (m, d) in enumerate([(cell_cols[j], cell_d[j]), (pop_cols[j], pop_d[j])]):
        ax = fig.add_subplot(gs[r, j])
        im = ax.imshow(tf(m), cmap=cmap, vmin=0, vmax=vc, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(col_titles[j] + (f' (iter {len(data[a.cell][0])})' if col_titles[j] == 'Final' else ''), fontsize=10)
        ax.set_xlabel(f'{100*d:.1f}% contacts', fontsize=8.5, labelpad=2)
        if j == 0: ax.set_ylabel([f'Cell {a.cell}', f'Population (mean of {len(cells)})'][r], fontsize=10)
        if j == nc - 1:
            cb = fig.colorbar(im, cax=fig.add_subplot(gs[r, nc])); cb.set_label('log10(1 + IF)', fontsize=8)
            cb.ax.tick_params(labelsize=7)

ax = fig.add_subplot(gs[2, 1:(nc + 1) // 2]); ax2 = fig.add_subplot(gs[2, (nc + 1) // 2 + 1:nc])
for c in cells:
    lg = data[c][3]
    ax.plot(lg[:, 0], lg[:, 3], color='#c0392b' if c == a.cell else '0.75', lw=2 if c == a.cell else 0.8,
            zorder=3 if c == a.cell else 1)
ax.set_yscale('log'); ax.set_xlabel('FLAMINGO iteration'); ax.set_ylabel('relative error on Ω')
ax.set_title(f'Fit to sampled entries (red: Cell {a.cell}, grey: other cells)', fontsize=9.5)
xs = [0] + steps + [max(len(d[0]) for d in data.values()) + 10]
ax2.plot(xs[1:-1], 100 * np.array(cell_d[1:-1]), 'o-', color='#c0392b', label=f'Cell {a.cell}')
ax2.plot(xs[1:-1], 100 * np.array(pop_d[1:-1]), 'o-', color='#2c3e50', label='Population (mean per cell)')
ax2.axhline(100 * cell_d[0], color='#c0392b', ls='--', lw=1, label=f'Cell {a.cell}, input Ω')
ax2.axhline(100 * pop_d[0], color='#2c3e50', ls='--', lw=1, label='Population, input Ω')
ax2.set_xlabel('FLAMINGO iteration'); ax2.set_ylabel('% of matrix entries ≥ 1')
ax2.set_title('Density of the completed map', fontsize=9.5); ax2.legend(fontsize=7.5, frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.62))
for x in (ax, ax2): x.spines[['top', 'right']].set_visible(False)
fig.suptitle('FLAMINGO backbone matrix completion after tensor completion, K562 chr21, 300 kb bins '
             '(IF = distance$^{-4}$)', fontsize=13, y=0.995)
fig.savefig(a.out, dpi=160, bbox_inches='tight')
print('wrote', a.out)
for t, dc, dp in zip(col_titles, cell_d, pop_d): print(f'{t.splitlines()[0]:>16}: cell {100*dc:.2f}%  pop {100*dp:.2f}%')
