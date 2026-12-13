"""Visualize how Tensor-FLAMINGO's low-rank tensor completion (ADMM, 150 iterations)
fills in the chr21 scHi-C tensor.

Row 1: one cell (original observed contacts, then the completed slice at ADMM time
       steps 1, 25, 50, 75, 100, 125, 150).
Row 2: population level (mean over all cells of the same).
Bottom: density (fraction of matrix entries that count as a contact, i.e. value >= 1,
        the cutoff Extract_matrix_from_LRTC.py uses before FLAMINGO) at every iteration.

Usage: python plot_lrtc_progression.py --inst <..._instrumented dir> --out <png> [--cell 1]
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

p = argparse.ArgumentParser()
p.add_argument('--inst', required=True)
p.add_argument('--out', required=True)
p.add_argument('--cell', type=int, default=1, help='cell number as in RawCount_Cell_<n>.txt')
p.add_argument('--res_label', default='300 kb')
p.add_argument('--curve_all', action='store_true', help='read every snapshot for the density curve')
a = p.parse_args()

meta = json.load(open(os.path.join(a.inst, 'meta.json')))
N, I = meta['N'], meta['I']
files = meta['files']
ci = files.index(f'RawCount_Cell_{a.cell}.txt')
iu = np.triu_indices(N)
CUT = 1.0

def full(v):
    m = np.zeros((N, N), np.float32)
    m[iu] = v
    m.T[iu] = v
    return m

# original observed entries (linearly transformed counts, the values LRTC sees)
z = np.load(os.path.join(a.inst, 'input_sparse.npz'))
obs = np.zeros((I, N, N), np.float32)
obs[z['idx'][:, 0], z['idx'][:, 1], z['idx'][:, 2]] = z['val']
obs = np.maximum(obs, np.transpose(obs, (0, 2, 1)))

steps = [1, 25, 50, 75, 100, 125, 150]          # 1-based time steps -> snapshot iter t-1
snap = lambda t: np.load(os.path.join(a.inst, 'snapshots', f'X_iter{t:04d}.npy'), mmap_mode='r')

def density(m):  # fraction of all matrix entries that are contacts
    return float((m >= CUT).mean())

cols = [('Original', obs[ci], obs.mean(0), density(obs[ci]), density(obs))]
for s in steps:
    X = np.asarray(snap(s - 1))
    cell = full(X[ci]); pop = full(X.mean(0))
    cols.append((f'Step {s}', cell, pop, density(cell),
                 float(np.mean([density(full(X[k])) for k in range(I)]))))

# density curve
curve_t = range(1, meta['max_iter'] + 1) if a.curve_all else steps
cd, pdn = [], []
for s in curve_t:
    X = np.asarray(snap(s - 1))
    w = np.where(iu[0] == iu[1], 1, 2)  # off-diagonal entries count twice in the full matrix
    dens = ((X >= CUT) * w).sum(1) / (N * N)
    cd.append(dens[ci]); pdn.append(dens.mean())

tf = lambda m: np.log10(1 + np.clip(m, 0, None))
vmax_c = np.percentile(tf(cols[-1][1]), 99.5)
vmax_p = np.percentile(tf(cols[-1][2]), 99.5)

nc = len(cols)
fig = plt.figure(figsize=(2.3 * nc, 8.4))
gs = GridSpec(3, nc + 1, height_ratios=[1, 1, 0.9], width_ratios=[1] * nc + [0.06],
              hspace=0.35, wspace=0.08)
for j, (title, c, pmat, dc, dp) in enumerate(cols):
    for r, (m, vm, d) in enumerate([(c, vmax_c, dc), (pmat, vmax_p, dp)]):
        ax = fig.add_subplot(gs[r, j])
        im = ax.imshow(tf(m), cmap='Reds', vmin=0, vmax=vm, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(title, fontsize=11)
        ax.set_xlabel(f'{100 * d:.1f}% contacts', fontsize=8.5, labelpad=2)
        if j == 0:
            ax.set_ylabel([f'Cell {a.cell}', f'Population (mean of {I})'][r], fontsize=10)
        if j == nc - 1:
            cb = fig.colorbar(im, cax=fig.add_subplot(gs[r, nc]))
            cb.set_label('log10(1 + IF)', fontsize=8); cb.ax.tick_params(labelsize=7)

ax = fig.add_subplot(gs[2, 1:nc - 1])
ax.plot(list(curve_t), 100 * np.array(cd), color='#c0392b', lw=2, marker=None if a.curve_all else 'o',
        label=f'Cell {a.cell}')
ax.plot(list(curve_t), 100 * np.array(pdn), color='#2c3e50', lw=2, marker=None if a.curve_all else 'o',
        label='Population (mean per cell)')
ax.axhline(100 * cols[0][3], color='#c0392b', ls='--', lw=1, label=f'Cell {a.cell}, original')
ax.axhline(100 * np.mean([density(obs[k]) for k in range(I)]), color='#2c3e50', ls='--', lw=1,
           label='Population, original')
for s in steps: ax.axvline(s, color='0.85', lw=0.6, zorder=0)
ax.set_xlabel('ADMM time step'); ax.set_ylabel('% of matrix entries ≥ 1')
ax.set_title('Density of the contact map over tensor-completion time steps', fontsize=10)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc='center right')

fig.suptitle(f'Tensor-FLAMINGO low-rank tensor completion, K562 chr21, {a.res_label} bins '
             f'({N}×{N}, {I} cells)', fontsize=13, y=0.995)
fig.savefig(a.out, dpi=160, bbox_inches='tight')
print('wrote', a.out)
for (t, _, _, dc, dp) in cols: print(f'{t:>9}: cell {100*dc:.2f}%  pop {100*dp:.2f}%')
