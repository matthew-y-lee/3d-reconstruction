"""v001: figure comparing this run's chr21 Tensor-FLAMINGO structure with the published one.
A, B: ParaView renders (same camera/colours, ours rotated onto published, shared beads only).
C: pairwise-distance map on the shared beads, lower triangle = this run, upper = published.
D: per cell, Spearman correlation of pairwise distances, this run vs published, same cell index,
   with the mean over all other published cells as a reference.
Usage: python scripts/v001_chr21_comparison_figure.py <cell>
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

R = _REPO
OURS = os.path.join(os.environ.get('TFL_EXT', 'data'), 'pipeline3/Tensor-FLAMINGO_results')
PUB = f'{R}/predictions/30kb/K562_snHi-C'
cell = int(sys.argv[1]); pre = f'{R}/output/v001_chr21'

def load(path, header):
    a = np.loadtxt(path, skiprows=1 if header else 0)
    return {int(r[0]): r[1:4] for r in a}
ours = {c: load(f'{OURS}/Cell_{c}.txt', True) for c in range(1, 20)}
pub = {c: load(f'{PUB}/FLAMINGO_Cell_{c}.txt', False) for c in range(1, 20)}
def dist(s, ids): return pdist(np.array([s[i] for i in ids]))
def rho(a, b):
    ids = sorted(set(a) & set(b)); return spearmanr(dist(a, ids), dist(b, ids))[0]
C = np.array([[rho(ours[i], pub[j]) for j in range(1, 20)] for i in range(1, 20)])

def crop(im, pad=10):
    m = np.where(im[..., :3].min(2) < 0.97); y0, y1, x0, x1 = m[0].min(), m[0].max(), m[1].min(), m[1].max()
    s = max(y1 - y0, x1 - x0) // 2 + pad; cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    im = np.pad(im, ((s, s), (s, s), (0, 0)), constant_values=1); return im[cy:cy + 2*s, cx:cx + 2*s]

al = np.loadtxt(f'{pre}_Cell{cell}_aligned_coords.tsv', skiprows=1)
ids = al[:, 0].astype(int)
Do, Dp = squareform(pdist(al[:, 1:4])), squareform(pdist(al[:, 4:7]))
rmsd = np.sqrt(((al[:, 1:4] - al[:, 4:7]) ** 2).sum(1).mean())
# place on the full chr21 30 kb grid so genomic positions are honest (missing beads = grey)
N = 1605; M = np.full((N, N), np.nan)
iu = np.triu(np.ones((len(ids), len(ids)), bool), 1)
Mo = np.where(iu.T, Do, np.nan); Mp = np.where(iu, Dp, np.nan)
M[np.ix_(ids, ids)] = np.where(iu, Mp, Mo)

fig = plt.figure(figsize=(17, 11))
gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 0.8], hspace=0.22, wspace=0.12)
for k, (f, t) in enumerate([(f'{pre}_Cell{cell}_this_run.png', f'A  This run, Cell {cell}'),
                            (f'{pre}_Cell{cell}_published.png', f'B  Published, FLAMINGO_Cell_{cell}')]):
    ax = fig.add_subplot(gs[0, k]); ax.imshow(crop(mpimg.imread(f))); ax.axis('off'); ax.set_title(t, fontsize=12, loc='left')
sm = plt.cm.ScalarMappable(cmap='turbo', norm=plt.Normalize(351 * 0.03, 1604 * 0.03))
cb = fig.colorbar(sm, ax=fig.axes[:2], orientation='horizontal', fraction=0.035, pad=0.02, shrink=0.5)
cb.set_label('chr21 position (Mb), hg19')
ax = fig.add_subplot(gs[0, 2])
cmap = plt.get_cmap('viridis_r').copy(); cmap.set_bad('0.88')
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=np.nanpercentile(M, 98), extent=[0, N*0.03, N*0.03, 0], interpolation='nearest')
ax.set_title(f'C  Pairwise 3D distance (scaled), {len(ids)} shared beads\nlower: this run   upper: published', fontsize=11, loc='left')
ax.set_xlabel('chr21 (Mb)'); ax.set_ylabel('chr21 (Mb)')
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label('distance / RMS radius')
ax.text(0.98, 0.04, f'Spearman ρ = {C[cell-1, cell-1]:.2f}\nRMSD after rotation = {rmsd:.2f}', transform=ax.transAxes,
        ha='right', va='bottom', fontsize=9.5, bbox=dict(fc='white', ec='0.7'))
ax = fig.add_subplot(gs[1, :])
x = np.arange(1, 20); off = np.array([np.delete(C[i], i).mean() for i in range(19)])
ax.bar(x - 0.2, np.diag(C), 0.4, color='#c0392b', label='this run vs published, same cell index')
ax.bar(x + 0.2, off, 0.4, color='0.65', label='this run vs the other 18 published cells (mean)')
ax.set_xticks(x); ax.set_xticklabels([f'Cell {i}' for i in x], fontsize=8.5)
ax.set_ylabel('Spearman ρ of pairwise distances'); ax.set_ylim(0, 1)
ax.set_title('D  Agreement with the published chr21 structures, all 19 cells', fontsize=12, loc='left')
ax.legend(frameon=False, fontsize=9, loc='upper right'); ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('K562 chr21, 30 kb: this Tensor-FLAMINGO run vs the published structures (chr21 only)', fontsize=14, y=0.97)
out = f'{pre}_comparison_Cell{cell}.png'; fig.savefig(out, dpi=140, bbox_inches='tight'); print('wrote', out)
print(f'same-index mean {np.diag(C).mean():.3f}, off-diagonal mean {off.mean():.3f}')
