"""v035 Figure 2: TADs shared by the network and ADMM-150 imputed 30 kb maps of K562 chr22 (test chromosome), on the
imputed Hi-C matrices and on the 3D structures.

  prep <lo> <hi> <cell>   write region VTKs <V>/vtk/Cell<k>_{admm,net}_r.vtk (+ _r_bnd.vtk) for bins lo..hi-1, with the
                          shared-TAD index as point array 'tad' (then render: v035_render_paraview.py tad_r)
  plot <lo> <hi> <cell> <render dir> <out.png> [--genes genes.bed]
TADs = intervals between consecutive shared population boundaries (v035_tads_chr22.py: insulation w=300 kb, local
minimum +-3 bins, strength >= 0.1; shared = network boundary within 1 bin of an ADMM boundary). TAD t is drawn in
palette colour t mod 9 both as a triangle on the matrices and as the tube colour in 3D; boundary beads are black.
genes.bed (optional): chrom start end name strand, hg19; TSS labelled under the matrix.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(os.environ.get("TFL_EXT", "data"), 'v035_k562_3d')
RES = 30000
PAL = [(0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16), (0.58, 0.4, 0.74),
       (0.55, 0.34, 0.29), (0.89, 0.47, 0.76), (0.74, 0.74, 0.13), (0.09, 0.75, 0.81)]
B = [l.rstrip('\n').split('\t') for l in open(f'{ROOT}/output/v035_tads_chr22_boundaries.tsv')][1:]
sb = sorted(int(r[2]) for r in B if r[0] == 'pop' and r[1] == 'admm' and r[5] == '1')
N = 1711
tad = np.full(N, -1)
for t, (lo_, hi_) in enumerate(zip(sb[:-1], sb[1:])):
    tad[lo_ + 1:hi_] = t
cmd, lo, hi, cell = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])

if cmd == 'prep':
    for tag in ('admm', 'net'):
        P = np.load(f'{V}/aligned/Cell{cell}_{tag}.npy')
        ok = [i for i in range(lo, hi) if np.isfinite(P[i]).all()]
        with open(f'{V}/vtk/Cell{cell}_{tag}_r.vtk', 'w') as f:
            f.write(f'# vtk DataFile Version 3.0\nchr22 bins {lo}-{hi} Cell {cell} {tag}\nASCII\nDATASET POLYDATA\n'
                    f'POINTS {len(ok)} float\n')
            np.savetxt(f, P[ok], fmt='%.5f')
            f.write(f'LINES 1 {len(ok) + 1}\n{len(ok)} ' + ' '.join(map(str, range(len(ok)))) + '\n')
            f.write(f'POINT_DATA {len(ok)}\nSCALARS bin float 1\nLOOKUP_TABLE default\n'); np.savetxt(f, ok, fmt='%d')
            f.write('SCALARS tad float 1\nLOOKUP_TABLE default\n'); np.savetxt(f, tad[ok], fmt='%d')
        bb = [i for i in sb if lo <= i < hi and np.isfinite(P[i]).all()]
        with open(f'{V}/vtk/Cell{cell}_{tag}_r_bnd.vtk', 'w') as f:
            f.write(f'# vtk DataFile Version 3.0\nboundaries\nASCII\nDATASET POLYDATA\nPOINTS {len(bb)} float\n')
            np.savetxt(f, P[bb], fmt='%.5f')
            f.write(f'VERTICES {len(bb)} {2 * len(bb)}\n' + ''.join(f'1 {i}\n' for i in range(len(bb))))
            f.write(f'POINT_DATA {len(bb)}\nSCALARS bin float 1\nLOOKUP_TABLE default\n'); np.savetxt(f, bb, fmt='%d')
        print(tag, len(ok), 'beads', len(bb), 'boundary beads')
    sys.exit()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

R, OUT = sys.argv[5], sys.argv[6]
genes = []
if '--genes' in sys.argv:
    for l in open(sys.argv[sys.argv.index('--genes') + 1]):
        f = l.split('\t')
        if f[0] == 'chr22':
            tss = int(f[1]) if f[4].strip() == '+' else int(f[2])
            if lo * RES <= tss < hi * RES:
                genes.append((tss, f[3]))
z = np.load(f'{ROOT}/output/v035_tads_chr22.npz')
S = [l.rstrip('\n').split('\t') for l in open(f'{ROOT}/output/v035_tads_chr22.tsv') if not l.startswith('#')]
S = {r[0]: dict(zip(S[0], r)) for r in S[1:]}


def crop(img, pad=10):
    m = (img[..., :3] < 0.97).any(2); ys, xs = np.nonzero(m)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def tri_map(ax, key, title):
    """upper triangle ADMM, lower network, region lo..hi; TAD triangles outlined on both halves."""
    a, n = z[f'slog_admm_{key}'][lo:hi, lo:hi], z[f'slog_net_{key}'][lo:hi, lo:hi]
    m = np.triu(a, 1) + np.tril(n, -1) + np.diag(np.diag(a))
    ext = (lo * RES / 1e6, hi * RES / 1e6, hi * RES / 1e6, lo * RES / 1e6)
    v = z['valid'][lo:hi]; m[~v, :] = np.nan; m[:, ~v] = np.nan
    ax.imshow(m, cmap='Reds', vmin=np.nanpercentile(m, 55), vmax=np.nanpercentile(m, 99.5), extent=ext, interpolation='none')
    for t in range(len(sb) - 1):
        s, e = sb[t] + 1, sb[t + 1]
        if s < lo or e > hi:
            continue
        x0, x1 = s * RES / 1e6, e * RES / 1e6
        ax.add_patch(Polygon([(x0, x0), (x1, x0), (x1, x1)], closed=False, fill=False, ec=PAL[t % 9], lw=1.6))   # upper (ADMM)
        ax.add_patch(Polygon([(x0, x0), (x0, x1), (x1, x1)], closed=False, fill=False, ec=PAL[t % 9], lw=1.6))   # lower (net)
    ax.set_title(title, fontsize=10); ax.set_xlabel('chr22 (Mb, hg19)'); ax.set_ylabel('chr22 (Mb, hg19)')
    ax.text(0.98, 0.03, 'network', transform=ax.transAxes, ha='right', fontsize=9, weight='bold')
    ax.text(0.98, 0.97, 'ADMM-150', transform=ax.transAxes, ha='right', va='top', fontsize=9, weight='bold')


fig = plt.figure(figsize=(17, 12.5))
gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 1.0, 0.75], hspace=0.8, wspace=0.3)
for j, tag in enumerate(('admm', 'net')):
    ax = fig.add_subplot(gs[0, j]); ax.imshow(crop(plt.imread(f'{R}/Cell{cell}_{tag}_tad_r.png'))); ax.axis('off')
    ax.set_title(f"Cell {cell} 3D structure, {'ADMM-150' if tag == 'admm' else 'network'} tensor\n"
                 f"chr22:{lo * RES / 1e6:.2f}-{hi * RES / 1e6:.2f} Mb, coloured by shared TAD", fontsize=10)
tri_map(fig.add_subplot(gs[0, 2]), f'cell{cell}', f'Cell {cell} imputed 30 kb map (slog)')
tri_map(fig.add_subplot(gs[0, 3]), 'pop', 'Population imputed map (mean of 19 cells)')
# insulation tracks of the region + TAD bars + genes
ax = fig.add_subplot(gs[1, :2]); x = np.arange(lo, hi) * RES / 1e6
for key, ls in ((f'cell{cell}', '-'), ('pop', '--')):
    ax.plot(x, z[f'ins_admm_{key}'][lo:hi], 'k' + ls, lw=1.2, label=f'ADMM-150, {key}')
    ax.plot(x, z[f'ins_net_{key}'][lo:hi], 'r' + ls, lw=1.0, label=f'network, {key}')
for t in range(len(sb) - 1):
    s, e = sb[t] + 1, sb[t + 1]
    if lo <= s and e <= hi:
        ax.axvspan(s * RES / 1e6, e * RES / 1e6, ymin=0, ymax=0.06, color=PAL[t % 9])
for b in sb:
    if lo <= b < hi:
        ax.axvline((b + 0.5) * RES / 1e6, color='0.6', lw=0.6, zorder=0)
ax.set_xlim(x[0], x[-1]); ax.set_ylabel('insulation, log2(IS / mean)')
ax.legend(fontsize=7.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.set_title('Insulation; grey lines = shared boundaries, bars = TADs', fontsize=10)
if genes:   # gene track: TSS of RefSeq genes with a K562 active-promoter state, labels staggered over 4 rows
    ax.set_xticklabels([])
    gx = ax.inset_axes([0, -0.36, 1, 0.33]); gx.set_xlim(x[0], x[-1]); gx.set_ylim(-4.6, 0.6); gx.set_yticks([])
    for sp in ('left', 'right', 'top'):
        gx.spines[sp].set_visible(False)
    last = [-1e9] * 4
    for tss, g in sorted(genes):
        gx.plot([tss / 1e6] * 2, [0, 0.5], 'b', lw=0.8)
        lvl = min(range(4), key=lambda q: last[q])
        if tss / 1e6 - last[lvl] < 0.16:
            continue
        gx.text(tss / 1e6, -0.3 - lvl * 1.1, g, fontsize=6.5, ha='center', va='top', color='b', style='italic')
        last[lvl] = tss / 1e6
    gx.set_xlabel('chr22 (Mb, hg19); genes: RefSeq TSS with K562 active-promoter state (ChromHMM)', fontsize=9)
else:
    ax.set_xlabel('chr22 (Mb, hg19)')
# boundary strength: network vs ADMM for every boundary, genome-wide (population)
ax = fig.add_subplot(gs[1, 2])
ba = {int(r[2]): float(r[4]) for r in B if r[0] == 'pop' and r[1] == 'admm'}
bn = {int(r[2]): float(r[4]) for r in B if r[0] == 'pop' and r[1] == 'net'}
pairs = [(ba[a_], bn[min(bn, key=lambda q: abs(q - a_))]) for a_ in ba if min(abs(q - a_) for q in bn) <= 1]
pa = np.array(pairs)
ax.scatter(pa[:, 0], pa[:, 1], s=14, c='k'); m_ = pa.max() * 1.05; ax.plot([0, m_], [0, m_], 'r--', lw=0.8)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('boundary strength, ADMM-150'); ax.set_ylabel('boundary strength, network')
ax.set_title(f'Boundary strength, shared (n={len(pa)}, pop.)', fontsize=10)
ax.text(0.04, 0.96, f'Pearson (log) {np.corrcoef(np.log(pa[:, 0]), np.log(pa[:, 1]))[0, 1]:.3f}', transform=ax.transAxes,
        va='top', fontsize=9)
ax = fig.add_subplot(gs[1, 3])
cellk = sorted((k for k in S if k.startswith('cell')), key=lambda k: int(k[4:]))
fs = [float(S[k]['frac_net_shared']) * 100 for k in cellk]; ch = [float(S[k]['frac_shared_chance']) * 100 for k in cellk]
ri = [float(S[k]['corr_insulation']) for k in cellk]
ax.bar([0], [float(S['pop']['frac_net_shared']) * 100], 0.5, color='0.5')
ax.bar([0], [float(S['pop']['frac_shared_chance']) * 100], 0.5, color='w', ec='k', hatch='//', alpha=0.6)
ax.boxplot([fs], positions=[1], widths=0.4, showfliers=False)
ax.scatter(1 + np.random.default_rng(0).uniform(-0.12, 0.12, len(fs)), fs, s=14, c='0.3', zorder=3)
ax.boxplot([ch], positions=[1.6], widths=0.3, showfliers=False)
ax.text(0, float(S['pop']['frac_net_shared']) * 100 + 2,
        f"{S['pop']['n_shared']}/{S['pop']['n_net']}\nr(ins) {float(S['pop']['corr_insulation']):.3f}", ha='center', fontsize=8)
ax.text(1, max(fs) + 2, f'median {np.median(fs):.0f}%\nr(ins) {np.median(ri):.3f}', ha='center', fontsize=8)
ax.set_xticks([0, 1, 1.6]); ax.set_xticklabels(['population', f'{len(fs)} cells', 'chance\n(cells)'], fontsize=9)
ax.set_ylim(0, 115); ax.set_ylabel('network boundaries shared (%)')
ax.set_title('Shared within 30 kb (hatched: chance)', fontsize=10)
# full-chromosome population map strip with all shared boundaries and the zoom window marked
ax = fig.add_subplot(gs[2, :])
a, n = z['slog_admm_pop'], z['slog_net_pop']; W = 60
strip = np.full((2 * W, N), np.nan)
for d in range(1, W):
    i = np.arange(N - d)
    strip[W - d, i + d // 2] = a[i, i + d]; strip[W + d - 1, i + d // 2] = n[i, i + d]
strip[:, ~z['valid']] = np.nan
lo0 = 540
ax.imshow(strip[:, lo0:], aspect='auto', cmap='Reds', vmin=np.nanpercentile(strip, 50), vmax=np.nanpercentile(strip, 99.5),
          extent=(lo0 * RES / 1e6, N * RES / 1e6, W * RES / 1e6, -W * RES / 1e6), interpolation='none')
for r in B:
    if r[0] == 'pop':
        b_ = (int(r[2]) + 0.5) * RES / 1e6
        if r[1] == 'admm':
            ax.plot([b_, b_], [-W * RES / 1e6, -W * RES / 1e6 * 0.88], color='k' if r[5] == '1' else 'm', lw=0.9)
        else:
            ax.plot([b_, b_], [W * RES / 1e6, W * RES / 1e6 * 0.88], color='k' if r[5] == '1' else 'm', lw=0.9)
ax.axvspan(lo * RES / 1e6, hi * RES / 1e6, color='b', alpha=0.04); ax.text((lo + hi) / 2 * RES / 1e6, 0, 'zoom', color='b',
                                                                              ha='center', va='center', fontsize=8)
ax.set_ylabel('separation (Mb)\nADMM up / net down'); ax.set_xlabel('chr22 (Mb, hg19)')
ax.set_title('Whole chr22 population maps (0-1.8 Mb from the diagonal); ticks = boundaries (black shared, magenta unshared)',
             fontsize=10)
fig.suptitle('TADs shared by the network and ADMM-150 imputed maps, K562 chr22 (held-out test chromosome)', fontsize=15, y=0.995)
plt.savefig(OUT, dpi=150, bbox_inches='tight'); print('wrote', OUT)
