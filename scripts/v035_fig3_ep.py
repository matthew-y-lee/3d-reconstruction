"""v035 Figure 3: enhancer-promoter contacts in the chr22 structures, network vs ADMM-150, against CRISPRi-validated
K562 enhancer-gene pairs (Gasperini et al. 2019, via the EngreitzLab K562 benchmark; v035_ep_chr22.py).

  prep <cell> [<cell>]   region VTKs <V>/vtk/Cell<k>_<tag>_p<id>.vtk (+ _p<id>_ep.vtk: enhancer bead id 3 = red, promoter
                         bead id 0 = blue) for the pairs in PAIRS, +-8 bins around them; render with
                         v035_render_paraview.py ep_p<id>
  plot <render dir> <out.png>
Gallery cells: env V035_CELLS=<best>,<worst> (default 9,17); panels b-d use every cell in the tables.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(os.environ.get("TFL_EXT", "data"), 'v035_k562_3d')
RES = 30000
# (id, enhancer bin, promoter bin, label, kind): the two testable CRISPRi-validated pairs, then the two E-P pairs
# reproducible (network and ADMM) in the most cells (output/v035_ep_chr22.tsv)
PAIRS = [(0, 1328, 1324, 'SYNGR1 <- enhancer in MGAT3 (103 kb)', 'CRISPRi-validated (Gasperini 2019)'),
         (1, 1020, 1053, 'LIMK2 <- enhancer (1.03 Mb)', 'CRISPRi-validated (Gasperini 2019)')]
_ep = [l.rstrip('\n').split('\t') for l in open(f'{ROOT}/output/v035_ep_chr22.tsv') if not l.startswith('#')][1:]
NC = len([1 for l in open(f'{ROOT}/output/v035_ep_benchmark_chr22.tsv').readline().split('\t') if l.startswith('rep_cell')])
for k, r in enumerate(_ep[:2]):
    g = r[3].split(',')[0] + ('...' if ',' in r[3] else '')
    PAIRS.append((2 + k, int(r[1]), int(r[0]), f'{g} promoter - strong enhancer ({int(r[2]) / 1000:g} Mb)' if int(r[2]) >= 1000
                  else f'{g} promoter - strong enhancer ({r[2]} kb)',
                  f'contact in {r[4]}/{NC} cells, p = {float(r[7]):.3f}'))
CELLS = [int(c) for c in __import__('os').environ.get('V035_CELLS', '9,17').split(',')]   # gallery: best, worst
ALL = sorted(int(c[len('rep_cell'):]) for c in open(f'{ROOT}/output/v035_ep_benchmark_chr22.tsv').readline().rstrip('\n').split('\t')
             if c.startswith('rep_cell'))
TAGS = [(c, t) for c in CELLS for t in ('admm', 'net')]
cmd = sys.argv[1]
if cmd == 'prep':
    for pid, e, p, _, _ in PAIRS:
        lo, hi = min(e, p) - 8, min(max(e, p) + 9, 1711)
        for c, t in TAGS:
            P = np.load(f'{V}/aligned/Cell{c}_{t}.npy')
            ok = [i for i in range(lo, hi) if np.isfinite(P[i]).all()]
            with open(f'{V}/vtk/Cell{c}_{t}_p{pid}.vtk', 'w') as f:
                f.write(f'# vtk DataFile Version 3.0\npair {pid}\nASCII\nDATASET POLYDATA\nPOINTS {len(ok)} float\n')
                np.savetxt(f, P[ok], fmt='%.5f')
                f.write(f'LINES 1 {len(ok) + 1}\n{len(ok)} ' + ' '.join(map(str, range(len(ok)))) + '\n')
                f.write(f'POINT_DATA {len(ok)}\nSCALARS bin float 1\nLOOKUP_TABLE default\n'); np.savetxt(f, ok, fmt='%d')
            an = [(b, k) for b, k in ((e, 3), (p, 0)) if np.isfinite(P[b]).all()]
            with open(f'{V}/vtk/Cell{c}_{t}_p{pid}_ep.vtk', 'w') as f:
                f.write(f'# vtk DataFile Version 3.0\nanchors\nASCII\nDATASET POLYDATA\nPOINTS {len(an)} float\n')
                np.savetxt(f, np.array([P[b] for b, _ in an]), fmt='%.5f')
                f.write(f'VERTICES {len(an)} {2 * len(an)}\n' + ''.join(f'1 {i}\n' for i in range(len(an))))
                f.write(f'POINT_DATA {len(an)}\nSCALARS bin float 1\nLOOKUP_TABLE default\n')
                np.savetxt(f, [k for _, k in an], fmt='%d')
    sys.exit()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R, OUT = sys.argv[2], sys.argv[3]
Z = {}
for c, t in TAGS:
    P = np.load(f'{V}/aligned/Cell{c}_{t}.npy'); Z[(c, t)] = P


def zpair(P, i, j):
    d = abs(j - i); ii = np.arange(1711 - d); ld = np.log(np.linalg.norm(P[ii] - P[ii + d], axis=1)); ok = np.isfinite(ld)
    return (np.log(np.linalg.norm(P[i] - P[j])) - ld[ok].mean()) / ld[ok].std()


def crop(img, pad=8):
    m = (img[..., :3] < 0.97).any(2); ys, xs = np.nonzero(m)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


B = [l.rstrip('\n').split('\t') for l in open(f'{ROOT}/output/v035_ep_benchmark_chr22.tsv')]
BH, B = B[0], [dict(zip(B[0], r)) for r in B[1:]]
S = [l.rstrip('\n').split('\t') for l in open(f'{ROOT}/output/v035_ep_summary_chr22.tsv') if not l.startswith('#')]
S = {r[0]: r for r in S[1:]}
z = np.load(f'{ROOT}/output/v035_tads_chr22.npz')

fig = plt.figure(figsize=(18, 15))
gs = fig.add_gridspec(4, 7, width_ratios=[1, 1, 1, 1, 0.12, 1.25, 1.25], hspace=0.62, wspace=0.12)
for r, (pid, e, p, lab, kind) in enumerate(PAIRS):
    for k, (c, t) in enumerate(TAGS):
        ax = fig.add_subplot(gs[r, k]); ax.imshow(crop(plt.imread(f'{R}/Cell{c}_{t}_ep_p{pid}.png'))); ax.axis('off')
        zz = zpair(Z[(c, t)], e, p)
        ax.set_title(f"Cell {c} {'ADMM-150' if t == 'admm' else 'network'}\nz = {zz:+.2f}" + (' (contact)' if zz <= -1.645 else ''),
                     fontsize=9, color='k' if zz > -1.645 else '#b00')
        if k == 0:
            y1 = gs[r, 0].get_position(fig).y1
            fig.text(gs[r, 0].get_position(fig).x0, y1 + 0.028, f'{lab}  [{kind}]', fontsize=11, weight='bold',
                     color='#7a0000' if 'CRISPRi' in kind else '#003b7a')
# (b) z network vs z ADMM for every chr22 benchmark pair, both cells
ax = fig.add_subplot(gs[0, 5:])
for reg, col in (('FALSE', '0.6'), ('TRUE', '#d62728')):
    xs = [float(b[f'z_admm_cell{c}']) for b in B for c in ALL if b['regulated'] == reg]
    ys = [float(b[f'z_net_cell{c}']) for b in B for c in ALL if b['regulated'] == reg]
    ax.scatter(xs, ys, s=16 if reg == 'TRUE' else 5, c=col, alpha=0.9 if reg == 'TRUE' else 0.5,
               label=f"{'validated' if reg == 'TRUE' else 'not validated'} pair x cell")
xa = np.array([float(b[f'z_admm_cell{c}']) for b in B for c in ALL]); xn = np.array([float(b[f'z_net_cell{c}']) for b in B for c in ALL])
ok = np.isfinite(xa) & np.isfinite(xn)
ax.plot([-3, 3], [-3, 3], 'k--', lw=0.7); ax.axvline(-1.645, color='b', lw=0.6, ls=':'); ax.axhline(-1.645, color='b', lw=0.6, ls=':')
ax.set_xlabel('z(3D distance), ADMM-150 structure'); ax.set_ylabel('z(3D distance), network structure')
nt = sum(1 for b in B if np.isfinite(float(b[f'z_admm_cell{ALL[0]}'])))
vt = [b for b in B if b['regulated'] == 'TRUE' and np.isfinite(float(b[f'z_admm_cell{ALL[0]}']))]
ax.set_title(f'{nt} testable chr22 benchmark pairs x {len(ALL)} cells: r = {np.corrcoef(xa[ok], xn[ok])[0, 1]:.3f}\n'
             + '; '.join(f"{b['gene']}: contact in {b['n_cells_reproducible']}/{len(ALL)} cells" for b in vt), fontsize=9.5)
ax.legend(fontsize=7.5, loc='lower right')
# (c) validated pairs vs distance-matched non-validated pairs on the imputed population maps
ax = fig.add_subplot(gs[1, 5:])


def oe(m, i, j):
    return m[i, j] - np.nanmean(np.diagonal(m, abs(j - i)))


neg = [b for b in B if b['regulated'] == 'FALSE' and int(b['sep_bins']) >= 2]
pos = [b for b in B if b['regulated'] == 'TRUE' and int(b['sep_bins']) >= 3]
for k, b in enumerate(pos):
    s = int(b['sep_bins']); mn = [n for n in neg if abs(int(n['sep_bins']) - s) <= max(2, s // 2)]
    for off, tag, col in ((-0.17, 'admm', 'k'), (0.17, 'net', 'r')):
        m = z[f'slog_{tag}_pop']
        vals = [oe(m, int(n['bin_element']), int(n['bin_tss'])) for n in mn]
        ax.scatter(np.full(len(vals), k + off) + np.random.default_rng(k).uniform(-0.06, 0.06, len(vals)), vals, s=9, c='0.65')
        v = oe(m, int(b['bin_element']), int(b['bin_tss']))
        ax.scatter([k + off], [v], s=70, c=col, marker='*', zorder=3,
                   label=('ADMM-150' if tag == 'admm' else 'network') + ' map, validated pair' if k == 0 else None)
        ax.text(k + off, v + 0.25, f'{np.mean(np.array(vals) < v) * 100:.0f}th', ha='center', fontsize=8, color=col)
ax.set_xticks(range(len(pos))); ax.set_xticklabels([f"{b['gene']}\n({int(b['sep_bins']) * 30} kb, n={sum(1 for n in neg if abs(int(n['sep_bins']) - int(b['sep_bins'])) <= max(2, int(b['sep_bins']) // 2))} matched)" for b in pos])
ax.set_ylabel('imputed contact (O - E, slog)'); ax.legend(fontsize=8, loc='lower right')
ax.set_title('Validated pairs vs distance-matched non-validated pairs\n(population imputed maps; percentile among the matched pairs)', fontsize=10)
# (d) E-P enrichment among contacts
ax = fig.add_subplot(gs[2, 5:])
grp = [('admm_only_structure', 'ADMM\nstructures', 'k'), ('net_only_structure', 'network\nstructures', 'r'),
       ('', 'reproducible\n(both)', '0.5')]
for g_, (suf, lab, col) in enumerate(grp):
    v = [float(r_[4]) for k_, r_ in S.items() if k_.startswith('cell') and (k_.endswith(suf) if suf else k_[4:].isdigit())]
    ax.scatter(np.full(len(v), g_) + np.random.default_rng(g_).uniform(-0.12, 0.12, len(v)), v, s=14, c=col, alpha=0.7)
    key = {'admm_only_structure': 'all_cells_admm_structure', 'net_only_structure': 'all_cells_net_structure', '': 'all_cells_reproducible'}[suf]
    ax.plot([g_ - 0.25, g_ + 0.25], [float(S[key][4])] * 2, color='b', lw=2)
    ax.text(g_ + 0.28, float(S[key][4]), f"pooled {float(S[key][4]):.2f}\n({S[key][2]}/{float(S[key][3]):.0f})", fontsize=8, va='center')
ax.axhline(1, color='b', ls='--', lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels([g[1] for g in grp], fontsize=9)
ax.set_xlim(-0.5, 2.9); ax.set_ylabel('observed / expected')
ax.set_title(f'Enrichment of active-promoter x strong-enhancer pairs among 3D contacts\n(dots: {len(ALL)} cells; bar: pooled, observed/expected)', fontsize=10)
# (e) references and reading
ax = fig.add_subplot(gs[3, 5:]); ax.axis('off')
ax.text(0, 1.02,
        'Reading (19 cells; cells k and 21-k get transposed maps from faithful ADMM, so ~10 independent)\n'
        '- The network structures reproduce ADMM-150 pair by pair (panel b). Of ADMM contacts at 60 kb-1 Mb,\n'
        '  37.5% are also contacts in the network structure (mean of 19 cells), vs 41.3% for ADMM rerun\n'
        '  with another FLAMINGO seed and ~6% by chance.\n'
        '- Neither method recovers the validated chr22 enhancer-gene pairs: no validated pair is a\n'
        '  reproducible contact in any of the 19 cells, and SYNGR1 / LIMK2 sit mid-distribution among\n'
        '  distance-matched non-validated pairs on the imputed maps (panel c). 30 kb single cells cannot\n'
        '  resolve CRISPRi effects of 1.5-14%; the other five validated pairs are < 60 kb (1-2 bins).\n'
        '- Active-promoter x strong-enhancer pairs are mildly enriched among contacts (pooled 1.2x, panel d),\n'
        '  equally in ADMM and network structures. The most reproducible such contacts (6/19 cells:\n'
        '  KLHL22/MED15, PLXNB2; p 0.002-0.006 per pair, not significant over 944 pairs) lack literature support.\n\n'
        'References\n'
        'Gasperini M. et al. (2019) A genome-wide framework for mapping gene regulation via cellular\n'
        '  genetic screens. Cell 176:377-390. (source of all 7 validated chr22 pairs)\n'
        'Fulco C.P. et al. (2019) Activity-by-contact model of enhancer-promoter regulation from\n'
        '  thousands of CRISPR perturbations. Nat Genet 51:1664-1669.\n'
        'Gschwind A.R. et al. (2023) An encyclopedia of enhancer-gene regulatory interactions in the human\n'
        '  genome. bioRxiv 2023.11.09.563812 (ENCODE K562 CRISPR benchmark, EngreitzLab/CRISPR_comparison).\n'
        'Ernst J. et al. (2011) Mapping and analysis of chromatin state dynamics in nine human cell types.\n'
        '  Nature 473:43-49. (K562 ChromHMM)', va='top', fontsize=8.6, family='monospace')
fig.text(0.07, 0.905, 'a', fontsize=16, weight='bold'); fig.text(0.6, 0.905, 'b', fontsize=16, weight='bold')
fig.text(0.6, 0.69, 'c', fontsize=16, weight='bold'); fig.text(0.6, 0.48, 'd', fontsize=16, weight='bold')
fig.suptitle('Enhancer-promoter contacts in network vs ADMM-150 structures, K562 chr22 (test chromosome)\n'
             'a: local zooms (+-240 kb), enhancer bead red, promoter bead blue; z = closeness among all pairs at that distance '
             '(<= -1.645 = contact)', fontsize=13, y=0.955)
plt.savefig(OUT, dpi=150, bbox_inches='tight'); print('wrote', OUT)
