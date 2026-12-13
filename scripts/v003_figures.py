"""v003: summary figure. 30 kb Tensor-FLAMINGO structures with network backbones, 30 kb TADs, CTCF (K562 chr21).
Reads v003_call_tads_30kb.py, v003_structure_metrics_30kb.py and v003_homer_ctcf_30kb.py outputs and the
v003 structures; writes output/v003_tflamingo_30kb.png.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.spatial.distance import pdist, squareform

ROOT = _REPO; OUT = f'{ROOT}/output'
EXT = os.environ.get('TFL_EXT', 'data'); O = f'{EXT}/v003_tflamingo_30kb'
RES, I = 30000, 19
Z0, Z1 = 1000, 1200          # zoom window (bins) for the maps: 30.0-36.0 Mb
STRUCT = {'admm_full': ('ADMM backbone', '#7f8c8d'), 'admm_masked': ('ADMM, masked', '#2c3e50'),
          'nn_raw_dna_pop': ('Net raw backbone', '#e67e22'), 'nn_x10_conv5_pop': ('Net X$_{10}$ backbone', '#16a085'),
          'admm_pipeline': ('ADMM, pipeline run', '#95a5a6'), 'published': ('Published', '#8e44ad')}
ins = np.load(f'{OUT}/v003_insulation_30kb.npz'); valid = ins['valid_bin']; N = len(valid)
bnd = {}
for l in open(f'{OUT}/v003_tad_boundaries_30kb.tsv'):
    f = l.rstrip('\n').split('\t')
    if len(f) == 7 and f[0] not in ('source',) and not l.startswith('#'):
        bnd[f[0]] = np.array([int(x) for x in f[6].split(',') if x])
X = np.load(f'{EXT}/pipeline3/LRTC_high_res_contact_maps/high_resolution.npy', mmap_mode='r')
pop = np.zeros((Z1 - Z0, Z1 - Z0))
for c in range(I):
    m = np.asarray(X[c][Z0:Z1, Z0:Z1]); pop += 0.5 * (m + m.T) / I


def struct_pop(tag):
    acc = []
    for c in range(1, I + 1):
        a = np.loadtxt(f'{O}/{tag}/Cell_{c}.txt', skiprows=1)
        P = np.full((N, 3), np.nan); P[a[:, 0].astype(int) - 1] = a[:, 1:4]; P[~valid] = np.nan
        Y = P - np.nanmean(P, 0); Y /= np.sqrt(np.nanmean((Y ** 2).sum(1)))
        Y = Y[Z0:Z1]; ok = np.isfinite(Y).all(1)
        m = np.full((Z1 - Z0, Z1 - Z0), np.nan)
        with np.errstate(divide='ignore'):
            m[np.ix_(ok, ok)] = squareform(pdist(Y[ok])) ** -4.0
        np.fill_diagonal(m, np.nan); acc.append(m)
    return np.nanmean(acc, 0)


fig = plt.figure(figsize=(17, 19))
gs = GridSpec(4, 1, height_ratios=[1.05, 0.55, 1.0, 0.75], hspace=0.38)
# ---- A: 30 kb maps (zoom) with boundaries
gA = GridSpecFromSubplotSpec(1, 3, gs[0], wspace=0.15)
cmap = plt.get_cmap('Reds').copy(); cmap.set_bad('0.85')
ext = [Z0 * RES / 1e6, Z1 * RES / 1e6, Z1 * RES / 1e6, Z0 * RES / 1e6]
panels = [('ADMM 30 kb map (population)', pop, 'admm_hr'),
          ('ADMM-masked backbone → 30 kb 3D map', struct_pop('admm_masked'), 'admm_masked_3d'),
          ('Net raw backbone → 30 kb 3D map', struct_pop('nn_raw_dna_pop'), 'nn_raw_dna_pop_3d')]
for j, (title, m, bk) in enumerate(panels):
    ax = fig.add_subplot(gA[j])
    m = m.copy(); m[~np.outer(valid[Z0:Z1], valid[Z0:Z1])] = np.nan
    lm = np.log10(1 + np.clip(m, 0, None)) if j == 0 else np.log10(m)
    vmax = np.nanpercentile(lm, 99); vmin = np.nanpercentile(lm, 5)
    ax.imshow(lm, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, interpolation='nearest')
    for b in bnd['admm_hr']:
        if Z0 <= b < Z1:
            x = (b + 0.5) * RES / 1e6; ax.plot([x], [x], 'o', ms=4, mfc='none', mec='#2471a3', mew=1.2)
    if bk != 'admm_hr':
        for b in bnd[bk]:
            if Z0 <= b < Z1:
                x = (b + 0.5) * RES / 1e6; ax.plot([x], [x], 'v', ms=4, color='k')
    for g in range(Z0, Z1 + 1, 10):        # 300 kb reconstruction domains
        ax.axvline(g * RES / 1e6, color='0.4', lw=0.3, alpha=0.5) if j else None
    ax.set_title(title, fontsize=10.5); ax.set_xlabel('chr21 (Mb, hg19)')
    if j == 0:
        ax.set_ylabel('chr21 (Mb, hg19)')
fig.text(0.1, 0.885, 'A', fontsize=16, weight='bold')
fig.text(0.5, 0.902, 'A: blue circles: TAD boundaries of the ADMM 30 kb map;  black triangles: boundaries of the 3D map;  '
         'grey lines: 300 kb reconstruction domains', ha='center', fontsize=9)
# ---- B: boundary position within the 300 kb domain
gB = GridSpecFromSubplotSpec(1, 6, gs[1], wspace=0.25)
for j, (k, lab) in enumerate([('admm_hr', 'ADMM 30 kb map'), ('admm_full_3d', 'ADMM 3D'), ('admm_masked_3d', 'ADMM-masked 3D'),
                              ('nn_raw_dna_pop_3d', 'Net raw 3D'), ('nn_x10_conv5_pop_3d', 'Net X$_{10}$ 3D'),
                              ('published_3d', 'Published 3D')]):
    ax = fig.add_subplot(gB[j]); h = np.bincount(bnd[k] % 10, minlength=10)
    ax.bar(range(10), h, color='#2471a3' if k == 'admm_hr' else '0.45')
    ax.set_title(f'{lab} (n={len(bnd[k])})', fontsize=9.5); ax.set_xticks([0, 5, 9])
    ax.set_xlabel('bin within 300 kb domain', fontsize=8.5); ax.spines[['top', 'right']].set_visible(False)
    if j == 0:
        ax.set_ylabel('boundaries')
fig.text(0.1, 0.665, 'B', fontsize=16, weight='bold')
# ---- C: metrics
rows = [l.rstrip('\n').split('\t') for l in open(f'{OUT}/v003_structure_metrics_30kb_per_cell.tsv')]
hdr, rows = rows[0], rows[1:]
mets = [('rho_all_admm_hr', 'all pairs'), ('rho_long_admm_hr', 'pairs > 300 kb\n(backbone)'),
        ('rho_local_admm_hr', 'pairs ≤ 300 kb\n(domains)'), ('rho_intra_admm_hr', 'intra-TAD\n(30 kb TADs)'),
        ('rho_struct_vs_admm_masked', 'ρ(distances) vs\nADMM-masked\nstructure'),
        ('published_cell_specificity', 'published:\nsame cell −\nother cells')]
ax = fig.add_subplot(gs[2]); ns = len(STRUCT)
for mi, (m, lab) in enumerate(mets):
    ci = hdr.index(m)
    for si, (k, (nm, c)) in enumerate(STRUCT.items()):
        v = [float(r[ci]) for r in rows if r[0] == k and r[ci] not in ('', 'nan')]
        if not v:
            continue
        x = mi + (si - (ns - 1) / 2) * 0.13
        ax.scatter(np.full(len(v), x) + np.random.default_rng(si).uniform(-0.03, 0.03, len(v)), v, s=9, color=c,
                   alpha=0.65, label=nm if mi == 0 else None)
        ax.plot([x - 0.055, x + 0.055], [np.median(v)] * 2, color=c, lw=2.5)
ax.axhline(0, color='k', lw=0.6); ax.set_xticks(range(len(mets))); ax.set_xticklabels([l for _, l in mets], fontsize=9)
ax.set_ylabel('Spearman ρ (per cell; bar = median)')
ax.set_title('FLAMINGO metrics on the 30 kb structures (19 cells): ρ(3D distance, IF$^{-0.5}$ of the cell\'s ADMM 30 kb map), '
             'structure agreement, published cell specificity', fontsize=10.5)
ax.legend(fontsize=8.5, frameon=False, ncol=6, loc='lower left'); ax.spines[['top', 'right']].set_visible(False)
fig.text(0.1, 0.5, 'C', fontsize=16, weight='bold')
# ---- D: HOMER
ax = fig.add_subplot(gs[3]); ax.axis('off')
f = f'{OUT}/v003_homer_ctcf_30kb_summary.tsv'
if os.path.exists(f):
    t = [l.rstrip('\n').split('\t') for l in open(f)]; h = t[0]
    cols = ['boundaries from', '1 kb windows\n(boundary / bg)', 'HOMER known:\nCTCF rank (p, q)', 'CTCF % windows\nboundary vs bg',
            'BORIS rank (p)', 'de novo: first\nCTCF-like motif', 'bins with a CTCF site\nboundary vs bg (MW p)',
            'ρ(insulation, CTCF)\nraw / given GC']
    cells = []
    for r in t[1:]:
        d = dict(zip(h, r)); g = lambda k: d.get(k, '')
        nm = {'admm_hr': 'ADMM 30 kb map', 'published_3d': 'Published 3D'}.get(g('source'), g('source'))
        cells.append([nm, f"{g('target_windows')} / {g('background_windows')}",
                      f"{g('CTCF_rank')} of {g('CTCF_n_known')} ({g('CTCF_p')}, {g('CTCF_q')})",
                      f"{g('CTCF_pct_target')} vs {g('CTCF_pct_bg')}", f"{g('BORIS_rank')} ({g('BORIS_p')})",
                      g('denovo_ctcf_rank') or '—',
                      f"{g('frac_bins_with_ctcf_boundary_vs_bg')} ({g('ctcf_mannwhitney_p_greater')})",
                      f"{g('spearman_insulation_vs_ctcf').split(' ')[0]} / {g('partial_given_gc').split(' ')[0]}"])
    tb = ax.table(cellText=cells, colLabels=cols, loc='center', cellLoc='center')
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 2.6)
else:
    ax.text(0.5, 0.5, 'HOMER results pending', ha='center')
ax.set_title('D   CTCF motif at 30 kb TAD boundaries (HOMER v5.1, repeats masked, GC-normalised; background = valid bins '
             '> 2 bins from a boundary)', fontsize=11, loc='left', weight='bold')
fig.suptitle('30 kb Tensor-FLAMINGO with network-predicted backbones (ADMM 30 kb domains shared): K562 chr21',
             fontsize=15, y=0.93)
fig.savefig(f'{OUT}/v003_tflamingo_30kb.png', dpi=130, bbox_inches='tight')
print('wrote', f'{OUT}/v003_tflamingo_30kb.png')
