"""v002: summary figure. FLAMINGO on network-predicted tensors vs ADMM, TADs and CTCF (K562 chr21, 300 kb).
Reads the outputs of v002_predict_surrogate_tensors.py, v002_call_tads.py, v002_structure_metrics.py,
v002_homer_ctcf.py and the v002 ParaView renders; writes output/v002_nn_flamingo_tads_ctcf.png.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

ROOT = _REPO; OUT = f'{ROOT}/output'
EXT = os.environ.get('TFL_EXT', 'data'); O = f'{EXT}/v002_nn_flamingo'
LO, HI, RES = 32, 161, 300000
NAMES = {'pooled_raw': 'Pooled raw input', 'admm': 'ADMM (150 iter.)', 'nn_raw_dna_pop': 'Network, raw input',
         'nn_x10_conv5_pop': 'Network, from X$_{10}$', 'admm_3d': 'ADMM → FLAMINGO 3D',
         'nn_raw_dna_pop_3d': 'Net raw → FLAMINGO 3D', 'nn_x10_conv5_pop_3d': 'Net X$_{10}$ → FLAMINGO 3D'}
COL = {'pooled_raw': '0.5', 'admm': '#2c3e50', 'nn_raw_dna_pop': '#e67e22', 'nn_x10_conv5_pop': '#16a085'}
STRUCT = {'admm_full': ('ADMM', '#7f8c8d'), 'admm_masked': ('ADMM, masked', '#2c3e50'),
          'nn_raw_dna_pop': ('Net raw', '#e67e22'), 'nn_x10_conv5_pop': ('Net X$_{10}$', '#16a085')}

s = np.load(f'{EXT}/pipeline3/LRTC_low_res_contact_maps/low_resolution_instrumented/input_sparse.npz')
I, N, _ = (int(x) for x in s['shape'])
M = np.zeros((I, N, N)); M[tuple(s['idx'].T)] = s['val']; M = 0.5 * (M + M.transpose(0, 2, 1))
cover = np.load(f'{O}/v002_coverage_mask.npy')
X = np.real(np.load(f'{EXT}/pipeline3/LRTC_low_res_contact_maps/low_resolution.npy'))
maps = {'pooled_raw': M.sum(0),
        'admm': np.nanmean(np.where(cover[None], 0.5 * (X + X.transpose(0, 2, 1)), np.nan), 0),
        'nn_raw_dna_pop': None, 'nn_x10_conv5_pop': None}
for k in ('nn_raw_dna_pop', 'nn_x10_conv5_pop'):
    T = np.load(f'{O}/{k}/v002_pred_tensor.npy').astype(float)
    maps[k] = np.nanmean(0.5 * (T + T.transpose(0, 2, 1)), 0)
bnd = {}
for l in open(f'{OUT}/v002_tad_boundaries.tsv'):
    if l[0] in '#s':
        continue
    f = l.rstrip('\n').split('\t'); bnd[f[0]] = [int(x) for x in f[7].split(',') if x]
ins = np.load(f'{OUT}/v002_insulation.npz')
valid = ins['valid_bin']
ctcf = np.loadtxt(f'{OUT}/v002_ctcf_sites_per_bin.tsv', skiprows=1, usecols=4) if \
    __import__('os').path.exists(f'{OUT}/v002_ctcf_sites_per_bin.tsv') else None

fig = plt.figure(figsize=(17, 17.5))
gs = GridSpec(4, 1, height_ratios=[1.0, 1.05, 0.95, 0.9], hspace=0.32)
# ---- A: population maps with boundaries
gA = GridSpecFromSubplotSpec(1, 5, gs[0], width_ratios=[1, 1, 1, 1, 0.05], wspace=0.12)
cmap = plt.get_cmap('Reds').copy(); cmap.set_bad('0.85')
for j, k in enumerate(['pooled_raw', 'admm', 'nn_raw_dna_pop', 'nn_x10_conv5_pop']):
    ax = fig.add_subplot(gA[j])
    m = np.log10(1 + np.clip(maps[k], 0, None)); m[~np.outer(valid, valid)] = np.nan
    if k != 'pooled_raw':
        m[~cover] = np.nan
    m = m[LO:HI, LO:HI]
    vmax = np.nanpercentile(m, 99)
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest',
                   extent=[LO * RES / 1e6, HI * RES / 1e6, HI * RES / 1e6, LO * RES / 1e6])
    for b in bnd[k]:
        x = (b + 0.5) * RES / 1e6
        ax.plot([x], [x], 'o', ms=4, mfc='none', mec='#1f4e9c', mew=1.2)
    ax.set_title(f'{NAMES[k]}\n{len(bnd[k])} boundaries', fontsize=10.5)
    ax.set_xlabel('chr21 (Mb, hg19)', fontsize=9); ax.tick_params(labelsize=8)
    if j == 0:
        ax.set_ylabel('population map (mean of 19 cells)', fontsize=9.5)
cb = fig.colorbar(im, cax=fig.add_subplot(gA[4])); cb.set_label('log10(1 + IF), own scale', fontsize=8)
fig.text(0.1, 0.895, 'A', fontsize=16, weight='bold')
# ---- B: insulation tracks + CTCF density
gB = GridSpecFromSubplotSpec(2, 1, gs[1], height_ratios=[3, 1], hspace=0.08)
ax = fig.add_subplot(gB[0]); ax2 = fig.add_subplot(gB[1], sharex=ax)
xs = (np.arange(N) + 0.5) * RES / 1e6
off = 0
for k in ['pooled_raw', 'admm', 'nn_raw_dna_pop', 'nn_x10_conv5_pop', 'admm_3d', 'nn_raw_dna_pop_3d', 'nn_x10_conv5_pop_3d']:
    if f'pop_{k}' not in ins.files:
        continue
    y = ins[f'pop_{k}']; c = COL.get(k.replace('_3d', ''), 'k')
    ax.plot(xs, y - off, color=c, lw=1.6, ls='--' if k.endswith('_3d') else '-')
    for b in bnd.get(k, []):
        ax.plot(xs[b], y[b] - off, 'v', color=c, ms=6)
    ax.text(xs[HI - 1] + 0.3, np.nanmean(y) - off, NAMES[k], fontsize=8.5, color=c, va='center')
    off += 1.4
for b in bnd['admm']:
    ax.axvline(xs[b], color='#2c3e50', lw=0.5, alpha=0.3, zorder=0)
    ax2.axvline(xs[b], color='#2c3e50', lw=0.5, alpha=0.3, zorder=0)
ax.set_yticks([]); ax.set_ylabel('insulation score (log2, offset)', fontsize=9.5)
ax.set_title('TAD boundaries = insulation minima (▼), 1.5 Mb square, strength ≥ 0.1; grey lines: ADMM boundaries',
             fontsize=10.5)
ax.spines[['top', 'right', 'left']].set_visible(False); plt.setp(ax.get_xticklabels(), visible=False)
if ctcf is not None:
    ax2.bar(xs, np.nan_to_num(ctcf), width=RES / 1e6 * 0.9, color='#8e44ad')
    ax2.set_ylabel('CTCF motif\nsites / 100 kb', fontsize=9)
ax2.set_xlim((LO - 2) * RES / 1e6, HI * RES / 1e6 + 6); ax2.set_xlabel('chr21 (Mb, hg19)')
ax2.spines[['top', 'right']].set_visible(False)
fig.text(0.1, 0.675, 'B', fontsize=16, weight='bold')
# ---- C: renders + D: structure metrics
gCD = GridSpecFromSubplotSpec(1, 2, gs[2], width_ratios=[1.25, 1], wspace=0.12)
gC = GridSpecFromSubplotSpec(1, 3, gCD[0], wspace=0.02)
for j, (t, lab) in enumerate([('admm_masked', 'ADMM tensor'), ('nn_raw_dna_pop', 'Network, raw input'),
                              ('nn_x10_conv5_pop', 'Network, from X$_{10}$')]):
    ax = fig.add_subplot(gC[j]); ax.imshow(mpimg.imread(f'{OUT}/v002_backbone_Cell1_{t}.png')[80:-80, 80:-80]); ax.axis('off')
    ax.set_title(f'Cell 1: {lab}', fontsize=9.5)
fig.text(0.1, 0.46, 'C', fontsize=16, weight='bold')
rows = [l.rstrip('\n').split('\t') for l in open(f'{OUT}/v002_structure_metrics_per_cell.tsv')]
hdr, rows = rows[0], rows[1:]
mets = [('rho_all_admm', 'ρ(3D dist, IF$^{-0.5}$)\ncell ADMM map'),
        ('rho_all_pooled', 'ρ(3D dist, IF$^{-0.5}$)\npooled raw'),
        ('rho_intra_admm', 'same,\nintra-TAD,\ncell ADMM map'),
        ('rho_struct_vs_admm_masked', 'ρ(distances)\nvs ADMM-masked\nstructure'),
        ('published_cell_specificity', 'published:\nsame cell −\nother cells')]
ax = fig.add_subplot(gCD[1])
for mi, (m, lab) in enumerate(mets):
    ci = hdr.index(m)
    for si, (k, (nm, c)) in enumerate(STRUCT.items()):
        if m == 'rho_struct_vs_admm_masked' and k == 'admm_masked':
            continue
        v = [float(r[ci]) for r in rows if r[0] == k and r[ci] not in ('', 'nan')]
        x = mi + (si - 1.5) * 0.19
        ax.scatter(np.full(len(v), x) + np.random.default_rng(si).uniform(-0.05, 0.05, len(v)), v, s=8, color=c, alpha=0.6,
                   label=nm if mi == 0 else None)
        ax.plot([x - 0.08, x + 0.08], [np.mean(v)] * 2, color=c, lw=2.5)
ax.axhline(0, color='k', lw=0.6)
ax.set_xticks(range(len(mets))); ax.set_xticklabels([l for _, l in mets], fontsize=8)
ax.set_ylabel('Spearman ρ (per cell; bar = mean)'); ax.legend(fontsize=8, frameon=False, ncol=4, loc='lower left')
ax.set_title('FLAMINGO metrics on the 3D backbones (19 cells)', fontsize=10.5)
ax.spines[['top', 'right']].set_visible(False)
fig.text(0.56, 0.46, 'D', fontsize=16, weight='bold')
# ---- E: HOMER summary table
ax = fig.add_subplot(gs[3]); ax.axis('off')
try:
    t = [l.rstrip('\n').split('\t') for l in open(f'{OUT}/v002_homer_ctcf_summary.tsv')]
    h, t = t[0], t[1:]
    extra = {}   # de novo run (v002_homer_ctcf.py --tag _denovo) and GC control (v002_ctcf_gc_control.py)
    for f, cols in ((f'{OUT}/v002_homer_ctcf_summary_denovo.tsv', ('denovo_ctcf_rank',)),
                    (f'{OUT}/v002_ctcf_gc_control.tsv', ('partial_rho_ins_ctcf_given_gc', 'partial_p'))):
        if os.path.exists(f):
            tt = [l.rstrip('\n').split('\t') for l in open(f)]
            for r in tt[1:]:
                dd = dict(zip(tt[0], r)); extra.setdefault(dd['source'], {}).update({c: dd.get(c, '') for c in cols})
    want = [('source', 'boundaries from'), ('target_windows', '1 kb windows\n(boundary / bg)'),
            ('CTCF_rank', 'HOMER known:\nCTCF rank'), ('CTCF_p', 'CTCF p'),
            ('CTCF_pct_target', 'CTCF % windows\nboundary vs bg'), ('BORIS_rank', 'BORIS\nrank'),
            ('denovo_ctcf_rank', 'de novo: first\nCTCF-like motif'),
            ('ctcf_per100kb_boundary', 'CTCF sites/100 kb\nboundary vs bg (MW p)'),
            ('spearman_insulation_vs_ctcf_density', 'ρ(insulation,\nCTCF density):\nraw / given GC')]
    cells = []
    for r in t:
        d = dict(zip(h, r)); d.update(extra.get(d['source'], {})); g = lambda k: d.get(k, '')
        cells.append([NAMES.get(g('source'), g('source')), f"{g('target_windows')} / {g('background_windows')}",
                      f"{g('CTCF_rank')} of {g('CTCF_n_known')}", g('CTCF_p'),
                      f"{g('CTCF_pct_target')} vs {g('CTCF_pct_bg')}", g('BORIS_rank'), g('denovo_ctcf_rank') or '—',
                      f"{g('ctcf_per100kb_boundary')} vs {g('ctcf_per100kb_background')} ({g('ctcf_mannwhitney_p_greater')})",
                      f"{g('spearman_insulation_vs_ctcf_density').split(' ')[0]} / {g('partial_rho_ins_ctcf_given_gc')} (p={g('partial_p')})"])
    tb = ax.table(cellText=cells, colLabels=[w[1] for w in want], loc='center', cellLoc='center')
    tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 2.3)
    ax.set_title('E   CTCF motif at TAD boundaries (HOMER v5.1, chr21 hg19; background = non-boundary valid bins, GC-normalised)',
                 fontsize=11, loc='left', weight='bold')
except FileNotFoundError:
    ax.text(0.5, 0.5, 'HOMER results pending', ha='center')
fig.suptitle('Tensor-FLAMINGO with network-predicted tensors: K562 chr21, 300 kb backbone', fontsize=15, y=0.915)
fig.savefig(f'{OUT}/v002_nn_flamingo_tads_ctcf.png', dpi=140, bbox_inches='tight')
print('wrote', f'{OUT}/v002_nn_flamingo_tads_ctcf.png')
