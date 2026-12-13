"""Numerical checks behind the progression figures, and the per-cell density table.

1. GEO raw reads -> input_scHiC: chr21-chr21 read pairs per cell.
2. ADMM snapshot at step 150 vs the pipeline's saved completed tensor (low and high res).
3. Completed tensor -> FLAMINGO inputs (IF >= 1 kept, PD = IF^-0.25).
4. Our final 3D structures vs the structures published in predictions/30kb/K562_snHi-C.
5. Density (% of matrix entries >= 1) per cell and population at ADMM steps 1,25,...,150.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import glob, gzip, json, os, sys
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist

ROOT = _REPO
K = f'{ROOT}/K562_run'
EXT = os.path.join(os.environ.get('TFL_EXT', 'data'), 'pipeline3')
out_dir = f'{K}/figures'
lines = []
def say(s=''):
    print(s); lines.append(s)

# ---------- 1. GEO -> input ----------
say('## 1. GEO raw reads (GSE80006) vs input_scHiC, chr21 intra-chromosomal pairs')
man = [l.rstrip('\n').split('\t') for l in open(f'{K}/cell_manifest.tsv')][1:]
ok = True
for order, fn, gsm, title, n_man in man:
    raw = glob.glob(f'{K}/raw_download/cells/{gsm}_*')[0]
    with gzip.open(raw, 'rt') as fh:
        next(fh)
        n_geo = sum(1 for l in fh if l.startswith('21,21,'))
    n_in = sum(1 for l in open(f'{K}/input_scHiC/{fn}') if l.startswith('chr21\t') and '\tchr21\t' in l)
    ok &= (n_geo == n_in == int(n_man))
    say(f'  {fn}: GEO {n_geo}  input {n_in}  manifest {n_man}')
say(f'  -> all equal: {ok}')

# ---------- 2. snapshots vs saved completed tensor ----------
say('\n## 2. ADMM snapshot (step 150) vs pipeline output low/high_resolution.npy')
for tag, inst, npy in [('300 kb', f'{K}/pipeline3/LRTC_low_res_contact_maps/low_resolution_instrumented',
                        f'{K}/pipeline3/LRTC_low_res_contact_maps/low_resolution.npy'),
                       ('30 kb', f'{EXT}/LRTC_high_res_contact_maps/high_resolution_instrumented',
                        f'{EXT}/LRTC_high_res_contact_maps/high_resolution.npy')]:
    meta = json.load(open(f'{inst}/meta.json')); N = meta['N']; iu = np.triu_indices(N)
    S = np.load(f'{inst}/snapshots/X_iter0149.npy', mmap_mode='r')
    F = np.load(npy, mmap_mode='r')
    md = mr = 0
    for c in range(meta['I']):
        f = np.real(np.asarray(F[c]))[iu]; s = np.asarray(S[c], np.float64)
        md = max(md, np.abs(f - s).max()); mr = max(mr, np.abs(f - s).max() / np.abs(f).max())
    say(f'  {tag}: max |diff| = {md:.3g}, max relative to cell max = {mr:.2g} (float32 snapshot rounding)')

# ---------- 3. completed tensor -> FLAMINGO inputs ----------
say('\n## 3. Completed tensor -> FLAMINGO input IF/PD (low res, all cells)')
F = np.load(f'{K}/pipeline3/LRTC_low_res_contact_maps/low_resolution.npy')
mx = 0
for c in range(F.shape[0]):
    IF = np.loadtxt(f'{K}/pipeline3/low_res_contact_maps_FLAMINGO/IF_Cell_{c+1}.txt.gz')
    ref = np.real(F[c]).copy(); ref[ref < 1] = np.nan
    assert np.array_equal(np.isnan(IF), np.isnan(ref))
    mx = max(mx, np.nanmax(np.abs(IF - ref) / np.abs(ref)))
say(f'  NaN pattern identical for all cells; max relative diff {mx:.2g} (10 significant digits written)')

# ---------- 4. 3D structures vs published ----------
say('\n## 4. Our Tensor-FLAMINGO structures vs published predictions/30kb/K562_snHi-C')
def load_struct(p):
    a = np.loadtxt(p, skiprows=1 if open(p).readline().startswith('"') else 0)
    return {int(r[0]): r[1:4] for r in a}
ours = {c: load_struct(f'{EXT}/Tensor-FLAMINGO_results/Cell_{c}.txt') for c in range(1, 20)}
pub = {c: load_struct(f'{ROOT}/predictions/30kb/K562_snHi-C/FLAMINGO_Cell_{c}.txt') for c in range(1, 20)}
def rho(a, b):
    ids = sorted(set(a) & set(b))
    return spearmanr(pdist(np.array([a[i] for i in ids])), pdist(np.array([b[i] for i in ids])))[0], len(ids)
C = np.zeros((19, 19))
for i in range(19):
    for j in range(19):
        C[i, j] = rho(ours[i + 1], pub[j + 1])[0]
for c in range(1, 20):
    r, n = rho(ours[c], pub[c])
    say(f'  Cell_{c}: {len(ours[c])} vs {len(pub[c])} beads, shared {n}; Spearman(pairwise distances) '
        f'same index {r:.3f}, best published match Cell_{np.argmax(C[c-1])+1} ({C[c-1].max():.3f})')
say(f'  mean same-index rho {np.mean(np.diag(C)):.3f}; mean off-diagonal {C[~np.eye(19, dtype=bool)].mean():.3f}')
np.savetxt(f'{out_dir}/structure_vs_published_spearman.tsv', C, fmt='%.4f', delimiter='\t',
           header='rows: our Cell_1..19, cols: published FLAMINGO_Cell_1..19')

# ---------- 5. density table ----------
say('\n## 5. Density = % of the 161x161 (300 kb) matrix with IF >= 1, by ADMM time step')
inst = f'{K}/pipeline3/LRTC_low_res_contact_maps/low_resolution_instrumented'
meta = json.load(open(f'{inst}/meta.json')); N, I = meta['N'], meta['I']; iu = np.triu_indices(N)
w = np.where(iu[0] == iu[1], 1, 2)
z = np.load(f'{inst}/input_sparse.npz')
obs = np.zeros((I, N, N)); obs[z['idx'][:, 0], z['idx'][:, 1], z['idx'][:, 2]] = z['val']
obs = np.maximum(obs, obs.transpose(0, 2, 1))
steps = [1, 25, 50, 75, 100, 125, 150]
D = np.zeros((I, 1 + len(steps)))
D[:, 0] = (obs >= 1).mean((1, 2))
for k, s in enumerate(steps):
    X = np.load(f'{inst}/snapshots/X_iter{s-1:04d}.npy')
    D[:, k + 1] = ((X >= 1) * w).sum(1) / N ** 2
pop_obs = (obs.sum(0) >= 1).mean()                       # pooled raw map
pop_mean = [(np.load(f'{inst}/snapshots/X_iter{s-1:04d}.npy').mean(0) >= 1) @ w / N ** 2 for s in steps]
cellno = [int(f.split('_')[-1].split('.')[0]) for f in meta['files']]
order = np.argsort(cellno)
hdr = ['cell', 'input_file', 'chr21_contacts', 'original'] + [f'step{s}' for s in steps] + ['fold_change_final', 'pp_increase_final']
rows = []
for i in order:
    c = cellno[i]; m = man[c - 1]
    r = D[i]
    rows.append([f'Cell_{c}', m[1], m[4]] + [f'{100*v:.2f}' for v in r] +
                [f'{r[-1]/r[0]:.1f}' if r[0] > 0 else 'inf', f'{100*(r[-1]-r[0]):.2f}'])
mean = D.mean(0)
rows.append(['mean_per_cell', '', '', *[f'{100*v:.2f}' for v in mean], f'{mean[-1]/mean[0]:.1f}', f'{100*(mean[-1]-mean[0]):.2f}'])
rows.append(['population_map', 'pooled raw / mean of completed slices', '', f'{100*pop_obs:.2f}',
             *[f'{100*v:.2f}' for v in pop_mean], f'{pop_mean[-1]/pop_obs:.1f}', f'{100*(pop_mean[-1]-pop_obs):.2f}'])
with open(f'{out_dir}/density_by_step_300kb.tsv', 'w') as fh:
    fh.write('\t'.join(hdr) + '\n'); [fh.write('\t'.join(map(str, r)) + '\n') for r in rows]
say('\t'.join(hdr)); [say('\t'.join(map(str, r))) for r in rows]
say(f'  upper bound (only the 119 bins with any read in any cell can be filled): {100*(119/161)**2:.2f}%')
open(f'{out_dir}/verification_report.txt', 'w').write('\n'.join(lines) + '\n')
