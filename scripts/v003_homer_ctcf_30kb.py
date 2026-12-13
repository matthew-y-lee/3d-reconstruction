"""v003: CTCF motif at 30 kb TAD boundaries (v003_call_tads_30kb.py), HOMER v5.1, K562 chr21 hg19.

Same design as v002_homer_ctcf.py at 30 kb: boundary bins (target) and valid bins > 2 bins from a boundary
(background) tiled into 1 kb windows (> 10% N dropped); HOMER known-motif enrichment (-size given,
GC-normalised, -mask: soft-masked repeats ignored, unlike v002), optional de novo (-len 12,16,20) against a
random background subsample (2x the target windows, seed 0). Genome-wide CTCF sites (v002 scan,
<ext>/v002_nn_flamingo/homer/chr21_ctcf_sites.txt) per 30 kb bin: boundary vs background (one-sided
Mann-Whitney), Spearman with the insulation score, and the partial Spearman given the GC fraction.
Writes output/v003_homer_ctcf_30kb_summary{tag}.tsv; HOMER output in <ext>/v003_tflamingo_30kb/homer/.
Usage: python v003_homer_ctcf_30kb.py --sources admm_hr,published_3d [--denovo admm_hr] [--tag _x] [--skip_known]
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import argparse
import glob
import os
import re
import subprocess

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

ROOT = _REPO
EXT = os.environ.get('TFL_EXT', 'data')
O = f'{EXT}/v003_tflamingo_30kb'
H = f'{O}/homer'
FA = f'{EXT}/genome/hg19/chr21.fa'
HB = '$HOMER_ENV'
ENV = dict(os.environ, PATH=f'{HB}/bin:' + os.environ['PATH'])
SCAN = f'{EXT}/v002_nn_flamingo/homer/chr21_ctcf_sites.txt'
RES, TILE = 30000, 1000
p = argparse.ArgumentParser()
p.add_argument('--sources', default='admm_hr')
p.add_argument('--denovo', default='')
p.add_argument('--tag', default='')
p.add_argument('--skip_known', action='store_true')
p.add_argument('--cpu', default='2')
a = p.parse_args()
os.makedirs(f'{H}/preparsed', exist_ok=True)
raw = ''.join(l.strip() for l in open(FA) if not l.startswith('>'))
seq = raw.upper()
N = int(np.load(f'{ROOT}/output/v003_insulation_30kb.npz')['valid_bin'].shape[0])


def read_bins(f):
    return [int(l.split('\t')[1]) // RES for l in open(f)]


def tiles(bins, path):
    n = 0
    with open(path, 'w') as fh:
        for b in bins:
            for s in range(b * RES, min((b + 1) * RES, len(seq)), TILE):
                w = seq[s:s + TILE]
                if len(w) == TILE and w.count('N') <= 0.1 * TILE:
                    fh.write(f'chr21\t{s}\t{s + TILE}\tt{s}\t.\t+\n'); n += 1
    return n


def homer(target, bg, out, extra):
    cmd = ['findMotifsGenome.pl', target, FA, out, '-size', 'given', '-bg', bg, '-p', a.cpu, '-mask',
           '-preparsedDir', f'{H}/preparsed'] + extra
    with open(out + '.log', 'w') as lg:
        return subprocess.run(cmd, env=ENV, stdout=lg, stderr=subprocess.STDOUT).returncode


def known(out):
    f = f'{out}/knownResults.txt'
    if not os.path.exists(f):
        return {}
    rows = [l.rstrip('\n').split('\t') for l in open(f)][1:]
    res = {'top': [f"{r[0].split('/')[0]} (p={r[2]}, q={r[4]})" for r in rows[:5]]}
    for rank, r in enumerate(rows, 1):
        name = r[0].split('/')[0]
        for key in ('CTCF', 'BORIS'):
            if name.startswith(key + '(') and key not in res:
                res[key] = dict(rank=rank, n_known=len(rows), p=r[2], q=r[4], pct_target=r[6], pct_bg=r[8])
    return res


def denovo(out):
    rows = []
    for f in sorted(glob.glob(f'{out}/homerResults/motif[0-9]*.motif'), key=lambda x: int(re.findall(r'motif(\d+)', x)[0])):
        if 'similar' in f or 'RV' in f:
            continue
        h = open(f).readline().rstrip('\n').split('\t')
        rows.append((h[0].lstrip('>'), h[1].split('BestGuess:')[-1], h[5] if len(h) > 5 else ''))
    return rows


summary = []
for k in a.sources.split(','):
    tb, bb = read_bins(f'{O}/tads/{k}_boundaries.bed'), read_bins(f'{O}/tads/{k}_background.bed')
    nt, nb = tiles(tb, f'{H}/{k}_target_1kb.bed'), tiles(bb, f'{H}/{k}_background_1kb.bed')
    row = dict(source=k, boundary_bins=len(tb), background_bins=len(bb), target_windows=nt, background_windows=nb)
    if not a.skip_known:
        rc = homer(f'{H}/{k}_target_1kb.bed', f'{H}/{k}_background_1kb.bed', f'{H}/known_{k}', ['-nomotif'])
        kc = known(f'{H}/known_{k}')
        row.update({f'{m}_{f}': kc.get(m, {}).get(f, '') for m in ('CTCF', 'BORIS')
                    for f in ('rank', 'n_known', 'p', 'q', 'pct_target', 'pct_bg')})
        row['top5_known'] = '; '.join(kc.get('top', []))
        print(k, 'known rc', rc, row, flush=True)
    if k in a.denovo.split(','):
        bgl = open(f'{H}/{k}_background_1kb.bed').readlines()
        keep = np.sort(np.random.default_rng(0).choice(len(bgl), min(len(bgl), 2 * nt), replace=False))
        open(f'{H}/{k}_background_1kb_denovo.bed', 'w').writelines(bgl[i] for i in keep)
        rc = homer(f'{H}/{k}_target_1kb.bed', f'{H}/{k}_background_1kb_denovo.bed', f'{H}/denovo_{k}',
                   ['-len', '12,16,20', '-S', '10', '-nlen', '2'])
        dn = denovo(f'{H}/denovo_{k}')
        hit = [i for i, d in enumerate(dn, 1) if 'ctcf' in d[1].lower() or 'boris' in d[1].lower()]
        row['denovo_ctcf_rank'] = hit[0] if hit else 'not found'
        row['denovo_top'] = ' | '.join(f'{d[0]}~{d[1][:40]} ({d[2]})' for d in dn[:6])
        print(k, 'de novo rc', rc, row['denovo_ctcf_rank'], row['denovo_top'], flush=True)
    summary.append(row)

starts = np.array([int(l.split('\t')[1]) for l in open(SCAN) if l.startswith('chr21')])
sites = np.bincount(starts // RES, minlength=N)[:N].astype(float)
acgt = np.array([sum(seq[b * RES:(b + 1) * RES].count(c) for c in 'ACGT') for b in range(N)])
gcn = np.array([seq[b * RES:(b + 1) * RES].count('G') + seq[b * RES:(b + 1) * RES].count('C') for b in range(N)])
gc = gcn / np.maximum(acgt, 1)
dens = np.where(acgt > 0.5 * RES, sites / np.maximum(acgt, 1) * 1e5, np.nan)
ins = np.load(f'{ROOT}/output/v003_insulation_30kb.npz')


def resid(x, z):
    rx, rz = rankdata(x), rankdata(z)
    return rx - np.polyval(np.polyfit(rz, rx, 1), rz)


for row in summary:
    k = row['source']
    tb, bb = read_bins(f'{O}/tads/{k}_boundaries.bed'), read_bins(f'{O}/tads/{k}_background.bed')
    x, y = dens[tb], dens[bb]; x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    row['ctcf_per100kb_boundary_mean'] = f'{np.mean(x):.2f}'
    row['ctcf_per100kb_background_mean'] = f'{np.mean(y):.2f}'
    row['frac_bins_with_ctcf_boundary_vs_bg'] = f'{np.mean(x > 0):.3f} vs {np.mean(y > 0):.3f}'
    row['ctcf_mannwhitney_p_greater'] = f'{mannwhitneyu(x, y, alternative="greater").pvalue:.3g}'
    iv = ins[f'pop_{k}']; ok = np.isfinite(iv) & np.isfinite(dens)
    r, pv = spearmanr(iv[ok], dens[ok]); rp, pp = spearmanr(resid(iv[ok], gc[ok]), resid(dens[ok], gc[ok]))
    row['spearman_insulation_vs_ctcf'] = f'{r:.3f} (p={pv:.2g})'
    row['partial_given_gc'] = f'{rp:.3f} (p={pp:.2g})'
keys = list(dict.fromkeys(k for r in summary for k in r))
out = f'{ROOT}/output/v003_homer_ctcf_30kb_summary{a.tag}.tsv'
with open(out, 'w') as fh:
    fh.write('\t'.join(keys) + '\n')
    for r in summary:
        fh.write('\t'.join(str(r.get(k, '')) for k in keys) + '\n')
print(open(out).read())
