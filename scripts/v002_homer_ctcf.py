"""v002: recover the CTCF motif at TAD boundaries called from the generated Hi-C maps, with HOMER.

For each source of boundaries (v002_call_tads.py BED files):
  1. Tiles every 300 kb boundary bin (target) and every valid non-boundary bin at least 2 bins from a
     boundary (background) into 1 kb windows (HOMER refuses regions > 100 kb); windows with > 10% N
     are dropped.
  2. HOMER known-motif enrichment (findMotifsGenome.pl -size given, GC-normalised by HOMER) of target
     vs background windows: rank, p-value and % of windows with CTCF / BORIS(CTCFL).
  3. (--denovo) HOMER de novo motif discovery (-len 12,16,20) on the same target windows against a random
     subsample of the background windows (--denovo_bg_ratio x the target count); the best known match of
     each de novo motif is read from homerResults/motifN.motif.
  4. Genome-wide scan of chr21 with HOMER's CTCF motif: CTCF sites per 300 kb bin, boundary vs
     background bins (one-sided Mann-Whitney), and Spearman of site density with the insulation score.
Writes output/v002_homer_ctcf_summary.tsv and output/v002_ctcf_sites_per_bin.tsv; HOMER output stays
in <ext>/v002_nn_flamingo/homer/.
Usage: python v002_homer_ctcf.py [--denovo src1,src2] [--sources a,b,c]
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import argparse
import glob
import os
import re
import subprocess

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = _REPO
EXT = os.environ.get('TFL_EXT', 'data')
O = f'{EXT}/v002_nn_flamingo'
H = f'{O}/homer'
FA = f'{EXT}/genome/hg19/chr21.fa'
HB = '$HOMER_ENV'
ENV = dict(os.environ, PATH=f'{HB}/bin:' + os.environ['PATH'])
CTCF = f'{HB}/share/homer/motifs/ctcf.motif'
RES, TILE = 300000, 1000
p = argparse.ArgumentParser()
p.add_argument('--sources', default='')
p.add_argument('--denovo', default='')
p.add_argument('--tag', default='', help='suffix for the summary file (parallel runs)')
p.add_argument('--skip_known', action='store_true')
p.add_argument('--denovo_bg_ratio', type=float, default=2.0, help='de novo background windows per target window (random subsample, seed 0)')
a = p.parse_args()
os.makedirs(f'{H}/preparsed', exist_ok=True)

seq = ''.join(l.strip() for l in open(FA) if not l.startswith('>')).upper()
N = int(np.ceil(len(seq) / RES))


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
    cmd = ['findMotifsGenome.pl', target, FA, out, '-size', 'given', '-bg', bg, '-p', '4',
           '-preparsedDir', f'{H}/preparsed'] + extra
    with open(out + '.log', 'w') as lg:
        r = subprocess.run(cmd, env=ENV, stdout=lg, stderr=subprocess.STDOUT)
    return r.returncode


def known_ctcf(out):
    f = f'{out}/knownResults.txt'
    if not os.path.exists(f):
        return None
    rows = [l.rstrip('\n').split('\t') for l in open(f)][1:]
    res = {}
    for rank, r in enumerate(rows, 1):
        name = r[0].split('/')[0]
        if name.startswith('CTCF(') or name.startswith('BORIS('):
            key = 'CTCF' if name.startswith('CTCF(') else 'BORIS'
            if key not in res:
                res[key] = dict(rank=rank, n_known=len(rows), p=r[2], log_p=r[3], q=r[4], pct_target=r[6], pct_bg=r[8])
    res['top'] = [r[0].split('/')[0] for r in rows[:5]]
    return res


def denovo_summary(out):
    rows = []
    for f in sorted(glob.glob(f'{out}/homerResults/motif[0-9]*.motif'), key=lambda x: int(re.findall(r'motif(\d+)', x)[0])):
        if 'similar' in f or 'RV' in f:
            continue
        h = open(f).readline().rstrip('\n').split('\t')
        best = h[1].split(',BestGuess:')[-1] if 'BestGuess:' in h[1] else h[1]
        rows.append((os.path.basename(f), h[0].lstrip('>'), best, h[5] if len(h) > 5 else ''))
    return rows


srcs = a.sources.split(',') if a.sources else [os.path.basename(f)[:-len('_boundaries.bed')]
                                                for f in sorted(glob.glob(f'{O}/tads/*_boundaries.bed'))]
summary = []
for k in srcs:
    tb, bb = read_bins(f'{O}/tads/{k}_boundaries.bed'), read_bins(f'{O}/tads/{k}_background.bed')
    nt, nb = tiles(tb, f'{H}/{k}_target_1kb.bed'), tiles(bb, f'{H}/{k}_background_1kb.bed')
    row = dict(source=k, boundary_bins=len(tb), background_bins=len(bb), target_windows=nt, background_windows=nb)
    if not a.skip_known:
        rc = homer(f'{H}/{k}_target_1kb.bed', f'{H}/{k}_background_1kb.bed', f'{H}/known_{k}', ['-nomotif'])
        kc = known_ctcf(f'{H}/known_{k}') or {}
        row.update({f'{m}_{f}': kc.get(m, {}).get(f, '') for m in ('CTCF', 'BORIS')
                    for f in ('rank', 'n_known', 'p', 'pct_target', 'pct_bg')})
        row['top5_known'] = ';'.join(kc.get('top', []))
        print(k, 'known rc', rc, row, flush=True)
    if k in a.denovo.split(','):
        bgl = open(f'{H}/{k}_background_1kb.bed').readlines()
        keep = np.sort(np.random.default_rng(0).choice(len(bgl), min(len(bgl), int(a.denovo_bg_ratio * nt)), replace=False))
        open(f'{H}/{k}_background_1kb_denovo.bed', 'w').writelines(bgl[i] for i in keep)
        row['denovo_background_windows'] = len(keep)
        rc = homer(f'{H}/{k}_target_1kb.bed', f'{H}/{k}_background_1kb_denovo.bed', f'{H}/denovo_{k}',
                   ['-len', '12,16,20', '-S', '10', '-nlen', '2'])
        dn = denovo_summary(f'{H}/denovo_{k}')
        hit = [i for i, d in enumerate(dn, 1) if 'ctcf' in d[2].lower() or 'boris' in d[2].lower()]
        row['denovo_ctcf_rank'] = hit[0] if hit else 'not found'
        row['denovo_top'] = ' | '.join(f'{d[1]}~{d[2].split("/")[0]} ({d[3]})' for d in dn[:5])
        print(k, 'de novo rc', rc, row['denovo_ctcf_rank'], row['denovo_top'], flush=True)
    summary.append(row)

# ---- genome-wide CTCF motif scan, sites per 300 kb bin
scan = f'{H}/chr21_ctcf_sites.txt'
if not os.path.exists(scan):
    with open(scan, 'w') as fh:
        subprocess.run(['scanMotifGenomeWide.pl', CTCF, FA, '-bed', '-keepAll', '-p', '4'], env=ENV, stdout=fh,
                       stderr=subprocess.DEVNULL, check=True)
starts = np.array([int(l.split('\t')[1]) for l in open(scan) if l.startswith('chr21')])
sites = np.bincount(starts // RES, minlength=N)[:N].astype(float)
acgt = np.array([sum(seq[b * RES:(b + 1) * RES].count(c) for c in 'ACGT') for b in range(N)])
dens = np.where(acgt > 0.5 * RES, sites / np.maximum(acgt, 1) * 1e5, np.nan)   # sites per 100 kb of ACGT
ins = np.load(f'{ROOT}/output/v002_insulation.npz')
with open(f'{ROOT}/output/v002_ctcf_sites_per_bin.tsv', 'w') as fh:
    fh.write('bin\tstart\tctcf_sites\tacgt_bp\tsites_per_100kb\n')
    for b in range(N):
        fh.write(f'{b}\t{b * RES}\t{int(sites[b])}\t{acgt[b]}\t{dens[b]:.3f}\n')
for row in summary:
    k = row['source']
    tb, bb = read_bins(f'{O}/tads/{k}_boundaries.bed'), read_bins(f'{O}/tads/{k}_background.bed')
    x, y = dens[tb], dens[bb]
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    row['ctcf_per100kb_boundary'] = f'{np.median(x):.2f}'
    row['ctcf_per100kb_background'] = f'{np.median(y):.2f}'
    row['ctcf_mannwhitney_p_greater'] = f'{mannwhitneyu(x, y, alternative="greater").pvalue:.3g}'
    iv = ins[f'pop_{k}'] if f'pop_{k}' in ins.files else None
    if iv is not None:
        ok = np.isfinite(iv) & np.isfinite(dens)
        r, pv = spearmanr(iv[ok], dens[ok])
        row['spearman_insulation_vs_ctcf_density'] = f'{r:.3f} (p={pv:.2g})'
keys = list(dict.fromkeys(k for r in summary for k in r))
with open(f'{ROOT}/output/v002_homer_ctcf_summary{a.tag}.tsv', 'w') as fh:
    fh.write('\t'.join(keys) + '\n')
    for r in summary:
        fh.write('\t'.join(str(r.get(k, '')) for k in keys) + '\n')
print(open(f'{ROOT}/output/v002_homer_ctcf_summary{a.tag}.tsv').read())
