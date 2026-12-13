"""v002: is the insulation ~ CTCF-motif-density correlation (v002_homer_ctcf.py) more than GC content?
Spearman of the population insulation score with CTCF sites per 100 kb, with GC fraction, and the partial
Spearman (rank residuals on GC rank) controlling for GC; 300 kb bins of chr21 valid for both.
Writes output/v002_ctcf_gc_control.tsv.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = _REPO
FA = os.path.join(os.environ.get('TFL_EXT', 'data'), 'genome/hg19/chr21.fa')
RES = 300000
seq = ''.join(l.strip() for l in open(FA) if not l.startswith('>')).upper()
d = np.genfromtxt(f'{ROOT}/output/v002_ctcf_sites_per_bin.tsv', skip_header=1)[:, 4]
N = len(d)
gc = np.array([(seq[b * RES:(b + 1) * RES].count('G') + seq[b * RES:(b + 1) * RES].count('C'))
               / max(1, sum(seq[b * RES:(b + 1) * RES].count(c) for c in 'ACGT')) for b in range(N)])
ins = np.load(f'{ROOT}/output/v002_insulation.npz')


def resid(x, z):
    rx, rz = rankdata(x), rankdata(z)
    return rx - np.polyval(np.polyfit(rz, rx, 1), rz)


with open(f'{ROOT}/output/v002_ctcf_gc_control.tsv', 'w') as fh:
    fh.write('source\tn_bins\trho_ins_ctcf\tp\trho_ins_gc\trho_ctcf_gc\tpartial_rho_ins_ctcf_given_gc\tpartial_p\n')
    for k in [f[4:] for f in ins.files if f.startswith('pop_')]:
        iv = ins[f'pop_{k}']; ok = np.isfinite(iv) & np.isfinite(d)
        r1, p1 = spearmanr(iv[ok], d[ok]); r2 = spearmanr(iv[ok], gc[ok])[0]; r3 = spearmanr(d[ok], gc[ok])[0]
        rp, pp = spearmanr(resid(iv[ok], gc[ok]), resid(d[ok], gc[ok]))
        fh.write(f'{k}\t{ok.sum()}\t{r1:.3f}\t{p1:.2g}\t{r2:.3f}\t{r3:.3f}\t{rp:.3f}\t{pp:.2g}\n')
print(open(f'{ROOT}/output/v002_ctcf_gc_control.tsv').read())
