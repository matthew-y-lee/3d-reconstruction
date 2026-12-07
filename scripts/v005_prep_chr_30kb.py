"""v005: transformed 30 kb input maps for a whole K562 chromosome other than chr21, in the exact format of the
pipeline's highres_contact_maps_transformed/RawCount_Cell_k.txt, so LRTC_instrumented.py solves it the same way
as chr21 (pipeline3/LRTC_high_res_contact_maps).

Cells: the 19 cells of the chr21 run (cell_manifest.tsv, Cell_k = input_order k), whatever their contacts on the
new chromosome. Transform: tflamingo_prep.linear_transform (port of tflamingo.linear_transformation).
Check first: the same code on chr21 must reproduce the pipeline's chr21 RawCount files.
Usage: python v005_prep_chr_30kb.py chr22
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, f'{ROOT}/src')
import generate_training_data as g  # noqa: E402
import tflamingo_prep as tp  # noqa: E402

EXT = os.environ.get('TFL_EXT', 'data')
RES = 30000
chrom = sys.argv[1]
OUT = f'{EXT}/v005_{chrom}_30kb/highres_contact_maps_transformed'
gsm = [l.split('\t')[2] for l in open(f'{EXT}/cell_manifest.tsv')][1:]
contacts, cells = g.load_contacts('k562_snhic', f'{EXT}/gen_test/raw', ['chr21', chrom])
idx = [[c['gsm'] for c in cells].index(x) for x in gsm]


def transformed(ch):
    N = tp.n_bins('hg19', ch, RES)
    binned = [tp.bin_contacts(contacts[ch][k], RES, N) for k in idx]
    return [tp.to_dense(t, N) for t in tp.linear_transform(binned, RES)], N


T21, N21 = transformed('chr21')
err = 0.0
for k in (1, 2, 5, 12, 19):
    R = np.loadtxt(f'{EXT}/pipeline3/highres_contact_maps_transformed/RawCount_Cell_{k}.txt')
    err = max(err, np.abs(R - T21[k - 1]).max() / np.abs(R).max())
    assert (R != 0).sum() == (T21[k - 1] != 0).sum(), k
print(f'chr21 check: N={N21}, max relative difference {err:.2e}')
assert err < 1e-6

T, N = transformed(chrom)
os.makedirs(OUT, exist_ok=True)
for k, M in enumerate(T, 1):
    np.savetxt(f'{OUT}/RawCount_Cell_{k}.txt', M, fmt='%.10g', delimiter='\t')
print(chrom, 'N =', N, 'observed entries per cell:', [int((M != 0).sum()) for M in T])
