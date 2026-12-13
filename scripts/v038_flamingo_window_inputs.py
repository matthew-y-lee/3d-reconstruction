"""v038: FLAMINGO inputs for the Takei windows of one completed R6 tensor (ADMM, or a network prediction saved in the
same LRTCRun layout), every slice.

The 30 kb ADMM ran on 200-bin windows [lo, hi) (out/v023_r6_tensors/takei_windows_30kb.tsv); FLAMINGO's divide_domain
cuts the 30 kb map into 300 kb domains of 10 bins from bin 0, so the window is trimmed to whole 300 kb bins
[ceil(lo/10)*10, floor(hi/10)*10) (190 bins; the Takei region is inside every window). The backbone map is the same
tensor's whole-chromosome 300 kb completion cut to those 300 kb bins (19 bins).
Conversion as the pipeline (src/Extract_matrix_from_LRTC.py, v035): IF = completed value, entries < 1 -> NaN,
PD = IF^-0.25. Writes <out>/<window>/{low,high}/{IF,PD}_Cell_<k>.txt.gz (k = slice + 1) and window.json.

    python v038_flamingo_window_inputs.py --run300 DIR --run30 DIR --windows TSV --chrom chr19 --out DIR
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from lrtc_dataset_utils import LRTCRun  # noqa: E402


def final(run_dir):
    r = LRTCRun(run_dir)
    n = int(np.load(os.path.join(run_dir, 'final_dual.npz'))['n_iter'])
    return r.X(n - 1)


def write(M, d, k):
    os.makedirs(d, exist_ok=True)
    m = np.array(M, dtype=np.float64)
    m[m < 1] = np.nan
    np.savetxt(os.path.join(d, f'IF_Cell_{k}.txt.gz'), m)
    np.savetxt(os.path.join(d, f'PD_Cell_{k}.txt.gz'), m ** -0.25)
    return int(np.isfinite(m).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run300', required=True, help='high_resolution_instrumented of <tensor>/<chrom>_300kb')
    p.add_argument('--run30', required=True, help='high_resolution_instrumented of <tensor>/<chrom>_30kb_crop<lo>-<hi>')
    p.add_argument('--windows', required=True)
    p.add_argument('--chrom', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    import pandas as pd
    w = pd.read_csv(a.windows, sep='\t').set_index('chrom').loc[a.chrom]
    lo, hi = int(w.lo), int(w.hi)
    alo, ahi = -(-lo // 10) * 10, (hi // 10) * 10
    X30 = final(a.run30)                    # (I, 200, 200), window [lo, hi)
    X300 = final(a.run300)                  # (I, N300, N300), whole chromosome
    assert X30.shape[1] == hi - lo, (X30.shape, lo, hi)
    assert X30.shape[0] == X300.shape[0]
    I = X30.shape[0]
    h = X30[:, alo - lo:ahi - lo, alo - lo:ahi - lo]
    l = X300[:, alo // 10:ahi // 10, alo // 10:ahi // 10]
    d = os.path.join(a.out, a.chrom)
    valid = []
    for k in range(I):
        valid.append((write(l[k], f'{d}/low', k + 1), write(h[k], f'{d}/high', k + 1)))
    json.dump(dict(chrom=a.chrom, window_lo=lo, window_hi=hi, aligned_lo=alo, aligned_hi=ahi, res_high=30000,
                   res_low=300000, slices=I, region_lo_bin=int(w.region_lo_bin), region_hi_bin=int(w.region_hi_bin),
                   valid_low_high=valid), open(f'{d}/window.json', 'w'), indent=1)
    print(f'{a.chrom}: {I} slices, high {ahi - alo} bins [{alo},{ahi}), low {(ahi - alo) // 10} bins; '
          f'valid entries low/high (slice 1) {valid[0]}', flush=True)


if __name__ == '__main__':
    main()
