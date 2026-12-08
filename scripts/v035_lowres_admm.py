"""v035: the 300 kb (low-resolution) step of Tensor-FLAMINGO for a K562 chromosome, in Python.

The R preprocessing (data_preprocess.R) stops on chr22 because one cell has no chr22 contacts. The 30 kb chr22 input
used everywhere else was built with the Python port (scripts/v006_admm_lean.build_input, tflamingo_prep), so the
300 kb input is built the same way and completed with the reference faithful ADMM (src/lrtc_core.admm, float64,
150 iterations, mu 1e-4, rho 1.1: the published settings).

    python v035_lowres_admm.py --chrom chr22 --out <dir>            -> <dir>/low_resolution.npy (I, N, N), cells in tensor order
    python v035_lowres_admm.py --chrom chr21 --out <dir> --check <pipeline3 low_resolution.npy>
(--check compares with the published pipeline's own 300 kb tensor for the same chromosome)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
from v006_admm_lean import build_input  # noqa: E402
from lrtc_core import admm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--chrom', required=True)
p.add_argument('--out', required=True)
p.add_argument('--res', type=int, default=300000)
p.add_argument('--check', default='')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
M, files = build_input(a.chrom, a.res)
print(a.chrom, 'input', M.shape, 'observed', int((M != 0).sum()), flush=True)
r = admm(M.astype(np.float64), mode='faithful', max_iter=150)
X = np.real(r['X']).astype(np.float32)
np.save(os.path.join(a.out, 'low_resolution.npy'), X)
json.dump(dict(chrom=a.chrom, res=a.res, files=files, seconds=time.time() - t0),
          open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
print('wrote', os.path.join(a.out, 'low_resolution.npy'), X.shape, f'{time.time() - t0:.0f}s', flush=True)
if a.check:
    R = np.real(np.load(a.check))
    print('vs pipeline: shape', R.shape, 'max |diff| / max |ref| =', float(np.abs(X - R).max() / np.abs(R).max()))
