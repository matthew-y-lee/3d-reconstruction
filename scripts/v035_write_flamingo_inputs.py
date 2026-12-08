"""v035: FLAMINGO input maps (IF, PD) for one cell of a completed tensor, written as .txt.gz.

Same conversion as the pipeline's src/Extract_matrix_from_LRTC.py (IF = real part, entries < 1 set to NaN,
PD = IF^-0.25), but for selected cells only and gzipped, so 30 kb inputs can be made per cell and deleted after
FLAMINGO (the local disk cannot hold all of them).

    python v035_write_flamingo_inputs.py <tensor.npy> <out dir> <cell 1-based> [<cell> ...]
"""
import os
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
X = np.load(src, mmap_mode='r')
for c in map(int, sys.argv[3:]):
    m = np.real(np.asarray(X[c - 1], dtype=np.float64)).copy()
    m[m < 1] = np.nan
    np.savetxt(os.path.join(out, f'IF_Cell_{c}.txt.gz'), m)
    np.savetxt(os.path.join(out, f'PD_Cell_{c}.txt.gz'), m ** -0.25)
    print(src, 'cell', c, 'valid entries', int(np.isfinite(m).sum()), flush=True)
