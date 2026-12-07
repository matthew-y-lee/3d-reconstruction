"""Same as src/Extract_matrix_from_LRTC.py (IF < t -> NaN, PD = IF^-alpha) but writes
gzip-compressed text with 10 significant digits to save disk space."""
import argparse, os
import numpy as np
p = argparse.ArgumentParser('')
p.add_argument('-i', required=True); p.add_argument('-o', required=True)
p.add_argument('-t', default=1.0, type=float); p.add_argument('-alpha', default=0.25, type=float)
a = p.parse_args()
os.makedirs(a.o, exist_ok=True)
dat = np.load(a.i, mmap_mode='r')
for idx in range(dat.shape[0]):
    if_mat = np.real(np.array(dat[idx]))
    if_mat[if_mat < a.t] = np.nan
    pd_mat = if_mat ** (-a.alpha)
    np.savetxt(f'{a.o}/IF_Cell_{idx+1}.txt.gz', if_mat, fmt='%.10g')
    np.savetxt(f'{a.o}/PD_Cell_{idx+1}.txt.gz', pd_mat, fmt='%.10g')
    print('cell', idx + 1, 'valid entries', int(np.isfinite(if_mat).sum()), flush=True)
