"""v005: build the Colab notebook that solves whole-chromosome 30 kb K562 tensor completions on a GPU
(scripts/v005_solve_fullchrom_gpu.py and its source modules embedded with %%writefile, so it is self-contained).
Writes output/v005_lrtc_fullchrom_gpu.ipynb.
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SRC = ['src/tflamingo_prep.py', 'src/LRTC_instrumented.py', 'src/lrtc_core.py', 'src/lrtc_gpu.py',
       'src/generate_training_data.py', 'scripts/v005_solve_fullchrom_gpu.py']


def md(s):
    return dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))


def code(s):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n').splitlines(True))


def writefile(rel):
    return code('%%writefile {CODE}/' + os.path.basename(rel) + '\n' + open(os.path.join(ROOT, rel)).read())


cells = [
    md("""
# Tensor-FLAMINGO: whole-chromosome 30 kb tensor completion on a GPU (K562 snHi-C)

Runs the pipeline's ADMM t-SVD completion (faithful mode, 150 iterations) on whole chromosomes at 30 kb,
on a GPU. On the local CPU, chr21 took about 3 h (8,622 s of ADMM, 6 cores).

* **Same input as the pipeline.** Contacts are downloaded from GEO (GSE80006) and transformed with the Python port of
  `tflamingo.linear_transformation`. On chr21 it matches the pipeline's `RawCount_Cell_k` files to 1e-10. Cells are
  the 19 cells of the chr21 run (`cell_manifest.tsv`), stacked in the pipeline's tensor order (file names sorted
  as strings).
* **Same solver numerics.** The per-iteration update is that of `lrtc_gpu.admm_batch`, which matches the CPU solver
  `lrtc_core.admm` / `LRTC_instrumented.py` to about 1e-15. The test cell below checks this on your GPU.
* **Same output layout** as `pipeline3/LRTC_high_res_contact_maps`: `high_resolution.npy`, `input_sparse.npz`,
  `iter_log.csv` and upper-triangle `snapshots/X_iter*.npy`.
* **Resumable.** A checkpoint is written to Drive every 10 iterations. After a disconnect, reconnect and *Run all*.
  A finished chromosome is skipped.

**GPU and precision.** Use an **A100** (40 or 80 GB) with `DTYPE = 'float64'`, which reproduces the CPU targets. An
L4 (24 GB) fits chr21/chr22 in float64 but its float64 is slow; there, `float32` is several times faster and
differs from the exact solution by about 1e-4 relative. A T4 (16 GB) runs chr21/chr22 only in float32. The memory
cell below lists which chromosomes fit.

**Keeping the session alive.** The runtime is tied to the browser tab. Keep the computer awake and the tab open, or
use Colab Pro+ background execution.
"""),
    code("""
from google.colab import drive
drive.mount('/content/drive')
import os
BASE = '/content/drive/MyDrive/tflamingo_lrtc'            # same folder as the other notebooks
CODE = f'{BASE}/code_fullchrom'; RAW = f'{BASE}/raw'; OUT = f'{BASE}/fullchrom_30kb'; LOGS = f'{BASE}/logs'
for d in (CODE, RAW, OUT, LOGS): os.makedirs(d, exist_ok=True)
import torch
print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
"""),
    md('## Source code (written to Drive)'),
    *[writefile(p) for p in SRC],
    md("""
## Configuration
`CHROMS` are solved one after another. chr21 reproduces the local pipeline run and serves as the check that this
notebook gives the same tensor (compare with `pipeline3/LRTC_high_res_contact_maps/high_resolution.npy`).
`SNAP_ITERS` lists the iterates saved for surrogate training; each snapshot is about 110 MB for chr22.
"""),
    code("""
CHROMS = ['chr22', 'chr21', 'chr19', 'chr20']    # in order; skip any that do not fit (see the next cell)
DTYPE = 'float64'                                 # 'float32' on T4 / L4
SNAP_ITERS = '0,1,2,3,5,10,15,20,30,50,75,100,125'
SAVE_DUAL = False                                 # dual on omega for every iteration (small; for step models)
"""),
    md('### Which chromosomes fit this GPU (estimate: ~14 complex buffers of 19 x N x N)'),
    code("""
import sys; sys.path.insert(0, CODE)
import tflamingo_prep as tp
gpu = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
print(f'GPU memory {gpu:.0f} GB')
for c in tp.CHROM_SIZES['hg19']:
    N = tp.n_bins('hg19', c, 30000)
    f64, f32 = 19 * N * N * 16 * 14 / 1e9, 19 * N * N * 8 * 14 / 1e9
    print(f'{c:6s} N={N:5d}  float64 {f64:6.1f} GB {"ok" if f64 < 0.9 * gpu else "--"}   '
          f'float32 {f32:6.1f} GB {"ok" if f32 < 0.9 * gpu else "--"}')
"""),
    md("""
### Test: GPU vs CPU solver on a 256-bin block of chr21 (about 1 min)
Downloads the K562 contacts on first use (34 files from GEO).
"""),
    code("""
import subprocess, numpy as np, shutil
T = '/content/gputest'; shutil.rmtree(T, ignore_errors=True)
r = subprocess.run(f'python {CODE}/v005_solve_fullchrom_gpu.py --chrom chr21 --data_dir {RAW} --out_dir {T} '
                   f'--crop 979:1235 --max_iter 15 --dtype {DTYPE} --snap_iters 5', shell=True, capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-2000:])
import lrtc_core as lc
z = np.load(f'{T}/chr21_30kb/high_resolution_instrumented/input_sparse.npz')
M = np.zeros(tuple(z['shape'])); M[tuple(z['idx'].T)] = z['val']
ref = lc.admm(M, 'faithful', 15)['X']
G = np.load(f'{T}/chr21_30kb/high_resolution.npy')
print('max relative difference GPU vs CPU:', np.abs(G - ref).max() / np.abs(ref).max())
"""),
    md('## Run (background process; re-running this cell resumes)'),
    code("""
import subprocess, shlex, threading
procs = {}
def run_all():
    for c in CHROMS:
        cmd = (f'python -u {CODE}/v005_solve_fullchrom_gpu.py --chrom {c} --data_dir {RAW} --out_dir {OUT} '
               f'--dtype {DTYPE} --snap_iters {SNAP_ITERS}' + (' --save_dual' if SAVE_DUAL else ''))
        p = subprocess.Popen(shlex.split(cmd), stdout=open(f'{LOGS}/fullchrom_{c}.log', 'a'), stderr=subprocess.STDOUT)
        procs[c] = p; p.wait()
threading.Thread(target=run_all, daemon=True).start()
"""),
    code("""
# monitor: re-run any time
for c in CHROMS:
    f = f'{LOGS}/fullchrom_{c}.log'
    st = {None: 'running', 0: 'done'}.get(procs[c].poll(), 'exited') if c in procs else '-'
    tail = open(f).read().strip().splitlines()[-2:] if os.path.exists(f) else ['(not started)']
    print(f'{c:6s} [{st}]', *tail, sep='\\n   ')
"""),
    md("""
## Optional: compare chr21 with the local pipeline tensor
Copy `pipeline3/LRTC_high_res_contact_maps/high_resolution.npy` (390 MB) to `BASE/compare/` first.
"""),
    code("""
ref_f = f'{BASE}/compare/high_resolution.npy'
if os.path.exists(ref_f) and os.path.exists(f'{OUT}/chr21_30kb/high_resolution.npy'):
    A = np.real(np.load(ref_f, mmap_mode='r')); B = np.load(f'{OUT}/chr21_30kb/high_resolution.npy', mmap_mode='r')
    print('max relative difference vs pipeline:', max(np.abs(A[k] - B[k]).max() for k in range(19)) / np.abs(A).max())
"""),
    md("""
## Using the outputs
`OUT/<chrom>_30kb/high_resolution.npy` replaces `pipeline3/LRTC_high_res_contact_maps/high_resolution.npy`. Tensor
slice s is the cell in `high_resolution_input_file_index.csv`. As in the pipeline, FLAMINGO's `Cell_k` is slice
k-1, and in faithful mode output slices s and 19-s are near-copies.
"""),
]
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python'),
                        colab=dict(provenance=[]), accelerator='GPU'))
out = f'{ROOT}/output/v005_lrtc_fullchrom_gpu.ipynb'
json.dump(nb, open(out, 'w'), indent=1)
print('wrote', out)
