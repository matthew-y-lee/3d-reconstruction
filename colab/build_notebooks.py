"""Build the Colab notebooks with the current source modules embedded (%%writefile cells), so the
notebooks are self-contained.  Usage:  python colab/build_notebooks.py <output_dir>"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "colab")


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                source=s.strip("\n").splitlines(True))


def writefile(rel, dest_var="CODE"):
    src = open(os.path.join(ROOT, rel)).read()
    name = os.path.basename(rel)
    return code(f"%%writefile {{{dest_var}}}/{name}\n" + src)


def notebook(cells, gpu=False):
    meta = dict(kernelspec=dict(name="python3", display_name="Python 3"),
                language_info=dict(name="python"), colab=dict(provenance=[]))
    if gpu:
        meta["accelerator"] = "GPU"
    return dict(nbformat=4, nbformat_minor=5, metadata=meta, cells=cells)


COMMON_SRC = ["src/tflamingo_prep.py", "src/LRTC_instrumented.py", "src/lrtc_core.py"]

KEEPALIVE_MD = """
### Keeping the session alive
* Colab runs on Google's machines, but the runtime is tied to this browser tab: if the computer
  sleeps or the tab closes, Colab treats the session as idle and recycles it (~90 min on the free
  tier; 12-24 h maximum lifetime). Keep the computer awake (macOS: `caffeinate -dimsu` in a
  terminal, or *Keep computer awake* in the Claude app) and keep this tab open.
* Colab Pro+ "background execution" keeps running after the tab closes.
* Everything here is **resumable**: outputs go to Google Drive one file at a time and are
  skipped on restart. If the runtime is recycled, reconnect and *Run all* again.
"""

# ----------------------------------------------------------------------------- data generation
gen = notebook([
    md("""
# Tensor-FLAMINGO: generate low-rank tensor completion (LRTC) training data

Builds many tensor-completion problems from the four single-cell datasets used in the
Tensor-FLAMINGO paper and solves each with the exact ADMM t-SVD algorithm. Both targets are
saved: **faithful** (the published code) and **corrected** (textbook t-SVT). Part of the
trajectory is saved too: X snapshots, plus the dual on the observed entries and mu at every
iteration.

| dataset | GEO | assembly | cells |
|---|---|---|---|
| `k562_snhic` | GSE80006 | hg19 | 34 nuclei (19 with >=7 chr21 contacts) |
| `dipc_gm12878` | GSE117876 | hg19 | 16 |
| `schic_mesc` | GSE80280 | mm10 | 8 |
| ~~`snm3c_mesc`~~ | GSE124391 | mm10 | 351 (left out by default: too big as a whole dataset) |

Every problem uses **all cells** of its dataset.

**Runtime:** a GPU runtime is fastest. Window problems of the same shape are stacked into
batches and solved together by a batched PyTorch ADMM (`lrtc_gpu.py`), while the CPU cores
build the next problems. The GPU solver matches the CPU solver to ~1e-14: same slices, the
published code's quirks, convergence rule and logs. Problem IDs and files are identical too, so a
GPU run continues in the same folder as an earlier CPU run.
* **A100**: use `GPU_DTYPE = 'float64'` (exact targets; A100 float64 is fast).
* **T4 / L4**: their float64 is slow (~1/32 of float32). Run the benchmark cell to compare
  float64 and float32 on your GPU. float32 targets differ from the exact solution by ~1e-4
  relative.
* **No GPU**: everything also runs on a CPU runtime (`DEVICE = 'cpu'`), one problem per core.
""" + KEEPALIVE_MD),
    code("""
from google.colab import drive
drive.mount('/content/drive')
import os
BASE = '/content/drive/MyDrive/tflamingo_lrtc'      # everything is written here
CODE = f'{BASE}/code'; RAW = f'{BASE}/raw'; PROBLEMS = f'{BASE}/problems'; LOGS = f'{BASE}/logs'
for d in (CODE, RAW, PROBLEMS, LOGS): os.makedirs(d, exist_ok=True)
print('CPU cores:', os.cpu_count())
"""),
    md("## Source code (written to Drive)"),
    *[writefile(p) for p in COMMON_SRC + ["src/lrtc_gpu.py", "src/generate_training_data.py"]],
    md("""
## Configuration
Defaults: 3 datasets x every chromosome x (1 whole-chromosome 300 kb problem + 30 windows at 30 kb)
= about 2,000 problems, **~13 GB** on Drive; roughly 15-20 h on a 2-core CPU-only runtime (a GPU runtime is much faster: see the benchmark)
(proportionally less with more cores). Each window problem takes ~20-90 s on one core and
3-17 MB (the ~25 % that keep trajectories are the large ones). Lower `N_WINDOWS` or set `CHROMS`
for a smaller first pass. snm3C (351 cells) is left out: as a whole dataset each window problem
would take ~15 min and ~90 MB (~50 GB total).
Hold out a chromosome per species for validation in the training notebook (e.g. chr18).
"""),
    code("""
DATASETS = ['k562_snhic', 'dipc_gm12878', 'schic_mesc']   # 'snm3c_mesc' left out (too big as a whole dataset)
CHROMS = 'all'            # every autosome + chrX; or e.g. 'chr21' / 'chr19,chr18'
N_WINDOWS = 30            # 30 kb window problems per chromosome per dataset
WINDOW_SIZES = '128,192,256'
MODES = 'faithful,corrected'
WORKERS = os.cpu_count()   # CPU processes: solve problems (cpu) or build them for the GPU
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
GPU_DTYPE = 'float64'      # exact targets; on T4/L4 consider 'float32' (see the benchmark below)
EXTRA = {'k562_snhic': '--min_cell_contacts 7'}   # K562: the 19-cell set of the paper run
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '')
"""),
    md("""
### Optional: benchmark (about 1-3 min)
Times one batch of 256-bin, 19-cell window problems (150 faithful iterations) on the GPU in
float64 and float32, against the numpy solver on one CPU core. A problem's numpy time divided
by the GPU time per problem is the speed-up per core.
"""),
    code("""
import sys, time, numpy as np
sys.path.insert(0, CODE)
import lrtc_core as lc, lrtc_gpu as lg
rng = np.random.default_rng(0)
def fake(W=256, I=19, dens=0.02):
    M = np.zeros((I, W, W)); m = rng.random((I, W, W)) < dens
    M[m] = rng.lognormal(0, 1, m.sum()); return M
t = time.time(); lc.admm(fake(), 'faithful', 150); t_cpu = time.time() - t
print(f'numpy, 1 core: {t_cpu:.1f} s/problem')
if DEVICE == 'cuda':
    for dt in (torch.float64, torch.float32):
        B = min(32, lg.batch_size_for(19, 256, 0.7 * torch.cuda.get_device_properties(0).total_memory / 1e9, dt))
        Ms = [fake() for _ in range(B)]
        torch.cuda.synchronize(); t = time.time()
        lg.admm_batch(Ms, 'faithful', 150, device='cuda', dtype=dt); torch.cuda.synchronize()
        g = (time.time() - t) / B
        print(f'GPU {str(dt):14s} batch {B}: {g:.2f} s/problem  ({t_cpu / g:.0f}x one CPU core)')
"""),
    md("""
## Run (background processes; safe to re-run)
The generator runs as a background process per dataset, logging to `LOGS`. The next cell
returns immediately; use the monitor cell to watch progress.
"""),
    code("""
import subprocess, shlex
procs = {}
def launch(ds):
    log = open(f'{LOGS}/{ds}.log', 'a')
    cmd = (f'python -u {CODE}/generate_training_data.py --dataset {ds} --data_dir {RAW} '
           f'--out_dir {PROBLEMS} --chroms {CHROMS} --tasks full_low,windows '
           f'--n_windows {N_WINDOWS} --window_sizes {WINDOW_SIZES} --modes {MODES} '
           f'--workers {WORKERS} --device {DEVICE} --gpu_dtype {GPU_DTYPE} {EXTRA.get(ds, "")}')
    return subprocess.Popen(shlex.split(cmd), stdout=log, stderr=subprocess.STDOUT)

# run datasets one after another (each already uses all cores / the GPU)
import threading
def run_all():
    for ds in DATASETS:
        p = launch(ds); procs[ds] = p; p.wait()
threading.Thread(target=run_all, daemon=True).start()
"""),
    code("""
# monitor: re-run this cell any time
import glob, time
for ds in DATASETS:
    files = [f for f in glob.glob(f'{PROBLEMS}/{ds}/*.npz') if not os.path.basename(f).startswith(('.', '_')) and '.tmp.' not in f]
    size = sum(os.path.getsize(f) for f in files) / 1e9
    tail = open(f'{LOGS}/{ds}.log').read().strip().splitlines()[-1:] if os.path.exists(f'{LOGS}/{ds}.log') else ['(not started)']
    state = {None: 'running', 0: 'done'}.get(procs[ds].poll(), 'exited') if ds in procs else '-'
    print(f'{ds:14s} {len(files):5d} problems {size:6.2f} GB  [{state}]  {tail[0]}')
"""),
    md("""
## Loading a problem
```python
import sys, json, numpy as np; sys.path.insert(0, CODE); import lrtc_core as lc
z = np.load(path); meta = json.loads(z['meta'].item()); W, I = meta['n_bins'], meta['n_cells']
M = np.zeros((I, W, W), np.float32); M[tuple(z['obs_idx'].T)] = z['obs_val']      # input
X = lc.from_upper(z['corrected_X'], W, 'corrected')                               # target
snaps = lc.decode_f16(z['faithful_snap'])     # if meta['has_trajectory']
```
"""),
])

os.makedirs(OUT, exist_ok=True)
json.dump(gen, open(os.path.join(OUT, "01_generate_lrtc_training_data.ipynb"), "w"), indent=1)
print("wrote", os.path.join(OUT, "01_generate_lrtc_training_data.ipynb"))

if os.path.exists(os.path.join(ROOT, "src/lrtc_model.py")):
    train = notebook([
        md("""
# Train the LRTC surrogate: transformer encoder + low-rank decoder + unrolled ADMM

Trains on the problems produced by `01_generate_lrtc_training_data.ipynb`, which live in the
same Drive folder. Use a **GPU runtime** (T4 works; L4 or A100 is faster).

Checkpoints are written to `CKPT` every `--ckpt_every` steps and at each validation, using
atomic writes:
* `last.pt` holds the model, optimizer, scheduler, AMP scaler, step, data order and position,
  and RNG states. Training resumes from it automatically.
* `best.pt` holds the best validation model, for inference.
* `step_XXXXXXX.pt` are rolling snapshots (the newest `--keep_ckpts` are kept).
""" + KEEPALIVE_MD),
        code("""
from google.colab import drive
drive.mount('/content/drive')
import os, sys
BASE = '/content/drive/MyDrive/tflamingo_lrtc'
CODE = f'{BASE}/code'; PROBLEMS = f'{BASE}/problems'; CKPT = f'{BASE}/checkpoints'; LOGS = f'{BASE}/logs'
for d in (CODE, CKPT, LOGS): os.makedirs(d, exist_ok=True)
import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
"""),
        *[writefile(p) for p in COMMON_SRC + ["src/lrtc_model.py", "src/train_lrtc_model.py"]],
        md("""
## Train (background process; resumes from `CKPT/last.pt`)
Main options: `--target_mode corrected|faithful|both`; `--val_chroms` (held-out chromosomes);
`--refine_steps` (unrolled ADMM steps, 0 = transformer only); `--d_model`, `--layers`, `--rank`;
`--max_hours` (stop cleanly before Colab's limit).
"""),
        code("""
import subprocess, shlex
cmd = (f'python -u {CODE}/train_lrtc_model.py --data {PROBLEMS} --ckpt_dir {CKPT} '
       f'--target_mode corrected --val_chroms chr18 --d_model 192 --layers 8 --rank 128 '
       f'--refine_steps 2 --lr 3e-4 --total_steps 60000 --ckpt_every 500 --val_every 2000 '
       f'--max_hours 11.5 --amp')
train_proc = subprocess.Popen(shlex.split(cmd), stdout=open(f'{LOGS}/train.log', 'a'), stderr=subprocess.STDOUT)
"""),
        code("""
# monitor (re-run any time)
print('running' if train_proc.poll() is None else f'exited {train_proc.returncode}')
print(''.join(open(f'{LOGS}/train.log').readlines()[-15:]))
"""),
        md("## Load a checkpoint and predict"),
        code("""
sys.path.insert(0, CODE)
import numpy as np, json, glob, lrtc_core as lc
from lrtc_model import load_model, predict_problem
model, cfg = load_model(f'{CKPT}/best.pt', device='cuda' if torch.cuda.is_available() else 'cpu')
f = sorted(glob.glob(f'{PROBLEMS}/*/*chr18_windows*.npz'))[0]
z = np.load(f); meta = json.loads(z['meta'].item())
pred = predict_problem(model, z, mode='corrected')            # (I, W, W) numpy, linear scale
true = lc.from_upper(z['corrected_X'], meta['n_bins'], 'corrected')
from scipy.stats import spearmanr
m = np.triu(np.ones(true.shape[1:], bool), 1)
print('Spearman per cell:', [round(spearmanr(pred[c][m], true[c][m])[0], 3) for c in range(len(true))])
"""),
    ], gpu=True)
    json.dump(train, open(os.path.join(OUT, "02_train_lrtc_surrogate.ipynb"), "w"), indent=1)
    print("wrote", os.path.join(OUT, "02_train_lrtc_surrogate.ipynb"))
