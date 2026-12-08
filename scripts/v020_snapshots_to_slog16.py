"""v020: shrink ADMM snapshot files to half size without changing any network training target.

For every snapshots/X_iter{t:04d}.npy of a run (float32 upper triangle of X_t) except the final iterate,
write snapshots/X_iter{t:04d}.slog16.npy = float16 slog(X_t) = sign(X) log1p|X| of the same triangle and
delete the float32 file. v008_global_multichrom.py trains layer k against slog(X_{t_k}).half(), so the stored
array IS the target, bit for bit (checked on chr19 before writing this: all 9 iterations identical). Plain
float16 of X is not usable: X reaches ~1.2e5 > 65504 (overflow to inf) and ~22% of targets change.
The final iterate (X_iter0149 for 150 iterations, the evaluation reference and FLAMINGO input) and the duals
stay as they are. src/lrtc_dataset_utils.py (LRTCRun.slog16 / has_slog16) reads the new files.

Safety, per file: the float16 array is written to a temp name, renamed, read back and compared exactly with
slog(float32 file).half() recomputed from the original; only then is the original deleted. Re-running is
safe (finished files are skipped; a file with both versions is re-checked before its original is removed).
With --check_full the first converted iteration of each run is also compared on the full (I,N,N) tensor:
LRTCRun.slog16(t) vs slog(LRTCRun.X(t)).half() of the float32 file, before deletion.

    python v020_snapshots_to_slog16.py --inst DIR [DIR ...] [--dry_run] [--check_full]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import slog  # noqa: E402


def target16(U):
    return slog(torch.from_numpy(np.ascontiguousarray(U, dtype=np.float32))).half().numpy()


def convert_run(inst, dry_run, check_full):
    final_it = int(np.load(os.path.join(inst, 'final_dual.npz'))['n_iter']) - 1
    run = LRTCRun(inst)
    snap = os.path.join(inst, 'snapshots')
    its = sorted(int(f[6:10]) for f in os.listdir(snap) if f.startswith('X_iter') and f.endswith('.npy'))
    its = sorted(set(its) - {final_it})
    freed = 0
    for i, t in enumerate(its):
        f32, f16 = run._snap(t), run._snap(t, True)
        if not os.path.exists(f32):
            print(f'  iter {t}: already slog16 only', flush=True); continue
        U = np.load(f32)
        S = target16(U)
        if not np.isfinite(S.astype(np.float32)).all():
            raise SystemExit(f'non-finite slog16 values in {f32}: stopping, nothing deleted for this file')
        if dry_run:
            print(f'  iter {t}: would write {S.nbytes/1e9:.2f} GB, free {os.path.getsize(f32)/1e9:.2f} GB', flush=True)
            continue
        if not os.path.exists(f16):
            np.save(f16 + '.tmp.npy', S)
            os.replace(f16 + '.tmp.npy', f16)
        back = np.load(f16)
        if back.dtype != np.float16 or back.shape != S.shape or not np.array_equal(back.view(np.uint16), S.view(np.uint16)):
            raise SystemExit(f'read-back mismatch for {f16}: original kept')
        if check_full and i == 0:
            a = run.slog16(t)
            b = slog(torch.from_numpy(run.X(t))).half().numpy()    # X(t) still reads the float32 file here
            if not np.array_equal(a.view(np.uint16), b.view(np.uint16)):
                raise SystemExit(f'full-tensor target mismatch at iter {t} in {inst}: original kept')
            print(f'  iter {t}: full-tensor target bit-identical', flush=True)
            del a, b
        sz = os.path.getsize(f32)
        os.remove(f32)
        freed += sz - os.path.getsize(f16)
        print(f'  iter {t}: converted, freed {(sz - os.path.getsize(f16))/1e9:.2f} GB', flush=True)
    return freed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inst', nargs='+', required=True, help='high_resolution_instrumented directories')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--check_full', action='store_true')
    a = p.parse_args()
    total = 0
    for inst in a.inst:
        print(inst, flush=True)
        if not os.path.exists(os.path.join(inst, 'final_dual.npz')):
            print('  no final_dual.npz (run unfinished): skipped', flush=True); continue
        total += convert_run(inst, a.dry_run, a.check_full)
    print(json.dumps(dict(freed_gb=round(total / 1e9, 2), dry_run=a.dry_run)), flush=True)


if __name__ == '__main__':
    main()
