"""Cut generated LRTC problems (generate_training_data.py npz files) into W x W diagonal windows that
train_single_tensor.py --extra_dir can stream from disk (memory-mapped, shared by parallel runs).
  python build_extra_crops.py --problems DIR [DIR ...] --out DIR [--window 96] [--stride 48]
         [--exclude_chroms chr21] [--start_iters 10] [--dataset k562_snhic]

Per window k (all arrays float16, slog space = sign * log1p|x|, faithful-mode ADMM):
  M.npy  (n, I, W, W)  transformed input           T.npy (n, I, W, W)  completed tensor (target)
  S<t>.npy (n, I, W, W) ADMM iterate X_t (after iteration t): the stored snapshot if there is one, else
                        recomputed with lrtc_core.admm (same solver; matches stored X_20 to float16 precision)
crops.json: per window {problem_id, chrom, task, res, start, cells (GSM ids in tensor order)}.
Windows only cover bins that hold data (first..last occupied bin of the problem).
The test chromosome (chr21) is excluded by default, so nothing of the evaluation tensor is seen.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lrtc_core as lc  # noqa: E402


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problems", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--window", type=int, default=96)
    p.add_argument("--stride", type=int, default=48)
    p.add_argument("--exclude_chroms", default="chr21")
    p.add_argument("--start_iters", default="5,10")
    p.add_argument("--datasets", default="k562_snhic", help="comma list of datasets to include")
    p.add_argument("--mode", default="faithful")
    a = p.parse_args()
    excl = set(c for c in a.exclude_chroms.split(",") if c)
    sits = [int(s) for s in a.start_iters.split(",") if s]
    files = sorted({f for d in a.problems for f in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True)
                    if not os.path.basename(f).startswith("._")})          # skip macOS AppleDouble files
    dsets = set(a.datasets.split(","))
    W = a.window
    plan = []                                                    # (file, meta, starts)
    for f in files:
        try:
            # files written by our own generator; meta is a 0-d object array (JSON string)
            z = np.load(f, allow_pickle=True)
            meta = json.loads(z["meta"].item())
        except Exception as e:                                   # noqa: BLE001
            print("skip (unreadable):", f, e); continue
        if meta.get("dataset") not in dsets or meta.get("chrom") in excl or f"{a.mode}_X" not in z.files:
            continue
        n = meta["n_bins"]
        occ = np.unique(np.concatenate([z["obs_idx"][:, 1], z["obs_idx"][:, 2]]))
        lo, hi = int(occ.min()), int(occ.max()) + 1
        if hi - lo < W:
            lo, hi = max(0, min(lo, n - W)), max(0, min(lo, n - W)) + min(W, n)
        if n < W:
            continue
        starts = sorted(set(list(range(lo, hi - W + 1, a.stride)) + [hi - W]))
        plan.append((f, meta, starts))
    n_tot = sum(len(s) for _, _, s in plan)
    if not n_tot:
        raise SystemExit("no usable problems")
    I = max(m["n_cells"] for _, m, _ in plan)                    # cell subsets are zero-padded to I
    os.makedirs(a.out, exist_ok=True)
    mm = lambda name: np.lib.format.open_memmap(os.path.join(a.out, name), "w+", np.float16, (n_tot, I, W, W))
    Mo, To = mm("M.npy"), mm("T.npy")
    So = {t: mm(f"S{t}.npy") for t in sits}
    crops, k = [], 0
    for f, meta, starts in plan:
        z = np.load(f, allow_pickle=True)
        n = meta["n_bins"]
        Ik = meta["n_cells"]
        M = np.zeros((Ik, n, n), np.float32)
        M[tuple(z["obs_idx"].T)] = z["obs_val"]
        T = lc.from_upper(z[f"{a.mode}_X"], n, a.mode)
        S = {}
        if f"{a.mode}_snap" in z.files:
            si = list(z[f"{a.mode}_snap_iter"])
            for t in sits:
                if t in si:
                    # snapshots are already stored as sign * log1p|X| (float16) = slog
                    S[t] = lc.from_upper(z[f"{a.mode}_snap"][si.index(t)].astype(np.float32), n, a.mode)
        for t in sits:                                           # not stored (snapshots every 20 it.): recompute
            if t not in S:                                       # X_t = state after iteration t (0-based)
                r = lc.admm(M.astype(np.float64), a.mode, max_iter=t + 1)
                if r["n_iter"] == t + 1:
                    S[t] = slog(r["X"]).astype(np.float32)
        Ms, Ts = slog(M), slog(T)
        Ss = S
        for st in starts:
            sl = (slice(None), slice(st, st + W), slice(st, st + W))
            Mo[k, :Ik], To[k, :Ik] = Ms[sl], Ts[sl]
            for t in sits:
                So[t][k, :Ik] = Ss[t][sl] if t in Ss else np.nan
            crops.append(dict(problem_id=meta["problem_id"], dataset=meta["dataset"], chrom=meta["chrom"], task=meta["task"],
                              res=meta["res"], start=int(st), cells=meta["cells"],
                              has_start={str(t): t in Ss for t in sits}))
            k += 1
        print(f"{meta['problem_id']}: {len(starts)} windows (bins {n}, res {meta['res']}, "
              f"start iterates {sorted(Ss)})", flush=True)
    for arr in [Mo, To, *So.values()]:
        arr.flush()
    json.dump(dict(window=W, mode=a.mode, n=n_tot, I=I, start_iters=sits, excluded=sorted(excl), crops=crops),
              open(os.path.join(a.out, "crops.json"), "w"))
    print(f"{n_tot} windows from {len(plan)} problems -> {a.out}")


if __name__ == "__main__":
    main()
