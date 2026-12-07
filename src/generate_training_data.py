"""Generate LRTC training problems from the single-cell datasets used in the Tensor-FLAMINGO paper.

    python generate_training_data.py --dataset snm3c_mesc --data_dir D/raw --out_dir D/problems \
        --tasks full_low,windows --n_windows 400 --workers 2

Datasets (per-cell files from GEO, downloaded once and cached as per-chromosome contact arrays):
    k562_snhic    GSE80006  (Flyamer 2017)   hg19   34 nuclei (>=7 chr21 contacts -> 19 in the paper run)
    dipc_gm12878  GSE117876 (Tan 2018)       hg19   16 cells with clean contacts (haplotypes merged)
    schic_mesc    GSE80280  (Stevens 2017)   mm10   8 cells
    snm3c_mesc    GSE124391 (Lee 2019)       mm10   351 mESC cells

Tasks:
    full_low  whole chromosome at --low_res (default 300 kb), all cells (random subset of
              --max_full_cells if more), original tensor order
    windows   --n_windows problems at --high_res (default 30 kb) per chromosome: random diagonal
              window of W bins, all cells of the dataset in a random tensor order (t-SVD depends
              on cell order); optional --cell_subsets / --thin create sub-sampled variants, in
              which case the band-wise transform is recomputed on that data over the whole
              chromosome (as the pipeline would), then the window is cropped and completed.

Output: one <out_dir>/<dataset>/<problem_id>.npz per problem (written atomically; existing files
are skipped, so the run can be interrupted and restarted at any time) + manifest.jsonl.
Arrays in each npz (W = bins, I = cells, U = W(W+1)/2):
    meta                      JSON string (dataset, chrom, res, start bin, cells/GSM, thinning, ...)
    obs_idx (n,3) int32, obs_val float32      transformed input M (tensor order), observed entries
    raw_idx (m,3) int32, raw_val float32      raw binned counts (same cells/order/window)
    <mode>_X       (I, U) float32             completed tensor, upper triangle (lossless, see
                                              lrtc_core.from_upper)
    (trajectory arrays below only when meta.has_trajectory; always for full_low)
    <mode>_snap    (S, I, U) float16          X every --traj_every iterations (+ last), stored
                                              as sign*log1p(|X|); decode with lrtc_core.decode_f16
    <mode>_snap_iter (S,) int32
    <mode>_Y_obs   (T, n) float32             dual on omega after each iteration (omega order =
                                              np.argwhere of the transposed nonzero pattern)
    <mode>_mu_next (T,) float64, <mode>_mu (T,), <mode>_resid (T,), <mode>_rank (T, slices) int16
for mode in --modes (faithful = published code, corrected = textbook t-SVT).
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
import urllib.request

_early = argparse.ArgumentParser(add_help=False)
_early.add_argument("--workers", type=int, default=1)
if _early.parse_known_args()[0].workers > 1:          # one BLAS thread per worker process
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tflamingo_prep as tp  # noqa: E402
import lrtc_core as lc  # noqa: E402

DATASETS = {
    "k562_snhic": dict(gse="GSE80006", assembly="hg19", fmt="geocsv",
                       select=lambda s: "K562" in s["title"] and "bulk" not in s["title"],
                       suffix="-reads.csv.gz", default_chroms=["chr21"]),
    "dipc_gm12878": dict(gse="GSE117876", assembly="hg19", fmt="dipc",
                         select=lambda s: s["title"].startswith("GM12878 Cell") and "hickit" not in s["title"],
                         suffix=".clean.con.txt.gz", default_chroms=["chr21"]),
    "schic_mesc": dict(gse="GSE80280", assembly="mm10", fmt="tsv4",
                       select=lambda s: s["title"].startswith("Single cell Hi-C cell"),
                       suffix="_contact_pairs.txt.gz", default_chroms=["chr19"]),
    "snm3c_mesc": dict(gse="GSE124391", assembly="mm10", fmt="tsv4",
                       select=lambda s: s["src"] == "Mouse Embryonic Stem Cell Line E14" and "snm3C" in s["title"],
                       suffix="_contacts.txt.gz", default_chroms=["chr19"]),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, tries=4):
    if os.path.exists(dest):
        return dest
    tmp = dest + ".part"
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # transient FTP/HTTP errors
            log("retry", url, e)
            time.sleep(5 * (k + 1))
    raise RuntimeError("download failed: " + url)


def cell_table(ds, data_dir):
    cfg = DATASETS[ds]
    g = cfg["gse"]
    soft = fetch(f"https://ftp.ncbi.nlm.nih.gov/geo/series/{g[:-3]}nnn/{g}/soft/{g}_family.soft.gz",
                 os.path.join(data_dir, f"{g}_family.soft.gz"))
    S, cur = [], None
    for line in gzip.open(soft, "rt", errors="replace"):
        if line.startswith("^SAMPLE"):
            cur = dict(gsm=line.split("=")[1].strip(), files=[], src="", title=""); S.append(cur)
        elif cur is None:
            continue
        elif line.startswith("!Sample_title"):
            cur["title"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_source_name_ch1"):
            cur["src"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_supplementary_file"):
            cur["files"].append(line.split("=", 1)[1].strip().replace("ftp://", "https://"))
    rows = []
    for s in S:
        if not cfg["select"](s):
            continue
        f = [u for u in s["files"] if u.endswith(cfg["suffix"]) and "/rep" not in u.rsplit("/", 1)[-1][:16]
             and not u.rsplit("/", 1)[-1].split("_", 1)[-1].startswith("rep")]
        if f:
            rows.append(dict(gsm=s["gsm"], title=s["title"], url=f[0]))
    rows.sort(key=lambda r: r["gsm"])
    return rows


def load_contacts(ds, data_dir, chroms):
    """{chrom: [contacts array per cell]} + cell table; cached per dataset as npz."""
    cfg = DATASETS[ds]
    cells = cell_table(ds, data_dir)
    cache = os.path.join(data_dir, f"{ds}_contacts.npz")
    have = {}
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        have = {k: z[k] for k in z.files}
    need = [c for c in chroms if f"{c}__0" not in have]
    if need:
        raw = os.path.join(data_dir, ds); os.makedirs(raw, exist_ok=True)
        for k, r in enumerate(cells):
            path = fetch(r["url"], os.path.join(raw, r["url"].rsplit("/", 1)[-1]))
            for c in need:
                have[f"{c}__{k}"] = tp.read_cis_contacts(path, c, cfg["fmt"])
            if k % 25 == 0:
                log(ds, "parsed", k + 1, "/", len(cells))
        np.savez(cache + ".tmp.npz", **have)
        os.replace(cache + ".tmp.npz", cache)
    return {c: [have[f"{c}__{k}"] for k in range(len(cells))] for c in chroms}, cells


def thin(contacts, frac, rng):
    if frac >= 1.0:
        return contacts
    return contacts[rng.random(len(contacts)) < frac]


_CONTACTS, _CELLS = {}, []   # set in main(); inherited by forked workers (not pickled per task)
_TRANS_CACHE = {}            # per worker: (chrom, res) -> (binned, transformed) for full-data problems


def build_problem(spec):
    """Build one problem (input tensor + metadata); returns (pid, prob) or (pid, None) if degenerate."""
    (pid, ds, chrom, task, res, seed, args) = spec
    contacts, cells = _CONTACTS[chrom], _CELLS
    rng = np.random.default_rng(seed)
    assembly = DATASETS[ds]["assembly"]
    N = tp.n_bins(assembly, chrom, res)
    n_all = len(contacts)
    if task == "full_low":
        frac = 1.0
        sub = (list(range(n_all)) if n_all <= args.max_full_cells else
               sorted(rng.choice(n_all, size=args.max_full_cells, replace=False).tolist()))
    elif args.cell_subsets:
        k = int(rng.integers(args.min_cells, min(args.max_cells, n_all) + 1))
        sub = sorted(rng.choice(n_all, size=k, replace=False).tolist())
        frac = float(rng.choice(args.thin))
    else:                                   # default: the entire dataset
        sub = list(range(n_all))
        frac = float(rng.choice(args.thin))
    ckey = (chrom, res) if (frac >= 1.0 and len(sub) == n_all) else None
    if ckey is not None and ckey in _TRANS_CACHE:
        binned, trans = _TRANS_CACHE[ckey]
    else:
        con = [thin(contacts[c], frac, rng) for c in sub]
        binned = [tp.bin_contacts(c, res, N) for c in con]          # R order = sub order
        trans = tp.linear_transform(binned, res)
        if ckey is not None:
            _TRANS_CACHE[ckey] = (binned, trans)
    if task == "full_low":
        order = tp.lrtc_order(len(sub)); lo, hi = 0, N
    else:
        order = rng.permutation(len(sub)).tolist()
        W = int(rng.choice(args.window_sizes))
        # choose a window with enough observed signal (avoid centromeres / empty arms)
        occ = np.zeros(N)
        for t in trans:
            np.add.at(occ, t[0], 1)
        cs = np.concatenate([[0], np.cumsum(occ)])
        starts = np.arange(0, max(1, N - W + 1))
        dens = cs[np.minimum(starts + W, N)] - cs[starts]
        ok = starts[dens >= args.min_window_obs]
        if len(ok) == 0:
            return pid, None
        lo = int(rng.choice(ok)); hi = min(N, lo + W)
    Wn = hi - lo
    M = np.stack([tp.to_dense(trans[o], N, lo, hi) for o in order])
    R = np.stack([tp.to_dense((b.i, b.j, b.v), N, lo, hi) for b in (binned[o] for o in order)])
    if np.count_nonzero(M) < args.min_window_obs:
        return pid, None
    oi = np.argwhere(M != 0)
    ri = np.argwhere(R != 0)
    meta = dict(problem_id=pid, dataset=ds, gse=DATASETS[ds]["gse"], assembly=assembly, chrom=chrom,
                task=task, res=int(res), start_bin=int(lo), n_bins=int(Wn), chrom_bins=int(N),
                cells=[cells[sub[o]]["gsm"] for o in order], n_cells=len(sub), thin=frac,
                seed=int(seed), modes=args.modes, traj_every=args.traj_every,
                tensor_order="full_low: original pipeline order; windows: random permutation")
    out = dict(meta=np.array(json.dumps(meta)), obs_idx=oi.astype(np.int32),
               obs_val=M[M != 0].astype(np.float32), raw_idx=ri.astype(np.int32),
               raw_val=R[R != 0].astype(np.float32))
    # trajectory: ~(150/traj_every + 1) faithful + ~(180/traj_every + 1) corrected float16 snapshots
    n_snap = sum((150 if md == "faithful" else 180) // args.traj_every + 1 for md in args.modes)
    traj_mb = n_snap * len(sub) * Wn * (Wn + 1) / 2 * 2 / 1e6
    keep_traj = (bool(rng.random() < args.traj_fraction) or task == "full_low") and traj_mb <= args.max_traj_mb
    meta["has_trajectory"] = keep_traj
    return pid, dict(out=out, meta=meta, M=M, keep_traj=keep_traj, task=task)


def attach(prob, mode, r):
    """store the solution r (an lrtc_core.admm / lrtc_gpu.admm_batch result) of one mode."""
    out, meta = prob["out"], prob["meta"]
    L = r["log"]
    out[f"{mode}_X"] = lc.upper(r["X"]).astype(np.float32)
    out[f"{mode}_mu"] = np.array(L["mu"]); out[f"{mode}_resid"] = np.array(L["resid"])
    out[f"{mode}_rank"] = np.array(L["rank"], np.int16)
    out[f"{mode}_converged"] = np.array(r["converged"])
    meta[f"{mode}_n_iter"] = r["n_iter"]; meta[f"{mode}_converged"] = bool(r["converged"])
    if prob["keep_traj"]:
        out[f"{mode}_snap"] = lc.encode_f16(np.stack([lc.upper(x) for x in r["snaps"]]))
        out[f"{mode}_snap_iter"] = np.array(r["snap_iters"], np.int32)
        out[f"{mode}_Y_obs"] = np.stack(r["log"]["Y_obs"]).astype(np.float32)
        out[f"{mode}_mu_next"] = np.array(L["mu_next"])


def finish(prob):
    prob["out"]["meta"] = np.array(json.dumps(prob["meta"]))
    return prob["out"]


def max_iter(args, mode):
    return args.max_iter_faithful if mode == "faithful" else args.max_iter_corrected


def make_problem(spec):
    """Build and solve one problem on the CPU; returns (pid, arrays) or (pid, None) if degenerate."""
    pid, prob = build_problem(spec)
    if prob is None:
        return pid, None
    args = spec[-1]
    for mode in args.modes:
        attach(prob, mode, lc.admm(prob["M"], mode, max_iter(args, mode),
                                   traj_every=args.traj_every if prob["keep_traj"] else 0))
    return pid, finish(prob)


def solve_batch_gpu(probs, args):
    """solve same-shape problems together with lrtc_gpu.admm_batch; returns [(pid, arrays)]."""
    import torch
    import lrtc_gpu as lg
    dt = torch.float64 if args.gpu_dtype == "float64" else torch.float32
    for mode in args.modes:
        rs = lg.admm_batch([p["M"] for _, p in probs], mode, max_iter(args, mode),
                           traj_every=[args.traj_every if p["keep_traj"] else 0 for _, p in probs],
                           device="cpu" if args.device == "torch-cpu" else args.device, dtype=dt)
        for (_, p), r in zip(probs, rs):
            attach(p, mode, r)
    return [(pid, finish(p)) for pid, p in probs]


def save(out_dir, pid, arrays):
    tmp = os.path.join(out_dir, pid + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, os.path.join(out_dir, pid + ".npz"))


def run_gpu(a, specs, handle):
    """CPU workers build problems; same-shape window problems are batched on the GPU.
    The pool is forked before CUDA is initialised (fork after CUDA init is unsafe)."""
    import multiprocessing as mp
    import torch
    import lrtc_gpu as lg
    pool = mp.get_context("fork").Pool(max(1, a.workers))
    dt = torch.float64 if a.gpu_dtype == "float64" else torch.float32
    if a.device.startswith("cuda"):
        budget = a.gpu_mem_gb or 0.7 * torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"GPU {torch.cuda.get_device_name(0)}, batch memory budget {budget:.1f} GB, {a.gpu_dtype}")
    else:
        budget = a.gpu_mem_gb or 2.0
        log(f"batched torch on CPU (test mode), batch memory budget {budget:.1f} GB")
    buf = {}

    def flush(key):
        probs = buf.pop(key)
        t = time.time()
        for r in solve_batch_gpu(probs, a):
            handle(r)
        log(f"batch of {len(probs)} problems {key} solved in {time.time() - t:.0f}s")

    try:
        for pid, prob in pool.imap_unordered(build_problem, specs):
            if prob is None:
                handle((pid, None)); continue
            key = prob["M"].shape
            buf.setdefault(key, []).append((pid, prob))
            cap = 1 if prob["task"] == "full_low" else min(a.gpu_max_batch, lg.batch_size_for(*key[:2], budget, dt))
            if len(buf[key]) >= cap:
                flush(key)
        for key in list(buf):
            flush(key)
    finally:
        pool.close(); pool.join()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--chroms", default="", help="comma list; 'all' = every chromosome; default = paper's")
    p.add_argument("--tasks", default="full_low,windows")
    p.add_argument("--low_res", type=int, default=300000)
    p.add_argument("--high_res", type=int, default=30000)
    p.add_argument("--n_windows", type=int, default=200, help="window problems per chromosome")
    p.add_argument("--window_sizes", default="128,192,256")
    p.add_argument("--min_cells", type=int, default=4)
    p.add_argument("--max_cells", type=int, default=24)
    p.add_argument("--thin", default="1.0", help="contact thinning fractions to sample from, e.g. 1.0,0.75,0.5")
    p.add_argument("--cell_subsets", action="store_true",
                   help="window problems use random subsets of --min_cells..--max_cells cells "
                        "(default: every problem uses all cells of the dataset)")
    p.add_argument("--min_window_obs", type=int, default=30)
    p.add_argument("--modes", default="faithful,corrected")
    p.add_argument("--max_iter_faithful", type=int, default=150)
    p.add_argument("--max_iter_corrected", type=int, default=300)
    p.add_argument("--traj_every", type=int, default=20)
    p.add_argument("--traj_fraction", type=float, default=0.25,
                   help="fraction of window problems that also store the ADMM trajectory")
    p.add_argument("--workers", type=int, default=1, help="CPU processes (solve on CPU, or build for the GPU)")
    p.add_argument("--device", default="cpu", help="cpu = numpy ADMM per problem; cuda = batched torch ADMM on the GPU; "
                        "torch-cpu = the batched torch path on the CPU (testing)")
    p.add_argument("--gpu_dtype", default="float64", choices=["float64", "float32"],
                   help="float64 reproduces the CPU targets (~1e-14); float32 is faster on T4/L4")
    p.add_argument("--gpu_mem_gb", type=float, default=0,
                   help="GPU memory budget for one batch (default: 70%% of the device's memory)")
    p.add_argument("--gpu_max_batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_full_cells", type=int, default=100000,
                   help="full_low problems use a random subset of at most this many cells")
    p.add_argument("--max_traj_mb", type=float, default=100,
                   help="skip storing the trajectory when it would exceed this size")
    p.add_argument("--min_cell_contacts", type=int, default=1,
                   help="drop cells with fewer cis contacts on the first chromosome (K562 paper set: 7)")
    a = p.parse_args()
    a.window_sizes = [int(x) for x in a.window_sizes.split(",")]
    a.thin = [float(x) for x in a.thin.split(",")]
    a.modes = a.modes.split(",")
    cfg = DATASETS[a.dataset]
    chroms = (list(tp.CHROM_SIZES[cfg["assembly"]]) if a.chroms == "all"
              else a.chroms.split(",") if a.chroms else cfg["default_chroms"])
    os.makedirs(a.data_dir, exist_ok=True)
    od = os.path.join(a.out_dir, a.dataset); os.makedirs(od, exist_ok=True)
    contacts, cells = load_contacts(a.dataset, a.data_dir, chroms)
    # keep cells with >= min_cell_contacts cis contacts on the first listed chromosome
    keep = [k for k in range(len(cells)) if len(contacts[chroms[0]][k]) >= a.min_cell_contacts]
    cells = [cells[k] for k in keep]
    contacts = {c: [v[k] for k in keep] for c, v in contacts.items()}
    _CONTACTS.update(contacts); _CELLS.extend(cells)
    log(a.dataset, len(cells), "cells kept;", "chroms", chroms)

    specs = []
    for chrom in chroms:
        for task in a.tasks.split(","):
            n = 1 if task == "full_low" else a.n_windows
            res = a.low_res if task == "full_low" else a.high_res
            for k in range(n):
                pid = f"{a.dataset}_{chrom}_{task}_{res // 1000}kb_{k:05d}"
                if os.path.exists(os.path.join(od, pid + ".npz")):
                    continue
                seed = int(hashlib.sha1(f"{a.seed}:{pid}".encode()).hexdigest()[:8], 16)
                specs.append((pid, a.dataset, chrom, task, res, seed, a))
    # interleave the slow whole-chromosome problems with the fast windows so output appears steadily
    random.Random(a.seed).shuffle(specs)
    log(len(specs), "problems to generate in", od)
    man = open(os.path.join(od, "manifest.jsonl"), "a")
    t0 = time.time(); done = 0

    def handle(res):
        nonlocal done
        pid, arrays = res
        done += 1
        if arrays is None:
            log("skip (too sparse)", pid); return
        save(od, pid, arrays)
        man.write(arrays["meta"].item() + "\n"); man.flush()
        if True:
            log(f"{done}/{len(specs)} done, {(time.time() - t0) / done:.1f}s/problem")

    if a.device != "cpu":
        run_gpu(a, specs, handle)
    elif a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            for r in pool.imap_unordered(make_problem, specs):
                handle(r)
    else:
        for s in specs:
            handle(make_problem(s))
    log("finished", a.dataset)


if __name__ == "__main__":
    main()
