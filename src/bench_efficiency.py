"""Cost of one forward pass of the trained surrogate networks vs the numerical ADMM tensor completion.
  python bench_efficiency.py --inst_dir ... --es_dir D/single_tensor_es --dna chr21_300kb_dna.npy --out DIR
         [--sizes 161,322,483,644] [--threads 1]

Every measurement runs in its own subprocess, single-threaded (BLAS/LAPACK/FFT/torch all 1 thread), so
wall time and peak memory are comparable between methods:
  * peak memory  = peak of live allocations made by the method (inputs excluded):
                   network = model weights + peak of the torch CPU allocator during the pass (profiler
                   [memory] events); ADMM = tracemalloc peak of numpy arrays over 3 iterations (X, E, Y,
                   FFT and Fourier-slice arrays, eigenvectors). Independent of other load on the machine,
                   unlike peak RSS (also recorded, as rss_delta, but macOS memory compression makes it noisy).
  * wall time    = network: median of 5 forward passes (no grad) after a warm-up;
                   ADMM: measured per iteration; totals = sum over the iterations used
  * multiply-adds: network = torch FlopCounterMode (matmul / bmm / einsum / attention / conv) / 2;
                   ADMM = analytic per iteration (see admm_macs): FFT + inverse FFT along cells,
                   Hermitian eigendecomposition of each thresholded Fourier slice (18 N^3 real MACs:
                   ~9 N^3 real flops for a real symmetric eig with vectors [Golub & Van Loan], x4 for
                   complex arithmetic, /2 flops->MACs), low-rank reconstruction 4 N^2 r, elementwise updates.
                   Elementwise work (norms, softmax, GELU) is left out of the network count; it is <5% there.
  * sequential steps = ADMM iterations (each needs the previous one) + network forward passes
Methods: ADMM to iteration 150 (what produced the training targets), ADMM to iteration 38 (residual
stalls), and the best network of each group; networks that start from ADMM iterate X_n also pay for
the n+1 ADMM iterations that produce X_n.
N = 161 uses the real K562 chr21 problem and the trained fold-0 weights; larger N use a random sparse
tensor of the same density and cells (19), untrained weights (cost does not depend on weight values),
and the ADMM per-slice rank fraction of the real run.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NETS = [("net_raw", "dna_pop_input", -1, "network, raw input\n(+ DNA + pooled input)"),
        ("net_x5", "start5/dna_pop_input", 5, "network from X_5\n(6 ADMM it. + 1 pass)"),
        ("net_x10", "start10/pop_input", 10, "network from X_10\n(11 ADMM it. + 1 pass)"),
        ("net_x10conv", "start10/conv5_pop_input", 10, "network from X_10 + score conv\n(11 ADMM it. + 1 pass)")]


def set_threads(n):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(n)


def maxrss():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024           # bytes


def load_problem(a, N):
    import numpy as np
    if N == 161:
        s = np.load(os.path.join(a.inst_dir, "input_sparse.npz"))
        I, N_, _ = (int(x) for x in s["shape"])
        M = np.zeros((I, N_, N_), np.float32)
        M[tuple(s["idx"].T)] = s["val"]
        return M
    rng = np.random.default_rng(0)
    I, dens = 19, 0.027                                           # density of the real input
    U = np.triu((rng.random((I, N, N)) < dens) * rng.gamma(1.0, 3.0, (I, N, N)), 1).astype(np.float32)
    M = np.zeros_like(U)
    for n in range(I):                                            # faithful structure X[n] = X[-n]^T
        M[n] = U[n] + U[(I - n) % I].T
    return M


def admm_macs(I, N, ranks):
    """Real multiply-adds of one ADMM iteration; ranks = thresholded rank of each worked slice."""
    import math
    fft = 2 * N * N * 2.5 * I * math.log2(I)                      # forward + inverse complex FFT per tube
    eig = len(ranks) * 18 * N ** 3
    rec = sum(4 * N * N * r + 2 * N * r for r in ranks)
    elem = 12 * I * N * N
    return fft + eig + rec + elem, dict(fft=fft, eig=eig, reconstruct=rec, elementwise=elem)


# ----------------------------------------------------------------------------- workers (subprocess)
def worker_admm(a, N, iters):
    import time
    import numpy as np
    sys.path.insert(0, HERE)
    from LRTC_instrumented import prox_tnn, slices_faithful
    M = load_problem(a, N).astype(np.float64)
    base = maxrss()
    I = M.shape[0]
    work = slices_faithful(I)
    omega = np.transpose(M != 0, (0, 2, 1)).copy()
    X = np.where(omega, M, 0.0); E = np.zeros_like(M); Y = np.zeros_like(M)
    mu, rho, max_mu = 1e-4, 1.1, 1e10
    import tracemalloc

    def step(X, E, Y, mu):
        X, tnn, spec, _ = prox_tnn(-E + M + Y / mu, 1.0 / mu, work, True, 1, N)
        Enew = M - X + Y / mu
        Enew[omega] = 0.0
        dY = M - X - Enew
        float(np.linalg.norm(dY.ravel())); float(np.max(np.abs(dY)))
        return X, Enew, Y + mu * dY, min(rho * mu, max_mu), spec

    tracemalloc.start()
    Xm, Em, Ym, mum = X.copy(), E.copy(), Y.copy(), mu
    tracemalloc.reset_peak()
    t_cur0 = tracemalloc.get_traced_memory()[0]
    for _ in range(3):
        Xm, Em, Ym, mum, _s = step(Xm, Em, Ym, mum)
    mem_alloc = tracemalloc.get_traced_memory()[1] - t_cur0 + 3 * M.nbytes   # + X, E, Y state
    tracemalloc.stop()
    del Xm, Em, Ym
    times, ranks = [], []
    for it in range(iters):
        t0 = time.perf_counter()
        X, tnn, spec, _ = prox_tnn(-E + M + Y / mu, 1.0 / mu, work, True, 1, N)
        Enew = M - X + Y / mu
        Enew[omega] = 0.0
        E = Enew
        dY = M - X - E
        float(np.linalg.norm(dY.ravel())); float(np.max(np.abs(dY)))
        Y += mu * dY
        mu = min(rho * mu, max_mu)
        times.append(time.perf_counter() - t0)
        ranks.append([spec[w[0]][1] for w in work])
    return dict(times=times, ranks=ranks, mem=mem_alloc, rss_delta=maxrss() - base, I=I, N=N, n_slices=len(work))


def worker_net(a, N, sub, start_iter):
    import statistics
    import time
    import numpy as np
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    torch.set_num_threads(a.threads)
    sys.path.insert(0, HERE)
    from lrtc_model import LRTCSurrogate, slog
    M = load_problem(a, N)
    I = M.shape[0]
    d = os.path.join(a.es_dir, sub, "d64_h4_L4", "fold0")
    g = json.load(open(os.path.join(d, "history.json")))["args"]
    Mt = torch.from_numpy(M)
    om = Mt.transpose(1, 2) != 0
    if N == 161:
        dna = torch.from_numpy(np.load(a.dna).astype(np.float32)) if g.get("dna") else None
    else:
        dna = torch.randn(N, 36) if g.get("dna") else None
    if start_iter >= 0:                                           # stands in for X_n (cost of making it counted separately)
        if N == 161:
            sys.path.insert(0, HERE)
            from lrtc_dataset_utils import LRTCRun
            S0 = slog(torch.from_numpy(LRTCRun(a.inst_dir).X(start_iter)))
        else:
            S0 = slog(torch.from_numpy(M)) + 0.1 * torch.randn(I, N, N)
    else:
        S0 = None
    base = maxrss()
    model = LRTCSurrogate(g["d_model"], g["heads"], g["layers"], g["rank"], g["refine_steps"], dropout=0.0,
                          pop=g.get("pop", "none") != "none", score_conv=g.get("score_conv", 0),
                          n_dna=36 if g.get("dna") else 0, start=start_iter >= 0)
    if N == 161:
        model.load_state_dict(torch.load(os.path.join(d, "best.pt"), weights_only=False)["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    def fwd():
        pop = slog(Mt.mean(0, keepdim=True)) if g.get("pop", "none") == "input" else None
        return model.decode(Mt, om, g["res"], g["mode"], pop, dna, S0)

    with torch.no_grad():
        fwd()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); fwd(); ts.append(time.perf_counter() - t0)
        fc = FlopCounterMode(display=False)
        with fc:
            fwd()
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            y = fwd()
        ev = sorted((e.start_ns(), e.nbytes()) for e in prof.profiler.kineto_results.events() if e.name() == "[memory]")
        act_peak = float(np.max(np.cumsum([b for _, b in ev]))) if ev else 0.0
        del y
    w_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    by_op = {str(k): int(v) for k, v in fc.get_flop_counts()["Global"].items()}
    return dict(time=statistics.median(ts), times=ts, macs=fc.get_total_flops() / 2, by_op=by_op,
                mem=w_bytes + act_peak, act_peak=act_peak, weight_bytes=w_bytes, rss_delta=maxrss() - base,
                n_params=n_params, layers=g["layers"], I=I, N=N)


# ----------------------------------------------------------------------------- driver
def run_worker(a, args):
    env = dict(os.environ)
    set_threads(a.threads)
    env.update({k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")})
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", *args, "--inst_dir", a.inst_dir,
           "--es_dir", a.es_dir, "--dna", a.dna, "--out", a.out, "--threads", str(a.threads)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inst_dir", required=True)
    p.add_argument("--es_dir", required=True)
    p.add_argument("--dna", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", default="161,322,483,644")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--admm_probe_iters", type=int, default=4, help="ADMM iterations timed at synthetic N")
    p.add_argument("--max_conv_n", type=int, default=322,
                   help="largest N for the attention-score-conv network (its (H, cells, N, N) conv runs out of memory)")
    p.add_argument("--worker", nargs="*")
    a = p.parse_args()
    if a.worker:
        set_threads(a.threads)
        kind, N = a.worker[0], int(a.worker[1])
        res = worker_admm(a, N, int(a.worker[2])) if kind == "admm" else worker_net(a, N, a.worker[2], int(a.worker[3]))
        print(json.dumps(res))
        return
    import numpy as np
    os.makedirs(a.out, exist_ok=True)
    out = {"threads": a.threads, "sizes": {}}
    real_ranks = None
    for N in [int(s) for s in a.sizes.split(",")]:
        iters = 150 if N == 161 else a.admm_probe_iters
        ad = run_worker(a, ["admm", str(N), str(iters)])
        if N == 161:
            real_ranks = np.array(ad["ranks"]) / N                # per-iteration rank fraction of each slice
        frac = real_ranks                                         # synthetic N: real run's rank pattern
        per_t = ad["times"] if N == 161 else [float(np.median(ad["times"]))] * 150
        per_m = [admm_macs(ad["I"], N, list(map(int, np.round(frac[t] * N))))[0] for t in range(150)]
        parts = admm_macs(ad["I"], N, list(map(int, np.round(frac[37] * N))))[1]
        rec = {"admm": dict(time_per_iter=per_t, macs_per_iter=per_m, mem=ad["mem"], parts_iter38=parts)}
        for key, sub, si, _ in NETS:
            if key == "net_x10conv" and N > a.max_conv_n:
                continue
            rec[key] = run_worker(a, ["net", str(N), sub, str(si)])
            print(N, key, f"{rec[key]['time'] * 1e3:.1f} ms", f"{rec[key]['macs'] / 1e9:.2f} GMAC",
                  f"{rec[key]['mem'] / 2**20:.0f} MB", flush=True)
        print(N, "admm/iter", f"{np.mean(per_t) * 1e3:.1f} ms", f"{np.mean(per_m) / 1e9:.2f} GMAC",
              f"{ad['mem'] / 2**20:.0f} MB", flush=True)
        out["sizes"][N] = rec
        json.dump(out, open(os.path.join(a.out, "efficiency.json"), "w"), indent=1)   # after every size


if __name__ == "__main__":
    main()
