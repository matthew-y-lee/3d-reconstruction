"""Hyperparameter sweep (d_model x heads) with k-fold CV for train_single_tensor.py.
Each (config, fold) runs as its own process in <sweep_dir>/d{d}_h{h}_L{L}/fold{f}; finished runs are
skipped, so the sweep is resumable. Extra arguments after `--` go to train_single_tensor.py.
  python sweep_single_tensor.py --sweep_dir DIR --d_models 32,64,128 --heads 1,2,4,8 --k_folds 5 \
      --parallel 2 -- --inst_dir ... --final ... --res 300000 --split cells --epochs 40
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser()
    p.add_argument("--sweep_dir", required=True)
    p.add_argument("--d_models", default="32,64,128")
    p.add_argument("--heads", default="1,2,4,8")
    p.add_argument("--layers", default="4")
    p.add_argument("--k_folds", type=int, default=5)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    os.makedirs(a.sweep_dir, exist_ok=True)
    jobs = []
    for d, h, L in itertools.product(*(map(int, x.split(",")) for x in (a.d_models, a.heads, a.layers))):
        if d % h:
            continue
        for f in range(a.k_folds):
            out = os.path.join(a.sweep_dir, f"d{d}_h{h}_L{L}", f"fold{f}")
            hp = os.path.join(out, "history.json")
            if os.path.exists(hp) and json.load(open(hp)).get("finished"):
                continue
            jobs.append((out, [sys.executable, "-u", os.path.join(HERE, "train_single_tensor.py"), *extra,
                               "--d_model", str(d), "--heads", str(h), "--layers", str(L),
                               "--k_folds", str(a.k_folds), "--fold", str(f), "--threads", str(a.threads),
                               "--out_dir", out]))
    print(f"{len(jobs)} runs to do", flush=True)
    running, t0, n = [], time.time(), 0
    while jobs or running:
        while jobs and len(running) < a.parallel:
            out, cmd = jobs.pop(0)
            os.makedirs(out, exist_ok=True)
            running.append((out, subprocess.Popen(cmd, stdout=open(os.path.join(out, "train.log"), "a"),
                                                  stderr=subprocess.STDOUT)))
        time.sleep(5)
        for r in running[:]:
            if r[1].poll() is not None:
                running.remove(r); n += 1
                print(f"{time.strftime('%H:%M:%S')} [{n}] exit {r[1].returncode} {r[0]} "
                      f"({(time.time() - t0) / 60:.0f} min)", flush=True)
    print("sweep finished", flush=True)


if __name__ == "__main__":
    main()
