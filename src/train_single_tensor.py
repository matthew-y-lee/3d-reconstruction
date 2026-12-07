"""Train a small LRTC surrogate on ONE completed tensor (e.g. the K562 chr21 run) with k-fold
cross-validation, using lrtc_model.LRTCSurrogate (decoder only; refine_steps=0 by default).

Folds (--k_folds K, --fold f)
  --split cells   every cell's input is seen (tensor completion is joint); the loss uses only the
                  training cells' completed maps; the validation set is the held-out cells' completed
                  maps. In faithful mode X[n] = X[I-n]^T, so cells are grouped into units {n, I-n}
                  (cell 0 alone) and whole units are assigned to folds; corrected mode uses single cells.
  --split region  the data range of the chromosome is cut into K contiguous blocks; fold f validates on
                  block f and trains on windows that do not overlap it (a stand-in for held-out
                  chromosomes when only one chromosome exists).

Epoch = one pass over all training window starts (stride --stride), in random order.
After each epoch, on fixed evaluation windows (one forward gives all cells):
  loss      band-balanced smooth-L1 in slog space (the training loss), train and val
  spearman  per cell and window over i<j, in slog space
  auroc     contact-enrichment AUROC: label = top --auroc_q of the true map after removing each
            diagonal's mean (observed/expected in log space); score = prediction, treated the same way.
            auroc_unobs is computed only over entries that were unobserved in the input.
Baselines on the same validation set: the input itself (no completion), plus the mean of the
training cells' maps (cells split) or the training region's distance profile (region split).

Outputs in <out_dir>: history.json (args, fold, baselines, one record per epoch, finished flag),
steps.csv (per-step training loss), last.pt (resume, written every epoch), best.pt (lowest val loss).
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lrtc_model import LRTCSurrogate, save_checkpoint, sexp, slog  # noqa: E402
from train_lrtc_model import loss_fn  # noqa: E402

warnings.filterwarnings("ignore", message=".*constant.*")   # spearman of a constant map -> nan


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--inst_dir", required=True, help="<suffix>_instrumented dir (input_sparse.npz)")
    p.add_argument("--final", required=True, help="final completed tensor .npy")
    p.add_argument("--res", type=int, required=True)
    p.add_argument("--mode", default="faithful", choices=["faithful", "corrected"])
    p.add_argument("--split", default="cells", choices=["cells", "region"])
    p.add_argument("--k_folds", type=int, default=5)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--window", type=int, default=96)
    p.add_argument("--stride", type=int, default=1, help="training window-start stride (defines an epoch)")
    p.add_argument("--eval_stride", type=int, default=0, help="evaluation window stride (default window//4)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--refine_steps", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.0, help="dropout on attention weights")
    p.add_argument("--resid_dropout", type=float, default=0.0,
                   help="dropout on the token embedding, every residual branch and the MLP hidden layer")
    p.add_argument("--extra_dir", default="",
                   help="build_extra_crops.py output: windows of other problems (other chromosomes / resolutions "
                        "/ datasets), added to every epoch. Their loss skips every cell (GSM id) that is a "
                        "validation or early-stopping cell of this fold, and any cell whose faithful partner is "
                        "one, so held-out cells are never supervised; cells absent from the main tensor are used")
    p.add_argument("--extra_datasets", default="", help="comma list: only use extra windows of these datasets")
    p.add_argument("--extra_per_epoch", type=int, default=0,
                   help="extra windows sampled per epoch (0 = 3 x the main tensor's training windows)")
    p.add_argument("--cell_manifest", default="",
                   help="tsv with input_order and GSM columns: maps the main tensor's cells (meta.json files "
                        "RawCount_Cell_<input_order>.txt) to GSM ids; needed with --extra_dir")
    p.add_argument("--wd_matrices_only", action="store_true",
                   help="AdamW: apply weight decay only to weight matrices / conv kernels (not biases, "
                        "LayerNorm, embeddings scales or the learned start/pop scales)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--w_obs", type=float, default=2.0)
    p.add_argument("--auroc_q", type=float, default=0.1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pop", default="none", choices=["none", "input", "target"],
                   help="population map given to the model: input = pseudo-bulk of all cells' inputs, "
                        "slog(mean_c M[c]); target = mean of the TRAINING cells' completed maps (slog), "
                        "leaving out the cell's own pair unit for training cells (cells split only)")
    p.add_argument("--score_conv", type=int, default=0, help="k x k (x 3 across cells) conv on attention logits")
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "adam"])
    p.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping (0 = off)")
    p.add_argument("--patience", type=int, default=0,
                   help="early stopping: stop after this many epochs without improvement of the monitored "
                        "loss (0 = off); the best weights are kept in best.pt and reported")
    p.add_argument("--min_delta", type=float, default=1e-3, help="improvement needed to reset patience")
    p.add_argument("--es_set", default="val", choices=["val", "inner"],
                   help="monitored set: val = the validation cells (old behaviour); inner = an early-stopping "
                        "set carved out of the training cells (the next fold's units), so validation cells "
                        "are used only for scoring")
    p.add_argument("--lr_schedule", default="cosine", choices=["cosine", "plateau"],
                   help="plateau: warmup, then halve the LR when the monitored loss stalls for --lr_patience epochs")
    p.add_argument("--lr_patience", type=int, default=2)
    p.add_argument("--start_iter", type=int, default=-1,
                   help="give the model the ADMM iterate X_n (snapshots/X_iter{n:04d}.npy) as a starting map")
    p.add_argument("--dna", default="", help=".npy (N, F) per-bin DNA sequence features")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- metrics
def auroc(score, label):
    pos = int(label.sum()); n = label.size
    if pos == 0 or pos == n:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * (n - pos)))


def oe(v, d):
    """subtract each diagonal's mean (v: values at i<j, d: offsets j-i)."""
    mean = np.bincount(d, weights=v) / np.maximum(np.bincount(d), 1)
    return v - mean[d]


def cell_metrics(pred, true, unobs, q):
    """pred/true: (W, W) slog maps; unobs: (W, W) bool. Upper triangle i<j."""
    W = true.shape[0]
    i, j = np.triu_indices(W, 1)
    p, t, u, d = pred[i, j], true[i, j], unobs[i, j], j - i
    po, to = oe(p, d), oe(t, d)
    lab = to >= np.quantile(to, 1 - q)
    return dict(spearman=float(spearmanr(p, t)[0]), auroc=auroc(po, lab),
                auroc_unobs=auroc(po[u], lab[u]) if u.any() else float("nan"))


def mean_metrics(rows):
    keys = rows[0].keys() if rows else []
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


# ----------------------------------------------------------------------------- folds
def cell_units(I, mode):
    if mode == "corrected":
        return [[c] for c in range(I)]
    seen, units = set(), []
    for c in range(I):
        if c in seen:
            continue
        u = sorted({c, (I - c) % I}); seen.update(u); units.append(u)
    return units


def make_folds(a, I, lo, hi):
    """returns train_cells, val_cells, train_starts, eval sets [(name, starts, cells)], W"""
    rng = random.Random(1234)
    a.stop_cells = []
    if a.split == "cells":
        units = cell_units(I, a.mode)
        rng.shuffle(units)
        val_cells = sorted(c for k, u in enumerate(units) if k % a.k_folds == a.fold for c in u)
        train_cells = [c for c in range(I) if c not in val_cells]
        a.stop_cells = []
        if getattr(a, "es_set", "val") == "inner":
            a.stop_cells = sorted(c for k, u in enumerate(units) if k % a.k_folds == (a.fold + 1) % a.k_folds for c in u)
            train_cells = [c for c in train_cells if c not in a.stop_cells]
        W = min(a.window, hi - lo)
        tr = list(range(lo, hi - W + 1, a.stride))
        es = max(1, a.eval_stride or W // 4)
        ev = sorted(set(list(range(lo, hi - W + 1, es)) + [hi - W]))
        return train_cells, val_cells, tr, [("eval", ev, None)], W
    edges = np.linspace(lo, hi, a.k_folds + 1).round().astype(int)
    b0, b1 = int(edges[a.fold]), int(edges[a.fold + 1])
    W = min(a.window, b1 - b0)
    tr = [s for s in range(lo, hi - W + 1, a.stride) if s + W <= b0 or s >= b1]
    es = max(1, a.eval_stride or W // 4)
    va = sorted(set(list(range(b0, b1 - W + 1, es)) + [b1 - W]))
    tr_ev = tr[:: max(1, len(tr) // max(1, len(va) * 2))]
    cells = list(range(I))
    return cells, cells, tr, [("train", tr_ev, cells), ("val", va, cells)], W


# ----------------------------------------------------------------------------- main
def main(argv=None):
    a = parse(argv)
    torch.set_num_threads(a.threads)
    random.seed(a.seed + a.fold); np.random.seed(a.seed + a.fold); torch.manual_seed(a.seed + a.fold)
    os.makedirs(a.out_dir, exist_ok=True)
    hist_path = os.path.join(a.out_dir, "history.json")
    if os.path.exists(hist_path) and json.load(open(hist_path)).get("finished"):
        print("already finished:", a.out_dir); return

    s = np.load(os.path.join(a.inst_dir, "input_sparse.npz"))
    I, N, _ = (int(x) for x in s["shape"])
    M = np.zeros((I, N, N), np.float32)
    M[tuple(s["idx"].T)] = s["val"]
    X = np.load(a.final, mmap_mode="r")
    occ = np.nonzero((M != 0).any(axis=(0, 1)))[0]
    lo, hi = int(occ.min()), int(occ.max()) + 1
    train_cells, val_cells, tr_starts, eval_sets, W = make_folds(a, I, lo, hi)
    # ---- population map (I or 1, N, N) in slog space
    pop = None
    if a.pop == "input":
        pop = slog(torch.from_numpy(M.mean(0, keepdims=True)))
    elif a.pop == "target":
        assert a.split == "cells", "--pop target needs held-out cells (it would leak the region split)"
        Ts = slog(torch.from_numpy(np.asarray(X, dtype=np.float32)))
        tot, ntr = Ts[train_cells].sum(0), len(train_cells)
        pop = (tot / ntr).expand(I, N, N).clone()
        for u in cell_units(I, a.mode):
            us = [c for c in u if c in train_cells]
            if us:                                   # leave the cell's own unit out
                pop[u] = (tot - Ts[us].sum(0)) / (ntr - len(us))
        del Ts
    dna = torch.from_numpy(np.load(a.dna).astype(np.float32)) if a.dna else None
    start = None
    if a.start_iter >= 0:
        from lrtc_dataset_utils import LRTCRun
        start = slog(torch.from_numpy(LRTCRun(a.inst_dir).X(a.start_iter)))
    # ---- extra problems (other chromosomes / resolutions), streamed from memory-mapped windows
    ex_use, ex_cells = [], {}
    if a.extra_dir:
        assert a.split == "cells" and not a.dna, "--extra_dir needs the cells split and no --dna"
        ej = json.load(open(os.path.join(a.extra_dir, "crops.json")))
        assert ej["window"] == W and ej["mode"] == a.mode, "extra windows must match --window and --mode"
        EM = np.load(os.path.join(a.extra_dir, "M.npy"), mmap_mode="r")
        ET = np.load(os.path.join(a.extra_dir, "T.npy"), mmap_mode="r")
        ES = np.load(os.path.join(a.extra_dir, f"S{a.start_iter}.npy"), mmap_mode="r") if a.start_iter >= 0 else None
        import re as _re
        files = json.load(open(os.path.join(a.inst_dir, "meta.json")))["files"]
        man = {}
        for ln in open(a.cell_manifest).read().splitlines()[1:]:
            f_ = ln.split("\t"); man[int(f_[0])] = f_[2]
        gsm = [man[int(_re.search(r"(\d+)\.txt$", f_).group(1))] for f_ in files]
        held_g = {gsm[c] for c in range(I) if c not in train_cells}       # validation + early-stopping cells
        dsel = set(a.extra_datasets.split(",")) if a.extra_datasets else None
        for k, c in enumerate(ej["crops"]):
            if a.start_iter >= 0 and not c["has_start"].get(str(a.start_iter)):
                continue
            if dsel and c.get("dataset") not in dsel:
                continue
            Ik = len(c["cells"])
            ok = [i for i in range(Ik) if not any(c["cells"][j] in held_g for j in
                                                  ({i, (Ik - i) % Ik} if a.mode == "faithful" else {i}))]
            if ok:
                ex_use.append(k); ex_cells[k] = ok
        n_extra = min(len(ex_use), a.extra_per_epoch or 3 * len(tr_starts))
        print(f"extra windows: {len(ex_use)} usable of {ej['n']} "
              f"({len({ej['crops'][k]['problem_id'] for k in ex_use})} problems), {n_extra} per epoch", flush=True)
    else:
        n_extra = 0

    def crop_extra(k):
        Ik = len(ej["crops"][k]["cells"])                       # cell subsets are zero-padded in the file
        Mc = sexp(torch.from_numpy(EM[k, :Ik].astype(np.float32)))
        Ts = torch.from_numpy(ET[k, :Ik].astype(np.float32))
        om = Mc.transpose(1, 2) != 0
        P = slog(Mc.mean(0, keepdim=True)) if a.pop == "input" else None
        S0 = torch.from_numpy(ES[k, :Ik].astype(np.float32)) if ES is not None else None
        return Mc, om, Ts, P, None, S0, ej["crops"][k]["res"]

    info = dict(I=I, N=N, data_bins=[lo, hi], window=W, split=a.split, fold=a.fold, k_folds=a.k_folds,
                train_cells=train_cells, val_cells=val_cells, stop_cells=a.stop_cells if a.split == "cells" else [],
                n_train_windows=len(tr_starts), n_extra_windows_usable=len(ex_use), n_extra_per_epoch=n_extra,
                eval_windows={n: st for n, st, _ in eval_sets})
    print(json.dumps(info), flush=True)

    def crop(st):
        Mc = torch.from_numpy(np.ascontiguousarray(M[:, st:st + W, st:st + W]))
        Tc = torch.from_numpy(np.ascontiguousarray(X[:, st:st + W, st:st + W]).astype(np.float32))
        om = Mc.transpose(1, 2) != 0
        P = pop[:, st:st + W, st:st + W].contiguous() if pop is not None else None
        Dn = dna[st:st + W] if dna is not None else None
        S0 = start[:, st:st + W, st:st + W].contiguous() if start is not None else None
        return Mc, om, Tc, P, Dn, S0

    # cache evaluation crops (small: a few dozen windows)
    cache = {st: crop(st) for _, sts, _ in eval_sets for st in sts}

    def evaluate(predict):
        """predict(st, Mc, om, T) -> (I, W, W) slog tensor. Returns {'train': {...}, 'val': {...}}."""
        out = {}
        groups = ([("train", train_cells), ("val", val_cells)] + ([("stop", a.stop_cells)] if a.stop_cells else [])
                  if a.split == "cells" else None)
        acc = {"train": dict(loss=[], rows=[]), "val": dict(loss=[], rows=[]), "stop": dict(loss=[], rows=[])}
        for name, sts, _ in eval_sets:
            for st in sts:
                Mc, om, T, P, Dn, S0 = cache[st]
                y = predict(st, Mc, om, T, P, Dn, S0)
                t = slog(T)
                gl = groups if groups else [(name, list(range(I)))]
                for g, cells in gl:
                    acc[g]["loss"].append(float(loss_fn(y[cells], t[cells], om[cells], a.w_obs)))
                    yn, tn, un = y.numpy(), t.numpy(), (~om).numpy()
                    acc[g]["rows"] += [cell_metrics(yn[c], tn[c], un[c], a.auroc_q) for c in cells]
        for g, v in acc.items():
            if v["loss"]:
                out[g] = dict(loss=float(np.mean(v["loss"])), **mean_metrics(v["rows"]))
        return out

    # ---- baselines (validation set)
    base = {"input": evaluate(lambda st, Mc, om, T, P, Dn, S0: slog(Mc))["val"]}
    base["pseudobulk_input"] = evaluate(
        lambda st, Mc, om, T, P, Dn, S0: slog(Mc.mean(0, keepdim=True)).expand(I, W, W).contiguous())["val"]
    if start is not None:
        base["admm_start_copy"] = evaluate(lambda st, Mc, om, T, P, Dn, S0: S0)["val"]
    if a.split == "cells":
        base["train_cell_mean"] = evaluate(
            lambda st, Mc, om, T, P, Dn, S0: slog(T)[train_cells].mean(0, keepdim=True).expand(I, W, W).contiguous())["val"]
    else:
        prof, cnt = np.zeros(W), np.zeros(W)
        for st in tr_starts[:: max(1, len(tr_starts) // 16)]:
            t2 = slog(crop(st)[2]).numpy().mean(0)
            for d in range(W):
                prof[d] += np.diagonal(t2, d).mean(); cnt[d] += 1
        prof = torch.tensor(prof / cnt, dtype=torch.float32)
        off = (torch.arange(W)[None, :] - torch.arange(W)[:, None]).abs()
        base["distance_profile"] = evaluate(lambda st, Mc, om, T, P, Dn, S0: prof[off].expand(I, W, W).contiguous())["val"]
    print("baselines (val):", json.dumps(base), flush=True)

    model = LRTCSurrogate(a.d_model, a.heads, a.layers, a.rank, a.refine_steps, dropout=a.dropout,
                          resid_dropout=a.resid_dropout, pop=a.pop != "none", score_conv=a.score_conv, n_dna=dna.shape[1] if dna is not None else 0, start=start is not None)
    n_params = sum(p.numel() for p in model.parameters())
    if a.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    else:
        if a.wd_matrices_only:
            dec = [p_ for p_ in model.parameters() if p_.dim() >= 2]
            nod = [p_ for p_ in model.parameters() if p_.dim() < 2]
            opt = torch.optim.AdamW([{"params": dec, "weight_decay": a.weight_decay},
                                     {"params": nod, "weight_decay": 0.0}], lr=a.lr)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = a.epochs * (len(tr_starts) + n_extra)
    warm = max(1, int(a.warmup_frac * total))
    lr_mult = [1.0]                                  # plateau schedule: multiplier halved on stalls
    if a.lr_schedule == "plateau":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * lr_mult[0])
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    monitor = "stop" if a.stop_cells else "val"
    since_best, since_lr = 0, 0
    hist = dict(args=vars(a), info=info, n_params=n_params, baselines=base, epochs=[], finished=False)
    epoch, step, best = 0, 0, float("inf")
    last = os.path.join(a.out_dir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        epoch, step, best, hist = ck["epoch"], ck["step"], ck["best_val"], ck["history"]
        since_best, since_lr, lr_mult[0] = ck.get("since_best", 0), ck.get("since_lr", 0), ck.get("lr_mult", 1.0)
        random.setstate(ck["py_rng"]); torch.set_rng_state(ck["torch_rng"])
        print(f"resumed after epoch {epoch}", flush=True)
    print(f"parameters: {n_params / 1e6:.3f} M; {len(tr_starts)} training windows per epoch", flush=True)

    def ckpt(path):
        save_checkpoint(path, model, dict(optimizer=opt.state_dict(), scheduler=sched.state_dict(), epoch=epoch,
                                          step=step, best_val=best, history=hist, py_rng=random.getstate(),
                                          torch_rng=torch.get_rng_state(), since_best=since_best,
                                          since_lr=since_lr, lr_mult=lr_mult[0]))

    steps_f = open(os.path.join(a.out_dir, "steps.csv"), "a", newline="")
    sw = csv.writer(steps_f)
    if step == 0:
        sw.writerow(["step", "epoch", "loss", "lr"])

    @torch.no_grad()
    def predict(st, Mc, om, T, P, Dn, S0):
        return model.decode(Mc, om, a.res, a.mode, P, Dn, S0)

    t0 = time.time()
    while epoch < a.epochs:
        model.train()
        order = [("main", st) for st in tr_starts] + [("extra", k) for k in random.sample(ex_use, n_extra)]
        random.shuffle(order)
        run = []
        for src, st in order:
            if src == "main":
                Mc, om, T, P, Dn, S0 = crop(st)
                y = model.decode(Mc, om, a.res, a.mode, P, Dn, S0)
                loss = loss_fn(y[train_cells], slog(T)[train_cells], om[train_cells], a.w_obs)
            else:
                Mc, om, Ts, P, Dn, S0, res_k = crop_extra(st)
                cs = ex_cells[st]
                y = model.decode(Mc, om, res_k, a.mode, P, Dn, S0)
                loss = loss_fn(y[cs], Ts[cs], om[cs], a.w_obs)
            opt.zero_grad(); loss.backward()
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step(); sched.step(); step += 1
            run.append(loss.item())
            sw.writerow([step, epoch + 1, f"{run[-1]:.5f}", f"{sched.get_last_lr()[0]:.3e}"])
        steps_f.flush()
        epoch += 1
        model.eval()
        ev = evaluate(predict)
        rec = dict(epoch=epoch, step=step, train_loss_running=float(np.mean(run)),
                   train=ev["train"], val=ev["val"], seconds=time.time() - t0, lr=sched.get_last_lr()[0])
        if "stop" in ev:
            rec["stop"] = ev["stop"]
        hist["epochs"].append(rec)
        mon = ev[monitor]["loss"]
        if mon < best - a.min_delta:
            since_best = since_lr = 0
        else:
            since_best += 1; since_lr += 1
        if mon < best:
            best = mon; hist["best_epoch"] = epoch; hist["monitor"] = monitor
            ckpt(os.path.join(a.out_dir, "best.pt"))
        if a.lr_schedule == "plateau" and since_lr >= a.lr_patience:
            lr_mult[0] *= 0.5; since_lr = 0
            print(f"  lr halved -> x{lr_mult[0]:g}", flush=True)
        stop_now = a.patience and since_best >= a.patience
        if stop_now:
            hist["stopped_early"] = epoch
        ckpt(last)
        json.dump(hist, open(hist_path + ".tmp", "w")); os.replace(hist_path + ".tmp", hist_path)
        v, t = ev["val"], ev["train"]
        print(f"epoch {epoch:3d}  train loss {t['loss']:.4f} (running {rec['train_loss_running']:.4f}) "
              f"auroc {t['auroc']:.3f} | val loss {v['loss']:.4f} auroc {v['auroc']:.3f} "
              f"auroc_unobs {v['auroc_unobs']:.3f} spearman {v['spearman']:.3f}"
              + (f" | stop loss {ev['stop']['loss']:.4f}" if "stop" in ev else "") + f"  {rec['seconds']:.0f}s", flush=True)
        if stop_now:
            print(f"early stopping at epoch {epoch}: no {monitor}-loss improvement > {a.min_delta} for "
                  f"{a.patience} epochs; best epoch {hist['best_epoch']}", flush=True)
            break
    hist["finished"] = True
    hist["best_val_loss"] = best
    json.dump(hist, open(hist_path + ".tmp", "w")); os.replace(hist_path + ".tmp", hist_path)
    print("done", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
