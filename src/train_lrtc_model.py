"""Train the LRTC surrogate (lrtc_model.LRTCSurrogate) on problems from generate_training_data.py.

    python train_lrtc_model.py --data PROBLEMS_DIR --ckpt_dir CKPT_DIR [--target_mode corrected]

Checkpointing / resuming
  CKPT_DIR/last.pt        written every --ckpt_every steps, at every validation, on SIGTERM/SIGINT
                          and before --max_hours runs out (atomic write). Holds model, optimizer,
                          LR scheduler, AMP scaler, step, epoch, position in the epoch's shuffled
                          order, RNG states (python/numpy/torch/cuda), best val loss and the config.
                          Training resumes from it automatically (--resume auto, the default).
  CKPT_DIR/best.pt        model with the best validation loss (use for inference: lrtc_model.load_model).
  CKPT_DIR/step_*.pt      rolling snapshots, newest --keep_ckpts kept.
  CKPT_DIR/train_log.csv  step, losses, lr, timing;  CKPT_DIR/index.json  cached problem index.
--init_from PATH loads only the weights of another checkpoint (fine-tuning).

Loss (signed-log space, smooth-L1): every distance band (log2 |i-j|) contributes equally, observed
entries get weight --w_obs; total = --w_decoder * L(decoder) + L(after unrolled ADMM).
With probability --p_warm, a problem that has a stored trajectory also trains the unrolled steps
to jump from an intermediate ADMM state (X_t, Y_t, mu_t) to the final solution.
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import signal
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lrtc_core as lc  # noqa: E402
from lrtc_model import (LRTCSurrogate, problem_tensors, save_checkpoint, sexp, slog)  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="problems dir (searched recursively for *.npz)")
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--target_mode", default="corrected", choices=["corrected", "faithful", "both"])
    p.add_argument("--val_chroms", default="chr18", help="held-out chromosomes (comma list)")
    p.add_argument("--val_datasets", default="", help="additionally hold out whole datasets")
    p.add_argument("--max_val", type=int, default=64)
    p.add_argument("--max_entries", type=float, default=6e6, help="skip problems with I*W*W above this")
    p.add_argument("--d_model", type=int, default=192)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--refine_steps", type=int, default=2)
    p.add_argument("--refine_after", type=int, default=2000, help="train the decoder alone for this many steps first")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--total_steps", type=int, default=60000)
    p.add_argument("--accum", type=int, default=4, help="problems per optimizer step")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--w_obs", type=float, default=2.0)
    p.add_argument("--w_decoder", type=float, default=0.5)
    p.add_argument("--p_warm", type=float, default=0.3)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--ckpt_every", type=int, default=500)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--keep_ckpts", type=int, default=3)
    p.add_argument("--max_hours", type=float, default=1e9)
    p.add_argument("--resume", default="auto", help="auto | none | path to a checkpoint")
    p.add_argument("--init_from", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=20)
    return p.parse_args()


# ----------------------------------------------------------------------------- data index
def build_index(data, ckpt_dir):
    path = os.path.join(ckpt_dir, "index.json")
    files = sorted(f for f in glob.glob(os.path.join(data, "**", "*.npz"), recursive=True)
                   if not os.path.basename(f).startswith((".", "_")) and ".tmp." not in f)
    old = {}
    if os.path.exists(path):
        old = {r["file"]: r for r in json.load(open(path))}
    rows = []
    for f in files:
        if f in old:
            rows.append(old[f]); continue
        try:
            z = np.load(f)
            m = json.loads(z["meta"].item())
            rows.append(dict(file=f, dataset=m["dataset"], chrom=m["chrom"], task=m["task"],
                             W=m["n_bins"], I=m["n_cells"], res=m["res"],
                             traj=bool(m.get("has_trajectory", False)),
                             modes=[k[:-2] for k in z.files if k.endswith("_X")]))
        except Exception as e:      # partially synced / corrupt file
            print("skip unreadable", f, e)
    json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return rows


def loss_fn(y, t, omega, w_obs):
    """Band-balanced smooth-L1 in slog space. y, t: (I, W, W)."""
    W = y.shape[-1]
    off = (torch.arange(W, device=y.device)[None, :] - torch.arange(W, device=y.device)[:, None]).abs()
    band = torch.floor(torch.log2(off.float() + 1)).long()
    nb = int(band.max()) + 1
    cnt = torch.bincount(band.flatten(), minlength=nb).float()
    wb = (1.0 / cnt[band]) / nb                                         # each band sums to 1/nb
    w = wb.unsqueeze(0) * (1 + (w_obs - 1) * omega.float())
    l = torch.nn.functional.smooth_l1_loss(y, t, reduction="none", beta=0.5)
    return (l * w).sum() / w.sum()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def rng_state():
    s = dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# ----------------------------------------------------------------------------- main
def main():
    a = parse()
    os.makedirs(a.ckpt_dir, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    use_amp = a.amp and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16

    rows = build_index(a.data, a.ckpt_dir)
    modes = ["corrected", "faithful"] if a.target_mode == "both" else [a.target_mode]
    vch, vds = set(a.val_chroms.split(",")) - {""}, set(a.val_datasets.split(",")) - {""}
    items = [(r, m) for r in rows for m in modes if m in r["modes"] and r["I"] * r["W"] ** 2 <= a.max_entries]
    is_val = lambda r: r["chrom"] in vch or r["dataset"] in vds
    train = [it for it in items if not is_val(it[0])]
    val = [it for it in items if is_val(it[0])]
    val = [val[i] for i in np.random.default_rng(1).permutation(len(val))[:a.max_val]]
    print(f"device={dev} amp={use_amp} train={len(train)} val={len(val)} problems", flush=True)
    if not train:
        raise SystemExit("no training problems found")

    model = LRTCSurrogate(a.d_model, a.heads, a.layers, a.rank, a.refine_steps, a.dropout,
                          grad_ckpt=a.grad_ckpt).to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.total_steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    step, epoch, pos, best = 0, 0, 0, float("inf")
    last = os.path.join(a.ckpt_dir, "last.pt")
    resume = last if a.resume == "auto" and os.path.exists(last) else (a.resume if a.resume not in ("auto", "none") else "")
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        step, epoch, pos, best = ck["step"], ck["epoch"], ck["pos"], ck["best_val"]
        set_rng_state(ck["rng"])
        print(f"resumed from {resume}: step {step}, epoch {epoch}, pos {pos}, best val {best:.4f}", flush=True)
    elif a.init_from:
        ck = torch.load(a.init_from, map_location=dev, weights_only=False)
        print("init weights from", a.init_from, model.load_state_dict(ck["model"], strict=False), flush=True)

    def checkpoint(path=last):
        save_checkpoint(path, model, dict(optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                          scaler=scaler.state_dict(), step=step, epoch=epoch, pos=pos,
                                          best_val=best, rng=rng_state(), args=vars(a)))

    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    log_path = os.path.join(a.ckpt_dir, "train_log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["step", "epoch", "loss", "loss_dec", "loss_ref", "lr", "sec_per_step", "val_loss"])

    def run(item, train_mode):
        r, mode = item
        z = np.load(r["file"])
        M, om, T, meta = problem_tensors(z, mode, dev)
        t = slog(T)
        do_ref = a.refine_steps > 0 and step >= a.refine_after
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            y0 = model.decode(M, om, meta["res"], mode)
        l_dec = loss_fn(y0, t, om, a.w_obs)
        l_ref = torch.zeros((), device=dev)
        if do_ref:
            warm = train_mode and r["traj"] and f"{mode}_snap" in z.files and random.random() < a.p_warm
            if warm:      # unrolled steps from an intermediate ADMM state to the final answer
                k = random.randrange(len(z[f"{mode}_snap_iter"]) - 1) if len(z[f"{mode}_snap_iter"]) > 1 else 0
                it = int(z[f"{mode}_snap_iter"][k])
                Xt = torch.from_numpy(lc.from_upper(lc.decode_f16(z[f"{mode}_snap"][k]), meta["n_bins"], mode)).to(dev)
                Y = torch.zeros_like(M)
                Y[om] = torch.from_numpy(z[f"{mode}_Y_obs"][it]).to(dev)
                Xr = model.refine(Xt, M, om, mode, Y=Y, mu=float(z[f"{mode}_mu_next"][it]))
            else:
                Xr = model.refine(sexp(y0.float()), M, om, mode)
            l_ref = loss_fn(slog(Xr), t, om, a.w_obs)
            loss = a.w_decoder * l_dec + l_ref
        else:
            loss = l_dec
        return loss, l_dec.detach(), l_ref.detach()

    @torch.no_grad()
    def validate():
        model.eval()
        ls = []
        for item in val:
            loss, _, _ = run(item, False)
            ls.append(float(loss))
        model.train()
        return float(np.mean(ls)) if ls else float("nan")

    t_start = time.time(); t_last = time.time()
    model.train()
    agg = []
    while step < a.total_steps and not stop["flag"]:
        order = np.random.default_rng(a.seed + epoch).permutation(len(train))
        while pos < len(order) and step < a.total_steps and not stop["flag"]:
            opt.zero_grad(set_to_none=True)
            parts = []
            for _ in range(a.accum):
                if pos >= len(order):
                    break
                item = train[order[pos]]; pos += 1
                try:
                    loss, ld, lr_ = run(item, True)
                except torch.OutOfMemoryError:
                    print("OOM, skipping", item[0]["file"], flush=True)
                    torch.cuda.empty_cache(); continue
                if not torch.isfinite(loss):
                    print("non-finite loss, skipping", item[0]["file"], flush=True); continue
                scaler.scale(loss / a.accum).backward()
                parts.append((float(loss.detach()), float(ld), float(lr_)))
            if not parts:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
            agg += parts
            vl = ""
            if step % a.val_every == 0:
                vl = validate()
                if vl < best:
                    best = vl
                    checkpoint(os.path.join(a.ckpt_dir, "best.pt"))
                checkpoint()
                print(f"step {step} val {vl:.4f} (best {best:.4f})", flush=True)
            if step % a.ckpt_every == 0:
                checkpoint()
                sp = os.path.join(a.ckpt_dir, f"step_{step:07d}.pt")
                checkpoint(sp)
                olds = sorted(glob.glob(os.path.join(a.ckpt_dir, "step_*.pt")))[:-a.keep_ckpts]
                for o in olds:
                    os.remove(o)
            if step % a.log_every == 0 or vl != "":
                m = np.mean(agg, 0) if agg else [float("nan")] * 3
                sec = (time.time() - t_last) / a.log_every
                logw.writerow([step, epoch, m[0], m[1], m[2], sched.get_last_lr()[0], sec, vl]); logf.flush()
                print(f"step {step} ep {epoch} loss {m[0]:.4f} (dec {m[1]:.4f} ref {m[2]:.4f}) "
                      f"lr {sched.get_last_lr()[0]:.2e} {sec:.2f}s/step", flush=True)
                agg = []; t_last = time.time()
            if (time.time() - t_start) / 3600 > a.max_hours:
                print("max_hours reached", flush=True); stop["flag"] = True
        if pos >= len(order):
            epoch += 1; pos = 0
    checkpoint()
    print(f"stopped at step {step}; checkpoint {last}", flush=True)


if __name__ == "__main__":
    main()
