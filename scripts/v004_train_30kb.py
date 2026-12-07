"""v004: train the LRTC surrogate (src/lrtc_model.LRTCSurrogate) on the 30 kb K562 chr21 tensor.

Target: the 150-iteration ADMM 30 kb tensor (19 x 1605 x 1605), faithful mode (X[n] = X[I-n]^T).
Cell-unit k-fold split identical to the 300 kb runs (train_single_tensor.make_folds, same seed), with
an inner early-stopping set (the next fold's units), so validation cells are only scored.

Differences from the 300 kb trainer (src/train_single_tensor.py):
  * context input (--ctx admm300): the ADMM 300 kb tensor (42 s to compute), each 300 kb bin repeated
    10 x 10, in slog space, enters through the model's 'start' channel (its bin features are added to
    the tokens). Its decoder start scale is set to 0, so the 300 kb map is a feature, not a prior.
  * --clamp_obs (default on): observed entries are set to the input exactly (the ADMM solution
    satisfies X = M on omega to float precision); the loss then acts only on unobserved entries.
  * training windows: --stride s with a random offset each epoch (every start covered over epochs).
  * metrics: besides the 300 kb ones (spearman in slog, auroc), agree1 = agreement of (X >= 1),
    the entries FLAMINGO keeps (IF < 1 -> NaN), and spearman_unobs over unobserved entries only.
  * extra baseline: zero off omega (observed entries copied), the trivial 'no completion' map.

Outputs in --out_dir: history.json, steps.csv, last.pt (resume), best.pt (lowest inner-set loss).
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
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')), 'src'))
from lrtc_model import LRTCSurrogate, save_checkpoint, slog  # noqa: E402
from train_lrtc_model import loss_fn  # noqa: E402
from train_single_tensor import auroc, oe, make_folds, mean_metrics  # noqa: E402

warnings.filterwarnings('ignore', message='.*constant.*')
EXT = os.path.join(os.environ.get('TFL_EXT', 'data'), 'pipeline3')
HI = f'{EXT}/LRTC_high_res_contact_maps'
LO = f'{EXT}/LRTC_low_res_contact_maps'


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--inst_dir', default=f'{HI}/high_resolution_instrumented')
    p.add_argument('--final', default=f'{HI}/high_resolution.npy')
    p.add_argument('--ctx_tensor', default=f'{LO}/low_resolution.npy', help='300 kb tensor for --ctx admm300')
    p.add_argument('--ctx', default='admm300', choices=['none', 'admm300'])
    p.add_argument('--res', type=int, default=30000)
    p.add_argument('--ctx_factor', type=int, default=10)
    p.add_argument('--mode', default='faithful')
    p.add_argument('--k_folds', type=int, default=5)
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--window', type=int, default=128)
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--eval_stride', type=int, default=64)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--d_model', type=int, default=64)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--rank', type=int, default=64)
    p.add_argument('--pop', default='input', choices=['none', 'input'])
    p.add_argument('--score_conv', type=int, default=0)
    p.add_argument('--no_clamp_obs', action='store_true')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--warmup_frac', type=float, default=0.05)
    p.add_argument('--w_obs', type=float, default=2.0)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--min_delta', type=float, default=1e-3)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--start_iter', type=int, default=-1,
                   help='give the ADMM 30 kb iterate X_n as the decoder start (start channel); the 300 kb '
                        'context then moves to the pop channel (decoder scale 0) and pop=input is dropped')
    p.add_argument('--max_steps_epoch', type=int, default=0, help='pilot: cap training windows per epoch')
    a = p.parse_args(argv)
    a.split, a.es_set = 'cells', 'inner'
    return a


def cell_metrics(pred, true, unobs, q=0.1):
    W = true.shape[0]
    i, j = np.triu_indices(W, 1)
    p, t, u, d = pred[i, j], true[i, j], unobs[i, j], j - i
    po, to = oe(p, d), oe(t, d)
    lab = to >= np.quantile(to, 1 - q)
    one = math.log1p(1.0)                                 # slog(1)
    return dict(spearman=float(spearmanr(p, t)[0]),
                spearman_unobs=float(spearmanr(p[u], t[u])[0]),
                auroc=auroc(po, lab), agree1=float(np.mean((p >= one) == (t >= one))))


def load_data(a):
    s = np.load(os.path.join(a.inst_dir, 'input_sparse.npz'))
    I, N, _ = (int(x) for x in s['shape'])
    M = np.zeros((I, N, N), np.float32)
    M[tuple(s['idx'].T)] = s['val']
    X = np.load(a.final, mmap_mode='r')
    ctx = None
    if a.ctx == 'admm300':
        L = np.real(np.load(a.ctx_tensor)).astype(np.float32)
        f = a.ctx_factor
        idx = np.minimum(np.arange(N) // f, L.shape[1] - 1)
        ctx = slog(torch.from_numpy(L[:, idx][:, :, idx]))        # (I, N, N)
    pop = slog(torch.from_numpy(M.mean(0, keepdims=True))) if a.pop == 'input' else None
    if getattr(a, 'start_iter', -1) >= 0:
        from lrtc_dataset_utils import LRTCRun
        S = slog(torch.from_numpy(LRTCRun(a.inst_dir).X(a.start_iter)))
        # model channels: start <- X_n (decoder start, scale 1); pop <- 300 kb context if any, else pseudobulk
        pop = ctx if ctx is not None else pop
        ctx = S
    return M, X, ctx, pop, I, N


def main(argv=None):
    a = parse(argv)
    torch.set_num_threads(a.threads)
    random.seed(a.seed + a.fold); np.random.seed(a.seed + a.fold); torch.manual_seed(a.seed + a.fold)
    os.makedirs(a.out_dir, exist_ok=True)
    hist_path = os.path.join(a.out_dir, 'history.json')
    if os.path.exists(hist_path) and json.load(open(hist_path)).get('finished'):
        print('already finished:', a.out_dir); return
    M, X, ctx, pop, I, N = load_data(a)
    occ = np.nonzero((M != 0).any(axis=(0, 1)))[0]
    lo, hi = int(occ.min()), int(occ.max()) + 1
    train_cells, val_cells, _, eval_sets, W = make_folds(a, I, lo, hi)
    stop_cells = a.stop_cells
    ev_starts = sorted(set(list(range(lo, hi - W + 1, a.eval_stride)) + [hi - W]))
    clamp = not a.no_clamp_obs
    info = dict(I=I, N=N, data_bins=[lo, hi], window=W, fold=a.fold, train_cells=train_cells,
                val_cells=val_cells, stop_cells=stop_cells, eval_windows=ev_starts)
    print(json.dumps(info), flush=True)

    def crop(st):
        sl = slice(st, st + W)
        Mc = torch.from_numpy(np.ascontiguousarray(M[:, sl, sl]))
        Tc = slog(torch.from_numpy(np.ascontiguousarray(X[:, sl, sl]).astype(np.float32)))
        om = Mc.transpose(1, 2) != 0
        P = pop[:, sl, sl].contiguous() if pop is not None else None
        C = ctx[:, sl, sl].contiguous() if ctx is not None else None
        return Mc, om, Tc, P, C

    def fwd(Mc, om, P, C):
        y = model.decode(Mc, om, a.res, a.mode, P, None, C)
        if clamp:
            y = torch.where(om, slog(Mc.transpose(1, 2)), y)
        return y

    cache = {st: crop(st) for st in ev_starts}
    groups = [('train', train_cells), ('val', val_cells), ('stop', stop_cells)]

    def evaluate(predict):
        acc = {g: dict(loss=[], rows=[]) for g, _ in groups}
        for st in ev_starts:
            Mc, om, T, P, C = cache[st]
            y = predict(Mc, om, T, P, C)
            yn, tn, un = y.numpy(), T.numpy(), (~om).numpy()
            for g, cells in groups:
                acc[g]['loss'].append(float(loss_fn(y[cells], T[cells], om[cells], a.w_obs)))
                acc[g]['rows'] += [cell_metrics(yn[c], tn[c], un[c]) for c in cells]
        return {g: dict(loss=float(np.mean(v['loss'])), **mean_metrics(v['rows'])) for g, v in acc.items()}

    def obs_copy(Mc, om, base):
        return torch.where(om, slog(Mc.transpose(1, 2)), base)

    base = {'zero_obs_copy': evaluate(lambda Mc, om, T, P, C: obs_copy(Mc, om, torch.zeros_like(T)))['val'],
            'pseudobulk_input': evaluate(lambda Mc, om, T, P, C: obs_copy(
                Mc, om, slog(Mc.mean(0, keepdim=True)).expand_as(T)))['val'],
            'train_cell_mean': evaluate(lambda Mc, om, T, P, C: obs_copy(
                Mc, om, T[train_cells].mean(0, keepdim=True).expand_as(T)))['val']}
    if ctx is not None and a.start_iter >= 0:
        base[f'admm_iter{a.start_iter}_copy'] = evaluate(lambda Mc, om, T, P, C: obs_copy(Mc, om, C))['val']
    elif ctx is not None:
        base['admm300_upsampled'] = evaluate(lambda Mc, om, T, P, C: obs_copy(Mc, om, C - math.log(100.0)))['val']
    print('baselines (val):', json.dumps(base), flush=True)

    model = LRTCSurrogate(a.d_model, a.heads, a.layers, a.rank, 0, pop=pop is not None,
                          score_conv=a.score_conv, start=ctx is not None)
    if ctx is not None and a.start_iter < 0:
        with torch.no_grad():
            model.start_scale.zero_()               # context = feature only, not the decoder's start
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    n_tr = len(range(lo, hi - W + 1, a.stride))
    if a.max_steps_epoch:
        n_tr = min(n_tr, a.max_steps_epoch)
    total = a.epochs * n_tr
    warm = max(1, int(a.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    hist = dict(args=vars(a), info=info, n_params=n_params, baselines=base, epochs=[], finished=False)
    epoch, step, best, since_best = 0, 0, float('inf'), 0
    last = os.path.join(a.out_dir, 'last.pt')
    if os.path.exists(last):
        ck = torch.load(last, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler'])
        epoch, step, best, hist, since_best = ck['epoch'], ck['step'], ck['best_val'], ck['history'], ck['since_best']
        random.setstate(ck['py_rng']); torch.set_rng_state(ck['torch_rng'])
        print(f'resumed after epoch {epoch}', flush=True)
    print(f'parameters {n_params / 1e6:.3f} M; {n_tr} training windows per epoch (W={W}, stride {a.stride})', flush=True)

    def ckpt(path):
        save_checkpoint(path, model, dict(optimizer=opt.state_dict(), scheduler=sched.state_dict(), epoch=epoch,
                                          step=step, best_val=best, history=hist, py_rng=random.getstate(),
                                          torch_rng=torch.get_rng_state(), since_best=since_best))

    sf = open(os.path.join(a.out_dir, 'steps.csv'), 'a', newline='')
    sw = csv.writer(sf)
    if step == 0:
        sw.writerow(['step', 'epoch', 'loss', 'lr', 'sec'])
    t0 = time.time()
    while epoch < a.epochs:
        model.train()
        off = random.randrange(a.stride)
        starts = list(range(lo + off, hi - W + 1, a.stride))
        random.shuffle(starts)
        starts = starts[:n_tr]
        run, te = [], time.time()
        for st in starts:
            Mc, om, T, P, C = crop(st)
            y = fwd(Mc, om, P, C)
            loss = loss_fn(y[train_cells], T[train_cells], om[train_cells], a.w_obs)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run.append(loss.item())
            sw.writerow([step, epoch + 1, f'{run[-1]:.5f}', f'{sched.get_last_lr()[0]:.3e}', f'{time.time() - te:.1f}'])
        sf.flush()
        t_train = time.time() - te
        epoch += 1
        model.eval()
        with torch.no_grad():
            ev = evaluate(lambda Mc, om, T, P, C: fwd(Mc, om, P, C))
        rec = dict(epoch=epoch, step=step, train_loss_running=float(np.mean(run)), train=ev['train'], val=ev['val'],
                   stop=ev['stop'], seconds=time.time() - t0, train_seconds=t_train, lr=sched.get_last_lr()[0])
        hist['epochs'].append(rec)
        mon = ev['stop']['loss']
        since_best = 0 if mon < best - a.min_delta else since_best + 1
        if mon < best:
            best = mon; hist['best_epoch'] = epoch
            ckpt(os.path.join(a.out_dir, 'best.pt'))
        stop_now = a.patience and since_best >= a.patience
        if stop_now:
            hist['stopped_early'] = epoch
        ckpt(last)
        json.dump(hist, open(hist_path + '.tmp', 'w')); os.replace(hist_path + '.tmp', hist_path)
        v = ev['val']
        print(f"epoch {epoch:3d} run {rec['train_loss_running']:.4f} train {ev['train']['loss']:.4f} | stop "
              f"{mon:.4f} | val loss {v['loss']:.4f} sp {v['spearman']:.3f} sp_unobs {v['spearman_unobs']:.3f} "
              f"agree1 {v['agree1']:.3f} auroc {v['auroc']:.3f} | {t_train:.0f}s train, {rec['seconds']:.0f}s total",
              flush=True)
        if stop_now:
            print(f'early stop at epoch {epoch}; best epoch {hist["best_epoch"]}', flush=True)
            break
    hist['finished'] = True; hist['best_stop_loss'] = best
    json.dump(hist, open(hist_path + '.tmp', 'w')); os.replace(hist_path + '.tmp', hist_path)
    print('done', a.out_dir, flush=True)


if __name__ == '__main__':
    main()
