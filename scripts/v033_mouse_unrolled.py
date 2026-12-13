"""v033: the K562 global unrolled t-SVT network (v008 architecture) on the mouse R6 Tensor-FLAMINGO ADMM runs (v027),
and the K562 networks applied to mouse without retraining.

Units = (tensor, chromosome) ADMM runs in out/v027_r6_admm/<tensor>/<chrom>_<R>kb[_crop lo-hi]/ (scripts/v006_admm_lean.py
layout; the cell-type and pseudobulk tensors keep the iterates 2,5,9,10,14,19,21,25,32,40,50, the final iterate and the
duals at the layer targets). Training is v008's: layer k is fitted to ADMM iterate t_k (band-balanced slog smooth-L1 over
random rows, averaged over the training units), dual coefficients by least squares to the ADMM dual Y/mu at t_k pooled
over the training units, last layer to the final ADMM tensor. The layer is independent of the slice count I (the
eigenvalue MLP sees the normalised FFT frequency), so units with different I (16-32 metapixels, pseudobulk 7) train
one network; each I gets its own FFT slice plan. K* = the layer with the best mean 'near' Spearman over the val units.

Metrics per slice vs the unit's final ADMM tensor (v008 Chrom.metrics): slog Spearman over unobserved pairs (|i-j| <
128 bins 'near', all pairs 'all'), agree1, AUROC (final >= 1) near / all. Baselines on every test unit: ADMM stopped
after 10 and 22 iterations (snapshots 9, 21). Time per unit: network forward vs the unit's full ADMM run (iter_log).

Modes
  train      --train_tensors/--train_chroms -> fit; then evaluate --val and --test units at every layer
  eval-only  --model PATH: a v008/v012 model.pt (+ history.json beside it for K*) or a v013 package (.pt with
             format tflamingo-global-unrolled-v1): no training, evaluate val/test units (K562 -> mouse transfer)

    python v033_mouse_unrolled.py --admm_dir out/v027_r6_admm --assign out/v027_r6_admm/assignments.tsv --res 300 \
        --train_chroms chr13,chr14,chr15 --val_chroms chr16,chr17 --test_chroms chr18,chr19,chrX --out_dir DIR [--model PATH]
Tensors default to every celltype + pseudobulk tensor of the assignments; --train_tensors / --test_tensors subset them.
--res 30 uses the 30 kb crops (Takei windows), split by the window's chromosome.
Outputs: DIR/model.pt, DIR/history.json, DIR/per_unit.tsv (one row per unit x method x layer), DIR/summary.tsv.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [f'{ROOT}/src', f'{ROOT}/scripts']
import v008_global_multichrom as V  # noqa: E402
from lrtc_model import slog  # noqa: E402
from v004_global_unrolled import Layer, band_weights  # noqa: E402

COLS = ['near', 'all', 'agree1', 'auroc_near', 'auroc_all']


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--admm_dir', required=True)
    p.add_argument('--assign', required=True)
    p.add_argument('--res', type=int, default=300, choices=[300, 30])
    p.add_argument('--train_tensors', default='')
    p.add_argument('--train_chroms', default='')
    p.add_argument('--val_chroms', required=True)
    p.add_argument('--test_chroms', required=True)
    p.add_argument('--test_tensors', default='')
    p.add_argument('--model', default='', help='eval-only: K562/mouse model.pt or v013 package')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--targets', default='2,5,10,14,19,25,32,40,50,149')
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.03)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--whole30', action='store_true',
                   help='30 kb: use whole-chromosome runs <chrom>_30kb (e.g. v036 references) instead of the crops')
    p.add_argument('--units_per_step', type=int, default=0, help='random training units per optimiser step (0 = all)')
    return p.parse_args()


WHOLE30 = False
MAX_INPUT = 1e8


def unit_dirs(admm_dir, tensor, chroms, res):
    """{unit name: instrumented dir} for one tensor; 30 kb = the crop runs of the listed chromosomes
    (or the whole-chromosome runs with --whole30)."""
    out = {}
    for c in chroms:
        pat = f'{admm_dir}/{tensor}/{c}_{res}kb' + ('_crop*' if res == 30 and not WHOLE30 else '')
        for d in sorted(glob.glob(pat)):
            inst = f'{d}/high_resolution_instrumented'
            if not os.path.exists(f'{inst}/final_dual.npz'):
                continue
            # the linear transform (tflamingo_prep) blows up on the pooled pseudobulk 300 kb slices (|input| up to
            # 1e76, inf in float32 -> NaN loss); drop any unit whose inputs reach 1e8, as v034 does
            v = np.load(f'{inst}/input_sparse.npz')['val']
            vmax = float(np.max(np.abs(v))) if v.size else 0.0
            if not np.isfinite(vmax) or vmax >= MAX_INPUT:
                print(f'DROP {tensor}/{os.path.basename(d)}: max |input| {vmax:.3g} >= {MAX_INPUT:.0e}', flush=True)
                continue
            out[f'{tensor}/{os.path.basename(d)}'] = inst
    return out


class Units:
    def __init__(self, admm_dir, tensors, chroms, res):
        self.dirs = {}
        for t in tensors:
            self.dirs.update(unit_dirs(admm_dir, t, chroms, res))
        for name, inst in self.dirs.items():
            V.SRC[name] = (inst, 'run:last')

    def load(self):
        return [V.Chrom(n) for n in self.dirs]


_FS = {}


def fs_for(I):
    if I not in _FS:
        _FS[I] = V.FaithfulDev(I)
    return _FS[I]


def admm_seconds(ch):
    f = os.path.join(V.SRC[ch.name][0], 'iter_log.csv')
    return float(pd.read_csv(f).seconds.sum()) if os.path.exists(f) else float('nan')


def load_model(path):
    """-> (layers ModuleList, coefs, K*, description) from a v008-style model.pt or a v013 package."""
    m = torch.load(path, map_location='cpu', weights_only=False)
    if m.get('format') == 'tflamingo-global-unrolled-v1':
        n, hidden, sd, coefs, K = m['n_layers_saved'], m['hidden'], m['layers'], m['coefs'], m['layers_to_use']
    else:
        n, hidden, sd, coefs = m['n_layers'], m['args']['hidden'], m['layers'], m['coefs']
        h = os.path.join(os.path.dirname(path), 'history.json')
        K = json.load(open(h)).get('K_star', n) if os.path.exists(h) else n
    layers = nn.ModuleList([Layer(1.0, hidden, True) for _ in range(n)])
    layers.load_state_dict(sd)
    return layers.to(V.DEV).eval(), coefs, int(K), f'{path} ({n} layers, K*={K})'


def evaluate(units, layers, coefs, split, tag, rows):
    """Forward every unit through all layers; per-layer metrics; ADMM-10/22 baselines; timing."""
    per_layer_val = []
    for ch in units:
        fs = fs_for(ch.I); secs = 0.0
        ch.X = torch.zeros(ch.I, ch.N, ch.N, device=V.DEV); ch.D = torch.zeros_like(ch.mt)
        tensor, piece = ch.name.split('/')
        base = dict(unit=ch.name, tensor=tensor, piece=piece, split=split, I=ch.I, N=ch.N,
                    admm_seconds=admm_seconds(ch))
        for k, layer in enumerate(layers):
            t0 = time.time(); V.step_forward(ch, fs, layer, coefs[k]); secs += time.time() - t0
            m = V.mean_m(ch.metrics())
            rows.append(dict(base, method=tag, layer=k + 1, seconds=secs, **dict(zip(COLS, m))))
            if split == 'val':
                per_layer_val.append((k, m[0]))
        for e in (10, 22):
            if ch.run is not None and ch.run.has_snapshot(e - 1):
                m = V.mean_m(ch.metrics(torch.from_numpy(ch.run.X(e - 1)).to(V.DEV)))
                rows.append(dict(base, method=f'admm_{e}iter', layer=e, seconds=float('nan'), **dict(zip(COLS, m))))
        ch.X = None
        print(f'{tag} {split} {ch.name}: ' + ' '.join(f'{r["layer"]}:{r["near"]:.3f}' for r in rows
                                                      if r['unit'] == ch.name and r['method'] == tag and r['split'] == split), flush=True)
    if per_layer_val:
        d = pd.DataFrame(per_layer_val, columns=['k', 'near']).groupby('k').near.mean()
        return d.tolist()
    return None


def train(a, trains):
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    targets = [int(t) for t in a.targets.split(',')]
    m0 = trains[0].run.meta
    thr = lambda t: 1.0 / min(m0['mu'] * m0['rho'] ** t, m0.get('max_mu', 1e10))  # noqa: E731
    layers, coefs, hist = nn.ModuleList(), [], []
    for ch in trains:
        ch.X = torch.zeros(ch.I, ch.N, ch.N, device=V.DEV); ch.D = torch.zeros_like(ch.mt)
    for k, tk in enumerate(targets):
        t0 = time.time()
        eig = []
        for ch in trains:
            eig.append(fs_for(ch.I).eig(ch.P())); ch.X = None
        T = [slog(torch.from_numpy(np.asarray(V.load_final(ch.name)[:], np.float32)) if tk >= 149
                  else torch.from_numpy(ch.run.X(tk))).half().to(V.DEV) for ch in trains]
        layer = Layer(thr(min(tk, 149)), a.hidden, True).to(V.DEV); layers.append(layer)
        opt = torch.optim.Adam(layer.parameters(), lr=a.lr)
        losses = []
        for s in range(a.steps):
            loss = 0.0
            pick = (range(len(trains)) if not a.units_per_step or a.units_per_step >= len(trains)
                    else sorted(rng.choice(len(trains), a.units_per_step, replace=False)))
            for j in pick:
                ch, (w, Vv), Ts = trains[j], eig[j], T[j]
                fs = fs_for(ch.I)
                nr = min(a.rows, ch.hi - ch.lo)
                ri = torch.from_numpy(np.sort(rng.choice(np.arange(ch.lo, ch.hi), nr, replace=False))).to(V.DEV)
                cols = torch.arange(ch.lo, ch.hi, device=V.DEV)
                y = slog(fs.recon(Vv, layer.shrink(w, fs.freq), ri)[:, :, ch.lo:ch.hi])
                t = Ts[:, ri][:, :, ch.lo:ch.hi].float()
                wgt = band_weights(ri, cols, ch.lo)[None].expand_as(y)
                loss = loss + (F.smooth_l1_loss(y, t, reduction='none', beta=0.5) * wgt).sum() / wgt.sum() / len(pick)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        del T
        Xn = []
        with torch.no_grad():
            for ch, (w, Vv) in zip(trains, eig):
                fs = fs_for(ch.I); Xn.append(fs.recon(Vv, layer.shrink(w, fs.freq)))
        del eig
        coef = None
        if tk < 149:
            A, b = [], []
            for ch, X in zip(trains, Xn):
                y_obs, mu_next = ch.run.dual(tk)
                A.append(torch.stack([ch.D, ch.mt - X[ch.idx]], 1).double())
                b.append(torch.from_numpy(y_obs / mu_next).to(V.DEV))
            coef = torch.linalg.lstsq(torch.cat(A), torch.cat(b)[:, None].double()).solution.squeeze(1).float().tolist()
        coefs.append(coef)
        for ch, X in zip(trains, Xn):
            if coef is not None:
                ch.D = coef[0] * ch.D + coef[1] * (ch.mt - X[ch.idx])
            ch.X = X
        del Xn
        tr = float(np.mean([V.mean_m(ch.metrics())[0] for ch in trains]))
        rec = dict(layer=k + 1, target_iter=tk, dual_coef=coef, tau=float(layer.log_tau.detach().exp()),
                   tau_admm=thr(min(tk, 149)), loss_first=float(np.mean(losses[:5])),
                   loss_last=float(np.mean(losses[-5:])), train_near=tr, sec=time.time() - t0, loss_steps=losses)
        hist.append(rec)
        print(json.dumps({x: y for x, y in rec.items() if x != 'loss_steps'}), flush=True)
        torch.save(dict(layers={kk: v.cpu() for kk, v in layers.state_dict().items()}, coefs=coefs, args=vars(a),
                        n_layers=len(layers)), f'{a.out_dir}/model.pt')
    for ch in trains:
        ch.X = None
    return layers.eval(), coefs, hist


def main():
    global WHOLE30
    a = parse()
    WHOLE30 = a.whole30
    V.DEV = torch.device('cpu'); torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    asg = pd.read_csv(a.assign, sep='\t')
    allt = sorted(asg[asg.kind.isin(['celltype', 'pseudobulk'])].tensor.unique())
    sel = lambda s: [x for x in s.split(',') if x] if s else allt  # noqa: E731
    t_start = time.time(); rows = []
    hist = dict(args=vars(a))
    if a.model:
        layers, coefs, K, desc = load_model(a.model)
        hist['model'] = desc; tag = 'transfer'
    else:
        tr = Units(a.admm_dir, sel(a.train_tensors), a.train_chroms.split(','), a.res)
        print(f'train units: {len(tr.dirs)}', flush=True)
        trains = tr.load()
        layers, coefs, hist['layers'] = train(a, trains)
        hist['train_units'] = list(tr.dirs)
        del trains
        tag = 'network'
    val_units = Units(a.admm_dir, sel(a.test_tensors), a.val_chroms.split(','), a.res).load()
    vcurve = evaluate(val_units, layers, coefs, 'val', tag, rows)
    del val_units
    Kstar = int(np.nanargmax(vcurve)) + 1
    if a.model:
        hist['K_star_source'] = K
    hist['K_star'] = Kstar; hist['val_curve'] = vcurve
    print('K* =', Kstar, 'val near curve', np.round(vcurve, 4).tolist(), flush=True)
    test_units = Units(a.admm_dir, sel(a.test_tensors), a.test_chroms.split(','), a.res).load()
    evaluate(test_units, layers, coefs, 'test', tag, rows)
    hist['seconds'] = time.time() - t_start
    df = pd.DataFrame(rows); df.to_csv(f'{a.out_dir}/per_unit.tsv', sep='\t', index=False)
    pick = df[((df.method == tag) & (df.layer == Kstar)) | df.method.str.startswith('admm')]
    if a.model:
        pick = pd.concat([pick, df[(df.method == tag) & (df.layer == hist['K_star_source'])].assign(method=f'{tag}_srcK')])
    s = pick.groupby(['split', 'method'])[COLS + ['seconds', 'admm_seconds']].mean().reset_index()
    s.insert(2, 'n_units', pick.groupby(['split', 'method']).size().values)
    s.to_csv(f'{a.out_dir}/summary.tsv', sep='\t', index=False)
    json.dump(hist, open(f'{a.out_dir}/history.json', 'w'), default=str)
    print(s.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
