"""v034: does the K562 global unrolled network (v008 architecture) stand in for ADMM on the mouse R6 tensors, and does
fine-tuning on R6 make it better?

Data: the v027 ADMM runs, out/v027_r6_admm/<tensor>/<chrom>_<R>kb[_crop<lo>-<hi>]/high_resolution_instrumented/
(LRTCRun format: input_sparse.npz, final X = last snapshot, final_dual.npz). The 7 cell-type tensors and the class
pseudobulk also keep the layer-target iterates (snapshots 2,5,10,14,19,25,32,40,50; also 9, 21 = ADMM stopped after 10 /
22 iterations) and duals; the 42 random controls keep the final X only.

Split (shared with the from-scratch R6 network, so the two compare like for like):
  chromosomes  train chr1-chr15, val chr16-chr17 (early stopping, layer count K*), test chr18, chr19, chrX
  tensors      fine-tuning uses only the 8 tensors with iterates; the 42 random controls are evaluated, never trained
               on (new groupings of the same pixels, which is how the refinement loop would use the network)
  resolutions  300 kb whole chromosomes and the 30 kb Takei 2021 windows (200 bins), pooled in training, reported apart

Subcommands
  finetune  layer-wise as v008: layer k is initialised from the K562 layer k (threshold + eigenvalue MLP) and trained
            against the R6 ADMM iterate t_k (last layer: final tensor) with v008's band-balanced slog smooth-L1 over random
            rows, minibatches of problems, Adam, early stopping on the val-problem loss; dual coefficients refit by
            least squares to the R6 duals at t_k. K* = layer with the best val near-Spearman vs final ADMM.
            -> <out>/model.pt (v008 format), history.json
  eval      for each model (K562 zero-shot, fine-tuned, any other v008-format model.pt) and each problem: per layer
            v008 metrics vs the final 150-iteration ADMM tensor on unobserved pairs (slog Spearman near |i-j| < 128 and
            all pairs; AUROC of final >= 1); baselines ADMM stopped after 10 and 22 iterations (saved snapshots 9 / 21,
            or rerun with v006 Lean for tensors without them); network and ADMM wall times.
            -> <out>/eval_<label>.tsv (problem x layer), eval_admm_early.tsv, summary printed

    python v034_r6_finetune.py finetune --root out/v027_r6_admm --assign out/v027_r6_admm/assignments.tsv \
        --init out/v009_v008_full/model.pt --out out/v034_r6_finetune
    python v034_r6_finetune.py eval --root ... --assign ... --models k562=out/v009_v008_full/model.pt,\
        ft=out/v034_r6_finetune/model.pt --split test --out out/v034_r6_finetune
"""
import argparse
import copy
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [f'{ROOT}/src', f'{ROOT}/scripts']
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import slog  # noqa: E402
from v004_global_unrolled import Faithful, Layer, band_weights  # noqa: E402

TARGETS = [2, 5, 10, 14, 19, 25, 32, 40, 50, 149]
SPLIT = {'train': [f'chr{k}' for k in range(1, 16)], 'val': ['chr16', 'chr17'], 'test': ['chr18', 'chr19', 'chrX']}
ONE = float(np.log1p(1.0))
MAX_INPUT = 1e8  # observed R6 values are <= ~1e5; anything far above is a transform overflow
PAT = re.compile(r'(chr[0-9XY]+)_(\d+)kb(?:_crop(\d+)-(\d+))?$')  # v006 output folder names


def auroc(score, label):
    n1 = int(label.sum()); n0 = label.size - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def discover(root, assign):
    kind = pd.read_csv(assign, sep='\t').groupby('tensor').kind.first().to_dict()
    rows = []
    for f in sorted(glob.glob(f'{root}/*/*/high_resolution_instrumented/final_dual.npz')):
        inst = os.path.dirname(f); pdir = os.path.dirname(inst)
        m = PAT.match(os.path.basename(pdir))
        if not m:
            continue
        chrom, R = m.group(1), int(m.group(2))
        split = next((s for s, cs in SPLIT.items() if chrom in cs), None)
        tensor = os.path.basename(os.path.dirname(pdir))
        rows.append(dict(problem=f'{tensor}/{os.path.basename(pdir)}', tensor=tensor, kind=kind.get(tensor, '?'),
                         chrom=chrom, res_kb=R, crop=m.group(3) is not None, split=split, inst=inst))
    return pd.DataFrame(rows)


class Problem:
    """One tensor x chromosome (or crop): observed entries, scaled dual, dense X, evaluation pairs of the final ADMM."""

    def __init__(self, row, n_pairs=200000):
        self.name, self.row = row['problem'], row
        self.run = run = LRTCRun(row['inst'])
        self.I, self.N = run.I, run.N
        self.idx = tuple(torch.from_numpy(np.asarray(x, np.int64)) for x in run.idx)
        self.mt = torch.from_numpy(run.val.astype(np.float32))
        z = np.load(f"{row['inst']}/final_dual.npz")
        self.n_iter = int(z['n_iter'])
        om = np.zeros((self.I, self.N, self.N), bool); om[run.idx] = True
        occ = np.nonzero(om.any(axis=(0, 1)))[0]; self.lo, self.hi = int(occ.min()), int(occ.max()) + 1
        r = np.random.default_rng(1)
        ei = r.integers(self.lo, self.hi, n_pairs); ej = ei + r.integers(1, 128, n_pairs); k = ej < self.hi
        ai = r.integers(self.lo, self.hi, n_pairs); aj = r.integers(self.lo, self.hi, n_pairs); k2 = ai < aj
        self.pairs = {'near': (ei[k], ej[k]), 'all': (ai[k2], aj[k2])}
        fin = run.X(self.n_iter - 1)
        self.fin = {s: slog(torch.from_numpy(np.stack([fin[c][pr] for c in range(self.I)]))).numpy()
                    for s, pr in self.pairs.items()}
        self.unobs = {s: ~om[:, pr[0], pr[1]] for s, pr in self.pairs.items()}
        del fin, om
        self.reset()

    def reset(self):
        self.D = torch.zeros_like(self.mt)
        self.X = torch.zeros(self.I, self.N, self.N)

    def P(self):
        P = self.X.clone(); P[self.idx] = self.mt + self.D
        return P

    def target(self, t):
        """slog of ADMM iterate t (0-based); t >= 149 or past convergence -> final tensor. float16."""
        t = self.n_iter - 1 if t >= 149 or t >= self.n_iter - 1 else t
        return slog(torch.from_numpy(self.run.X(t))).half()

    def has_targets(self, ts):
        return all(t >= 149 or t >= self.n_iter - 1 or self.run.has_snapshot(t) for t in ts)

    def metrics(self, X):
        """mean over slices of [near, all, auroc_near, auroc_all] vs final ADMM, unobserved pairs only."""
        out = []
        for c in range(self.I):
            row = []
            for s in ('near', 'all'):
                pr = self.pairs[s]; u = self.unobs[s][c]
                q = slog(X[c][pr]).numpy()[u]; f = self.fin[s][c][u]
                row.append(float(spearmanr(q, f)[0]) if u.sum() > 50 else np.nan)
            for s in ('near', 'all'):
                pr = self.pairs[s]; u = self.unobs[s][c]
                row.append(auroc(slog(X[c][pr]).numpy()[u], self.fin[s][c][u] >= ONE))
            out.append(row)
        return np.nanmean(np.array(out, float), 0).tolist()


def load_model(path):
    m = torch.load(path, map_location='cpu', weights_only=False)
    hidden = m['args']['hidden']
    layers = nn.ModuleList([Layer(1.0, hidden, True) for _ in range(m['n_layers'])])
    layers.load_state_dict(m['layers'])
    K = m.get('K_star')
    if K is None and os.path.exists(os.path.join(os.path.dirname(path), 'history.json')):
        K = json.load(open(os.path.join(os.path.dirname(path), 'history.json'))).get('K_star')
    return layers.eval(), m['coefs'], m, int(K or m['n_layers'])


def forward(p, layers, coefs, K, fs, record=True):
    """Run K layers on problem p from scratch; per-layer metrics if record."""
    p.reset(); res = []; t0 = time.time(); secs = []
    with torch.no_grad():
        for k in range(K):
            w, V = fs.eig(p.P())
            Xn = fs.recon(V, layers[k].shrink(w, fs.freq)); del w, V
            c = coefs[k]
            if c is not None:
                p.D = c[0] * p.D + c[1] * (p.mt - Xn[p.idx])
            p.X = Xn
            secs.append(time.time() - t0)
            if record:
                res.append(p.metrics(p.X))
    return res, secs


def admm_early(p, iters=(10, 22)):
    """Metrics of ADMM stopped after n iterations: saved snapshot n-1 if present, else rerun v006 Lean."""
    out = {}
    need = [n for n in iters if not p.run.has_snapshot(n - 1)]
    if need:
        from v006_admm_lean import Lean
        M = np.zeros((p.I, p.N, p.N), np.float32); M[p.run.idx] = p.run.val
        S = Lean(M, torch.float32); X = S.init_X()
        Yo = torch.zeros(len(S.Mo), dtype=torch.float64); mu = p.run.meta.get('mu', 1e-4); rho = p.run.meta.get('rho', 1.1)
        t0 = time.time()
        for it in range(max(need)):
            X, _, _, _, dY = S.step(X, Yo, mu)
            Yo += mu * dY; mu = min(rho * mu, 1e10)
            if it + 1 in need:
                out[it + 1] = (p.metrics(X), time.time() - t0, 'rerun')
    for n in iters:
        if n not in out:
            out[n] = (p.metrics(torch.from_numpy(p.run.X(n - 1))), np.nan, 'snapshot')
    return out


def cmd_finetune(a, P):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    init, init_coefs, m0, _ = load_model(a.init)
    sel = P[(P.split == 'train') & P.kind.isin(['celltype', 'pseudobulk'])]
    vsel = P[(P.split == 'val') & P.kind.isin(['celltype', 'pseudobulk'])]
    if a.max_problems:
        sel = sel.sample(min(a.max_problems, len(sel)), random_state=0); vsel = vsel.head(max(2, a.max_problems // 4))
    trains = [Problem(r) for _, r in sel.iterrows()]
    trains = [p for p in trains if p.has_targets(TARGETS)]
    vals = [Problem(r) for _, r in vsel.iterrows()]
    print(f'train problems {len(trains)}, val problems {len(vals)}', flush=True)
    fsc = {}
    fs_of = lambda I: fsc.setdefault(I, Faithful(I))
    layers, coefs = nn.ModuleList(), []
    hist = dict(args=vars(a), split=SPLIT, init=a.init, layers=[])
    for k, tk in enumerate(TARGETS):
        t0 = time.time()
        eig = [fs_of(p.I).eig(p.P()) for p in trains]
        veig = [fs_of(p.I).eig(p.P()) for p in vals]
        T = [p.target(tk) for p in trains]; VT = [p.target(tk) for p in vals]
        layer = copy.deepcopy(init[k]) if k < len(init) else Layer(1.0, m0['args']['hidden'], True)
        layer.train(); layers.append(layer)
        opt = torch.optim.Adam(layer.parameters(), lr=a.lr)

        def batch_loss(ps, E, TT, idxs, rows_rng):
            loss = 0.0
            for i in idxs:
                p, (w, V), t_ = ps[i], E[i], TT[i]
                fs = fs_of(p.I)
                nr = min(a.rows, p.hi - p.lo)
                ri = torch.from_numpy(np.sort(rows_rng.choice(np.arange(p.lo, p.hi), nr, replace=False)))
                cols = torch.arange(p.lo, p.hi)
                y = slog(fs.recon(V, layer.shrink(w, fs.freq), ri)[:, :, p.lo:p.hi])
                t = t_[:, ri][:, :, p.lo:p.hi].float()
                wgt = band_weights(ri, cols, p.lo)[None].expand_as(y)
                loss = loss + (F.smooth_l1_loss(y, t, reduction='none', beta=0.5) * wgt).sum() / wgt.sum() / len(idxs)
            return loss

        vr = np.random.default_rng(100 + k)
        def val_loss():
            with torch.no_grad():
                return float(batch_loss(vals, veig, VT, range(len(vals)), np.random.default_rng(100 + k)))
        best = (val_loss(), copy.deepcopy(layer.state_dict()), 0); v0 = best[0]; vl = [(0, v0)]; tl = []
        for s in range(a.steps):
            idxs = rng.choice(len(trains), min(a.batch, len(trains)), replace=False)
            loss = batch_loss(trains, eig, T, idxs, rng)
            opt.zero_grad(); loss.backward(); opt.step(); tl.append(float(loss))
            if (s + 1) % a.val_every == 0 or s + 1 == a.steps:
                v = val_loss(); vl.append((s + 1, v))
                if v < best[0]:
                    best = (v, copy.deepcopy(layer.state_dict()), s + 1)
        layer.load_state_dict(best[1]); layer.eval()
        del T, VT, vr
        coef = None
        Xn = []
        with torch.no_grad():
            for p, (w, V) in zip(trains, eig):
                Xn.append(fs_of(p.I).recon(V, layer.shrink(w, fs_of(p.I).freq)))
            vXn = [fs_of(p.I).recon(V, layer.shrink(w, fs_of(p.I).freq)) for p, (w, V) in zip(vals, veig)]
        del eig, veig
        if tk < 149:
            A, b = [], []
            for p, X in zip(trains, Xn):
                if p.run.has_snapshot(tk) and os.path.exists(f'{p.run.d}/dual/dual_iter{tk:04d}.npz'):
                    y_obs, mu_next = p.run.dual(tk)
                    A.append(torch.stack([p.D, p.mt - X[p.idx]], 1).double()); b.append(torch.from_numpy(y_obs / mu_next))
            coef = (torch.linalg.lstsq(torch.cat(A), torch.cat(b)[:, None].double()).solution.squeeze(1).float().tolist()
                    if A else init_coefs[k])
        coefs.append(coef)
        for ps, XX in ((trains, Xn), (vals, vXn)):
            for p, X in zip(ps, XX):
                if coef is not None:
                    p.D = coef[0] * p.D + coef[1] * (p.mt - X[p.idx])
                p.X = X
        del Xn, vXn
        vm = np.nanmean([p.metrics(p.X) for p in vals], 0).tolist()
        rec = dict(layer=k + 1, target_iter=tk, dual_coef=coef, dual_coef_k562=init_coefs[k] if k < len(init_coefs) else None,
                   tau=float(layer.log_tau.exp()), tau_k562=float(init[k].log_tau.exp()) if k < len(init) else None,
                   val_loss_init=v0, val_loss_best=best[0], best_step=best[2], train_loss_first=float(np.mean(tl[:5])),
                   train_loss_last=float(np.mean(tl[-5:])), val_metrics=vm, sec=time.time() - t0, val_loss_steps=vl)
        hist['layers'].append(rec)
        print(json.dumps({x: y for x, y in rec.items() if x != 'val_loss_steps'}), flush=True)
    Kstar = int(np.nanargmax([L['val_metrics'][0] for L in hist['layers']])) + 1
    hist['K_star'] = Kstar
    os.makedirs(a.out, exist_ok=True)
    torch.save(dict(layers={k: v.cpu() for k, v in layers.state_dict().items()}, coefs=coefs, args=m0['args'] | dict(
        finetune=vars(a)), n_layers=len(layers), K_star=Kstar), f'{a.out}/model.pt')
    json.dump(hist, open(f'{a.out}/history.json', 'w'))
    print('K* =', Kstar, flush=True)


def cmd_eval(a, P):
    sel = P[P.split == a.split] if a.split != 'all' else P
    if a.max_problems:
        sel = sel.groupby('kind').head(max(1, a.max_problems // 4))
    models = dict(x.split('=', 1) for x in a.models.split(','))
    loaded = {lab: load_model(path) for lab, path in models.items()}
    fsc = {}
    rows = {lab: [] for lab in models}; early = []
    for _, r in sel.iterrows():
        p = Problem(r)
        fs = fsc.setdefault(p.I, Faithful(p.I))
        log = pd.read_csv(f"{r['inst']}/iter_log.csv") if os.path.exists(f"{r['inst']}/iter_log.csv") else None
        admm_sec = float(log.seconds.sum()) if log is not None else np.nan
        base = dict(problem=r['problem'], tensor=r['tensor'], kind=r['kind'], chrom=r['chrom'], res_kb=r['res_kb'],
                    split=r['split'], I=p.I, N=p.N, admm_iters=p.n_iter, admm_sec=admm_sec)
        for lab, (layers, coefs, _, K) in loaded.items():
            res, secs = forward(p, layers, coefs, len(layers), fs)
            for k, (mm, sc) in enumerate(zip(res, secs)):
                rows[lab].append(base | dict(layer=k + 1, K_star=K, near=mm[0], all=mm[1], auroc_near=mm[2],
                                             auroc_all=mm[3], net_sec=sc))
        if a.admm_early:
            for n, (mm, sc, how) in admm_early(p).items():
                early.append(base | dict(admm_iters_used=n, near=mm[0], all=mm[1], auroc_near=mm[2], auroc_all=mm[3],
                                         sec=sc, source=how))
        print(r['problem'], {lab: round(rows[lab][-1]['near'], 3) for lab in models}, flush=True)
    os.makedirs(a.out, exist_ok=True)
    for lab in models:
        d = pd.DataFrame(rows[lab]); d.to_csv(f'{a.out}/eval_{lab}_{a.split}.tsv', sep='\t', index=False)
        atK = d[d.layer == d.K_star]
        print(f'\n{lab} at K*={int(atK.K_star.iloc[0])}:')
        atK = atK.assign(chrX=atK.chrom == 'chrX')
        print(atK.groupby(['res_kb', 'chrX', 'kind'])[['near', 'all', 'auroc_near', 'auroc_all', 'net_sec', 'admm_sec']]
              .mean().round(3).to_string())
    if early:
        e = pd.DataFrame(early); e.to_csv(f'{a.out}/eval_admm_early_{a.split}.tsv', sep='\t', index=False)
        print('\nADMM stopped early:')
        e = e.assign(chrX=e.chrom == 'chrX')
        print(e.groupby(['admm_iters_used', 'res_kb', 'chrX', 'kind'])[['near', 'all', 'auroc_near', 'auroc_all']]
              .mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    for name in ('finetune', 'eval'):
        q = sp.add_parser(name)
        q.add_argument('--root', required=True); q.add_argument('--assign', required=True); q.add_argument('--out', required=True)
        q.add_argument('--threads', type=int, default=8); q.add_argument('--max_problems', type=int, default=0)
        q.add_argument('--res', default='', help='only these resolutions in kb, e.g. 300 or 30')
    q = sp.choices['finetune']
    q.add_argument('--init', required=True); q.add_argument('--steps', type=int, default=60)
    q.add_argument('--batch', type=int, default=12); q.add_argument('--rows', type=int, default=128)
    q.add_argument('--lr', type=float, default=0.01); q.add_argument('--val_every', type=int, default=5)
    q.add_argument('--seed', type=int, default=0)
    q = sp.choices['eval']
    q.add_argument('--models', required=True, help='label=model.pt,...'); q.add_argument('--split', default='test')
    q.add_argument('--admm_early', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    P = discover(a.root, a.assign)
    if a.res:
        P = P[P.res_kb.isin([int(x) for x in a.res.split(',')])]
    # inputs the tflamingo linear transform blew up (pseudobulk at 300 kb: the d1[i]*d1[j] term of a 7-slice pooled
    # tensor, exp() overflows float32). ADMM on them is meaningless; excluded from training and evaluation, listed.
    bad = P.inst.map(lambda d: not np.abs(np.load(f'{d}/input_sparse.npz')['val']).max() < MAX_INPUT)
    if bad.any():
        print(f'excluded {int(bad.sum())} problems with input values >= {MAX_INPUT:g}:',
              P[bad].groupby(['tensor', 'res_kb']).size().to_dict(), flush=True)
        P = P[~bad]
    print(f'{len(P)} problems:', P.groupby(['split', 'kind', 'res_kb']).size().to_dict(), flush=True)
    (cmd_finetune if a.cmd == 'finetune' else cmd_eval)(a, P)


if __name__ == '__main__':
    main()
