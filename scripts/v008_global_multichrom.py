"""v008: global unrolled t-SVT network (method of v004_global_unrolled.py) trained on several chromosomes, with a
chromosome-level train / val / test split (30 kb K562, 19 cells).

  train = chr17 + chr18 + chr19 + chr21 (chr17 if its final tensor exists), all cells. Layer k targets ADMM iterate X_{t_k} (chr21: pipeline snapshots; chr17-19:
          scripts/v006_admm_lean.py float32 run of 51 iterations with snapshots and duals); last target = the
          chromosome's final 150-iteration ADMM tensor. Loss = mean over training chromosomes of the band-balanced
          slog smooth-L1 over random rows. Dual coefficients (a_k, c_k): least squares to the ADMM dual Y/mu at t_k,
          pooled over the training chromosomes' observed entries.
  val   = chr20 (final ADMM tensor only). Forward pass after every layer; chooses the number of layers K*.
  test  = chr22 (final ADMM tensor), touched only after training: forward with all layers, reported at K*.
          Baseline: ADMM stopped after the same number of eigendecomposition rounds (v006 lean run, 22 iterations).
Metrics per cell vs the chromosome's final ADMM tensor: slog Spearman over unobserved pairs (|i-j| < 128 sample
'near', all-pairs sample 'all'), agree1 = agreement of X >= 1 over the all-pairs sample. No clamping.
Only X is dense; the input and the scaled dual live on omega.
Writes <out_dir>/model.pt, history.json; output/v008_multichrom_{summary,per_cell,per_layer}.tsv and _per_layer.png.
Cluster (v009): --device cuda; data root TFL_EXT (default the external drive), tables to TFL_OUT (default output/);
--admm_dir DIR takes the --admm_chroms chromosomes' (default chr17-chr19) targets, duals and final tensor from
DIR/<chrom>_30kb (v006 150-iteration runs
with --snap_iters and --save_dual; final = that run's last snapshot).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts')
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import slog  # noqa: E402
from v004_global_unrolled import Faithful, Layer, HI, band_weights  # noqa: E402
from v006_admm_lean import build_input  # noqa: E402

E = os.environ.get('TFL_EXT', 'data')
HI = f'{E}/pipeline3/LRTC_high_res_contact_maps'   # chr21 pipeline run (overrides v004's hard-coded path)
DEV = torch.device('cpu')                          # set from --device in main()
ONE = math.log1p(1.0)
OUT = os.environ.get('TFL_OUT', f'{ROOT}/output')
SRC = {   # chrom -> (instrumented dir with snapshots/duals or None, final tensor)
    'chr21': (f'{HI}/high_resolution_instrumented', f'{HI}/high_resolution.npy'),
    'chr17': (f'{E}/v006_admm_lean_iter51/chr17_30kb/high_resolution_instrumented', f'{E}/high_resolution_chr17.npy'),
    'chr18': (f'{E}/v006_admm_lean_iter51/chr18_30kb/high_resolution_instrumented', f'{E}/high_resolution_chr18.npy'),
    'chr19': (f'{E}/v006_admm_lean_iter51/chr19_30kb/high_resolution_instrumented', f'{E}/high_resolution_chr19.npy'),
    'chr20': (f'{E}/v006_admm_lean_iter51/chr20_30kb/high_resolution_instrumented'
              if os.path.exists(f'{E}/v006_admm_lean_iter51/chr20_30kb/high_resolution_instrumented/final_dual.npz') else None,
              f'{E}/high_resolution_chr20.npy'),   # v012: trainable once its 51-iteration lean run exists
    'chr22': (f'{E}/v006_admm_lean_iter22/chr22_30kb/high_resolution_instrumented', f'{E}/high_resolution_chr22.npy'),
}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='chr18,chr19,chr21')
    p.add_argument('--val', default='chr20')
    p.add_argument('--test', default='chr22')
    p.add_argument('--out_dir', default=f'{E}/v008_multichrom')
    p.add_argument('--targets', default='2,5,10,14,19,25,32,40,50,149')
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.03)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', default='cpu', help='cpu or cuda')
    p.add_argument('--admm_dir', default='', help='dir with <chrom>_30kb v006 150-iteration runs')
    p.add_argument('--admm_chroms', default='chr17,chr18,chr19', help='chromosomes taken from --admm_dir')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--val_every', type=int, default=5, help='validation loss every this many steps (v012)')
    return p.parse_args()


class Chrom:
    """One chromosome: dense X, input and scaled dual on omega, fixed evaluation pairs of the final tensor."""

    def __init__(self, name):
        self.name = name
        inst, final = SRC[name]
        self.run = LRTCRun(inst) if inst else None
        if self.run is not None:
            idx = [torch.from_numpy(np.asarray(x, np.int64)).to(DEV) for x in self.run.idx]
            mt = torch.from_numpy(self.run.val.astype(np.float32)).to(DEV)
            self.I, self.N = self.run.I, self.run.N
        else:
            M, _ = build_input(name)
            om = np.transpose(M != 0, (0, 2, 1)); nz = np.nonzero(om)
            idx = [torch.from_numpy(x.astype(np.int64)).to(DEV) for x in nz]
            mt = torch.from_numpy(M.transpose(0, 2, 1)[nz].astype(np.float32)).to(DEV)
            self.I, self.N = M.shape[0], M.shape[1]
            del M
        self.idx, self.mt = tuple(idx), mt
        self.D = torch.zeros_like(mt)
        self.X = torch.zeros(self.I, self.N, self.N, device=DEV)
        om = np.zeros((self.I, self.N, self.N), bool); om[tuple(x.cpu().numpy() for x in idx)] = True
        occ = np.nonzero(om.any(axis=(0, 1)))[0]; self.lo, self.hi = int(occ.min()), int(occ.max()) + 1
        r = np.random.default_rng(1)
        ei = r.integers(self.lo, self.hi, 300000); ej = ei + r.integers(1, 128, 300000); k = ej < self.hi
        ai = r.integers(self.lo, self.hi, 300000); aj = r.integers(self.lo, self.hi, 300000); k2 = ai < aj
        self.pairs = {'near': (ei[k], ej[k]), 'all': (ai[k2], aj[k2])}
        self.tpairs = {s: tuple(torch.from_numpy(x).to(DEV) for x in pr) for s, pr in self.pairs.items()}
        fin = load_final(name)
        assert fin.shape == (self.I, self.N, self.N), (name, fin.shape)
        self.fin = {s: slog(torch.from_numpy(np.stack([np.asarray(fin[c])[pr] for c in range(self.I)]).astype(np.float32))).numpy()
                    for s, pr in self.pairs.items()}
        self.unobs = {s: ~om[:, pr[0], pr[1]] for s, pr in self.pairs.items()}
        self.n_obs = om.sum(axis=(1, 2)).tolist()
        del om
        print(f'{name}: N={self.N}, data bins {self.lo}-{self.hi}, observed {int(sum(self.n_obs))}', flush=True)

    def P(self):
        P = self.X.clone(); P[self.idx] = self.mt + self.D
        return P

    def metrics(self, X=None):
        """per-cell [near, all, agree1, auroc_near, auroc_all] of X (default: current state).
        AUROC: positive = final ADMM >= 1 on unobserved pairs, score = X."""
        X = self.X if X is None else X
        out = []
        for c in range(self.I):
            row = []
            for s in ('near', 'all'):
                pr = self.tpairs[s]; u = self.unobs[s][c]
                row.append(float(spearmanr(slog(X[c][pr]).cpu().numpy()[u], self.fin[s][c][u])[0]))
            q = slog(X[c][self.tpairs['all']]).cpu().numpy()
            row.append(float(np.mean((q >= ONE) == (self.fin['all'][c] >= ONE))))
            for s in ('near', 'all'):
                u = self.unobs[s][c]
                q = slog(X[c][self.tpairs[s]]).cpu().numpy()[u]
                row.append(auroc(q, self.fin[s][c][u] >= ONE))
            out.append(row)
        return out


def auroc(score, label):
    """Mann-Whitney AUROC; nan if one class is missing."""
    n1 = int(label.sum()); n0 = label.size - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load_final(name):
    """Final ADMM tensor (I, N, N): a dense .npy, or 'run:last' = the last snapshot of the chromosome's own run."""
    inst, final = SRC[name]
    if final == 'run:last':
        n = int(np.load(os.path.join(inst, 'final_dual.npz'))['n_iter'])
        return LRTCRun(inst).X(n - 1)
    return np.load(final, mmap_mode='r')


class FaithfulDev(Faithful):
    """v004 Faithful with its index tensors on DEV and a device-aware reconstruction (same arithmetic)."""

    def __init__(self, I):
        super().__init__(I)
        self.idx, self.freq = self.idx.to(DEV), self.freq.to(DEV)

    def recon(self, V, d, rows=None):
        Vr = V if rows is None else V[:, rows]
        Xs = (Vr * d.to(V.dtype).unsqueeze(-2)) @ V.conj().transpose(-1, -2)
        Xf = torch.zeros((self.I,) + Xs.shape[1:], dtype=Xs.dtype, device=Xs.device)
        Xf = Xf.index_copy(0, self.idx, Xs)
        if self.part:
            pk = torch.tensor([k for k, _ in self.part], device=Xs.device)
            pp = torch.tensor([p for _, p in self.part], device=Xs.device)
            Xf = Xf.index_copy(0, pp, Xs[pk].conj())
        return torch.fft.ifft(Xf, dim=0).real


def mean_m(rows):
    return np.nanmean(np.array(rows, float), 0).tolist()


def step_forward(ch, fs, layer, coef):
    w, V = fs.eig(ch.P())
    with torch.no_grad():
        Xn = fs.recon(V, layer.shrink(w, fs.freq))
    del V, w
    if coef is not None:
        ch.D = coef[0] * ch.D + coef[1] * (ch.mt - Xn[ch.idx])
    ch.X = Xn


def main():
    global DEV
    a = parse()
    DEV = torch.device(a.device)
    if a.admm_dir:
        for c in a.admm_chroms.split(','):
            SRC[c] = (f'{a.admm_dir}/{c}_30kb/high_resolution_instrumented', 'run:last')
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    targets = [int(t) for t in a.targets.split(',')]
    trains = [Chrom(c) for c in a.train.split(',')]
    val = Chrom(a.val)
    I = trains[0].I
    fs = FaithfulDev(I)
    _m = trains[0].run.meta                            # mu_0 rho^t: the same schedule for every chromosome (closed form; partial runs lack late duals)
    thr = lambda t: 1.0 / min(_m["mu"] * _m["rho"] ** t, _m.get("max_mu", 1e10))
    hist = dict(args=vars(a), split=dict(train=a.train, val=a.val, test=a.test), layers=[])
    layers = nn.ModuleList(); coefs = []
    t_all = time.time()
    for k, tk in enumerate(targets):
        t0 = time.time()
        eig = []
        for ch in trains:                                  # memory: X is not needed again until replaced
            eig.append(fs.eig(ch.P())); ch.X = None
        # v020: a snapshot stored as float16 slog (scripts/v020_snapshots_to_slog16.py) is the target itself, bit-identical
        T = [torch.from_numpy(ch.run.slog16(tk)).to(DEV) if tk < 149 and ch.run.has_slog16(tk)
             else slog(torch.from_numpy(np.asarray(load_final(ch.name)[:], np.float32)) if tk >= 149
                       else torch.from_numpy(ch.run.X(tk))).half().to(DEV) for ch in trains]
        layer = Layer(thr(min(tk, 149)), a.hidden, True).to(DEV); layers.append(layer)
        opt = torch.optim.Adam(layer.parameters(), lr=a.lr)
        losses, vlosses = [], []
        # v012: validation loss on fixed rows of the val chromosome against its own ADMM iterate t_k (same loss as training)
        vw, vV = fs.eig(val.P())
        vT = None
        if val.run is not None or tk >= 149:
            vri = torch.from_numpy(np.sort(np.random.default_rng(100 + k).choice(np.arange(val.lo, val.hi),
                                                                                 min(a.rows, val.hi - val.lo), replace=False))).to(DEV)
            full = (np.asarray(load_final(val.name)[:], np.float32) if tk >= 149 else val.run.X(tk))
            vT = slog(torch.from_numpy(np.ascontiguousarray(full[:, vri.cpu().numpy()][:, :, val.lo:val.hi]))).to(DEV); del full
            vcols = torch.arange(val.lo, val.hi, device=DEV)
            vwgt = band_weights(vri, vcols, val.lo)[None].expand_as(vT)

        def val_loss():
            with torch.no_grad():
                y = slog(fs.recon(vV, layer.shrink(vw, fs.freq), vri)[:, :, val.lo:val.hi])
                return float((F.smooth_l1_loss(y, vT, reduction='none', beta=0.5) * vwgt).sum() / vwgt.sum())
        if vT is not None:
            vlosses.append((0, val_loss()))
        for s in range(a.steps):
            loss = 0.0
            for ch, (w, V), Ts in zip(trains, eig, T):
                ri = torch.from_numpy(np.sort(rng.choice(np.arange(ch.lo, ch.hi), a.rows, replace=False))).to(DEV)
                cols = torch.arange(ch.lo, ch.hi, device=DEV)
                y = slog(fs.recon(V, layer.shrink(w, fs.freq), ri)[:, :, ch.lo:ch.hi])
                t = Ts[:, ri][:, :, ch.lo:ch.hi].float()
                wgt = band_weights(ri, cols, ch.lo)[None].expand_as(y)
                loss = loss + (F.smooth_l1_loss(y, t, reduction='none', beta=0.5) * wgt).sum() / wgt.sum() / len(trains)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
            if vT is not None and ((s + 1) % a.val_every == 0 or s + 1 == a.steps):
                vlosses.append((s + 1, val_loss()))
        del T, vT
        Xn = []
        with torch.no_grad():
            while eig:
                w, V = eig.pop(0)
                Xn.append(fs.recon(V, layer.shrink(w, fs.freq))); del w, V
        coef = None
        if tk < 149:
            A, b = [], []
            for ch, X in zip(trains, Xn):
                y_obs, mu_next = ch.run.dual(tk)
                A.append(torch.stack([ch.D, ch.mt - X[ch.idx]], 1).double())
                b.append(torch.from_numpy(y_obs / mu_next).to(DEV))
            coef = torch.linalg.lstsq(torch.cat(A), torch.cat(b)[:, None].double()).solution.squeeze(1).float().tolist()
        coefs.append(coef)
        for ch, X in zip(trains, Xn):
            if coef is not None:
                ch.D = coef[0] * ch.D + coef[1] * (ch.mt - X[ch.idx])
            ch.X = X
        del Xn
        t_train = time.time() - t0
        with torch.no_grad():                              # val forward with the eigendecomposition computed above
            vX = fs.recon(vV, layer.shrink(vw, fs.freq))
        del vV, vw
        if coef is not None:
            val.D = coef[0] * val.D + coef[1] * (val.mt - vX[val.idx])
        val.X = vX; del vX
        rec = dict(layer=k + 1, target_iter=tk, dual_coef=coef, tau=float(layer.log_tau.detach().exp()),
                   tau_admm=thr(min(tk, 149)), loss_first=float(np.mean(losses[:5])), loss_last=float(np.mean(losses[-5:])),
                   sec_train=t_train, sec_layer=time.time() - t0, per_cell={},
                   loss_steps=[float(x) for x in losses], val_loss_steps=vlosses)
        for ch, sp in [(c, 'train') for c in trains] + [(val, 'val')]:
            rec['per_cell'][ch.name] = ch.metrics()
            rec[f'{sp}_{ch.name}'] = mean_m(rec['per_cell'][ch.name])
        hist['layers'].append(rec)
        print(json.dumps({x: y for x, y in rec.items() if x not in ('per_cell', 'loss_steps', 'val_loss_steps')}), flush=True)
        torch.save(dict(layers={k: v.cpu() for k, v in layers.state_dict().items()}, coefs=coefs, args=vars(a), n_layers=len(layers)),
                   f'{a.out_dir}/model.pt')
        json.dump(hist, open(f'{a.out_dir}/history.json', 'w'))
    vcurve = [L[f'val_{val.name}'][0] for L in hist['layers']]
    Kstar = int(np.argmax(vcurve)) + 1
    hist['K_star'] = Kstar; hist['seconds_train'] = time.time() - t_all
    print('K* =', Kstar, 'val curve', np.round(vcurve, 4).tolist(), flush=True)
    del trains, val

    # ---- test: touched only now
    test = Chrom(a.test)
    secs = []
    for k, layer in enumerate(layers):
        t0 = time.time(); step_forward(test, fs, layer, coefs[k]); secs.append(time.time() - t0)
        pc = test.metrics(); hist['layers'][k]['per_cell'][test.name] = pc
        hist['layers'][k][f'test_{test.name}'] = mean_m(pc)
        print('test layer', k + 1, np.round(mean_m(pc), 4).tolist(), f'{secs[-1]:.0f}s', flush=True)
    hist['test_seconds_per_layer'] = secs
    admm = {}
    for t in range(0, 22):
        if test.run is not None and test.run.has_snapshot(t):
            admm[t + 1] = test.metrics(torch.from_numpy(test.run.X(t)).to(DEV))
    hist['admm_test'] = {str(e): mean_m(v) for e, v in admm.items()}
    json.dump(hist, open(f'{a.out_dir}/history.json', 'w'))

    # ---- tables and plot
    names = {'train': a.train.split(','), 'val': [a.val], 'test': [a.test]}
    LK = hist['layers'][Kstar - 1]
    with open(f'{OUT}/v008_multichrom_per_cell.tsv', 'w') as fh:
        fh.write('method\tchrom\tsplit\tcell\tn_obs\tspearman_unobs_near\tspearman_unobs_all\tagree1\tauroc_near\tauroc_all\n')
        for sp, chs in names.items():
            for chn in chs:
                for c, m in enumerate(LK['per_cell'][chn]):
                    fh.write(f'network_K{Kstar}\t{chn}\t{sp}\t{c}\t\t' + '\t'.join(f'{x:.4f}' for x in m) + '\n')
        for e in (10, 22):
            if e in admm:
                for c, m in enumerate(admm[e]):
                    fh.write(f'admm_{e}eig\t{a.test}\ttest\t{c}\t\t' + '\t'.join(f'{x:.4f}' for x in m) + '\n')
    with open(f'{OUT}/v008_multichrom_summary.tsv', 'w') as fh:
        fh.write(f'# global network trained on {a.train} (all cells), K* = {Kstar} of {len(layers)} layers chosen on {a.val}; '
                 f'test {a.test}; mean over cells (cells with no unobserved pairs ignored); vs each chromosome\'s final ADMM\n')
        fh.write(f'# test inference seconds per layer ({a.threads} threads, shared machine): {np.round(secs, 0).tolist()}\n')
        fh.write('method\tsplit\tchrom\tspearman_unobs_near\tspearman_unobs_all\tagree1\tauroc_near\tauroc_all\n')
        for sp, chs in names.items():
            for chn in chs:
                fh.write(f'network_K{Kstar}\t{sp}\t{chn}\t' + '\t'.join(f'{x:.4f}' for x in LK[f'{sp}_{chn}']) + '\n')
        for e in (10, 22):
            if e in admm:
                fh.write(f'admm_{e}eig\ttest\t{a.test}\t' + '\t'.join(f'{x:.4f}' for x in mean_m(admm[e])) + '\n')
    with open(f'{OUT}/v008_multichrom_per_layer.tsv', 'w') as fh:
        fh.write('method\tsplit\tchrom\teigendecompositions\tspearman_unobs_near\tspearman_unobs_all\tagree1\tauroc_near\tauroc_all\n')
        for L in hist['layers']:
            for sp, chs in names.items():
                for chn in chs:
                    fh.write(f'network\t{sp}\t{chn}\t{L["layer"]}\t' + '\t'.join(f'{x:.4f}' for x in L[f'{sp}_{chn}']) + '\n')
        for e, v in sorted(admm.items()):
            fh.write(f'admm\ttest\t{a.test}\t{e}\t' + '\t'.join(f'{x:.4f}' for x in mean_m(v)) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    BLUE, AQUA, ORANGE, INK, INK2 = '#257de0', '#1baf9c', '#f47230', '#191919', '#666666'
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ks = [L['layer'] for L in hist['layers']]
    tr_mean = [np.mean([L[f'train_{c}'][0] for c in names['train']]) for L in hist['layers']]
    ax.plot(ks, tr_mean, color=BLUE, lw=2, marker='o', ms=4, label=f'network, train ({" + ".join(names["train"])})')
    ax.plot(ks, [L[f'val_{a.val}'][0] for L in hist['layers']], color=AQUA, lw=2, marker='o', ms=4,
            label=f'network, val ({a.val})')
    ax.plot(ks, [L[f'test_{a.test}'][0] for L in hist['layers']], color=BLUE, ls='--', lw=2, marker='o', ms=4,
            label=f'network, test ({a.test})')
    if admm:
        es = sorted(admm); ax.plot(es, [mean_m(admm[e])[0] for e in es], color=ORANGE, ls='--', lw=2, marker='o', ms=4,
                                   label=f'ADMM stopped early, {a.test}')
    ax.axvline(Kstar, color='#c8c8c8', lw=1); ax.text(Kstar + 0.2, 0.32, f'K* = {Kstar} (val)', color=INK2, fontsize=8)
    ax.set_xlabel('eigendecomposition rounds (network layers or ADMM iterations)', color=INK2)
    ax.set_ylabel('Spearman vs final ADMM (slog, unobserved, |i−j|<128)', color=INK2, fontsize=8)
    ax.set_title(f'Global network: train {"+".join(names["train"])}, val {a.val}, test {a.test} (30 kb K562)',
                 color=INK, fontsize=10, loc='left')
    ax.set_ylim(0.3, 1.0); ax.grid(color='#e6e6e6', lw=0.6); [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(colors=INK2, labelsize=8); ax.legend(frameon=False, fontsize=7, loc='lower right')
    fig.tight_layout(); fig.savefig(f'{OUT}/v008_multichrom_per_layer.png'); plt.close(fig)
    print(open(f'{OUT}/v008_multichrom_summary.tsv').read(), flush=True)


if __name__ == '__main__':
    main()
