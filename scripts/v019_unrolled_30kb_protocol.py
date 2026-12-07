"""v019: score the 30 kb chr21 unrolled network (v004 global_K10_dualfit, folds 0-2, out-of-fold tensors) and ADMM
stopped after 10 / 22 / 25 iterations with EXACTLY the protocol of the 30 kb windowed transformer (v004_train_30kb.py,
run ctx300_pop_W128: attention + pooled input + 300 kb ADMM context): same 128-bin evaluation windows (stride 64), same
cell groups per fold, loss = band-balanced smooth-L1 in slog (w_obs 2), spearman, spearman_unobs, auroc (top 10% O/E),
agree1. The windowed transformer's numbers are read from its history.json (best epoch).

Output: output/v019_30kb_protocol.tsv (one row per method x fold x group)
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
from lrtc_dataset_utils import LRTCRun  # noqa: E402
from lrtc_model import slog  # noqa: E402
from train_lrtc_model import loss_fn  # noqa: E402
from train_single_tensor import mean_metrics  # noqa: E402
from v004_train_30kb import cell_metrics  # noqa: E402

E = os.environ.get('TFL_EXT', 'data')
HI = f'{E}/pipeline3/LRTC_high_res_contact_maps'
torch.set_num_threads(2)
run = LRTCRun(f'{HI}/high_resolution_instrumented')
M, _ = run.observed()
Mt = torch.from_numpy(M).transpose(1, 2); om = Mt != 0
final = slog(torch.from_numpy(np.asarray(np.load(f'{HI}/high_resolution.npy'), dtype=np.float32)))
W = 128
rows = []
admm = {f'admm_{t + 1}it': slog(torch.where(om, Mt, torch.from_numpy(run.X(t)))) for t in (9, 21, 24)}
for f in (0, 1, 2):
    h = json.load(open(f'{E}/v004_nn30kb/ctx300_pop_W128/fold{f}/history.json'))
    info = h['info']; starts = info['eval_windows'] if isinstance(info['eval_windows'], list) else info['eval_windows']['eval']
    groups = [('train', info['train_cells']), ('val', info['val_cells']), ('stop', info['stop_cells'])]
    e = h['epochs'][h['best_epoch'] - 1]
    for g in ('train', 'val'):
        rows.append(['windowed_transformer', f, g] + [e[g].get(k, np.nan) for k in ('loss', 'spearman', 'spearman_unobs', 'auroc', 'agree1')])
    pred = slog(torch.from_numpy(np.load(f'{E}/v004_nn30kb/global_K10_dualfit/fold{f}/v004_global_pred_tensor.npy')))
    for name, Y in [('unrolled_10_layers', pred)] + list(admm.items()):
        acc = {g: dict(loss=[], rows=[]) for g, _ in groups}
        for st in starts:
            sl = slice(st, st + W)
            y, t, o = Y[:, sl, sl], final[:, sl, sl], om[:, sl, sl]
            for g, cells in groups:
                acc[g]['loss'].append(float(loss_fn(y[cells], t[cells], o[cells], 2.0)))
                acc[g]['rows'] += [cell_metrics(y[c].numpy(), t[c].numpy(), (~o[c]).numpy()) for c in cells]
        for g in ('train', 'val'):
            m = mean_metrics(acc[g]['rows'])
            rows.append([name, f, g, float(np.mean(acc[g]['loss']))] + [m[k] for k in ('spearman', 'spearman_unobs', 'auroc', 'agree1')])
        print(rows[-1], flush=True)
    del pred
with open(os.path.join(ROOT, 'output', 'v019_30kb_protocol.tsv'), 'w') as fh:
    fh.write('# 30 kb chr21, cells split, folds 0-2; protocol of v004_train_30kb.py (128-bin windows, stride 64); '
             'windowed_transformer = ctx300_pop_W128 best epoch; unrolled = v004 global_K10_dualfit out-of-fold tensor\n')
    fh.write('method\tfold\tgroup\tloss\tspearman\tspearman_unobs\tauroc\tagree1\n')
    for r in rows:
        fh.write('\t'.join(str(x) if not isinstance(x, float) else f'{x:.4f}' for x in r) + '\n')
