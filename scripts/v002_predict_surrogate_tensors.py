"""v002: full-chromosome out-of-fold tensors from the best LRTC surrogate networks (K562 chr21, 300 kb).

Each cell is predicted by the cross-validation fold in which it was a validation cell, so no
prediction comes from a model that was trained on that cell's completed map. The network works on
96-bin windows; windows at every start (stride 1) over the data range are averaged in signed-log
space. Pairs that no window covers (|i - j| >= 96 bins, or outside the data range) are NaN.

Writes, for each model, into <out_root>/<tag>/:
  v002_pred_tensor.npy           (I, N, N) predicted IF, NaN where not covered
  low_res_contact_maps_FLAMINGO/IF_Cell_k.txt.gz, PD_Cell_k.txt.gz   (Extract_matrix_from_LRTC rule:
                                 IF < 1 -> NaN, PD = IF^-0.25; Cell_k = tensor slice k-1)
and the same for the ADMM tensor with the identical coverage mask (tag admm_masked), as a control.
Also writes output/v002_surrogate_tensor_accuracy.tsv (per-cell agreement with the ADMM tensor).

Usage: python v002_predict_surrogate_tensors.py
"""
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = _REPO
sys.path.insert(0, f'{ROOT}/src')
from lrtc_model import LRTCSurrogate, slog, sexp  # noqa: E402
from lrtc_dataset_utils import LRTCRun  # noqa: E402

EXT = os.environ.get('TFL_EXT', 'data')
L = f'{EXT}/pipeline3/LRTC_low_res_contact_maps'
INST = f'{L}/low_resolution_instrumented'
OUT_ROOT = f'{EXT}/v002_nn_flamingo'
MODELS = {  # tag -> sweep dir (best architecture of each input group, single_tensor_es/best/best_summary.csv)
    'nn_raw_dna_pop': f'{EXT}/single_tensor_es/dna_pop_input/d64_h4_L4',
    'nn_x10_conv5_pop': f'{EXT}/single_tensor_es/start10/conv5_pop_input/d64_h4_L4',
}
RES = 300000
torch.set_num_threads(2)

s = np.load(f'{INST}/input_sparse.npz')
I, N, _ = (int(x) for x in s['shape'])
M = np.zeros((I, N, N), np.float32); M[tuple(s['idx'].T)] = s['val']
Mt = torch.from_numpy(M); om_all = Mt.transpose(1, 2) != 0          # as in train_single_tensor.crop
pop_all = slog(Mt.mean(0, keepdim=True))
dna_all = torch.from_numpy(np.load(f'{EXT}/genome/hg19/chr21_300kb_dna.npy').astype(np.float32))
start_all = slog(torch.from_numpy(LRTCRun(INST).X(10)))
X = np.real(np.load(f'{L}/low_resolution.npy'))


def write_flamingo(T, d):
    os.makedirs(d, exist_ok=True)
    for c in range(I):
        IF = T[c].astype(np.float64).copy(); IF[~(IF >= 1)] = np.nan
        np.savetxt(f'{d}/IF_Cell_{c + 1}.txt.gz', IF)
        np.savetxt(f'{d}/PD_Cell_{c + 1}.txt.gz', IF ** -0.25)


cover = None
rows = []
for tag, sweep in MODELS.items():
    pred = np.full((I, N, N), np.nan, np.float32)
    for f in range(5):
        fd = f'{sweep}/fold{f}'
        h = json.load(open(f'{fd}/history.json'))
        a, info = h['args'], h['info']
        ck = torch.load(f'{fd}/best.pt', weights_only=False, map_location='cpu')
        model = LRTCSurrogate(**ck['model_cfg']); model.load_state_dict(ck['model']); model.eval()
        lo, hi = info['data_bins']; W = info['window']
        acc = torch.zeros(I, N, N); cnt = torch.zeros(N, N)
        with torch.no_grad():
            for st in range(lo, hi - W + 1):
                sl = slice(st, st + W)
                y = model.decode(Mt[:, sl, sl].contiguous(), om_all[:, sl, sl].contiguous(), RES, a['mode'],
                                 pop_all[:, sl, sl].contiguous() if a['pop'] != 'none' else None,
                                 dna_all[sl] if a['dna'] else None,
                                 start_all[:, sl, sl].contiguous() if a['start_iter'] >= 0 else None)
                acc[:, sl, sl] += y; cnt[sl, sl] += 1
        cov = (cnt > 0).numpy()
        cover = cov if cover is None else cover
        assert np.array_equal(cover, cov)
        y = sexp(acc / cnt.clamp(min=1)).numpy()
        for c in info['val_cells']:
            pred[c][cov] = y[c][cov]
        print(tag, 'fold', f, 'val cells', info['val_cells'], 'best epoch', h['best_epoch'], flush=True)
    assert not np.isnan(pred[:, cover]).any()
    d = f'{OUT_ROOT}/{tag}'; os.makedirs(d, exist_ok=True)
    np.save(f'{d}/v002_pred_tensor.npy', pred)
    write_flamingo(pred, f'{d}/low_res_contact_maps_FLAMINGO')
    iu = np.triu_indices(N, 1); m = cover[iu]
    for c in range(I):
        p, t = pred[c][iu][m], X[c][iu][m]
        rows.append([tag, f'Cell_{c + 1}', spearmanr(slog(torch.tensor(p)), slog(torch.tensor(t)))[0],
                     np.mean((p >= 1) == (t >= 1)), 100 * np.mean(p >= 1), 100 * np.mean(t >= 1)])

Xm = np.where(cover[None], X, np.nan).astype(np.float32)
d = f'{OUT_ROOT}/admm_masked'; os.makedirs(d, exist_ok=True)
np.save(f'{d}/v002_pred_tensor.npy', Xm)
write_flamingo(Xm, f'{d}/low_res_contact_maps_FLAMINGO')
np.save(f'{OUT_ROOT}/v002_coverage_mask.npy', cover)
lost = (X[:, ~cover] >= 1).sum() / (X >= 1).sum()
with open(f'{ROOT}/output/v002_surrogate_tensor_accuracy.tsv', 'w') as fh:
    fh.write(f'# covered pairs: {cover.mean():.4f} of the {N}x{N} map; ADMM entries >= 1 outside coverage: '
             f'{100 * lost:.2f}% of all ADMM entries >= 1\n')
    fh.write('model\tflamingo_cell\tspearman_slog_vs_admm\tagreement_IF>=1\tpct_IF>=1_pred\tpct_IF>=1_admm\n')
    for r in rows:
        fh.write('\t'.join([r[0], r[1]] + [f'{v:.4f}' for v in r[2:]]) + '\n')
for tag in MODELS:
    rr = [r for r in rows if r[0] == tag]
    print(tag, 'mean spearman', np.mean([r[2] for r in rr]), 'agreement', np.mean([r[3] for r in rr]))
print('coverage', cover.mean(), 'ADMM >=1 lost outside coverage %', 100 * lost)
