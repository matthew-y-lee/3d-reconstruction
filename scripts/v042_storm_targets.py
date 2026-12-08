"""v042: STORM training targets for the network fine-tune (v042_storm_finetune.py).

For each snHi-C structure cell with a matched STORM set under the paper protocol (v042_storm_chr21.py, variant
'paper': its 20 QC imaged cells), the target is the median pairwise distance over those 20 imaged cells for the 65
segments of chr21:28-30 Mb hg38 = 30 kb bins 979-1043 (hg19). Folds: the 9 matched cells in 3 folds of 3
(round-robin over the cells sorted by region contacts, so every fold has well- and poorly-covered cells).
Writes $E/v042_storm_chr21/storm_targets.npz: cells, folds, reg_lo, ns, dmed (n_cells, 65*64/2, upper-triangle order).
    python v042_storm_targets.py
"""
import os
import numpy as np
from scipy.spatial.distance import pdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.environ.get("TFL_EXT", "data")
NS = 65
Z = np.load(f'{ROOT}/output/v042_storm_chr21.npz')
cells = sorted(int(k.split('_')[-1]) for k in Z.files if k.startswith('match_paper_') and not k.startswith('match_paper_obs'))
storm = {}
for l in open(f'{EXT}/v005_benchmarks/K562_chr21-28-30Mb.csv'):
    f = l.strip().split(',')
    if len(f) != 5 or not f[0].isdigit():
        continue
    storm.setdefault(int(f[0]), {})[int(f[1])] = [float(x) for x in f[2:]]
Sx = np.array([[storm[k].get(s, [np.nan] * 3) for s in range(1, NS + 1)] for k in sorted(storm)])
Sx = Sx[np.isnan(Sx[:, :, 0]).mean(1) <= 0.5]                      # same QC and order as v042_storm_chr21.py
SD = np.array([pdist(x) for x in Sx])
dmed = np.array([np.nanmedian(SD[Z[f'match_paper_{c}']], axis=0) for c in cells])
contacts = Z['raw_in'].sum(1)
order = sorted(cells, key=lambda c: -contacts[c - 1])
folds = np.array([order.index(c) % 3 for c in cells])
np.savez(f'{EXT}/v042_storm_chr21/storm_targets.npz', cells=np.array(cells), folds=folds, reg_lo=979, ns=NS, dmed=dmed)
for k in range(3):
    print('fold', k, 'test cells', [c for c, f in zip(cells, folds) if f == k])
print('targets', dmed.shape, 'nan', int(np.isnan(dmed).sum()))
