import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
v = pd.read_csv(sys.argv[1], sep='\t'); p = pd.read_csv(sys.argv[2], sep='\t').set_index('barcode')
for (m, var), d in v.groupby(['modality', 'variant'], sort=False):
    d = d.set_index('barcode'); y = p.loc[d.index, 'major']; ok = y.notna()
    print(f'{m} {var:8s} ARI vs projected major {ari(y[ok], d.cluster[ok]):.3f}  NMI {nmi(y[ok], d.cluster[ok]):.3f}')
fig, ax = plt.subplots(1, 3, figsize=(21, 7))
for a, (col, ttl, d) in zip(ax, [('cluster', 'GAS sct clusters', v[(v.modality == 'gas') & (v.variant == 'sct')].set_index('barcode')),
                                  ('cluster', 'GAD sct clusters', v[(v.modality == 'gad') & (v.variant == 'sct')].set_index('barcode')),
                                  ('major', 'projected major type', p)]):
    labs = d[col].astype(str); u = sorted(labs.unique()); cm = plt.get_cmap('tab20')
    for i, l in enumerate(u):
        s = d[labs == l]; a.scatter(s['col'] if 'col' in s else s.array_col, -(s['row'] if 'row' in s else s.array_row), s=30, marker='s', color=cm(i % 20), label=l)
    a.set_aspect('equal'); a.set_title(ttl); a.axis('off'); a.legend(fontsize=7, markerscale=0.6, loc='lower left', bbox_to_anchor=(1, 0))
plt.tight_layout(); plt.savefig(sys.argv[3], dpi=70)
