"""v029: the 7 R6 cell-type groups used for the Tensor-FLAMINGO tensors, on the tissue.

Same layout as output/v017_r6_class_map.png, but only the pixels that enter the v023/v027 tensors
(out/v023_r6_metapixels/metapixels.tsv: 7 ATAC-projected classes with >= 80 pixels, class_score >= 0.3,
stripe column 42 excluded; 1,501 pixels). Panel 1: the 7 groups, every other in-tissue pixel light grey.
Panels 2-8: one group each, coloured by label-transfer confidence.

    python v029_plot_tensor_groups.py <v017_r6_pixel_celltypes.tsv> <metapixels.tsv> <out.png>
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ct_path, mp_path, out = sys.argv[1:4]
tis = pd.read_csv(ct_path, sep='\t')
tis = tis[tis.in_tissue == 1]
mp = pd.read_csv(mp_path, sep='\t')
order = mp.cls.value_counts().index.tolist()
# categorical slots 1-7 of the dataviz reference palette, in fixed order (largest group first)
pal = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']
col = dict(zip(order, pal))
GREY, MS = '0.9', 9


def base(ax):
    ax.scatter(tis.array_col, -tis.array_row, s=MS, marker='s', color=GREY, linewidths=0)
    ax.set_aspect('equal'); ax.axis('off')


fig, axs = plt.subplots(2, 4, figsize=(16, 8.6))
axs = axs.ravel()
ax = axs[0]; base(ax)
for c in order:
    s = mp[mp.cls == c]
    ax.scatter(s.array_col, -s.array_row, s=MS, marker='s', color=col[c], linewidths=0, label=f'{c} ({len(s)})')
ax.set_title(f'tensor groups ({len(mp)} of {len(tis)} in-tissue pixels)', fontsize=10)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=7, frameon=False, markerscale=1.2,
          handletextpad=0.3, columnspacing=1.0)
for ax, c in zip(axs[1:], order):
    base(ax)
    s = mp[mp.cls == c]
    sc = ax.scatter(s.array_col, -s.array_row, s=MS, marker='s', c=s.class_score, cmap='viridis', vmin=0.3, vmax=1,
                    linewidths=0)
    ax.set_title(f'{c} (n={len(s)}, median score {s.class_score.median():.2f})', fontsize=9)
cb = fig.colorbar(sc, ax=axs[1:].tolist(), fraction=0.015, pad=0.01)
cb.set_label('label-transfer confidence (class_score)', fontsize=8)
fig.savefig(out, dpi=150, bbox_inches='tight')
print(out, {c: int((mp.cls == c).sum()) for c in order})
