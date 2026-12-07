# v017: readable spatial map of the R6 class-level projection (v017_r6_pixel_celltypes.tsv): one panel with all
# classes (tab20) and one panel per frequent class, so each class's location is visible.
# Usage: python v017_plot_classes.py <v017_r6_pixel_celltypes.tsv> <out png>
import sys, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
p = pd.read_csv(sys.argv[1], sep='\t'); p = p[p['class'].notna()]
order = p['class'].value_counts().index.tolist(); cm = plt.get_cmap('tab20')
col = {c: cm(i % 20) for i, c in enumerate(order)}
big = [c for c in order if (p['class'] == c).sum() >= 20]
n = 1 + len(big); nc = 5; nr = -(-n // nc)
fig, ax = plt.subplots(nr, nc, figsize=(4 * nc, 4 * nr)); ax = ax.ravel()
for c in order:
    s = p[p['class'] == c]; ax[0].scatter(s.array_col, -s.array_row, s=9, marker='s', color=col[c], label=f'{c} ({len(s)})')
ax[0].set_title('predicted Allen class'); ax[0].legend(fontsize=6, loc='upper left', bbox_to_anchor=(0, -0.02), ncol=2)
for a, c in zip(ax[1:], big):
    a.scatter(p.array_col, -p.array_row, s=9, marker='s', color='0.9')
    s = p[p['class'] == c]; a.scatter(s.array_col, -s.array_row, s=9, marker='s', c=s['class_score'], cmap='viridis', vmin=0, vmax=1)
    a.set_title(f'{c} (n={len(s)}, median score {s.class_score.median():.2f})', fontsize=9)
for a in ax: a.set_aspect('equal'); a.axis('off')
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=80)
