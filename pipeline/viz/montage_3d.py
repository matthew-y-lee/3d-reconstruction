"""Montage of the ParaView renders: FLAMINGO backbone iterations + final 30 kb structures."""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.image as mpimg
d, out, cell = sys.argv[1], sys.argv[2], sys.argv[3]
def crop(im, pad=20):
    m = np.where(im[..., :3].min(2) < 0.97)
    y0, y1, x0, x1 = m[0].min(), m[0].max(), m[1].min(), m[1].max()
    s = max(y1 - y0, x1 - x0) // 2 + pad; cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    im = np.pad(im, ((s, s), (s, s), (0, 0)), constant_values=1)
    return im[cy:cy + 2 * s, cx:cx + 2 * s]
bb = sorted(glob.glob(f'{d}/Cell{cell}_backbone_iter*.png')) + glob.glob(f'{d}/Cell{cell}_backbone_final*.png')
fin = [f'{d}/Cell{cell}_30kb_final_this_run.png', f'{d}/Cell{cell}_30kb_published.png']
fig = plt.figure(figsize=(2.6 * len(bb), 2.6 * 1 + 5.6))
gs = fig.add_gridspec(2, len(bb), height_ratios=[1, 2.1], hspace=0.12, wspace=0.02)
for j, f in enumerate(bb):
    ax = fig.add_subplot(gs[0, j]); ax.imshow(crop(mpimg.imread(f))); ax.axis('off')
    t = os.path.basename(f).split('_')[-1][:-4]
    ax.set_title(('Final, iter ' + t[4:].lstrip('0')) if 'final' in f else 'Iter ' + t[4:].lstrip('0'), fontsize=11)
h = len(bb) // 2
for k, (f, title) in enumerate(zip(fin, [f'Cell {cell}, 30 kb Tensor-FLAMINGO structure (this run)',
                                       f'Published structure, predictions/30kb/K562_snHi-C Cell_{cell}'])):
    ax = fig.add_subplot(gs[1, k * h:(k + 1) * h]); ax.imshow(crop(mpimg.imread(f))); ax.axis('off')
    ax.set_title(title, fontsize=11)
fig.text(0.5, 0.965, f'FLAMINGO 3D reconstruction of K562 chr21, Cell {cell}: backbone (300 kb, q-arm) over iterations, then the final 30 kb structure. '
         'Rendered in ParaView, coloured by genomic position (blue: centromere side, red: telomere).', ha='center', fontsize=10.5, wrap=True)
fig.savefig(out, dpi=150, bbox_inches='tight'); print('wrote', out)
