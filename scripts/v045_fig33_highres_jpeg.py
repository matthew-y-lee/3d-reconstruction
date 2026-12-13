"""v045: Figure 33 (chr21 structures vs STORM imaging and bulk Hi-C; drawn by v042_fig_storm.py) as a
high-resolution JPEG for Google Slides.

Runs scripts/v042_fig_storm.py unchanged, with Figure.savefig redirected to a JPEG (white background, quality 95,
no chroma subsampling) at the highest dpi that keeps the image under Google Slides' 25-megapixel limit.
    python v045_fig33_highres_jpeg.py [--dpi D] [--out output/v045_fig33_storm_chr21_highres.jpg]
"""
import argparse
import math
import os
import runpy
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument('--dpi', type=float, default=0, help='0 = largest dpi under --max_mp')
p.add_argument('--max_mp', type=float, default=24.5)
p.add_argument('--out', default=f'{ROOT}/output/v045_fig33_storm_chr21_highres.jpg')
a = p.parse_args()

_orig = Figure.savefig


def savefig(self, fname, *args, **kw):
    # measure the tight extent at 72 dpi, then choose the dpi
    from io import BytesIO
    bb = self.get_tightbbox(self.canvas.get_renderer()).padded(kw.get('pad_inches', 0.1))
    w_in, h_in = bb.width, bb.height
    dpi = a.dpi or math.floor(math.sqrt(a.max_mp * 1e6 / (w_in * h_in)))
    _orig(self, a.out, dpi=dpi, bbox_inches='tight', format='jpg', facecolor='white',
          pil_kwargs={'quality': 95, 'subsampling': 0, 'optimize': True})
    print(f'wrote {a.out}  ({w_in:.2f} x {h_in:.2f} in at {dpi} dpi)')


Figure.savefig = savefig
sys.argv = [f'{ROOT}/scripts/v042_fig_storm.py', a.out]
runpy.run_path(sys.argv[0], run_name='__main__')
