"""v046: supplementary figures for the NeurIPS-style draft. Reorders the figure pages of the K562 review PDF
(output/v032_k562_figure_review.pdf, review Figures 1-33 with their captions) into the order of the draft, stamps each
page "Supplementary Figure Sk (review Figure N)", and appends two figures made after the review (v044, v041).

    python v046_supplement.py [--out output/v046_neurips_draft/supplementary_figures.pdf]
Needs pypdf and matplotlib.
"""
import argparse
import io
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from pypdf import PdfReader, PdfWriter, Transformation  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REVIEW = os.path.join(ROOT, 'output/v032_k562_figure_review.pdf')

# (section, review figure number or extra PNG) in draft order
ORDER = [
    ('Numerical validation of Tensor-FLAMINGO', [17, 2, 3, 4, 5, 6]),
    ('Design of the unrolled ADMM network', [18, 19, 24, 28]),
    ('Comparison with other surrogates', [1, 20, 7, 8, 9, 10, 11, 12, 13]),
    ('Computational cost and accuracy against the numerical method', [14, 25, 21, 22, 23]),
    ('Generalization across chromosomes and species', [26, 27, 29, 'v044', 'v041']),
    ('Biological read-outs', [15, 16, 30, 31, 32, 33]),
]
EXTRA = {
    'v044': ('output/v044_train_size_comparison.png',
             'Training on 3, 4 or 20 chromosomes, same validation (chr20) and test (chr22) chromosome: per-layer test '
             'and validation curves against ADMM stopped early, per-cell paired test at K*, and the train/val/test gap.'),
    'v041': ('output/v041_training_figures_30kb/fig_all.png',
             'Mouse brain R6 (Spatial-ATAC-Hi-C), 30 kb: training loss from scratch, validation loss when fine-tuning '
             'the K562 network, and per-layer near-pair Spearman against ADMM-150 for the K562 network used zero-shot, '
             'fine-tuned, and trained from scratch (validation windows and held-out whole chromosomes).'),
}


# review figures replaced by a corrected redraw (v046): Fig. 18 = v019_fig_architecture.py without the wrong
# "clamp to M on Omega" box (the network returns X_K; observed entries are not reset)
OVERRIDE = {18: 'output/v019_fig1_architecture.png'}


def review_caption(n):
    import ast
    src = open(os.path.join(ROOT, 'scripts/v032_k562_figure_review_pdf.py')).read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'FIGS':
            for e in node.value.elts:
                if isinstance(e.elts[0], ast.Name):
                    continue
                t = ast.literal_eval(e.elts[1])
                if t.startswith(f'Figure {n}.'):
                    return t, ast.literal_eval(e.elts[2])
    raise KeyError(n)


def review_pages():
    """review figure number -> page index (pages start with 'Figure N.')."""
    r = PdfReader(REVIEW)
    m = {}
    for i, p in enumerate(r.pages):
        t = (p.extract_text() or '').lstrip()
        if t.startswith('Figure '):
            m[int(t.split()[1].rstrip('.'))] = i
    return r, m


def text_page(w, h, lines, size=11):
    fig = plt.figure(figsize=(w / 72, h / 72))
    y = 0.95
    for txt, fs, bold in lines:
        fig.text(0.06, y, txt, fontsize=fs, fontweight='bold' if bold else 'normal', va='top', family='serif',
                 wrap=True)
        y -= 0.03 + 0.012 * txt.count('\n')
    b = io.BytesIO()
    fig.savefig(b, format='pdf')
    plt.close(fig)
    return PdfReader(b).pages[0]


def image_page(w, h, png, title, caption):
    fig = plt.figure(figsize=(w / 72, h / 72))
    fig.text(0.05, 0.97, title, fontsize=12, fontweight='bold', va='top', family='serif')
    im = mpimg.imread(os.path.join(ROOT, png))
    ax = fig.add_axes([0.05, 0.12, 0.9, 0.82])
    ax.imshow(im)
    ax.axis('off')
    fig.text(0.05, 0.10, caption, fontsize=8, va='top', family='serif', wrap=True)
    b = io.BytesIO()
    fig.savefig(b, format='pdf')
    plt.close(fig)
    return PdfReader(b).pages[0]


def stamp(w, h, label):
    fig = plt.figure(figsize=(w / 72, h / 72))
    fig.text(0.98, 0.995, label, fontsize=10, fontweight='bold', ha='right', va='top', family='serif',
             bbox=dict(fc='white', ec='0.6', boxstyle='round,pad=0.25'))
    b = io.BytesIO()
    fig.savefig(b, format='pdf', transparent=True)
    plt.close(fig)
    return PdfReader(b).pages[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=os.path.join(ROOT, 'output/v046_neurips_draft/supplementary_figures.pdf'))
    a = p.parse_args()
    r, m = review_pages()
    w0, h0 = float(r.pages[m[1]].mediabox.width), float(r.pages[m[1]].mediabox.height)
    out = PdfWriter()
    index, k = [], 0
    for section, items in ORDER:
        for it in items:
            k += 1
            if isinstance(it, int):
                index.append((f'S{k}', section, f'review Figure {it}'))
            else:
                index.append((f'S{k}', section, f'{it} (after the review)'))
    lines = [('Supplementary figures', 16, True), ('Each page carries its original caption; numbers in the captions '
             'refer to the review numbering given here.', 9, False)]
    last = None
    for s, sec, src in index:
        if sec != last:
            lines.append((sec, 10, True))
            last = sec
        lines.append((f'   {s}: {src}', 9, False))
    out.add_page(text_page(w0, h0, lines))
    k = 0
    for section, items in ORDER:
        for it in items:
            k += 1
            label = f'Supplementary Figure S{k}'
            if it in OVERRIDE:
                t, cap = review_caption(it)
                out.add_page(image_page(w0, h0, OVERRIDE[it], f'{label}  (review Fig. {it}, corrected)', f'{t}  {cap}'))
            elif isinstance(it, int):
                pg = out.add_page(r.pages[m[it]])
                w, h = float(pg.mediabox.width), float(pg.mediabox.height)
                pg.merge_transformed_page(stamp(w, h, f'{label}  (review Fig. {it})'), Transformation())
            else:
                png, cap = EXTRA[it]
                out.add_page(image_page(w0, h0, png, f'{label}  ({it})', cap))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'wb') as f:
        out.write(f)
    print('wrote', a.out, len(out.pages), 'pages')
    for row in index:
        print(*row, sep='\t')


if __name__ == '__main__':
    main()
