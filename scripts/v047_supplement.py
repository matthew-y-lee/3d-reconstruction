"""v047: supplementary figures for the redrafted Results, in the order the text cites them (four sections). Same
pages and builder as scripts/v046_supplement.py (imported); only the order changes.
    python v047_supplement.py [--out output/v047_results_draft/supplementary_figures.pdf]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v046_supplement as S  # noqa: E402

S.ORDER = [
    ('Unrolled ADMM networks perform comparably to Tensor-FLAMINGO',
     [17, 2, 3, 4, 5, 6,          # S1-S6  reference pipeline reproduced
      18, 28,                     # S7-S8  architecture, learned parameters and cost per layer
      21, 25, 23, 24, 22]),       # S9-S13 test chr22 vs ADMM, CV, near vs all pairs
    ('Unrolled ADMM networks outperform other model architectures',
     [19, 1, 20, 7, 8, 9, 10, 11, 12, 13, 14]),   # S14 design ablation, S15-S24 surrogates
    ('Unrolled ADMM networks can mostly transfer to another dataset',
     [26, 27, 29, 'v044', 'v041']),               # S25-S28 training chromosomes, S29 mouse
    ('Unrolled ADMM networks recover biologically validated results',
     [30, 31, 33, 32, 15, 16]),                   # S30 structures, S31 TADs, S32 STORM/bulk, S33 CRISPRi, S34-35 300 kb
]

if __name__ == '__main__':
    if '--out' not in sys.argv:
        sys.argv += ['--out', os.path.join(S.ROOT, 'output/v047_results_draft/supplementary_figures.pdf')]
    S.main()
