"""v049: house style for the Results figures, applied to a finished matplotlib figure just before it is saved.
  - every grey or near-black text (labels, ticks, legends, annotations, diagram text) becomes pure black; coloured
    and white text is kept
  - titles, axis labels (colorbar labels included), suptitles and legend titles start with a capital letter;
    leftover sub-panel tags such as "(a3) " at the start of a title are removed
The first word is left as is when capitalizing would change its meaning: chromosome names (chr22), mixed-case
terms (scHi-C), single-letter variables and text starting with mathtext or a non-ASCII symbol.
    from v049_restyle import restyle; restyle(fig)
"""
import re

import matplotlib.colors as mc
from matplotlib.text import Text

TAG = re.compile(r'^\(([a-z]\d+|[a-z]\d*)\)\s+')
INLINE_TAG = re.compile(r'^\(([a-z]\d*)\)\s{2,}')
KEEP = re.compile(r'^(chr\w*|[a-z]+[A-Z]\S*|[a-z](?=$|[\s_^,.:;=()\[\]]))')


def is_grey(c):
    r, g, b, a = mc.to_rgba(c)
    return max(r, g, b) - min(r, g, b) < 0.08 and max(r, g, b) < 0.9


def cap(s):
    lead = s[:len(s) - len(s.lstrip())]
    body = TAG.sub('', s.lstrip())
    if body[:1].isascii() and body[:1].islower() and not KEEP.match(body):
        body = body[0].upper() + body[1:]
    return lead + body


def restyle(fig):
    for t in fig.findobj(Text):
        if t.get_text() and is_grey(t.get_color()):
            t.set_color('black')
        if INLINE_TAG.match(t.get_text()):       # in-axes panel headings such as "(a)  Unrolled ADMM network ..."
            t.set_text('     ' + cap(INLINE_TAG.sub('', t.get_text())))   # room for the panel letter
    heads = [getattr(fig, n, None) for n in ('_suptitle', '_supxlabel', '_supylabel')]
    for a in fig.axes:
        heads += [a.title, a._left_title, a._right_title, a.xaxis.label, a.yaxis.label]
        if a.get_legend() is not None:
            heads.append(a.get_legend().get_title())
    heads += [L.get_title() for L in fig.legends]
    for t in heads:
        if t is not None and t.get_text():
            t.set_text(cap(t.get_text()))
    return fig
