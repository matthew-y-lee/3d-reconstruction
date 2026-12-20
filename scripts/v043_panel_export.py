"""v043: run a matplotlib plotting script and, every time it saves a figure, also export each panel as its own SVG.

The script runs unchanged. Figure.savefig is patched: after the normal save it writes, into <export_dir>/<stem>/,
  panel_NN.svg / panel_NN.png   one per panel (an axes plus its colorbars and any axes drawn inside it), cropped to
                                the panel's own extent, every other artist hidden, text kept as <text> (editable)
  overlay.svg / overlay.png     figure-level legends, lines, patches and images (if any)
  layout.json                   figure size, each panel's box in figure inches (origin bottom left), figure-level
                                texts (suptitle, fig.text) with font size / weight / colour, and panel letters
Panel letters ("a", "(b)", or a title starting "c  ...") are taken out of the panel SVG and recorded in layout.json,
so the slide builder (v043_build_pptx.py) can place them as separate text boxes.

    python v043_panel_export.py --export_dir D [--redirect DIR] [--only stem1,stem2] -- script.py [args ...]
"""
import argparse
import json
import os
import re
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402,F401
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

LETTER = re.compile(r'^\s*\(?([a-zA-Z])[\).]?\s*$')
TITLE_LETTER = re.compile(r'^\s*\(?([a-z])[\).]?(?:\s{1,}|\s*[|:–-]\s*)(\S.*)$', re.S)
PAD = 0.04  # inches around each panel

_orig_savefig = Figure.savefig
STATE = dict(export_dir=None, only=None, busy=False, redirect=None)


def _has_content(ax):
    if ax.has_data() or ax.images or ax.texts or ax.get_legend() is not None or ax.child_axes:
        return True
    if ax.axison and (ax.get_xticks().size or ax.get_yticks().size):
        return True
    return any(t.get_text() for t in (ax.title, ax._left_title, ax._right_title))


def _groups(fig, axes):
    parent = {id(a): id(a) for a in axes}
    byid = {id(a): a for a in axes}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    pos = {id(a): a.get_position() for a in axes}
    for a in axes:
        cb = getattr(a, '_colorbar', None)
        if cb is not None:
            m = getattr(getattr(cb, 'mappable', None), 'axes', None)
            if m is not None and id(m) in parent:
                union(id(a), id(m))
                continue
            # nearest non-colorbar axes
            others = [b for b in axes if b is not a and getattr(b, '_colorbar', None) is None]
            if others:
                pa = pos[id(a)]
                d = lambda b: (abs((pos[id(b)].x0 + pos[id(b)].x1) / 2 - (pa.x0 + pa.x1) / 2)
                               + abs((pos[id(b)].y0 + pos[id(b)].y1) / 2 - (pa.y0 + pa.y1) / 2))
                union(id(a), id(min(others, key=d)))
    for a in axes:                       # axes drawn inside another axes belong to it
        pa = pos[id(a)]
        area = max(pa.width * pa.height, 1e-9)
        for b in axes:
            if b is a:
                continue
            pb = pos[id(b)]
            if pb.width * pb.height <= area:
                continue
            ix = max(0, min(pa.x1, pb.x1) - max(pa.x0, pb.x0)); iy = max(0, min(pa.y1, pb.y1) - max(pa.y0, pb.y0))
            if ix * iy / area > 0.7:
                union(id(a), id(b))
                break
    out = {}
    for a in axes:
        out.setdefault(find(id(a)), []).append(byid[id(a)])
    groups = list(out.values())
    # reading order: top to bottom, then left to right (by the group's top-left corner, rows of 0.08 figure height)
    def key(g):
        x0 = min(pos[id(a)].x0 for a in g); y1 = max(pos[id(a)].y1 for a in g)
        return (-round(y1 / 0.08), x0)
    return sorted(groups, key=key)


def _text_info(t, renderer, dpi):
    bb = t.get_window_extent(renderer)
    fp = t.get_fontproperties()
    return dict(text=t.get_text(), box=[bb.x0 / dpi, bb.y0 / dpi, bb.x1 / dpi, bb.y1 / dpi],
                size=float(fp.get_size_in_points()), weight=str(fp.get_weight()), style=fp.get_style(),
                color=matplotlib.colors.to_hex(t.get_color()), ha=t.get_horizontalalignment(),
                rotation=float(t.get_rotation()))


def export(fig, stem):
    d = os.path.join(STATE['export_dir'], stem)
    os.makedirs(d, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    axes = [a for a in fig.axes if a.get_visible() and _has_content(a)]
    groups = _groups(fig, axes)
    fig_texts = [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    fig_other = [x for x in list(fig.legends) + list(fig.lines) + list(fig.patches) + list(fig.images)
                 + list(fig.artists) if x.get_visible()]
    vis = {id(x): x.get_visible() for x in list(fig.axes) + fig_texts + fig_other}
    allx = {id(x): x for x in list(fig.axes) + fig_texts + fig_other}
    face = fig.patch.get_alpha()
    layout = dict(stem=stem, fig_size=list(fig.get_size_inches()), panels=[], texts=[], letters=[], overlay=None)
    full = fig.get_tightbbox(renderer)
    layout['tight_box'] = [full.x0, full.y0, full.x1, full.y1]   # inches (tightbbox is in inches)

    def save(name, bbox_in):
        b = Bbox([[bbox_in[0] - PAD, bbox_in[1] - PAD], [bbox_in[2] + PAD, bbox_in[3] + PAD]])
        with matplotlib.rc_context({'svg.fonttype': 'none'}):
            _orig_savefig(fig, os.path.join(d, name + '.svg'), format='svg', bbox_inches=b, transparent=True)
            _orig_savefig(fig, os.path.join(d, name + '.png'), format='png', dpi=int(os.environ.get('V043_DPI', 200)), bbox_inches=b,
                          transparent=True)
        return [b.x0, b.y0, b.x1, b.y1]

    try:
        fig.patch.set_alpha(0)
        # panel letters: standalone one-letter texts and titles that start with a letter
        stripped = []
        for a in axes:
            for t in list(a.texts):
                if t.get_visible() and LETTER.match(t.get_text()):
                    layout['letters'].append(dict(axes=fig.axes.index(a), **_text_info(t, renderer, dpi)))
                    layout['letters'][-1]['text'] = LETTER.match(t.get_text()).group(1)
                    t.set_visible(False); stripped.append((t, None))
            for t in (a.title, a._left_title):
                m = TITLE_LETTER.match(t.get_text())
                if t.get_visible() and m:
                    info = _text_info(t, renderer, dpi)
                    info['text'] = m.group(1); info['box'][2] = info['box'][0] + 0.18
                    layout['letters'].append(dict(axes=fig.axes.index(a), **info))
                    stripped.append((t, t.get_text())); t.set_text('     ' + m.group(2))   # room for the letter box
            t = a.yaxis.label
            m = TITLE_LETTER.match(t.get_text())
            if t.get_visible() and m:              # letter written into a y label: placed at the panel's top left
                layout['letters'].append(dict(axes=fig.axes.index(a), text=m.group(1), box=None,
                                              size=float(t.get_fontsize()) + 1, weight='bold', style='normal',
                                              color='#000000', ha='left', rotation=0.0))
                stripped.append((t, t.get_text())); t.set_text(m.group(2))
        for t in fig_texts:
            if LETTER.match(t.get_text()):
                info = _text_info(t, renderer, dpi); info['text'] = LETTER.match(t.get_text()).group(1)
                layout['letters'].append(dict(axes=None, **info))
            else:
                layout['texts'].append(_text_info(t, renderer, dpi))
        if os.environ.get('V043_RESTYLE'):     # v049 house style (black text, capitalized titles / axis labels)
            from v049_restyle import restyle
            restyle(fig)
        fig.canvas.draw()
        for x in fig_texts + fig_other:
            x.set_visible(False)
        for k, g in enumerate(groups):
            for a in fig.axes:
                a.set_visible(any(a is b for b in g))
            bb = Bbox.union([a.get_tightbbox(renderer) for a in g])
            box = save(f'panel_{k:02d}', [bb.x0 / dpi, bb.y0 / dpi, bb.x1 / dpi, bb.y1 / dpi])
            titles = [t.get_text() for a in g for t in (a.title, a._left_title, a._right_title) if t.get_text()]
            layout['panels'].append(dict(file=f'panel_{k:02d}', box=box, n_axes=len(g), titles=titles,
                                         axes=[fig.axes.index(a) for a in g]))
        for L in layout['letters']:
            L['panel'] = next((k for k, P in enumerate(layout['panels']) if L['axes'] in P['axes']), None)
            if L['box'] is None and L['panel'] is not None:
                x0, _, _, y1 = layout['panels'][L['panel']]['box']
                L['box'] = [x0, y1 - 0.2, x0 + 0.2, y1]
        if fig_other:
            for a in fig.axes:
                a.set_visible(False)
            for x in fig_other:
                x.set_visible(True)
            fig.canvas.draw()
            bbs = [x.get_window_extent(renderer) for x in fig_other]
            bb = Bbox.union(bbs)
            layout['overlay'] = dict(file='overlay', box=save('overlay', [bb.x0 / dpi, bb.y0 / dpi,
                                                                          bb.x1 / dpi, bb.y1 / dpi]))
        for t, old in stripped:
            if old is None:
                t.set_visible(True)
            else:
                t.set_text(old)
    finally:
        for i, v in vis.items():
            allx[i].set_visible(v)
        fig.patch.set_alpha(face)
    json.dump(layout, open(os.path.join(d, 'layout.json'), 'w'), indent=1)
    print(f'[v043] {stem}: {len(layout["panels"])} panels, {len(layout["letters"])} letters, '
          f'{len(layout["texts"])} figure texts{", overlay" if layout["overlay"] else ""}', flush=True)


def savefig(self, fname, *args, **kwargs):
    if STATE['redirect'] and isinstance(fname, (str, os.PathLike)):   # leave the script's own outputs untouched
        fname = os.path.join(STATE['redirect'], os.path.basename(os.fspath(fname)))
    r = _orig_savefig(self, fname, *args, **kwargs)
    if STATE['busy'] or not isinstance(fname, (str, os.PathLike)):
        return r
    stem, ext = os.path.splitext(os.path.basename(os.fspath(fname)))
    if ext.lower() not in ('.png', '.pdf', '.svg', '') or (STATE['only'] and stem not in STATE['only']):
        return r
    STATE['busy'] = True
    try:
        export(self, stem)
    except Exception as e:  # never break the plotting script
        print(f'[v043] export of {stem} failed: {type(e).__name__}: {e}', flush=True)
    finally:
        STATE['busy'] = False
    return r


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        sys.exit(__doc__)
    k = argv.index('--')
    p = argparse.ArgumentParser()
    p.add_argument('--export_dir', required=True); p.add_argument('--only', default='')
    p.add_argument('--redirect', default='', help='write the script\'s own figure files here instead')
    a = p.parse_args(argv[:k])
    script, rest = argv[k + 1], argv[k + 2:]
    STATE['export_dir'] = os.path.abspath(a.export_dir)
    STATE['redirect'] = os.path.abspath(a.redirect) if a.redirect else None
    STATE['only'] = set(s for s in a.only.split(',') if s)
    Figure.savefig = savefig
    # Arial exists on macOS and Windows, so the SVG text PowerPoint shows has the metrics matplotlib laid out
    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans'] + list(matplotlib.rcParams['font.sans-serif'])
    import subprocess
    _run = subprocess.run

    def run(args, *ra, **kw):           # python child scripts are run through this exporter as well
        if isinstance(args, (list, tuple)) and len(args) > 1 and args[0] == sys.executable and str(args[1]).endswith('.py'):
            args = [sys.executable, os.path.abspath(__file__), *argv[:k], '--', *args[1:]]
        return _run(args, *ra, **kw)
    subprocess.run = run
    sys.argv = [script] + rest
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
