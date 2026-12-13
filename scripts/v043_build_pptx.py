"""v043: build an editable PowerPoint deck of the K562 figure review (v032) from per-panel exports (v043_panel_export).

One slide per figure of v032_k562_figure_review_pdf.FIGS, in the same order, with section slides between parts:
  - every panel is its own picture (SVG, with a PNG fallback for older PowerPoint), placed where it sits in the figure,
    so it can be moved and resized on its own; in PowerPoint 365 right-click > Convert to Shape turns the SVG into
    ordinary shapes and text boxes (every label editable)
  - panel letters, figure-level titles and notes are PowerPoint text boxes (relabel by typing)
  - the figure title is the slide title; the full caption is in the speaker notes
Figures with no vector export are cut into panels from their PNG (recursive whitespace cut) and placed as images,
marked "raster" in the slide's notes. Extra text slides (JSON list of {title, body} or {title, table}) go at the end.

    python v043_build_pptx.py --exports EXP --pngs PNGDIR --out deck.pptx [--extra extra.json]
"""
import argparse
import html
import importlib.util
import json
import os
import shutil
import sys
import zipfile

import numpy as np
from PIL import Image

EMU = 914400
SW, SH = 13.333, 7.5
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
SVG_EXT = '{96DAC541-7B7A-43D3-8B79-37D633B846F1}'
R_IMG = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/image'
R_NOTES = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide'
R_LAYOUT = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout'
R_SLIDE = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide'
R_MASTER = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster'
R_NMASTER = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster'
R_THEME = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme'
E = lambda inch: int(round(inch * EMU))
esc = lambda s: html.escape(s, quote=True)


# ---------------------------------------------------------------- fixed package parts
THEME = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Plain"><a:themeElements>
<a:clrScheme name="Plain"><a:dk1><a:srgbClr val="000000"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
<a:dk2><a:srgbClr val="1F2937"/></a:dk2><a:lt2><a:srgbClr val="F3F4F6"/></a:lt2><a:accent1><a:srgbClr val="1F77B4"/></a:accent1>
<a:accent2><a:srgbClr val="D62728"/></a:accent2><a:accent3><a:srgbClr val="2CA02C"/></a:accent3><a:accent4><a:srgbClr val="FF7F0E"/></a:accent4>
<a:accent5><a:srgbClr val="9467BD"/></a:accent5><a:accent6><a:srgbClr val="8C564B"/></a:accent6><a:hlink><a:srgbClr val="1F77B4"/></a:hlink>
<a:folHlink><a:srgbClr val="9467BD"/></a:folHlink></a:clrScheme>
<a:fontScheme name="Plain"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>
<a:minorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme>
<a:fmtScheme name="Plain"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
<a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>
<a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>
<a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'''

CLRMAP = ('<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
          'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>')
EMPTY_TREE = ('<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
              '<p:grpSpPr/></p:spTree></p:cSld>')
MASTER = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldMaster {NS}>'
          '<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
          '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree>'
          f'</p:cSld>{CLRMAP}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
          '<p:txStyles><p:titleStyle><a:lvl1pPr><a:defRPr sz="2400"/></a:lvl1pPr></p:titleStyle><p:bodyStyle>'
          '<a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:bodyStyle><p:otherStyle><a:lvl1pPr><a:defRPr sz="1800"/>'
          '</a:lvl1pPr></p:otherStyle></p:txStyles></p:sldMaster>')
LAYOUT = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldLayout {NS} preserve="1">'
          f'<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
          '<p:grpSpPr/></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
NMASTER = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:notesMaster {NS}>{EMPTY_TREE}{CLRMAP}'
           '<p:notesStyle><a:lvl1pPr><a:defRPr sz="1200"/></a:lvl1pPr></p:notesStyle></p:notesMaster>')


def rels(items):
    body = ''.join(f'<Relationship Id="{i}" Type="{t}" Target="{g}"/>' for i, t, g in items)
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships '
            f'xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{body}</Relationships>')


# ---------------------------------------------------------------- shapes
class Slide:
    def __init__(self):
        self.shapes, self.media, self.nid = [], [], 2

    def _id(self):
        self.nid += 1
        return self.nid

    def text(self, x, y, w, h, paras, name='Text', wrap=True, anchor='t', rot=0.0):
        """paras: list of runs-lists; a run = (text, size_pt, bold, color_hex, italic)"""
        ps = []
        for p in paras:
            algn = 'l'
            if p and isinstance(p[0], str):            # alignment marker
                algn, p = p[0], p[1:]
            rs = ''.join(f'<a:r><a:rPr lang="en-US" sz="{int(round(sz * 100))}" b="{int(b)}" i="{int(it)}" dirty="0">'
                         f'<a:solidFill><a:srgbClr val="{c.lstrip("#").upper()}"/></a:solidFill>'
                         f'<a:latin typeface="Arial"/></a:rPr><a:t>{esc(t)}</a:t></a:r>' for t, sz, b, c, it in p)
            ps.append(f'<a:p><a:pPr algn="{algn}"/>{rs}</a:p>')
        i = self._id()
        rot_attr = f' rot="{int(-rot * 60000)}"' if rot else ''
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{esc(name)}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm{rot_attr}><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="{"square" if wrap else "none"}" lIns="0" tIns="0" rIns="0" bIns="0" '
            f'anchor="{anchor}"><a:normAutofit/></a:bodyPr><a:lstStyle/>{"".join(ps)}</p:txBody></p:sp>')

    def picture(self, x, y, w, h, png, svg=None, name='Panel'):
        rp = f'rId{len(self.media) + 2}'; self.media.append(png)
        ext = ''
        if svg:
            rs = f'rId{len(self.media) + 2}'; self.media.append(svg)
            ext = (f'<a:extLst><a:ext uri="{SVG_EXT}"><asvg:svgBlip '
                   'xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
                   f'r:embed="{rs}"/></a:ext></a:extLst>')
        i = self._id()
        self.shapes.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="{esc(name)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/>'
            f'</p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rp}">{ext}</a:blip>'
            '<a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')

    def table(self, x, y, w, rows, col_w, size=10, row_h=0.26, name='Table'):
        cols = ''.join(f'<a:gridCol w="{E(c)}"/>' for c in col_w)
        trs = []
        for r, row in enumerate(rows):
            tcs = []
            for v in row:
                fill = '<a:solidFill><a:srgbClr val="E5E7EB"/></a:solidFill>' if r == 0 else '<a:noFill/>'
                run = (f'<a:r><a:rPr lang="en-US" sz="{size * 100}" b="{int(r == 0)}" dirty="0"><a:latin typeface="Arial"/>'
                       f'</a:rPr><a:t>{esc(str(v))}</a:t></a:r>') if str(v) else ''
                tcs.append(f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p>{run}<a:endParaRPr lang="en-US" '
                           f'sz="{size * 100}" dirty="0"/></a:p></a:txBody><a:tcPr marL="45720" marR="45720" marT="22860" marB="22860">'
                           f'<a:lnB w="6350"><a:solidFill><a:srgbClr val="9CA3AF"/></a:solidFill></a:lnB>{fill}'
                           '</a:tcPr></a:tc>')
            trs.append(f'<a:tr h="{E(row_h)}">{"".join(tcs)}</a:tr>')
        i = self._id()
        self.shapes.append(
            f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{i}" name="{esc(name)}"/><p:cNvGraphicFramePr>'
            '<a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(row_h * len(rows))}"/></p:xfrm>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl>'
            f'<a:tblPr firstRow="1"/><a:tblGrid>{cols}</a:tblGrid>{"".join(trs)}</a:tbl></a:graphicData></a:graphic>'
            '</p:graphicFrame>')

    def xml(self):
        return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sld {NS}><p:cSld><p:spTree>'
                '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm>'
                '<a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm>'
                f'</p:grpSpPr>{"".join(self.shapes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/>'
                '</p:clrMapOvr></p:sld>')


def notes_xml(text):
    paras = ''.join(f'<a:p><a:r><a:rPr lang="en-US" dirty="0"/><a:t>{esc(t)}</a:t></a:r></a:p>'
                    for t in text.split('\n')) or '<a:p/>'
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:notes {NS}><p:cSld><p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
            '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
            '<p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="685800" y="4400550"/>'
            '<a:ext cx="5486400" cy="3600450"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody></p:sp></p:spTree></p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>')


# ---------------------------------------------------------------- raster fallback: cut a PNG into panels
def xy_cut(a, x0, y0, depth=0, min_gap=None, out=None):
    """a: boolean ink mask (rows, cols). Recursive whitespace cut; returns boxes (x0, y0, x1, y1) in pixels."""
    out = [] if out is None else out
    h, w = a.shape
    g = min_gap or max(12, int(0.012 * max(h, w)))
    rows, cols = a.any(1), a.any(0)
    if not rows.any():
        return out
    r0, r1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
    c0, c1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
    a = a[r0:r1, c0:c1]; x0 += c0; y0 += r0; h, w = a.shape

    def gaps(v):
        s, run, best = [], 0, []
        for i, x in enumerate(v):
            run = run + 1 if not x else 0
            if run == g:
                best.append(i - g + 1)
        # split at the middle of every gap of at least g
        res, i = [], 0
        while i < len(v):
            if not v[i]:
                j = i
                while j < len(v) and not v[j]:
                    j += 1
                if j - i >= g and i > 0 and j < len(v):
                    res.append((i + j) // 2)
                i = j
            else:
                i += 1
        return res
    cuts_r, cuts_c = gaps(a.any(1)), gaps(a.any(0))
    if depth > 6 or (not cuts_r and not cuts_c):
        if h * w > 400:
            out.append((x0, y0, x0 + w, y0 + h))
        return out
    if cuts_r:
        edges = [0] + cuts_r + [h]
        for s, e in zip(edges[:-1], edges[1:]):
            xy_cut(a[s:e], x0, y0 + s, depth + 1, g, out)
    else:
        edges = [0] + cuts_c + [w]
        for s, e in zip(edges[:-1], edges[1:]):
            xy_cut(a[:, s:e], x0 + s, y0, depth + 1, g, out)
    return out


def raster_layout(png, tmp):
    im = Image.open(png).convert('RGB')
    a = np.asarray(im).astype(int)
    ink = (np.abs(a - 255).sum(-1) > 30)
    boxes = xy_cut(ink, 0, 0)
    # tiny fragments (stray labels) join the nearest larger box
    big = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) > 0.01 * ink.size]
    small = [b for b in boxes if b not in big]
    for s in small:
        if not big:
            big.append(s); continue
        cx, cy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
        k = min(range(len(big)), key=lambda i: max(0, big[i][0] - cx, cx - big[i][2]) + max(0, big[i][1] - cy, cy - big[i][3]))
        b = big[k]; big[k] = (min(b[0], s[0]), min(b[1], s[1]), max(b[2], s[2]), max(b[3], s[3]))
    W, H = im.size
    dpi = 100.0
    panels = []
    os.makedirs(tmp, exist_ok=True)
    for k, (x0, y0, x1, y1) in enumerate(sorted(big, key=lambda b: (round(b[1] / (0.08 * H)), b[0]))):
        f = os.path.join(tmp, f'panel_{k:02d}.png')
        im.crop((x0, y0, x1, y1)).save(f)
        panels.append(dict(file=f'panel_{k:02d}', box=[x0 / dpi, (H - y1) / dpi, x1 / dpi, (H - y0) / dpi]))
    return dict(panels=panels, texts=[], letters=[], overlay=None, raster=True)


# ---------------------------------------------------------------- slides
def title_runs(t, sz=20, b=True, c='111827'):
    return [(t, sz, b, c, False)]


def figure_slide(title, caption, d, layout):
    s = Slide()
    s.text(0.35, 0.18, SW - 0.7, 0.62, [title_runs(title, 18)], name='Title', anchor='ctr')
    items = list(layout['panels']) + ([layout['overlay']] if layout.get('overlay') else [])
    boxes = [p['box'] for p in items] + [t['box'] for t in layout['texts']]
    ux0 = min(b[0] for b in boxes); uy0 = min(b[1] for b in boxes)
    ux1 = max(b[2] for b in boxes); uy1 = max(b[3] for b in boxes)
    X0, Y0, W, H = 0.35, 0.92, SW - 0.7, SH - 0.92 - 0.25
    sc = min(W / (ux1 - ux0), H / (uy1 - uy0))
    ox = X0 + (W - sc * (ux1 - ux0)) / 2
    place = lambda b: (ox + (b[0] - ux0) * sc, Y0 + (uy1 - b[3]) * sc, (b[2] - b[0]) * sc, (b[3] - b[1]) * sc)
    if layout.get('overlay'):
        o = layout['overlay']
        svg = os.path.join(d, o['file'] + '.svg')
        s.picture(*place(o['box']), os.path.join(d, o['file'] + '.png'), svg if os.path.exists(svg) else None,
                  name='Figure legend / overlay')
    letter_of = {L.get('panel'): L['text'] for L in layout['letters']}
    for k, p in enumerate(layout['panels']):
        svg = os.path.join(d, p['file'] + '.svg')
        nm = f'Panel {letter_of[k]}' if k in letter_of else f'Panel {k + 1}'
        s.picture(*place(p['box']), os.path.join(d, p['file'] + '.png'), svg if os.path.exists(svg) else None,
                  name=nm)
    for t in layout['texts']:
        x, y, w, h = place(t['box'])
        sz = max(6.0, t['size'] * sc)
        al = {'center': 'ctr', 'right': 'r'}.get(t['ha'], 'l')
        lines = t['text'].split('\n')
        s.text(x - 0.05, y - 0.03, w + 0.1, h + 0.06,
               [[al, (ln, sz, t['weight'] in ('bold', 'heavy', '700', '800', '900'), t['color'], t['style'] == 'italic')]
                for ln in lines], name='Figure text', wrap=False, rot=t['rotation'])
    for L in layout['letters']:
        x, y, w, h = place(L['box'])
        sz = max(11.0, L['size'] * sc * 1.25)
        s.text(x - 0.02, y - 0.04, max(0.3, sz / 72 * 1.3), sz / 72 * 1.5, [[(L['text'], sz, True, '#000000', False)]],
               name=f'Label {L["text"]}', wrap=False)
    return s


def text_slide(title, body=None, table=None, col_w=None, size=12):
    s = Slide()
    s.text(0.5, 0.3, SW - 1.0, 0.7, [title_runs(title, 24)], name='Title', anchor='ctr')
    y = 1.15
    if body:
        paras = []
        for ln in body.split('\n'):
            b = ln.startswith('**') and ln.endswith('**')
            ln = ln.strip('*')
            bullet = ln.startswith('- ')
            paras.append([((' •  ' + ln[2:]) if bullet else ln, size, b, '1F2937', False)])
        h = 0.27 * len(paras) * size / 12 + 0.2
        if table is None:
            h = SH - y - 0.3
        s.text(0.6, y, SW - 1.2, h, paras, name='Body')
        y += h + 0.1
    if table:
        cw = col_w or [(SW - 1.2) / len(table[0])] * len(table[0])
        s.table(0.6, y, sum(cw), table, cw, size=max(8, size - 2), row_h=0.24 * max(8, size - 2) / 10)
    return s


def write_pptx(out, slides):
    tmp = out + '.d'
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ('_rels', 'ppt/_rels', 'ppt/slides/_rels', 'ppt/slideMasters/_rels', 'ppt/slideLayouts/_rels',
                'ppt/theme', 'ppt/media', 'ppt/notesSlides/_rels', 'ppt/notesMasters/_rels'):
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
    w = lambda p, s: open(os.path.join(tmp, p), 'w', encoding='utf-8').write(s)
    w('ppt/theme/theme1.xml', THEME); w('ppt/theme/theme2.xml', THEME)
    w('ppt/slideMasters/slideMaster1.xml', MASTER)
    w('ppt/slideMasters/_rels/slideMaster1.xml.rels', rels([('rId1', R_LAYOUT, '../slideLayouts/slideLayout1.xml'),
                                                           ('rId2', R_THEME, '../theme/theme1.xml')]))
    w('ppt/slideLayouts/slideLayout1.xml', LAYOUT)
    w('ppt/slideLayouts/_rels/slideLayout1.xml.rels', rels([('rId1', R_MASTER, '../slideMasters/slideMaster1.xml')]))
    w('ppt/notesMasters/notesMaster1.xml', NMASTER)
    w('ppt/notesMasters/_rels/notesMaster1.xml.rels', rels([('rId1', R_THEME, '../theme/theme2.xml')]))
    n_media = 0
    ct = ['<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.'
          'presentationml.presentation.main+xml"/>',
          '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-'
          'officedocument.presentationml.slideMaster+xml"/>',
          '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-'
          'officedocument.presentationml.slideLayout+xml"/>',
          '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-'
          'officedocument.presentationml.notesMaster+xml"/>',
          '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
          '<Override PartName="/ppt/theme/theme2.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
          '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
          '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>']
    sld_ids, pres_rels = [], [('rId1', R_MASTER, 'slideMasters/slideMaster1.xml'),
                              ('rId2', R_NMASTER, 'notesMasters/notesMaster1.xml'),
                              ('rId3', R_THEME, 'theme/theme1.xml')]
    for k, (s, notes) in enumerate(slides, 1):
        rl = [('rId1', R_LAYOUT, '../slideLayouts/slideLayout1.xml')]
        for j, src in enumerate(s.media):
            n_media += 1
            ext = os.path.splitext(src)[1].lower()
            dst = f'image{n_media}{ext}'
            shutil.copy(src, os.path.join(tmp, 'ppt/media', dst))
            rl.append((f'rId{j + 2}', R_IMG, f'../media/{dst}'))
        rl.append((f'rId{len(s.media) + 2}', R_NOTES, f'../notesSlides/notesSlide{k}.xml'))
        w(f'ppt/slides/slide{k}.xml', s.xml())
        w(f'ppt/slides/_rels/slide{k}.xml.rels', rels(rl))
        w(f'ppt/notesSlides/notesSlide{k}.xml', notes_xml(notes or ''))
        w(f'ppt/notesSlides/_rels/notesSlide{k}.xml.rels',
          rels([('rId1', R_NMASTER, '../notesMasters/notesMaster1.xml'), ('rId2', R_SLIDE, f'../slides/slide{k}.xml')]))
        ct.append(f'<Override PartName="/ppt/slides/slide{k}.xml" ContentType="application/vnd.openxmlformats-'
                  'officedocument.presentationml.slide+xml"/>')
        ct.append(f'<Override PartName="/ppt/notesSlides/notesSlide{k}.xml" ContentType="application/vnd.'
                  'openxmlformats-officedocument.presentationml.notesSlide+xml"/>')
        sld_ids.append(f'<p:sldId id="{255 + k}" r:id="rId{k + 3}"/>')
        pres_rels.append((f'rId{k + 3}', R_SLIDE, f'slides/slide{k}.xml'))
    w('ppt/presentation.xml',
      f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation {NS} saveSubsetFonts="1">'
      '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
      '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst>'
      f'<p:sldIdLst>{"".join(sld_ids)}</p:sldIdLst><p:sldSz cx="{E(SW)}" cy="{E(SH)}"/>'
      '<p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr>'
      '</p:defaultTextStyle></p:presentation>')
    w('ppt/_rels/presentation.xml.rels', rels(pres_rels))
    w('_rels/.rels', rels([
        ('rId1', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument', 'ppt/presentation.xml'),
        ('rId2', 'http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties', 'docProps/core.xml'),
        ('rId3', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties', 'docProps/app.xml')]))
    os.makedirs(os.path.join(tmp, 'docProps'), exist_ok=True)
    w('docProps/core.xml', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties '
      'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
      'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>K562 Tensor-FLAMINGO figures (editable)</dc:title>'
      '</cp:coreProperties>')
    w('docProps/app.xml', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Properties '
      'xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>v043_build_pptx'
      '</Application></Properties>')
    w('[Content_Types].xml',
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types '
      'xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
      '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
      f'<Default Extension="svg" ContentType="image/svg+xml"/>{"".join(ct)}</Types>')
    if os.path.exists(out):
        os.remove(out)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(tmp, '[Content_Types].xml'), '[Content_Types].xml')
        for root, _, files in os.walk(tmp):
            for f in files:
                p = os.path.join(root, f); a = os.path.relpath(p, tmp)
                if a != '[Content_Types].xml':
                    z.write(p, a)
    shutil.rmtree(tmp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exports', required=True); p.add_argument('--pngs', required=True)
    p.add_argument('--out', required=True); p.add_argument('--extra', default='')
    a = p.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location('v032', os.path.join(here, 'v032_k562_figure_review_pdf.py'))
    v032 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v032)
    slides, report = [], []
    s = Slide()
    s.text(0.7, 2.4, SW - 1.4, 1.0, [title_runs('K562 Tensor-FLAMINGO: neural surrogates for low-rank tensor completion', 30)],
           name='Title')
    s.text(0.7, 3.5, SW - 1.4, 0.6, [[('All figures of the K562 review, editable: every panel is a separate picture '
                                       '(right-click > Convert to Shape to edit its contents); labels and titles are '
                                       'text boxes; captions are in the speaker notes.', 14, False, '4B5563', False)]],
           name='Subtitle')
    slides.append((s, ''))
    for fn, title, cap in v032.FIGS:
        if fn == v032.S:
            slides.append((text_slide(title, cap, size=16), cap)); continue
        stem = os.path.splitext(fn)[0]
        d = os.path.join(a.exports, stem)
        lj = os.path.join(d, 'layout.json')
        if os.path.exists(lj):
            layout = json.load(open(lj)); kind = 'vector'
        else:
            d = os.path.join(a.exports, '_raster', stem)
            layout = raster_layout(os.path.join(a.pngs, fn), d); kind = 'raster'
        note = cap + ('' if kind == 'vector' else '\n\n[raster panels: cut from the PNG; contents are not editable]')
        slides.append((figure_slide(title, cap, d, layout), note))
        report.append((stem, kind, len(layout['panels'])))
    if a.extra:
        for x in json.load(open(a.extra)):
            slides.append((text_slide(x['title'], x.get('body'), x.get('table'), x.get('col_w'), x.get('size', 12)),
                           x.get('notes', '')))
    write_pptx(a.out, slides)
    for r in report:
        print('%-45s %-7s %d panels' % r)
    print('wrote', a.out, len(slides), 'slides')


if __name__ == '__main__':
    main()
