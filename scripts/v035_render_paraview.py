"""v035: render the aligned chr22 structures (v035_structures_chr22.py) in ParaView with one camera per cell, so the
network and ADMM structures of a cell are drawn from the same viewpoint, tube radius and colour range.
Modes:
  bin   tube coloured by 30 kb bin (Turbo over the beads present, bins 540-1709 = 16.2-51.3 Mb; the p-arm has none)
  tad   tube coloured by shared population TAD (cyclic qualitative palette, grey outside TADs), shared TAD boundary
        beads as black spheres
  ep    tube in light grey, highlighted beads from <prefix>_ep.vtk (array 'bin' = pair id) as coloured spheres
A mode with a suffix (tad_r, ep_p3) renders the region files Cell<k>_<tag>_<suffix>.vtk instead.
Usage: pvpython --force-offscreen-rendering v035_render_paraview.py <mode> <out dir> <cell> [<cell> ...]
Writes <out dir>/Cell<k>_<tag>_<mode>.png for tag in admm, net.
"""
import os
import sys

from paraview.simple import *

V = os.path.join(os.environ.get("TFL_EXT", "data"), 'v035_k562_3d/vtk')
mode, out = sys.argv[1], sys.argv[2]
SUF = ''
if '_' in mode:   # region files Cell<k>_<tag>_<x>.vtk (+ _<x>_bnd.vtk, _<x>_ep.vtk), written by the figure scripts
    mode, SUF = mode.split('_', 1); SUF = '_' + SUF
os.makedirs(out, exist_ok=True)
PAL = [(0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16), (0.58, 0.4, 0.74),
       (0.55, 0.34, 0.29), (0.89, 0.47, 0.76), (0.74, 0.74, 0.13), (0.09, 0.75, 0.81)]


def view_for():
    v = CreateView('RenderView'); v.ViewSize = [1100, 1100]
    v.OrientationAxesVisibility = 0; v.Background = [1, 1, 1]
    try:
        v.UseColorPaletteForBackground = 0
    except AttributeError:
        pass
    return v


for cell in map(int, sys.argv[3:]):
    cam = None
    for tag in ('admm', 'net'):
        ResetSession()
        src = LegacyVTKReader(FileNames=[f'{V}/Cell{cell}_{tag}{SUF}.vtk']); src.UpdatePipeline()
        if cam is None:   # camera from the ADMM structure, reused for the network one (already aligned onto it)
            b = src.GetDataInformation().GetBounds()
            diag = ((b[1] - b[0]) ** 2 + (b[3] - b[2]) ** 2 + (b[5] - b[4]) ** 2) ** 0.5
            c = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]
            cam = dict(pos=[c[0] + 0.3 * diag, c[1] - 1.9 * diag, c[2] + 0.6 * diag], foc=c, r=diag * (0.011 if SUF else 0.006))
        view = view_for()
        tube = Tube(Input=src, Radius=cam['r'], NumberofSides=20, Capping=1)
        disp = Show(tube, view); disp.Specular = 0.3; disp.Ambient = 0.15
        if mode == 'bin':
            ColorBy(disp, ('POINTS', 'bin'))
            lut = GetColorTransferFunction('bin'); lut.ApplyPreset('Turbo', True); lut.RescaleTransferFunction(540.0, 1709.0)
        elif mode == 'tad':
            ColorBy(disp, ('POINTS', 'tad'))
            lut = GetColorTransferFunction('tad'); lut.InterpretValuesAsCategories = 1
            ann, cols = ['-1', 'outside'], [0.8, 0.8, 0.8]
            for t in range(120):
                ann += [str(t), str(t)]; cols += list(PAL[t % len(PAL)])
            lut.Annotations = ann; lut.IndexedColors = cols
            pts = LegacyVTKReader(FileNames=[f'{V}/Cell{cell}_{tag}{SUF}_bnd.vtk'])
            g = Glyph(Input=pts, GlyphType='Sphere'); g.ScaleFactor = cam['r'] * 5; g.GlyphMode = 'All Points'
            gd = Show(g, view); ColorBy(gd, None); gd.AmbientColor = gd.DiffuseColor = [0.05, 0.05, 0.05]
        elif mode == 'ep':
            ColorBy(disp, None); disp.AmbientColor = disp.DiffuseColor = [0.82, 0.82, 0.82]; disp.Opacity = 0.55
            f = f'{V}/Cell{cell}_{tag}{SUF}_ep.vtk'
            if os.path.exists(f):
                pts = LegacyVTKReader(FileNames=[f])
                g = Glyph(Input=pts, GlyphType='Sphere'); g.ScaleFactor = cam['r'] * (4 if SUF else 7); g.GlyphMode = 'All Points'
                gd = Show(g, view); ColorBy(gd, ('POINTS', 'bin'))
                lut = GetColorTransferFunction('bin'); lut.InterpretValuesAsCategories = 1
                ann, cols = [], []
                for t in range(len(PAL)):
                    ann += [str(t), str(t)]; cols += list(PAL[t])
                lut.Annotations = ann; lut.IndexedColors = cols
        HideScalarBarIfNotNeeded(GetColorTransferFunction('bin'), view)
        view.CameraPosition = cam['pos']; view.CameraFocalPoint = cam['foc']; view.CameraViewUp = [0, 0, 1]
        view.CameraViewAngle = 30
        png = f'{out}/Cell{cell}_{tag}_{mode}{SUF}.png'
        SaveScreenshot(png, view, ImageResolution=[1100, 1100]); Delete(view); print('rendered', png)
