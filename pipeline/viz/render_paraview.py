"""Render FLAMINGO .vtk structures with ParaView (headless).
Each chain is drawn as a tube coloured by genomic bin (blue = start of the q-arm,
red = telomere end), as in FLAMINGO's ParaView visualisation.
Usage: pvpython render_paraview.py <vtk dir> <png out dir>
"""
import glob, os, sys
from paraview.simple import *

vtk_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
for f in sorted(glob.glob(os.path.join(vtk_dir, '*.vtk'))):
    ResetSession()
    src = LegacyVTKReader(FileNames=[f])
    src.UpdatePipeline()
    b = src.GetDataInformation().GetBounds()
    diag = ((b[1] - b[0]) ** 2 + (b[3] - b[2]) ** 2 + (b[5] - b[4]) ** 2) ** 0.5
    n = src.GetDataInformation().GetNumberOfPoints()
    tube = Tube(Input=src, Radius=diag * (0.010 if n > 500 else 0.016), NumberofSides=24, Capping=1)
    view = CreateView('RenderView')
    view.ViewSize = [1000, 1000]
    view.OrientationAxesVisibility = 0
    view.Background = [1, 1, 1]
    try:
        view.UseColorPaletteForBackground = 0
    except AttributeError:
        pass
    disp = Show(tube, view)
    ColorBy(disp, ('POINTS', 'volume'))
    lut = GetColorTransferFunction('volume')
    lut.ApplyPreset('Turbo', True)
    disp.Specular = 0.3
    disp.Ambient = 0.15
    view.ResetCamera()
    view.CameraPosition = [b[0] + 0.5 * (b[1] - b[0]), b[2] - 2.2 * diag, b[4] + 0.5 * (b[5] - b[4]) + 0.6 * diag]
    view.CameraFocalPoint = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]
    view.CameraViewUp = [0, 0, 1]
    view.ResetCamera()
    out = os.path.join(out_dir, os.path.basename(f).replace('.vtk', '.png'))
    SaveScreenshot(out, view, ImageResolution=[1000, 1000], TransparentBackground=0)
    Delete(view)
    print('rendered', out, n, 'points')
