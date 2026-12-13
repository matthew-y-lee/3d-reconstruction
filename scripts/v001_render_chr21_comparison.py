"""v001: render the aligned chr21 structures (this run vs published) in ParaView with an identical
camera, tube radius and colour range (fragment id 351-1604), so the two images are comparable.
Usage: pvpython --force-offscreen-rendering scripts/v001_render_chr21_comparison.py <vtk> [<vtk> ...]
Writes <vtk>.png next to each file; the first file sets the camera for all.
"""
import sys
from paraview.simple import *
files = sys.argv[1:]
cam = None
for f in files:
    ResetSession()
    src = LegacyVTKReader(FileNames=[f]); src.UpdatePipeline()
    if cam is None:
        b = src.GetDataInformation().GetBounds()
        diag = ((b[1]-b[0])**2 + (b[3]-b[2])**2 + (b[5]-b[4])**2) ** 0.5
        c = [(b[0]+b[1])/2, (b[2]+b[3])/2, (b[4]+b[5])/2]
        cam = dict(pos=[c[0] + 0.3*diag, c[1] - 1.9*diag, c[2] + 0.6*diag], foc=c, r=diag*0.008)
    tube = Tube(Input=src, Radius=cam['r'], NumberofSides=24, Capping=1)
    view = CreateView('RenderView'); view.ViewSize = [1100, 1100]
    view.OrientationAxesVisibility = 0; view.Background = [1, 1, 1]
    try: view.UseColorPaletteForBackground = 0
    except AttributeError: pass
    disp = Show(tube, view); ColorBy(disp, ('POINTS', 'volume'))
    lut = GetColorTransferFunction('volume'); lut.ApplyPreset('Turbo', True)
    lut.RescaleTransferFunction(351.0, 1604.0)
    disp.Specular = 0.3; disp.Ambient = 0.15
    view.CameraPosition = cam['pos']; view.CameraFocalPoint = cam['foc']; view.CameraViewUp = [0, 0, 1]
    view.CameraParallelProjection = 0; view.CameraViewAngle = 30
    out = f[:-4] + '.png'
    SaveScreenshot(out, view, ImageResolution=[1100, 1100]); Delete(view); print('rendered', out)
