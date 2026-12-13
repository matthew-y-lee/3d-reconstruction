"""v043: redraw Figure 13 of the K562 review (pre_step_model_rollout) from the step model's saved eval.json, using
the plotting code of src/train_step_model.py (its first figure, rollout_vs_iteration). No torch needed for this part.
    python v043_fig13_step_rollout.py RUN_DIR/eval.json OUT_DIR
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import train_step_model as T  # noqa: E402

ev = json.load(open(sys.argv[1]))
for k in ('rollout', 'onestep', 'copy', 'cellmean'):          # JSON keys are strings; the plot sorts iterations
    ev[k] = {int(n): v for n, v in ev[k].items()}
try:
    T.plots(sys.argv[2], None, ev, None, None, None, None, None, None)
except TypeError:                                            # later figures need the training history and maps
    pass
print('wrote', os.path.join(sys.argv[2], 'rollout_vs_iteration.png'))
