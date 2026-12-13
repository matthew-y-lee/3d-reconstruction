#!/bin/zsh
# v005: continue the Colab 30 kb window-problem run locally (same generator, same seeds, same folder).
# chr1 is first in --chroms all, so the cell filter (>= 7 cis contacts on chr1) keeps the same 32 cells
# as Colab, and the 30 existing chr1 problems are skipped (identical problem IDs). Faithful mode only and
# no trajectories, to fit the external drive (the windows drawn do not depend on either setting).
E="${TFL_EXT:-data}"
W=${1:-3}
cd "$(dirname "$0")/.."
PYTHONPATH="$E/pylib" ${PYTHON:-python} -u src/generate_training_data.py \
  --dataset k562_snhic --data_dir "$E/gen_test/raw" --out_dir "$E/problems_colab/problems" \
  --chroms all --tasks windows --n_windows 30 --window_sizes 128,192,256 \
  --modes faithful --traj_fraction 0 --min_cell_contacts 7 --workers $W \
  >> "$E/problems_colab/v005_generate.log" 2>&1
