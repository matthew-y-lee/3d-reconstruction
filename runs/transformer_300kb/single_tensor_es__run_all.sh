#!/bin/zsh
# All architectures x input groups, retrained with: Adam (no weight decay), lr 1e-3, gradient clipping
# (max-norm 1.0), LR halved after 2 stalled epochs, early stopping with patience 6 (min_delta 1e-3) on an
# early-stopping set of training cells (validation cells are only scored), max 60 epochs.
D="${TFL_EXT:-data}"; PY=${PYTHON:-python}
export PYTHONPATH="$D/pylib" MPLCONFIGDIR="$D/tmp/mplconfig"; L="$D/pipeline3/LRTC_low_res_contact_maps"
DNA="$D/genome/hg19/chr21_300kb_dna.npy"; E="$D/single_tensor_es"
cd "$(dirname "$0")/../../src"
run() { dir=$1; shift
  $PY -u sweep_single_tensor.py --sweep_dir "$E/$dir" --d_models 64 --heads 4 --k_folds 5 --parallel 3 --threads 2 -- \
    --inst_dir "$L/low_resolution_instrumented" --final "$L/low_resolution.npy" --res 300000 --split cells \
    --epochs 60 --optimizer adam --clip 1.0 --patience 6 --min_delta 1e-3 --es_set inner \
    --lr_schedule plateau --lr_patience 2 "$@"; }
for g in raw 10 5 37; do
  if [ $g = raw ]; then p=""; S=(); else p="start$g/"; S=(--start_iter $g); fi
  run ${p}base $S
  run ${p}pop_input $S --pop input
  run ${p}dna $S --dna "$DNA"
  run ${p}dna_pop_input $S --dna "$DNA" --pop input
  run ${p}conv5 $S --score_conv 5
  run ${p}conv5_pop_input $S --score_conv 5 --pop input
  echo "GROUP $g DONE"
done
echo ALL DONE
