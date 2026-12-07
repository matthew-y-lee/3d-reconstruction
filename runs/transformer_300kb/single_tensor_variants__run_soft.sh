#!/bin/zsh
D="${TFL_EXT:-data}"; PY=${PYTHON:-python}
export PYTHONPATH="$D/pylib" MPLCONFIGDIR="$D/tmp/mplconfig"; L="$D/pipeline3/LRTC_low_res_contact_maps"
DNA="$D/genome/hg19/chr21_300kb_dna.npy"; V="$D/single_tensor_variants"
cd "$(dirname "$0")/../../src"
until grep -q "START DONE" "$V/run_start.log" && grep -q "DNA DONE" "$V/run_dna.log"; do sleep 30; done
run() { dir=$1; shift
  $PY -u sweep_single_tensor.py --sweep_dir "$V/$dir" --d_models 64 --heads 4 --k_folds 5 --parallel 3 --threads 2 -- \
    --inst_dir "$L/low_resolution_instrumented" --final "$L/low_resolution.npy" --res 300000 --split cells --epochs 40 "$@"; }
for n in 5 10; do
  run start$n/base --start_iter $n
  run start$n/pop_input --start_iter $n --pop input
  run start$n/dna --start_iter $n --dna "$DNA"
  run start$n/dna_pop_input --start_iter $n --dna "$DNA" --pop input
  run start$n/conv5 --start_iter $n --score_conv 5
  run start$n/conv5_pop_input --start_iter $n --score_conv 5 --pop input
done
echo SOFT DONE
