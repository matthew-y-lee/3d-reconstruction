#!/bin/zsh
D="${TFL_EXT:-data}"; PY=${PYTHON:-python}
export PYTHONPATH="$D/pylib" MPLCONFIGDIR="$D/tmp/mplconfig"; L="$D/pipeline3/LRTC_low_res_contact_maps"
cd "$(dirname "$0")/../../src"
until grep -q "ALL DONE" "$D/single_tensor_variants/run.log"; do sleep 30; done
run() { name=$1; shift
  $PY -u sweep_single_tensor.py --sweep_dir "$D/single_tensor_variants/start37/$name" --d_models 64 --heads 4 --k_folds 5 --parallel 3 --threads 2 -- \
    --inst_dir "$L/low_resolution_instrumented" --final "$L/low_resolution.npy" --res 300000 --split cells --epochs 40 --start_iter 37 "$@"; }
run base
run pop_input --pop input
run conv5 --score_conv 5
run conv5_pop_input --score_conv 5 --pop input
echo START DONE
