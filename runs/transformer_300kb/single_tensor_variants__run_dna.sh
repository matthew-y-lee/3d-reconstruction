#!/bin/zsh
D="${TFL_EXT:-data}"; PY=${PYTHON:-python}
export PYTHONPATH="$D/pylib" MPLCONFIGDIR="$D/tmp/mplconfig"; L="$D/pipeline3/LRTC_low_res_contact_maps"
DNA="$D/genome/hg19/chr21_300kb_dna.npy"
cd "$(dirname "$0")/../../src"
run() { dir=$1; shift
  $PY -u sweep_single_tensor.py --sweep_dir "$D/single_tensor_variants/$dir" --d_models 64 --heads 4 --k_folds 5 --parallel 1 --threads 2 -- \
    --inst_dir "$L/low_resolution_instrumented" --final "$L/low_resolution.npy" --res 300000 --split cells --epochs 40 --dna "$DNA" "$@"; }
run dna
run dna_pop_input --pop input
run start37/dna --start_iter 37
run start37/dna_pop_input --start_iter 37 --pop input
echo DNA DONE
