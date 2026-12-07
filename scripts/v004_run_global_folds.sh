#!/bin/zsh
# v004: global unrolled t-SVT network, folds 1-4 (fold 0 already run), sequentially, 2 threads.
cd "$(dirname "$0")/.."
D="${TFL_EXT:-data}/v004_nn30kb/global_K10_dualfit"
folds=(${@:-1 2 3 4}); [ $# -eq 0 ] && folds=(1 2 3 4)
for f in $folds; do
  mkdir -p "$D/fold$f"
  ${PYTHON:-python} scripts/v004_global_unrolled.py \
    --out_dir "$D/fold$f" --fold $f --targets 2,5,10,14,19,25,32,40,50,149 --steps 60 --dual_fit --save_pred \
    > "$D/fold$f/run.log" 2>&1
done
echo ALLDONE > "$D/ALLDONE"
