#!/bin/zsh
# v004: 5-fold 30 kb surrogate training, folds sequentially, 2 threads.
cd "$(dirname "$0")/.."
D="${TFL_EXT:-data}/v004_nn30kb/ctx300_pop_W128"
for f in 0 1 2 3 4; do
  ${PYTHON:-python} scripts/v004_train_30kb.py \
    --out_dir "$D/fold$f" --fold $f --epochs 30 --patience 5 --threads 2 > "$D/fold$f.log" 2>&1
done
echo ALLDONE > "$D/ALLDONE"
