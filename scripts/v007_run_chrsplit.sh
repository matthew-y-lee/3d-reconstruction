#!/bin/zsh
# v007: after the v005 window generator finishes, (1) train global-network fold 4 on chr21 (v004 script; val = its
# held-out cells) and, in parallel, run 22 float32 ADMM iterations on chr22 for the early-stopped ADMM baselines;
# (2) evaluate train/val (chr21) and test (chr22); (3) finish the chr21 5-fold run (fold 3) and its OOF evaluation.
E="${TFL_EXT:-data}"
PY=${PYTHON:-python}
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
cd "$(dirname "$0")/.."
LOG="$E/v007_chrsplit.log"
echo "$(date) waiting for the v005 generator" >> "$LOG"
while pgrep -f v005_generate_30kb_windows.sh > /dev/null; do sleep 60; done
echo "$(date) start" >> "$LOG"
[ -f "$E/v004_nn30kb/global_K10_dualfit/fold4/model.pt" ] || scripts/v004_run_global_folds.sh 4 &
$PY -u scripts/v006_admm_lean.py --chrom chr22 --out_dir "$E/v006_admm_lean_iter22" --max_iter 22 \
    --snap_iters 0,1,2,4,6,9,13,18 --threads 2 --ckpt_every 0 > "$E/v006_admm_lean_iter22_chr22.log" 2>&1 &
wait
echo "$(date) fold 4 and chr22 ADMM-22 done" >> "$LOG"
$PY -u scripts/v007_global_chrsplit_eval.py >> "$LOG" 2>&1
echo "$(date) chrsplit eval done" >> "$LOG"
scripts/v004_run_global_folds.sh 3
$PY -u scripts/v004_global_eval.py >> "$LOG" 2>&1
$PY -u scripts/v004_global_split_metrics.py >> "$LOG" 2>&1
echo "$(date) V007DONE" >> "$LOG"
