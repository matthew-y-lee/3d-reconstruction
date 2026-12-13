#!/bin/bash
# v033: unrolled-network experiments on the mouse R6 ADMM runs (scripts/v033_mouse_unrolled.py), after v027 ADMM.
# Common split, shared with v034 (K562 fine-tuning, other session): train pool chr1-15, val chr16 + chr17 (K*),
# test chr18, chr19, chrX (X never seen by K562; report apart);
# tensors: the 7 cell-type tensors + class pseudobulk (the ones with saved ADMM iterates).
#   task 0  few_chrom_300  train chr13, chr14, chr15 (3 of the pool), all 8 tensors, 300 kb whole chromosomes
#   task 1  few_cell_300   train chr13-15, only IT-ET_Glut + OPC-Oligo (test on all 8: seen vs unseen cell types)
#   task 2  full_300       train chr1-15, all 8 tensors (benchmark); 16 random units per step
#   task 3  k562_v012_300  K562 network trained on 4 chromosomes (v012 package), no retraining
#   task 4  k562_full_300  K562 network trained on chr1-19 + 21 (v009 full run), no retraining
#   task 5  few_chrom_30   as 0 on the 30 kb Takei-window crops (6 Mb, 200 bins; K562's resolution)
#   task 6  full_30        as 2 on the crops
#   task 7  k562_v012_30   as 3 on the crops
#   task 8  k562_full_30   as 4 on the crops
#   task 9  few_rest_300   task 0's model applied to every chromosome it was not trained on (the shortcut use case)
#                          -- run after task 0:  sbatch --array=9 --dependency=afterok:<job>_0 ...
#   tasks 10-13  whole-chromosome 30 kb evaluation on the v036 references (out/v036_r6_admm30_ref: 7 cell-type
#                tensors; val chr16, chr17; "test" chr1 = final only, no ADMM-10/22; chr1 is in full_30's training pool
#                but only as crops, and outside few_chrom_30's): 10 few_chrom_30, 11 full_30, 12 k562_v012, 13 k562_full
#                -- 12,13 after v036; 10,11 also after tasks 5/6
# Outputs: out/v033_r6_unrolled/<name>/{model.pt,history.json,per_unit.tsv,summary.tsv}
#   sbatch --array=0-8 --dependency=afterany:<v027 admm array> Tensor-FLAMINGO/scripts/v033_run_experiments.sh
#SBATCH --job-name=v033_unrolled
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/v033_unrolled_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
source "$WORK/venv_tfl/bin/activate"
export TFL_EXT="$WORK/data" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
A="$WORK/out/v027_r6_admm"; O="$WORK/out/v033_r6_unrolled"; mkdir -p "$O"
VAL=chr16,chr17; TEST=chr18,chr19,chrX; FEW=chr13,chr14,chr15
FULL=chr1,chr2,chr3,chr4,chr5,chr6,chr7,chr8,chr9,chr10,chr11,chr12,chr13,chr14,chr15
REST=chr1,chr2,chr3,chr4,chr5,chr6,chr7,chr8,chr9,chr10,chr11,chr12,chr18,chr19,chrX
K012="$WORK/out/v033_k562_models/v012_global_model.pt"; KFULL="$WORK/out/v009_v008_full/model.pt"
RUN=(python -u "$WORK/Tensor-FLAMINGO/scripts/v033_mouse_unrolled.py" --admm_dir "$A" --assign "$A/assignments.tsv"
     --val_chroms "$VAL" --threads 8)
case $SLURM_ARRAY_TASK_ID in
  0) "${RUN[@]}" --res 300 --train_chroms $FEW  --test_chroms $TEST --out_dir "$O/few_chrom_300" ;;
  1) "${RUN[@]}" --res 300 --train_chroms $FEW  --train_tensors IT-ET_Glut,OPC-Oligo --test_chroms $TEST --out_dir "$O/few_cell_300" ;;
  2) "${RUN[@]}" --res 300 --train_chroms $FULL --units_per_step 16 --test_chroms $TEST --out_dir "$O/full_300" ;;
  3) "${RUN[@]}" --res 300 --model "$K012"  --test_chroms $TEST --out_dir "$O/k562_v012_300" ;;
  4) "${RUN[@]}" --res 300 --model "$KFULL" --test_chroms $TEST --out_dir "$O/k562_full_300" ;;
  5) "${RUN[@]}" --res 30  --train_chroms $FEW  --test_chroms $TEST --out_dir "$O/few_chrom_30" ;;
  6) "${RUN[@]}" --res 30  --train_chroms $FULL --units_per_step 16 --test_chroms $TEST --out_dir "$O/full_30" ;;
  7) "${RUN[@]}" --res 30  --model "$K012"  --test_chroms $TEST --out_dir "$O/k562_v012_30" ;;
  8) "${RUN[@]}" --res 30  --model "$KFULL" --test_chroms $TEST --out_dir "$O/k562_full_30" ;;
  9) "${RUN[@]}" --res 300 --model "$O/few_chrom_300/model.pt" --test_chroms $REST --out_dir "$O/few_rest_300" ;;
  10|11|12|13)
     W=(python -u "$WORK/Tensor-FLAMINGO/scripts/v033_mouse_unrolled.py" --admm_dir "$WORK/out/v036_r6_admm30_ref"
        --assign "$A/assignments.tsv" --res 30 --whole30 --val_chroms "$VAL" --test_chroms chr1 --threads 8)
     case $SLURM_ARRAY_TASK_ID in
       10) M="$O/few_chrom_30/model.pt"; N=few_chrom_30_whole ;;
       11) M="$O/full_30/model.pt";      N=full_30_whole ;;
       12) M="$K012";                    N=k562_v012_30_whole ;;
       13) M="$KFULL";                   N=k562_full_30_whole ;;
     esac
     "${W[@]}" --model "$M" --out_dir "$O/$N" ;;
  *) echo "no task $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac
echo "V033_DONE task $SLURM_ARRAY_TASK_ID $(date)"
