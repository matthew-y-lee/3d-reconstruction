#!/bin/bash
# v034: test-split comparison (chr18, chr19, chrX) of every R6 surrogate against the final 150-iteration ADMM tensor.
#   task 0  v027 runs (300 kb whole chromosomes + 30 kb Takei crops; 8 iterate tensors + 42 random controls)
#   task 1  whole-chromosome 30 kb runs on chr18/19 (out/v034_r6_admm30; held-out wall time)
# Models: K562 v009 full (zero-shot), v034 fine-tuned (ft_300, ft_30, ft_pooled), v033 from scratch
# (out/v033_r6_unrolled/<name>/model.pt, K* from history.json); a missing model is skipped. Plus ADMM-10/22.
#   sbatch --dependency=afterany:<v034_ft>:14308023:14308009 Tensor-FLAMINGO/scripts/v034_eval_test.sh
#SBATCH --job-name=v034_eval
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --array=0-1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/v034_eval_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}; cd "$WORK"
export TFL_EXT="$WORK/data"
PY="$WORK/venv_tfl/bin/python -u $WORK/Tensor-FLAMINGO/scripts/v034_r6_finetune.py"
F="$WORK/out/v034_r6_finetune"; S="$WORK/out/v033_r6_unrolled"; A="$WORK/out/v027_r6_admm/assignments.tsv"
k=$SLURM_ARRAY_TASK_ID
if [ "$k" -eq 0 ]; then ROOT="$WORK/out/v027_r6_admm"; OUT="$F/eval_test"; NAMES="few_chrom_300 few_cell_300 full_300 few_chrom_30 full_30"
else ROOT="$WORK/out/v034_r6_admm30"; OUT="$F/eval_test_whole30"; NAMES="few_chrom_30 full_30"; fi
M="k562=$WORK/out/v009_v008_full/model.pt"
for f in ft_300 ft_30 ft_pooled; do [ -s "$F/$f/model.pt" ] && M="$M,$f=$F/$f/model.pt" || echo "skip $f"; done
for n in $NAMES; do [ -s "$S/$n/model.pt" ] && M="$M,scratch_$n=$S/$n/model.pt" || echo "skip scratch $n"; done
echo "task $k root $ROOT models $M host $(hostname) start $(date)"
$PY eval --root "$ROOT" --assign "$A" --models "$M" --split test --admm_early --threads 8 --out "$OUT"
echo "end $(date)"
