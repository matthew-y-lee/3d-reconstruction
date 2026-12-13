#!/bin/bash
# v034: R6 fine-tuning of the K562 unrolled network, and evaluation (scripts/v034_r6_finetune.py).
#   tasks 0-2  finetune from out/v009_v008_full/model.pt: 0 = 300 kb, 1 = 30 kb crops, 2 = pooled
#   task 3     K562 zero-shot on the val split (chr16-17; early check), ADMM-10/22 baselines
# Submit after the v027 ADMM array:
#   sbatch --dependency=afterany:14307969 Tensor-FLAMINGO/scripts/v034_run.sh
# The test comparison (all models incl. v033 scratch) is scripts/v034_eval_test.sh.
#SBATCH --job-name=v034_ft
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --array=0-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/v034_ft_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}; cd "$WORK"
export TFL_EXT="$WORK/data"   # v006_admm_lean reads cell_manifest.tsv at import
PY="$WORK/venv_tfl/bin/python -u $WORK/Tensor-FLAMINGO/scripts/v034_r6_finetune.py"
R="--root $WORK/out/v027_r6_admm --assign $WORK/out/v027_r6_admm/assignments.tsv --threads 8"
O="$WORK/out/v034_r6_finetune"; INIT="$WORK/out/v009_v008_full/model.pt"
k=$SLURM_ARRAY_TASK_ID
echo "task $k host $(hostname) start $(date)"
case $k in
0) $PY finetune $R --res 300 --init "$INIT" --out "$O/ft_300" ;;
1) $PY finetune $R --res 30 --init "$INIT" --out "$O/ft_30" ;;
2) $PY finetune $R --init "$INIT" --out "$O/ft_pooled" ;;
3) $PY eval $R --models k562=$INIT --split val --admm_early --out "$O/zeroshot" ;;
esac
echo "end $(date)"
