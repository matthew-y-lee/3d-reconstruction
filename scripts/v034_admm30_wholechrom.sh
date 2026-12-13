#!/bin/bash
# v034: whole-chromosome 30 kb ADMM on two R6 test chromosomes for a few tensors: the wall-time comparison that matters
# for using the network instead of ADMM (v027 runs 30 kb only on 200-bin Takei crops), and extra 30 kb test problems for
# scripts/v034_r6_finetune.py eval (test chromosomes only, never trained on). Snapshots 9 and 21 = ADMM stopped after
# 10 / 22 iterations. Array index -> (tensor, chrom) below.
#   sbatch --array=0-5 --dependency=afterok:<v023_build> Tensor-FLAMINGO/scripts/v034_admm30_wholechrom.sh
#SBATCH --job-name=v034_admm30
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/v034_admm30_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
source "$WORK/venv_tfl/bin/activate"
export TFL_EXT="$WORK/data" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
JOBS=(IT-ET_Glut:chr19 OPC-Oligo:chr19 ctrl_IT-ET_Glut_r2:chr19 IT-ET_Glut:chr18 OPC-Oligo:chr18 IT-ET_Glut_sameclass_rand2:chr19)
J=${JOBS[$SLURM_ARRAY_TASK_ID]}; T=${J%%:*}; C=${J##*:}
echo "task $SLURM_ARRAY_TASK_ID tensor $T chrom $C host $(hostname) start $(date)"
python -u "$WORK/Tensor-FLAMINGO/scripts/v006_admm_lean.py" --r6_tensor "$T" --r6_dir "$WORK/out/v023_r6_tensors" \
    --r6_assign "$WORK/out/v027_r6_admm/assignments.tsv" --res 30000 --chrom "$C" --max_iter 150 --dtype float32 \
    --threads 8 --ckpt_every 10 --snap_iters 9,21 --out_dir "$WORK/out/v034_r6_admm30" | grep -E "I=|done|iter (0|9|21|49|99|149) "
echo "end $(date)"
