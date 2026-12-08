#!/bin/bash
# v009: train the v008 global unrolled network on Insomnia (CPU node, 32 threads) once the chr17-chr19
# 150-iteration ADMM runs of v009_admm_chr1_19_insomnia.sh have finished: train chr17 + chr18 + chr19 + chr21,
# val chr20 (chooses K*), test chr22. chr17-19 targets/duals/final from $WORK/out/v009_admm_150; chr21 = pipeline
# run; chr20/chr22 finals = Colab tensors.
# Submit from $WORK, <A> = the job id of the chr13-19 array:
#   sbatch --dependency=afterok:<A>_17:<A>_18:<A>_19 Tensor-FLAMINGO/scripts/v009_train_v008_insomnia.sh
#SBATCH --job-name=v009_v008
#SBATCH --account=free
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/v009_v008_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
export TFL_EXT="$WORK/data" TFL_OUT="$WORK/out/v009_v008_tables"
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
mkdir -p "$TFL_OUT"
source "$WORK/venv_tfl/bin/activate"
echo "host $(hostname) start $(date)"
python -u "$WORK/Tensor-FLAMINGO/scripts/v008_global_multichrom.py" --device cpu --threads 32 \
    --train chr17,chr18,chr19,chr21 --val chr20 --test chr22 \
    --admm_dir "$WORK/out/v009_admm_150" --out_dir "$WORK/out/v009_v008_multichrom"
echo "end $(date)"
