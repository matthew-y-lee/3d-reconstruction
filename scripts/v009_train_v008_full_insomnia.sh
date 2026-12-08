#!/bin/bash
# v009: full-dataset global network (v008 method) on Insomnia, CPU: train chr1-chr19 + chr21 (all cells), val chr20
# (chooses K*), test chr22. Targets/duals/finals of chr1-19 from the v009 150-iteration ADMM runs
# ($WORK/out/v009_admm_150), chr21 = pipeline run, chr20/chr22 finals = Colab tensors. Compare with the 4-chromosome
# run (v009_train_v008_insomnia.sh, train chr17+18+19+21): chr22 test near 0.837, ADMM 22 iterations 0.845.
# Memory, all chromosomes in one process (sum of N^2 ~ 4.9e8): eigenvectors ~39 GB + fp16 targets ~19 GB + new X
# ~37 GB + transients (chr1 FFT ~11 GB) -> ~120 GB; 256 G requested.
# Submit from $WORK after the chr1-7 ADMM array <A> (the other chromosomes are finished):
#   sbatch --dependency=afterok:<A> Tensor-FLAMINGO/scripts/v009_train_v008_full_insomnia.sh
#SBATCH --job-name=v009_v008full
#SBATCH --account=free
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/v009_v008full_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
export TFL_EXT="$WORK/data" TFL_OUT="$WORK/out/v009_v008_full_tables"
export OMP_NUM_THREADS=64 MKL_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64
mkdir -p "$TFL_OUT"
source "$WORK/venv_tfl/bin/activate"
CH=$(seq -s, -f 'chr%g' 1 19)
echo "host $(hostname) start $(date)  train $CH,chr21"
python -u "$WORK/Tensor-FLAMINGO/scripts/v008_global_multichrom.py" --device cpu --threads 64 \
    --train "$CH,chr21" --val chr20 --test chr22 \
    --admm_dir "$WORK/out/v009_admm_150" --admm_chroms "$CH" --out_dir "$WORK/out/v009_v008_full"
echo "end $(date)"
