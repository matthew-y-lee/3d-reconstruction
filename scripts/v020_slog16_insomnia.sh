#!/bin/bash
# v020: convert the chr1-chr19 v009 ADMM snapshots (iterations 2..50; not the final 149, not the duals) to float16
# slog with scripts/v020_snapshots_to_slog16.py: about half the space (~90 GB freed), network training targets
# unchanged bit for bit, so a future network can be trained without rerunning the ADMM.
# Runs after the full-dataset training job, which reads the float32 snapshots layer by layer while it runs:
#   sbatch --dependency=afterok:<training job> Tensor-FLAMINGO/scripts/v020_slog16_insomnia.sh
#SBATCH --job-name=v020_slog16
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/v020_slog16_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
source "$WORK/venv_tfl/bin/activate"
D=()
for c in $(seq 1 19); do D+=("$WORK/out/v009_admm_150/chr${c}_30kb/high_resolution_instrumented"); done
du -sh "$WORK/out/v009_admm_150"
python -u "$WORK/Tensor-FLAMINGO/scripts/v020_snapshots_to_slog16.py" --check_full --inst "${D[@]}"
du -sh "$WORK/out/v009_admm_150"
