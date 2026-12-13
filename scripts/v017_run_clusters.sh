#!/bin/bash
# v017: R6 Fig. 2a,b clustering per the paper's Methods with Seurat 5.1.0 (v017_cluster_paper.R).
# Needs v017_env_seurat51.sh, v014 matrices (out/v014_r6/matrices) and v015 cell types.
# Submit from $WORK:  sbatch --dependency=afterok:<env> Tensor-FLAMINGO/scripts/v017_run_clusters.sh
#SBATCH --job-name=v017_clust
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/v017_clusters_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
export TMPDIR="$WORK/tmp"
module load R/4.4.3
export R_LIBS_USER="$WORK/Rlib"
LIB51="$WORK/Rlib_seurat51" Rscript "$WORK/Tensor-FLAMINGO/scripts/v017_cluster_paper.R" "$WORK/out/v014_r6/matrices" \
  "$WORK/out/v015_r6_projection/v015_r6_pixel_celltypes.tsv" "$WORK/out/v017_r6_paper"
echo "V017_CLUSTERS_DONE $(date)"
