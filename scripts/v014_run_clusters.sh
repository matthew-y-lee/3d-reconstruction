#!/bin/bash
# v014: R6 per-pixel GAS/GAD matrices (v014_gene_matrices.py, SnapATAC2) and Seurat clustering (v014_cluster_seurat.R)
# = Fig. 2a,b of Wang et al. 2026. Needs v014_download_r6.sh and v014_env.sh to have finished.
# Submit from $WORK:  sbatch --dependency=afterok:<download>:<env> Tensor-FLAMINGO/scripts/v014_run_clusters.sh
#SBATCH --job-name=v014_clust
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v014_clusters_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
export TMPDIR="$WORK/tmp"
D="$WORK/data/spatial_atac_hic/R6"; O="$WORK/out/v014_r6"; mkdir -p "$O"
# GEO serves the tabix indexes gzipped; SnapATAC2 reads the fragment files themselves and does not need them
echo "start $(date) on $(hostname)"
source "$WORK/venv_v014/bin/activate"
python -u "$WORK/Tensor-FLAMINGO/scripts/v014_gene_matrices.py" --data "$D" --out "$O/matrices" --threads 8
deactivate
module load R/4.4.3
export R_LIBS_USER="$WORK/Rlib"
Rscript "$WORK/Tensor-FLAMINGO/scripts/v014_cluster_seurat.R" "$O/matrices" "$O"
echo "CLUSTERS_DONE $(date)"
