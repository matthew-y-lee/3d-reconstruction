#!/bin/bash
# v017: class-level projection of R6 pixels onto BICCN slice 6 with Seurat 5.1.0 (v017_project_class.R).
# Needs v015 reference_gas, v014 matrices, v017 clusters and the Allen taxonomy CSV in data/biccn_atac/metadata.
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v017_run_projection.sh
#SBATCH --job-name=v017_proj
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/v017_projection_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
module load R/4.4.3
export R_LIBS_USER="$WORK/Rlib"
LIB51="$WORK/Rlib_seurat51" Rscript "$WORK/Tensor-FLAMINGO/scripts/v017_project_class.R" \
  "$WORK/out/v015_r6_projection/reference_gas" "$WORK/out/v014_r6/matrices" \
  "$WORK/out/v017_r6_paper/v017_r6_pixel_clusters.tsv" \
  "$WORK/data/biccn_atac/metadata/allen_WMB_taxonomy_20231215_membership_pivoted.csv" "$WORK/out/v017_r6_projection"
echo "V017_PROJECTION_DONE $(date)"
