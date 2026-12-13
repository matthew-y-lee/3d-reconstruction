#!/bin/bash
# v015: BICCN slice-6 reference GAS (v015_biccn_gene_matrix.py) and projection of R6 pixels onto it
# (v015_project_biccn.R) = Fig. 2e,f of Wang et al. 2026. Needs v015_download_biccn_slice6.sh and v014_run_clusters.sh.
# Submit from $WORK:  sbatch --dependency=afterok:<download>:<v014 clusters> Tensor-FLAMINGO/scripts/v015_run_projection.sh
#SBATCH --job-name=v015_proj
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/v015_projection_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
export TMPDIR="$WORK/tmp"
B="$WORK/data/biccn_atac"; O="$WORK/out/v015_r6_projection"; mkdir -p "$O"
echo "start $(date) on $(hostname)"
source "$WORK/venv_v014/bin/activate"
python -u "$WORK/Tensor-FLAMINGO/scripts/v015_biccn_gene_matrix.py" --h5ad_dir "$B/slice6" \
  --meta "$B/metadata/zu2023_SI2_cell_metadata.txt" --out "$O/reference_gas" --frac 0.1
deactivate
module load R/4.4.3
export R_LIBS_USER="$WORK/Rlib"
Rscript "$WORK/Tensor-FLAMINGO/scripts/v015_project_biccn.R" "$O/reference_gas" "$WORK/out/v014_r6/matrices" \
  "$WORK/out/v014_r6/v014_r6_pixel_clusters.tsv" "$O"
echo "PROJECTION_DONE $(date)"
