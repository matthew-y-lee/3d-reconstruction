#!/bin/bash
# v021: per-pixel ATAC insertion tracks of R6 at 30/100/300 kb (scripts/v021_atac_bins.py) -> $WORK/out/v021_r6_atac_bins/
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v021_run_atac_bins.sh
#SBATCH --job-name=v021_atac
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/v021_atac_bins_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
D="$WORK/data/spatial_atac_hic/R6"
source "$WORK/venv_tfl/bin/activate"
python -u "$WORK/Tensor-FLAMINGO/scripts/v021_atac_bins.py" \
    --frag "$D/GSM9228169_MBR6merge.fragments.tsv.gz" \
    --pos "$D/GSM9228169_MouseBrainR6_tissue_positions_list.csv.gz" \
    --sizes "$WORK/data/refs/mm10/mm10.chrom.sizes" \
    --pixels "$WORK/out/v017_r6_projection/v017_r6_pixel_celltypes.tsv" \
    --res 30000,100000,300000 --out "$WORK/out/v021_r6_atac_bins"
