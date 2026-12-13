#!/bin/bash
# v018: delete the R6 SRA object (58.6 GB) once all 17 chunk jobs succeeded (user approved moving it before the merge,
# which reads only the chunk pairs files). Deletes only if every chunk_<t>.pairs.gz exists and passes gzip -t.
# Submit from $WORK:  sbatch --dependency=afterok:<chunk array> Tensor-FLAMINGO/scripts/v018_cleanup_sra.sh
#SBATCH --job-name=v018_clean
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=logs/v018_cleanup_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
O="$WORK/out/v018_r6_pairs"; S="$WORK/data/spatial_atac_hic/R6_raw/SRR35327743.sra"
for t in $(seq 0 16); do
  f="$O/chunk_$t.pairs.gz"
  [ -s "$f" ] || { echo "missing $f; SRA kept"; exit 1; }
  gzip -t "$f" || { echo "corrupt $f; SRA kept"; exit 1; }
  echo "ok $f"
done
ls -la "$S"; rm -f "$S"; echo "deleted $S $(date)"; df -h "$WORK" | tail -1
