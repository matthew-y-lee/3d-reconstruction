#!/bin/bash
# v018: merge the R6 chunk pairs (v018_process_chunk.sh) into one file, deduplicating again across chunks within each
# barcode (PCR duplicates can fall in different spot chunks), then per-barcode statistics and the barcode-order check
# (v018_pixel_stats.py). Output: out/v018_r6_pairs/R6_SRR35327743.nodups.pairs.gz (readID column = pixel barcode).
# Submit from $WORK:  sbatch --dependency=afterok:<chunk array> Tensor-FLAMINGO/scripts/v018_merge_pairs.sh
#SBATCH --job-name=v018_merge
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/v018_merge_%j.log

set -euo pipefail
# pairtools reads/writes .gz through bgzip, which compute nodes lack: without it the first run (14280137) wrote an
# empty merged file and still exited 0. htslib provides bgzip; the pair count below now fails the job if empty.
module load htslib/1.17
command -v bgzip >/dev/null || { echo "bgzip not found"; exit 1; }
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
O="$WORK/out/v018_r6_pairs"; P="$WORK/venv_v018/bin"; T="$WORK/tmp/v018_merge"; mkdir -p "$T"
echo "start $(date); chunks: $(ls $O/chunk_*.pairs.gz | wc -l)"
"$P/pairtools" merge --nproc 8 --memory 16G --tmpdir "$T" "$O"/chunk_*.pairs.gz \
  | "$P/pairtools" dedup --max-mismatch 1 --extra-col-pair readID readID --output-stats "$O/R6_merged.dedup_stats.txt" \
      -o "$O/R6_SRR35327743.nodups.pairs.gz"
N=$(zcat "$O/R6_SRR35327743.nodups.pairs.gz" | grep -vc '^#' || true)
echo "merged pairs: $N"; [ "$N" -gt 0 ] || { echo "merged file has no pairs"; exit 1; }
"$P/python" -u "$WORK/Tensor-FLAMINGO/scripts/v018_pixel_stats.py" "$O/R6_SRR35327743.nodups.pairs.gz" \
  "$WORK/out/v014_r6/matrices/pixel_qc.tsv" "$O"
rm -rf "$T"
NP=$(zcat "$O/R6_SRR35327743.nodups.pairs.gz" | grep -vc '^#' || true)
echo "merged pairs: $NP"
[ "$NP" -gt 1000000 ] || { echo "merged file has too few pairs ($NP): failing"; exit 1; }
echo "V018_MERGE_DONE $(date)"
