#!/bin/bash
# v018: one spot-range chunk of R6 run SRR35327743 -> barcoded Hi-C pairs. Array task t covers spots
# [t*CHUNK+1, (t+1)*CHUNK]; 641,160,354 spots / 40 M = 17 tasks (0-16). Running a subset of tasks = downsampling.
#   fastq-dump (sra-tools, spot range, interleaved) | v018_extract_reads.py (linkers, barcode, Tn5 ME trimming)
#   bwa mem -5SP (Hi-C mode) on mm10 chr1-19,X,Y,M
#   pairtools parse (--walks-policy 5unique, MAPQ >= 30, readID -> barcode) | sort | dedup within barcode
# Output per chunk: out/v018_r6_pairs/chunk_<t>.pairs.gz (+ stats). The paper used runHiC (bwa + pairtools) on the
# whole library; this is the same aligner/parser family with standard 4DN Hi-C settings.
# Submit from $WORK:  sbatch --array=0-16 Tensor-FLAMINGO/scripts/v018_process_chunk.sh
#SBATCH --job-name=v018_chunk
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/v018_chunk_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
t=${SLURM_ARRAY_TASK_ID}; CHUNK=${CHUNK:-40000000}; TOTAL=641160354
lo=$(( t*CHUNK + 1 )); hi=$(( (t+1)*CHUNK )); [ $hi -gt $TOTAL ] && hi=$TOTAL
SRA="$WORK/data/spatial_atac_hic/R6_raw/SRR35327743.sra"
REF="$WORK/data/refs/mm10"; O="${OUT:-$WORK/out/v018_r6_pairs}"; mkdir -p "$O"   # OUT/CHUNK overridable for a test
T="$WORK/tmp/v018_chunk_${SLURM_ARRAY_JOB_ID}_$t"; rm -rf "$T"; mkdir -p "$T"
[ -s "$O/chunk_$t.pairs.gz" ] && { echo "chunk $t done already"; exit 0; }
SRATK=$(ls -d "$WORK"/tools/sratoolkit.*-alma_linux64 | tail -1)
module load bwa/0.7.17
cut -f1 "$WORK/out/v014_r6/matrices/pixel_qc.tsv" | tail -n +2 > "$T/wl.txt"
echo "chunk $t spots $lo-$hi start $(date) on $(hostname)"
"$SRATK/bin/fastq-dump" --split-spot -Z -N $lo -X $hi "$SRA" \
  | "$WORK/venv_v018/bin/python" -u "$WORK/Tensor-FLAMINGO/scripts/v018_extract_reads.py" --whitelist "$T/wl.txt" --out "$T/r"
echo "extracted $(date)"
bwa mem -5SP -t 16 "$REF/mm10_main" "$T/r_R1.fastq.gz" "$T/r_R2.fastq.gz" 2> "$T/bwa.log" \
  | "$WORK/venv_v018/bin/pairtools" parse --min-mapq 30 --walks-policy 5unique --max-inter-align-gap 30 \
      --drop-sam --drop-seq --readid-transform 'readID.rsplit(":", 1)[-1]' --chroms-path "$REF/mm10.chrom.sizes" \
      --output-stats "$T/parse_stats.txt" \
  | "$WORK/venv_v018/bin/pairtools" sort --nproc 8 --memory 16G --tmpdir "$T" \
  | "$WORK/venv_v018/bin/pairtools" dedup --max-mismatch 1 --extra-col-pair readID readID --output-stats "$T/dedup_stats.txt" \
      -o "$T/chunk.pairs.gz"
echo "aligned/parsed/deduplicated $(date)"
cp "$T/r_extract_stats.tsv" "$O/chunk_$t.extract_stats.tsv"; cp "$T/parse_stats.txt" "$O/chunk_$t.parse_stats.txt"
cp "$T/dedup_stats.txt" "$O/chunk_$t.dedup_stats.txt"; mv "$T/chunk.pairs.gz" "$O/chunk_$t.pairs.gz"
rm -rf "$T"
echo "V018_CHUNK_DONE $t $(date)"; grep -E "^(total|total_mapped|total_dups|total_nodups|cis|trans|cis_10kb\+)\s" "$O/chunk_$t.dedup_stats.txt"
