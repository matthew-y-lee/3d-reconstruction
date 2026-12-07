#!/bin/bash
# v014: download the Spatial-ATAC-Hi-C mouse brain R6 sample (Wang et al. 2026, Nat Methods 23:2015; GEO GSM9228169
# in GSE307620, mm10) to Insomnia project storage, check sizes against GEO's file list, and show the first lines of
# the Hi-C and ATAC fragment files (format check: does the Hi-C file keep both ends of a contact?).
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v014_download_r6.sh
#SBATCH --job-name=v014_dl
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v014_download_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
D="$WORK/data/spatial_atac_hic/R6"; mkdir -p "$D"; cd "$D"
BASE=https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9228nnn/GSM9228169/suppl
# name  expected size in bytes (GEO filelist.txt)
FILES="GSM9228169_MouseBrainR6_metadata.json.gz 262
GSM9228169_MouseBrainR6_scalefactors_json.json.gz 194
GSM9228169_MouseBrainR6_tissue_positions_list.csv.gz 15102
GSM9228169_MouseBrainR6_tissue_lowres_image.png.gz 149545
GSM9228169_MouseBrainR6_tissue_hires_image.png.gz 1688749
GSM9228169_MBR6merge.fragments.tsv.gz.tbi.gz 1146200
GSM9228169_MBR6merge.hic.fragments.sorted.header.tsv.gz.tbi.gz 1116080
GSM9228169_MBR6merge.hic.fragments.sorted.header.tsv.gz 2469467225
GSM9228169_MBR6merge.fragments.tsv.gz 2219237716"
echo "start $(date) on $(hostname)"
echo "$FILES" | while read -r f size; do
  for try in 1 2 3; do
    curl -sS -L -C - --retry 5 -o "$f" "$BASE/$f" && break || { echo "retry $try $f"; sleep 30; }
  done
  got=$(stat -c %s "$f")
  if [ "$got" != "$size" ]; then echo "SIZE MISMATCH $f: got $got expected $size"; exit 1; fi
  echo "ok $f $got"
done
for f in *.gz; do gzip -t "$f" && echo "gzip ok $f"; done
echo "== Hi-C fragments, first lines"; zcat GSM9228169_MBR6merge.hic.fragments.sorted.header.tsv.gz | head -25 || true
echo "== ATAC fragments, first lines"; zcat GSM9228169_MBR6merge.fragments.tsv.gz | grep -v '^#' | head -5 || true
echo "== positions"; zcat GSM9228169_MouseBrainR6_tissue_positions_list.csv.gz | head -5 || true
zcat GSM9228169_MouseBrainR6_metadata.json.gz; echo; zcat GSM9228169_MouseBrainR6_scalefactors_json.json.gz; echo
echo "DOWNLOAD_DONE $(date)"
