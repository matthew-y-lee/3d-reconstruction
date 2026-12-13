#!/bin/bash
# v015: BICCN mouse brain snATAC-seq atlas (Zu et al. 2023 Nature 624:378, GEO GSE246791), dissection slice 6
# (16 samples, 6A-6H, 10.79 GB): the reference Wang et al. 2026 (Spatial-ATAC-Hi-C) used for projecting mouse brain R6
# pixels (Fig. 2e,f). Files: SnapATAC2 h5ad with per-cell fragments, after doublet removal ("rm_dlt").
# Downloads to $WORK/data/biccn_atac/slice6, checks each size against the GEO file list, gzip-tests, decompresses.
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v015_download_biccn_slice6.sh
#SBATCH --job-name=v015_dl
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/v015_download_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
D="$WORK/data/biccn_atac/slice6"; mkdir -p "$D"; cd "$D"
LIST=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE246nnn/GSE246791/suppl/filelist.txt
curl -s --retry 5 "$LIST" | awk -F'\t' '$2 ~ /_6[A-H]_rm_dlt\.h5ad\.gz$/ {print $2"\t"$4}' > files.tsv
echo "$(wc -l < files.tsv) files, $(awk '{s+=$2} END {printf "%.2f GB", s/1e9}' files.tsv); start $(date) on $(hostname)"
download() {   # name size
  local f=$1 n=$2 gsm=${1%%_*}
  local url="https://ftp.ncbi.nlm.nih.gov/geo/samples/${gsm:0:7}nnn/$gsm/suppl/$f"
  local h5=${f%.gz}
  if [ -s "$h5" ]; then echo "have $h5"; return; fi
  for t in 1 2 3 4 5; do
    curl -s -C - --retry 5 -o "$f" "$url" || true
    [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" = "$n" ] && break
    echo "retry $t $f"; sleep 30
  done
  [ "$(stat -c %s "$f")" = "$n" ] || { echo "SIZE MISMATCH $f"; return 1; }
  gzip -t "$f" && gunzip "$f" && echo "ok $h5 $(stat -c %s "$h5")"
}
export -f download
# 4 transfers at a time (GEO allows several connections per client)
xargs -P 4 -L 1 bash -c 'download "$0" "$1"' < files.tsv
ls -l *.h5ad | awk '{s+=$5} END {printf "decompressed %.2f GB in %d files\n", s/1e9, NR}'
echo "DOWNLOAD_DONE $(date)"
