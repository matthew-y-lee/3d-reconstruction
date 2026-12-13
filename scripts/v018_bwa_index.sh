#!/bin/bash
# v018: bwa index of mm10 (UCSC, md5-checked, uploaded from the Mac) restricted to chr1-19, X, Y, M, for aligning the
# R6 Spatial-ATAC-Hi-C reads. Also writes mm10.chrom.sizes for pairtools.
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v018_bwa_index.sh
#SBATCH --job-name=v018_idx
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/v018_bwa_index_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
R="$WORK/data/refs/mm10"; cd "$R"
module load bwa/0.7.17 samtools/1.7
echo "start $(date) on $(hostname)"
zcat mm10.fa.gz | awk 'BEGIN{keep=0} /^>/{c=substr($1,2); keep=(c ~ /^chr([0-9]+|X|Y|M)$/)} keep' > mm10_main.fa
samtools faidx mm10_main.fa
cut -f1,2 mm10_main.fa.fai > mm10.chrom.sizes; cat mm10.chrom.sizes | tr '\n' ' '; echo
bwa index -a bwtsw -p mm10_main mm10_main.fa
echo "V018_INDEX_DONE $(date)"; ls -la
