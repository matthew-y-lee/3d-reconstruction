#!/bin/bash
# v018: raw Spatial-ATAC-Hi-C reads of mouse brain R6 (GSM9228169 / SRX30428684), only the larger of its two runs,
# SRR35327743 (641 M spots, NovaSeq X; read 1 = 151 bp genomic end, read 2 = 22 bp + barcode B + linker 1 + barcode A +
# linker 2 + Tn5 ME + ~34 bp genomic). The second run (SRR39414620, 37 GB) is skipped to save space.
# Source: the NCBI SRA object on the AWS open-data bucket (58.6 GB, 16 parallel ranges); the ENA
# fastq.gz mirror stalled on compute nodes (<1 MB/s, connections froze). Converted to FASTQ later in spot-range
# chunks (v018 extraction), which also allows processing a subset of spots (downsampling). No Slurm mail on this job.
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v018_download_r6_reads.sh
#SBATCH --job-name=v018_dl
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=logs/v018_download_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
D="$WORK/data/spatial_atac_hic/R6_raw"; mkdir -p "$D"; cd "$D"
U=https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR35327743/SRR35327743
S=58560584846; f=SRR35327743.sra
echo "start $(date) on $(hostname)"
rm -f SRR35327743_*.fastq.gz*                                   # partial ENA attempts
# one connection gives only 2-4 MB/s on compute nodes: 16 parallel byte ranges, each resumable; an earlier single-stream
# partial file becomes part 0's head when it is shorter than one range
NP=16; step=$(( (S + NP - 1) / NP ))
if [ "$(stat -c %s $f 2>/dev/null || echo 0)" != "$S" ]; then
  if [ -s $f ] && [ ! -e $f.part0 ]; then h=$(stat -c %s $f); [ $h -gt $step ] && h=$step; head -c $h $f > $f.part0; fi
  rm -f $f
  for k in $(seq 0 $((NP-1))); do
    lo=$((k*step)); hi=$(( (k+1)*step - 1 )); [ $hi -ge $S ] && hi=$((S-1)); want=$((hi-lo+1))
    ( for try in $(seq 1 20); do
        have=$(stat -c %s $f.part$k 2>/dev/null || echo 0); [ "$have" -ge "$want" ] && break
        /usr/bin/curl -fsS --retry 5 --retry-delay 20 --speed-limit 200000 --speed-time 120 -r $((lo+have))-$hi $U >> $f.part$k || echo "part $k try $try stopped"
      done ) &
  done
  wait
  for k in $(seq 0 $((NP-1))); do cat $f.part$k; done > $f && rm -f $f.part*
fi
[ "$(stat -c %s $f)" = "$S" ] || { echo "size mismatch $f"; exit 1; }
echo "$f ok, $(stat -c %s $f) bytes $(date)"
echo "V018_DOWNLOAD_DONE $(date)"; df -h "$D" | tail -1
