#!/bin/bash
# v023: faithful 150-iteration Tensor-FLAMINGO ADMM (scripts/v006_admm_lean.py --r6_tensor) on every R6 tensor of
# out/v023_r6_metapixels/assignments.tsv: 7 cell-type metapixel tensors, the class pseudobulk tensor (slice = class)
# and 21 random mixed-type controls (3 per class, same slice count and sizes). One array task per tensor
# (task index = row of the sorted tensor list), each doing
#   300 kb: chr1-19, X whole chromosomes (backbone);
#   30 kb : the 20 Takei 2021 seqFISH+ windows (out/v023_r6_tensors/takei_windows_30kb.tsv, 6 Mb each) for the
#           optical comparison (neurons = IT-ET + NP-CT-L6b Glut, oligodendrocytes = OPC-Oligo, astrocytes = Astro-Epen).
# Whole-chromosome 30 kb ADMM for all 29 tensors is the expensive part (~1,000 job-hours) left to the mouse
# unrolled network. Outputs: out/v023_r6_admm/<tensor>/<chrom>_<res>kb[_crop..]/ (final X + final dual only).
#   sbatch --array=0-28 --dependency=afterok:<v023_build> Tensor-FLAMINGO/scripts/v023_run_admm.sh
#SBATCH --job-name=v023_admm
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v023_admm_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
source "$WORK/venv_tfl/bin/activate"
export TFL_EXT="$WORK/data" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
A="$WORK/out/v023_r6_metapixels/assignments.tsv"; D="$WORK/out/v023_r6_tensors"; O="$WORK/out/v023_r6_admm"
T=$(cut -f1 "$A" | tail -n +2 | sort -u | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$T" ] || { echo "no tensor for task $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID tensor $T host $(hostname) start $(date)"
RUN=(python -u "$WORK/Tensor-FLAMINGO/scripts/v006_admm_lean.py" --r6_tensor "$T" --r6_dir "$D" --r6_assign "$A"
     --max_iter 150 --dtype float32 --threads 4 --ckpt_every 0 --out_dir "$O")
for c in $(seq -f 'chr%g' 1 19) chrX; do
    "${RUN[@]}" --res 300000 --chrom "$c" | grep -E "I=|done"
done
tail -n +2 "$D/takei_windows_30kb.tsv" | while IFS=$'\t' read -r chrom start end loci cb lo hi rlo rhi; do
    "${RUN[@]}" --res 30000 --chrom "$chrom" --crop "$lo:$hi" | grep -E "I=|done"
done
echo "end $(date)"
