#!/bin/bash
# v027: faithful 150-iteration Tensor-FLAMINGO ADMM on the R6 groups defined by the assigned cell types
# (v017 Allen-class projection) plus random controls. Same per-tensor work as scripts/v023_run_admm.sh
# (300 kb chr1-19, X whole chromosomes; 30 kb on the 20 Takei 2021 windows), on 50 tensors:
#   v023 (out/v023_r6_metapixels/assignments.tsv): 7 cell-type tensors (slices = metapixels within the class),
#        1 class pseudobulk (slice = class), 21 random mixed-type controls (3 per class, same slice sizes);
#   v026 (out/v026_r6_atac_embeddings/assignments.tsv, kind sameclass_random only): 21 same-class random controls
#        (3 per class: the class's own pixels, randomly split into the same slice sizes). These do not depend on
#        any ATAC embedding; they test whether the within-class grouping matters beyond the class label.
# Cell-type and pseudobulk tensors also save the iterates/duals the v033 unrolled network trains on (see RUN below).
# Combined table: out/v027_r6_admm/assignments.tsv (written once before submission, see below).
# Needs the per-pixel contacts of out/v023_r6_tensors (v023_build_tensors.sh after the fixed v018 merge).
#   A=out/v027_r6_admm/assignments.tsv; mkdir -p out/v027_r6_admm
#   { cat out/v023_r6_metapixels/assignments.tsv; awk -F'\t' '$2=="sameclass_random"' out/v026_r6_atac_embeddings/assignments.tsv; } > $A
#   sbatch --array=0-49 --dependency=afterok:<v023_build> Tensor-FLAMINGO/scripts/v027_run_admm.sh
#SBATCH --job-name=v027_admm
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v027_admm_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
source "$WORK/venv_tfl/bin/activate"
export TFL_EXT="$WORK/data" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
O="$WORK/out/v027_r6_admm"; A="$O/assignments.tsv"; D="$WORK/out/v023_r6_tensors"
T=$(cut -f1 "$A" | tail -n +2 | sort -u | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$T" ] || { echo "no tensor for task $SLURM_ARRAY_TASK_ID"; exit 1; }
TOT=$(awk 'NR>1{s+=$2} END{print s+0}' "$D/pixels.tsv")
[ "$TOT" -gt 0 ] || { echo "no contacts in $D/pixels.tsv (rerun v023_build after the v018 merge)"; exit 1; }
KIND=$(awk -F'\t' -v t="$T" '$1==t{print $2; exit}' "$A")
echo "task $SLURM_ARRAY_TASK_ID tensor $T ($KIND) host $(hostname) start $(date)"
RUN=(python -u "$WORK/Tensor-FLAMINGO/scripts/v006_admm_lean.py" --r6_tensor "$T" --r6_dir "$D" --r6_assign "$A"
     --max_iter 150 --dtype float32 --threads 4 --ckpt_every 0 --out_dir "$O")
# v033: the cell-type and pseudobulk tensors also keep the iterates the unrolled network trains on (layer targets
# 2,5,10,14,19,25,32,40,50 + final) and the ADMM-stopped-early baselines (after 10 and 22 iterations = X_iter 9, 21),
# plus the duals at the layer targets. Random controls keep the final X only (disk).
if [ "$KIND" = celltype ] || [ "$KIND" = pseudobulk ]; then
    RUN+=(--snap_iters 2,5,9,10,14,19,21,25,32,40,50 --dual_iters 2,5,10,14,19,25,32,40,50)
fi
for c in $(seq -f 'chr%g' 1 19) chrX; do
    "${RUN[@]}" --res 300000 --chrom "$c" | grep -E "I=|done"
done
tail -n +2 "$D/takei_windows_30kb.tsv" | while IFS=$'\t' read -r chrom start end loci cb lo hi rlo rhi; do
    "${RUN[@]}" --res 30000 --chrom "$chrom" --crop "$lo:$hi" | grep -E "I=|done"
done
echo "end $(date)"
