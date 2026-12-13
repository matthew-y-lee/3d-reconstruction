#!/bin/bash
# v036: whole-chromosome 30 kb faithful ADMM (150 iterations, scripts/v006_admm_lean.py --r6_tensor) on the 7 R6
# cell-type metapixel tensors (v023) for two small chromosomes (chr16, chr17) and one large one (chr1): the 30 kb
# reference that v027 (30 kb only on 200-bin Takei windows) and v034 (chr18/19, 6 runs, timing) do not give.
# Uses: (1) checks the mouse networks' whole-chromosome 30 kb inference against real ADMM (networks see 30 kb only on
# windows); (2) ADMM-vs-network wall time at full size, chr1 being the largest mouse problem (N = 6,516); (3) ADMM
# stopped after 10 / 22 iterations as baselines (snapshots 9 and 21; chr16/17 only, to save disk).
# chr16/17 are the shared v033/v034 validation chromosomes (never trained on); chr1 is a training chromosome at
# 300 kb and in its 30 kb Takei window only.
# Array index -> (tensor, chrom): 0-13 = 7 tensors x chr16, chr17; 14-20 = 7 tensors x chr1. Submit as two arrays:
#   sbatch --array=0-13  -c 16 --mem=48G --time=1-00:00:00 --dependency=afterok:<v023_build> Tensor-FLAMINGO/scripts/v036_admm30_reference.sh
#   sbatch --array=14-20 -c 32 --mem=96G --time=3-00:00:00 --dependency=afterok:<v023_build> Tensor-FLAMINGO/scripts/v036_admm30_reference.sh
# Output: out/v036_r6_admm30_ref/<tensor>/<chrom>_30kb/ (final X, final dual, iter_log.csv with seconds per iteration).
# Resumable (checkpoint every 5 iterations; --requeue for burst preemption).
#SBATCH --job-name=v036_admm30ref
#SBATCH --account=free
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/v036_admm30ref_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
source "$WORK/venv_tfl/bin/activate"
NT=${SLURM_CPUS_PER_TASK:-16}
export TFL_EXT="$WORK/data" OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
TENSORS=(IT-ET_Glut OPC-Oligo CNU-LGE_GABA Astro-Epen CNU-HYa_GABA NP-CT-L6b_Glut LSX_GABA)
k=$SLURM_ARRAY_TASK_ID
if [ "$k" -lt 14 ]; then T=${TENSORS[$((k % 7))]}; C=$([ "$k" -lt 7 ] && echo chr16 || echo chr17); SNAP=(--snap_iters 9,21)
else T=${TENSORS[$((k - 14))]}; C=chr1; SNAP=(); fi
echo "task $k tensor $T chrom $C threads $NT host $(hostname) start $(date)"
python -u "$WORK/Tensor-FLAMINGO/scripts/v006_admm_lean.py" --r6_tensor "$T" --r6_dir "$WORK/out/v023_r6_tensors" \
    --r6_assign "$WORK/out/v023_r6_metapixels/assignments.tsv" --res 30000 --chrom "$C" \
    --max_iter 150 --dtype float32 --threads "$NT" --ckpt_every 5 ${SNAP[@]+"${SNAP[@]}"} \
    --out_dir "$WORK/out/v036_r6_admm30_ref"
echo "end $(date)"
