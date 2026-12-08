#!/bin/bash
# v009: full 150-iteration faithful ADMM (scripts/v006_admm_lean.py, float32, CPU) at 30 kb for K562 chr1-chr19
# on Columbia's Insomnia cluster (CPU nodes: 2 x 40-core Xeon 8460Y+, 512 GB+). One Slurm job per chromosome
# (array index = chromosome number), so the scheduler spreads them over whatever cores are free. A single ADMM
# solve is sequential across iterations; within a job the eigendecompositions use --cpus-per-task threads.
# Every chromosome also keeps the global-network training targets: X snapshots at 2,5,10,14,19,25,32,40,50 and the
# dual at every iteration (v008_global_multichrom.py --admm_dir; final = the last snapshot). Snapshots of chr1-16
# take ~170 GB in total: delete them once the full-dataset network has read them, keep the finals.
#
# Submit from $WORK (your project storage directory: full tensors stay there),
# one array per size group, resources on the command line:
#   sbatch --array=1-7   -c 32 --mem=64G --time=4-00:00:00 Tensor-FLAMINGO/scripts/v009_admm_chr1_19_insomnia.sh
#   sbatch --array=8-12  -c 24 --mem=48G --time=3-00:00:00 Tensor-FLAMINGO/scripts/v009_admm_chr1_19_insomnia.sh
#   sbatch --array=13-19 -c 16 --mem=32G --time=2-00:00:00 Tensor-FLAMINGO/scripts/v009_admm_chr1_19_insomnia.sh
# Partition burst (14-day limit, preemptible by lab QoS): --requeue restarts a preempted task from its checkpoint.
# Resumable: v006 writes checkpoint_<chrom>.pt every 5 iterations; resubmitting a task continues from it, and a
# finished chromosome (final_dual.npz present) is skipped.
# Memory: dense X float32 + ~9 complex N x N slices (chr1, N = 8309: ~11 GB) and the float64 input build (~11 GB).
#
#SBATCH --job-name=v009_admm
#SBATCH --account=free
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/v009_admm_chr%a_%A.log

set -euo pipefail
WORK=${WORK:-${SLURM_SUBMIT_DIR:-$PWD}}
CHR=chr${SLURM_ARRAY_TASK_ID}
NT=${SLURM_CPUS_PER_TASK:-16}
export TFL_EXT="$WORK/data"            # cell_manifest.tsv + gen_test/raw (contact cache for chr1-22)
export OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT
source "$WORK/venv_tfl/bin/activate"
EXTRA=(--snap_iters 2,5,10,14,19,25,32,40,50 --save_dual)

echo "host $(hostname)  chrom $CHR  threads $NT  start $(date)"
python -u "$WORK/Tensor-FLAMINGO/scripts/v006_admm_lean.py" \
    --chrom "$CHR" --out_dir "$WORK/out/v009_admm_150" \
    --max_iter 150 --dtype float32 --device cpu --threads "$NT" --ckpt_every 5 ${EXTRA[@]+"${EXTRA[@]}"}
echo "end $(date)"
