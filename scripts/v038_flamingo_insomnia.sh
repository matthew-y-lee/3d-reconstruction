#!/bin/bash
# v038: Tensor-FLAMINGO 3D structures on the 20 Takei windows for the R6 tensors used in the Takei comparison, from the
# ADMM completions (v027 30 kb windows + 300 kb whole-chromosome backbone; pseudobulk from the depth-rescaled v037).
# One array task per tensor; each loops over the 20 windows: v038_flamingo_window_inputs.py (IF/PD per slice), then
# v038_flamingo_window.R (backbone 300 kb, intra-domain 30 kb, assembled). Inputs are deleted after the structures are
# written; structures kept: out/v038_r6_flamingo/<tensor>/<chrom>/{window.json,struct/Cell_<k>.txt}. Resumable
# (existing Cell_<k>.txt are skipped; a window with all structures is skipped).
# Tensors (index): 0-3 cell-type IT-ET_Glut NP-CT-L6b_Glut OPC-Oligo Astro-Epen; 4 pseudobulk (v037);
#   5-16 random-mix controls ctrl_<class>_r0..2; 17-28 same-class random <class>_sameclass_rand0..2.
#   sbatch --array=0-28 Tensor-FLAMINGO/scripts/v038_flamingo_insomnia.sh
#SBATCH --job-name=v038_flamingo
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v038_flamingo_%A_%a.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
source "$WORK/venv_tfl/bin/activate"
module load R/4.4.3
# the R build's curl needs OPENSSL_3.2 (system libssl is older); without it PSOCK clusters (FLAMINGO) fail
export LD_LIBRARY_PATH="$WORK/lib_openssl:$LD_LIBRARY_PATH"
export R_LIBS_USER="$WORK/Rlib_tfl:$WORK/Rlib" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TFL_EXT="$WORK/data"
S="$WORK/Tensor-FLAMINGO/scripts"
CLS=(IT-ET_Glut NP-CT-L6b_Glut OPC-Oligo Astro-Epen)
T=("${CLS[@]}" pseudobulk)
for c in "${CLS[@]}"; do for r in 0 1 2; do T+=("ctrl_${c}_r$r"); done; done
for c in "${CLS[@]}"; do for r in 0 1 2; do T+=("${c}_sameclass_rand$r"); done; done
t=${T[$SLURM_ARRAY_TASK_ID]}
if [ "$t" = pseudobulk ]; then R="$WORK/out/v037_r6_pseudobulk/pseudobulk"; else R="$WORK/out/v027_r6_admm/$t"; fi
O="$WORK/out/v038_r6_flamingo/$t"; mkdir -p "$O"
echo "task $SLURM_ARRAY_TASK_ID tensor $t source $R host $(hostname) start $(date)"
tail -n +2 "$WORK/out/v023_r6_tensors/takei_windows_30kb.tsv" | while IFS=$'\t' read -r chrom start end loci cb lo hi rlo rhi; do
    D="$O/$chrom"
    if [ -f "$D/window.json" ] && [ ! -d "$D/high" ]; then echo "$chrom done"; continue; fi
    python -u "$S/v038_flamingo_window_inputs.py" --run300 "$R/${chrom}_300kb/high_resolution_instrumented" \
        --run30 "$R/${chrom}_30kb_crop${lo}-${hi}/high_resolution_instrumented" \
        --windows "$WORK/out/v023_r6_tensors/takei_windows_30kb.tsv" --chrom "$chrom" --out "$O" </dev/null
    # FLAMINGO opens PSOCK clusters on a port drawn from runif() + clock right after set.seed(k): tasks sharing a node
    # can draw the same port ("creation of server socket failed"). Transient; retry after a random pause (resumes at
    # the first missing slice).
    for try in 1 2 3 4 5 6; do
        if Rscript "$S/v038_flamingo_window.R" "$D" 4 </dev/null 2>"$D/r_err.txt" | tail -2; then break; fi
        echo "$chrom: R failed (try $try): $(grep -m1 -A1 Error "$D/r_err.txt" | tr '\n' ' ')"; sleep $((RANDOM % 40 + 5))
    done
    n=$(python -c "import json;print(json.load(open('$D/window.json'))['slices'])")
    m=$(ls "$D/struct" | grep -c '^Cell_.*\.txt$' || true)
    if [ "$m" -eq "$n" ]; then rm -rf "$D/low" "$D/high" "$D/r_err.txt"; else echo "WARNING $chrom: $m of $n structures"; fi
done
echo "end $(date)"
