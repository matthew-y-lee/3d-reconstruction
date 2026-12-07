#!/bin/zsh
# v008 (local fallback to the v009 cluster run): when the chr18 and chr19 51-iteration lean ADMM runs (training
# targets and duals) have finished, train the global network on chr18 + chr19 + chr21 (no chr17: memory on this
# 8 GB machine), choose the layer count on chr20, test on chr22.
E="${TFL_EXT:-data}"
 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
cd "$(dirname "$0")/.."
LOG="$E/v008_multichrom_local.log"
echo "$(date) waiting for chr18 + chr19 ADMM-51" >> "$LOG"
for c in chr18 chr19; do
  until [ -f "$E/v006_admm_lean_iter51/${c}_30kb/high_resolution_instrumented/final_dual.npz" ]; do sleep 60; done
done
echo "$(date) start training on chr18,chr19,chr21" >> "$LOG"
${PYTHON:-python} -u scripts/v008_global_multichrom.py --train chr18,chr19,chr21 --val chr20 --test chr22 \
    --out_dir "$E/v008_multichrom_local" --threads 2 >> "$LOG" 2>&1
echo "$(date) V008DONE" >> "$LOG"
