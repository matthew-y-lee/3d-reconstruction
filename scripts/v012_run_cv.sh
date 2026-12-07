#!/bin/zsh
# v012: chromosome-level 4-fold cross-validation of the v008 global network over chr18, chr19, chr20, chr21.
# 1. 51-iteration lean ADMM on chr20 (snapshots at the v008 targets + duals) so chr20 can be trained on.
# 2. Fold f: validate on one of chr18/19/20/21, train on the other three; test chr22 (held out from every fold).
# 3. Final model: train on all four, then pick the layer count from the mean validation curve of the folds (v012_cv_summary.py).
E="${TFL_EXT:-data}"
 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
LOG="$E/v012_cv.log"
echo "$(date) waiting for v011" >> "$LOG"
while pgrep -f v011_near_vs_all >/dev/null; do sleep 30; done
if [ ! -f "$E/v006_admm_lean_iter51/chr20_30kb/high_resolution_instrumented/final_dual.npz" ]; then
  echo "$(date) chr20 ADMM-51" >> "$LOG"
  $PY -u scripts/v006_admm_lean.py --chrom chr20 --out_dir "$E/v006_admm_lean_iter51" --max_iter 51 \
      --snap_iters 2,5,10,14,19,25,32,40 --save_dual --threads 2 --ckpt_every 10 >> "$E/v006_admm_lean_iter51_chr20.log" 2>&1 \
      || { echo "$(date) chr20 ADMM FAILED" >> "$LOG"; exit 1; }
fi
ALL=(chr18 chr19 chr20 chr21)
for v in $ALL; do
  D="$E/v012_cv/val_$v"
  [ -f "$D/tables/v008_multichrom_summary.tsv" ] && continue
  mkdir -p "$D/tables"
  tr=$(echo ${ALL:#$v} | tr ' ' ',')
  echo "$(date) fold val=$v train=$tr" >> "$LOG"
  TFL_OUT="$D/tables" $PY -u scripts/v008_global_multichrom.py --train $tr --val $v --test chr22 \
      --out_dir "$D" --threads 2 >> "$LOG" 2>&1 || { echo "$(date) fold $v FAILED" >> "$LOG"; exit 1; }
done
D="$E/v012_cv/final_all4"
if [ ! -f "$D/tables/v008_multichrom_summary.tsv" ]; then
  mkdir -p "$D/tables"
  echo "$(date) final model train=chr18,chr19,chr20,chr21 (val slot chr21 = in-train, not used for selection)" >> "$LOG"
  TFL_OUT="$D/tables" $PY -u scripts/v008_global_multichrom.py --train chr18,chr19,chr20,chr21 --val chr21 --test chr22 \
      --out_dir "$D" --threads 2 >> "$LOG" 2>&1 || echo "$(date) final model FAILED (folds still usable)" >> "$LOG"
fi
$PY scripts/v012_cv_summary.py >> "$LOG" 2>&1
echo "$(date) V012DONE" >> "$LOG"
