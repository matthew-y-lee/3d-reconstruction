#!/bin/bash
# Inputs read from local disk (small); all outputs written to the external drive.
set -euo pipefail
LOCAL="${TFL_LOCAL:-K562_run}"
D="${TFL_EXT:-data}"
PY=${PYTHON:-python}
echo "[$(date)] LRTC low-res (re-run with per-iteration dual saving)"
$PY src/LRTC_instrumented.py \
  -i $LOCAL/pipeline3/lowres_contact_maps_transformed \
  -o "$D/pipeline3/LRTC_low_res_contact_maps" -s low_resolution \
  -max_iter 150 -n_core 6 --snapshot_iters all --state_iters 0,10,25,50,75,100,125 \
  > "$D/logs/02_lrtc_low.log" 2>&1
echo "[$(date)] LRTC high-res start"
$PY src/LRTC_instrumented.py \
  -i $LOCAL/pipeline3/highres_contact_maps_transformed \
  -o "$D/pipeline3/LRTC_high_res_contact_maps" -s high_resolution \
  -max_iter 150 -n_core 6 --snapshot_iters all --state_iters 50,125 \
  > "$D/logs/03_lrtc_high.log" 2>&1
echo "[$(date)] extract high-res FLAMINGO inputs"
$PY -I pipeline/extract_gz.py -i "$D/pipeline3/LRTC_high_res_contact_maps/high_resolution.npy" \
  -o "$D/pipeline3/high_res_contact_maps_FLAMINGO" > "$D/logs/04_extract_high.log" 2>&1
echo "[$(date)] package dataset"
$PY -I pipeline/package_dataset.py "$D/pipeline3" "$D/cell_manifest.tsv" "$D/training_data" > "$D/logs/05_package.log" 2>&1
echo "[$(date)] FLAMINGO reconstruction"
Rscript pipeline/reconstruct.R "$D/pipeline3" chr21 300000 30000 6 > "$D/logs/06_flamingo.log" 2>&1
echo "[$(date)] all done"
