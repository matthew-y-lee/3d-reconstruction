#!/usr/bin/env bash
# Redraw every figure and table that needs only this repository (no raw data, no ADMM runs, no cluster).
# Writes into output/ (overwriting the committed copies) and into output/redraw/ for the figures whose
# committed copy has a different file name. Afterwards `git status output/` shows what changed.
#
#   PYTHON=/path/to/python ./reproduce_figures.sh
#
# Byte-identical PNGs need matplotlib 3.10.x (the version the figures were drawn with). Newer matplotlib draws
# the same content with slightly different text placement. Figures 13 and 14 and the v011 redraw import torch.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export TFL_EXT=records MPLBACKEND=Agg
I=records/figures_review_2026-12-07/inputs
R=output/redraw
mkdir -p "$R"/fig07_09_10 "$R"/fig13

step() { echo "== $1"; shift; "$PY" "$@"; }

# Overview and Part D/E/F of the K562 review (v032 PDF / v043 deck figure numbers)
step "Fig 1   architecture lineage"            scripts/v032_k562_architecture_lineage.py $I output/v032_k562_architecture_lineage.png
step "Fig 17  ADMM in Tensor-FLAMINGO"         scripts/v019_fig_admm_pipeline.py
step "Fig 18  unrolled architecture"           scripts/v019_fig_architecture.py
step "Fig 19  how the architecture was found"  scripts/v019_fig_hparam_search.py
step "Fig 20  same-protocol comparison"        scripts/v019_fig_compare.py
step "Fig 21  first chromosome-split model"    scripts/v010_v008_train_val_curves.py
step "Fig 22  near vs all pairs"               scripts/v011_near_vs_all_diagnosis.py --plot_only
step "Fig 23-24 chromosome CV"                 scripts/v012_cv_summary.py
step "Fig 25  ADMM stopped early"              scripts/v019_fig_admm_benchmark.py
step "Fig 26-28 full-dataset model"            scripts/v025_plot_full_training.py $I/v009_full_history.json \
                                               --four $I/v009_4chrom_history.json --per_cell $I/v009_full_per_cell.tsv --out output
step "Fig 29  3 / 4 / 20 training chromosomes" scripts/v039_k562_training_set_comparison.py $I output/v039_k562_training_set_comparison.png
step "Fig 33  STORM and bulk Hi-C, chr21"      scripts/v042_fig_storm.py output/v042_fig_storm_chr21.png

# Part B (300 kb transformer surrogates), from the saved training histories
step "Fig 7, 9, 10 best transformer per group" src/plot_best.py --variants_dir records/single_tensor_es \
                                               --baselines $I/raw_input_baselines.json --out "$R"/fig07_09_10
step "Fig 13  step-model rollout"              scripts/v043_fig13_step_rollout.py $I/step_model_low_fold0_gated_pstart05_eval.json "$R"/fig13
step "Fig 14  cost vs ADMM"                    src/plot_efficiency.py $I/efficiency.json --out "$R"/pre_efficiency.png

# Later figures
step "v044    training-set size comparison"    scripts/v044_train_size_comparison.py --inputs $I
step "v045    Figure 33 as high-res JPEG"      scripts/v045_fig33_highres_jpeg.py
step "R6 class map (mouse)"                    scripts/v017_plot_classes.py output/v017_r6_pixel_celltypes.tsv "$R"/v017_r6_class_map.png

echo "done; see git status output/"
