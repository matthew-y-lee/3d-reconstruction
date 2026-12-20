# Reproducing the figures

This is the reviewer's guide. For every figure it gives the script, the exact command, and what that command reads.
Figure numbers are those of the K562 review (`output/v032_k562_figure_review.pdf` and the editable deck
`output/v043_k562_figures_editable/v043_k562_figures_editable.pptx`, which use the same numbering). Later figures are
named by their version (`v044`, `v045`). The mouse R6 figures are at the end.

Every figure falls into one of three tiers:

| tier | needs | how |
|---|---|---|
| **A. repository only** | Python, this checkout | `./reproduce_figures.sh` (about 2 min) |
| **B. data root** | the raw K562 data and the ADMM runs under `$TFL_EXT` | the commands in the tables below |
| **C. cluster** | a Slurm cluster (the runs used Columbia Insomnia) | the `*_insomnia.sh` / `v0NN_run_*.sh` job scripts |

Tier A redraws the figure from the small result tables and training histories in `records/`, which is laid out like
the data root. Tiers B and C regenerate those records first.

## 1. Environment

```bash
pip install -r requirements.txt     # numpy, scipy, torch (CPU), matplotlib, pandas
```

- The figures were drawn with **Python 3.10, numpy 2.2, scipy 1.15, matplotlib 3.10.9**.
  - With matplotlib 3.10.x, tier-A redraws are byte-identical to the committed PNGs. Checked for Figures 1, 26–29 and 33, `v044` and `v045`.
  - Newer matplotlib draws the same content with small differences in text placement.
- Training used torch 2.14–2.15 (CPU). The cluster environment is built by `scripts/v009_env_cpu.sh`.
- R ≥ 4.3 with the upstream Tensor-FLAMINGO R code. See the [README](README.md#setup) for the clone and the one-line patch.
- ParaView 6.2 (`pvpython`) is needed only for the 3D renders (Figures 5, 15, 16 and 30–32).
- HOMER 5.1 with hg19 is needed only for the CTCF motif panels (Figures 15 and 16).

## 2. Tier A: redraw from this repository

```bash
PYTHON=python ./reproduce_figures.sh
git status output/          # which committed figures changed (none with matplotlib 3.10.x)
```

Figures whose committed copy lives in the review bundle rather than in `output/` are written to `output/redraw/`.

## 3. Data root (tiers B and C)

Set `TFL_EXT` to a folder holding the following. Scripts default to `./data`.

| path under `$TFL_EXT` | what | made by |
|---|---|---|
| `gen_test/raw/` | K562 snHi-C contacts: GEO **GSE80006**, 19 cells listed in `pipeline/cell_manifest.tsv`, hg19 | `src/generate_training_data.py --dataset k562_snhic` |
| `pipeline3/LRTC_{low,high}_res_contact_maps/` | upstream Tensor-FLAMINGO run on chr21, 300 kb and 30 kb, every ADMM snapshot and dual saved | `pipeline/run_highres_chain.sh` with `src/LRTC_instrumented.py` |
| `high_resolution_chr{17..22}.npy` | final 150-iteration 30 kb ADMM tensors | Colab: `output/v005_lrtc_fullchrom_gpu.ipynb` (built by `scripts/v005_build_fullchrom_gpu_notebook.py`) |
| `v006_admm_lean_iter51/<chr>_30kb/`, `v006_admm_lean_iter22/chr22_30kb/` | shorter ADMM runs with snapshots at the layer targets | `scripts/v006_admm_lean.py --max_iter 51 --snap_iters 2,5,10,14,19,25,32,40 --save_dual` |
| cluster `$WORK/out/v009_admm_150/chr*_30kb/` | 150-iteration ADMM for chr1–19 at 30 kb, snapshots in float16 slog | `scripts/v009_admm_chr1_19_insomnia.sh`, then `scripts/v020_slog16_insomnia.sh` |
| `v005_benchmarks/K562_chr21-28-30Mb.csv` | STORM traces (Bintu et al. 2018) | [BogdanBintu/ChromatinImaging](https://github.com/BogdanBintu/ChromatinImaging/tree/master/Data) |
| `v005_benchmarks/k562_bulk_chr21_30kb_KR.npy` | K562 bulk Hi-C, chr21, 30 kb, KR | `scripts/v005_benchmark_papers.py` streams it from GSE63525 `K562_combined_30.hic` |
| `predictions/30kb/K562_snHi-C/` | published K562 chr21 structures | the upstream Tensor-FLAMINGO repository |

### Training the networks (what the figures evaluate)

| model | command | time |
|---|---|---|
| 4-fold chromosome CV + final chr18–21 model (`output/v012_global_model.pt`) | `scripts/v012_run_cv.sh`, then `scripts/v013_global_model.py pack` | about 8–9 h, 2 CPU threads |
| 4-chromosome and full 20-chromosome models (`output/models/v009_*_pkg.pt`) | `scripts/v009_train_v008_insomnia.sh`, `scripts/v009_train_v008_full_insomnia.sh` (cluster) | about 1 day, 64 threads |
| 3-chromosome model (Figure 21) | `scripts/v008_run_multichrom.sh` | a few hours |
| use a trained model | `python scripts/v013_global_model.py predict --pkg output/models/v009_full_pkg.pt --chrom chr22 --out X.npy --check` | 3–5 min |

## 4. Figure → script → inputs

**Tier** says how far back you must go. *A* means `./reproduce_figures.sh` redraws it. `I` = `records/figures_review_2026-12-07/inputs`.

### Overview and Part A: the reference pipeline

| # | figure (file) | command | reads | tier |
|---|---|---|---|---|
| 1 | every surrogate architecture (`v032_k562_architecture_lineage.png`) | `scripts/v032_k562_architecture_lineage.py $I out.png` | `I/` | A |
| 2 | ADMM over iterations, 300 kb (`pre_lrtc_progression_300kb`) | `pipeline/viz/plot_lrtc_progression.py`, `pipeline/viz/verify_and_density.py` | `pipeline3/LRTC_low_res_contact_maps/.../snapshots` | B |
| 3 | ADMM over iterations, 30 kb (`pre_lrtc_progression_30kb`) | as Figure 2, 30 kb | `pipeline3/LRTC_high_res_contact_maps/.../snapshots`. Only 28 of 150 snapshots survive, so the deck uses raster crops (`output/v043_k562_figures_editable/panels/_raster`) | B (rerun ADMM) |
| 4 | FLAMINGO backbone completion (`pre_flamingo_progression_300kb`) | `pipeline/viz/flamingo_backbone_instrumented.R` → `pipeline/viz/plot_flamingo_progression.py` | FLAMINGO inputs from the 300 kb run | B |
| 5 | FLAMINGO 3D, Cell 1 (`pre_flamingo_3d_progression_cell1`) | `pipeline/viz/export_vtk.R` → `pvpython pipeline/viz/render_paraview.py` → `pipeline/viz/montage_3d.py` | backbone traces, final and published structures | B |
| 6 | this run vs published chr21 structures (`v001_chr21_comparison_Cell1.png`) | `scripts/v001_export_chr21_comparison.R` → `v001_render_chr21_comparison.py` → `v001_chr21_comparison_figure.py 1` | final structures, `predictions/30kb/K562_snHi-C` | B |

### Part B: transformer surrogates at 300 kb

| # | figure | command | reads | tier |
|---|---|---|---|---|
| 7, 10 | best transformer, raw input / from ADMM X₁₀ (`pre_arch_best_*`) | `src/plot_best.py --variants_dir records/single_tensor_es --baselines $I/raw_input_baselines.json --out D` (`arch_*.png`) | `records/single_tensor_es/*/d64_h4_L4/fold*/history.json` | A |
| 8 | population information is what helps (`pre_single_tensor_population_variants`) | `scripts/v043_fig8_population_variants.py OUT` | `$TFL_EXT/single_tensor_variants/` and `single_tensor_sweep/` histories. It checks itself against the original `summary.csv` | B |
| 9 | train vs val curves, best per group (`pre_single_tensor_es_best_curves`) | `src/plot_best.py` as for 7 (`best_curves.png`) | as 7. The repository keeps the raw-input and X₁₀ groups. The X₅ and X₃₇ rows are in `I/single_tensor_es_best_summary.csv` only | A (2 of 4 groups) |
| 11 | dropout × weight decay (`pre_single_tensor_reg_grid`) | `src/plot_reg.py --reg_dir D/single_tensor_reg --es_dir D/single_tensor_es --baselines $I/raw_input_baselines.json --out D` | the regularisation runs (`src/sweep_single_tensor.py`); table `I/single_tensor_reg_summary.csv` | B |
| 12 | more training data does not help (`pre_single_tensor_extra_vs_none`) | `src/build_extra_crops.py` over 33 extra problems (`src/generate_training_data.py`), then `src/train_single_tensor.py` | the extra-crop runs | B |
| 13 | learned multi-iteration step cannot be chained (`pre_step_model_rollout`) | `scripts/v043_fig13_step_rollout.py $I/step_model_low_fold0_gated_pstart05_eval.json D`; to retrain, `src/train_step_model.py` | `I/step_model_*_eval.json` | A |
| 14 | cost of a forward pass vs ADMM (`pre_efficiency`) | `src/plot_efficiency.py $I/efficiency.json --out D/pre_efficiency.png`; to re-benchmark, `src/bench_efficiency.py` | `I/efficiency.json` | A |

The 300 kb runs themselves: `runs/transformer_300kb/*.sh` (`src/sweep_single_tensor.py` → `src/train_single_tensor.py`).

### Part C: 3D structures from the 300 kb surrogate tensors

| # | figure | command | reads | tier |
|---|---|---|---|---|
| 15 | FLAMINGO on network 300 kb tensors: TADs, CTCF (`v002_nn_flamingo_tads_ctcf.png`) | `scripts/v002_predict_surrogate_tensors.py`, FLAMINGO per cell, `v002_call_tads.py`, `v002_structure_metrics.py`, `v002_homer_ctcf.py`, `v002_ctcf_gc_control.py`, `v002_export_backbone_vtk.R`, `v002_render_backbones.py`, `v002_figures.py` | best 300 kb networks; HOMER hg19. Tables in `output/v002_*.tsv` | B |
| 16 | 30 kb Tensor-FLAMINGO on network backbones (`v003_tflamingo_30kb.png`) | `scripts/v003_tflamingo_30kb.R`, `v003_call_tads_30kb.py`, `v003_structure_metrics_30kb.py`, `v003_homer_ctcf_30kb.py`, `v003_figures.py` | ADMM 30 kb chr21 map, v002 backbones | B |

### Part D: the unrolled ADMM network at 30 kb

| # | figure | command | reads | tier |
|---|---|---|---|---|
| 17 | where ADMM sits in Tensor-FLAMINGO (`v019_fig5_admm_in_tflamingo.png`) | `scripts/v019_fig_admm_pipeline.py` | none (diagram and timings) | A |
| 18 | the unrolled network (`v019_fig1_architecture.png`) | `scripts/v019_fig_architecture.py` | `output/v012_global_model.pt`, `records/v012_cv` | A |
| 19 | how the architecture was found (`v019_fig3_hparam_search.png`) | `scripts/v019_run_sweep.sh` (`v019_unrolled_300kb.py`), then `scripts/v019_fig_hparam_search.py` | `records/v019_300kb/`, `records/v004_nn30kb/`, `records/v012_cv` | A |
| 20 | unrolled vs transformer surrogates (`v019_fig2_architecture_comparison.png`) | `scripts/v019_unrolled_30kb_protocol.py`, then `scripts/v019_fig_compare.py` | `records/single_tensor_es`, `records/v004_nn30kb`, `records/v019_300kb` | A |
| 21 | first chromosome-split model (`v010_v008_train_val_curves.png`) | `scripts/v008_run_multichrom.sh`, then `scripts/v010_v008_train_val_curves.py` | `records/v008_multichrom_local/history.json` | A |
| 22 | why near pairs score high (`v011_near_vs_all_by_band.png`) | `scripts/v011_near_vs_all_diagnosis.py` (`--plot_only` redraws from the TSV) | `output/v011_near_vs_all_by_band.tsv`; full run needs chr18/chr22 tensors | A |
| 23–24 | 4-fold chromosome CV (`v012_cv_curves.png`, `v012_cv_loss_curves.png`) | `scripts/v012_run_cv.sh`, then `scripts/v012_cv_summary.py` | `records/v012_cv/*/history.json` | A |
| 25 | network vs ADMM stopped early (`v019_fig4_admm_benchmark.png`) | `scripts/v019_fig_admm_benchmark.py` | `records/v006_admm_lean_iter22`, `records/v012_cv`, `records/v019_300kb` | A |
| 26–28 | full-dataset model (`v025_k562_full_{training,per_chrom,layers}.png`) | cluster: `scripts/v009_admm_chr1_19_insomnia.sh` → `v020_slog16_insomnia.sh` → `v009_train_v008_full_insomnia.sh`; then `scripts/v025_plot_full_training.py $I/v009_full_history.json --four $I/v009_4chrom_history.json --per_cell $I/v009_full_per_cell.tsv --out output` | `I/v009_*` | A (redraw), C (retrain) |
| 29 | 3, 4 or 20 training chromosomes (`v039_k562_training_set_comparison.png`) | `scripts/v039_k562_training_set_comparison.py $I out.png` | `I/v008_local_3chrom_history.json`, `I/v009_{4chrom,full}_history.json`, `I/v012_cv_*` | A |

### Part E: 3D structures from the full network, test chr22

The detailed protocol is in [docs/K562_VALIDATION.md](docs/K562_VALIDATION.md). Network tensor:
`v013_global_model.py predict --chrom chr22`. 300 kb ADMM: `v035_lowres_admm.py`. FLAMINGO inputs:
`v035_write_flamingo_inputs.py`. Structures: `Rscript v035_tflamingo_chr22.R <cell> 2` for cells 1–19.

| # | figure | command | reads | tier |
|---|---|---|---|---|
| 30 | network vs ADMM-150 structures, best and worst cell (`v035_fig1_structures_best_worst.png`) | `v035_structures_chr22.py $(seq 1 19)`; `pvpython v035_render_paraview.py bin <dir> 1 12`; `v035_fig1_structures.py <dir> out.png` | structures, renders; table `output/v035_structure_agreement_chr22.tsv` | B |
| 31 | shared TADs (`v035_fig2_shared_tads.png`) | `v035_tads_chr22.py`; `v035_fig2_tads.py plot 1186 1334 1 <render> out --genes <bed>` | `output/v035_tads_chr22*.tsv` (the 202 MB `v035_tads_chr22.npz` is not included) | B |
| 32 | enhancer–promoter contacts vs CRISPRi (`v035_fig3_ep_contacts.png`) | `v035_contacts_chr22.py`, `v035_ep_chr22.py`, `V035_CELLS=1,12 v035_fig3_ep.py` (downloads refGene, ChromHMM, the EngreitzLab benchmark and the hg38→hg19 chain) | `output/v035_ep_*.tsv`, `output/v035_contacts_chr22.tsv` | B |

### Part F: validation against imaging and bulk Hi-C, chr21

| # | figure | command | reads | tier |
|---|---|---|---|---|
| 33 | structures vs STORM and bulk Hi-C (`v042_fig_storm_chr21.png`) | `scripts/v042_fig_storm.py out.png`. Full pipeline: `v013 predict` → `v035_write_flamingo_inputs.py` → `Rscript v042_tflamingo_chr21.R` → `v042_storm_chr21.py` (about 25 min) | `output/v042_storm_chr21_{summary,per_cell}.tsv`, `output/v042_storm_chr21.npz` | A (redraw), B (rescore) |

### Part G slides and the editable deck (v043)

| item | command | reads |
|---|---|---|
| chr22 TAD list, STORM and network-vs-ADMM slides | `scripts/v043_extra_slides.py --tads_dir <v035 dir> --genes <active TSS bed> --out D` | v035 TAD calls |
| per-panel SVGs | `scripts/v043_panel_export.py --export_dir D -- <plotting script> [args]`. It runs any plotting command above unchanged and writes one SVG per panel plus `layout.json` | the plotting commands above |
| the deck | `scripts/v043_build_pptx.py --exports D --pngs <figure PNG dir> --out deck.pptx --extra extra.json` | panel exports; figure list in `scripts/v032_k562_figure_review_pdf.py` |
| the review PDF | `scripts/v032_k562_figure_review_pdf.py <figure PNG dir> out.pdf` | the PNGs |

### Later K562 figures

| figure | command | reads | tier |
|---|---|---|---|
| `v044_train_size_comparison.png` (3 / 4 / 20 chromosomes: test and val curves, per-cell paired test, generalisation gap) | `scripts/v044_train_size_comparison.py --inputs $I` | `I/v008_local_3chrom_history.json`, `I/v009_{4chrom,full}_history.json` | A |
| `v045_fig33_storm_chr21_highres.jpg` (Figure 33 for slides) | `scripts/v045_fig33_highres_jpeg.py` (runs `v042_fig_storm.py` unchanged, JPEG quality 95, about 24.5 MP) | as Figure 33 | A |
| `v047_results_draft/fig1`–`fig4` (main Figures 1–4 of the manuscript) | `scripts/v047_results_figures.py` (uses `v046_main_figures.py`, `v049_restyle.py`) | `output/v047_results_draft/panels_hires/`, `output/v043_k562_figures_editable/panels/`, `output/v046_neurips_draft/panels_fixed/`, `records/cluster/v034_r6_finetune/eval_test_whole30/` | A |
| `v048_fig_pipeline_pair.png` (Fig. 1a) | `scripts/v048_fig_pipeline_pair.py` | none | A |
| `v050_bulk_tads_chr22.tsv` (Fig. 4 TADs vs bulk Hi-C) | `scripts/v050_bulk_tads_chr22.py` | `output/v050_bulk_chr22_30kb.npz`, `output/v050_GSE63525_K562_Arrowhead_domainlist.txt.gz`, `output/v050_v035_insulation_chr22.npz` | A |
| `v047_results_draft/supplementary_figures.pdf` (Supplementary Figures S1–S35 of the manuscript, in citation order) | `scripts/v047_supplement.py` (builder `scripts/v046_supplement.py`; needs pypdf) | `output/v032_k562_figure_review.pdf`, `output/v019_fig1_architecture.png`, `output/v041_training_figures_30kb/fig_all.png`, `output/v044_train_size_comparison.png` | A |

## 5. Mouse brain R6 (Spatial-ATAC-Hi-C)

The cell typing and LSI pipeline (v014–v024) is documented step by step in [docs/MOUSE_R6.md](docs/MOUSE_R6.md). The
later steps run on the cluster and write to `$WORK/out/`.

| version | figure / result | scripts | tier |
|---|---|---|---|
| v014–v017 | R6 clusters and Allen-class projection (`output/v014_*`, `v015_*`, `v016_*`, `v017_*`) | `v014_run_clusters.sh`, `v015_run_projection.sh`, `v016_*`, `v017_run_clusters.sh`, `v017_run_projection.sh`; class map: `v017_plot_classes.py output/v017_r6_pixel_celltypes.tsv out.png` | C (map: A) |
| v018, v028 | raw reads → per-pixel Hi-C pairs | `v018_*.sh`, `v018_extract_reads.py`, `v018_pixel_stats.py`, `v028_merge_bychrom.sh` | C |
| v021, v023, v024 | ATAC bins, LSI metapixels, cell-type tensors (`output/v024_r6_lsi_embedding.png`) | `v021_run_atac_bins.sh`, `v023_metapixels.py`, `v023_class_tensors.py`, `v023_build_tensors.sh`, `v024_plot_lsi_embedding.py` | C |
| v026 | scATAC embeddings compared (`output/v026_r6_atac_embeddings.png`) | `v026_run_embeddings.sh` → `v026_atac_embeddings.py` | C |
| v027, v036, v037 | faithful ADMM on the R6 tensors (300 kb, 30 kb, pseudobulk rescaled) | `v027_run_admm.sh`, `v036_admm30_reference.sh`, `v037_pseudobulk_rescaled.sh` (all call `v006_admm_lean.py --r6_*`) | C |
| v029 | tensor groups on the tissue (`output/v029_r6_tensor_groups.png`) | `v029_plot_tensor_groups.py <celltypes.tsv> <metapixels.tsv> out.png` | C |
| v030, v031 | R6 review PDF and recoloured figures (`output/v030_figure_review.pdf`, `output/v031_*.png`) | `v030_figure_review_pdf.py <dir> out.pdf`, `v031_recolor_celltype_figs.py --v015 … --v016 … --v017 … --v026 … --out D` | C |
| v033, v034 | K562 network trained / fine-tuned on R6 | `v033_run_experiments.sh` (`v033_mouse_unrolled.py`), `v034_run.sh`, `v034_eval_test.sh`, `v034_admm30_wholechrom.sh` (`v034_r6_finetune.py`) | C |
| v038, v040 | R6 3D structures and comparison with Takei 2021 seqFISH+ | `v038_flamingo_insomnia.sh` (`v038_flamingo_window_inputs.py`, `v038_flamingo_window.R`), `v040_takei_compare.py reference|compare` | C |
| v033, v034 results | training histories, per-layer metrics and weights of the R6 networks (`records/cluster/v033_r6_unrolled/`, `records/cluster/v034_r6_finetune/`, K562 starting models in `records/cluster/v033_k562_models/`) | copied from cluster `$WORK/out/` | — |
| v040 results | Takei comparison tables and figures (`output/v040_takei_compare/`) | `v040_takei_compare.py compare --flamingo out/v038_r6_flamingo --assign out/v027_r6_admm/assignments.tsv --out D` | C |
| v041 | 30 kb training figures of the R6 networks (`output/v041_training_figures_30kb/`) | `v041_training_figures_30kb.py --work $WORK` | C |

## 6. Known gaps

- **Figure 3:** only 28 of the 150 snapshots of the 30 kb chr21 run were kept. Redrawing it means rerunning
  `pipeline/run_highres_chain.sh`, which is deterministic.
- **Figure 9:** `records/` keeps the histories for the raw-input and X₁₀ groups only. The X₅ and X₃₇ rows of the
  figure's table are in `I/single_tensor_es_best_summary.csv`.
- **Figures 8, 11, 12:** the run directories (training histories of the variant, regularisation and extra-data runs)
  are not in the repository. The summary tables are in `I/`.
- **`v035_tads_chr22.npz`** (202 MB, insulation scores per cell) is not committed. `v035_tads_chr22.py` remakes it.
- Run logs and tensors (tens of GB) stay on the data drive and the cluster.
