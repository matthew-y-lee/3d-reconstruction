# Unrolled ADMM network for Tensor-FLAMINGO (K562 scHi-C, 30 kb)

A deep-unfolded version of the low-rank tensor completion (LRTC) ADMM in
[Tensor-FLAMINGO](https://github.com/wangjr03/Tensor-FLAMINGO). It stands in for the expensive 30 kb ADMM step, which
takes about 2–5 h per chromosome. The network has **9 learned global t-SVT layers and 756 parameters**. It is trained
on ADMM's own iterates for chr18–21 and tested on a held-out chromosome (chr22).

This repository holds the code, run records, results and figures needed to reproduce the analyses. The raw data and
the large tensors are not included; see [Data](#data).

**Reviewers: start with [REPRODUCE.md](REPRODUCE.md).** It maps every figure to its script, command and inputs.
`./reproduce_figures.sh` redraws every figure that needs only this repository.

Later work is documented in:
- [docs/K562_VALIDATION.md](docs/K562_VALIDATION.md): the full-genome network, chr22 3D structures, and the STORM and bulk Hi-C validation (v009–v045).
- [docs/MOUSE_R6.md](docs/MOUSE_R6.md): mouse brain Spatial-ATAC-Hi-C (v014–v041).

## Results

Test chromosome chr22, 30 kb, unobserved pairs, compared against the final 150-iteration ADMM tensor:

| | near-pair Spearman | all-pair Spearman | AUROC (final ≥ 1) | time, 2 CPU threads |
|---|---|---|---|---|
| unrolled network (9 layers) | 0.803 | 0.620 | 0.952 | 3.4 min |
| ADMM stopped at 10 iterations (equal compute) | 0.561 | 0.355 | 0.858 | 9 min |
| ADMM stopped at 22 iterations | 0.845 | 0.659 | 0.967 | 16 min |
| full ADMM, 150 iterations | reference | | | ≈ 1.9 h |

Across the 4-fold chromosome CV (chr18–21), mean ± sd:

| | near-pair Spearman | AUROC |
|---|---|---|
| validation | 0.894 ± 0.025 | 0.964 |
| test chr22 | 0.808 ± 0.025 | 0.954 |

Comparison with the earlier surrogates on the same data, folds, windows and metric code (300 kb chr21, 5 cell folds,
validation AUROC / Spearman / loss):

| model | AUROC | Spearman | loss |
|---|---|---|---|
| attention transformer | 0.670 | 0.496 | 1.35 |
| + DNA sequence features | 0.674 | 0.494 | 1.35 |
| + attention-score convolution | 0.667 | 0.497 | 1.35 |
| best transformer variant | 0.793 | 0.578 | 1.21 |
| **unrolled network** | **0.971** | **0.903** | **0.37** |

At 30 kb the windowed transformer reaches AUROC 0.54, against 0.99 for the unrolled network.

Figures, in `output/`:

| file | content |
|---|---|
| `v019_fig1_architecture.png` | the architecture and its learned thresholds |
| `v019_fig2_architecture_comparison.png` | the comparison above, plus train/val loss and AUROC curves |
| `v019_fig3_hparam_search.png` | how the architecture was found: design steps, CV depth choice, a 14-setting sweep |
| `v019_fig4_admm_benchmark.png` | the ADMM-stopped-early benchmark (10 and 22/25 iterations) and why those numbers |
| `v019_fig5_admm_in_tflamingo.png` | how ADMM builds the 300 kb backbone and 30 kb structures, and what the network changes |

## K562 validation and 3D structures (v009–v042)

The work after the chr18–21 model is described in [docs/K562_VALIDATION.md](docs/K562_VALIDATION.md):
- the network trained on 20 chromosomes on a Slurm cluster;
- 3D structures of the held-out chr22 (network vs ADMM-150);
- 3, 4 or 20 training chromosomes compared;
- **validation of the chr21 structures against STORM chromatin imaging and bulk Hi-C**, using the paper's protocol;
- fine-tuning the network on the matched imaging data.

In short, the networks reproduce ADMM-150's agreement with imaging and bulk Hi-C (STORM median 0.38–0.40 vs 0.42 for
ADMM), including a network that never saw chr21. But no method is cell-specific, and genomic distance alone scores
higher (0.60). All K562 figures, with captions, are in `output/v032_k562_figure_review.pdf`.

## Layout

| path | contents |
|---|---|
| `src/` | shared modules: instrumented LRTC/ADMM (`LRTC_instrumented.py`, `lrtc_core.py`), dataset readers (`lrtc_dataset_utils.py`), the windowed transformer surrogate (`lrtc_model.py`, `train_single_tensor.py`, `sweep_single_tensor.py`), DNA features, plotting helpers |
| `scripts/` | the analyses, numbered in the order they were made (`vNNN_*`); see below |
| `pipeline/` | runners for the instrumented Tensor-FLAMINGO ADMM runs on chr21 (300 kb and 30 kb, every snapshot and dual saved), the K562 cell manifest, and a small patch to upstream `tflamingo.linear_transformation.R` |
| `runs/transformer_300kb/` | the commands that trained the attention / DNA / conv transformer variants |
| `output/` | result tables, figures and saved models: `v012_global_model.pt` is the chr18–21 network (35 KB), `models/v009_*_pkg.pt` the 4- and 20-chromosome networks. Also `v032_k562_figure_review.pdf` and the editable deck `v043_k562_figures_editable/` |
| `pipeline/viz/` | plotting for Figures 2–5: ADMM and FLAMINGO progression, ParaView renders |
| `colab/` | builder for the Colab notebooks |
| `docs/` | `K562_VALIDATION.md` (v009–v045), `MOUSE_R6.md` (mouse R6) |
| `records/` | small run records (training histories, sweep results, ADMM iteration logs, CV models), laid out like the data root, so every figure can be redrawn without retraining |

The main scripts:

| script | what it does |
|---|---|
| `v004_train_30kb.py` / `v004_predict_30kb.py` | windowed transformer at 30 kb; fails (Spearman ≈ 0.03) because ADMM's map is global |
| `v004_global_unrolled.py` | the unrolled t-SVT network on chr21 (cell folds); `v004_global_split_metrics.py` scores it |
| `v005_*` | whole-chromosome 30 kb inputs and the Colab GPU ADMM solver; final tensors for chr17–22 (`output/v005_lrtc_fullchrom_gpu.ipynb`) |
| `v006_admm_lean.py` | memory-lean faithful ADMM on CPU; matches the original to 6e-13 in float64. Used for the 51-iteration runs with snapshots and duals, and the 22-iteration chr22 run |
| `v008_global_multichrom.py` | the network trained across chromosomes (train / val / test chromosomes) |
| `v010`, `v011` | train/val curves; why near pairs score higher than all pairs |
| `v012_run_cv.sh`, `v012_cv_summary.py` | 4-fold chromosome CV, choice of the number of layers, final model on chr18–21 |
| `v013_global_model.py` | save / load / predict with the trained network (no ADMM needed) |
| `v019_*` | the same-protocol comparison, the 300 kb sweep, and all five figures |

## Setup

Tested with Python 3.14, numpy 2.5, scipy 1.18, torch 2.15 (CPU), matplotlib 3.11 and pandas.

```bash
pip install -r requirements.txt
```

The 3D-structure steps and the input preprocessing use the upstream Tensor-FLAMINGO R code at commit `5bb6f65`
(R ≥ 4.3). Clone it next to this repository and apply the patch:

```bash
git clone https://github.com/wangjr03/Tensor-FLAMINGO.git && git -C Tensor-FLAMINGO checkout 5bb6f65
git -C Tensor-FLAMINGO apply ../tflamingo-unrolled-admm/pipeline/tflamingo.linear_transformation.patch
```

The patch handles cells whose map has no off-diagonal contacts at a resolution, which crashes the original code.

## Data

- K562 single-nucleus Hi-C, GEO **GSE80006** (Flyamer et al. 2017), hg19. The 19 cells and their tensor order are in
  `pipeline/cell_manifest.tsv`; `src/generate_training_data.py --dataset k562_snhic` downloads and bins them.
- All large inputs and outputs live under one data root, given by the environment variable **`TFL_EXT`** (default
  `./data`). The scripts expect:
  - `pipeline3/` — the upstream pipeline output for chr21, from `pipeline/run_highres_chain.sh`. It contains the
    300 kb and 30 kb instrumented ADMM runs (every snapshot and dual), each next to its final tensor.
  - `high_resolution_chr{17,18,19,20,22}.npy` — final 150-iteration 30 kb tensors, from the v005 Colab notebook.
  - `v006_admm_lean_iter51/<chrom>_30kb/` and `v006_admm_lean_iter22/chr22_30kb/` — the shorter ADMM runs with
    snapshots at the layer targets (`v006_admm_lean.py --max_iter 51 --snap_iters 2,5,10,14,19,25,32,40 --save_dual`).
  - `gen_test/raw/` — downloaded contacts (`v006_admm_lean.build_input` builds a chromosome's 30 kb input from them).
- Shell runners use `TFL_EXT` and `PYTHON` (default `python`), and are run from anywhere.

## Reproducing

1. **Redraw every figure and table from the included records** (no data needed, about a minute):

   ```bash
   export TFL_EXT=records
   for s in v019_fig_architecture v019_fig_compare v019_fig_hparam_search v019_fig_admm_benchmark v019_fig_admm_pipeline v012_cv_summary v010_v008_train_val_curves; do
     python scripts/$s.py
   done
   ```

2. **Use the trained network** on a chromosome (needs `gen_test/raw` and, for `--check`, the final ADMM tensor):

   ```bash
   python scripts/v013_global_model.py predict --pkg output/v012_global_model.pt --chrom chr22 --out X.npy --check
   ```

3. **Retrain from scratch.** Approximate CPU times are with 2 threads.
   1. ADMM reference runs:
      - chr21: `pipeline/run_highres_chain.sh`
      - chr17–22 final tensors: the Colab notebook
      - chr18–20 and chr22 runs with snapshots: `scripts/v006_admm_lean.py`
   2. Network:
      - 4-fold chromosome CV and final model: `scripts/v012_run_cv.sh` (about 8–9 h)
      - chr21 cell-split version: `scripts/v004_run_global_folds.sh 0 1 2`
   3. Same-protocol comparison and 300 kb sweep:
      - `scripts/v019_run_sweep.sh` (about 2 h)
      - `scripts/v019_unrolled_30kb_protocol.py`
      - transformer baselines: `runs/transformer_300kb/single_tensor_es__run_all.sh`

Every metric is a Spearman correlation of slog(x) = sign(x)·log(1+|x|), or an AUROC, computed on entries that were
unobserved in the input and compared against the final ADMM tensor, unless stated otherwise.

## Mouse brain R6: cell typing and ATAC LSI

Cell typing of Spatial-ATAC-Hi-C mouse brain R6 pixels and the ATAC LSI embedding behind the cell-type metapixels:
see [docs/MOUSE_R6.md](docs/MOUSE_R6.md).
