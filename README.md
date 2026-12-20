# High-resolution 3D genome reconstruction at the single-cell level: an unrolled ADMM network for Tensor-FLAMINGO

This repository replaces the most expensive step of [Tensor-FLAMINGO](https://github.com/wangjr03/Tensor-FLAMINGO)
(Wang et al. 2025, *Nat. Commun.* 16:3435), the 30 kb low-rank tensor completion solved by 150 iterations of ADMM, with
a small neural network that unrolls ADMM into 9 learned layers (756 parameters). On the held-out chromosome chr22 of
K562 single-nucleus Hi-C, the network reaches near-pair Spearman 0.803 against the 150-iteration ADMM result in 3.4 min
on 2 CPU threads, where ADMM takes about 1.9 h.

The repository holds all code, small run records, trained models, result tables and figures needed to reproduce the
results. Raw data and the large tensors are not included (see [Data](#5-data)).

- **Quick test run (3 commands, under 1 min):** [section 4](#4-quick-test-run)
- **Every figure → script → inputs:** [REPRODUCE.md](REPRODUCE.md)
- **Later work, in detail:** [docs/K562_VALIDATION.md](docs/K562_VALIDATION.md) (K562 full-genome network, 3D structures,
  STORM and bulk Hi-C validation) and [docs/MOUSE_R6.md](docs/MOUSE_R6.md) (mouse brain Spatial-ATAC-Hi-C)

Contents

1. [Results](#1-results)
2. [System requirements](#2-system-requirements)
3. [Dependencies and installation](#3-dependencies-and-installation)
4. [Quick test run](#4-quick-test-run)
5. [Data](#5-data)
6. [Reproducing the results](#6-reproducing-the-results)
7. [Parameters](#7-parameters)
8. [File-by-file description](#8-file-by-file-description)
9. [References](#9-references)

---

## 1. Results

Test chromosome chr22, 30 kb, unobserved pairs, against the final 150-iteration ADMM tensor (near pairs:
|i − j| < 128 bins = 3.84 Mb):

| | near-pair Spearman | all-pair Spearman | AUROC (final ≥ 1) | time, 2 CPU threads |
|---|---|---|---|---|
| unrolled network (9 layers) | 0.803 | 0.620 | 0.952 | 3.4 min |
| ADMM stopped at 10 iterations (equal compute) | 0.561 | 0.355 | 0.858 | 9 min |
| ADMM stopped at 22 iterations | 0.845 | 0.659 | 0.967 | 16 min |
| full ADMM, 150 iterations | reference | | | ≈ 1.9 h |

4-fold chromosome cross-validation (chr18–21), mean ± sd: validation near-pair Spearman 0.894 ± 0.025 (AUROC 0.964),
test chr22 0.808 ± 0.025 (AUROC 0.954).

Against the transformer surrogates on the same data, folds and metric code (300 kb chr21, 5 cell folds), the unrolled
network reaches validation AUROC 0.971, against 0.667–0.793 for the attention, DNA-sequence, attention-score-convolution
and pooled-input transformers.

Downstream, 3D structures built from network tensors match the ADMM structures as closely as ADMM matches itself across
FLAMINGO seeds (0.936 vs 0.934), share 83 of 85 TAD boundaries with ADMM, and agree with STORM imaging of chr21 and with
bulk K562 Hi-C as well as ADMM does. On mouse brain Spatial-ATAC-Hi-C, the K562 network applied without retraining
performs at about the level of ADMM stopped at 10 iterations; after fine-tuning it matches a network trained on mouse
data alone.

The manuscript draft is `output/v047_results_draft/v047_results_draft.docx` (and `.pdf`), with main Figures 1–4 as
`fig1`–`fig4` (`.jpg`, `.png`, `.pdf`, 600 dpi) and Supplementary Figures S1–S35 as `supplementary_figures.pdf` in the
same folder. Every K562 figure with its caption: `output/v032_k562_figure_review.pdf`.

## 2. System requirements

| use | hardware it was run on | minimum | time |
|---|---|---|---|
| quick test run; redraw figures (tier A) | Apple M1, 8 GB RAM, macOS 14.7 | any 64-bit machine, 4 GB RAM, 0.5 GB disk | < 1 min |
| apply the trained network to a chromosome | same | memory grows as cells × bins²: about 2 GB for chr22 (1,711 bins), tens of GB for chr1 | 3.4 min for chr22 |
| 30 kb ADMM reference, one chromosome | Columbia Insomnia cluster CPU nodes (2 × 40-core Xeon 8460Y+), 16 cores and 32 GB per job | 8 GB for chr21–22, 32 GB for chr1 | 2–5.5 h per chromosome; ≈ 1.9 h for chr22 on 2 threads |
| training the network | 4 chromosomes: 32 cores, 96 GB, ≤ 4 days; 20 chromosomes: 64 cores, 256 GB, ≤ 3 days | 8 GB for the local 3-chromosome model | 8–9 h for the 4-fold CV on chr18–21 (2 threads, local) |
| mouse Spatial-ATAC-Hi-C processing | Insomnia (Slurm), 2–16 cores, 24–96 GB per job | a cluster | hours to a day per step |
| 3D structures (FLAMINGO, R) | 4 cores, 16 GB | 8 GB | within a 6 h job per mouse tensor (20 windows) |

No GPU is required: every result was computed on CPUs. `scripts/v005_solve_fullchrom_gpu.py` and `src/lrtc_gpu.py`
are optional CUDA versions of the ADMM solver, used once on Google Colab. The repository is about 120 MB. A full rerun
needs much more disk: the chr1–19 ADMM snapshots took about 180 GB before `v020` halved them, and the mouse raw reads
alone are 58.6 GB.

Operating systems: macOS 14 (arm64) for all local work; Linux with Slurm on the cluster (modules `anaconda/2023.09`
and `R/4.4.3`).

## 3. Dependencies and installation

**Nothing needs to be compiled for the Python code.** The R package `tFlamingorLite` (only for building 3D structures)
is installed from source, and on the cluster some R packages were compiled from CRAN sources.

### Python (required)

| package | version used | needed for |
|---|---|---|
| Python | 3.10.22 (figures), 3.11.18 (network, training) | everything |
| numpy | 2.2.6 / 2.4.6 | everything |
| scipy | 1.15.3 / 1.17.1 | metrics, sparse inputs |
| torch (CPU build) | 2.15.0 (Mac), 2.14.1 (cluster) | the unrolled network and the transformer surrogates; figures 13, 14 and the v011 redraw |
| matplotlib | 3.10.9 | figures. 3.10.x redraws the committed PNGs byte for byte; 3.11 draws the same content with slightly different text placement |
| pandas | 3.1.2 | a few summary tables |
| pypdf | 7.3.1 | the supplementary-figure PDF (`v046/v047_supplement.py`) and the review PDFs |
| Pillow | 12–13 | image panels |

```bash
python -m venv .venv && source .venv/bin/activate      # or: conda create -n tfl python=3.11
pip install -r requirements.txt
```

### Optional tools (only for the steps named)

| tool | version | used by |
|---|---|---|
| R | ≥ 4.3 (4.4.3 used) | 3D structures and input preprocessing (`pipeline/*.R`, `scripts/*tflamingo*.R`, `v038_flamingo_window.R`) |
| R packages | `tFlamingorLite` 0.1.0 (upstream); Matrix, data.table, prodlim, progress, strawr, mgcv, parallel; ggplot2, patchwork for plots | as above |
| Seurat 5.1.0 with SeuratObject 5.0.2; irlba, mclust (R) | | mouse cell typing (`v014`–`v017`) |
| SnapATAC2 2.6.4, scanpy 1.11.5, leidenalg, magic-impute 3.0.0, scOpen 1.0.1 (Python) | | mouse ATAC gene matrices and embeddings (`v014`, `v015`, `v026`) |
| sra-tools, bwa, pairtools | | mouse raw reads → per-pixel Hi-C pairs (`v018`, `v028`) |
| hic-straw | 1.3.1 | streaming bulk Hi-C `.hic` files (`v042_mesc_benchmarks.py`; `v050` only when its bulk cache is missing) |
| Node.js with the `docx` npm package | | building the Word draft (`v047_build_results.js`) |
| ParaView (`pvpython`) | 6.2 | 3D renders (review Figures 5, 15, 16, 30–32) |
| HOMER with hg19 | 5.1 | CTCF motif enrichment at TAD boundaries (`v002`/`v003_homer_ctcf*.py`) |

Installing `tFlamingorLite` from the upstream repository, with this repository's patch (it fixes a crash on cells that
have no off-diagonal contacts at a resolution):

```bash
git clone https://github.com/wangjr03/Tensor-FLAMINGO.git && git -C Tensor-FLAMINGO checkout 5bb6f65
git -C Tensor-FLAMINGO apply ../3d-reconstruction/pipeline/tflamingo.linear_transformation.patch
Rscript -e 'install.packages(c("Matrix","data.table","prodlim","progress","strawr","mgcv","ggplot2","patchwork"))'
R CMD INSTALL Tensor-FLAMINGO/tFlamingorLite
```

Cluster environments are built by `scripts/v009_env_cpu.sh` (Python, offline from uploaded wheels),
`scripts/v014_env.sh` (SnapATAC2 and Seurat) and `scripts/v017_env_seurat51.sh` (Seurat 5.1.0 compiled from the CRAN
archive).

## 4. Quick test run

Run from the repository root with the Python environment of section 3. Each step was checked on a fresh clone; times
are on an Apple M1.

```bash
# 1. Redraw every figure that needs only this repository (18 steps, about 25 s; needs torch).
PYTHON=python ./reproduce_figures.sh
git status output/     # matplotlib 3.10.x: nothing changes; 3.11: PNGs differ only in text placement

# 2. Rebuild supplementary figures S1-S35 (36 pages, about 2 s).
python scripts/v047_supplement.py --out /tmp/supplementary_figures.pdf

# 3. Run the trained network (output/v012_global_model.pt, 9 layers) on a synthetic 19-cell, 200-bin input (about 2 s).
python - <<'EOF'
import numpy as np
rng = np.random.default_rng(0); I, N = 19, 200
M = np.zeros((I, N, N), np.float32)
for c in range(I):
    i = rng.integers(0, N, 300); j = np.clip(i + rng.geometric(0.05, 300), 0, N - 1)
    M[c, i, j] = M[c, j, i] = rng.gamma(2.0, 2.0, 300)
np.save('/tmp/M.npy', M)
EOF
python scripts/v013_global_model.py predict --pkg output/v012_global_model.pt --input /tmp/M.npy --out /tmp/X.npy
python -c "import numpy as np; X = np.load('/tmp/X.npy'); print(X.shape, np.isfinite(X).all())"
```

Optionally, rebuild main Figures 1–4 of the manuscript from the per-panel exports in the repository (about 80 s;
the output matches the committed figures pixel for pixel; fonts: Times New Roman and DejaVu Sans):

```bash
python scripts/v047_results_figures.py --out /tmp/main_figures
```

Expected output: step 1 ends with `done; see git status output/`. Step 2 lists S1–S35 with their sections. Step 3
prints `layer 1/9` … `layer 9/9`, `predicted (19, 200, 200)` and then `(19, 200, 200) True`.

## 5. Data

| data | source | used for |
|---|---|---|
| K562 single-nucleus Hi-C, 19 cells, hg19 | GEO **GSE80006** (Flyamer et al. 2017); cells and tensor order in `pipeline/cell_manifest.tsv` | everything K562 |
| bulk K562 in situ Hi-C | GEO GSE63525 (Rao et al. 2014), KR-normalised, 30 kb | bulk Hi-C accuracy |
| STORM chromatin tracing, K562 chr21:28–30 Mb (hg38) | Bintu et al. 2018; `K562_chr21-28-30Mb.csv` from github.com/BogdanBintu/ChromatinImaging | imaging validation |
| K562 ChromHMM; RefSeq genes, hg19 | ENCODE Broad HMM (Ernst et al. 2011); UCSC refGene | enhancer–promoter annotation |
| K562 CRISPRi enhancer–gene pairs | EngreitzLab CRISPR_comparison benchmark (all chr22 pairs from Gasperini et al. 2019) | enhancer–promoter check |
| mouse brain Spatial-ATAC-Hi-C, sample R6, mm10 | GEO GSE307620 / GSM9228169; SRA SRR35327743 (Wang et al. 2026) | transfer to mouse |
| BICCN mouse brain snATAC atlas, slice 6 | GEO GSE246791 (Zu et al. 2023) | mouse cell-type labels |
| mouse cortex DNA seqFISH+ | Zenodo 10.5281/zenodo.4708112 (Takei et al. 2021) | mouse windows and imaging comparison |

All large inputs and outputs live under one data root given by the environment variable **`TFL_EXT`** (default
`./data`; `TFL_EXT=records` uses the small records shipped here). Shell runners also read `PYTHON` (default `python`)
and, for the reference pipeline, `TFL_LOCAL` (default `K562_run`). Expected layout under `$TFL_EXT`:

| path | content | made by |
|---|---|---|
| `gen_test/raw/` | downloaded per-cell contacts | `src/generate_training_data.py --dataset k562_snhic` |
| `pipeline3/` | upstream pipeline output for chr21, with the 300 kb and 30 kb instrumented ADMM runs (every snapshot and dual) | `pipeline/run_highres_chain.sh` |
| `high_resolution_chr{17..22}.npy` | final 150-iteration 30 kb tensors | v005 Colab notebook or `scripts/v006_admm_lean.py` |
| `v006_admm_lean_iter51/<chrom>_30kb/`, `v006_admm_lean_iter22/chr22_30kb/` | shorter ADMM runs with snapshots at the layer targets | `scripts/v006_admm_lean.py` |
| `v012_cv/` | the CV folds and the final model | `scripts/v012_run_cv.sh` |

## 6. Reproducing the results

Every figure belongs to one of three tiers (full map in [REPRODUCE.md](REPRODUCE.md)):

- **Tier A, repository only:** `./reproduce_figures.sh` (section 4).
- **Tier B, data root:** needs the tensors or ADMM runs under `$TFL_EXT`; REPRODUCE.md gives the command per figure.
- **Tier C, cluster:** the full-genome ADMM, the 20-chromosome network and the mouse pipeline (Slurm scripts; resources
  in the `#SBATCH` header of each).

A full rerun, in order:

1. **Inputs.** `python src/generate_training_data.py --dataset k562_snhic --data_dir $TFL_EXT/gen_test/raw ...`
   downloads and bins the K562 cells. `src/tflamingo_prep.py` (used by `scripts/v006_admm_lean.build_input`) applies
   the Tensor-FLAMINGO linear transform.
2. **ADMM references.**
   - chr21 with every iterate and dual: `pipeline/run_highres_chain.sh`
   - one chromosome, 150 iterations: `python scripts/v006_admm_lean.py --chrom chr22 --out_dir $TFL_EXT/v006_admm_lean_iter150 --threads 2`
   - training targets: `python scripts/v006_admm_lean.py --chrom chr20 --out_dir $TFL_EXT/v006_admm_lean_iter51 --max_iter 51 --snap_iters 2,5,10,14,19,25,32,40 --save_dual`
   - chr1–19 on the cluster: `sbatch scripts/v009_admm_chr1_19_insomnia.sh`
3. **Network.**
   - 4-fold chromosome CV and the final chr18–21 model: `./scripts/v012_run_cv.sh` (8–9 h), then
     `python scripts/v012_cv_summary.py`
   - one model: `python scripts/v008_global_multichrom.py --train chr18,chr19,chr21 --val chr20 --test chr22 --out_dir DIR`
   - package it and apply it: `python scripts/v013_global_model.py pack --model_dir DIR --layers 9 --out pkg.pt`, then
     `python scripts/v013_global_model.py predict --pkg pkg.pt --chrom chr22 --out X.npy --check`
   - the 20-chromosome model on the cluster: `sbatch scripts/v009_train_v008_full_insomnia.sh`
4. **Comparison with other architectures.** `scripts/v019_run_sweep.sh`, `scripts/v019_unrolled_30kb_protocol.py`, and
   the transformer baselines `runs/transformer_300kb/single_tensor_es__run_all.sh`.
5. **3D structures and validation.** `scripts/v035_*` (chr22 structures, TADs, enhancer–promoter contacts) and
   `scripts/v042_*` (chr21 STORM and bulk Hi-C).
6. **Mouse transfer.** `scripts/v014`–`v041` in numeric order; the run order is in [docs/MOUSE_R6.md](docs/MOUSE_R6.md).
7. **Manuscript figures.** Panels are exported per figure with `scripts/v043_panel_export.py` (`V043_DPI=600` for the
   600 dpi panels in `output/v047_results_draft/panels_hires/`, `V043_RESTYLE=1` for the house style of
   `scripts/v049_restyle.py`). `python scripts/v047_results_figures.py` assembles main Figures 1–4,
   `python scripts/v048_fig_pipeline_pair.py` draws the Fig. 1a pipeline panel, `python scripts/v047_supplement.py`
   builds the supplement, and `python scripts/v050_bulk_tads_chr22.py` runs the bulk Hi-C TAD comparison (Fig. 4,
   Supplementary Fig. S34). The Word draft is built by `scripts/v047_build_results.js` (Node.js with the `docx`
   package: `NODE_PATH=<dir with docx> node scripts/v047_build_results.js output/v047_results_draft out.docx`), then
   `python scripts/v047_docx_nocompress.py out.docx` keeps the figures uncompressed.

**Metrics.** Unless stated otherwise, accuracy is a Spearman correlation of slog(x) = sign(x)·log(1 + |x|), or an
AUROC for final value ≥ 1, computed on entries unobserved in the input and compared against the final ADMM tensor.

## 7. Parameters

### Tensor completion: ADMM as published (`scripts/v006_admm_lean.py`, `src/LRTC_instrumented.py`)

| parameter | value | meaning |
|---|---|---|
| `--max_iter` | 150 | ADMM iterations (the pipeline's setting; `LRTC_instrumented.py` defaults to 500 and stops at `-t`) |
| `--tol` / `-t` | 1e-4 | stopping tolerance |
| `--mu` / `-mu` | 1e-4 | initial penalty μ₀; the shrinkage threshold of iteration t is 1/μ_t |
| `--rho` / `-rho` | 1.1 | μ_{t+1} = min(ρ μ_t, max_mu) |
| `--max_mu` | 1e10 | cap on μ |
| `--dtype` | float32 | float64 reproduces the published solver to 6e-13, float32 to 9e-6 |
| `--threads` / `-n_core` | 2 / 8 | CPU threads |
| `--device` | cpu | `cuda` for a GPU |
| `--snap_iters` | e.g. `2,5,10,14,19,25,32,40` | iterations at which X is saved (the network's training targets) |
| `--save_dual` | off | save the dual Y on the observed set Ω every iteration |
| `--ckpt_every` | 10 | checkpoint interval (runs resume from it) |
| `--crop lo:hi` | none | run on a bin range only (testing) |
| `--mode` (`LRTC_instrumented.py`) | faithful | `faithful` = published numerics (Fourier slices 0 and 2…⌈I/2⌉; slices 1 and I−1 set to 0); `corrected` = textbook t-SVT |
| `--r6_tensor`, `--r6_dir`, `--r6_assign`, `--res`, `--r6_depth_to_metapixel` | | run on a mouse R6 tensor instead of K562 |

### Unrolled network (`scripts/v008_global_multichrom.py`; mouse: `v033_mouse_unrolled.py`, `v034_r6_finetune.py`)

| parameter | value | meaning |
|---|---|---|
| layers K | 9 (chosen by CV; trained up to 10) | each is one global t-SVT step: FFT across cells, eigendecomposition of each Hermitian slice, learned shrinkage, inverse FFT, dual update |
| threshold τ_k | 1 per layer, learned | shrinkage d = sign(w)·relu(\|w\| − τ_k)·exp(g_k(·)) |
| MLP g_k | 3 → 16 (tanh) → 1, output layer initialised to zero | inputs log(\|w\|/τ_k) (clipped to ±10, divided by 5), slice frequency min(i, I−i)/I, sign(w); gain clipped to exp(±5) |
| dual update | D_{k+1} = a_k D_k + c_k (M − X_{k+1}) on Ω | a_k, c_k fitted by least squares to ADMM's scaled dual Y/μ |
| parameter count | 82 learned per layer + 2 fitted; 756 for 9 layers | |
| start and output | X₀ = D₀ = 0; returns X_K without resetting observed entries to M | |
| `--targets` | 2,5,10,14,19,25,32,40,50,149 | the ADMM iteration layer k regresses onto |
| `--steps` | 60 | Adam steps per layer (layers trained one at a time) |
| `--lr` | 0.03 (mouse fine-tuning 0.01) | Adam learning rate |
| `--rows` | 256 (mouse 128) | random matrix rows per step |
| `--hidden` | 16 | MLP hidden units |
| loss | band-balanced smooth-L1 (β = 0.5) on slog | every genomic-distance band weighted equally |
| `--train` / `--val` / `--test` | chr18,chr19,chr21 / chr20 / chr22 | chromosome split; validation chooses K* |
| `--admm_dir`, `--admm_chroms` | | take other chromosomes' targets from v006 runs |
| `--seed`, `--threads`, `--device`, `--val_every` | 0, 2, cpu, 5 | |
| `--units_per_step` (v033) | 16 | tensor–chromosome units per step when training on mouse |
| `--init`, `--batch` (v034 `finetune`) | the K562 model, 12 | fine-tuning from the K562 network |

`scripts/v013_global_model.py`: `pack --model_dir DIR --layers K --out pkg.pt [--cv_summary TSV]` and
`predict --pkg pkg.pt (--chrom chrN | --input M.npy) --out X.npy [--layers K] [--check] [--threads 2]`. `--input` is the
(I, N, N) linear-transformed 30 kb input tensor, cells in tensor order.

### Evaluation and downstream analyses

| parameter | value | where |
|---|---|---|
| near pairs | \|i − j\| < 128 bins (3.84 Mb at 30 kb) | all K562 metrics |
| AUROC positives | final ADMM value ≥ 1 | all K562 metrics |
| FLAMINGO reconstruction | sample_rate 0.75, lambda 10, max_dist 0.01, assembly max_iter 500; PD = IF^-0.25 with IF < 1 set to NaN; set.seed(cell) | `v035_tflamingo_chr22.R`, `v042_tflamingo_chr21.R`, `v038_flamingo_window.R` |
| TAD caller | insulation score (Crane et al. 2015): 10-bin (300 kb) window, ≥ 50% valid, local minimum within ±3 bins, strength ≥ 0.1; shared = within 1 bin | `v003_call_tads_30kb.py`, `v035_tads_chr22.py` |
| 3D contacts | z of log 3D distance among pairs at the same separation ≤ −1.645; separations 2–33 bins (contacts), 2–40 bins (enhancer–promoter) | `v035_contacts_chr22.py`, `v035_ep_chr22.py` |
| STORM comparison | chr21 bins 979–1043; imaged cells with > 50% missing segments dropped; 20 matched imaged cells per structure | `v042_storm_chr21.py` |
| mouse tensors | 7 Allen classes with ≥ 80 pixels and class score ≥ 0.3; 16–32 metapixels per tensor | `v023_metapixels.py` |

## 8. File-by-file description

Scripts are named `vNNN_*` in the order they were written; one number groups the files of one analysis. Every Python
file starts with a docstring giving its inputs, outputs and usage, and `python <script> --help` lists its arguments.

### Top level

| file | description |
|---|---|
| `README.md` | this file |
| `REPRODUCE.md` | reviewer's guide: every figure → script → command → inputs → tier |
| `reproduce_figures.sh` | redraws every tier-A figure from `records/` (no data needed) |
| `requirements.txt` | Python dependencies |
| `.gitignore` | keeps large arrays (`*.npy`, and `*.npz` outside `output/` and `records/`) and `data/` out of git |

### `docs/`, `colab/`, `runs/`

| file | description |
|---|---|
| `docs/K562_VALIDATION.md` | the full-genome K562 network, chr22 3D structures, STORM and bulk Hi-C validation (v009–v045) |
| `docs/MOUSE_R6.md` | mouse R6 cell typing, ATAC LSI and run order (v014–v041) |
| `colab/build_notebooks.py` | builds self-contained Colab notebooks with the source modules embedded |
| `runs/transformer_300kb/single_tensor_es__run_all.sh` | retrains every transformer architecture × input group at 300 kb (Adam lr 1e-3, gradient clipping 1.0, early stopping with patience 6, at most 60 epochs) |
| `runs/transformer_300kb/single_tensor_variants__run_{dna,soft,start,variants}.sh` | the earlier transformer variant runs, one file per variant group |

### `pipeline/` (instrumented reference pipeline, chr21)

| file | description |
|---|---|
| `run_highres_chain.sh` | runs the 300 kb and 30 kb ADMM with every snapshot and dual saved, then FLAMINGO |
| `cell_manifest.tsv` | the 19 K562 cells: tensor order, input file, GEO sample, chr21 contacts |
| `tflamingo.linear_transformation.patch` | fix for upstream `tflamingo.linear_transformation.R` (cells with no off-diagonal contacts) |
| `reconstruct.R` | FLAMINGO reconstruction as upstream, reading `.txt.gz`, with a configurable thread count; resumable |
| `extract_gz.py` | completed tensor → FLAMINGO inputs (IF < 1 → NaN, PD = IF^-α), gzipped |
| `package_dataset.py` | collects the ADMM training data (cell mapping, raw counts, index) per resolution |
| `viz/export_vtk.R` | exports backbone iterations and final structures to VTK for ParaView |
| `viz/flamingo_backbone_instrumented.R` | reruns FLAMINGO's backbone completion and records the coordinates at every iteration |
| `viz/plot_lrtc_progression.py` | how ADMM fills in the chr21 tensor over iterations (one cell, population, density) |
| `viz/plot_flamingo_progression.py` | FLAMINGO's backbone matrix completion over iterations |
| `viz/render_paraview.py`, `viz/montage_3d.py` | ParaView renders and their montage |
| `viz/verify_and_density.py` | numerical checks behind the progression figures, and the per-cell density table |

### `src/` (shared modules)

| file | description |
|---|---|
| `Paralized_Low_rank_tensor_completion_FFTW.py` | the original Tensor-FLAMINGO ADMM t-SVD solver |
| `Extract_matrix_from_LRTC.py` | original: completed tensor → FLAMINGO IF/PD inputs |
| `LRTC_instrumented.py` | the same solver, memory-lean, recording every iterate, dual and state (`--mode faithful/corrected`) |
| `lrtc_core.py` | importable ADMM with the same numerics, for many small problems |
| `lrtc_gpu.py` | batched PyTorch (GPU) ADMM with the same numerics |
| `lrtc_dataset_utils.py` | `LRTCRun`: reads the per-iteration ADMM data (observed input, X_t, duals) |
| `tflamingo_prep.py` | Python port of the tFlamingorLite binning and linear transform (matches R to 1.6e-10) |
| `generate_training_data.py` | downloads and bins the single-cell datasets; generates ADMM training problems |
| `build_extra_crops.py` | cuts generated problems into W × W windows for streaming |
| `dna_features.py` | per-bin DNA sequence features (GC, CpG observed/expected, N fraction, …) |
| `lrtc_model.py` | the transformer surrogate: axial transformer → low-rank decoder → optional unrolled refinement |
| `lrtc_step_model.py`, `train_step_model.py` | a learned multi-iteration ADMM step model and its trainer |
| `train_single_tensor.py`, `sweep_single_tensor.py` | train or sweep the transformer on one completed tensor with k-fold CV |
| `train_lrtc_model.py` | train the transformer on generated problems (checkpointed) |
| `raw_input_baselines.py` | baselines that use only the raw input (the input itself, pseudobulk, distance) |
| `bench_efficiency.py`, `plot_efficiency.py` | cost of network forward passes against ADMM, and its plot |
| `plot_architecture.py`, `plot_best.py`, `plot_reg.py`, `plot_sweep.py`, `plot_variants.py` | plots for the transformer runs |

### `scripts/`

**Reference pipeline and early 3D comparisons (v001–v003)**

| file | description |
|---|---|
| `v001_export_chr21_comparison.R`, `v001_render_chr21_comparison.py`, `v001_chr21_comparison_figure.py` | this run's chr21 structure against the published one (alignment, renders, distance maps) |
| `v002_predict_surrogate_tensors.py` | full-chromosome tensors from the best 300 kb transformer surrogates |
| `v002_call_tads.py`, `v002_homer_ctcf.py`, `v002_ctcf_gc_control.py` | 300 kb TADs, CTCF motif enrichment (HOMER), GC control |
| `v002_export_backbone_vtk.R`, `v002_render_backbones.py`, `v002_structure_metrics.py`, `v002_figures.py` | 300 kb backbones from network tensors against ADMM: renders, metrics, summary figure |
| `v003_tflamingo_30kb.R`, `v003_call_tads_30kb.py`, `v003_homer_ctcf_30kb.py`, `v003_structure_metrics_30kb.py`, `v003_figures.py` | the same at 30 kb |

**The unrolled network (v004–v013)**

| file | description |
|---|---|
| `v004_train_30kb.py`, `v004_predict_30kb.py`, `v004_run_5fold.sh` | windowed transformer at 30 kb (fails, because ADMM's map is global) |
| `v004_global_unrolled.py`, `v004_run_global_folds.sh` | the first unrolled t-SVT network, chr21 cell folds |
| `v004_global_eval.py`, `v004_global_split_metrics.py` | out-of-fold and train/held-out metrics |
| `v005_prep_chr_30kb.py` | 30 kb inputs for any chromosome, in the pipeline's format |
| `v005_solve_fullchrom_gpu.py`, `v005_build_fullchrom_gpu_notebook.py` | whole-chromosome GPU ADMM and its Colab notebook |
| `v005_generate_30kb_windows.sh` | 30 kb window problems (continuation of the Colab run) |
| `v005_benchmark_papers.py` | the FLAMINGO and Tensor-FLAMINGO paper benchmarks on the chr21 structures |
| `v006_admm_lean.py` | memory-lean faithful ADMM for a whole chromosome on CPU (the reference solver for all later work) |
| `v007_global_chrsplit_eval.py`, `v007_run_chrsplit.sh` | the first chromosome-level test (chr22) |
| `v007_tensor_vs_published_3d.py` | ADMM tensors against the published 3D coordinates |
| `v008_global_multichrom.py`, `v008_run_multichrom.sh` | **the network trained across chromosomes** (final architecture) |
| `v009_admm_chr1_19_insomnia.sh`, `v009_env_cpu.sh`, `v009_train_v008_insomnia.sh`, `v009_train_v008_full_insomnia.sh` | cluster runs: ADMM for chr1–19, the environment, the 4- and 20-chromosome networks |
| `v010_v008_train_val_curves.py` | train/val/test curves of the first multi-chromosome model |
| `v011_near_vs_all_diagnosis.py` | why near pairs score higher than all pairs |
| `v012_run_cv.sh`, `v012_cv_summary.py` | 4-fold chromosome CV, choice of K, final model |
| `v013_global_model.py` | pack, load or apply a trained network without ADMM |

**Architecture comparison and figures (v019, v020, v025, v032, v039, v043–v047)**

| file | description |
|---|---|
| `v019_unrolled_300kb.py`, `v019_run_sweep.sh` | the network on the transformers' 300 kb protocol; the 14-setting sweep |
| `v019_unrolled_30kb_protocol.py` | the network and early-stopped ADMM on the 30 kb transformer protocol |
| `v019_fig_architecture.py`, `v019_fig_compare.py`, `v019_fig_hparam_search.py`, `v019_fig_admm_benchmark.py`, `v019_fig_admm_pipeline.py` | figures: architecture, comparison, design search, ADMM benchmark, ADMM in Tensor-FLAMINGO |
| `v020_snapshots_to_slog16.py`, `v020_slog16_insomnia.sh` | halve the ADMM snapshot storage (float16 slog; training targets unchanged) |
| `v025_plot_full_training.py` | figures for the 20-chromosome network |
| `v032_k562_architecture_lineage.py`, `v032_k562_figure_review_pdf.py` | every architecture in one figure; the captioned K562 review PDF |
| `v039_k562_training_set_comparison.py`, `v044_train_size_comparison.py` | 3, 4 or 20 training chromosomes |
| `v043_panel_export.py`, `v043_build_pptx.py`, `v043_extra_slides.py`, `v043_fig13_step_rollout.py`, `v043_fig8_population_variants.py` | per-panel export (SVG/PNG) and the editable deck |
| `v045_fig33_highres_jpeg.py` | Figure 33 as a high-resolution JPEG |
| `v046_main_figures.py` | first four-figure layout (NeurIPS-style draft); its layout code and mouse panel (Fig. 3) are reused by v047 |
| `v046_supplement.py`, `v047_supplement.py` | supplementary figures S1–S35 (v047 puts them in the order the manuscript cites them) |
| `v047_results_figures.py` | **main Figures 1–4 of the manuscript**, 600 dpi JPEG, PNG and PDF |
| `v047_build_results.js`, `v047_docx_nocompress.py` | builds the Word draft of the Results; stores its figures uncompressed |
| `v048_fig_pipeline_pair.py` | Fig. 1a: Tensor-FLAMINGO with ADMM next to Tensor-FLAMINGO with the network |
| `v049_restyle.py` | house style applied to every panel: black text, capitalized titles and axis labels |
| `v050_bulk_tads_chr22.py` | chr22 TAD boundaries of the imputed maps against bulk K562 Hi-C (Rao 2014 insulation and Arrowhead domains), with a shuffled-boundary null |

**3D structures and validation, K562 (v035, v042)**

| file | description |
|---|---|
| `v035_lowres_admm.py` | the 300 kb ADMM step in Python (the R preprocessing stops on chr22) |
| `v035_write_flamingo_inputs.py`, `v035_tflamingo_chr22.R` | chr22 30 kb structures, network against ADMM-150 |
| `v035_structures_chr22.py`, `v035_render_paraview.py`, `v035_fig1_structures.py` | alignment, agreement, renders |
| `v035_tads_chr22.py`, `v035_fig2_tads.py` | TADs on the imputed maps and in 3D |
| `v035_contacts_chr22.py`, `v035_ep_chr22.py`, `v035_fig3_ep.py` | reproducible contacts; enhancer–promoter pairs against the CRISPRi benchmark |
| `v042_tflamingo_chr21.R`, `v042_storm_chr21.py`, `v042_fig_storm.py` | chr21 structures against STORM imaging and bulk Hi-C |
| `v042_storm_targets.py`, `v042_storm_finetune.py`, `v042_storm_finetune_all.py` | fine-tuning against imaging (last layer, then all layers) |
| `v042_mesc_benchmarks.py` | mESC chr19 benchmark maps used by the Tensor-FLAMINGO paper |

**Mouse brain Spatial-ATAC-Hi-C (v014–v041)**

| file | description |
|---|---|
| `v014_download_r6.sh`, `v014_env.sh`, `v014_gene_matrices.py`, `v014_cluster_seurat.R`, `v014_run_clusters.sh` | download R6, environments, GAS/GAD gene matrices, clustering (the paper's Fig. 2a,b) |
| `v015_download_biccn_slice6.sh`, `v015_biccn_gene_matrix.py`, `v015_project_biccn.R`, `v015_run_projection.sh` | BICCN reference and projection of the pixels onto it |
| `v016_cluster_variants.R`, `v016_depth_markers.py`, `v016_variants_vs_projection.py` | depth-robust clustering variants |
| `v017_env_seurat51.sh`, `v017_cluster_paper.R`, `v017_project_class.R`, `v017_run_clusters.sh`, `v017_run_projection.sh`, `v017_plot_classes.py` | the paper's Methods with Seurat 5.1.0; an Allen class label per pixel |
| `v018_download_r6_reads.sh`, `v018_extract_reads.py`, `v018_bwa_index.sh`, `v018_process_chunk.sh`, `v018_merge_pairs.sh`, `v018_pixel_stats.py`, `v018_cleanup_sra.sh` | raw reads → barcoded per-pixel Hi-C pairs |
| `v028_merge_bychrom.sh` | the cross-chunk merge and deduplication, in parallel per chromosome |
| `v021_atac_bins.py`, `v021_run_atac_bins.sh` | per-pixel ATAC tracks on the Hi-C bin grid |
| `v022_atac_hic_completion.py` | does same-pixel ATAC improve completion? |
| `v023_metapixels.py`, `v023_class_tensors.py`, `v023_build_tensors.sh`, `v023_run_admm.sh` | cell-type metapixel tensors and their ADMM |
| `v024_plot_lsi_embedding.py`, `v026_atac_embeddings.py`, `v026_run_embeddings.sh`, `v029_plot_tensor_groups.py`, `v030_figure_review_pdf.py`, `v031_recolor_celltype_figs.py` | ATAC embeddings, tensor groups and the mouse review figures |
| `v027_run_admm.sh`, `v034_admm30_wholechrom.sh`, `v036_admm30_reference.sh`, `v037_pseudobulk_rescaled.sh` | ADMM references for the mouse tensors |
| `v033_mouse_unrolled.py`, `v033_run_experiments.sh` | the network trained on mouse data; K562 networks applied without retraining |
| `v034_r6_finetune.py`, `v034_run.sh`, `v034_eval_test.sh` | fine-tuning the K562 network on mouse data; test-split evaluation |
| `v038_flamingo_window_inputs.py`, `v038_flamingo_window.R`, `v038_flamingo_insomnia.sh` | 3D structures on the 20 Takei windows |
| `v040_takei_compare.py` | mouse structures against Takei 2021 seqFISH+ |
| `v041_training_figures_30kb.py` | mouse 30 kb training figures (Fig. S29) |

### `output/` (results, figures, models)

| path | description |
|---|---|
| `v012_global_model.pt` | **the final network** (chr18–21, 9 layers, 35 KB); run it with `v013_global_model.py predict` |
| `models/v009_4chrom_pkg.pt`, `models/v009_full_pkg.pt`, `models/v012_val21_pkg.pt` | the 4-chromosome, 20-chromosome and chr21-held-out networks |
| `v047_results_draft/v047_results_draft.docx`, `.pdf` | the Results draft of the manuscript |
| `v047_results_draft/fig1`–`fig4` (`.jpg`, `.png`, `.pdf`) | main Figures 1–4, 600 dpi |
| `v047_results_draft/panels_hires/` | the 600 dpi panels the main figures are assembled from |
| `v047_results_draft/supplementary_figures.pdf` | supplementary figures S1–S35 of the manuscript |
| `v046_neurips_draft/panels_fixed/` | the corrected architecture panels |
| `v048_fig_pipeline_pair.png` | Fig. 1a pipeline panel |
| `v050_*` | bulk Hi-C TAD comparison: bulk chr22 30 kb map (`.npz`), bulk boundaries and Arrowhead domains, summary table, and the population insulation profiles it reads (`v050_v035_insulation_chr22.npz`, an extract of the 212 MB `v035_tads_chr22.npz`) |
| `v032_k562_figure_review.pdf` | every K562 figure with its caption (source of the supplement pages) |
| `v043_k562_figures_editable/` | the editable PowerPoint deck and per-panel exports (200 dpi PNGs included for the panels the main figures use) |
| `v019_fig*.png` and `.tsv` | architecture, comparison, design search, ADMM benchmark and pipeline figures, with their tables |
| `vNNN_*_summary.tsv`, `vNNN_*_per_cell.tsv`, `vNNN_*_per_layer.tsv` | the numbers behind each figure, one set per analysis (e.g. `v012_cv_summary.tsv`, `v025_k562_full_summary.tsv`, `v039_k562_training_set_comparison.tsv`) |
| `v002_*`, `v003_*` | 300 kb and 30 kb chr21 TADs, CTCF, structure metrics, insulation arrays (`.npz`) |
| `v035_*` | chr22 structures, TADs, contacts and enhancer–promoter tables and figures |
| `v042_*` | chr21 STORM and bulk Hi-C per-cell and summary tables, `.npz` arrays and figure |
| `v014_*`–`v031_*`, `v040_takei_compare/`, `v041_training_figures_30kb/` | mouse R6 cell typing, embeddings, tensors, Takei comparison and training figures |
| `v005_lrtc_fullchrom_gpu.ipynb` | Colab notebook for the GPU ADMM |

### `records/` (small run records; use with `TFL_EXT=records`)

| path | description |
|---|---|
| `figures_review_2026-12-07/inputs/` | every table, history and evaluation file the review figures read |
| `v012_cv/` | the four CV folds (`val_chr18` … `val_chr21`) and `final_all4`: histories, per-layer tables, models |
| `v019_300kb/` | the 14-setting 300 kb sweep and ADMM baselines (5 folds each) |
| `single_tensor_es/` | training histories of every transformer variant (base, DNA, convolution, pooled input, ADMM start) |
| `v004_nn30kb/` | 30 kb chr21 runs (windowed transformer, unrolled pilots, `global_K10_dualfit`) |
| `v006_admm_lean_iter22/`, `v006_admm_lean_iter51/`, `pipeline3/` | ADMM iteration logs and run metadata |
| `v008_multichrom_local/` | the first multi-chromosome model and its history |
| `cluster/v033_*`, `cluster/v034_*` | mouse networks (from scratch and fine-tuned) with histories and evaluations |
| `cell_manifest.tsv`, `v012_cv.log`, `v013_final_check.log` | cell order; CV and package-check logs |

## 9. References

- Wang, H., Yang, J., Yu, X., Zhang, Y., Qian, J., & Wang, J. (2025). Tensor-FLAMINGO unravels the complexity of
  single-cell spatial architectures of genomes at high-resolution. *Nature Communications, 16*(1), 3435.
  https://doi.org/10.1038/s41467-025-58674-w
- Wang, H., Yang, J., Zhang, Y., Qian, J., & Wang, J. (2022). Reconstruct high-resolution 3D genome structures for
  diverse cell-types using FLAMINGO. *Nature Communications, 13*(1), 2645. https://doi.org/10.1038/s41467-022-30270-2
- Flyamer, I. M., et al. (2017). Single-nucleus Hi-C reveals unique chromatin reorganization at oocyte-to-zygote
  transition. *Nature, 544*(7648), 110–114. https://doi.org/10.1038/nature21711
- Rao, S. S. P., et al. (2014). A 3D map of the human genome at kilobase resolution reveals principles of chromatin
  looping. *Cell, 159*(7), 1665–1680. https://doi.org/10.1016/j.cell.2014.11.021
- Bintu, B., et al. (2018). Super-resolution chromatin tracing reveals domains and cooperative boundaries in single
  cells. *Science, 362*(6413), eaau1783. https://doi.org/10.1126/science.aau1783
- Wang, P., et al. (2026). Spatial chromatin architecture and accessibility co-profiling of mammalian tissues.
  *Nature Methods, 23*(10), 2015–2028. https://doi.org/10.1038/s41592-026-03217-4
- Zu, S., et al. (2023). Single-cell analysis of chromatin accessibility in the adult mouse brain. *Nature, 624*(7991),
  378–389. https://doi.org/10.1038/s41586-023-06824-9
- Takei, Y., et al. (2021). Integrated spatial genomics reveals global architecture of single nuclei. *Nature,
  590*(7845), 344–350. https://doi.org/10.1038/s41586-021-03126-2
- Gasperini, M., et al. (2019). A genome-wide framework for mapping gene regulation via cellular genetic screens.
  *Cell, 176*(1–2), 377–390. https://doi.org/10.1016/j.cell.2018.11.029
- Ernst, J., et al. (2011). Mapping and analysis of chromatin state dynamics in nine human cell types. *Nature,
  473*(7345), 43–49. https://doi.org/10.1038/nature09906
- Crane, E., et al. (2015). Condensin-driven remodelling of X chromosome topology during dosage compensation. *Nature,
  523*(7559), 240–244. https://doi.org/10.1038/nature14450
