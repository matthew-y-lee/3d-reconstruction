# K562: full-dataset network, 3D structures and orthogonal validation (v009–v045)

This continues the [main README](../README.md), which covers the network up to v019 (the chr18–21 model). It adds:
- the network trained on the whole genome on a Slurm cluster;
- 3D structures from the network on the held-out chromosome;
- a comparison of training sets;
- validation of the chr21 structures against STORM chromatin imaging and bulk Hi-C;
- an attempt to fine-tune the network on the imaging data.

The conventions are those of the main README:
- Data root: `TFL_EXT` (default `./data`).
- Small inputs needed to redraw figures: under `records/`, laid out like the data root.
- Results: in `output/`.
- Every figure listed below can be redrawn from this repository alone, except where a step says it needs the data root.

## What is here

| version | scripts | what it does | outputs |
|---|---|---|---|
| v009 | `v009_env_cpu.sh`, `v009_admm_chr1_19_insomnia.sh`, `v009_train_v008_insomnia.sh`, `v009_train_v008_full_insomnia.sh` | **Cluster:** 150-iteration faithful ADMM at 30 kb for chr1–19 (one array task per chromosome, resumable), then the v008 network trained on 4 chromosomes (chr17, 18, 19, 21) and on 20 (chr1–19 + 21); validation chr20, test chr22 | `output/models/v009_4chrom_pkg.pt`, `output/models/v009_full_pkg.pt` |
| v020 | `v020_snapshots_to_slog16.py`, `v020_slog16_insomnia.sh` | ADMM snapshots stored as float16 slog(X), which is the training target bit for bit at half the size | — |
| v025 | `v025_plot_full_training.py` | training figures of the 20-chromosome model | `output/v025_k562_full_*` |
| v032 | `v032_k562_architecture_lineage.py`, `v032_k562_figure_review_pdf.py` | lineage of every surrogate tried; one review PDF of all K562 figures with captions | `output/v032_k562_architecture_lineage.*`, `output/v032_k562_figure_review.pdf` |
| v035 | `v035_*` | test chr22: 30 kb Tensor-FLAMINGO structures from the full network vs ADMM-150 for all 19 cells (shared 300 kb backbone), ParaView renders, shared TADs, enhancer–promoter contacts vs the ENCODE K562 CRISPRi benchmark | `output/v035_*` |
| v039 | `v039_k562_training_set_comparison.py` | the same network trained on 3, 4 or 20 chromosomes, plus the chr18–21 CV | `output/v039_*` |
| v042 | `v042_tflamingo_chr21.R`, `v042_storm_chr21.py`, `v042_fig_storm.py` | chr21 structures from ADMM-150 and three networks, scored against STORM imaging (Bintu et al. 2018) and bulk Hi-C with the Tensor-FLAMINGO paper's protocol | `output/v042_fig_storm_chr21.png`, `output/v042_storm_chr21_*` |
| v042 | `v042_storm_targets.py`, `v042_storm_finetune.py`, `v042_storm_finetune_all.py` | supervised fine-tuning of the network against the matched STORM cells (last layer, or all layers), 3-fold cross-validation over the matched cells | `records/v042_storm_chr21/storm_targets.npz` |
| v042 | `v042_mesc_benchmarks.py` | mouse ESC benchmark maps (bulk Hi-C 4DN, the 3D ATAC-PALM series Hi-C GSE126112, GAM GSE64881) for chr19. **Started, not finished** | — |
| v043 | `v043_panel_export.py`, `v043_build_pptx.py`, `v043_extra_slides.py`, `v043_fig8_population_variants.py`, `v043_fig13_step_rollout.py` | the review as an editable PowerPoint: every panel a separate SVG, captions in the notes; chr22 TAD list; Part G slides | `output/v043_k562_figures_editable/` |
| v044 | `v044_train_size_comparison.py` | 3- vs 4- vs 20-chromosome training: test/val curves vs ADMM stopped early, per-cell paired test at K*, generalisation gap | `output/v044_train_size_comparison.{png,tsv}` |
| v045 | `v045_fig33_highres_jpeg.py` | Figure 33 as a high-resolution JPEG for slides | `output/v045_fig33_storm_chr21_highres.jpg` |
| v005 | `v005_benchmark_papers.py` | the first STORM / bulk Hi-C / curvature / loop benchmark of the chr21 structure sets | — |

`output/models/v012_val21_pkg.pt` is the chromosome-CV fold that holds chr21 out (train chr18–20, K = 9). It is the
only network for which chr21 is unseen.

## Redraw the figures (no data needed)

```bash
I=records/figures_review_2026-12-07/inputs
python scripts/v025_plot_full_training.py $I/v009_full_history.json --four $I/v009_4chrom_history.json --per_cell $I/v009_full_per_cell.tsv --out output
python scripts/v039_k562_training_set_comparison.py $I output/v039_k562_training_set_comparison.png
python scripts/v032_k562_architecture_lineage.py $I output/v032_k562_architecture_lineage.png
python scripts/v042_fig_storm.py output/v042_fig_storm_chr21.png
python scripts/v032_k562_figure_review_pdf.py <folder with every figure PNG> output/v032_k562_figure_review.pdf
```

The v035 figures need the structures and ParaView renders, which are not included. With `TFL_EXT` pointing at
them, the steps are as follows.

**Network tensor and 300 kb inputs:**
- `v013_global_model.py predict --chrom chr22` for the network tensor.
- `v035_lowres_admm.py --chrom chr22` for the 300 kb ADMM tensor.
- `v035_write_flamingo_inputs.py` for the FLAMINGO inputs.

**Structures, all 19 cells:**
- `Rscript v035_tflamingo_chr22.R <cell> 2` for each cell.
- Seed floor: `V035_SEED=10<cell> V035_SUFFIX=_seed2 Rscript v035_tflamingo_chr22.R <cell> 2 admm`.

**Analysis and figures:**
- `v035_structures_chr22.py $(seq 1 19)`
- `pvpython --force-offscreen-rendering v035_render_paraview.py bin <dir> 1 12`
- `v035_fig1_structures.py <dir> out.png`
- `v035_tads_chr22.py`, `v035_fig2_tads.py`
- `v035_contacts_chr22.py`, `v035_ep_chr22.py`, `v035_fig3_ep.py`. The enhancer–promoter analysis downloads UCSC refGene, Broad ChromHMM K562, the EngreitzLab K562 CRISPRi benchmark and the hg38→hg19 chain.

## Reproduce the STORM validation (needs the data root)

Inputs under `TFL_EXT`:
- `pipeline3/` (the upstream chr21 run; see the main README);
- `v005_benchmarks/K562_chr21-28-30Mb.csv`, from [BogdanBintu/ChromatinImaging](https://github.com/BogdanBintu/ChromatinImaging/tree/master/Data);
- `v005_benchmarks/k562_bulk_chr21_30kb_KR.npy`. `v005_benchmark_papers.py` streams it from GSE63525 `K562_combined_30.hic` with hicstraw.

1. **chr21 tensors from the three networks:**
   ```bash
   for m in v009_4chrom v009_full v012_val21; do
     python scripts/v013_global_model.py predict --pkg output/models/${m}_pkg.pt --chrom chr21 --out $TFL_EXT/v042_storm_chr21/net_${m}_chr21.npy --check
   done
   ```
   `--check` against the final ADMM tensor, near / all pairs: 4-chromosome 0.933 / 0.835, full 0.910 / 0.794, chr21-held-out 0.921 / 0.813.
2. **FLAMINGO inputs:**
   - `python scripts/v035_write_flamingo_inputs.py <tensor.npy> $TFL_EXT/v042_storm_chr21/maps/high_<tag> $(seq 1 19)`;
   - tags `admm` (`pipeline3/LRTC_high_res_contact_maps/high_resolution.npy`), `net4`, `netfull`, `netval21`.
3. **Structures:**
   - `Rscript scripts/v042_tflamingo_chr21.R <cell> 2 <tags>`, cells 1–19. The 300 kb backbone is built once per cell and shared by all tags.
   - Seed floor: `V035_SEED=$((1000+cell)) V035_SUFFIX=_seed2 ... admm`.
   - About 2 min per structure. The R parallel cluster now and then fails with "port cannot be opened": rerun that cell.
4. **Scoring:** `python scripts/v042_storm_chr21.py` (about 25 min) writes `output/v042_storm_chr21_{per_cell,summary}.tsv` and `.npz`. Then draw the figure with `v042_fig_storm.py`.

### Protocol

Following the Tensor-FLAMINGO paper (Nat Commun 2025, Methods):
- Imaged cells with a missing rate > 0.5 are dropped (12,119 of 13,997 kept).
- For each snHi-C cell, the 20 imaged cells that correlate best with its **input contact map** are its benchmark (Spearman of counts with −distance over the 65 × 30 kb region).
- Every method's structure for that cell is scored by Spearman against the same 20.
- Bulk Hi-C, as in the paper:
  - **Accuracy (global)** = Spearman(3D distance, −IF) over all pairs. Turning frequencies into distances with any decreasing transform gives the same Spearman.
  - **Accuracy (measured subset)** = the same over the pairs observed in the cell's input.

**Which input belongs to which structure.** The upstream pipeline stacks the input files in file-name order (slice 0 =
Cell_1, 1 = Cell_10, …, 10 = Cell_19, 11 = Cell_2, …; `high_resolution_input_file_index.csv`). But
`Extract_matrix_from_LRTC.py` writes slice *s* as structure `Cell_(s+1)`. Structure `Cell_k` is therefore driven by
the raw map of the *k*-th file in that order, not by raw `Cell_k`; for example, structure Cell_2 is built from raw
Cell_10. The matching uses the input that built each structure.

Raw cells 10–19 have 5–33 contacts on all of chr21 and none in the imaged region, so only 9 structures can be
matched; the paper used 16. Two sensitivity variants are also scored: observed pairs only, and the earlier v005
matching that credits each structure with its faithful-ADMM partner's input.

### Results (`output/v042_storm_chr21_summary.tsv`, Figure 33 of the review PDF)

| | ADMM-150 | net 4-chrom | net full | net, chr21 held out | ADMM seed 2 | published | genomic distance |
|---|---|---|---|---|---|---|---|
| STORM, paper protocol (median, 9 cells) | 0.42 | 0.40 | 0.38 | 0.38 | 0.37 | 0.20 | **0.60** |
| own matched set minus other cells' sets | 0.01 | 0.03 | 0.03 | 0.01 | 0.02 | 0.00 | — |
| median structure vs STORM median, separation removed | 0.16 | 0.18 | 0.14 | 0.18 | 0.15 | −0.01 | 0.00 |
| bulk Hi-C Accuracy (global) | 0.574 | 0.571 | 0.571 | 0.570 | 0.569 | 0.583 | 0.678 |
| bulk Hi-C Accuracy (measured subset), 11 cells | 0.754 | 0.762 | 0.775 | 0.761 | 0.739 | 0.747 | 0.966 |

**Reading:**
- The networks recover the imaging and bulk Hi-C data exactly as well as ADMM-150 does: paired Wilcoxon over independent cells, p ≥ 0.13. That includes the network that never saw chr21.
- No method is cell-specific: a structure fits its own matched imaged cells only 0.01–0.03 better than other cells' sets.
- None beats genomic distance alone, which also exceeds the paper's 0.56.
- After separation is removed, the structures keep a small signal (0.14–0.18).
- Structure Cell_4 (input: raw Cell_12, 8 chr21 contacts) is degenerate in every method.

### Fine-tuning on the matched STORM cells

`v042_storm_targets.py` sets each matched cell's target to the median distance map of its 20 imaged cells, and splits
the 9 cells into 3 folds.

The fine-tuning scripts minimise, over the training cells, 1 − Pearson(slog X in the region, −log D_median). FLAMINGO
uses PD = IF^−0.25, so log IF = −4 log PD + const. A regulariser keeps the rest of the chromosome close to the
original output. Structures are built and scored only for each fold's held-out cells.

- **Last layer** (`v042_storm_finetune.py`, eigendecomposition fixed):
  - At learning rate 0.01–0.1 the loss does not move (0.788).
  - At 0.5 the threshold jumps from 0.005 to about 30–60 (much stronger low-rank smoothing). Held-out region correlation with STORM rises from about 0.19 to 0.29, at the cost of changing the whole map (mean |Δ slog| 0.23). That is smoothing toward the population map, so it must be judged with the specificity and separation-removed metrics.
- **All layers** (`v042_storm_finetune_all.py`): the whole 10-layer forward pass is differentiated. The eigendecomposition gradient uses a Lorentzian-broadened 1/(λj − λi) and gradient clipping, so near-degenerate eigenvalues do not give NaNs. Runs on a CPU node with about 100 GB of memory.
