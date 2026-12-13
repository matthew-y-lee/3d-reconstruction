# Mouse brain R6: cell typing for metapixels and the ATAC LSI embedding

This folder holds the code and small outputs to reproduce two steps of the cell-type-specific Tensor-FLAMINGO analysis.
The data are Spatial-ATAC-Hi-C of mouse brain sample R6 (Wang et al. 2026, Nat Methods 23:2015; GEO GSM9228169 in
GSE307620; mm10).

1. **Cell typing.** Each in-tissue pixel gets an Allen Brain Cell atlas class. The pixels' ATAC gene activity (GAS) is
   projected onto the BICCN snATAC-seq atlas, dissection slice 6 (Zu et al. 2023, GSE246791), using Seurat CCA anchors,
   `TransferData` and `MapQuery`. Subclass labels are then mapped to Allen classes. The class and its prediction score
   decide which pixels can enter a class's metapixels.
2. **ATAC LSI embedding.** Per-pixel Tn5 insertions are counted in 30 kb bins, transformed with TF-IDF and reduced with a
   truncated SVD to 30 components. Components that track depth are dropped, and barcode row and column means are removed
   (variant `lsi_rc`). Within each class, pixels are grouped into metapixels by balanced k-means on this embedding.
   The default run gave 7 classes, 150 metapixels and 1,501 pixels.

The scripts keep the `vNNN_` names they have in the working Tensor-FLAMINGO tree, so they match the run logs.

## Run order

The scripts are SLURM jobs written for the Columbia Insomnia cluster. Submit them from a working directory `$WORK` that
contains this repository checked out as `$WORK/Tensor-FLAMINGO`, so script paths resolve as
`$WORK/Tensor-FLAMINGO/scripts/...` (all scripts, K562 and mouse, are in the top-level `scripts/`). Data
goes to `$WORK/data/` and results to `$WORK/out/`.

| step | script | does | analysis |
|---|---|---|---|
| 1 | `v014_download_r6.sh` | downloads R6 from GEO and checks file sizes | both |
| 1 | `v014_env.sh` | builds `venv_v014` (SnapATAC2 2.6.4, scanpy) and R library `Rlib` (Seurat 6.0.1) | cell typing |
| 2 | `v014_run_clusters.sh` → `v014_gene_matrices.py`, `v014_cluster_seurat.R` | builds per-pixel GAS/GAD matrices and `pixel_qc.tsv`, then clusters with Seurat (Fig. 2a,b) | cell typing |
| 3 | `v015_download_biccn_slice6.sh` | downloads the 16 BICCN slice-6 h5ad files (6A–6H) | cell typing |
| 4 | `v015_run_projection.sh` → `v015_biccn_gene_matrix.py`, `v015_project_biccn.R` | builds the reference GAS from a 10% sample of labelled nuclei, then projects the R6 pixels by subclass | cell typing |
| 5 | `v017_env_seurat51.sh` | installs Seurat 5.1.0 / SeuratObject 5.0.2 (the paper's version) into `Rlib_seurat51` | cell typing |
| 6 | `v017_run_clusters.sh` → `v017_cluster_paper.R` | clusters following the paper's Methods; writes `v017_r6_pixel_clusters.tsv`, which is the pixel table for step 7 | cell typing |
| 7 | `v017_run_projection.sh` → `v017_project_class.R` | runs the projection with Allen class labels and writes **`v017_r6_pixel_celltypes.tsv`** | cell typing |
| 7b | `v017_plot_classes.py <celltypes.tsv> <out.png>` | draws the class map figure | cell typing |
| 8 | `v021_run_atac_bins.sh` → `v021_atac_bins.py` | counts per-pixel Tn5 insertions at 30/100/300 kb (CSR matrices plus `pixels.tsv`) | LSI |
| 9 | `v023_metapixels.py` | builds the TF-IDF + SVD LSI, picks the variant, applies pixel QC, runs balanced k-means per class and orders the slices; writes `metapixels.tsv`, `assignments.tsv` | both |
| 10 | `v024_plot_lsi_embedding.py <metapixels.tsv> <out.png>` | draws the LSI embedding figure and the 15-NN class agreement | LSI |
| opt. | `v022_atac_hic_completion.py` | uses an ATAC LSI kNN to pool pixels before contacts-only ADMM, for Hi-C completion. **Written, never run.** Needs the per-pixel Hi-C pairs (v018 raw-read pipeline, not included), `scripts/v006_admm_lean.py` in this repo, and the Takei 2021 seqFISH+ tables | LSI |

Step 9 was run with its defaults:

```bash
python v023_metapixels.py --atac $WORK/out/v021_r6_atac_bins \
    --celltypes $WORK/out/v017_r6_projection/v017_r6_pixel_celltypes.tsv --out $WORK/out/v023_r6_metapixels
# defaults: --min_detect 0.10 --n_comp 30 --min_class 80 --min_score 0.30 --px_per_slice 10 --seed 0 --n_ctrl 3
```

Shortcut: `output/v017_r6_pixel_celltypes.tsv` is the step 7 result. With it and the GEO ATAC fragment file, you can
run steps 8–10 without redoing the cell typing.

## Included outputs (top-level `output/`)

| file | from step | used by |
|---|---|---|
| `v014_r6_pixel_qc.tsv` | 2 (`matrices/pixel_qc.tsv`) | v017 clustering |
| `v014_r6_pixel_clusters.tsv`, `v014_r6_barcode_overlap.txt`, `v014_r6_cluster_concordance.txt` | 2 | v015 projection (pixel table) |
| `v015_r6_pixel_celltypes.tsv`, `v015_r6_celltype_summary.txt` | 4 | v017 clustering (ARI scoring) |
| `v017_r6_pixel_clusters.tsv`, `v017_r6_cluster_*`, `v017_r6_resolution_scan.tsv` | 6 | v017 projection (pixel table) |
| `v017_r6_pixel_celltypes.tsv`, `v017_r6_celltype_summary.txt`, `v017_r6_celltypes.png`, `v017_r6_class_map.png` | 7 | v021, v023, v022 |
| `v024_r6_lsi_embedding.png` | 10 | figure |

These are not included: `metapixels.tsv` and `assignments.tsv` (cluster only, `out/v023_r6_metapixels/`; regenerate
them with step 9), the GAS/GAD matrices, the reference GAS and the ATAC bin matrices.

## External data (not committed)

| file | size | source | needed by |
|---|---|---|---|
| R6 ATAC fragments `GSM9228169_MBR6merge.fragments.tsv.gz` | 2.2 GB | GEO GSM9228169 (fetched by `v014_download_r6.sh`) | v014, v021 |
| R6 Hi-C fragments `GSM9228169_MBR6merge.hic.fragments.sorted.header.tsv.gz` | 2.5 GB | GEO GSM9228169 | v014 (GAD) |
| R6 `tissue_positions_list.csv.gz`, metadata, scale factors, images | < 2 MB | GEO GSM9228169 | v014, v021 |
| BICCN slice 6 `*_6[A-H]_rm_dlt.h5ad.gz` | 10.8 GB | GEO GSE246791 (fetched by `v015_download_biccn_slice6.sh`) | v015 |
| Zu et al. 2023 Supplementary Table 2, all 2.3 M nuclei → `data/biccn_atac/metadata/zu2023_SI2_cell_metadata.txt` | 365 MB | https://catlas.org/catlasv1/wholemousebrain/data/Supplementary_Tables/ (download by hand; catlas.org did not respond from Insomnia) | v015 |
| Allen WMB taxonomy 20231215 membership → `data/biccn_atac/metadata/allen_WMB_taxonomy_20231215_membership_pivoted.csv` | 0.5 MB | https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/WMB-taxonomy/20231215/views/cluster_to_cluster_annotation_membership_pivoted.csv | v017 projection |
| `mm10.chrom.sizes` → `data/refs/mm10/` | small | UCSC hg downloads, mm10 | v021 |
| Takei et al. 2021 DNA seqFISH+ tables (`TableS1_25kb_loci.csv`, `TableS8_...`) → `data/takei2021_seqfish_cortex/` | — | Zenodo 4708112 | v022 only |
| SnapATAC2's built-in mm10 annotation (GENCODE vM25) | — | downloaded by SnapATAC2 | v014, v015 |

## Environment

- R 4.4.3 (Insomnia module `R/4.4.3`).
  - Seurat 6.0.1 in `$WORK/Rlib` for v014 and v015, with Matrix, ggplot2, patchwork and mclust; stringi and igraph are
    built from source.
  - Seurat 5.1.0 / SeuratObject 5.0.2 in `$WORK/Rlib_seurat51` for v017. Install them from the CRAN Archive tarballs,
    copied into `$WORK/tmp` (see `v017_env_seurat51.sh`).
- Python `venv_v014`: SnapATAC2 2.6.4 (installed without macs3), scanpy, leidenalg, igraph, h5py. It is built offline
  from wheels in `$WORK/wheels_v014`.
- Python `venv_tfl` for v021, v023, v024 and v022: numpy, scipy, pandas and matplotlib, plus torch (CPU) for v022. It is
  the same environment as the repository's `requirements.txt` and `scripts/v009_env_cpu.sh` in the Tensor-FLAMINGO tree.
- The SLURM headers use account `free` and partitions `short,burst` on Insomnia. Change them for another cluster.
