#!/bin/bash
# v017: Seurat 5.1.0 (the version in Wang et al. 2026 Methods) in its own R library $WORK/Rlib_seurat51, searched
# before $WORK/Rlib (v014, Seurat 6.0.1), which supplies every other dependency. 
# CRAN archive sources (Seurat 5.1.0 = May 2024, SeuratObject 5.0.2), compiled here.
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v017_env_seurat51.sh
#SBATCH --job-name=v017_env
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/v017_env_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
export TMPDIR="$WORK/tmp"; mkdir -p "$TMPDIR" "$WORK/Rlib_seurat51"
module load R/4.4.3
export R_LIBS_USER="$WORK/Rlib_seurat51:$WORK/Rlib"
# the R module adds /insomnia001/shared/apps/curl, whose libcurl needs a newer OpenSSL than the nodes have: it breaks
# cmake (needed to build fs) and R's downloader. Drop it from the paths so the system curl is used.
strip_curl() { echo "$1" | tr ':' '\n' | grep -v '/apps/curl/' | paste -sd: -; }
export LD_LIBRARY_PATH="$(strip_curl "${LD_LIBRARY_PATH:-}")" PATH="$(strip_curl "$PATH")"
# R and curl both fail to download on these nodes once the R module is loaded: the CRAN tarballs are copied into $WORK/tmp beforehand
SRC="$WORK/tmp"; cd "$SRC"   # not $TMPDIR: module load R resets it to /local
for t in SeuratObject_5.0.2 Seurat_5.1.0; do
  [ -s $t.tar.gz ] || { echo "missing $SRC/$t.tar.gz (copy it from CRAN Archive; curl breaks under the R module)"; exit 1; }
done
cd "$WORK"
# Seurat 5.1.0 hard dependencies that Seurat 6 dropped (so not in $WORK/Rlib): Posit Package Manager RHEL 9 binaries,
# fetched with wget because R's libcurl downloader fails here
Rscript -e '
options(download.file.method = "wget", Ncpus = 4)
need <- c("fitdistrplus", "leiden", "lmtest", "miniUI", "plotly", "purrr", "reticulate", "ROCR", "shiny", "spatstat.explore", "spatstat.geom")
need <- need[!vapply(need, requireNamespace, NA, quietly = TRUE)]
if (length(need)) install.packages(need, lib = strsplit(Sys.getenv("R_LIBS_USER"), ":")[[1]][1],
                                   repos = "https://packagemanager.posit.co/cran/__linux__/rhel9/latest")'
[ -d "$WORK/Rlib_seurat51/Seurat" ] || MAKEFLAGS=-j4 R CMD INSTALL -l "$WORK/Rlib_seurat51" "$SRC/SeuratObject_5.0.2.tar.gz" "$SRC/Seurat_5.1.0.tar.gz"
WORK_LIB51="$WORK/Rlib_seurat51" Rscript -e '
lib <- Sys.getenv("WORK_LIB51"); .libPaths(c(lib, .libPaths()))
library(Seurat)
cat("Seurat", as.character(packageVersion("Seurat")), "SeuratObject", as.character(packageVersion("SeuratObject")), "\n")
s <- CreateSeuratObject(matrix(rpois(2000, 5), 100, 20, dimnames = list(paste0("g", 1:100), paste0("c", 1:20))))
s <- NormalizeData(s, verbose = FALSE); s <- FindVariableFeatures(s, verbose = FALSE); s <- ScaleData(s, verbose = FALSE); cat("smoke test ok\n")'
echo "ENV_V017_DONE $(date)"
