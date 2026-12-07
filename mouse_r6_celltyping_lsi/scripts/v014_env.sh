#!/bin/bash
# v014: environments for the Spatial-ATAC-Hi-C analysis on Insomnia.
#   Python venv_v014 (offline, from $WORK/wheels_v014): snapatac2 2.6.4 (as in the paper; its macs3 dependency, used
#     only for peak calling, is left out), scanpy, leidenalg, igraph.
#   R 4.4.3 user library $WORK/Rlib: Seurat (as in the paper, v5) from Posit Package Manager RHEL 9 binaries.
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v014_env.sh
#SBATCH --job-name=v014_env
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/v014_env_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
export TMPDIR="$WORK/tmp"; mkdir -p "$TMPDIR"
module load anaconda/2023.09
if ! venv_v014/bin/python -c "import snapatac2, scanpy" 2>/dev/null; then
rm -rf venv_v014
python -m venv venv_v014
source venv_v014/bin/activate
pip install --no-index --find-links "$WORK/wheels_v014" --no-deps "$WORK"/wheels_v014/snapatac2-2.6.4-*.whl
pip install --pre --no-index --find-links "$WORK/wheels_v014" -r <(ls "$WORK"/wheels_v014/*.whl | grep -v snapatac2 | xargs -n1 basename | sed 's/-[0-9].*//' | sort -u)
python -c "import snapatac2 as snap, scanpy, leidenalg, igraph; print('snapatac2', snap.__version__, 'scanpy', scanpy.__version__)"
deactivate
fi
# the anaconda module puts its libxml2/ICU 58 on the build path, which igraph then links against: unload it for R
module unload anaconda/2023.09
module load R/4.4.3
mkdir -p "$WORK/Rlib"
export R_LIBS_USER="$WORK/Rlib"
Rscript -e '
options(repos = c(CRAN = "https://packagemanager.posit.co/cran/__linux__/rhel9/latest"), Ncpus = 4)
# PPM RHEL 9 binaries of igraph/stringi link the system ICU (libicui18n.so.58), which Insomnia nodes lack: build from source
for (p in c("stringi", "igraph")) if (!suppressWarnings(requireNamespace(p, quietly = TRUE)))
  install.packages(p, lib = Sys.getenv("R_LIBS_USER"), type = "source", repos = "https://cloud.r-project.org")
for (p in c("Matrix", "Seurat", "ggplot2", "patchwork", "mclust")) if (!requireNamespace(p, quietly = TRUE)) install.packages(p, lib = Sys.getenv("R_LIBS_USER"))
library(Seurat); cat("Seurat", as.character(packageVersion("Seurat")), "\n")'
echo "ENV_V014_DONE $(date)"
