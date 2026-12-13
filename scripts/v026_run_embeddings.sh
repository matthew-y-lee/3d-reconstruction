#!/bin/bash
# v026: scATAC embeddings (SnapATAC2 spectral, scOpen, MAGIC, gene-activity PCA, spatial smoothing) on R6 pixels, scored
# on class separation; metapixel groups from the best one (scripts/v026_atac_embeddings.py) -> $WORK/out/v026_r6_atac_embeddings/
# Env venv_v026: snapatac2 2.6.4, scanpy 1.11.5, magic-impute 3.0.0, scOpen 1.0.1 (patched to import scikit-learn's
# _update_cdnmf_fast: the PyPI sdist ships C generated for an older Python; source in tools/scopen_src).
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v026_run_embeddings.sh
#SBATCH --job-name=v026_emb
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v026_embeddings_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
export OMP_NUM_THREADS=16 NUMBA_NUM_THREADS=16
"$WORK/venv_v026/bin/python" -u "$WORK/Tensor-FLAMINGO/scripts/v026_atac_embeddings.py" \
    --frag_h5ad "$WORK/out/v014_r6/matrices/atac_fragments.h5ad" --gas_dir "$WORK/out/v014_r6/matrices/gas" \
    --pixels "$WORK/out/v017_r6_projection/v017_r6_pixel_celltypes.tsv" --v023 "$WORK/out/v023_r6_metapixels" \
    --scripts "$WORK/Tensor-FLAMINGO/scripts" --out "$WORK/out/v026_r6_atac_embeddings" --threads 16
