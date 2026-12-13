#!/bin/bash
# v023: per-pixel R6 contacts (300 kb, 30 kb) from the merged v018 pairs + coverage of every v023 tensor
# (scripts/v023_class_tensors.py; metapixels/assignments from scripts/v023_metapixels.py, already in
# out/v023_r6_metapixels), and the 30 kb crop windows around the 20 Takei 2021 seqFISH+ 25-kb regions
# (200 bins = 6 Mb centred on each region) used for the 30 kb ADMM and the optical comparison.
#   sbatch --dependency=afterok:<v018 merge> Tensor-FLAMINGO/scripts/v023_build_tensors.sh
#SBATCH --job-name=v023_build
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/v023_build_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
source "$WORK/venv_tfl/bin/activate"
O="$WORK/out/v023_r6_tensors"; mkdir -p "$O"
python -u "$WORK/Tensor-FLAMINGO/scripts/v023_class_tensors.py" \
    --pairs "$WORK/out/v018_r6_pairs/R6_SRR35327743.nodups.pairs.gz" \
    --assign "$WORK/out/v023_r6_metapixels/assignments.tsv" \
    --celltypes "$WORK/out/v017_r6_projection/v017_r6_pixel_celltypes.tsv" --out "$O"
python - "$WORK/data/takei2021_seqfish_cortex/TableS1_25kb_loci.csv" "$O/takei_windows_30kb.tsv" <<'PY'
import sys, pandas as pd
t = pd.read_csv(sys.argv[1])
g = t.groupby('Chrom').agg(start=('Start', 'min'), end=('End', 'max'), loci=('Start', 'size')).reset_index()
res, W = 30000, 200
g['center_bin'] = ((g.start + g.end) // 2) // res
g['lo'] = (g.center_bin - W // 2).clip(lower=0)
g['hi'] = g.lo + W
g['region_lo_bin'] = g.start // res
g['region_hi_bin'] = (g.end - 1) // res + 1
g.rename(columns={'Chrom': 'chrom'}).to_csv(sys.argv[2], sep='\t', index=False)
print(g.to_string(index=False))
PY
echo "V022_BUILD_DONE $(date)"
