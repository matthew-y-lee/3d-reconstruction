#!/bin/bash
# v037: class pseudobulk tensor rerun with its slices scaled to the mean cell-type metapixel depth before the
# tflamingo linear transform (scripts/v006_admm_lean.py --r6_depth_to_metapixel). The unscaled pseudobulk (v027) has
# 300 kb inputs up to 1e50 (the K562 regression's B4 d1[i] d1[j] term inside exp() explodes at pooled depth), which
# makes its 300 kb ADMM meaningless; scaled, inputs stay in the cell-type tensors' range (chr1 300 kb max 7.3e3 vs
# IT-ET 1.15e4). Applied at both resolutions so the pseudobulk is internally consistent. Same work and saved iterates
# as v027 (300 kb chr1-19, X; 30 kb on the 20 Takei windows; snapshots 2,5,9,10,14,19,21,25,32,40,50; duals at the
# layer targets). Separate output, so nothing that reads out/v027_r6_admm changes underneath a running job:
#   out/v037_r6_pseudobulk/pseudobulk/<chrom>_<res>kb[_crop..]/
#   sbatch Tensor-FLAMINGO/scripts/v037_pseudobulk_rescaled.sh
#SBATCH --job-name=v037_pbulk
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v037_pbulk_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
source "$WORK/venv_tfl/bin/activate"
export TFL_EXT="$WORK/data" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
A="$WORK/out/v027_r6_admm/assignments.tsv"; D="$WORK/out/v023_r6_tensors"; O="$WORK/out/v037_r6_pseudobulk"
RUN=(python -u "$WORK/Tensor-FLAMINGO/scripts/v006_admm_lean.py" --r6_tensor pseudobulk --r6_depth_to_metapixel
     --r6_dir "$D" --r6_assign "$A" --max_iter 150 --dtype float32 --threads 4 --ckpt_every 0 --out_dir "$O"
     --snap_iters 2,5,9,10,14,19,21,25,32,40,50 --dual_iters 2,5,10,14,19,25,32,40,50)
echo "host $(hostname) start $(date)"
for c in $(seq -f 'chr%g' 1 19) chrX; do
    "${RUN[@]}" --res 300000 --chrom "$c" | grep -E "scaled|I=|done"
done
tail -n +2 "$D/takei_windows_30kb.tsv" | while IFS=$'\t' read -r chrom start end loci cb lo hi rlo rhi; do
    "${RUN[@]}" --res 30000 --chrom "$chrom" --crop "$lo:$hi" | grep -E "scaled|I=|done"
done
python - "$O/pseudobulk" <<'PY'
import glob, sys, numpy as np
bad = []
for f in sorted(glob.glob(f'{sys.argv[1]}/*/high_resolution_instrumented/input_sparse.npz')):
    v = np.abs(np.load(f)['val'])
    if not np.isfinite(v).all() or v.max() >= 1e8:
        bad.append((f, float(v.max())))
print(f'input check: {len(glob.glob(sys.argv[1] + "/*/high_resolution_instrumented/input_sparse.npz"))} runs, '
      f'{len(bad)} with |value| >= 1e8 or non-finite', bad[:5])
PY
echo "end $(date)"
