#!/bin/bash
# v009: build the Python env on Insomnia offline from $WORK/wheels (Linux cp311 wheels downloaded on the Mac and
# uploaded: torch 2.14.1 CPU build, numpy, scipy, pandas, matplotlib and their dependencies), then a quick check:
# v006 on a chr21 crop (bins 328-528, 6 iterations) float32 vs float64 on this node.
# Submit from $WORK:  sbatch Tensor-FLAMINGO/scripts/v009_env_cpu.sh
#SBATCH --job-name=v009_env
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/v009_env_%j.log

set -euo pipefail
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
export TMPDIR="$WORK/tmp"; mkdir -p "$TMPDIR"
echo "host $(hostname) $(date)"
module load anaconda/2023.09
rm -rf venv_tfl
python -m venv venv_tfl
source venv_tfl/bin/activate
pip install --no-index --find-links "$WORK/wheels" torch numpy scipy pandas matplotlib
python -c "import torch,numpy,scipy,pandas,matplotlib;print('torch',torch.__version__,'threads',torch.get_num_threads());print(numpy.__version__,scipy.__version__,pandas.__version__,matplotlib.__version__)"

export TFL_EXT="$WORK/data"
S="$WORK/Tensor-FLAMINGO/scripts"
T="$WORK/out/v009_envtest"; rm -rf "$T"; mkdir -p "$T"
python -u $S/v006_admm_lean.py --chrom chr21 --crop 328:528 --max_iter 6 --ckpt_every 0 --threads 4 --out_dir $T/cpu32
python -u $S/v006_admm_lean.py --chrom chr21 --crop 328:528 --max_iter 6 --ckpt_every 0 --threads 4 --dtype float64 --out_dir $T/cpu64
python - "$T" <<'EOF'
import sys, glob, numpy as np
T = sys.argv[1]
L = lambda d: np.load(glob.glob(f'{T}/{d}/*/high_resolution_instrumented/snapshots/X_iter0005.npy')[0]).astype(np.float64)
c, d = L('cpu32'), L('cpu64'); r = np.abs(c - d).max() / np.abs(d).max()
print(f'max rel diff float32 vs float64: {r:.2e} (local Mac check on the full 150 iterations: 9.3e-6)')
assert r < 1e-4, 'float32 result differs from float64: stopping (dependent jobs will not start)'
print('ENV_CHECK_OK')
EOF
echo "ENV_DONE $(date)"
