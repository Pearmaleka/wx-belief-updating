#!/bin/bash
# One-init, lead-0 bisect of the RTX 5090 discrepancy (gpu/bisect_devices.py). Submit from the repo folder:
#   unset JAX_PLATFORMS; sbatch gpu/slurm_bisect.sh            # writes ~/bisect/gpu5090.npz
# Compare with a CPU run of the same script:  python gpu/bisect_devices.py compare ~/bisect/cpu.npz ~/bisect/gpu5090.npz
#SBATCH --job-name=bisect
#SBATCH --partition=h07gpuq2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
unset JAX_PLATFORMS  # a job inherits the submitting shell's environment, and JAX must see the GPU
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
source "$HOME/ngcm/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
python gpu/bisect_devices.py run "$HOME/bisect/gpu5090.npz"
