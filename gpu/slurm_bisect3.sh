#!/bin/bash
# Third lead-0 bisect on the RTX 5090 (gpu/bisect_ops.py): every primitive of model.encode and model.decode, run on
# the GPU and again on the CPU from the same inputs. Submit from the repo folder:
#   unset JAX_PLATFORMS; sbatch gpu/slurm_bisect3.sh
#SBATCH --job-name=bisect3
#SBATCH --partition=h07gpuq2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.log

set -euo pipefail
unset JAX_PLATFORMS  # a job inherits the submitting shell's environment, and JAX must see the GPU
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
source "$HOME/ngcm/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
python gpu/bisect_ops.py
