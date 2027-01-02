#!/bin/bash
# Second lead-0 bisect on the RTX 5090 (gpu/bisect_devices.py micro and run --dots f32). The first bisect found the
# regridded inputs equal to float32 rounding and the encoded state already off. Dinosaur's own float32 dots default to
# the BF16_BF16_F32_X6 algorithm on recent GPUs, which JAX's matmul precision does not override; this job measures
# that algorithm against plain float32, reruns the lead-0 pipeline with float32 dots, compares it with the CPU run, and
# times the forecast with float32 dots. Submit from the repo folder:
#   unset JAX_PLATFORMS; sbatch gpu/slurm_bisect2.sh
#SBATCH --job-name=bisect2
#SBATCH --partition=h07gpuq2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=%x-%j.log

set -euo pipefail
unset JAX_PLATFORMS  # a job inherits the submitting shell's environment, and JAX must see the GPU
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
source "$HOME/ngcm/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
pip list 2>/dev/null | grep -i -E '^(dinosaur|neuralgcm|jax|jaxlib) '
python gpu/bisect_devices.py micro
python gpu/bisect_devices.py run "$HOME/bisect/gpu5090_f32dots.npz" --dots f32
python gpu/bisect_devices.py compare "$HOME/bisect/cpu.npz" "$HOME/bisect/gpu5090_f32dots.npz"
python gpu/run_neuralgcm_kappa.py --bench --out "$HOME/bench_f32dots" --matmul-precision highest --dots f32
