#!/bin/bash
# Which settings give full float32 arithmetic for NeuralGCM on the RTX 5090? (notes/deviations.md, entry 6)
# A production run with --matmul-precision highest on this GPU decoded the same lead-0 state as the TF32 run, while
# the same flag on the 3080 Ti matched WeatherBench2. This job runs one initialization (2020-01-11), 16 members,
# 2 days, kappa = 1, under several settings; each output is then compared with WeatherBench2 (experiments/wb2_gap.py).
#   sbatch gpu/precision_check.sh
#SBATCH --job-name=prec-check
#SBATCH --partition=h07gpuq2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log

set -uo pipefail
unset JAX_PLATFORMS  # a job inherits the submitting shell's environment
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
source "$HOME/ngcm/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
echo "environment:"; env | grep -i -E "tf32|xla|cublas|cudnn" || echo "  (no TF32, XLA, cuBLAS or cuDNN variables)"

echo "== matmul micro-check"
python gpu/precision_micro.py
env XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" python gpu/precision_micro.py
env NVIDIA_TF32_OVERRIDE=0 python gpu/precision_micro.py

ARGS=(--start 2020-01-11 --end 2020-01-11 --members 16 --days 2 --kappas 1 --no-chain)
OUT="$HOME/prec_check"
echo "== highest (as the production run)"
python gpu/run_neuralgcm_kappa.py "${ARGS[@]}" --matmul-precision highest --out "$OUT/highest"
echo "== highest, TF32 off in the CUDA libraries"
env NVIDIA_TF32_OVERRIDE=0 python gpu/run_neuralgcm_kappa.py "${ARGS[@]}" --matmul-precision highest --out "$OUT/notf32"
echo "== highest, no Triton GEMM"
env XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" python gpu/run_neuralgcm_kappa.py "${ARGS[@]}" \
    --matmul-precision highest --out "$OUT/notriton"
echo "== highest, command buffers off (as on the 3080 Ti)"
env XLA_FLAGS="--xla_gpu_enable_command_buffer=" python gpu/run_neuralgcm_kappa.py "${ARGS[@]}" \
    --matmul-precision highest --out "$OUT/nocmdbuf"
echo "== highest, Fourier transforms as matmuls"
python gpu/run_neuralgcm_kappa.py "${ARGS[@]}" --matmul-precision highest --fourier matmul --out "$OUT/fmatmul"
echo PREC_CHECK_DONE
