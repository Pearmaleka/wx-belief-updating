#!/bin/bash
# Full float32 on the RTX 5090, then the 1.4 degree rerun (notes/deviations.md, entry 6).
# On this GPU, --matmul-precision highest alone decoded the same lead-0 state as the TF32 default. Candidate
# settings each run one initialization (2020-01-11), 16 members, 2 days, kappa 1, and are compared with
# WeatherBench2's NeuralGCM ENS at lead 0 (experiments/wb2_gap.py): TF32 gives a Z500 distance of about 0.038,
# full float32 on the 3080 Ti 0.0001. The first candidate below 0.002 is used for the production run, which then
# chains follow-on jobs as gpu/slurm_studenthpc.sh does. If none passes, the job stops before the production run.
#   unset JAX_PLATFORMS; sbatch gpu/precision_then_run.sh
#SBATCH --job-name=fp32-14b
#SBATCH --partition=h07gpuq2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.log

set -uo pipefail
unset JAX_PLATFORMS  # a job inherits the submitting shell's environment, and JAX must see the GPU
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
source "$HOME/ngcm/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
python -c "import jax, sys; d = jax.devices(); print(d); sys.exit(0 if d[0].platform == 'gpu' else 1)" \
    || { echo "JAX sees no GPU: stopping"; exit 1; }
echo "== matmul micro-check"
python gpu/precision_micro.py
env NVIDIA_TF32_OVERRIDE=0 python gpu/precision_micro.py

CHECK=(--start 2020-01-11 --end 2020-01-11 --members 16 --days 2 --kappas 1 --no-chain --matmul-precision highest)
T="$HOME/prec_check_gpu"
# candidate: environment assignments (no spaces inside a value) and the Fourier method
declare -A ENVS=([highest]="" [notf32]="NVIDIA_TF32_OVERRIDE=0" [notriton]="XLA_FLAGS=--xla_gpu_enable_triton_gemm=false"
                 [nocmdbuf]="XLA_FLAGS=--xla_gpu_enable_command_buffer=" [fmatmul]=""
                 [all]="NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false")
declare -A FOUR=([highest]=auto [notf32]=auto [notriton]=auto [nocmdbuf]=auto [fmatmul]=matmul [all]=matmul)
try() {
  local name=$1
  echo "== candidate $name: ${ENVS[$name]:-no extra settings}, Fourier ${FOUR[$name]}"
  env ${ENVS[$name]} python gpu/run_neuralgcm_kappa.py "${CHECK[@]}" --fourier "${FOUR[$name]}" --out "$T/$name" \
      || return 2
  python experiments/wb2_gap.py --runs "$T/$name/1" --var geopotential500 --start 2020-01-11 --end 2020-01-11 \
      --lead-days 1 --out "$T/$name/wb2_gap_z500.json" | grep -E " 0h " || return 2
  local d
  d=$(python -c "import json; print(json.load(open('$T/$name/wb2_gap_z500.json'))['by_lead'][0]['dist'])")
  echo "candidate $name: Z500 lead-0 distance to WeatherBench2 $d"
  python -c "import sys; sys.exit(0 if $d < 0.002 else 1)"
}

try highest  # the production setting: expected to fail on this GPU
pass=""
for name in notf32 notriton nocmdbuf fmatmul all; do
  if try "$name"; then pass=$name; break; fi
done
if [ -z "$pass" ]; then
  echo "no candidate matches WeatherBench2: no production run"
  exit 1
fi
echo "== production run with $pass (${ENVS[$pass]:-no extra settings}, Fourier ${FOUR[$pass]})"
for kv in ${ENVS[$pass]}; do export "$kv"; done
export KAPPA_OUT="$HOME/ngcm_fp32b"  # a follow-on job writes to the same folder
python gpu/run_neuralgcm_kappa.py --start 2020-01-01 --end 2020-03-31 --members 16 --days 10 --kappas 1 1.5 1.25 \
    --placebo 1.5 --placebo-first --matmul-precision highest --fourier "${FOUR[$pass]}" --out "$KAPPA_OUT"
