#!/bin/bash
# PolyU Student HPC (SLURM). Submit from the repo folder:
#   sbatch gpu/slurm_studenthpc.sh                     # speed check (bench)
#   sbatch gpu/slurm_studenthpc.sh --start 2020-01-01 --end 2020-03-31 --members 16 --days 10 --kappas 1 1.5
#   2.8 deg model on the 3080 Ti queue, own folder, no follow-on job:
#   sbatch --partition=h07gpuq1 --time=120:00:00 --export=ALL,KAPPA_OUT=$HOME/ngcm28_kappa gpu/slurm_studenthpc.sh \
#       --model v1_precip/stochastic_precip_2_8_deg --members 16 --days 10 --kappas 1 1.5 --no-chain
# Queues (Dec 2026): h07gpuq2 = RTX 5090 (24 h, 6 cores, 128 GB); h07gpuq1 = 120 h, 6 cores, 64 GB.
# The run resumes from finished files, so a job cut by the time limit is simply resubmitted.
#SBATCH --job-name=ngcm-kappa
#SBATCH --partition=h07gpuq2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
unset JAX_PLATFORMS  # a job inherits the submitting shell's environment, and JAX must see the GPU
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
ENV="$HOME/ngcm"
[ -x "$ENV/bin/python" ] || { echo "No environment yet: run  bash gpu/setup_vm.sh  once in an H07 Desktop session"; exit 1; }
source "$ENV/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
# The 3080 Ti node runs driver 550: there XLA's CUDA-graph capture of cuDNN calls aborts
# (cudnnSetStream ... CUDNN_STATUS 4000, 2026-12-30), so command buffers are turned off on old drivers.
DRV=$(nvidia-smi -i 0 --query-gpu=driver_version --format=csv,noheader 2>/dev/null | cut -d. -f1 || true)
if [ "${DRV:-0}" -lt 570 ]; then
  export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer="
  echo "driver $DRV: XLA command buffers off"
fi
python -c "import jax; print(jax.devices())"
python -c "import gcsfs; gcsfs.GCSFileSystem(token='anon').ls('gcp-public-data-arco-era5'); print('Google Cloud reachable')"

if [ $# -eq 0 ]; then
  python gpu/run_neuralgcm_kappa.py --bench --out "$HOME/bench"
else
  OUT="${KAPPA_OUT:-$HOME/ngcm_kappa}"  # sbatch --export=ALL,KAPPA_OUT=... for another model or design
  echo "output folder $OUT"
  python gpu/run_neuralgcm_kappa.py "$@" --out "$OUT"
fi
