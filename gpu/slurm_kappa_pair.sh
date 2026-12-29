#!/bin/bash
# Both kappas at once, one GPU each, in a single job on the RTX 5090 queue (max 2 GPUs per user there).
# Submit from the repo folder, after `bash gpu/setup_vm.sh` has built ~/ngcm once:
#   sbatch gpu/slurm_kappa_pair.sh --start 2020-01-01 --end 2020-03-31 --members 16 --days 10
# Logs: ~/ngcm_kappa-k1.0.log and ~/ngcm_kappa-k1.5.log. Finished inits are skipped on resubmission.
#SBATCH --job-name=ngcm-kappa
#SBATCH --partition=h07gpuq2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
nvidia-smi --query-gpu=index,name,memory.total --format=csv
source "$HOME/ngcm/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
cd "${SLURM_SUBMIT_DIR:-$HOME/wx-belief-updating}"
IFS=, read -r G0 G1 <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
OUT="$HOME/ngcm_kappa"
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=$G0 python -u gpu/run_neuralgcm_kappa.py "$@" --kappas 1.0 --out "$OUT" >> "$OUT-k1.0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=$G1 python -u gpu/run_neuralgcm_kappa.py "$@" --kappas 1.5 --out "$OUT" >> "$OUT-k1.5.log" 2>&1 &
wait
echo "both kappas finished"
