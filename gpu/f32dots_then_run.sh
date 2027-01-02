#!/bin/bash
# The 1.4 degree rerun on the RTX 5090 with dinosaur's own dots in plain float32 (notes/deviations.md, entry 6).
# The bisects of 2027-01-02 found the 5090's lead-0 gap inside the model and closed it with --dots f32 (2e-5 of the
# CPU at lead 0, against 5e-3 with dinosaur's default BF16_BF16_F32_X6 dots). As gpu/precision_then_run.sh did for
# the earlier candidates, one initialization (2020-01-11, 16 members, 2 days, kappa 1) is first compared with
# WeatherBench2's NeuralGCM ENS (experiments/wb2_gap.py); below 0.002 in Z500 at lead 0 (full float32 on the 3080 Ti:
# 0.0001; the 5090 with default dots: 0.035) the production run starts, into ~/ngcm_fp32d, same design as the
# other reruns, and chains its own follow-on jobs. Otherwise the job stops.
#   unset JAX_PLATFORMS; sbatch gpu/f32dots_then_run.sh
#SBATCH --job-name=fp32-14d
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
T="$HOME/prec_check_gpu/f32dots"
python gpu/run_neuralgcm_kappa.py --start 2020-01-11 --end 2020-01-11 --members 16 --days 2 --kappas 1 --no-chain \
    --matmul-precision highest --dots f32 --out "$T" || exit 2
for v in geopotential500 temperature850; do
  python experiments/wb2_gap.py --runs "$T/1" --var "$v" --start 2020-01-11 --end 2020-01-11 --lead-days 2 \
      --out "$T/wb2_gap_$v.json" | grep -E " (0|24|48)h " || exit 2
done
d=$(python -c "import json; print(json.load(open('$T/wb2_gap_geopotential500.json'))['by_lead'][0]['dist'])")
echo "float32 dots: Z500 lead-0 distance to WeatherBench2 $d"
python -c "import sys; sys.exit(0 if $d < 0.002 else 1)" || { echo "no match: no production run"; exit 1; }
echo "== production run, float32 dots"
export KAPPA_OUT="$HOME/ngcm_fp32d"  # a follow-on job writes to the same folder
python gpu/run_neuralgcm_kappa.py --start 2020-01-01 --end 2020-03-31 --members 16 --days 10 --kappas 1 1.5 1.25 \
    --placebo 1.5 --placebo-first --matmul-precision highest --dots f32 --out "$KAPPA_OUT"
