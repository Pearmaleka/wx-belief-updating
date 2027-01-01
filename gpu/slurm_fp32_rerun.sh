#!/bin/bash
# Full-precision rerun of the initialization experiment. JAX's default float32 matmuls on NVIDIA GPUs are TF32: in the
# first runs they moved the decoded initial state by about 5 m (Z500) and 0.2 K (T850) and roughly doubled the 1-day
# error of the 1.4 degree model. With --matmul-precision highest a GPU run matches WeatherBench2's NeuralGCM ENS at
# lead 0 and at 1-2 days (check of 2027-01-01, experiments/wb2_gap.py), as the CPU recompute did.
# Submit from the repo folder on the cluster:  bash gpu/slurm_fp32_rerun.sh
#   1.4 deg, RTX 5090 queue, two 1-GPU jobs (each queues its own follow-on): kappa 1 and 1.5; kappa 1.25 and the
#   placebo, init by init, so all four arms cover the same first inits early.
#   2.8 deg, 3080 Ti queue, one job: kappa 1, 1.5 and the placebo init by init, then 0.75, then 0.5.
# Same design and rng keys as ~/ngcm_kappa and ~/ngcm28_kappa; outputs ~/ngcm_fp32/<arm>/ and ~/ngcm28_fp32/<arm>/.
set -euo pipefail
cd "$(dirname "$0")/.."
common=(--start 2020-01-01 --end 2020-03-31 --members 16 --days 10 --matmul-precision highest)
sbatch --job-name=fp32-a --export=ALL,KAPPA_OUT="$HOME/ngcm_fp32" gpu/slurm_studenthpc.sh "${common[@]}" \
  --kappas 1 1.5
sbatch --job-name=fp32-b --export=ALL,KAPPA_OUT="$HOME/ngcm_fp32" gpu/slurm_studenthpc.sh "${common[@]}" \
  --kappas 1.25 --placebo 1.5 --placebo-first
sbatch --job-name=fp32-28 --partition=h07gpuq1 --time=36:00:00 --export=ALL,KAPPA_OUT="$HOME/ngcm28_fp32" \
  gpu/slurm_studenthpc.sh "${common[@]}" --model v1_precip/stochastic_precip_2_8_deg \
  --kappas 1 1.5 0.75 0.5 --placebo 1.5 --placebo-first
