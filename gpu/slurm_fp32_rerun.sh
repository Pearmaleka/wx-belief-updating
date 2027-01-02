#!/bin/bash
# Full-precision rerun of the initialization experiment. JAX's default float32 matmuls on NVIDIA GPUs are TF32: in the
# first runs they moved the decoded initial state by about 5 m (Z500) and 0.2 K (T850) and roughly doubled the 1-day
# error of the 1.4 degree model. With --matmul-precision highest a GPU run matches WeatherBench2's NeuralGCM ENS at
# lead 0 and at 1-2 days (check of 2027-01-01, experiments/wb2_gap.py), as the CPU recompute did.
# Submit from the repo folder on the cluster:  bash gpu/slurm_fp32_rerun.sh [14|14d|14ti|28|all]   (default all)
#   14: 1.4 deg on the RTX 5090 queue. That queue runs one job per user, so one 1-GPU job does kappa 1, 1.5 and the
#       placebo init by init, then kappa 1.25; it queues its own follow-on (2 submitted jobs per user are allowed).
#   28: 2.8 deg on the 3080 Ti queue, one job: kappa 1, 1.5 and the placebo init by init, then 0.75, then 0.5.
#   14ti: 1.4 deg on the 3080 Ti queue (120 h), into ~/ngcm_fp32ti: the RTX 5090 decodes a different lead-0 state at
#       any matmul precision (notes/deviations.md, entry 6), the 3080 Ti reproduces WeatherBench2. Same arms and order
#       as 14; about 27 min per init and arm, so kappa 1, 1.5 and the placebo take about 5 days.
#   14d: 1.4 deg on the RTX 5090 with dinosaur's own dots in plain float32 (--dots f32), into ~/ngcm_fp32d. The
#       second bisect (2027-01-02) traced the 5090's lead-0 gap to dinosaur's default BF16_BF16_F32_X6 dots: with
#       float32 dots the 5090 matches the CPU at lead 0 to 2e-5. gpu/f32dots_then_run.sh checks one init against
#       WeatherBench2 and then runs the same arms and order as 14, in chained 24 h jobs.
# Same design and rng keys as ~/ngcm_kappa and ~/ngcm28_kappa; outputs ~/ngcm_fp32/<arm>/ and ~/ngcm28_fp32/<arm>/.
# Finished inits are skipped, so a job cut by the time limit or cancelled is simply submitted again.
set -euo pipefail
cd "$(dirname "$0")/.."
which="${1:-all}"
common=(--start 2020-01-01 --end 2020-03-31 --members 16 --days 10 --matmul-precision highest)
if [ "$which" = 14 ] || [ "$which" = all ]; then
  sbatch --job-name=fp32-14 --export=ALL,KAPPA_OUT="$HOME/ngcm_fp32" gpu/slurm_studenthpc.sh "${common[@]}" \
    --kappas 1 1.5 1.25 --placebo 1.5 --placebo-first
fi
if [ "$which" = 14d ]; then
  sbatch gpu/f32dots_then_run.sh  # checks one init against WeatherBench2 first, then the same design as 14
fi
if [ "$which" = 14ti ]; then
  sbatch --job-name=fp32-14ti --partition=h07gpuq1 --time=120:00:00 --export=ALL,KAPPA_OUT="$HOME/ngcm_fp32ti" \
    gpu/slurm_studenthpc.sh "${common[@]}" --kappas 1 1.5 1.25 --placebo 1.5 --placebo-first
fi
if [ "$which" = 28 ] || [ "$which" = all ]; then
  sbatch --job-name=fp32-28 --partition=h07gpuq1 --time=36:00:00 --export=ALL,KAPPA_OUT="$HOME/ngcm28_fp32" \
    gpu/slurm_studenthpc.sh "${common[@]}" --model v1_precip/stochastic_precip_2_8_deg \
    --kappas 1 1.5 0.75 0.5 --placebo 1.5 --placebo-first
fi
