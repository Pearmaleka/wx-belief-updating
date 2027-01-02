#!/bin/bash
# Analysis of the full-precision reruns, on CPU. Works on partial runs: only valid days that every arm covers enter.
# Submit from the repo folder:  sbatch gpu/slurm_fp32_analysis.sh [arms of the 1.4 deg run]
#   default arms: 1 1.5 p1.5 (add 1.25 once it has run). Writes results/*.json and prints the same in the log:
#   - experiments/numerics_compare.py: the first RTX 5090 runs (~/ngcm_kappa) against the rerun (R14), arm by arm;
#   - experiments/kappa_analysis.py on R14 (all tables of Section 5, paired with WB2's saved terms);
#   - experiments/decompose.py (exact split) on R14;
#   - experiments/wb2_gap.py on R14 at kappa 1 for 11-16 January 2020 (the inits of the paper's numerics table);
#   - where the 2.8 deg rerun has files, the same three on ~/ngcm28_fp32 (arms from ARMS28, default 1 1.5 p1.5).
# Environment (sbatch --export=ALL,NAME=value,...):
#   R14    the 1.4 deg rerun root (default ~/ngcm_fp32d, the RTX 5090 with float32 dots, notes/deviations.md entry 6);
#          ~/ngcm_fp32ti is the replication on the RTX 3080 Ti
#   TAG14  tag in the output names (default fp32d)
#   DO14=0 skips the 1.4 deg analyses, DO28=0 the 2.8 deg ones
#   ARMS28 arms of the 2.8 deg run, e.g. "1 1.5 p1.5 0.75 0.5"
# Examples: the 2.8 deg analysis once job 146157 has ended, and a partial 1.4 deg analysis at a set time:
#   sbatch --dependency=afterany:146157 --export=ALL,DO14=0,ARMS28="1 1.5 p1.5 0.75 0.5" gpu/slurm_fp32_analysis.sh
#   sbatch --begin=2027-01-03T07:30 --export=ALL,DO28=0 gpu/slurm_fp32_analysis.sh 1 1.5 p1.5
#SBATCH --job-name=fp32-ana
#SBATCH --partition=h07q1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
source "$HOME/ngcm/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false JAX_PLATFORMS=cpu
cd "${SLURM_SUBMIT_DIR:-$HOME/wx-belief-updating}"
arms=("$@")
[ ${#arms[@]} -gt 0 ] || arms=(1 1.5 p1.5)
read -r -a arms28 <<< "${ARMS28:-1 1.5 p1.5}"
R14="${R14:-$HOME/ngcm_fp32d}"
TAG14="${TAG14:-fp32d}"
echo "1.4 deg root $R14 ($(ls "$R14/1" 2>/dev/null | wc -l) inits at kappa 1), tag $TAG14; arms ${arms[*]}"
for var in temperature850 geopotential500; do
  if [ "${DO14:-1}" != 0 ]; then
    echo "== first 5090 runs against the rerun, $var, arms ${arms[*]}"
    python experiments/numerics_compare.py --a "$HOME/ngcm_kappa" --b "$R14" --arms "${arms[@]}" \
      --var "$var" --out "results/numerics_compare_${TAG14}_${var}.json"
    echo "== kappa analysis, rerun, $var"
    python experiments/kappa_analysis.py --runs "$R14" --var "$var" --arms "${arms[@]}" \
      --out "results/kappa_${TAG14}_${var}.json"
    echo "== exact split, rerun 1.4 deg, $var"
    python experiments/decompose.py --kappa-var "$var" --runs "$R14" --arms "${arms[@]}" \
      --out "results/decompose_${var}_${TAG14}_14.json"
    if [ -f "$R14/1/20200116.npz" ]; then
      echo "== rerun against WeatherBench2 on the six inits of the numerics table (11-16 January), $var"
      python experiments/wb2_gap.py --runs "$R14/1" --var "$var" --start 2020-01-11 --end 2020-01-16 --lead-days 2 \
        --out "results/wb2_gap_${TAG14}_${var}.json"
    fi
  fi
  if [ "${DO28:-1}" != 0 ] && compgen -G "$HOME/ngcm28_fp32/1/*.npz" > /dev/null; then
    echo "== 2.8 deg: TF32 vs full precision, kappa analysis and exact split, $var, arms ${arms28[*]}"
    python experiments/numerics_compare.py --a "$HOME/ngcm28_kappa" --b "$HOME/ngcm28_fp32" --arms "${arms28[@]}" \
      --var "$var" --wb2-terms none --out "results/numerics_compare28_${var}.json"
    python experiments/kappa_analysis.py --runs "$HOME/ngcm28_fp32" --var "$var" --arms "${arms28[@]}" \
      --out "results/kappa28_fp32_${var}.json"
    python experiments/decompose.py --kappa-var "$var" --runs "$HOME/ngcm28_fp32" --arms "${arms28[@]}" --no-wb2 \
      --out "results/decompose_${var}_fp32_28.json"
  fi
done
echo FP32_ANALYSIS_DONE
