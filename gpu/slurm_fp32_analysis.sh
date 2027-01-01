#!/bin/bash
# Analysis of the full-precision rerun (gpu/slurm_fp32_rerun.sh), on CPU. Works on partial runs: only valid days that
# every arm covers enter. Submit from the repo folder:  sbatch gpu/slurm_fp32_analysis.sh [arms of the 1.4 deg run]
#   default arms: 1 1.5 p1.5 (add 1.25 once it has run). Writes results/*_fp32*.json and prints the same in the log:
#   - experiments/numerics_compare.py: TF32 (~/ngcm_kappa) against full precision (~/ngcm_fp32), arm by arm, with WB2;
#   - experiments/kappa_analysis.py on ~/ngcm_fp32 (all tables of Section 5, paired with WB2's saved terms);
#   - experiments/decompose.py (exact split) on ~/ngcm_fp32;
#   - where the 2.8 deg rerun has files, the same three on ~/ngcm28_fp32 (arms from ARMS28, default 1 1.5 p1.5).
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
read -r -a arms28 <<< "${ARMS28:-1 1.5 p1.5}"   # sbatch --export=ALL,ARMS28="1 1.5 p1.5 0.75 0.5" ...
for var in temperature850 geopotential500; do
  echo "== TF32 vs full precision, $var, arms ${arms[*]}"
  python experiments/numerics_compare.py --a "$HOME/ngcm_kappa" --b "$HOME/ngcm_fp32" --arms "${arms[@]}" \
    --var "$var" --out "results/numerics_compare_${var}.json"
  echo "== kappa analysis, full precision, $var"
  python experiments/kappa_analysis.py --runs "$HOME/ngcm_fp32" --var "$var" --arms "${arms[@]}" \
    --out "results/kappa_fp32_${var}.json"
  echo "== exact split, full precision 1.4 deg, $var"
  python experiments/decompose.py --kappa-var "$var" --runs "$HOME/ngcm_fp32" --arms "${arms[@]}" \
    --out "results/decompose_${var}_fp32_14.json"
  if compgen -G "$HOME/ngcm28_fp32/1/*.npz" > /dev/null; then
    echo "== 2.8 deg: TF32 vs full precision, kappa analysis and exact split, $var, arms ${arms28[*]}"
    python experiments/numerics_compare.py --a "$HOME/ngcm28_kappa" --b "$HOME/ngcm28_fp32" --arms "${arms28[@]}" \
      --var "$var" --wb2-terms none --out "results/numerics_compare28_${var}.json"
    python experiments/kappa_analysis.py --runs "$HOME/ngcm28_fp32" --var "$var" --arms "${arms28[@]}" \
      --out "results/kappa28_fp32_${var}.json"
    python experiments/decompose.py --kappa-var "$var" --runs "$HOME/ngcm28_fp32" --arms "${arms28[@]}" --no-wb2 \
      --out "results/decompose_${var}_fp32_28.json"
  fi
done
