#!/bin/bash
# Exact split of excess movement, 1 + NEM = F_cal / (1 + 2 beta_bar) (experiments/decompose.py), for the kappa
# runs: the 1.4 degree root (~/ngcm_kappa, with the saved WB2 terms as reference) and the 2.8 degree root
# (~/ngcm28_kappa), T850 and Z500. Submit from the repo folder:  sbatch gpu/slurm_decompose.sh
# Writes results/decompose_<var>_kappa14.json and _kappa28.json (kilobytes) and prints the same in the log.
#SBATCH --job-name=wx-split
#SBATCH --partition=h07q2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
ENV="$HOME/ngcm"
[ -x "$ENV/bin/python" ] || { echo "No environment yet: run  bash gpu/setup_vm.sh  once in an H07 Desktop session"; exit 1; }
source "$ENV/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false JAX_PLATFORMS=cpu
for root in ngcm_kappa:14 ngcm28_kappa:28; do
  dir="$HOME/${root%%:*}"
  tag="${root##*:}"
  if [ ! -d "$dir" ]; then
    echo "no $dir"
    continue
  fi
  extra=()
  [ "$tag" = 28 ] && extra=(--no-wb2)
  for var in temperature850 geopotential500; do
    echo "== $dir $var"
    python experiments/decompose.py --kappa-var "$var" --runs "$dir" ${extra[@]+"${extra[@]}"} \
      --out "results/decompose_${var}_kappa${tag}.json"
  done
done
