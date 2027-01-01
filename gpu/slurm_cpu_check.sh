#!/bin/bash
# The kappa = 1 forecast on CPU (the production code path, JAX on CPU), to compare with the GPU runs and with
# WeatherBench2 at short leads. Submit from the repo folder, for example:
#   sbatch --export=ALL,KAPPA_OUT=$HOME/ngcm_numerics/cpu gpu/slurm_cpu_check.sh \
#       --start 2020-01-11 --end 2020-01-12 --members 4 --days 1 --batch 1 --kappas 1 --no-background --no-chain
# Check the CPU queue's limits first (scontrol show partition h07q2; sacctmgr show qos h07q2) and lower
# --cpus-per-task or --mem to fit them.
#SBATCH --job-name=ngcm-cpu
#SBATCH --partition=h07q2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
ENV="$HOME/ngcm"
[ -x "$ENV/bin/python" ] || { echo "No environment yet: run  bash gpu/setup_vm.sh  once in an H07 Desktop session"; exit 1; }
source "$ENV/bin/activate"
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false JAX_PLATFORMS=cpu
python -c "import jax; print(jax.devices())"
OUT="${KAPPA_OUT:-$HOME/ngcm_numerics/cpu}"
echo "output folder $OUT"
python gpu/run_neuralgcm_kappa.py "$@" --out "$OUT"
