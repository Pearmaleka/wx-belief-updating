#!/usr/bin/env bash
# One-time setup on a Linux GPU machine (PolyU Student HPC desktop, a UCAIC GPU VM, ...), then a speed check.
#   bash setup_vm.sh            # setup + bench
#   bash setup_vm.sh full ARGS  # start the full run in tmux with the given arguments
set -euo pipefail
cd "$HOME"

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || {
  echo "nvidia-smi failed: no GPU visible here. On the HPC, start the desktop on a GPU queue (h07gpuq1/h07gpuq2)."; exit 1; }

if [ ! -d wx-belief-updating ]; then git clone -q https://github.com/Pearmaleka/wx-belief-updating; fi
cd wx-belief-updating && git pull -q

# JAX needs Python >= 3.12; Rocky/RHEL 8 ships 3.6 as python3, so look further.
ENV="$HOME/ngcm"
if [ ! -x "$ENV/bin/python" ]; then
  PY=""
  for c in python3.14 python3.13 python3.12 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
      PY=$(command -v "$c"); break; fi
  done
  if [ -n "$PY" ]; then
    echo "== Python: $($PY --version) at $PY"
    "$PY" -m venv "$ENV"
  else
    echo "== No Python >= 3.12 on PATH; making one with conda (conda-forge)"
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh || true
    command -v conda >/dev/null || module load anaconda3 2>/dev/null || module load anaconda 2>/dev/null \
      || module load miniconda3 2>/dev/null || true
    command -v conda >/dev/null || { echo "No conda either. Run:  module avail  and send the output to Claude."; exit 1; }
    conda create -y -q -p "$ENV" -c conda-forge --override-channels python=3.12 pip >/dev/null
  fi
fi
source "$ENV/bin/activate"
echo "== $(python --version)"
pip install -q --no-cache-dir -U pip
pip install -q --no-cache-dir -U "jax[cuda12]" neuralgcm gcsfs "zarr>=3" xarray
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
python -c "import jax; d = jax.devices(); print('JAX devices:', d); assert d[0].platform == 'gpu', 'JAX sees no GPU'"
python -c "import gcsfs; print('Google Cloud reachable:', bool(gcsfs.GCSFileSystem(token='anon').ls('gcp-public-data-arco-era5')))"

if [ "${1:-}" = "full" ]; then
  shift
  command -v tmux >/dev/null || { echo "tmux missing: on the HPC use  sbatch gpu/slurm_studenthpc.sh ...  instead"; exit 1; }
  tmux new-session -d -s ngcm "source $ENV/bin/activate; export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false; \
    cd $HOME/wx-belief-updating && python gpu/run_neuralgcm_kappa.py $* --out $HOME/ngcm_kappa 2>&1 | tee -a $HOME/ngcm_kappa.log"
  echo "Full run started in tmux session 'ngcm'. Watch:  tail -f ~/ngcm_kappa.log   (Ctrl+C stops watching, not the run)"
else
  python gpu/run_neuralgcm_kappa.py --bench --out "$HOME/bench" 2>&1 | grep -v "cuda_timer\|Warning" | tail -8
fi
