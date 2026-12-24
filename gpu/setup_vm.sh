#!/usr/bin/env bash
# One-time setup on a Linux GPU machine (e.g. a PolyU UCAIC GPU VM), then a speed check.
#   bash setup_vm.sh            # setup + bench
#   bash setup_vm.sh full ARGS  # start the full run in tmux with the given arguments
set -euo pipefail
cd "$HOME"

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || {
  echo "nvidia-smi failed: no GPU driver visible. Send this output to Claude/UCAIC."; exit 1; }

if [ ! -d wx-belief-updating ]; then git clone -q https://github.com/Pearmaleka/wx-belief-updating; fi
cd wx-belief-updating && git pull -q

if [ ! -d "$HOME/ngcm" ]; then
  python3 -m venv "$HOME/ngcm" || { echo "venv missing: run  sudo apt install -y python3-venv  and retry"; exit 1; }
fi
source "$HOME/ngcm/bin/activate"
pip install -q -U pip
pip install -q -U "jax[cuda12]" neuralgcm gcsfs "zarr>=3" xarray
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
python -c "import jax; d = jax.devices(); print('JAX devices:', d); assert d[0].platform == 'gpu', 'JAX sees no GPU'"
python -c "import gcsfs; print('Google Cloud reachable:', bool(gcsfs.GCSFileSystem(token='anon').ls('gcp-public-data-arco-era5')))"

if [ "${1:-}" = "full" ]; then
  shift
  command -v tmux >/dev/null || { echo "tmux missing: run  sudo apt install -y tmux  and retry"; exit 1; }
  tmux new-session -d -s ngcm "source $HOME/ngcm/bin/activate; export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false; \
    cd $HOME/wx-belief-updating && python gpu/run_neuralgcm_kappa.py $* --out $HOME/ngcm_kappa 2>&1 | tee -a $HOME/ngcm_kappa.log"
  echo "Full run started in tmux session 'ngcm'. Watch:  tail -f ~/ngcm_kappa.log   (Ctrl+C stops watching, not the run)"
else
  python gpu/run_neuralgcm_kappa.py --bench --out "$HOME/bench" 2>&1 | grep -v "cuda_timer\|Warning" | tail -8
fi
