# GPU experiment: does scaling the analysis increment remove NeuralGCM's stickiness?

NeuralGCM ENS moves its beliefs about 22% less than its own uncertainty reduction implies, and its errors
are predictable from its latest revision (CG slope +0.1 to +0.3). The hypothesis is a damped response to new
initial conditions. `run_neuralgcm_kappa.py` starts each ensemble from b + kappa * (a - b):

- b is the model's own 12 h forecast from the previous analysis;
- a is the ERA5 analysis;
- kappa = 1 is the standard forecast.

If the hypothesis holds, kappa > 1 moves excess movement toward 0 and lowers the CG slope.

## Run

On Colab: open `gpu/colab_neuralgcm_kappa.ipynb` (https://colab.research.google.com/github/Pearmaleka/wx-belief-updating/blob/main/gpu/colab_neuralgcm_kappa.ipynb).
Colab sits on Google Cloud next to the ERA5 bucket, so each init's roughly 2 GB of ERA5 downloads fast.

On your own machine:

Linux, NVIDIA GPU, CUDA 12, at least 16 GB of host RAM.

```bash
python -m venv ngcm && source ngcm/bin/activate
pip install -U "jax[cuda12]" neuralgcm gcsfs "zarr>=3" xarray
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false

# 1. speed check: 1 init, 2 members, 1 day (prints the seconds per step)
python gpu/run_neuralgcm_kappa.py --bench

# 2. full run: 91 daily inits x 2 kappas x 24 members x 15 days; resumes if interrupted
python gpu/run_neuralgcm_kappa.py --start 2020-01-01 --end 2020-03-31 --members 24 --kappas 1.0 1.5 --out ngcm_kappa
```

- If the GPU runs out of memory, lower `--batch` (members per batch, default 8).
- Each init reads about 2 GB of ERA5 from the public ARCO bucket.
- The output folder `ngcm_kappa/` holds about 0.5 GB of float16 fields: T850 and Z500 at 64x32, leads 0-15 days.

## Analyse

```bash
python experiments/kappa_analysis.py --runs ngcm_kappa --var temperature850
python experiments/kappa_analysis.py --runs ngcm_kappa --var geopotential500
```

Before reading the kappa = 1.5 runs, check the kappa = 1.0 runs against the WeatherBench2 NeuralGCM ENS numbers for
the same months. They should agree within the bootstrap interval.
