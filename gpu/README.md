# GPU experiment: does scaling the analysis increment remove NeuralGCM's stickiness?

NeuralGCM ENS moves its beliefs about 22% less than its own uncertainty reduction implies, and its errors
are predictable from its latest revision (CG slope +0.1 to +0.3). The hypothesis is a damped response to new
initial conditions. `run_neuralgcm_kappa.py` starts each ensemble from b + kappa * (a - b):

- b is the mean of four 12 h NeuralGCM forecasts started from the ERA5 analysis 12 h earlier;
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

# 2. full run: 91 daily 00z inits x 16 members x 10 days per kappa; resumes if interrupted
python gpu/run_neuralgcm_kappa.py --start 2020-01-01 --end 2020-03-31 --members 16 --days 10 \
    --kappas 0.75 1 1.25 1.5 --out ngcm_kappa
```

- If the GPU runs out of memory, lower `--batch` (members per batch, default 8).
- `--model v1_precip/stochastic_precip_2_8_deg` runs the same design with NeuralGCM's 2.8 degree stochastic
  model (same inputs, 128x64 grid). Give it its own `--out`: the script refuses to mix models or designs
  in one folder.
- Each init reads about 2 GB of ERA5 from the public ARCO bucket.
- Work order: kappa 1 and 1.5 for every init first, then the other kappas (nearest 1 first), then the
  placebo arms. All arms of an init share their random keys, so the comparison is paired.
- Placebo control (`--placebo 1.5`, folder `p1.5`): start from a + 0.5 x the increment of the same
  date a year earlier (`--placebo-shift -365`), rescaled per variable and level to the size of today's
  increment. It has the size and structure of the kappa = 1.5 perturbation but none of today's news, so
  kappa 1.5 minus placebo 1.5 separates the effect of the news from that of any perturbation of that size.
  One placebo step runs first as a smoke test; a placebo failure is logged and never stops the kappa work.
- The output folder `ngcm_kappa/<kappa>/YYYYMMDD.npz` holds float32 T850 and Z500 at 64x32, leads 0-10 days:
  1.4 MB per kappa and init, about 0.5 GB for four kappas.

On the PolyU Student HPC (SLURM, RTX 5090): `bash gpu/setup_vm.sh` once in an H07 Desktop session builds
`~/ngcm`, then `sbatch gpu/slurm_studenthpc.sh` with the arguments above (no arguments: the speed check) writes to
`~/ngcm_kappa`. A job lasts at most 24 h and a user may have only 2 queued, so the script queues its own
follow-on job while work is left. About 18 min per init for two kappas.

## Analyse

```bash
python experiments/kappa_analysis.py --runs ngcm_kappa --var temperature850
python experiments/kappa_analysis.py --runs ngcm_kappa --var geopotential500
```

Partial runs are fine: only valid days with every lead present are used. Differences are paired against kappa = 1,
over the same valid days and bootstrap blocks: excess movement (binary and continuous) and MSE and Brier ratios.

The WeatherBench2 NeuralGCM ENS forecasts of the same days enter the same bootstrap as `wb2_K16` (the first 16
members, the run's ensemble size) and `wb2_K50`. Where the gigabyte WB2 extracts are missing (on the cluster) they
come from `results/wb2_terms_<var>.npz`, their per-day sums, written by `kappa_analysis.py --wb2-only`. Check
`wb2_K16 minus kappa_1` before reading the other kappas: our kappa = 1 is the same model from the same analysis, so
the interval should cover 0.

Short-lead skill of kappa = 1 against WB2's NeuralGCM ENS, lead by lead from lead 0 (MSE, its time-mean part, spread,
the distance between the two ensemble means and mean differences in K and m; WB2 is read from its public bucket):

```bash
python experiments/wb2_gap.py --runs ~/ngcm_kappa/1 --var geopotential500 --lead-days 5
python experiments/wb2_gap.py --runs ~/ngcm_kappa/1 --var temperature850 --lead-days 5
```
