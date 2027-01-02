# Sticky and jumpy: do AI weather ensembles update their beliefs rationally?

An ensemble weather model issues a new forecast for the same day every 12 hours. If its probabilities were the
true conditional probabilities given what it knows, the sequence of forecasts for one valid time would be a
martingale. Augenblick and Rabin (2021) turned that into a test: on average, beliefs must **move** exactly as
much as their **uncertainty falls**. Excess movement means over-reaction; too little movement means sticky
beliefs.

This repository applies that test, and its continuous analogue (the law of total variance), to the probabilistic
AI weather models in WeatherBench2 and to ECMWF's physics ensemble. Every estimator multiplies quantities from
two independent halves of the ensemble, so it is unbiased for the infinite ensemble. The steps between runs need
no observations at all.

Systems: IFS ENS (physics) for 2020 and 2022; GenCast (DeepMind, diffusion) and NeuralGCM ENS (Google, hybrid)
for 2020; FGN / WeatherNext 2 (DeepMind) for 2022.

## Results

Normalized excess movement over the 14 steps from 15-day to 1-day forecasts. 0 = rational; +0.10 = beliefs move
10% more than the information justifies. Events are standardized anomalies above +1 sd or below -1 sd. Intervals
are 95% paired block bootstrap (14-day blocks). About 700 valid times x 2048 grid points (5.6 degrees).

| | T850 2020 | Z500 2020 | T850 2022 |
|---|---|---|---|
| IFS ENS (physics) | -0.023 [-0.036, -0.010] | -0.037 [-0.056, -0.020] | -0.073 [-0.087, -0.057] |
| GenCast | **+0.089** [+0.067, +0.112] | **+0.064** [+0.043, +0.086] | – |
| NeuralGCM ENS | **-0.216** [-0.233, -0.200] | **-0.222** [-0.243, -0.203] | – |
| FGN (WeatherNext 2) | – | – | **+0.146** [+0.127, +0.166] |

The continuous version (ensemble mean movement against spread reduction) gives the same signs and similar sizes:
T850 2020 -0.054 / +0.088 / -0.232, Z500 2020 -0.069 / +0.070 / -0.252, T850 2022 IFS -0.106 and FGN +0.144.

Three more variables for 2020 give the same pattern:

| | IFS ENS | GenCast | NeuralGCM ENS |
|---|---|---|---|
| 850 hPa wind speed | +0.006 [-0.007, +0.019] | +0.091 [+0.075, +0.109] | -0.212 [-0.225, -0.199] |
| 2 m temperature | -0.006 [-0.023, +0.010] | +0.052 [+0.033, +0.070] | – (not in the store) |
| 700 hPa specific humidity | +0.038 [+0.027, +0.051] | +0.083 [+0.068, +0.099] | -0.208 [-0.222, -0.195] |

On 2 m temperature in 2022, FGN is +0.118 [+0.095, +0.140] and IFS ENS -0.019 [-0.034, -0.001]. IFS ENS on T850
stays near zero in every year from 2018 to 2022: +0.020, -0.016, -0.023, -0.031, -0.073.

![excess movement by lead](results/figures/nem_by_lead.png)

What it means:

1. **The AI ensembles fail in opposite directions.** NeuralGCM ENS is sticky: it moves 22% less than its own
   uncertainty reduction implies. FGN is jumpy (+15%), and its consecutive revisions are negatively correlated
   (flip-flop). GenCast is mildly jumpy. The physics ensemble is closest to rational in raw terms, but partly because
   short-range over-reaction and medium-range stickiness cancel: after recalibration it is sticky on T850 too.
2. **Errors confirm it.** In a Coibion-Gorodnichenko regression of the forecast error on the latest revision,
   0 means rational. For leads of 4 days and more, verified against the analysis each system starts from:
   - NeuralGCM: +0.09 to +0.30 (it should have moved further);
   - FGN: -0.04 to -0.08 (it should have moved less);
   - GenCast: -0.07 to +0.01;
   - IFS ENS: +0.02 to +0.10.
3. **Standard verification does not see it for NeuralGCM and FGN.** Each lead was recalibrated on the first
   half-year (bias, mean amplitude, spread and event probabilities, all linear) and the test rerun on the second
   half. On T850 that leaves:
   - NeuralGCM: -0.178 (continuous) and -0.173 (events);
   - FGN: +0.149 and +0.162;
   - GenCast: +0.039 and +0.022 (not significant);
   - IFS ENS: -0.10 and -0.16.

   So GenCast's jumpiness is mostly static (its spread is too narrow), while NeuralGCM's and FGN's is dynamic:
   it sits in how beliefs change between runs. IFS's near-zero raw value hides two opposite errors.
4. **Naive "jumpiness" is mostly sampling noise.** Without the split-half correction, every system looks jumpy
   (+0.29 to +0.51), and NeuralGCM's sign flips. Comparing run-to-run consistency across ensembles of different
   sizes needs the correction.

![static vs dynamic](results/figures/static_vs_dynamic.png)

## A second domain: time-series foundation models

The same test was run on TSFM quantile forecasts, pre-registered in `tsfm/PLAN.md`:

- GIFT-Eval series windows, each forecast from 8 consecutive origins (`tsfm/`).
- Event: the value at the target exceeds the last value seen at the earliest origin.
- Beliefs come from each model's 9 quantiles. Quantile heads have no sampling noise, so no ensemble correction is
  needed.
- Bootstrap over series.
- A pilot on 632 windows was followed by a pre-registered replication on the other 632.

Pooled result over 1264 series:

| | NEM | CG slope | minus AutoETS | NEM, pilot half | NEM, replication half |
|---|---|---|---|---|---|
| Chronos-Bolt | +0.28 [+0.13, +0.44] | +0.03 [-0.06, +0.11] | +0.27 [+0.11, +0.41] | +0.45 | +0.15 |
| Chronos-2 | +0.36 [+0.22, +0.54] | -0.07 [-0.13, +0.00] | +0.36 [+0.20, +0.51] | +0.50 | +0.26 |
| TiRex | +0.41 [+0.27, +0.58] | -0.08 [-0.14, -0.01] | +0.41 [+0.25, +0.56] | +0.50 | +0.33 |
| TimesFM-2.5 | +0.62 [+0.44, +0.85] | -0.09 [-0.15, -0.02] | +0.62 [+0.41, +0.84] | +0.63 | +0.62 |
| Moirai-2 | +0.79 [+0.59, +1.04] | -0.07 [-0.15, -0.01] | +0.79 [+0.57, +1.04] | +0.87 | +0.72 |
| AutoETS (classical) | +0.00 [-0.10, +0.13] | +0.16 [+0.09, +0.24] | – | -0.09 | +0.11 |
| Gaussian random walk | +0.23 [+0.15, +0.33] | -0.09 [-0.13, -0.04] | +0.23 [+0.12, +0.33] | +0.28 | +0.18 |

What held and what did not:

- **Held.** Every TSFM over-reacts in both halves, by 15-87%, with intervals excluding 0. Pooled, every TSFM is
  jumpier than AutoETS, and AutoETS is close to rational.
- **Did not hold.** The replication half is weaker. Against AutoETS, only TimesFM-2.5 (+0.52) and Moirai-2 (+0.62)
  stay clearly above it. The CG slopes, negative for 4 of 5 TSFMs in the pilot, are near 0 in the replication.
  The halves are different windows, mostly of the same series (437 of 659 series have a window in each).
- **Concentration (exploratory).** The excess is concentrated: the 5% of series with the largest contributions
  carry 69-133% of the net excess. Without them, Moirai-2 (+0.24) and TimesFM-2.5 (+0.10) stay positive and the
  others fall to between -0.09 and +0.04; AutoETS falls to -0.30, so the TSFMs remain above it.
- **No exploitable correction (exploratory).** The one-step correction fitted on one half does not lower the Brier
  score of any TSFM on the other half (`tsfm/correction.py`); it does for AutoETS (-0.4 to -0.5%).
- **Tied quantiles.** TimesFM-2.5 clips forecasts of non-negative series at zero; tied quantiles now count as a
  point mass (`notes/deviations.md`, entry 4), which raised its NEM from +0.42 to +0.62.

- **Dependence (exploratory).** Resampling whole series (659) or whole dataset configurations (18) widens the
  intervals, but every TSFM's gap to AutoETS still excludes 0; leaving out any one configuration keeps each gap at
  +0.22 or more, and each TSFM exceeds AutoETS in 9-12 of the 18 configurations (`tsfm/clustered.py`).

The gap to AutoETS is robust in sign and sample-dependent in size. Excess movement on real series does not by
itself show that a model is incoherent: a Gaussian random walk is coherent, with a wrong model of these series,
and over-reacts by 23%.

### Fed their own forecasts

A second pre-registered test (`tsfm/PLAN-selfgen.md`, results in `tsfm/RESULTS-selfgen.md`) replaces the next
observation at each origin by a draw from the model's own one-step predictive. Under the model's own measure the
beliefs are then a martingale whatever the real series, so a coherent forecaster has NEM_Q = 0 and no outcome is
needed. The random walk's excess vanishes (+0.03, Monte Carlo error 0.013). The TSFMs' does not: NEM_Q is +0.22
to +0.81, which meets the pre-registered criterion. AutoETS, refitted at every origin, keeps some too (+0.14
[+0.09, +0.22]): plugging in re-estimated parameters ignores their uncertainty. Against that yardstick (paired,
`tsfm/selfgen_vs_ets.py`), Chronos-Bolt (+0.23), TiRex (+0.13) and TimesFM-2.5 (+0.66) move more on their own
streams, also on beliefs between 0.1 and 0.9, where their NEM_Q (+0.17 to +0.26) is about as large as their
real-series excess there; Chronos-2 and Moirai-2 do not exceed AutoETS, so their real-series excess is mostly
about the data. The TSFMs' own targets leave their first-origin 10-90% interval in 23-32% of paths (AutoETS and the
random walk: 20%), so their eight-step forecasts are narrower than their own one-step predictives imply.

![TSFMs](results/figures/tsfm.png)

## Pre-registered decision

`notes/preregistration.md` was committed before any statistic was computed. The decision rule gives **GO**:

- NeuralGCM ENS passes P1 (a violation), P2 (differs from IFS ENS), P3 (the drift-robust CG slope agrees in sign
  at 13 of 14 steps) and the sign checks.
- P4 fails. The simple correction p* = p + lam (p - p_prev) lowers the Brier score by only 0.19% (NeuralGCM) to
  0.29% (FGN). The violations are statistically sharp but small in Brier terms. The value is more likely to show
  in decisions that depend on how forecasts change (act now or wait), which is still to be measured.

Deviations from the plan are logged in `notes/deviations.md`:

1. GenCast's store is missing 4 inits, so 12 valid times are dropped for every system.
2. The amplitude and probability recalibration (point 3 above) is exploratory.

## Robustness

- **Other ensemble splits.** Six splits (block, interleaved, four random) change the estimate by at most 0.003:
  NeuralGCM -0.217 to -0.218, GenCast +0.088 to +0.089, IFS ENS -0.020 to -0.023.
- **Ensemble size.** On random subsets of 8 to 56 members, the split-half estimate stays flat: NeuralGCM -0.213
  to -0.225, GenCast +0.087 to +0.091, IFS ENS -0.021 to -0.024. The naive estimate falls from about +3.5 at 8
  members to +0.3 to +0.5 at 50. So the test works with small ensembles, and naive jumpiness is mostly 1/K noise.
  ![ensemble size](results/figures/ensemble_size.png)
- **Rarer events.** At +-2 sd, NeuralGCM is stickier (-0.259) and GenCast less jumpy (+0.066).
- **Regions and seasons.** The same sign holds in the tropics and both extratropics, and in every season.
- **Choice of verifying analysis.** The test between runs is unaffected. The CG slopes at leads of 4 days and more
  barely change between ERA5 and the HRES analysis; at 1-3 days they do. This is one reason to prefer the
  truth-free statistic.

![CG slopes](results/figures/cg_beta.png)

## Two negative results

- **Act now or wait.** A user can commit to protection at leads 15 to 1 days, and later commitments cost more.
  Per-system thresholds are optimized on January-June and evaluated on July-December. Correcting the dynamic
  violation changes the value score by at most 0.005 for any system (`experiments/decision.py`,
  `results/decision_*`). Thresholds tuned per system absorb most of it.
- **Deterministic models.** A single trajectory is not a conditional mean, so these models are expected to fail.
  Truth-based revision tests (`experiments/deterministic.py`) show strong over-reaction at long leads for HRES,
  Pangu, FuXi, Keisler and deterministic NeuralGCM: the CG slope at day 10 runs from -0.18 (FuXi) to -0.39
  (HRES), and the revisions flip sign. The truth-free variance version is ill-conditioned for them, because
  their forecast variance barely changes with lead.

  Averaging into an ensemble is supposed to remove this jumpiness. GenCast and FGN keep some of it. NeuralGCM
  ENS overshoots into stickiness, although its deterministic sibling is jumpy.

## Limits

- **Data.** Two variables at 5.6 degrees; 2020 for GenCast and NeuralGCM, and 2022 for FGN, which is the only
  year WeatherBench2 has for it.
- **Information sets.** Systems start from different analyses (ERA5 or operational). The martingale property
  assumes each system's information grows over time. Cycling data assimilation makes that approximately true, not
  exactly.
- **No mechanism yet.** The leading hypothesis is a mis-set sensitivity to new initial conditions: too low in
  NeuralGCM, too high in FGN. The planned test scales the analysis increment at initialization and checks whether
  excess movement goes to zero. It needs GPU runs of NeuralGCM and WeatherNext 2, whose weights are public.

## Reproduce

```bash
pip install -e .                       # numpy, scipy, xarray, zarr>=3, gcsfs, matplotlib
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false
python experiments/extract.py --systems gencast ifs_ens ngcm_ens --var temperature --level 850 --year 2020
python experiments/pilot.py --var temperature --level 850 --year 2020          # pre-registered analysis
python experiments/mechanism.py --var temperature --level 850 --year 2020      # static vs dynamic
python experiments/extract.py --members --systems ngcm_ens gencast ifs_ens --year 2020 && python experiments/robust.py
python experiments/figures.py
pytest -q                                                                     # estimators on synthetic streams
```

Extraction reads the public WeatherBench2 bucket anonymously, at about 3 minutes per system and variable.

## Files

- `src/wxb/stats.py`: estimators. Excess movement, CG slope, revision autocorrelation, correction, bootstrap.
- `src/wxb/data.py`: WeatherBench2 readers, climatology, half-ensemble extraction.
- `experiments/`: the pilot, mechanism, robustness, regional and naive analyses, and figures.
- `results/`: JSON and text outputs, and figures.
- `notes/`: pre-registration and deviations.
