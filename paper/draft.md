# Sticky and jumpy: learned forecasters fail a rational-updating test

*Draft, 24 December 2026. All numbers are from `results/` in this repository.*

## Abstract

A forecasting system that is re-run as data arrive produces, for every target, a sequence of beliefs. If those
beliefs were the correct conditional probabilities given a growing information set, they would form a martingale.
They would then, on average, move exactly as much as their uncertainty falls (Augenblick and Rabin, 2021).

We turn this identity into a test for probabilistic forecasters. It needs no observations between runs. A
continuous version follows from the law of total variance, and split-half estimators make the test unbiased for
ensembles of any size. Without that correction, sampling noise dominates: the naive statistic is biased upward by
roughly 25/K, which is +0.4 to +0.5 at 50 members and +3.3 to +3.7 at 8.

We apply the test to two families.

- **Weather.** The WeatherBench2 forecasts of four ensemble systems over five variables and up to five years. The
  physics-based IFS ENS stays within ±0.08 of rational in raw terms, partly because short-range over-reaction
  and medium-range stickiness cancel. FGN and GenCast move 5-15% more than the
  information justifies. NeuralGCM ENS moves about 22% less ("sticky expectations") in all four of its
  variables.
- **Time series.** Five time-series foundation models on 1264 GIFT-Eval series. They move 28-79% too much.
  AutoETS, on the same series, is within 10% of rational. A pre-registered replication on a held-out half
  confirms the sign but not always the gap to AutoETS.

Forecast errors confirm the direction for most systems: the latest revision predicts the error with the sign the
test implies. For NeuralGCM and FGN, and for IFS ENS on T850, the violation survives per-lead recalibration of bias, amplitude,
spread and event probabilities, so standard verification cannot see it. The violations are sharp statistically but small in
Brier terms. We report that, and the null result of a decision analysis, alongside the main findings.

## 1 Introduction

Weather services re-run their ensembles every six or twelve hours, and the same is true of every deployed
forecasting model that is refreshed as data arrive. Users see a sequence of forecasts for the same day. When
consecutive forecasts disagree, the system is called "jumpy". Operational centres track jumpiness, and it is
blamed for lost trust (Zsoter et al., 2009; Richardson et al., 2020; Marchal et al., 2025). ECMWF's advisory
committee recently noted that its machine-learned forecasts are "less jumpy" than the physics-based ones.

But how jumpy should a forecast be? A forecaster that never changes its mind is not good, it is ignoring news.
Jumpiness metrics have no benchmark, so "less jumpy" cannot be read as better or worse.

Economics has the benchmark. A rational belief is a martingale, and Augenblick and Rabin (2021) show that a
martingale's expected squared movement equals its expected reduction in uncertainty. Beliefs that move more than
their uncertainty falls are over-reacting; beliefs that move less are sticky. The test is agnostic about the
information the forecaster has. It does not need observations until the very end, and it has been used on
prediction markets, betting odds and individual forecasters.

We bring the test to machine-learned forecasters. Our contributions:

1. **A test for ensemble and quantile forecasts.** Binary events use the Augenblick-Rabin identity. Means and
   variances use its law-of-total-variance analogue. Split-half estimators are unbiased for any ensemble size,
   and we show the naive estimate is dominated by sampling noise (Section 2).
2. **A decomposition.** Per-lead recalibration separates static miscalibration (wrong spread, amplitude or bias at
   each lead, which standard verification sees) from dynamic violations (inconsistent paths between runs, which
   it does not see). Under calibrated spread, the truth-free statistic and the forecast-error slope of Coibion and
   Gorodnichenko (2015) are tied by NEM = -2β/(1+2β).
3. **Weather ensembles.** In raw terms IFS ENS is within ±0.08 of rational in all 7 variable-years and in each of
   5 years. GenCast and FGN over-react; NeuralGCM ENS is sticky. The NeuralGCM and FGN violations survive
   recalibration, and so does a medium-range stickiness of IFS ENS on T850 that its raw value hides.
4. **Time-series foundation models.** All five TSFMs over-react. A classical state-space model on the same
   series is close to rational at similar accuracy. The effect is robust in sign but its size depends on the
   sample.
5. **Pre-registered and open.** Both studies were pre-registered before any statistic was computed, and
   deviations are logged. We also report what did not work: the violations are worth little in Brier score or in
   a stylized act-now-or-wait decision.

## 2 The test

### 2.1 Identities

Take one target, such as the temperature at one grid point at one valid time, or the next value of a series. Let
p_k be a forecaster's probability of an event E after its k-th update, and let F_k be what it knows then. If
p_k = P(E | F_k) and F_k grows with k, then p is a martingale.

Write u(p) = p(1 - p) and d_k = p_{k+1} - p_k. Then

    d_k^2 - [u(p_k) - u(p_{k+1})] = d_k (1 - 2 p_k),

whose expectation is zero because E[d_k | F_k] = 0. So E[d_k^2] = E[u(p_k) - u(p_{k+1})]: movement equals
uncertainty reduction (Augenblick and Rabin, 2021). Summed over steps, the normalized excess movement

    NEM = Σ X / Σ R,   with X = d (1 - 2 p_old) and R = u(p_old) - u(p_new),

is zero for a rational forecaster. NEM = 0.2 means beliefs move 20% more than the information justifies.

For a continuous target y with predictive mean m_k and variance v_k, the law of total variance gives
E[(m_{k+1} - m_k)^2] = E[v_k - v_{k+1}]. The mean's squared movement equals the drop in predictive variance.

Neither identity uses observations. Observations enter only at the last step, where the two become the
Brier-uncertainty identity E[(o - p)^2] = E[u(p)] and the spread-skill identity E[(y - m)^2] = E[v].

Two further tests use the outcome or the revision path:

- the slope of the forecast error on the latest revision (Coibion and Gorodnichenko, 2015). It is β = 0 when
  rational, β < 0 for over-reaction and β > 0 for under-reaction;
- the autocorrelation of consecutive revisions, ρ = 0 when rational (Nordhaus, 1987).

### 2.2 Finite ensembles

An ensemble of K members estimates p by a frequency p̂. If the members are independent draws given the
initialization, then

    E[(Δp̂)^2] = E[d^2] + (U_k + U_{k+1})/K   and   E[u(p̂)] = (1 - 1/K) U.

The naive NEM is therefore biased upward by about 2U / (K R). With a 24-hour step, 2U is roughly 25 times the
reduction R, so the bias is about +0.5 for K = 50 and +3 for K = 8.

We split each ensemble into two halves A and B that are independent given the initialization. We then use only
products of quantities from different halves:

- movement as Δp̂_A Δp̂_B;
- uncertainty as [p̂_A (1 - p̂_B) + p̂_B (1 - p̂_A)] / 2;
- variance as [s²_A + s²_B + (m_A - m_B)²] / 2.

All three are unbiased for the infinite ensemble. The estimators do not need independence within a half or
across initializations.

On synthetic Bayesian streams (`tests/`) the split-half NEM is zero within 0.03, the naive estimate is not, and an
injected over-reaction is detected. On real ensembles, subsampling 8 to 56 members leaves the split-half estimate
unchanged to within 0.012, while the naive estimate falls roughly as 1/K (Figure 5).

### 2.3 Static and dynamic violations

Static errors at each lead also move NEM:

- a forecaster with rational means but variance scaled by s² has NEMc = 1/s² - 1;
- one whose anomalies are scaled by γ has NEMc = γ² - 1 and β = (1 - γ)/γ.

Both are visible to standard per-lead verification. To isolate the rest, we fit four linear maps per lead on the
first half of each year (bias, amplitude by the Mincer-Zarnowitz slope, spread, and a linear recalibration of
event probabilities), then rerun the test on the second half. What remains is dynamic: each lead is calibrated,
but the path between leads is not.

With calibrated spread, MSE_{k} - MSE_{k+1} = E[d^2](1 + 2β), so NEMc = -2β/(1+2β). The truth-free statistic and
the error-based slope then measure the same thing.

### 2.4 The cost of a violation

The one-step correction p* = p + λ d has Brier score BS - 2λC + λ²M, where C = E[(o - p) d] and M = E[d²]. It is
minimised at λ = β, with gain β² M. Because M is small next to the Brier score, a sharp violation can be worth
little in accuracy. Section 6 measures this.

## 3 Data and design

**Weather.** We use WeatherBench2 forecasts regridded to 64 x 32 (5.6 degrees):

| System | Type | Members | Years | Initial conditions |
|---|---|---|---|---|
| IFS ENS (ECMWF) | physics | 50 | 2018-2022 | operational analysis |
| GenCast | diffusion | 56 | 2020 | ERA5 |
| NeuralGCM ENS | stochastic hybrid | 50 | 2020 | ERA5 |
| FGN (WeatherNext 2) | functional perturbations | 64 (4 models x 16) | 2022 | HRES |

- **Variables:** temperature at 850 hPa, geopotential at 500 hPa, wind speed at 850 hPa, specific humidity at
  700 hPa, and 2 m temperature (not available for NeuralGCM).
- **Standardization:** values are standardized by the ERA5 1990-2017 climatology (mean by day of year and hour;
  standard deviation over a ±15-day window).
- **Events:** anomalies above +1 or below -1 standard deviation; binary results pool the two.
- **Streams:** inits at 00z and 12z, leads of 1 to 15 days in 24-hour steps, about 700 valid times x 2048 grid
  points per variable-year.
- **Halves:** chosen from the store order after checking the member structure (no pairing); FGN halves take 8
  members from each of its 4 models.
- **Verification:** each system is verified against the analysis it starts from (ERA5 or HRES).
- **Inference:** a paired block bootstrap over 14-day blocks of valid dates.

**Time series.** We use GIFT-Eval windows from a companion study.

- Annual series and all-zero contexts are dropped. The even-positioned 632 windows form the pilot and the other
  632 a held-out replication.
- Each series is forecast from 8 consecutive origins.
- The event is that the value at the target exceeds the last value seen at the earliest origin.
- Beliefs come from each model's 9 quantiles, interpolated in probit space.
- Quantile heads have no sampling noise, so no ensemble correction is needed.
- TSFMs: Chronos-Bolt-small, Chronos-2, TiRex, TimesFM-2.5 and Moirai-2.
- References: AutoETS, a Gaussian random walk and a seasonal random walk.
- Inference: bootstrap over series.

**Pre-registration.** Both studies were pre-registered (`notes/preregistration.md`, `tsfm/PLAN.md`) before any
statistic was computed.

- Weather GO rule: at least one AI system with |NEM| ≥ 0.10, an interval excluding 0, a difference from IFS ENS,
  and support from the error-based slope or an out-of-sample gain.
- TSFM GO rule: at least 3 of 5 TSFMs with |NEM| ≥ 0.10 and a matching CG sign.

Two deviations are logged: 12 valid times dropped because GenCast's store is missing 4 inits, and the amplitude
and probability recalibration added as exploratory.

## 4 Weather ensembles

**Main result (Table 1, Figure 1).** NEM, binary events, 95% intervals:

| | T850 2020 | Z500 2020 | WS850 2020 | Q700 2020 | T2m 2020 | T850 2022 | T2m 2022 |
|---|---|---|---|---|---|---|---|
| IFS ENS | -0.023 [-0.036, -0.010] | -0.037 [-0.056, -0.020] | +0.006 [-0.007, +0.019] | +0.038 [+0.027, +0.051] | -0.006 [-0.023, +0.010] | -0.073 [-0.087, -0.057] | -0.019 [-0.034, -0.001] |
| GenCast | +0.089 [+0.067, +0.112] | +0.064 [+0.043, +0.086] | +0.091 [+0.075, +0.109] | +0.083 [+0.068, +0.099] | +0.052 [+0.033, +0.070] | – | – |
| NeuralGCM ENS | -0.216 [-0.233, -0.200] | -0.222 [-0.243, -0.203] | -0.212 [-0.225, -0.199] | -0.208 [-0.222, -0.195] | – | – | – |
| FGN | – | – | – | – | – | +0.146 [+0.127, +0.166] | +0.118 [+0.095, +0.140] |

The continuous version agrees in sign and size; for T850 2020 it is -0.054, +0.088 and -0.232. IFS ENS on T850
stays near zero in each year from 2018 to 2022: +0.020, -0.016, -0.023, -0.031 and -0.073.

The ordering never changes. In raw terms the physics ensemble is close to rational. GenCast and FGN over-react, and
NeuralGCM under-reacts by about a fifth. The pattern holds in the tropics and both extratropics and in every
season. NeuralGCM is stickier for rarer events (-0.26 at ±2 sd) and GenCast less jumpy (+0.07).

**Errors confirm the direction (Figure 2).** Slopes of the error on the latest revision, at leads of 4 days and
more, verified against each system's own analysis:

- NeuralGCM ENS: +0.09 to +0.30, rising with lead (it should have moved further);
- FGN: -0.04 to -0.08 (it should have moved less);
- GenCast: -0.07 to +0.01;
- IFS ENS: +0.02 to +0.10.

The revision autocorrelation tells the same story: positive for NeuralGCM ENS (+0.04 to +0.09, momentum) and
negative for FGN (-0.03 to -0.06, flip-flop). At 1-3 days the slopes depend on whether ERA5 or HRES is the truth,
which is one reason to prefer the truth-free statistic.

A one-parameter scaled-update model links the two statistics. It predicts the CG slope from NEM alone and fits
NeuralGCM (+0.14 predicted against +0.18 observed on T850; +0.16 against +0.14 on Z500) and GenCast (-0.04
against -0.03).

**Static or dynamic (Figure 3).** After per-lead recalibration of bias, amplitude, spread and event probabilities
on the first half-year, the test on the second half gives:

- NeuralGCM ENS: -0.18 for means, -0.17 for events (T850);
- FGN: +0.15 and +0.16;
- GenCast: +0.04 and +0.02, the second not significant;
- IFS ENS: -0.10 and -0.16.

So GenCast's jumpiness is mostly static. Its spread is too narrow by 14-17% in variance at leads of 1 to 6 days,
and that alone produces over-movement. NeuralGCM's and FGN's violations are dynamic. IFS's near-zero raw value hides two
errors of opposite sign: short-range over-confidence and medium-range stickiness.

**Deterministic models.** A single trajectory is not a conditional mean, so these models should fail. HRES,
Pangu, FuXi, Keisler and deterministic NeuralGCM all do: at 9 days the error slope ranges from -0.18 (FuXi) to
-0.39 (HRES), and consecutive revisions flip sign. Averaging into an ensemble should remove this. GenCast and FGN
keep some of it. NeuralGCM ENS overshoots into stickiness, although its deterministic sibling is jumpy.

## 5 Time-series foundation models

Table 2 and Figure 4 pool the pre-registered pilot (632 series) and the pre-registered held-out replication (the
other 632).

| | NEM (pooled) | CG slope | minus AutoETS | pilot | replication |
|---|---|---|---|---|---|
| Chronos-Bolt | +0.28 [+0.13, +0.44] | +0.03 [-0.06, +0.11] | +0.27 [+0.11, +0.41] | +0.45 | +0.15 |
| Chronos-2 | +0.36 [+0.22, +0.54] | -0.07 [-0.13, +0.00] | +0.36 [+0.20, +0.51] | +0.50 | +0.26 |
| TiRex | +0.41 [+0.27, +0.58] | -0.08 [-0.14, -0.01] | +0.41 [+0.25, +0.56] | +0.50 | +0.33 |
| TimesFM-2.5 | +0.42 [+0.24, +0.63] | -0.06 [-0.13, +0.01] | +0.41 [+0.23, +0.61] | +0.46 | +0.38 |
| Moirai-2 | +0.79 [+0.59, +1.04] | -0.07 [-0.15, -0.01] | +0.79 [+0.57, +1.04] | +0.87 | +0.72 |
| AutoETS | +0.00 [-0.10, +0.13] | +0.16 [+0.09, +0.24] | – | -0.09 | +0.11 |
| Gaussian random walk | +0.23 [+0.15, +0.33] | -0.09 [-0.13, -0.04] | +0.23 [+0.12, +0.33] | +0.28 | +0.18 |

**What the table shows.**
- Pooled, every TSFM over-reacts, by 28-79%, and is jumpier than AutoETS. AutoETS is close to rational and, by
  its error slope, slightly sticky.
- A Gaussian random walk, which treats every new point as permanent, over-reacts by 23%. The TSFMs behave more like
  it than like ETS.
- Accuracy at the newest origin is similar across models (Brier 0.094-0.124; AutoETS 0.115), so the difference is
  in the updating.

**The replication is weaker.**
- All five TSFMs keep NEM > 0 with intervals excluding 0.
- Against AutoETS, only TimesFM-2.5 (+0.28) and Moirai-2 (+0.62) stay clearly above.
- The error slopes, negative for four TSFMs in the pilot, are near 0.

**The excess is concentrated (exploratory).** The 5% of series with the largest contributions carry a quarter of
the total. Without them, Moirai-2 stays positive, Chronos-2 and TiRex fall to about 0, and AutoETS falls to -0.29.

We read the TSFM result as robust in sign and sample-dependent in size.

## 6 What the violations cost

**Accuracy.** The best one-step correction (Section 2.4), fitted on the first half-year, lowers the out-of-sample
Brier score by 0.19% (NeuralGCM, T850), 0.24% (NeuralGCM, Z500) and 0.29% (FGN). For IFS ENS and GenCast it does
nothing. For TSFMs, fitting the correction per step across heterogeneous series does not beat the raw forecasts
out of sample.

**Decisions.** In a stylized decision, a user may commit to protection at any lead from 15 to 1 days, at a cost
that rises as the event approaches. Thresholds are optimized per system on the first half-year. Correcting the
dynamic violation changes the value score by at most 0.005 for any system and cost setting. Thresholds tuned to
each system absorb it.

The violations are real and consistent but cheap, at least for these uses. We see them as a diagnostic: a
property of learned forecasters that accuracy metrics do not measure. They are not a free source of skill.

## 7 Related work

**Rational expectations tests.** Martingale tests of forecast efficiency go back to Nordhaus (1987); Patton and
Timmermann (2012) derive multi-horizon bounds. Coibion and Gorodnichenko (2015) and Bordalo et al. (2020) use
error-on-revision regressions to separate under- and over-reaction in surveys. Augenblick and Rabin (2021)
introduce the movement-uncertainty identity, and Augenblick, Lazarus and Thaler (2025) relate over- and
under-reaction to signal strength.

**Forecast consistency in meteorology.** Jumpiness indices and flip-flop counts (Zsoter et al., 2009), divergence
between successive ensembles (Richardson et al., 2020), and the use of run-to-run changes as predictors (Marchal
et al., 2025) all measure movement without a benchmark. Lagged ensembles of AI models are benchmarked by
Brenowitz et al. (2025). Fair scores correct the ensemble-size bias of verification scores (Ferro, 2014). Our
split-half estimators do the same for movement.

**AI weather ensembles.** GenCast (Price et al., 2025), NeuralGCM (Kochkov et al., 2024), FGN (Alet et al., 2025)
and AIFS ENS (Lang et al., 2024) are evaluated lead by lead on CRPS, spread-skill and reliability (Rasp et al.,
2024).

**Forecast stability in ML.** Stability metrics for global models and TSFMs measure revision size or penalize
revisions not repaid by accuracy. Examples are Godahewa et al. (2025), Zanotti (2025, arXiv:2506.05776), Potosnak et al. (2025,
arXiv:2510.04487) and the NeurIPS 2026 study of TSFM stability under
intermittent demand. None has a normative benchmark of how much a forecast should move.

**Martingale tests of learned models.** Falck et al. (2024) test in-context learning in language models for the
martingale property, and Paleka et al. (2025) check the consistency of LLM forecasters.

## 8 Discussion and limits

**Why would learned forecasters fail?** Our leading hypothesis is that each model's response to new initial
information is mis-set: too weak in NeuralGCM ENS, too strong in FGN and in the TSFMs. The physics ensemble is
no clean benchmark: its near-zero raw value combines short-range over-reaction with medium-range stickiness, and
after recalibration its T850 events are about as sticky as NeuralGCM's (-0.16 against -0.17). The planned test is causal. Initialize NeuralGCM
from b + κ(a - b), where b is its own 12-hour background and a the new analysis, and check whether κ > 1 removes
the stickiness. The code is in `gpu/`; the model weights are public.

**What a reader should take away.** "Less jumpy" is not "better": NeuralGCM ENS is the least jumpy system in
naive terms and the furthest from rational. Run-to-run consistency should be reported relative to uncertainty
reduction and corrected for ensemble size.

**Limits.**
- Coarse 5.6-degree fields, one year per AI weather system, and a TSFM effect whose size depends on the
  sample.
- Systems start from different analyses.
- The martingale property assumes information grows over time, which cycling data assimilation and long TSFM
  contexts satisfy only approximately.
- The test detects violations; it does not by itself say how to fix them, and the obvious fixes are worth little.

## 9 Reproducibility

Everything is in the repository.

- Extraction from the public WeatherBench2 bucket takes about 3 minutes per system and variable.
- The pre-registered analyses (`experiments/pilot.py`, `tsfm/analyze.py`) write the numbers above.
- The exploratory analyses are labelled as such.
- Synthetic tests check the estimators.
- The pre-registrations and the deviations log are under `notes/` and `tsfm/`.

## References

- Alet, F. et al. (2025). Skillful joint probabilistic weather forecasting from marginals (FGN). arXiv:2506.10772.
- Augenblick, N. and Rabin, M. (2021). Belief movement, uncertainty reduction, and rational updating. *QJE* 136(2), 933-985.
- Augenblick, N., Lazarus, E. and Thaler, M. (2025). Overinference from weak signals and underinference from strong signals. arXiv:2109.09871.
- Bordalo, P., Gennaioli, N., Ma, Y. and Shleifer, A. (2020). Overreaction in macroeconomic expectations. *AER* 110(9).
- Brenowitz, N. et al. (2025). A practical probabilistic benchmark for AI weather models. arXiv:2401.15305.
- Coibion, O. and Gorodnichenko, Y. (2015). Information rigidity and the expectations formation process. *AER* 105(8).
- Falck, F. et al. (2024). Is in-context learning in large language models Bayesian? A martingale perspective. *ICML*.
- Ferro, C. (2014). Fair scores for ensemble forecasts. *QJRMS* 140.
- Kochkov, D. et al. (2024). Neural general circulation models for weather and climate. *Nature* 632.
- Lang, S. et al. (2024). AIFS-CRPS: ensemble forecasting using a model trained with a loss function based on the CRPS. arXiv:2412.15832.
- Marchal, H., Bouttier, F. and Nuissier, O. (2025). Is considering (in)consistency between runs so useless for weather forecasting? *NHESS* 25, 2613-2628.
- Nordhaus, W. (1987). Forecasting efficiency: concepts and applications. *REStat* 69(4).
- Paleka, D. et al. (2025). Consistency checks for language model forecasters. *ICLR*.
- Patton, A. and Timmermann, A. (2012). Forecast rationality tests based on multi-horizon bounds. *JBES* 30(1).
- Price, I. et al. (2025). Probabilistic weather forecasting with machine learning (GenCast). *Nature* 637.
- Rasp, S. et al. (2024). WeatherBench 2. *JAMES* 16.
- Richardson, D., Cloke, H. and Pappenberger, F. (2020). Evaluation of the consistency of ECMWF ensemble forecasts. *GRL* 47.
- Zsoter, E., Buizza, R. and Richardson, D. (2009). "Jumpiness" of the ECMWF and Met Office EPS control and ensemble-mean forecasts. *MWR* 137.
- Godahewa, R. et al. (2025). On forecast stability. *IJF* 41(4), 1539-1558.
- Potosnak, W. et al. (2025). Forking-sequences. arXiv:2510.04487.
- Zanotti, M. (2025). Analyzing the retraining frequency of global forecasting models. arXiv:2506.05776.
- TSFMs: Chronos (Ansari et al., 2024), Chronos-2 (2025), TiRex (Auer et al., 2025), TimesFM (Das et al., 2024), Moirai 2.0 (2025). GIFT-Eval (Aksu et al., 2024). To check against the model cards before submission.
