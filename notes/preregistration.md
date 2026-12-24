# Pre-registration: do AI weather ensembles update their beliefs rationally? (pilot)

Written 2026-12-24 before any statistic of forecasts against each other or against ERA5 was computed. The only
data looked at so far are store metadata, read speed, and member-correlation structure at short leads (used to
choose the split into halves; see "Data-blind checks").

## Question

An ensemble forecast system issues a new forecast for the same valid time every 12 hours. If its probabilities
were the true conditional probabilities given an information set that grows over time, the sequence of
probabilities for a fixed event would be a martingale. Augenblick and Rabin (2021, QJE) turn this into a test:
for a martingale belief p, expected squared movement equals expected uncertainty reduction,

    E[(p_{k+1} - p_k)^2] = E[p_k (1 - p_k) - p_{k+1} (1 - p_{k+1})],

so excess movement X_k = (p_{k+1} - p_k)^2 - [p_k(1 - p_k) - p_{k+1}(1 - p_{k+1})] = (p_{k+1} - p_k)(1 - 2 p_k)
has mean zero. Three properties make this useful for AI ensembles:

1. Between consecutive runs the test needs no observations. It checks the internal consistency of the belief
   path; observations enter only at the last step, where the identity becomes E[(o - p)^2] = E[p (1 - p)].
2. It has a normative scale. Forecast "jumpiness" has been measured for decades (e.g. Zsoter et al. 2009,
   Richardson et al. 2020), but without a benchmark for how much a rational forecast should jump. Here the
   benchmark is the uncertainty reduction, and the statistic is a ratio: normalized excess movement
   NEM = sum X / sum R (0 = rational, 0.2 = beliefs move 20% more than the information justifies).
3. The continuous analogue follows from the law of total variance: the expected squared movement of the
   predictive mean equals the expected drop of the predictive variance, E[(m_{k+1} - m_k)^2] = E[v_k - v_{k+1}];
   its last step is the spread-skill identity E[(y - m)^2] = E[v].

Finite ensembles bias naive estimates (sampling noise looks like movement). Every estimator below multiplies
quantities from two independent halves of the ensemble, so it is unbiased for the infinite-ensemble belief
(checked on synthetic rational streams in `tests/test_stats.py`).

## Data

- Systems, all 2020, WeatherBench2 stores regridded to 64x32 (5.625 degrees, conservative):
  - IFS ENS: physics, operational analysis plus EDA/SV perturbations, 50 members.
  - GenCast: diffusion, ERA5 initial conditions, 56 samples.
  - NeuralGCM ENS: hybrid physics-ML, stochastic, ERA5 initial conditions, 50 realizations.
- Variable: temperature at 850 hPa (T850), standardized as z = (T - mu) / sd. Here mu is the WB2 ERA5 1990-2017
  climatology (by day of year and hour) and sd is computed from ERA5 1990-2017 anomalies with a +-15-day
  window, separately for 00z and 12z.
- Events: E_hi = {z > 1}, E_lo = {z < -1}.
- Inits: every 00z and 12z init of 2020 (732). Leads: 1, 2, ..., 15 days (24-hour multiples).
- Streams: valid times V with all 15 leads available from 2020 inits: 2020-01-16 00z to 2021-01-01 12z, 704 valid
  times x 2048 grid points. Each stream is (p_15d, ..., p_1d, outcome).
- Truth: ERA5 (WB2 6-hourly 64x32). It is used only for the final step and for the CG and Brier statistics.
- Halves: members [0, K/2) and [K/2, K) in store order.
- Weights: cos(latitude).

## Statistics (definitions in `src/wxb/stats.py`)

Primary: NEM_int, the normalized excess movement over the 14 internal steps (15 d -> 1 d), pooled over E_hi and
E_lo (ratio of sums of X and of R), per system.

Secondary:

- NEM per lead step, per event.
- NEM_final (last step, against ERA5).
- The continuous NEM (mean/variance version) and its final step.
- CG slope beta_j: regression of the outcome residual (o - p_j) on the latest revision (p_j - p_{j+1}).
  0 = rational, < 0 = over-reaction, > 0 = under-reaction.
- Revision autocorrelation rho_j between consecutive revisions. 0 = rational, < 0 = flip-flopping.
- Mean drift of revisions.

Inference:

- Paired block bootstrap over 14-day blocks of valid dates, B = 1000, using the same resampled blocks for every
  system. All grid points and both valid hours of a date stay together.
- 95% percentile intervals.

## Predictions and decision rule

No direction is predicted. All tests are two-sided.

- P1 (a violation exists): for at least one system, |NEM_int| >= 0.10 and its 95% interval excludes 0.
- P2 (AI differs from physics): for at least one AI system, |NEM_int(AI) - NEM_int(IFS ENS)| >= 0.10 and the
  paired interval excludes 0.
- P3 (not only drift): for the system(s) passing P1, the drift-robust conditional statistic agrees in sign with
  the NEM violation, with an interval excluding 0, at >= 3 of the 14 steps. The statistic is the CG slope beta_j
  for steps 1-14 with the residual and revision centred per grid point and lead (sign convention: NEM > 0 goes
  with beta < 0).
- P4 (exploitable out of sample): for the system(s) passing P1, the correction p* = p_j + lam_j (p_j - p_{j+1}),
  with lam_j fitted on valid dates before 2020-07-01, lowers the infinite-ensemble Brier score on valid dates
  from 2020-07-01 by >= 1%. The Brier change is pooled over leads 1-7 days, and its interval must exclude 0 under
  a bootstrap that refits lam inside each resample.

Decision:

- **GO** (scale up toward a paper) if P1 and P2 hold and at least one of P3 or P4 holds. A GO also requires the
  violation to have the same sign for E_hi and E_lo and in the continuous version. If one of these disagrees, the
  pilot is extended once to geopotential at 500 hPa before deciding.
- **NO-GO** if P1 fails, or if IFS ENS is the only system that violates (P2 fails).
- A GO is necessary, not sufficient, for a main-track paper. The bar after a GO: the pattern replicates on a
  second variable, and on FGN with IFS ENS for 2022. There should also be a mechanism explaining it (for example
  dispersion error versus time-inconsistent updating), tested with the GPU runs.

## Data-blind checks done before writing this

- Read speed from the public bucket: about 30-100 MB/s.
- Member structure at 6-12 h leads (T850, single init): off-diagonal correlations of member deviations are
  centred on -1/(K-1) for all three systems, with no pairing or blocks. GenCast 12 h median -0.02; IFS ENS 6 h,
  no reciprocal pairs, members 1-2 median correlation -0.01; NeuralGCM 12 h median -0.02. Members are therefore
  treated as exchangeable and split by store order.
- NeuralGCM members already differ at lead 0, so it has initial perturbations.

## Deviations

Any change to the above after the first statistic is seen goes in `notes/deviations.md`, with the reason.

## Addendum (2026-12-24, still before any statistic was computed): mechanism analysis

This is secondary and decides nothing on its own. It informs the main-track judgment after a GO.

The question is whether a violation is static miscalibration (wrong spread or bias at each lead, already visible
to standard verification) or dynamic (the path between runs is inconsistent even after each lead is
calibrated). It is answered in the continuous version, where both adjustments are linear and the split-half
estimators stay unbiased. Both adjustments are fitted on valid dates before 2020-07-01 and evaluated on later
dates:

1. Bias drift: subtract the lead-dependent mean error b_j(g) = mean over training dates of (m_j - y), per grid
   point and lead, from both half means.
2. Spread: scale the variance at each lead by alpha_j = E[(y - m_j)^2] / E[v_j] (training dates, pooled over grid
   points, split-half estimates), so that the spread-skill identity holds at every lead.

Report the continuous NEM on the test dates raw, after (1), and after (1)+(2). A violation that survives (1)+(2)
is the dynamic part.
