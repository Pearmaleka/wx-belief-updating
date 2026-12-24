# Pre-registration: do time-series foundation models update their beliefs rationally? (pilot)

Written 2026-12-24 before any TSFM forecast for this pilot was produced. Same test as the weather study
(notes/preregistration.md), applied to quantile forecasts of TSFMs over rolling origins.

## Design

- **Items.** The GIFT-Eval items of the monoculture study (1360 series windows, 19 configs). Annual configs
  (horizon 6) and all-zero contexts are dropped; every other remaining item is kept (by position): 632 base
  items.
- **Belief stream.** For a base item with context x (length n) and first future value y_T, the eight forecasts
  are made from origins T-s, s = 7, ..., 0. Origin T-s uses context x[: n - s] with horizon 8, and its forecast
  for y_T has lead s + 1.
- **Event.** E = {y_T > c} with c = x[n - 8], the last value seen at the earliest origin ("will the series be
  higher 8 steps after the first forecast?"). The belief p_s = 1 - F_s(c), where F_s is the predictive CDF from
  the 9 quantiles. It is piecewise linear in probit space between quantiles, with linear probit tails.
- **Models (quantile heads, deterministic):** Chronos-Bolt-small, Chronos-2, TimesFM-2.5, TiRex, Moirai-2.
  Reference model: AutoETS (statsforecast).
- **Why no finite-ensemble correction.** Every model returns quantiles, so beliefs have no sampling noise.
  Moirai-2 and TimesFM-2.5 emit quantiles directly.

## Statistics

- **NEM_int:** sum of X / sum of R over the 7 internal steps, with X = (p_new - p_old)(1 - 2 p_old) and
  R = u(p_old) - u(p_new), u(p) = p(1 - p). 0 = rational; > 0 = beliefs move more than the information justifies.
- **Final step:** (o - p_0)(1 - 2 p_0) relative to u(p_0).
- **CG slope:** beta = sum (o - p_new)(p_new - p_old) / sum (p_new - p_old)^2, pooled over steps.
- **Revision autocorrelation:** rho.
- **Inference:** bootstrap over base series (B = 1000), 95% percentile intervals.

## Predictions and decision

Earlier evidence: in the monoculture rationality pilot, revisions without news were 48-101% of real revisions.
Expected direction is therefore NEM > 0, but tests are two-sided.

- T1: at least 3 of the 5 TSFMs have |NEM_int| >= 0.10 with an interval excluding 0.
- T2: for those models, the CG slope has the matching sign (NEM > 0 with beta < 0, or NEM < 0 with beta > 0), with
  an interval excluding 0.

**GO** (TSFMs become a second domain in the paper) if T1 and T2 hold. Otherwise the TSFM result is reported as a
null or mixed finding, and the paper stays on weather.

## Addendum (2026-12-24, after the pilot): replication on the other half

The pilot used every other eligible window (632). The remaining 632 windows (odd positions) are an independent
replication sample; none of their forecasts existed when this was written. Same models, event, statistics and
criteria; forecasts carry the prefix `ar2-`; results go to `results/tsfm_replication.json`. The prediction is the
pilot's direction: every TSFM has NEM > 0 with an interval excluding 0, and AutoETS's is smaller than every TSFM's.
