# Pre-registration: are TSFMs coherent under their own predictive? (self-generated streams, NEM_Q)

Written 2027-01-02, before any TSFM forecast on self-generated data was produced. It extends the TSFM study
(`tsfm/PLAN.md`) with the same test, applied to streams that each model generates itself.

## Question

On real series every TSFM moves its event probabilities more than their uncertainty reduction justifies (NEM > 0,
`results/tsfm_pooled.json`). Two explanations predict this:

- **Misspecification.** The model is a coherent forecaster under a wrong model of the world, as a Gaussian random
  walk is on mean-reverting series.
- **Incoherence.** The model's forecasts are not the beliefs of any single coherent forecaster. Its long-lead
  predictive disagrees with what its own one-step predictive implies, or its outputs jitter as the context grows.

Under the model's own predictive measure Q, a coherent forecaster's probabilities form a martingale. The identity
E[movement] = E[uncertainty reduction] then holds without any outcome, whatever the real data are. NEM on streams
that the model generates itself (NEM_Q) therefore measures incoherence alone.

## Design (`tsfm/selfgen.py`)

- **Windows.** All 1264 windows of the TSFM study (pilot and replication halves). Each starts from its real
  context at the earliest origin, with the real event: the target, 8 steps later, lies above c, the last value
  seen there. So NEM_Q and the real NEM start from the same first belief p_0.
- **Stream.** At each of the 8 origins the model forecasts 8 steps from the current context with the same code
  as the real run, and p_k = P(y_T > c) is read at the lead that reaches the target. A draw from the model's
  one-step predictive is then appended, and the next origin is forecast from the longer context. The contexts stay
  nested, and their lengths equal the real contexts' lengths.
- **Predictive.** The predictive is the CDF that the beliefs use: probit-linear between the nine quantiles,
  linear probit tails, tied quantiles as a point mass. One sampling rule is added: when the lowest quantiles tie
  (TimesFM-2.5 clips non-negative series at zero), no mass goes below them. This changes no belief whose
  threshold is at or above the lowest quantile; the run counts thresholds below a tied lowest quantile.
- **Paths and seed.** M = 4 paths per window, seed 0. Common random numbers: the uniform behind each draw depends
  only on (window, path, step).
- **Models.** Chronos-Bolt-small, Chronos-2, TiRex, TimesFM-2.5, Moirai-2, with the settings of the real run.
- **Controls.**
  - rw-frozen: a Gaussian random walk with its step sd fixed at the first origin. It is exactly coherent, so
    it checks the software.
  - rw: the real analysis's random walk, whose sd is re-estimated at every origin.
- **Debug run.** A run on every 16th window with M = 2 times the models and checks the code. Its windows belong to
  the full sample, and no decision is based on it.

## Statistics

- **NEM_Q.** Sum of X over sum of R across the 7 internal steps, pooled over windows and paths, as in
  `tsfm/analyze.py`.
- **Drift.** D = mean of (p_7 - p_0), plus the per-step mean revision. Both are first-moment martingale checks.
- **Split under Q.** The outcome is drawn from the last origin's one-step predictive, so o* = 1{y*_T > c}. The
  split gives F_cal^Q and beta^Q, which coherence predicts to be 1 and 0.
- **Comparison.** NEM_real - NEM_Q, with NEM_real the corrected real-data value on the same windows.
- **Intervals.** 95% percentile intervals (B = 2000) from a bootstrap over series: paths nest in windows, and
  windows nest in series. The pair (NEM_real, NEM_Q) is resampled jointly. A bootstrap over the 18 dataset
  configurations is also reported.

## Decisions

- **S (software).** rw-frozen must give |NEM_Q| and |D| within two bootstrap standard errors of 0. If it fails,
  no TSFM result is interpreted until the code is fixed; the fix is logged.
- **Q1 (incoherence).** At least 3 of the 5 TSFMs have |NEM_Q| >= 0.10 with an interval excluding 0. If this
  holds, the TSFMs are incoherent under their own predictive. If it fails, they are coherent to within 0.10.
- **Q2 (share).** For each TSFM, report NEM_real - NEM_Q with its paired interval.
  - If NEM_Q is within 0.10 of 0 for a model, its real-data excess is read as misspecification.
  - If NEM_Q is at least NEM_real, the real-data excess is read as incoherence.
  - Otherwise, as both.
  - NEM is a ratio and the two streams differ, so NEM_real - NEM_Q is a comparison, not an exact additive split.

Tests are two-sided. The predicted direction, from the earlier no-news pilot (revisions 48-101% as large without
news), is NEM_Q > 0.

## Exploratory (labelled as such if reported)

- **Chronos-3-small with dense quantile levels (0.01-0.99).** Both the real data and self-generated streams,
  showing how much the tail rule matters.
- **Truncated sampling.** Draws restricted to the 0.1-0.9 quantile range. This changes Q, so it is a sensitivity
  check, not a coherence test.
- **AutoETS refitted at every origin** on every 4th window, on the last 1024 points as in the real run. It is a
  yardstick for the incoherence that re-estimation alone creates.
- **Per-dataset values and a random-effects summary** across the 18 configurations.
