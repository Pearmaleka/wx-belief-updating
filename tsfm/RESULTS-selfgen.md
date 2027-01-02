# Self-generated coherence test: results (2027-01-02)

Pre-registration: `tsfm/PLAN-selfgen.md`, committed (ae137ea, 2027-01-02 02:11 +08:00) before any TSFM forecast on
self-generated data. Code: `tsfm/selfgen.py` (streams) and `tsfm/selfgen_analyze.py` (statistics). Outputs:
`results/selfgen/*_M4.npz` and `results/selfgen_summary.json`. Design: 1264 windows, 4 paths each, seed 0, common
random numbers across models. Intervals are 95% bootstrap intervals over series (B = 2000), paired for real - Q.

| | NEM real | NEM_Q | real - NEM_Q | beta_Q | F_cal^Q | drift p7 - p0 | own targets outside own 10-90% |
|---|---|---|---|---|---|---|---|
| Random walk, sd fixed (control) | +0.25 | +0.03 [+0.01, +0.06] | +0.22 [+0.11, +0.34] | -0.01 | 1.01 | +0.007 | 18.9% |
| Random walk, sd re-estimated | +0.23 | +0.03 [+0.01, +0.06] | +0.20 [+0.09, +0.32] | -0.01 | 1.01 | +0.007 | 18.7% |
| Chronos-Bolt | +0.28 | +0.37 [+0.26, +0.49] | -0.09 [-0.25, +0.08] | -0.06 [-0.10, -0.03] | 1.20 [1.09, 1.32] | +0.011 | 32.3% |
| Chronos-2 | +0.36 | +0.22 [+0.13, +0.33] | +0.15 [-0.03, +0.33] | -0.07 [-0.10, -0.03] | 1.06 [0.96, 1.16] | -0.002 | 29.6% |
| TiRex | +0.41 | +0.28 [+0.19, +0.38] | +0.14 [-0.02, +0.29] | -0.09 [-0.12, -0.05] | 1.06 [0.97, 1.15] | +0.004 | 23.3% |
| TimesFM-2.5 | +0.62 | +0.81 [+0.61, +1.05] | -0.18 [-0.42, +0.07] | -0.14 [-0.17, -0.10] | 1.32 [1.17, 1.49] | +0.021 [+0.011, +0.033] | 29.2% |
| Moirai-2 | +0.79 | +0.25 [+0.12, +0.41] | +0.54 [+0.32, +0.79] | -0.09 [-0.13, -0.04] | 1.03 [0.92, 1.16] | +0.019 [+0.008, +0.029] | 31.9% |

The last column is the share of paths whose self-generated target falls outside the 10-90% interval of the model's
own 8-step forecast at the first origin. Coherence gives 20%. On real data the shares are 17-24% for the TSFMs and
17.5% for the random walk.

## Pre-registered decisions

- **S (software check): failed by chance.** The check failed on the pre-registered seed (+0.034, 2.5 standard
  errors). Five further seeds average +0.004 (sd 0.011), and no code change was made (`notes/deviations.md`,
  entry 5). The control's real-data excess (+0.25) vanishes on its own draws, as the theory says it should for
  a coherent forecaster with a wrong model.
- **Q1 (incoherence): holds.** All five TSFMs have |NEM_Q| >= 0.10 with an interval excluding 0 (+0.22 to +0.81).
  With the 18 dataset configurations resampled, four intervals exclude 0; Moirai-2's is [-0.01, +0.72].
- **Q2 (share):**
  - Chronos-Bolt and TimesFM-2.5 have NEM_Q at least NEM_real, so their real-data excess reads as incoherence.
  - Chronos-2, TiRex and Moirai-2 read as both. Moirai-2 is mostly misspecification: real - Q is +0.54
    [+0.32, +0.79].

## Exploratory

- **The split under Q.** The error-on-revision slope is negative for every TSFM, with an interval excluding 0
  (beta_Q -0.06 to -0.14): each model over-reacts to its own draws. Calibration drift adds for Chronos-Bolt and
  TimesFM-2.5 (F_cal^Q 1.20 and 1.32).
- **Horizon consistency.** Self-generated targets leave the model's own first-origin 10-90% interval in 23-32% of
  paths (random walk 19%). The excess is in both tails for Chronos-Bolt (15% below, 17% above), Chronos-2 (14%, 15%)
  and TiRex (13%, 11%), and mostly above for TimesFM-2.5 (13%, 16%) and Moirai-2 (11%, 21%). The TSFMs' 8-step
  forecasts are narrower than their own iterated one-step predictives imply, and Moirai-2's are also lower.
- **Breadth across datasets.** NEM_Q > 0 in 15-16 of 18 datasets for Chronos-Bolt, Chronos-2, TiRex and
  TimesFM-2.5, and in 11 of 18 for Moirai-2. For comparison, the real-data gap to AutoETS appears in 9-12 of 18.
- **AutoETS yardstick (pre-registered as exploratory).** AutoETS refitted at every origin on its own streams, every
  4th window (316 x 4 paths): NEM_Q +0.13 [+0.05, +0.21], while its real NEM on the same windows is -0.08. Plugging
  in re-estimated parameters ignores their uncertainty, so refitting alone creates some incoherence; the random walk,
  which re-estimates only a scale from 1000 points, has +0.03. Paired against AutoETS on the same windows and
  uniforms (`tsfm/selfgen_vs_ets.py --every 4`): Chronos-Bolt +0.32 [+0.08, +0.60], TimesFM-2.5 +0.59 [+0.26, +1.08]
  and Moirai-2 +0.35 [+0.08, +0.75] exceed it; Chronos-2 +0.09 [-0.11, +0.33] and TiRex +0.14 [-0.02, +0.33] do not
  clearly. AutoETS's own targets leave its first-origin 10-90% interval in 19% of paths, so the horizon
  inconsistency is the TSFMs' own. An all-window AutoETS run is in progress.
- **Still to run:** the Chronos-3-small arm with 103 quantile levels, which tests the tail rule.
