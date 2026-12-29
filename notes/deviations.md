# Deviations from notes/preregistration.md

## 1. Missing GenCast forecasts (found in the first pilot run, 2026-12-24)

The first run gave NaN for some GenCast continuous statistics. Cause: the GenCast store has no data for 4 inits
(2020-02-20 00z to 2020-02-21 12z) at leads 2, 3, 4 and 15 days (16 init-lead cells, whole grid NaN). The
binary frequencies had silently counted the NaN members as "no event", which shows up as fake belief jumps.

Fix: drop every valid time whose 15-forecast stream has a missing cell, for all three systems, so the
comparison stays paired. The rule is mechanical and decided before seeing the corrected numbers. The first
run is kept as results/pilot_temperature850_2020_unmasked.{json,txt}. IFS ENS and NeuralGCM ENS have no missing
cells, so their numbers change only through the 12 dropped valid times (the 16 missing init-lead cells fall on 12 of them).

## 2. Exploratory extension of the mechanism analysis (added after the pilot result)

The pre-registered addendum removes only bias and spread. It does not remove a static error in the amplitude of
the mean: an ensemble mean that is too damped or too strong at each lead also scales the revisions. So the
amplitude must be removed too before calling a violation "dynamic". `experiments/mechanism.py` therefore adds:

- a per-lead Mincer-Zarnowitz slope for the mean;
- per-lead linear recalibration of the event probabilities.

Both are fitted on the first half-year and applied to the second. This is exploratory and labelled as such
wherever it is reported. The pre-registered numbers are unchanged.
