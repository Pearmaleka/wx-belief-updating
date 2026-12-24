# Deviations from notes/preregistration.md

## 1. Missing GenCast forecasts (found in the first pilot run, 2026-12-24)

The first run gave NaN for some GenCast continuous statistics. Cause: the GenCast store has no data for 4 inits
(2020-02-20 00z to 2020-02-21 12z) at leads 2, 3, 4 and 15 days (16 init-lead cells, whole grid NaN). The
binary frequencies had silently counted the NaN members as "no event", which shows up as fake belief jumps.

Fix: drop every valid time whose 15-forecast stream has a missing cell, for all three systems, so the
comparison stays paired. The rule is mechanical and decided before seeing the corrected numbers. The first
run is kept as results/pilot_temperature850_2020_unmasked.{json,txt}. IFS ENS and NeuralGCM ENS have no missing
cells, so their numbers change only through the 16 dropped valid times.
