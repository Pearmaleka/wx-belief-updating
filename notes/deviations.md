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

## 3. Initialization experiment: reduced-precision GPU arithmetic (found 2027-01-01)

Not part of the pre-registration (the initialization experiment came later), recorded here for the audit trail.
The first kappa runs (`~/ngcm_kappa`, `~/ngcm28_kappa` on the cluster) used JAX's default float32 matmul precision,
which is TF32 on NVIDIA GPUs. Against WeatherBench2's NeuralGCM ENS (same checkpoint, same inits) their decoded
initial state differed by about 5 m in Z500 and 0.2 K in T850, mostly in the tropics, and the 1-day error was about
twice WeatherBench2's; a CPU recompute of the same code matched WeatherBench2. A GPU run with
`--matmul-precision highest` (3080 Ti, 2020-01-11) matches WeatherBench2 at lead 0 and at 1-2 days
(`experiments/wb2_gap.py`). All arms of both checkpoints are therefore rerun in full precision with the same
design and rng keys (`gpu/slurm_fp32_rerun.sh`, outputs `~/ngcm_fp32` and `~/ngcm28_fp32`). The paper will report
the full-precision runs; the TF32 runs are kept and compared with them arm by arm.

## 4. TSFM beliefs: tied quantiles (found 2027-01-02)

The pre-registered belief map (`tsfm/PLAN.md`) turns the nine quantiles into P(y_T > c) by probit interpolation.
When quantiles tied, the code kept the lowest tied level, so at an atom v holding the levels 0.1-0.5 it set
P(Y <= v) = 0.1 instead of 0.5. Only TimesFM-2.5 produces ties: it was run with `infer_is_positive=True`, which
clips forecasts of non-negative series at zero. 24% of its forecasts have tied quantiles, and in 6.5% the threshold
c sits on the tied value (mostly car_parts/M, bizitobs_l2c/H and bitbrains_fast_storage/H). `cdf_from_quantiles`
now treats tied quantiles as a point mass with a right-continuous CDF (P(Y <= v) is the last tied level); without
ties it is unchanged (largest difference 2e-16 over 2000 random quantile sets). Chronos-2 has one forecast
with ties out of 10112 (its pooled beta moves from -0.0686 to -0.0684); no other model has any.
TimesFM-2.5, pooled: NEM +0.42 -> +0.63, minus AutoETS +0.41 -> +0.62, beta -0.06 -> -0.09, Brier 0.124 -> 0.097;
pilot NEM +0.46 -> +0.63; replication +0.38 -> +0.62 (minus AutoETS +0.28 -> +0.52). The paper reports the
corrected numbers.

## 5. Software check of the self-generated test (2027-01-02)

The pre-registered check S (`tsfm/PLAN-selfgen.md`) requires the exactly coherent control rw-frozen to give
|NEM_Q| within two bootstrap standard errors of 0. On the pre-registered seed (0, M = 4) it gave +0.034
[+0.008, +0.060], 2.5 standard errors from 0. No bug was found: the sampler reproduces the belief CDF to 2.5e-5 on
a deterministic grid of uniforms, five further seeds at M = 4 give +0.004 on average (sd 0.011; standard error of
one run 0.013), and three seeds at M = 16 give -0.007, -0.005 and -0.003 (standard error 0.006). The seed-0 value
is read as chance, the code is unchanged, and the TSFM runs keep seed 0. The extra seeds are stored as
`results/selfgen/rw-frozen_seed{1..5}_M4.npz` and `rw-frozen_seed{1..3}_M16.npz` (rerun 2027-01-02 once the output
name carried the seed; the first runs had all written to the seed-0 file name, which now holds seed 0 again). The Monte Carlo standard error of NEM_Q at
M = 4 is about 0.013 for this control. First beliefs of the self-generated runs match the real analysis to 4e-6
(batch composition), so the analysis checks them to 1e-4.

## 6. The full-precision rerun on the RTX 5090 was not full precision (found 2027-01-02)

The 1.4 degree rerun (job 146162, RTX 5090, `--matmul-precision highest`) decoded the same lead-0 state as the TF32
run on the same GPU: on its first 5 inits, T850 at lead 0 is 0.0140 away from WeatherBench2 in both runs, with an
rms difference of 0.224 K in both (`experiments/wb2_gap.py`). The flag therefore does not give full float32 on this
GPU, although it did on the 3080 Ti (2020-01-11 matched WeatherBench2). The job was cancelled after 5 inits per arm
and its outputs (`~/ngcm_fp32`) are not used. `gpu/precision_then_run.sh` tries candidate settings on the 5090 against
WeatherBench2 (CUDA libraries with TF32 off, no Triton GEMM, no command buffers, Fourier transforms as matmuls) and
runs the 1.4 degree rerun into `~/ngcm_fp32b` with the first that matches; the design (arms, days, members, dates)
is unchanged. The 2.8 degree rerun continues on the 3080 Ti (job 146157). A first check job (146181) inherited
`JAX_PLATFORMS=cpu` from the shell that submitted it and ran on the CPU; it was cancelled, and the GPU job scripts now
unset that variable.

First comparison (2027-01-02 08:55, arms 1, 1.5 and p1.5 of the 2.8 degree rerun, 82 valid days, run in the cluster
desktop with the commands of `gpu/slurm_fp32_analysis.sh`): full precision moves every excess-movement statistic by
at most 0.003 against the TF32 runs. T850: 0.185 -> 0.187 (kappa = 1), 0.661 -> 0.664 (1.5), 0.421 -> 0.424 (p1.5);
kappa 1.5 minus placebo +0.240 in both. Z500: 0.123 -> 0.125, 0.777 -> 0.780, 0.603 -> 0.606; kappa 1.5 minus placebo
+0.176 in both. MSE ratios of full precision to TF32 are 1.000-1.001. The arms 0.75 and 0.5 are still running.

Precision check on the RTX 5090 (job 146195, 2027-01-02, `gpu/precision_then_run.sh`): no candidate setting
matched WeatherBench2. The Z500 lead-0 distance was 0.0349 with `--matmul-precision highest`, 0.0349 with
`NVIDIA_TF32_OVERRIDE=0`, 0.0356 without Triton GEMM fusion, 0.0350 without command buffers, 0.0351 with Fourier
transforms as matmuls and 0.0356 with all of these, against 0.0001 on the 3080 Ti; so no production run started.
The matmul micro-check on the same GPU gave full float32 products at `highest` (relative error 1.5e-6 for a @ b,
4.8e-7 for einsum, against 3.3e-4 at `high`). The 5090's lead-0 discrepancy is therefore not a matmul-precision
effect, and "TF32" is the wrong name for it: the first 1.4 degree runs differ from WeatherBench2 because of the GPU
they ran on, for a reason not yet found. What is known: on the 5090 the gap is the same at every precision setting
tried; on the 3080 Ti with `highest` and on CPU it is absent; at 2.8 degrees, TF32 against `highest` on the 3080 Ti
changes nothing that matters (entry above). Next steps: the 1.4 degree rerun moves to the 3080 Ti queue (job 146215,
`bash gpu/slurm_fp32_rerun.sh 14ti`, into `~/ngcm_fp32ti`, same design, about 27 min per init and arm, after the
2.8 degree job); the redundant follow-on of the 2.8 degree job (146178) was cancelled to make room under the
two-submitted-jobs limit. A stage-by-stage lead-0 bisect between the 5090 and CPU (`gpu/bisect_devices.py`,
job 146214 and a CPU run in the cluster desktop) looks for the step where the 5090 departs.

Bisect (2027-01-02 12:20; one init, 2020-01-11 00z, kappa = 1, the same random key on both devices; `~/bisect/cpu.npz`
against `~/bisect/gpu5090.npz`): the ERA5 fields regridded to the model grid agree with the CPU's to float32 rounding
(relative rms 1e-7 to 1e-6 per variable), the encoded state does not (relative rms 1e-3 to 6e-2 in its first seven
leaves), and the decoded lead-0 fields differ by a relative rms of 4.9e-3 in T850 (up to 21.5 K at a grid point) and
2.8e-3 in Z500 (up to 717 m2 s-2, 73 m). Regridding on the CPU and running the model on the 5090 gives the same
numbers, so the 5090 departs inside the model. Since dinosaur 1.5 (here 1.5.1, with jax 0.12.2 and CUDA 12.9),
dinosaur's own float32 dots (spherical harmonics, regridding, vertical interpolation and integrals) ask for the
BF16_BF16_F32_X6 algorithm on GPUs of compute capability 8 or more, and JAX's matmul-precision setting does not
override an explicit algorithm; this is why no setting tried above moved the gap.

Second bisect (job 146231, `gpu/slurm_bisect2.sh`): on the 5090 that algorithm is accurate in the model's own
spherical-harmonic transforms (round trip 2.5e-7, against 3.1e-7 with float32 dots), in a batched einsum of the
Legendre transform's shape and in a 1024 x 1024 matmul (7e-8 and 1e-7 against float64; single-pass bfloat16 gives
2.4e-3), and cuFFT is accurate (1.6e-7). Yet with dinosaur's dots set to plain float32 (`--dots f32`, which sets
`dinosaur.jax_numpy_utils.FLOAT32_DOT_ALGORITHM` to `Precision.HIGHEST`) the 5090 matches the CPU at lead 0 to a
relative rms of 2.3e-5 in T850 and Z500 (at most 0.09 K and 6.4 m2 s-2), about two hundred times closer than with the
default. So some other dinosaur dot with the X6 algorithm goes wrong on the 5090. A third bisect
(`gpu/bisect_ops.py`, job 146232) runs every primitive of encode and decode on the 5090 and on the CPU from the
same inputs to name it.

Third bisect (job 146232): of 17,096 primitive equations (12,945 in encode, 4,151 in decode), each run on the 5090
and again on the CPU from the 5090's own inputs, three differ by more than 1e-4 of their output: all are dot_general
equations from `dinosaur/jax_numpy_utils.py` line 149 (`precise_dot`), which dinosaur's vertical interpolation
between pressure and sigma levels calls under vmap (`vertical_interpolation.linear_interp_with_linear_extrap`):
one in encode (output 128 x 256, relative rms 2.4e-3) and two in decode (128 x 256 x 37; 3.9e-3 and 1.7e-3). That
is the accuracy of single-pass bfloat16 (2.35e-3 in the micro test), although the same algorithm is accurate in
matmuls, einsums and the spherical-harmonic transforms on the same GPU. The other 304 dot_general equations and every
other primitive (fft, exp, tanh, reduce_sum, ...) agree to at most 3e-7. So on the RTX 5090 with jax 0.12.2, XLA
computes these batched vector dots, requested with BF16_BF16_F32_X6, at single-pass bfloat16 accuracy; the 3080 Ti
computes them correctly. Their errors enter the initial state (pressure to sigma) and every decoded output (sigma to
pressure), which is the lead-0 gap and the extra short-lead error of the first 1.4 degree runs.

Speed with float32 dots on the 5090 (bench in job 146231): 4.07 s per member-day at batch 8, against about 3.0 with
the default dots, so about 11 min per init and arm of the design (16 members, 10 days), 2.5 times faster than the
3080 Ti. The 1.4 degree rerun therefore moves back to the 5090 with `--dots f32` (job 146233,
`gpu/f32dots_then_run.sh`, into `~/ngcm_fp32d`, same design and keys), after the same WeatherBench2 check that the
earlier candidates failed (Z500 lead-0 distance below 0.002); it chains its own 24 h follow-on jobs and should take
about 66 h. Job 146215 (3080 Ti, default dots, `~/ngcm_fp32ti`) stays queued as a replication on a second GPU; its
first inits can be compared with the 5090 rerun init by init.

WeatherBench2 check of job 146233 (2027-01-02 13:12; 2020-01-11, 16 members, 2 days, kappa 1, float32 dots; WB2 50
members; split-half MSE of the ensemble mean, standardized anomalies): Z500 MSE ours / WB2 -0.0002 / 0.0002 at 0 h,
0.0126 / 0.0147 at 24 h, 0.0194 / 0.0202 at 48 h, distance between the ensemble means -0.0004, 0.0003, 0.0010; T850
0.0030 / 0.0031, 0.0364 / 0.0368, 0.0740 / 0.0740, distance -0.0000, -0.0001, -0.0012. The first 5090 runs had a
Z500 lead-0 distance of 0.038 and 0.035-0.036 under every earlier candidate. The check passed and the production run
started (91 inits x arms 1, 1.5, 1.25, p1.5, 364 forecasts in 182 steps; follow-on job 146236).
